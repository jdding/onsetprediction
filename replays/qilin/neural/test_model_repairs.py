"""Test the NHP-OAM implementation on synthetic sequences using the CPU."""
import argparse
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True, help="Prepared NHP-OAM model directory")
parser.add_argument("--report", type=Path, required=True, help="JSON file for the test results")
args = parser.parse_args()
sys.path.insert(0, str(args.model.resolve()))
from models.NHP_OAM import NHP_OAM, ModelArgs
from models import utils
from models.transformer.Models import get_non_pad_mask, get_attn_key_pad_mask

torch.set_num_threads(1)


def model():
    torch.manual_seed(7)
    return NHP_OAM(ModelArgs(Dense_dim=32, item_dim=8, time_dim=8, item_num=16,
                            word_num=16, time_num=20, user_num=4, user_dim=8,
                            device="cpu"), alpha=1e-4).eval()


def inputs():
    return [torch.tensor([[[0, 0], [1, 2], [3, 0]]]),
            torch.tensor([[[0], [4], [0]]]),
            torch.tensor([[[[0, 0]], [[5, 0]], [[6, 7]]]]),
            torch.tensor([[[0.], [1.], [2.]]]),
            torch.tensor([[[0.], [1.], [0.]]]),
            torch.tensor([[[0., 0.], [0., 1.], [2., 0.]]]),
            torch.tensor([[0., 1., 2.]]), torch.tensor([1]), torch.tensor([0]),
            torch.tensor([1]), torch.tensor([[0, 1, 4]])]


class Repairs(unittest.TestCase):
    def test_classification_loss_matches_inference(self):
        m = model()
        ratio = torch.tensor([[0., 0., 1. / 21], [0., .3, .4]])
        pred = torch.tensor([[.1], [-.2]])
        m.forward = lambda *unused: (torch.zeros(2, 3, 8), (None, None), pred, ratio)
        captured = []
        def likelihood(*a, **kw):
            captured.append(kw["query_ratio"].clone())
            return torch.zeros(2), torch.zeros(2)
        y = torch.tensor([1, 0])
        with patch.object(utils, "log_likelihood", side_effect=likelihood), patch.object(utils, "time_loss", return_value=0.):
            loss = m.train_(*([None] * 10), y, None, None)
        inferred = m.infer_(*([None] * 11))
        torch.testing.assert_close(loss, F.binary_cross_entropy(inferred.flatten(), y.float()), rtol=0, atol=1e-7)
        expected_aux = (ratio - ratio.min(-1, keepdim=True).values) / (ratio.max(-1, keepdim=True).values - ratio.min(-1, keepdim=True).values + 1e-8)
        torch.testing.assert_close(captured[0], expected_aux)

    def test_word_padding_does_not_change_query_embedding(self):
        m = model()
        with torch.no_grad():
            m.item_query_emb.word_emb.weight[0].fill_(17.)
        original, _ = m.item_query_emb.get_word_emb(torch.tensor([[[[2]]]]))
        padded, _ = m.item_query_emb.get_word_emb(torch.tensor([[[[2, 0, 0, 0]]]]))
        torch.testing.assert_close(original, padded, rtol=0, atol=0)
        empty, mask = m.item_query_emb.get_word_emb(torch.zeros(1, 1, 1, 4, dtype=torch.long))
        self.assertEqual(float(empty.detach().abs().sum()), 0.)
        self.assertTrue(bool(mask.all()))

    def test_inner_mask_and_empty_content(self):
        m = model(); masks = []; contents = []
        def mask_hook(module, positional, keywords):
            masks.append(keywords["src_key_padding_mask"].clone())
        a = m.transformer.register_forward_pre_hook(mask_hook, with_kwargs=True)
        b = m.THP.register_forward_pre_hook(lambda module, values: contents.append(values[2].detach().clone()))
        with torch.inference_mode():
            result = m.infer_(*inputs())
        a.remove(); b.remove()
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(all(x.dtype == torch.bool for x in masks))
        # The empty content row uses exactly one safe attention key,
        # but the history representation pools no padding contribution.
        self.assertEqual(int((~masks[0]).sum()), 1)
        self.assertEqual(float(contents[0][:, 0].abs().sum()), 0.)
        self.assertEqual(int((~masks[1]).sum()), 4)  # rec 2 + search 1 + query 1

    def test_prediction_invariant_to_added_padding(self):
        m = model(); baseline = inputs(); padded = inputs()
        padded[0] = F.pad(padded[0], (0, 3))
        padded[1] = F.pad(padded[1], (0, 2))
        padded[2] = F.pad(padded[2], (0, 3, 0, 2))
        padded[3] = F.pad(padded[3], (0, 2))
        padded[4] = F.pad(padded[4], (0, 2))
        padded[5] = F.pad(padded[5], (0, 3))
        with torch.inference_mode():
            torch.testing.assert_close(m.infer_(*baseline), m.infer_(*padded), rtol=0, atol=1e-6)

    def test_temporal_encoding_uses_embedding_axis(self):
        m = model()
        encoded = m.temporal_enc(torch.ones(1, 3, 5))
        expected = 1. / m.position_vec
        expected[0::2] = expected[0::2].sin()
        expected[1::2] = expected[1::2].cos()
        torch.testing.assert_close(encoded, expected.expand(1, 3, 5, -1))

    def test_real_event_at_zero_time_is_not_padding(self):
        m = model(); contents = []
        handle = m.THP.register_forward_pre_hook(lambda module, values: contents.append(values[2].detach().clone()))
        with torch.inference_mode():
            m.infer_(*inputs())
            m.item_query_emb.item_embedding.weight[1].add_(torch.arange(8).float())
            m.infer_(*inputs())
        handle.remove()
        self.assertGreater(float((contents[0][:, 1] - contents[1][:, 1]).abs().max()), 1e-5)

    def test_outer_pending_and_auxiliary_masks_retained(self):
        types = torch.tensor([[0, 3, 1, 4]])
        self.assertEqual(get_non_pad_mask(types).flatten().tolist(), [0., 1., 1., 1.])
        self.assertEqual(get_attn_key_pad_mask(types, types)[0, -1].tolist(), [True, False, False, False])
        result = utils.compute_integral_biased(torch.tensor([[0., 8., 2., 4.]]),
                    torch.tensor([[0., 1., 2., 4.]]), torch.tensor([[0, 0, 1, 1]]))
        self.assertEqual(result.tolist(), [[0., 0., 6.]])


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Repairs))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"status": "PASS" if result.wasSuccessful() else "FAIL",
        "tests": result.testsRun, "failures": [name.id() for name, _ in result.failures],
        "errors": [name.id() for name, _ in result.errors], "torch": str(torch.__version__),
        "model": str(args.model), "optimizer_steps": 0, "model_fits": 0}, indent=2) + "\n")
    sys.exit(0 if result.wasSuccessful() else 1)
