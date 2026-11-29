#!/usr/bin/env python3
"""Matched Qilin replay with epoch-boundary recovery and score export."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from qilin_neural import (
    _scores, _to_device, configure_official, score_frame_for_split,
)

SPLITS = {
    "core": {"train": (6385, 444), "valid": (1773, 379), "test": (13934, 2832)},
    "six_hour": {"train": (4798, 359), "valid": (900, 249), "test": (10335, 2345)},
}
SEEDS = (20261028, 20261029, 20261030)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def check_controls(ds_mod, data, variant):
    official = ds_mod.MyDataset(data / "test.csv", data / "all_data.csv", reveal_unresolved=True)
    strict = ds_mod.MyDataset(data / "test.csv", data / "all_data.csv")
    unknown = 0
    resolved = 0
    for index in range(len(official)):
        left, right = official[index], strict[index]
        assert left[:11] == right[:11]
        l, r, aux = map(np.asarray, (left[11], right[11], right[12]))
        assert left[12] == right[12]
        assert l[-1] == r[-1] == 4 and aux[-1] == 0
        assert np.array_equal(l != 0, r != 0)
        assert np.array_equal(np.asarray(right[6]) != 0, r != 0)
        assert np.array_equal(l != r, r == 3)
        assert np.array_equal(aux[:-1], np.where(r[:-1] == 3, 0, r[:-1]))
        row = strict.df.iloc[index]
        history = strict.history_by_user[row.user_id]
        prior = history.request_time_ms.lt(row.request_time_ms)
        if variant == "six_hour":
            prior &= history.request_time_ms.ge(row.request_time_ms - 6 * 3_600_000)
        history = history.loc[prior].tail(10)
        expected_unknown = history.observable_time_ms.gt(row.request_time_ms).to_numpy()
        assert np.array_equal(r[-(len(history)+1):-1] == 3, expected_unknown)
        unknown += int((r == 3).sum())
        resolved += int(np.isin(r, [1, 2]).sum())
    assert unknown > 0 and resolved > 0
    from models import utils
    from models.transformer.Models import get_attn_key_pad_mask, get_non_pad_mask
    types = torch.tensor([[0, 3, 1, 4]])
    assert get_attn_key_pad_mask(types, types)[0, -1].tolist() == [True, False, False, False]
    assert get_non_pad_mask(types).flatten().tolist() == [0, 1, 1, 1]
    intensities = torch.tensor([[0., 8., 2., 4.]])
    times = torch.tensor([[0., 1., 2., 4.]])
    known = torch.tensor([[0, 0, 1, 1]])
    assert utils.compute_integral_biased(intensities, times, known).tolist() == [[0., 0., 6.]]
    print(json.dumps({"status": "PASS", "test_anchors": len(official),
                      "unresolved_slots": unknown, "resolved_slots": resolved}), flush=True)


def train(args, ds_mod, model_mod):
    args.out.mkdir(parents=True, exist_ok=True)
    completion = args.out / "complete.json"
    last = args.out / "last.pt"
    if completion.exists():
        raise RuntimeError(f"Completed run already exists: {args.out}")
    if last.exists() != args.resume:
        raise RuntimeError(f"Resume flag and checkpoint presence disagree: {last}")
    data = args.data
    datasets = {}
    for split, expected in SPLITS[args.variant].items():
        ds = ds_mod.MyDataset(data / f"{split}.csv", data / "all_data.csv",
                              reveal_unresolved=args.arm == "official")
        assert (len(ds), int(ds.df.label.sum())) == expected
        assert not ds.df.duplicated(["user_id", "request_time_ms"]).any()
        if args.smoke:
            ds = Subset(ds, sorted(ds.df.groupby("label", sort=False).head(8).index))
        datasets[split] = ds
    loaders = {s: DataLoader(ds, batch_size=64 if s == "train" else 128,
                             collate_fn=ds_mod.my_collate_fn)
               for s, ds in datasets.items()}
    input_names = ("train.csv", "valid.csv", "test.csv", "all_data.csv", "user2id.pkl",
                   "item2id.pkl", "rec_sequence.pickle", "src_sequence.pickle", "query_sequence.pickle")
    input_hashes = {name: sha(data / name) for name in input_names}
    source_paths = sorted((HERE / args.variant / "model").rglob("*.py")) + [
        Path(__file__), ROOT / "scripts/qilin_neural.py",
        ROOT / "scripts/build_qilin_bridge.py",
    ]
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    identity = {"arm": args.arm, "seed": args.seed, "smoke": args.smoke,
                "device": args.device, "torch": str(torch.__version__),
                "inputs": input_hashes, "source": source_hashes}

    with (data / "query_sequence.pickle").open("rb") as f:
        query_seq = pickle.load(f)
    max_word = max(w for queries, _ in query_seq.values() for query in queries for w in query)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model_args = model_mod.ModelArgs(
        Dense_dim=128, item_dim=32, time_dim=32, item_num=len(ds_mod.item_vocab) + 2,
        word_num=max_word + 2, d_model=32, time_num=1443, user_num=len(ds_mod.user_vocab) + 2,
        user_dim=32, n_head=1, device=args.device,
    )
    model = model_mod.NHP_OAM(model_args, alpha=1e-4).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    trace, best_state, best_ap, best_epoch, stale = [], None, -1.0, 0, 0
    if args.resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise RuntimeError("Checkpoint inputs, code, or configuration changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        trace, best_state = state["trace"], state["best_state"]
        best_ap, best_epoch, stale = state["best_ap"], state["best_epoch"], state["stale"]
        torch.set_rng_state(state["cpu_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["gpu_rng"])
        print(json.dumps({"resumed_after_epoch": len(trace)}), flush=True)

    max_epochs = 2 if args.smoke else 30
    for epoch in range(len(trace) + 1, max_epochs + 1):
        if stale >= 5:
            break
        model.train()
        losses = []
        for batch in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = model.train_(*_to_device(list(batch), args.device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        valid = _scores(model, loaders["valid"], args.device)
        ap = float(average_precision_score(valid["labels"], valid["scores"]))
        trace.append({"epoch": epoch, "loss": float(np.mean(losses)), "valid_ap": ap})
        if ap > best_ap:
            best_ap, best_epoch, stale = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        atomic_save(last, {
            "identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "trace": trace, "best_state": best_state, "best_ap": best_ap, "best_epoch": best_epoch,
            "stale": stale, "cpu_rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state() if args.device == "cuda" else None,
        })
        print(json.dumps(trace[-1]), flush=True)
        if args.stop_after_epoch == epoch:
            raise SystemExit(75)

    best_path = args.out / "best.pt"
    atomic_save(best_path, {"model": best_state, "epoch": best_epoch, "identity": identity})
    model.load_state_dict(torch.load(best_path, weights_only=True, map_location="cpu")["model"])
    scores = _scores(model, loaders["test"], args.device)
    ap = float(average_precision_score(scores["labels"], scores["scores"]))
    if args.smoke:
        frame = pd.DataFrame(scores)
    else:
        frame = score_frame_for_split(data, "test", scores)
    score_path = args.out / "test_scores.csv"
    frame.to_csv(score_path, index=False)
    atomic_json(completion, {"status": "RUN_COMPLETE", "identity": identity,
                             "epochs": trace, "best_epoch": best_epoch, "test_ap": ap,
                             "best_sha256": sha(best_path), "score_sha256": sha(score_path)})
    print(json.dumps({"status": "RUN_COMPLETE", "test_ap": ap, "best_epoch": best_epoch}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=SPLITS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm", choices=("official", "strict"))
    parser.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, choices=(1,))
    parser.add_argument("--check-controls", action="store_true")
    args = parser.parse_args()
    if not args.check_controls and (args.arm is None or args.out is None):
        parser.error("--arm and --out are required for training")
    if args.stop_after_epoch and not args.smoke:
        parser.error("Interruption injection is smoke-only")
    ds_mod, model_mod = configure_official(HERE / args.variant / "model", args.data, 11, 20, 10, 5, 6)
    if args.check_controls:
        check_controls(ds_mod, args.data, args.variant)
    else:
        train(args, ds_mod, model_mod)


if __name__ == "__main__":
    main()
