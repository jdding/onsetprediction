from typing import Sequence
import numpy as np

class E5TransformersEncoder:
    """Transformers-only E5 encoder (mean-pooled, normalized)."""

    def __init__(self, model_path: str, batch_size: int = 64, device: str = "auto"):
        from transformers import AutoModel, AutoTokenizer  # type: ignore
        import torch  # type: ignore

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.model.eval()
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)
        self.dim = int(self.model.config.hidden_size)
        self.kind = f"e5:hf:{model_path}"
        self.batch_size = int(batch_size)
        self.prefix_kind = "e5"

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self.torch
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                chunk = list(texts[start : start + self.batch_size])
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                h = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pool = (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)
                pool = pool / pool.norm(dim=1, keepdim=True).clamp_min(1e-9)
                out[start : start + len(chunk)] = pool.cpu().numpy().astype(np.float32)
        return out

    def encode(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]
