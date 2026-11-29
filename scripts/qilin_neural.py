"""Load NHP-OAM with the supplied Qilin files and export aligned scores."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def configure_official(official_root: Path, data_dir: Path, session_len: int, max_reco_len: int, max_search_len: int, max_query_len: int, max_word_len: int) -> tuple[Any, Any]:
    sys.path.insert(0, str(official_root))
    const = importlib.import_module("config.const")
    const.root_path = str(data_dir) + os.sep
    const.train_file = str(data_dir / "train.csv")
    const.valid_file = str(data_dir / "valid.csv")
    const.test_file = str(data_dir / "test.csv")
    const.all_file = str(data_dir / "all_data.csv")
    const.search_index = str(data_dir / "src_sequence.pickle")
    const.recommendation_index = str(data_dir / "rec_sequence.pickle")
    const.query_index = str(data_dir / "query_sequence.pickle")
    const.item_vocab = str(data_dir / "item2id.pkl")
    const.user_vocab = str(data_dir / "user2id.pkl")
    const.ours_session_len = session_len
    const.ours_max_reco_len = max_reco_len
    const.ours_max_search_len = max_search_len
    const.ours_max_query_len = max_query_len
    const.ours_max_word_len = max_word_len
    const.max_seq_len_search = max_search_len
    const.ours_lag_time_vocab = 1440 + 1
    return importlib.import_module("dataset.dataset_ours_THP"), importlib.import_module("models.NHP_OAM")


def _to_device(batch: list[torch.Tensor], device: str) -> list[torch.Tensor]:
    return [x.to(device) if hasattr(x, "to") else x for x in batch]


def _scores(model: Any, loader: DataLoader, device: str) -> dict[str, Any]:
    labels: list[float] = []
    scores: list[float] = []
    users: list[int] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = _to_device(list(batch), device)
            output = model.infer_(
                batch[0], batch[1], batch[2], batch[3], batch[4], batch[5],
                batch[6], batch[7], batch[8], batch[9], batch[11],
            ).detach().cpu().numpy().reshape(-1)
            if not np.isfinite(output).all():
                raise RuntimeError(f"model produced non-finite inference scores")
            scores.extend(float(x) for x in output)
            batch_labels = batch[10].detach().cpu().numpy().reshape(-1)
            if not np.isfinite(batch_labels).all():
                raise RuntimeError(f"data loader produced non-finite labels")
            labels.extend(float(x) for x in batch_labels)
            users.extend(int(x) for x in batch[7].detach().cpu().numpy().reshape(-1))
    return {"labels": labels, "scores": scores, "users": users}


def score_frame_for_split(data_dir: Path, split: str, block: dict[str, Any]) -> pd.DataFrame:
    """Bind model scores back to the registered split rows.

    The official dataset returns the mapped user embedding id.  For clustered
    confidence intervals and paired deltas we need the original Qilin user id
    from the registered split CSV, especially for controls that collapse user
    embeddings.
    """

    split_path = data_dir / f"{split}.csv"
    frame = pd.read_csv(split_path)
    labels = np.asarray(block["labels"], dtype=np.int64)
    scores = np.asarray(block["scores"], dtype=np.float64)
    model_users = np.asarray(block["users"], dtype=np.int64)
    if len(frame) != len(labels):
        raise RuntimeError(
            f"score/split length mismatch for {split}: "
            f"scores={len(labels)} rows={len(frame)}"
        )
    split_labels = frame["label"].astype("int64").to_numpy()
    if not np.array_equal(split_labels, labels):
        raise RuntimeError(f"score/split label mismatch for {split}")
    out = frame[["user_id", "request_time_ms", "label"]].copy()
    out.insert(0, "row_id", np.arange(len(out), dtype=np.int64))
    out["score"] = scores
    out["model_user_id"] = model_users
    return out
