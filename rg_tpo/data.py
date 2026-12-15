"""Unified preference dataset loader and collator for offline LLM alignment.

Consumes canonical preprocessed JSONL files where each record has:
    {
        "pair_id": "...",
        "prompt": "...",            # raw user prompt text (for logging/audit)
        "prompt_ids": [...],        # tokenized prompt with chat template + generation prompt
        "chosen_ids": [...],        # tokenized chosen completion (+ EOS)
        "rejected_ids": [...],      # tokenized rejected completion (+ EOS)
    }
or raw chat-format records (`chosen` / `rejected` message lists) tokenized on the fly.

Strictly masks prompt tokens and padding tokens with `-100` so loss is computed
EXCLUSIVELY over assistant completion tokens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset


class PreprocessedPreferenceDataset(Dataset):
    """Fast memory-mapped/list dataset backed by audited preprocessed JSONL."""

    def __init__(
        self,
        jsonl_path: str | Path,
        max_length: int = 2048,
        max_prompt_length: int = 1800,
        flip_noise_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.path = Path(jsonl_path)
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.records: List[Dict[str, Any]] = []

        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if len(rec["chosen_ids"]) == 0 or len(rec["rejected_ids"]) == 0:
                    continue
                self.records.append(rec)

        if flip_noise_rate > 0.0:
            gen = torch.Generator().manual_seed(seed)
            n = len(self.records)
            flips = torch.rand(n, generator=gen) < flip_noise_rate
            for idx in range(n):
                if bool(flips[idx]):
                    r = self.records[idx]
                    r["chosen_ids"], r["rejected_ids"] = r["rejected_ids"], r["chosen_ids"]
                    r["is_flipped"] = True

    def __len__(self) -> int:
        return len(self.records)

    def _pack_pair_side(
        self, prompt_ids: List[int], resp_ids: List[int]
    ) -> tuple[List[int], List[int]]:
        if len(prompt_ids) > self.max_prompt_length:
            # Keep tail of prompt (most recent turns & generation header)
            prompt_ids = prompt_ids[-self.max_prompt_length :]
        max_resp = max(1, self.max_length - len(prompt_ids))
        resp_ids = resp_ids[:max_resp]
        input_ids = prompt_ids + resp_ids
        labels = [-100] * len(prompt_ids) + resp_ids
        return input_ids, labels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        p_ids = rec["prompt_ids"]
        w_input, w_labels = self._pack_pair_side(p_ids, rec["chosen_ids"])
        l_input, l_labels = self._pack_pair_side(p_ids, rec["rejected_ids"])
        return {
            "chosen_input_ids": w_input,
            "chosen_labels": w_labels,
            "rejected_input_ids": l_input,
            "rejected_labels": l_labels,
        }


@dataclass
class PreferenceDataCollator:
    """Pads [chosen_batch, rejected_batch] into a single (2*B, L_max) tensor.

    Stacks winners in [:B] and losers in [B:] so the backbone runs a SINGLE
    batched forward pass per step (identical to SimPO/DPO/AlphaPO).
    """

    pad_token_id: int
    pad_to_multiple_of: Optional[int] = 8

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        all_inputs = [f["chosen_input_ids"] for f in features] + [
            f["rejected_input_ids"] for f in features
        ]
        all_labels = [f["chosen_labels"] for f in features] + [
            f["rejected_labels"] for f in features
        ]

        max_len = max(len(x) for x in all_inputs)
        if self.pad_to_multiple_of is not None and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of

        n = len(all_inputs)
        input_ids = torch.full((n, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((n, max_len), dtype=torch.long)
        labels = torch.full((n, max_len), -100, dtype=torch.long)

        for i, (inp, lab) in enumerate(zip(all_inputs, all_labels)):
            length = len(inp)
            input_ids[i, :length] = torch.tensor(inp, dtype=torch.long)
            attention_mask[i, :length] = 1
            labels[i, :length] = torch.tensor(lab, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "batch_pairs": torch.tensor(len(features), dtype=torch.long),
        }
