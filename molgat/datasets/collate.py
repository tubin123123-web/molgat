from __future__ import annotations

from typing import List

import torch
from torch_geometric.data import Batch, Data


_PRINT_ONCE = True


def multimodal_collate_fn(data_list: List[Data], pad_id: int) -> Batch:
    """
    - PyG 图结构部分：Batch.from_data_list
    - SMILES：把每个 data.smiles_ids pad 成 [B, Lmax]，并生成 smiles_lengths
    """
    global _PRINT_ONCE

    batch = Batch.from_data_list(data_list)

    has_ids = (len(data_list) > 0) and hasattr(data_list[0], "smiles_ids")
    if _PRINT_ONCE:
        print("[collate debug] len(data_list) =", len(data_list), "has_smiles_ids(first) =", has_ids)
        _PRINT_ONCE = False

    if len(data_list) == 0 or (not has_ids):
        return batch

    seqs = [d.smiles_ids for d in data_list]
    lengths = torch.tensor([int(s.numel()) for s in seqs], dtype=torch.long)

    B = len(seqs)
    Lmax = int(lengths.max().item())
    padded = torch.full((B, Lmax), fill_value=pad_id, dtype=torch.long)

    for i, s in enumerate(seqs):
        l = int(s.numel())
        padded[i, :l] = s

    # dict-style 写入更稳
    batch["smiles_ids"] = padded          # [B, Lmax]
    batch["smiles_lengths"] = lengths     # [B]
    return batch