from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch


@dataclass
class SmilesVocab:
    stoi: Dict[str, int]
    itos: List[str]
    pad_id: int
    unk_id: int
    bos_id: int
    eos_id: int


class FixedCharSmilesTokenizer:
    """
    中文解释：
    固定字符表的 SMILES 字符级 tokenizer（不需要从数据集统计 vocab）。
    优点：简单、稳定、可复现。
    """

    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(self, vocab: SmilesVocab):
        self.vocab = vocab

    @staticmethod
    def default() -> "FixedCharSmilesTokenizer":
        # 覆盖常见 SMILES 字符：原子/数字/键/括号/电荷/立体等
        charset = list(
            "#%()+-./0123456789:=@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]\\abcdefghijklmnopqrstuvwxyz"
        )
        itos = [FixedCharSmilesTokenizer.PAD, FixedCharSmilesTokenizer.UNK,
                FixedCharSmilesTokenizer.BOS, FixedCharSmilesTokenizer.EOS] + charset
        stoi = {s: i for i, s in enumerate(itos)}
        vocab = SmilesVocab(
            stoi=stoi,
            itos=itos,
            pad_id=stoi[FixedCharSmilesTokenizer.PAD],
            unk_id=stoi[FixedCharSmilesTokenizer.UNK],
            bos_id=stoi[FixedCharSmilesTokenizer.BOS],
            eos_id=stoi[FixedCharSmilesTokenizer.EOS],
        )
        return FixedCharSmilesTokenizer(vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab.itos)

    def encode(self, smiles: str, add_bos_eos: bool = True) -> torch.Tensor:
        ids: List[int] = []
        if add_bos_eos:
            ids.append(self.vocab.bos_id)
        for ch in smiles:
            ids.append(self.vocab.stoi.get(ch, self.vocab.unk_id))
        if add_bos_eos:
            ids.append(self.vocab.eos_id)
        return torch.tensor(ids, dtype=torch.long)