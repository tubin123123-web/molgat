from __future__ import annotations

import csv
import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
from torch_geometric.data import Data, InMemoryDataset

from .chem import smiles_to_pyg_data


@dataclass
class QMCSVSpec:
    name: str
    url: str
    raw_filename: str
    smiles_col: str
    target_cols: Sequence[str]


class QMCSVDataset(InMemoryDataset):
    """
    中文解释：
    一个通用的 CSV-based 分子数据集：
    - 下载一个 CSV 到 raw/
    - 读取 smiles 列与 target 列
    - 转成 PyG Data，并保存到 processed/data.pt

    约定：
    - target 缺失/空字符串会被记为 NaN（便于训练时 mask）
    """

    def __init__(self, root: str, spec: QMCSVSpec, transform=None, pre_transform=None):
        self.spec = spec
        super().__init__(root, transform, pre_transform)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> List[str]:
        return [self.spec.raw_filename]

    @property
    def processed_file_names(self) -> List[str]:
        return ["data.pt"]

    def download(self):
        os.makedirs(self.raw_dir, exist_ok=True)
        out_path = os.path.join(self.raw_dir, self.spec.raw_filename)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return

        print(f"Downloading {self.spec.url}")
        urllib.request.urlretrieve(self.spec.url, out_path)

    def process(self):
        raw_path = os.path.join(self.raw_dir, self.spec.raw_filename)
        if not os.path.exists(raw_path):
            raise FileNotFoundError(raw_path)

        if os.path.getsize(raw_path) == 0:
            raise RuntimeError(f"{self.spec.name}: raw csv is empty: {raw_path}")

        data_list: List[Data] = []

        with open(raw_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            # 检查列名
            cols = reader.fieldnames or []
            missing = [c for c in [self.spec.smiles_col, *self.spec.target_cols] if c not in cols]
            if missing:
                raise RuntimeError(
                    f"{self.spec.name}: CSV columns missing: {missing}. "
                    f"Found columns: {cols[:50]}"
                )

            for row_idx, row in enumerate(reader):
                smiles = (row.get(self.spec.smiles_col) or "").strip()
                if not smiles:
                    continue

                data = smiles_to_pyg_data(smiles)
                if data is None:
                    continue

                # y: [T]
                ys: List[float] = []
                for col in self.spec.target_cols:
                    v = (row.get(col) or "").strip()
                    if v == "":
                        ys.append(float("nan"))
                    else:
                        try:
                            ys.append(float(v))
                        except ValueError:
                            ys.append(float("nan"))

                data.y = torch.tensor(ys, dtype=torch.float).view(1, -1)  # [1, T]
                data.smiles = smiles  # 方便 debug（不一定会被保存/使用）
                data_list.append(data)

        if len(data_list) == 0:
            raise RuntimeError(
                f"{self.spec.name}: processed 0 molecules. "
                f"Check RDKit installation or raw CSV content."
            )

        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        self.save(data_list, self.processed_paths[0])