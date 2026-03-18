from __future__ import annotations

from .qm_csv import QMCSVDataset, QMCSVSpec


QM8_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm8.csv"


def make_qm8_dataset(root: str) -> QMCSVDataset:
    """
    中文解释：
    DeepChem S3 的 QM8 数据集（CSV）。
    注意：QM8 是多任务回归，target_cols 需要是多个列名。
    如果报错缺列，请把 data/qm8/raw/qm8.csv 的 header（第一行列名）贴出。
    """
    spec = QMCSVSpec(
        name="QM8",
        url=QM8_URL,
        raw_filename="qm8.csv",
        smiles_col="smiles",
        target_cols=("y1", "y2"),  # 占位：会引导你贴 header
    )
    return QMCSVDataset(root=root, spec=spec)