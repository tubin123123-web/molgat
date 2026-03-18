from __future__ import annotations

from .qm_csv import QMCSVDataset, QMCSVSpec

QM7_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm7.csv"


def make_qm7_dataset(root: str) -> QMCSVDataset:
    """
    DeepChem S3 QM7 (CSV).

    你当前下载到的 qm7.csv header 为：
    - smiles
    - u0_atom

    因此这是单任务回归：target_cols = ("u0_atom",)
    """
    spec = QMCSVSpec(
        name="QM7",
        url=QM7_URL,
        raw_filename="qm7.csv",
        smiles_col="smiles",
        target_cols=("u0_atom",),
    )
    return QMCSVDataset(root=root, spec=spec)