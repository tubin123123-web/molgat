from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch_geometric.data import Data

try:
    from rdkit import Chem
except Exception as e:  # pragma: no cover
    Chem = None


# 一个尽量“通用且够用”的原子特征（你后续可以再加）
# 中文解释：这里先用最小特征集，确保 QM7/QM8 能跑通
def atom_features(atom) -> List[int]:
    return [
        atom.GetAtomicNum(),          # 原子序数
        atom.GetTotalDegree(),        # 度
        atom.GetFormalCharge(),       # 形式电荷
        int(atom.GetIsAromatic()),    # 是否芳香
        atom.GetTotalNumHs(),         # 总氢数
    ]


def mol_to_pyg_data(mol) -> Data:
    """
    Convert RDKit Mol to PyG Data (undirected graph with two directed edges).
    """
    # Node features
    x_list = [atom_features(a) for a in mol.GetAtoms()]
    x = torch.tensor(x_list, dtype=torch.float)

    # Edges
    edge_index_list: List[Tuple[int, int]] = []
    for b in mol.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        edge_index_list.append((i, j))
        edge_index_list.append((j, i))

    if len(edge_index_list) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()

    return Data(x=x, edge_index=edge_index)


def smiles_to_pyg_data(smiles: str) -> Optional[Data]:
    """
    Returns None if smiles cannot be parsed.
    """
    if Chem is None:
        raise RuntimeError("RDKit is required for QM7/QM8 datasets but is not available.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return mol_to_pyg_data(mol)