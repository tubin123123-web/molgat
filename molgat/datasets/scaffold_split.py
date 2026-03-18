from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def smiles_to_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """
    Convert SMILES to Bemis-Murcko scaffold SMILES.
    """
    # 这个函数把一个分子的 SMILES 字符串转换为 Bemis–Murcko scaffold（骨架）对应的 SMILES。
    # scaffold 的意义：只保留分子的“核心环系/连接骨架”，把侧链等可变部分去掉。
    # 在 scaffold split 里，我们希望训练/验证/测试的分子在“骨架层面”尽量不重叠，
    # 这样更接近真实应用：模型要泛化到未见过的新骨架。

    # RDKit：从 SMILES 构建分子对象
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # 如果 SMILES 非法/解析失败，我们返回空字符串，把它们归为同一组（兜底处理）。
        # 对 MoleculeNet 这种标准数据集理论上不应发生，但工程上要防御。
        return ""  # fallback group; ideally should not happen for MoleculeNet

    # RDKit 的 MurckoScaffold 工具可以生成 scaffold SMILES
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    return scaffold


def build_scaffold_groups(smiles_list: Sequence[str], include_chirality: bool = False) -> Dict[str, List[int]]:
    """
    Group molecule indices by scaffold.
    """
    # 输入：smiles_list 是所有分子的 SMILES 列表（长度 N）
    # 输出：字典 groups，key=scaffold_smiles，value=属于该 scaffold 的样本索引列表 [i1, i2, ...]
    # 这样我们就可以把“同一个骨架”的分子作为整体分配到 train/val/test，避免信息泄露。

    groups: Dict[str, List[int]] = {}
    for i, smi in enumerate(smiles_list):
        scaf = smiles_to_scaffold(smi, include_chirality=include_chirality)
        # setdefault：如果字典里没有这个 scaffold，就创建一个空 list，然后 append 索引
        groups.setdefault(scaf, []).append(i)
    return groups


@dataclass
class SplitIndices:
    # 用 dataclass 保存最终的三段划分索引（train/val/test），便于传递与序列化保存。
    train_idx: List[int]
    val_idx: List[int]
    test_idx: List[int]


def scaffold_split(
    smiles_list: Sequence[str],
    frac_train: float = 0.8,
    frac_val: float = 0.1,
    frac_test: float = 0.1,
    include_chirality: bool = False,
) -> SplitIndices:
    """
    Deterministic scaffold split:
    - group by scaffold
    - sort groups by descending size, then by scaffold string for determinism
    - greedily assign to train/val/test to meet fractions

    Returns indices for train/val/test.
    """
    # 这是一个“确定性（deterministic）”的 scaffold split 实现，常见于很多分子图学习工作流。
    # 步骤：
    # 1) 先按 scaffold 分组：每组是一批共享相同骨架的分子
    # 2) 将 scaffold 组按组大小从大到小排序（同大小按 scaffold 字符串排序保证确定性）
    # 3) 采用贪心方式：依次把 scaffold 组放入 train / val / test，
    #    直到 train 达到目标容量，再填 val，剩余进入 test
    # 好处：
    # - 防止同骨架分子跨集合（减少“结构相似性泄露”）
    # - 排序 + 贪心使得每次跑出来的 split 一致（可复现）

    assert abs(frac_train + frac_val + frac_test - 1.0) < 1e-8

    groups = build_scaffold_groups(smiles_list, include_chirality=include_chirality)

    # Sort by size desc, scaffold string asc => deterministic
    # -len(group)：让大的 scaffold 组优先被分配（否则可能出现大组被切到后面导致比例更难满足）
    # kv[0]：scaffold SMILES 字符串，用来在组大小相同情况下做稳定排序
    sorted_groups: List[Tuple[str, List[int]]] = sorted(
        groups.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )

    n_total = len(smiles_list)
    # 计算 train/val 目标样本数（取 int 向下取整），test 放剩余
    n_train = int(frac_train * n_total)
    n_val = int(frac_val * n_total)
    # test gets the rest

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    # 逐个 scaffold 组分配，保证同一个 scaffold 的样本不会被拆开
    for _, idxs in sorted_groups:
        # 优先填满 train
        if len(train_idx) + len(idxs) <= n_train:
            train_idx.extend(idxs)
        # 再填 val
        elif len(val_idx) + len(idxs) <= n_val:
            val_idx.extend(idxs)
        # 剩余进入 test
        else:
            test_idx.extend(idxs)

    # Safety: in rare cases greedy could underfill val due to huge scaffolds; this is accepted practice.
    # 有一种“极端情况”：某个 scaffold 组特别大，大到无法放进 val 的剩余容量，
    # 那么 val 可能会比期望更小。这在实践中是可接受的（很多公开实现也如此）。
    return SplitIndices(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)