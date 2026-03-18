from __future__ import annotations

import argparse
import os

from molgat.datasets.molnet import load_molnet_with_scaffold_split

# 我们要支持 MoleculeNet 的 10 个代表性任务。
# 这里提供 ALL_10 列表，make_splits.py 可以对某一个数据集或全部数据集生成 scaffold split 缓存文件。
ALL_10 = [
    "BBBP", "ClinTox", "HIV", "Tox21",
    "ESOL", "FreeSolv", "Lipophilicity", "QM7", "QM8", "QM9",
]


def main():
    # 命令行参数：
    # --data_root：数据目录，默认是 scripts/../data
    # --include_chirality：是否在 scaffold 里包含手性信息
    # --dataset：指定数据集名或 ALL
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--include_chirality", action="store_true")
    ap.add_argument("--dataset", type=str, default="ALL", help="One of 10 names, or ALL")
    args = ap.parse_args()

    # 转换成绝对路径，避免相对路径导致的数据重复下载/缓存混乱
    data_root = os.path.abspath(args.data_root)

    # 根据参数决定处理一个还是全部
    targets = ALL_10 if args.dataset == "ALL" else [args.dataset]

    for name in targets:
        # load_molnet_with_scaffold_split 会：
        # 1) 下载/处理 MoleculeNet
        # 2) scaffold split
        # 3) 保存 split 到 data_root/splits/
        # 4) 返回 train/val/test 子集
        train_ds, val_ds, test_ds, spec = load_molnet_with_scaffold_split(
            root_dir=data_root,
            name=name,
            frac_train=0.8,
            frac_val=0.1,
            frac_test=0.1,
            include_chirality=args.include_chirality,
        )

        # 打印任务信息与划分大小
        print(
            f"{name}: type={spec.task_type}, tasks={spec.num_tasks}, "
            f"sizes: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
        )

        # show one sample tensor shapes
        # 打印一个样本的形状，确认 PyG 构图是否成功：
        # - x: [num_nodes, num_node_features]
        # - edge_index: [2, num_edges]
        # - y: [num_tasks] 或 []/ [1]
        d0 = train_ds[0]
        yshape = tuple(d0.y.shape) if hasattr(d0, "y") and d0.y is not None else None
        print(f"  example: x={tuple(d0.x.shape)} edge_index={tuple(d0.edge_index.shape)} y={yshape}")


if __name__ == "__main__":
    main()