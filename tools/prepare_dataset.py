"""
准备 PaddleClas 所需的数据集文件：
- data/train_list.txt   (训练集图片列表)
- data/val_list.txt     (验证集图片列表)
- data/label_list.txt   (类别映射)
"""
import os
import sys
import argparse

# 数据集根目录
DATASET_ROOT = r"E:\Workspace\cards"

# 输出目录
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def scan_classes(dataset_root, split="train"):
    """扫描类别文件夹，返回排序后的类别列表"""
    split_dir = os.path.join(dataset_root, split)
    if not os.path.isdir(split_dir):
        print(f"[ERROR] 目录不存在: {split_dir}")
        sys.exit(1)
    classes = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
    return classes


def generate_list_file(dataset_root, split, classes, output_path):
    """生成 train_list.txt 或 val_list.txt"""
    split_dir = os.path.join(dataset_root, split)
    lines = []
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            fpath = os.path.join(cls_dir, fname)
            if os.path.isfile(fpath) and fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                # 使用相对于 dataset_root 的路径
                rel_path = os.path.join(split, cls_name, fname).replace("\\", "/")
                lines.append(f"{rel_path}\t{cls_idx}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[INFO] 已生成 {output_path} ({len(lines)} 条记录)")


def generate_label_file(classes, output_path):
    """生成 label_list.txt"""
    with open(output_path, "w", encoding="utf-8") as f:
        for cls_name in classes:
            f.write(cls_name + "\n")
    print(f"[INFO] 已生成 {output_path} ({len(classes)} 个类别)")


def main():
    parser = argparse.ArgumentParser(description="准备 PaddleClas 数据集文件")
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="数据集根目录")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="输出目录")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 扫描类别（以 train 目录为准）
    classes = scan_classes(args.dataset_root, "train")
    print(f"[INFO] 发现 {len(classes)} 个类别:")
    for i, c in enumerate(classes):
        print(f"  {i}: {c}")

    # 生成列表文件
    generate_list_file(args.dataset_root, "train", classes, os.path.join(args.output_dir, "train_list.txt"))
    generate_list_file(args.dataset_root, "valid", classes, os.path.join(args.output_dir, "val_list.txt"))

    # 生成标签文件
    generate_label_file(classes, os.path.join(args.output_dir, "label_list.txt"))

    print("\n[INFO] 数据集准备完成！")


if __name__ == "__main__":
    main()
