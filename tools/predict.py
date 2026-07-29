"""
扑克牌分类推理脚本
对 test 文件夹中的图片进行预测，结果输出到 result/result.csv
"""
import os
import sys
import csv
import argparse
import time

import paddle
import paddle.nn as nn
from paddle.vision.models import resnet50
import cv2
import numpy as np


# ===================== 路径配置 =====================
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = r"E:\Workspace\cards"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output", "cards")
RESULT_DIR = os.path.join(PROJECT_DIR, "result")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 英文转中文映射
SUIT_MAP = {
    "hearts": "红桃", "diamonds": "方块",
    "clubs": "梅花", "spades": "黑桃",
}
RANK_MAP = {
    "ace": "A", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "jack": "J", "queen": "Q", "king": "K",
}


def to_chinese(name):
    """将英文牌名转为中文，如 'five of hearts' -> '红桃5'"""
    name = name.strip().lower()
    if name == "joker":
        return "小王"
    parts = name.split(" of ")
    if len(parts) == 2:
        rank, suit = parts
        cn_rank = RANK_MAP.get(rank, rank)
        cn_suit = SUIT_MAP.get(suit, suit)
        return f"{cn_suit}{cn_rank}"
    return name


def load_label_list(path):
    """加载类别列表"""
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def predict_transform(img):
    """推理数据变换"""
    img = cv2.resize(img, (256, 256))
    h, w = img.shape[:2]
    y, x = (h - 224) // 2, (w - 224) // 2
    img = img[y:y+224, x:x+224]
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img.transpose((2, 0, 1)).astype(np.float32)


def load_model(model_path, num_classes):
    """加载训练好的模型"""
    model = resnet50(pretrained=False)
    model.fc = nn.Linear(2048, num_classes)
    state_dict = paddle.load(model_path)
    model.set_state_dict(state_dict)
    model.eval()
    return model


@paddle.no_grad()
def predict_single(model, image_path, classes, top_k=5):
    """对单张图片进行预测"""
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_tensor = predict_transform(img)
    img_tensor = paddle.to_tensor(img_tensor).unsqueeze(0)

    output = model(img_tensor)
    probs = paddle.nn.functional.softmax(output, axis=1)
    probs_np = probs.numpy()[0]

    top_indices = np.argsort(probs_np)[::-1][:top_k]
    results = []
    for idx in top_indices:
        results.append({
            "class": classes[idx],
            "confidence": float(probs_np[idx]),
            "index": int(idx)
        })
    return results


def scan_test_images(dataset_root):
    """扫描 test 文件夹中的所有图片"""
    test_dir = os.path.join(dataset_root, "test")
    if not os.path.isdir(test_dir):
        print(f"[ERROR] 测试目录不存在: {test_dir}")
        sys.exit(1)

    images = []
    subdirs = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    if subdirs:
        for subdir in sorted(subdirs):
            sub_path = os.path.join(test_dir, subdir)
            for fname in sorted(os.listdir(sub_path)):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    images.append({
                        "path": os.path.join(sub_path, fname),
                        "true_label": subdir,
                        "filename": f"{subdir}/{fname}"
                    })
    else:
        for fname in sorted(os.listdir(test_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append({
                    "path": os.path.join(test_dir, fname),
                    "true_label": "",
                    "filename": fname
                })
    return images


def scan_custom_images(input_path):
    """扫描自定义路径的图片（单张图片或文件夹）"""
    images = []
    if os.path.isfile(input_path):
        # 单张图片
        images.append({
            "path": input_path,
            "true_label": "",
            "filename": os.path.basename(input_path)
        })
    elif os.path.isdir(input_path):
        # 文件夹
        for fname in sorted(os.listdir(input_path)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append({
                    "path": os.path.join(input_path, fname),
                    "true_label": "",
                    "filename": fname
                })
    else:
        print(f"[ERROR] 路径不存在: {input_path}")
        sys.exit(1)
    return images


def main():
    parser = argparse.ArgumentParser(description="扑克牌分类推理")
    parser.add_argument("--model_path", type=str, default=None, help="模型路径 (.pdparams)")
    parser.add_argument("--input", type=str, default=None, help="自定义图片路径（单张图片或文件夹）")
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="数据集根目录（默认用 test 集）")
    parser.add_argument("--output_dir", type=str, default=RESULT_DIR, help="结果输出目录")
    parser.add_argument("--top_k", type=int, default=3, help="输出 top-K 预测结果")
    args = parser.parse_args()

    # 自动查找模型
    if args.model_path is None:
        args.model_path = os.path.join(OUTPUT_DIR, "best_model.pdparams")
    if not os.path.exists(args.model_path):
        args.model_path = os.path.join(OUTPUT_DIR, "final_model.pdparams")
    if not os.path.exists(args.model_path):
        print(f"[ERROR] 模型文件不存在: {args.model_path}")
        print("[ERROR] 请先运行训练脚本 train.py")
        sys.exit(1)

    # 加载类别
    label_path = os.path.join(DATA_DIR, "label_list.txt")
    if not os.path.exists(label_path):
        print("[ERROR] 请先运行 prepare_dataset.py 生成数据集文件！")
        sys.exit(1)
    classes = load_label_list(label_path)
    num_classes = len(classes)

    print("=" * 60)
    print("  扑克牌分类推理")
    print("=" * 60)
    print(f"[INFO] 模型: {args.model_path}")
    print(f"[INFO] 类别数: {num_classes}")
    print(f"[INFO] Top-K: {args.top_k}")

    # 加载模型
    print("[INFO] 加载模型...")
    model = load_model(args.model_path, num_classes)

    # 扫描测试图片
    if args.input:
        test_images = scan_custom_images(args.input)
        print(f"[INFO] 自定义输入: {args.input}")
    else:
        test_images = scan_test_images(args.dataset_root)
    print(f"[INFO] 测试图片数: {len(test_images)}")

    if len(test_images) == 0:
        print("[WARN] 未找到测试图片！")
        return

    # 推理
    os.makedirs(args.output_dir, exist_ok=True)
    result_csv_path = os.path.join(args.output_dir, "result.csv")
    result_txt_path = os.path.join(args.output_dir, "result.txt")

    csv_rows = []
    txt_lines = []
    correct = 0
    total = 0

    print("\n[INFO] 开始推理...")
    start_time = time.time()

    for i, img_info in enumerate(test_images):
        results = predict_single(model, img_info["path"], classes, top_k=args.top_k)
        if results is None:
            print(f"  [WARN] 跳过无法读取的图片: {img_info['filename']}")
            continue

        top1 = results[0]
        is_correct = ""
        if img_info["true_label"]:
            total += 1
            if top1["class"] == img_info["true_label"]:
                correct += 1
                is_correct = "✓"
            else:
                is_correct = "✗"

        row = {
            "图片": img_info["filename"],
            "真实标签": to_chinese(img_info["true_label"]) if img_info["true_label"] else "",
            "预测结果": to_chinese(top1["class"]),
            "置信度": f"{top1['confidence']:.2%}",
            "正确": is_correct
        }
        for k, r in enumerate(results):
            row[f"top{k+1}_结果"] = to_chinese(r["class"])
            row[f"top{k+1}_置信度"] = f"{r['confidence']:.2%}"
        csv_rows.append(row)

        pred_str = " | ".join([f"{to_chinese(r['class'])}({r['confidence']:.2%})" for r in results])
        line = f"{img_info['filename']}  -->  {pred_str}  {is_correct}"
        txt_lines.append(line)

        if (i + 1) % 50 == 0 or (i + 1) == len(test_images):
            print(f"  进度: {i+1}/{len(test_images)}")

    elapsed = time.time() - start_time

    # 保存 CSV
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with open(result_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n[INFO] CSV 结果已保存 -> {result_csv_path}")

    # 保存 TXT
    with open(result_txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("  扑克牌识别结果\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"模型: {args.model_path}\n")
        f.write(f"测试图片数: {len(test_images)}\n")
        f.write(f"推理耗时: {elapsed:.2f}s\n")
        if total > 0:
            f.write(f"准确率: {correct}/{total} = {correct/total*100:.2f}%\n")
        f.write("\n" + "-" * 80 + "\n\n")
        for line in txt_lines:
            f.write(line + "\n")
    print(f"[INFO] TXT 结果已保存 -> {result_txt_path}")

    # 打印摘要
    print("\n" + "=" * 60)
    print("  推理完成")
    print("=" * 60)
    print(f"  测试图片: {len(test_images)} 张")
    print(f"  推理耗时: {elapsed:.2f}s")
    if total > 0:
        print(f"  准确率: {correct}/{total} = {correct/total*100:.2f}%")
    print(f"  结果文件: {result_csv_path}")
    print(f"  详细结果: {result_txt_path}")


if __name__ == "__main__":
    main()
