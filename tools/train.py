"""
扑克牌分类训练脚本
使用 PaddlePaddle + ResNet50 进行训练
"""
import os
import sys
import argparse
import time
import random

import paddle
import paddle.nn as nn
import paddle.vision.transforms as T
from paddle.io import Dataset, DataLoader
from paddle.vision.models import resnet50
import cv2
import numpy as np


# ===================== 配置 =====================
DATASET_ROOT = r"E:\Workspace\cards"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "cards")


def load_label_list(path):
    """加载类别列表"""
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_list_file(path, dataset_root):
    """加载图片列表文件，返回 (图片路径列表, 标签列表)"""
    image_paths, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            rel_path, label = parts
            full_path = os.path.join(dataset_root, rel_path)
            image_paths.append(full_path)
            labels.append(int(label))
    return image_paths, labels


# ===================== 数据增强（纯 numpy/OpenCV） =====================
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def random_resized_crop(img, size=224, scale=(0.08, 1.0), ratio=(3./4., 4./3.)):
    """随机裁剪并缩放"""
    h, w = img.shape[:2]
    area = h * w
    for _ in range(10):
        target_area = random.uniform(*scale) * area
        aspect_ratio = random.uniform(*ratio)
        new_w = int(round(np.sqrt(target_area * aspect_ratio)))
        new_h = int(round(np.sqrt(target_area / aspect_ratio)))
        if 0 < new_w <= w and 0 < new_h <= h:
            x = random.randint(0, w - new_w)
            y = random.randint(0, h - new_h)
            img = img[y:y+new_h, x:x+new_w]
            return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    # 回退：中心裁剪
    short = min(h, w)
    y, x = (h - short) // 2, (w - short) // 2
    img = img[y:y+short, x:x+short]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def center_crop(img, size=224):
    """中心裁剪"""
    h, w = img.shape[:2]
    y, x = (h - size) // 2, (w - size) // 2
    return img[max(0,y):y+size, max(0,x):x+size]


def random_horizontal_flip(img, p=0.5):
    """随机水平翻转"""
    if random.random() < p:
        return cv2.flip(img, 1)
    return img


def normalize(img):
    """ImageNet 标准化"""
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img


def to_chw(img):
    """HWC -> CHW"""
    return img.transpose((2, 0, 1))


def train_transform(img):
    """训练数据增强"""
    img = random_resized_crop(img, 224)
    img = random_horizontal_flip(img)
    img = normalize(img)
    return to_chw(img).astype(np.float32)


def val_transform(img):
    """验证数据变换"""
    img = cv2.resize(img, (256, 256))
    img = center_crop(img, 224)
    img = normalize(img)
    return to_chw(img).astype(np.float32)


# ===================== 数据集 =====================
class CardDataset(Dataset):
    """扑克牌数据集"""
    def __init__(self, image_paths, labels, transform=None):
        super().__init__()
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"无法读取图片: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(img)
        else:
            img = img.astype(np.float32) / 255.0
            img = to_chw(img)
        return img, np.array([label], dtype="int64")

    def __len__(self):
        return len(self.image_paths)


# ===================== 训练逻辑 =====================
def train_one_epoch(model, criterion, optimizer, dataloader, epoch, total_epochs):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = paddle.to_tensor(images)
        labels = paddle.to_tensor(labels).squeeze(axis=1)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()
        optimizer.clear_grad()

        total_loss += float(loss)
        preds = paddle.argmax(outputs, axis=1)
        correct += (preds == labels).numpy().sum()
        total += labels.shape[0]

        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(dataloader):
            acc = correct / total * 100
            avg_loss = total_loss / (batch_idx + 1)
            print(f"  Epoch [{epoch}/{total_epochs}] Batch [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {avg_loss:.4f} Acc: {acc:.2f}%")

    elapsed = time.time() - start_time
    acc = correct / total * 100
    avg_loss = total_loss / len(dataloader)
    print(f"  Epoch {epoch} 完成 - Loss: {avg_loss:.4f} Acc: {acc:.2f}% 耗时: {elapsed:.1f}s")
    return avg_loss, acc


@paddle.no_grad()
def evaluate(model, criterion, dataloader):
    """评估模型"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = paddle.to_tensor(images)
        labels = paddle.to_tensor(labels).squeeze(axis=1)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += float(loss)
        preds = paddle.argmax(outputs, axis=1)
        correct += (preds == labels).numpy().sum()
        total += labels.shape[0]

    acc = correct / total * 100
    avg_loss = total_loss / len(dataloader)
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser(description="扑克牌分类训练")
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="数据集根目录")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.01, help="学习率")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="输出目录")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("  扑克牌分类训练")
    print("=" * 60)

    # 加载类别
    label_path = os.path.join(DATA_DIR, "label_list.txt")
    if not os.path.exists(label_path):
        print("[ERROR] 请先运行 prepare_dataset.py 生成数据集文件！")
        sys.exit(1)
    classes = load_label_list(label_path)
    num_classes = len(classes)
    print(f"[INFO] 类别数: {num_classes}")
    print(f"[INFO] 训练轮数: {args.epochs}, 批次大小: {args.batch_size}, 学习率: {args.lr}")

    # 加载数据列表
    train_paths, train_labels = load_list_file(os.path.join(DATA_DIR, "train_list.txt"), args.dataset_root)
    val_paths, val_labels = load_list_file(os.path.join(DATA_DIR, "val_list.txt"), args.dataset_root)
    print(f"[INFO] 训练集: {len(train_paths)} 张, 验证集: {len(val_paths)} 张")

    # 创建数据集和 DataLoader
    train_dataset = CardDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = CardDataset(val_paths, val_labels, transform=val_transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 创建模型
    print("[INFO] 加载 ResNet50 预训练模型...")
    model = resnet50(pretrained=True)
    model.fc = nn.Linear(2048, num_classes)
    print(f"[INFO] 模型输出类别数: {num_classes}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    scheduler = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate=args.lr, T_max=args.epochs)
    optimizer = paddle.optimizer.Momentum(
        learning_rate=scheduler,
        momentum=0.9,
        parameters=model.parameters(),
        weight_decay=1e-4
    )

    # 训练循环
    best_acc = 0.0
    print("\n" + "=" * 60)
    print("  开始训练")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        train_loss, train_acc = train_one_epoch(model, criterion, optimizer, train_loader, epoch, args.epochs)

        # 每 5 个 epoch 或最后一个 epoch 进行验证
        if epoch % 5 == 0 or epoch == args.epochs:
            val_loss, val_acc = evaluate(model, criterion, val_loader)
            print(f"  [验证] Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                save_path = os.path.join(args.output_dir, "best_model.pdparams")
                paddle.save(model.state_dict(), save_path)
                print(f"  [保存] 最佳模型 -> {save_path} (Acc: {best_acc:.2f}%)")

    # 保存最终模型
    final_path = os.path.join(args.output_dir, "final_model.pdparams")
    paddle.save(model.state_dict(), final_path)
    print(f"\n[INFO] 最终模型已保存 -> {final_path}")
    print(f"[INFO] 最佳验证准确率: {best_acc:.2f}%")
    print("\n训练完成！")


if __name__ == "__main__":
    main()
