# 扑克牌图像识别

使用 PaddlePaddle + ResNet50 对扑克牌图案进行分类识别。

## 环境要求

- Python 3.8+
- PaddlePaddle (GPU 版推荐，CPU 版也可)
- OpenCV

## 安装依赖

```bash
pip install paddlepaddle-gpu  # GPU 版
# 或
pip install paddlepaddle      # CPU 版

pip install opencv-python numpy pyyaml
```

## 数据集

数据集路径：`E:\Workspace\cards`
- train/ — 训练集（分类文件夹）
- valid/ — 验证集
- test/ — 测试集

共 53 个类别（52 张扑克牌 + Joker）

## 使用方法

### 一键运行
```bash
run.bat
```

### 分步运行

**1. 准备数据集文件**
```bash
python tools/prepare_dataset.py
```
生成 `data/train_list.txt`、`data/val_list.txt`、`data/label_list.txt`

**2. 训练模型**
```bash
python tools/train.py
```
模型保存到 `output/cards/best_model.pdparams`

**3. 推理测试集**
```bash
python tools/predict.py
```
结果输出到 `result/result.csv` 和 `result/result.txt`

## 输出文件

- `result/result.csv` — CSV 格式结果（图片名、预测类别、置信度）
- `result/result.txt` — 详细文本结果

## 自定义参数

```bash
python tools/train.py --epochs 50 --batch_size 32 --lr 0.001
python tools/predict.py --top_k 5
```
