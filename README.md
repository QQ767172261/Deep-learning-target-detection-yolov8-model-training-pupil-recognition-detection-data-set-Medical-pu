

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6e87c1c5052e4db7bad48b5b5ca9d3bd.png)


### 👁️ **瞳孔识别系统数据集（Pupil Detection Dataset + Code）**

| **项目** | **详细信息** |
|----------|--------------|
| **数据集名称** | 瞳孔识别系统数据集（Pupil & Eye Detection Dataset） |
| **应用场景** | 人机交互、疲劳驾驶检测、眼动追踪、医疗辅助诊断、身份识别 |
| **图像总数** | **5,783 张**（真实场景 + 实验室采集） |
| **图像来源** | 包括不同光照、角度、种族、佩戴眼镜/隐形眼镜等多样化人脸图像 |
| **图像分辨率** | 多样（常见 640×480、1920×1080），适合多尺度检测 |
| **标注质量** | 高精度人工标注，边界框紧密贴合眼球与瞳孔区域 |
| **标注格式** | ✅ 提供两种标准格式：<br>• **YOLO 格式**（`.txt`，归一化坐标）<br>• **Pascal VOC 格式**（`.xml`，含 bndbox） |
| **类别数量** | **2 类** |
| **适用模型** | YOLOv5 / YOLOv7 / YOLOv8 / YOLOv10 / YOLOv11（全系列通用） |
| **是否含代码** | ✅ 是（提供完整训练、推理、可视化代码） |
| **用途说明** | 可直接用于模型训练、眼动分析系统开发、学术研究与产品原型搭建 |

---

### 🧩 **类别定义（nc: 2）**

| 类别 ID | 类别名称（英文） | 类别名称（中文） | 描述 |
|--------|------------------|------------------|------|
| 0 | `eye` | 眼球 | 检测左右眼球外轮廓，用于定位眼部区域，支持双眼/单眼检测 |
| 1 | `pupil` | 瞳孔 | 精确检测瞳孔中心位置与范围，适用于高精度眼动追踪 |

> ✅ 所有图像均配有 `.txt` 和 `.xml` 双格式标签，便于跨框架使用（如 YOLO / Faster R-CNN / SSD）

---

### 📁 数据组织结构示例

```bash
pupil_dataset/
├── images/
│   ├── train/          # 图像训练集（约 4,626 张）
│   ├── val/            # 图像验证集（约 867 张）
│   └── test/           # 图像测试集（约 290 张，可选）
├── labels/
│   ├── yolo/
│   │   ├── train/      # YOLO 格式 .txt 文件（class x_center y_center w h）
│   │   ├── val/
│   │   └── test/
│   └── voc/
│       ├── xml/        # Pascal VOC 格式 .xml 文件
│       │   ├── img_001.xml
│       │   └── ...
├── data.yaml           # YOLO 训练配置文件
├── train.py            # YOLOv8/v10 训练脚本
├── detect.py           # 实时检测脚本
├── visualize.py        # 标签可视化工具
└── README.md
```

---

### 🧾 **data.yaml 配置文件模板**

```yaml
# data.yaml
train: ./pupil_dataset/images/train
val: ./pupil_dataset/images/val
test: ./pupil_dataset/images/test  # 可选

# 类别数量
nc: 2

# 类别名称
names:
  - eye
  - pupil
```

---

### 📊 **数据集划分（建议比例 8:1.5:0.5）**

| 子集 | 图像数量 | 占比 | 用途 |
|------|----------|------|------|
| **训练集 (train)** | 4,626 张 | ~80% | 模型学习特征 |
| **验证集 (val)**   | 867 张  | ~15% | 调参与早停判断 |
| **测试集 (test)**  | 290 张  | ~5%  | 最终性能评估 |
| **总计**           | **5,783 张** | 100% | — |

> ✅ 实际划分可根据需求调整，已提供完整标签文件

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3d0cef272f7149df9a5a96da5e385687.png)

### 🚀 **配套代码功能说明**

| 脚本文件 | 功能描述 |
|---------|----------|
| `train.py` | YOLOv8/v10 多类别训练脚本，支持断点续训、早停、自动日志记录 |
| `detect.py` | 支持图片、视频、摄像头实时检测，输出带框图像与坐标 |
| `visualize.py` | 可视化 `.txt` 或 `.xml` 标签，验证标注准确性 |
| `convert_voc2yolo.py` | （可选）VOC to YOLO 格式转换工具（已提供无需运行） |
| `eval.py` | 在测试集上评估 mAP、Recall、Precision 等指标 |
| `export_model.py` | 模型导出为 ONNX/TensorRT/TFLite 用于部署 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/67979a51fa674c058393da90ac94bb3e.png)

### 💻 **YOLOv8 训练脚本示例（train.py）**

```python
from ultralytics import YOLO

# 加载模型
model = YOLO("yolov8s.pt")

# 开始训练
results = model.train(
    data="pupil_dataset/data.yaml",
    epochs=150,
    imgsz=640,
    batch=32,
    device=0,
    project="pupil_detection",
    name="exp_v1",
    optimizer="AdamW",
    lr0=0.001,
    label_smoothing=0.1,
    augment=True,
    mosaic=1.0,
    copy_paste=0.3,  # 提升小目标（瞳孔）检测效果
    patience=20
)
```

---

### 🎯 **主要应用领域**

| 应用方向 | 具体功能 |
|----------|-----------|
| **疲劳驾驶检测** | 检测闭眼、眨眼频率、瞳孔偏移判断驾驶员状态 |
| **眼动追踪系统** | 结合 gaze estimation 模型实现屏幕光标控制 |
| **人机交互** | 通过眼球运动实现智能轮椅、AR/VR 控制 |
| **医疗辅助诊断** | 检测瞳孔对光反应、大小异常（如脑损伤筛查） |
| **身份识别** | 瞳孔纹理 + 虹膜识别（需结合深度学习） |
| **虚拟现实（VR/AR）** | 实现 foveated rendering（注视点渲染） |

---

### ✅ **数据集核心优势**

| 优势 | 说明 |
|------|------|
| ✅ **双标签格式** | 同时提供 `.txt` 和 `.xml`，兼容 YOLO 与传统 CV 框架 |
| ✅ **高质量标注** | 瞳孔极小目标精准标注，适合挑战性检测任务 |
| ✅ **真实多样性** | 包含戴眼镜、低光照、侧脸等复杂场景 |
| ✅ **开箱即用** | 提供完整代码与配置文件，可直接训练 |
| ✅ **学术与工程价值高** | 适用于顶会论文（如 CVPR、IEEE TIFS）与产品落地 |

---

### 📈 推荐评估指标

| 指标 | 说明 |
|------|------|
| **mAP@0.5** | 主要评估整体检测精度 |
| **Pupil Recall** | 瞳孔召回率（避免漏检） |
| **Center Distance Error** | 瞳孔中心点预测误差（毫米级） |
| **FPS** | 推理速度（建议 >30 FPS 实时眼动追踪） |

---


（2类：`eye`, `pupil`，5783张图像，含 `.txt` 和 `.xml` 标签）的 **YOLOv8 详细训练代码**，包含完整的训练、验证、推理、模型导出与可视化功能，支持直接运行，适用于本地或服务器环境。仅供参考学习。这个为代码示例。

---

## ✅ 一、环境准备

```bash
# 安装 YOLOv8（Ultralytics 官方库）
pip install ultralytics

# 其他依赖
pip install opencv-python torch torchvision matplotlib tqdm pillow
```

> 📌 推荐使用 Python 3.8+ 和 PyTorch 1.13+，GPU 环境（CUDA 11.7/12.1）

---

## ✅ 二、数据集结构要求

请确保同学您的数据集按如下结构组织：

```bash
pupil_dataset/
├── images/
│   ├── train/          # 约 4626 张
│   ├── val/            # 约 867 张
│   └── test/           # 约 290 张（可选）
├── labels/
│   └── yolo/
│       ├── train/      # .txt 文件（YOLO格式）
│       ├── val/
│       └── test/
├── data.yaml           # 配置文件（见下文）
├── README.md
```

---

## ✅ 三、创建 `data.yaml` 文件

在 `pupil_dataset/` 目录下创建 `data.yaml`：

```yaml
# data.yaml
train: ./pupil_dataset/images/train
val: ./pupil_dataset/images/val
test: ./pupil_dataset/images/test  # 可选

# 类别数量
nc: 2

# 类别名称
names:
  - eye      # 眼球
  - pupil    # 瞳孔
```

---

## ✅ 四、完整训练脚本 `train_pupil.py`

```python
"""
🌟 瞳孔识别系统 - YOLOv8 多类别训练脚本
功能：训练 eye 和 pupil 检测模型
作者：您的AI助手
"""

from ultralytics import YOLO
import os
import torch

# =============================
# 1. 训练参数配置
# =============================

# 模型选择（根据硬件选择）
MODEL_NAME = "yolov8s.pt"           # 推荐：yolov8n（轻量）/ yolov8s（平衡）/ yolov8m（高精度）

# 项目与实验命名
PROJECT_NAME = "pupil_detection"
EXPERIMENT_NAME = "v1_eye_pupil_detect"

# 训练超参数
EPOCHS = 150
IMG_SIZE = 640                     # 输入图像尺寸
BATCH_SIZE = 32                    # 根据GPU显存调整（16/32/64）
DEVICE = "0" if torch.cuda.is_available() else "cpu"  # 使用GPU 0，多卡可设为 "0,1"

# 优化器与学习率
OPTIMIZER = "AdamW"                # 推荐用于小目标检测
LR0 = 0.001                        # 初始学习率
LRF = 0.1                          # 最终学习率 = LR0 * LRF
MOMENTUM = 0.937
WEIGHT_DECAY = 5e-4

# 数据增强（关键！提升小目标检测性能）
AUGMENTATION = {
    'hsv_h': 0.015,      # 色调扰动
    'hsv_s': 0.7,        # 饱和度扰动
    'hsv_v': 0.4,        # 明度扰动
    'degrees': 10.0,     # 随机旋转
    'translate': 0.2,    # 平移
    'scale': 0.5,        # 缩放
    'shear': 2.0,        # 剪切
    'flipud': 0.0,       # 上下翻转（眼部对称少，可关闭）
    'fliplr': 0.5,       # 左右翻转
    'mosaic': 1.0,       # Mosaic增强（强烈推荐！提升小目标检测）
    'mixup': 0.1,        # MixUp增强
    'copy_paste': 0.3,   # Copy-Paste增强（对“瞳孔”小目标特别有效）
}

# 其他设置
SEED = 42
PATIENCE = 20            # 早停：20轮无提升则停止
SAVE_PERIOD = 10         # 每10轮保存一次
LABEL_SMOOTHING = 0.1    # 标签平滑，防止过拟合
WORKERS = 8              # 数据加载线程数

# =============================
# 2. 创建模型并开始训练
# =============================

def main():
    print("🚀 开始瞳孔识别模型训练...")
    print(f"   模型: {MODEL_NAME}")
    print(f"   数据集: pupil_dataset/data.yaml")
    print(f"   设备: {DEVICE}")
    print(f"   批大小: {BATCH_SIZE}, 图像尺寸: {IMG_SIZE}")
    print(f"   总轮数: {EPOCHS}")

    # 加载预训练模型
    model = YOLO(MODEL_NAME)

    # 开始训练
    results = model.train(
        data="pupil_dataset/data.yaml",
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        exist_ok=False,              # 防止覆盖已有实验
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        save_period=SAVE_PERIOD,
        seed=SEED,
        label_smoothing=LABEL_SMOOTHING,
        workers=WORKERS,
        # 数据增强参数
        **AUGMENTATION,
    )

    print("✅ 训练完成！")
    print(f"📊 模型保存路径: runs/{PROJECT_NAME}/{EXPERIMENT_NAME}/")

if __name__ == "__main__":
    main()
```

---

## ✅ 五、运行训练

```bash
python train_pupil.py
```

---

## ✅ 六、验证与测试

### 1. 在验证集上评估

```python
# val_model.py
from ultralytics import YOLO

model = YOLO("runs/pupil_detection/v1_eye_pupil_detect/weights/best.pt")
metrics = model.val()
print(f"mAP@0.5: {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Recall: {metrics.box.recall:.4f}")
print(f"Precision: {metrics.box.precision:.4f}")
```

---

## ✅ 七、推理与预测

### 1. 单张图像检测

```python
# detect_single.py
from ultralytics import YOLO

model = YOLO("runs/pupil_detection/v1_eye_pupil_detect/weights/best.pt")

# 预测
results = model("test.jpg", save=True, conf=0.25, show_labels=True)

# 输出检测结果
for r in results:
    boxes = r.boxes
    for box in boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls]
        print(f"检测到: {label}, 置信度: {conf:.3f}")
```

### 2. 摄像头实时检测

```python
# detect_camera.py
from ultralytics import YOLO

model = YOLO("runs/pupil_detection/v1_eye_pupil_detect/weights/best.pt")

# 使用摄像头（0为默认摄像头）
results = model.predict(source=0, show=True, save=False, conf=0.3, stream=True)

for r in results:
    pass  # 实时显示
```

---

## ✅ 八、模型导出（用于部署）

```python
# export_model.py
from ultralytics import YOLO

model = YOLO("runs/pupil_detection/v1_eye_pupil_detect/weights/best.pt")

# 导出为 ONNX（通用部署）
model.export(format="onnx", opset=13, dynamic=True, simplify=True)

# 导出为 TensorRT（NVIDIA 加速，推荐用于 Jetson）
model.export(format="engine", half=True, workspace=4)

# 导出为 TFLite（移动端）
model.export(format="tflite", int8=True)  # 量化提升速度

# 导出为 CoreML（iOS）
model.export(format="coreml")
```

---

## ✅ 九、训练结果输出

训练完成后，将在以下路径生成：

```bash
runs/pupil_detection/v1_eye_pupil_detect/
├── weights/
│   ├── best.pt        # 最佳模型（mAP最高）
│   └── last.pt        # 最终模型
├── results.png        # 损失曲线、mAP、精度等图表
├── confusion_matrix.png  # 混淆矩阵
├── labels_pred.jpg    # 预测可视化示例
└── args.yaml          # 训练参数记录
```




