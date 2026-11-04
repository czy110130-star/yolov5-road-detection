# YOLOv5 项目逻辑与运行顺序

## 1. 项目概览

当前目录不是单纯的 YOLOv5 官方源码，还包括自定义数据集、道路数据转换脚本、训练结果和 Flask 手机网页。

```text
D:\ai learn\yolo model\yolo v5\
├─ yolov5-master\             YOLOv5 源码和训练结果
├─ MaskDataSet\               口罩数据集（YOLO 格式）
├─ 口罩数据集\                 原始或解压后的口罩数据
├─ convert_road_to_yolo.py    道路 LabelMe 标签转换脚本
├─ yolov5-master.zip          YOLOv5 源码压缩包
└─ 口罩数据集.rar              口罩数据压缩包
```

道路数据的整体流程：

```text
原始道路图片和 LabelMe JSON
        ↓ convert_road_to_yolo.py
D:\road_yolo\images + labels + data.yaml
        ↓ train.py
runs\train\road_yolov5s*\weights\best.pt
        ↓ detect.py 或 app.py
图片、视频、摄像头或手机网页检测结果
```

---

## 2. 训练入口和运行顺序

典型训练命令：

```powershell
& "D:\ai learn\yolov5-env\Scripts\python.exe" `
  "D:\ai learn\yolo model\yolo v5\yolov5-master\train.py" `
  --weights yolov5s.pt `
  --data "D:\road_yolo\data.yaml" `
  --epochs 150 `
  --batch-size 8 `
  --imgsz 960 `
  --device 0 `
  --workers 4 `
  --patience 30 `
  --name road_yolov5s
```

实际调用顺序：

```text
train.py 启动
  ↓
parse_opt() 解析命令行参数
  ↓
main() 检查参数、选择 CUDA/CPU、处理恢复训练和多卡设置
  ↓
train() 进入训练主流程
  ↓
读取超参数 hyp 和数据集 data.yaml
  ↓
加载 yolov5s.pt 预训练权重
  ↓
根据 data.yaml 的 nc 修改最终检测头类别数
  ↓
创建训练集和验证集 DataLoader
  ↓
检查 anchors，创建优化器、学习率调度器、EMA 和损失函数
  ↓
逐 epoch、逐 batch 训练
  ↓
前向传播 → 计算损失 → 反向传播 → 更新模型参数
  ↓
每轮调用 val.py 验证
  ↓
保存 last.pt 和 best.pt
  ↓
达到 epochs 或触发 patience 早停
```

关键位置：

| 位置 | 作用 |
|---|---|
| `train.py:974` | Python 程序入口 |
| `train.py:533` | `parse_opt()`，读取命令行参数 |
| `train.py:602` | `main()`，训练前检查和设备选择 |
| `train.py:106` | `train()`，训练主函数 |
| `train.py:206` | 创建模型并导入预训练权重 |
| `train.py:275` | 创建训练 DataLoader |
| `train.py:355` | epoch 循环 |
| `train.py:377` | batch 循环 |
| `train.py:403` | 模型前向传播 |
| `train.py:404` | 计算损失 |
| `train.py:411` | 反向传播 |
| `train.py:417` | 优化器更新参数 |
| `train.py:447` | 调用验证流程 |
| `train.py:483` | 保存训练权重 |

当前训练参数中 `cfg: ''` 不表示没有模型结构。使用 `--weights yolov5s.pt` 时，程序会读取权重中保存的 YOLOv5s 网络结构，并根据道路 `data.yaml` 将 COCO 的 80 类检测头调整为 18 类。

---

## 3. YOLOv5s 网络结构

YOLOv5s 的结构配置位于：

```text
yolov5-master\models\yolov5s.yaml
```

主要由三部分组成：

| 部分 | 主要组件 | 用途 |
|---|---|---|
| Backbone | Conv、C3、SPPF | 从图片中提取边缘、纹理和高级语义特征 |
| Neck | Upsample、Concat、C3 | 融合浅层细节和深层语义特征 |
| Detect Head | P3、P4、P5 | 分别检测小、中、大目标 |

结构流程：

```text
输入图片
  ↓
Backbone 提取不同尺度的特征
  ↓
Neck 进行自顶向下和自底向上的特征融合
  ↓
P3/8  检测小目标
P4/16 检测中目标
P5/32 检测大目标
  ↓
预测边界框、目标置信度和类别概率
```

主要文件：

| 文件 | 作用 |
|---|---|
| `models/yolov5s.yaml` | YOLOv5s 的网络层配置 |
| `models/yolo.py` | 解析 YAML 并创建完整 YOLO 网络 |
| `models/common.py` | Conv、C3、SPPF、Concat 等基础模块 |
| `models/experimental.py` | 权重加载、模型集成等功能 |

`models/yolo.py` 中的重要对象：

- `parse_model()`：把 YAML 配置转换为 PyTorch 网络层。
- `DetectionModel`：完整目标检测模型。
- `BaseModel._forward_once()`：按照网络层顺序执行一次前向传播。
- `Detect`：将 P3、P4、P5 特征转换为最终检测预测。

训练模式下，`Detect` 返回原始特征图供损失函数计算；推理模式下，它会解码网格、anchors、中心坐标和宽高。

---

## 4. 数据读取逻辑

道路数据配置文件：

```text
D:\road_yolo\data.yaml
```

当前内容对应：

```yaml
path: D:/road_yolo
train: images/train
val: images/val
test: images/test
nc: 18
names:
  0: longitudinal_repair
  1: transverse_repair
  # 后续省略
```

YOLOv5 会自动将图片路径：

```text
images/train/example.jpg
```

映射到同名标签：

```text
labels/train/example.txt
```

每个标签文件的一行表示一个目标：

```text
class_id center_x center_y width height
```

其中四个坐标均除以图片宽高，范围通常为 `0～1`。

相关文件：

| 文件 | 作用 |
|---|---|
| `utils/dataloaders.py` | 扫描图片、匹配标签、创建 DataLoader |
| `utils/augmentations.py` | Mosaic、透视、缩放、颜色变化和翻转等增强 |
| `utils/autoanchor.py` | 检查默认 anchors 是否适合当前数据集 |
| `labels.cache` | 标签扫描缓存，用于加快下一次启动 |

每次读取训练图片时，程序可能执行：

```text
读取图片和标签
  ↓
Mosaic / MixUp（由超参数决定）
  ↓
随机透视、缩放和平移
  ↓
HSV 颜色增强
  ↓
随机翻转
  ↓
转换为 PyTorch Tensor
```

---

## 5. 损失函数和参数更新

损失函数位于：

```text
utils\loss.py
```

总损失由三部分组成：

| 损失 | 含义 |
|---|---|
| `box_loss` | 预测框和真实框的位置、尺寸差异 |
| `obj_loss` | 某个位置是否存在目标 |
| `cls_loss` | 目标类别是否判断正确 |

```text
总损失 = box_loss + obj_loss + cls_loss
```

每个 batch 的参数更新顺序：

```text
images → model(images)
       → predictions
       → ComputeLoss(predictions, targets)
       → loss.backward()
       → optimizer.step()
       → EMA.update(model)
```

EMA 是模型参数的指数滑动平均。验证和保存 `best.pt` 时通常使用 EMA 模型，它往往比训练瞬间的原始参数更稳定。

---

## 6. 验证逻辑

验证入口：

```text
val.py
```

验证顺序：

```text
读取验证集
  ↓
模型前向传播
  ↓
NMS 删除重复预测框
  ↓
将预测框与真实框按照 IoU 匹配
  ↓
统计 TP、FP、FN
  ↓
计算 Precision、Recall、mAP@0.5、mAP@0.5:0.95
```

常见指标：

- Precision：检测出来的目标中有多少是正确的。
- Recall：真实目标中有多少被模型检测出来。
- mAP@0.5：IoU 阈值为 0.5 时的平均精度。
- mAP@0.5:0.95：多个 IoU 阈值下的平均精度，更严格。

训练过程中会根据这些指标计算 fitness，并决定是否更新 `best.pt`。

---

## 7. detect.py 推理顺序

典型检测命令：

```powershell
& "D:\ai learn\yolov5-env\Scripts\python.exe" `
  "D:\ai learn\yolo model\yolo v5\yolov5-master\detect.py" `
  --weights "D:\ai learn\yolo model\yolo v5\yolov5-master\runs\train\road_yolov5s\weights\best.pt" `
  --source "D:\test.jpg" `
  --imgsz 960 `
  --device 0
```

运行顺序：

```text
detect.py
  ↓
parse_opt() 读取参数
  ↓
run() 加载模型
  ↓
DetectMultiBackend 识别 PT、ONNX、TensorRT 等模型格式
  ↓
根据 source 创建图片、视频、摄像头或网络流加载器
  ↓
图片缩放、letterbox 填充、归一化
  ↓
模型推理
  ↓
NMS 删除重复框
  ↓
把检测框坐标还原到原始图片
  ↓
绘制类别、置信度和检测框
  ↓
保存到 runs/detect
```

关键文件：

| 文件 | 作用 |
|---|---|
| `detect.py` | 推理主流程 |
| `models/common.py` 中的 `DetectMultiBackend` | 统一加载不同格式模型 |
| `utils/dataloaders.py` 中的 `LoadImages` | 加载图片和视频 |
| `utils/dataloaders.py` 中的 `LoadStreams` | 加载摄像头和网络流 |
| `utils/general.py` 中的 `non_max_suppression()` | 删除重复检测框 |
| `utils/plots.py` | 绘制和保存结果 |

---

## 8. Flask 手机网页 app.py

当前自定义网页入口：

```text
yolov5-master\app.py
```

它不调用 `detect.py`，而是走下面的路径：

```text
app.py
  ↓ torch.hub.load(source="local")
hubconf.py 的 custom()
  ↓
加载 best.pt
  ↓
使用 AutoShape 包装模型
  ↓
Flask 启动 5000 端口
```

手机操作顺序：

```text
手机访问 Flask 首页
  ↓
浏览器 getUserMedia() 打开后置摄像头
  ↓
点击“开始检测”
  ↓
Canvas 截取当前画面
  ↓
POST /predict 上传 JPEG
  ↓
Flask 将图片传给 model(image)
  ↓
AutoShape 完成预处理、模型推理和 NMS
  ↓
results.render() 绘制检测框
  ↓
返回 JPEG 给手机显示
```

当前 `app.py` 的关键配置：

```python
WEIGHTS = (
    YOLOV5_DIR
    / "runs"
    / "train"
    / "road_yolov5s"
    / "weights"
    / "best.pt"
)

model.conf = 0.25
model.iou = 0.45
results = model(image, size=640)
```

注意：

1. 当前加载的是 `road_yolov5s/weights/best.pt`，不是 `road_yolov5s2`。
2. 道路模型以 `imgsz=960` 训练，但网页使用 `size=640` 推理，可以运行，但小裂纹和小坑槽可能更容易漏检。
3. 当前网页每点击一次只检测一张图片，还不是连续视频检测。
4. YOLOv5 自带的 `utils/flask_rest_api/restapi.py` 主要返回 JSON；自定义 `app.py` 返回画好检测框的图片，更适合手机网页。

---

## 9. 根目录主要文件

| 文件 | 用途 |
|---|---|
| `train.py` | 目标检测训练入口 |
| `detect.py` | 图片、视频、摄像头和网络流推理 |
| `val.py` | 验证模型并计算 Precision、Recall、mAP |
| `export.py` | 导出 ONNX、TensorRT、TorchScript 等格式 |
| `benchmarks.py` | 测试不同模型格式的精度和速度 |
| `hubconf.py` | PyTorch Hub 加载入口 |
| `app.py` | 自定义 Flask 手机摄像头网页 |
| `requirements.txt` | Python 运行依赖 |
| `pyproject.toml` | 项目版本、格式化和开发工具配置 |
| `README.md` | 英文项目说明 |
| `README.zh-CN.md` | 中文项目说明 |
| `yolov5s.pt` | COCO 预训练 YOLOv5s 权重 |

---

## 10. 主要目录

| 目录 | 用途 |
|---|---|
| `models/` | 网络结构、基础层、模型加载逻辑 |
| `utils/` | 数据读取、增强、损失、指标、NMS、绘图等工具 |
| `data/` | 官方数据集 YAML、超参数 YAML 和示例图片 |
| `classify/` | 图像分类任务，和普通目标检测分开 |
| `segment/` | 实例分割任务，和普通目标检测分开 |
| `runs/train/` | 每次训练的输出目录 |
| `runs/detect/` | 每次推理的输出目录 |
| `tests/` | 项目测试代码 |
| `.github/` | GitHub Actions、Issue 和 PR 配置 |
| `weights/` | 可用于集中存放模型权重 |

---

## 11. 训练输出文件

一次成功训练通常生成：

```text
runs/train/road_yolov5s/
├─ weights/
│  ├─ best.pt
│  └─ last.pt
├─ opt.yaml
├─ hyp.yaml
├─ results.csv
├─ results.png
├─ confusion_matrix.png
├─ F1_curve.png
├─ P_curve.png
├─ R_curve.png
├─ PR_curve.png
├─ labels.jpg
├─ train_batch*.jpg
└─ val_batch*_pred.jpg
```

| 文件 | 用途 |
|---|---|
| `best.pt` | 验证集 fitness 最好的权重，实际部署优先使用 |
| `last.pt` | 训练停止时最后一轮权重，适合继续训练 |
| `opt.yaml` | 本次训练的命令行参数 |
| `hyp.yaml` | 本次训练使用的超参数 |
| `results.csv` | 每个 epoch 的损失和评估指标 |
| `results.png` | 损失和评估指标曲线 |
| `confusion_matrix.png` | 各类别之间的混淆情况 |

当前道路训练目录：

```text
runs/train/road_yolov5s
runs/train/road_yolov5s2
```

第一轮记录到 epoch 69，第二轮记录到 epoch 139。两次均没有运行到配置的 150 轮，说明训练流程触发了 early stopping。

---

## 12. 建议阅读顺序

初次学习不必从头逐行阅读所有源码，建议按下面顺序：

```text
1. D:\road_yolo\data.yaml
2. train.py 的 parse_opt()、main()、train()
3. models\yolov5s.yaml
4. models\yolo.py 的 parse_model() 和 DetectionModel
5. models\common.py 中的 Conv、C3、SPPF
6. utils\dataloaders.py
7. utils\loss.py
8. val.py
9. detect.py
10. app.py 和 hubconf.py
```

理解主线时，可以一直记住这三个阶段：

```text
训练：图片 + 标签 → 模型 → 损失 → 更新权重
验证：图片 → 模型 → NMS → 与标签比较 → 计算 mAP
推理：图片 → 模型 → NMS → 画框或返回 JSON
```
