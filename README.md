# 基于预训练模型的时尚图像服装检测与解析演示系统

## 项目说明

本项目使用 PyTorch 和 torchvision 提供的预训练模型，对时尚图片进行服装相关目标检测和人物区域分割，并将检测框、分割掩码与原图叠加输出。

需要注意：Faster R-CNN 使用 COCO 类别，可识别 `person`、`handbag`、`tie` 等类别；DeepLabV3 同样使用 COCO/PASCAL 风格类别，本项目主要输出人物区域。它们不能直接输出上衣、裤子、裙子等细粒度服装类别。若要完成真正的服装部件解析，需要使用 LIP、DeepFashion 等服装解析数据进行微调或更换专用分割模型。

## 运行环境

- Python 3.9+
- PyTorch 2.0+
- torchvision 0.15+
- CPU 或 NVIDIA GPU

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用步骤

1. 将待处理图片放入 `examples/`。
2. 运行：

```bash
python detect_and_parse.py --input examples --output results --confidence 0.5
```

3. 查看 `results/` 中的结果图和 `summary.json`。

## 输出说明

每张图片生成一张三联图：

- Original：原始图片；
- Detection：Faster R-CNN 检测框和置信度；
- Person mask + boxes：DeepLabV3 人物区域掩码与检测框叠加。

## 结果截图

### 5 张测试图结果总览

![5张测试图检测与分割结果总览](assets/representative_results.jpg)

### 典型结果一：街拍人物与配饰检测

![fashion_2检测与人物掩码结果](results/fashion_2_result.jpg)

### 典型结果二：坐姿时尚图片主体分割

![fashion_5检测与人物掩码结果](results/fashion_5_result.jpg)

在当前 CPU 环境下，5 张测试图片的平均推理耗时约为 9.022 秒/张。详细统计见 `results/summary.json`。

| 图片 | 检测目标数 | 人物掩码占比 | 耗时/s |
|---|---:|---:|---:|
| fashion_1.jpg | 2 | 22.92% | 9.927 |
| fashion_2.jpg | 2 | 17.07% | 8.502 |
| fashion_3.jpg | 1 | 25.66% | 9.202 |
| fashion_4.jpg | 2 | 21.20% | 9.353 |
| fashion_5.jpg | 2 | 22.56% | 8.127 |

## GitHub 仓库

公开仓库地址：

<https://github.com/1xixixixixi/fashion-detection-parsing-demo>

克隆仓库：

```bash
git clone https://github.com/1xixixixixi/fashion-detection-parsing-demo.git
cd fashion-detection-parsing-demo
```

仓库已包含测试图片、运行结果和统计文件，可直接查看 `results/` 中的输出。


## 人工标注与定量评估

为说明系统的实际精度，小组对 5 张测试图片做了人工标注，并在同一批图片上计算了检测与分割指标。

### 标注内容

- **边界框**：人工在 3 倍放大的坐标网格图上逐图框选，类别为 `person` 与 `handbag`，坐标写在 `tools/make_annotations.py` 的 `GT_BOXES` 中，并导出为 COCO 格式 `annotations/instances.json` 与 labelme 格式 `annotations/labelme/*.json`。
- **人物掩码**：以人工框为初始矩形运行 GrabCut 得到初稿，再逐张检查，对漏标的帽子、头发、小腿、手部补绘多边形，对手提包等非人物区域手工排除，结果保存为 `annotations/masks/*_person.png`。

### 评价口径

- 检测只评估 `person` 类别：预测框按置信度从高到低与人工框贪心匹配，IoU ≥ 0.5 记为命中（TP），未匹配的预测框为误检（FP），未匹配的人工框为漏检（FN）。
- 分割用人工掩码与预测掩码的像素 IoU 衡量，同时给出像素级精确率与召回率。
- 测试图片仅 5 张、人工人物框共 5 个，样本量不足以计算 AP/mAP，因此只报告 Precision、Recall、F1 与掩码 IoU。

### 评估结果

| 指标 | 结果 |
|---|---|
| person 精确率 | 71.4%（5 TP / 7 个预测框） |
| person 召回率 | 100%（5/5，无漏检） |
| F1 | 0.833 |
| 人物掩码平均 IoU | 0.739（单图 0.569–0.816） |
| 误检来源 | 同一人物上的重复框 2 个（fashion_1、fashion_4） |

逐图结果见 `results/eval_metrics.json`，完整数据如下：

| 图片 | 人工人物框 | 预测人物框 | TP | FP | 掩码 IoU |
|---|---:|---:|---:|---:|---:|
| fashion_1 | 1 | 2 | 1 | 1 | 0.816 |
| fashion_2 | 1 | 1 | 1 | 0 | 0.569 |
| fashion_3 | 1 | 1 | 1 | 0 | 0.799 |
| fashion_4 | 1 | 2 | 1 | 1 | 0.743 |
| fashion_5 | 1 | 1 | 1 | 0 | 0.771 |

### 复现评估

```bash
python tools/make_annotations.py   # 生成人工框与初版人物掩码
python tools/refine_masks.py       # 掩码二次精修（补绘与排除）
python tools/predict_masks.py      # 保存 DeepLabV3 预测掩码
python tools/evaluate.py           # 计算 P/R/F1 与掩码 IoU，输出 results/eval_metrics.json
```

说明：样本只有 5 张，上述数值用于验证评估流程可运行、结果可复核，不代表数据集级精度。

## 目录结构

```text
examples/                 测试图片
results/                  输出结果、summary.json 与 eval_metrics.json
results/pred_masks/       DeepLabV3 预测人物掩码
assets/                   论文用流程图与结果拼图
annotations/              人工标注（instances.json、labelme/、masks/、preview/）
tools/                    标注生成与指标评估脚本
detect_and_parse.py
requirements.txt
README.md
```
