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

本地 Git 仓库已初始化并完成首次提交。若在本机继续推送，执行：

```bash
cd fashion-detection-parsing-demo
git remote add origin https://github.com/1xixixixixi/fashion-detection-parsing-demo.git
git branch -M main
git push -u origin main
```

若提示登录，使用 GitHub 账号完成浏览器授权即可。推送成功后，将仓库链接填入课程论文和答辩 PPT。

## 目录结构

```text
examples/       测试图片
results/        输出结果和统计文件
assets/         论文用流程图与结果拼图
detect_and_parse.py
requirements.txt
README.md
```
