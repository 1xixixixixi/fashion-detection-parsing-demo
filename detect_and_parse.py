import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
from torchvision.transforms.functional import to_tensor


FASHION_RELATED_IDS = {
    1: "person",
    27: "backpack",
    28: "umbrella",
    31: "handbag",
    32: "tie",
    33: "suitcase",
    44: "bottle",
}

# DeepLabV3 的 COCO/PASCAL 风格类别中，15 为 person。
PERSON_CLASS_ID = 15


def load_models(device):
    det_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    seg_weights = DeepLabV3_ResNet50_Weights.DEFAULT

    detector = fasterrcnn_resnet50_fpn(weights=det_weights).to(device).eval()
    segmenter = deeplabv3_resnet50(weights=seg_weights).to(device).eval()
    categories = det_weights.meta["categories"]
    return detector, segmenter, categories


def draw_detections(image, predictions, categories, confidence_threshold):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(14, image.width // 45))
    except OSError:
        font = ImageFont.load_default()

    kept = []
    boxes = predictions[0]["boxes"].cpu().numpy()
    scores = predictions[0]["scores"].cpu().numpy()
    labels = predictions[0]["labels"].cpu().numpy()

    for box, score, label_id in zip(boxes, scores, labels):
        if score < confidence_threshold or int(label_id) not in FASHION_RELATED_IDS:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        name = categories[int(label_id)]
        text = f"{name}: {score:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 120), width=max(2, image.width // 250))
        text_bbox = draw.textbbox((x1, max(0, y1 - 22)), text, font=font)
        draw.rectangle(text_bbox, fill=(0, 120, 80))
        draw.text((x1 + 3, max(0, y1 - 21)), text, fill=(255, 255, 255), font=font)
        kept.append({"label": name, "score": float(score), "box": [x1, y1, x2, y2]})
    return result, kept


def colorize_mask(mask):
    colored = plt.get_cmap("tab20")(mask % 20)[:, :, :3]
    return (colored * 255).astype(np.uint8)


def overlay_segmentation(image, mask):
    image_np = np.asarray(image).astype(np.float32)
    colored = colorize_mask(mask)
    foreground = mask != 0
    blended = image_np.copy()
    blended[foreground] = 0.55 * image_np[foreground] + 0.45 * colored[foreground]
    return Image.fromarray(blended.astype(np.uint8))


def overlay_person_contour(image, person_mask):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    ys, xs = np.where(person_mask)
    if len(xs) == 0:
        return result
    # 用像素点描边，避免依赖额外的 OpenCV 轮廓接口。
    for x, y in zip(xs[::2], ys[::2]):
        draw.point((int(x), int(y)), fill=(255, 210, 80))
    return result


def process_image(path, detector, segmenter, categories, device, confidence_threshold):
    image = Image.open(path).convert("RGB")
    tensor = to_tensor(image).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.inference_mode():
        det_output = detector(tensor)
        seg_output = segmenter(tensor)["out"][0]
    elapsed = time.perf_counter() - start

    det_image, detections = draw_detections(
        image, det_output, categories, confidence_threshold
    )

    mask = seg_output.argmax(0).cpu().numpy().astype(np.uint8)
    seg_image = overlay_segmentation(image, mask)

    # 检测框叠加在分割结果上，便于同时观察位置与人物区域。
    combined = seg_image.copy()
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(14, image.width // 45))
    except OSError:
        font = ImageFont.load_default()
    for item in detections:
        x1, y1, x2, y2 = item["box"]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 92, 92), width=max(2, image.width // 250))
        draw.text((x1 + 3, max(0, y1 - 21)), f"{item['label']}: {item['score']:.2f}", fill=(255, 255, 255), font=font)

    person_ratio = float((mask == PERSON_CLASS_ID).mean())
    unique_classes = sorted(int(v) for v in np.unique(mask) if v != 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    for ax, img, title in [
        (axes[0], image, "Original"),
        (axes[1], det_image, "Detection"),
        (axes[2], combined, "Person mask + boxes"),
    ]:
        ax.imshow(img)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    output_path = path.parent.parent / "results" / f"{path.stem}_result.jpg"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "image": path.name,
        "output": output_path.name,
        "elapsed_seconds": round(elapsed, 3),
        "detection_count": len(detections),
        "detections": detections,
        "person_mask_ratio": round(person_ratio, 4),
        "segmentation_classes": unique_classes,
    }


def main():
    parser = argparse.ArgumentParser(description="Fashion image detection and person-region segmentation demo")
    parser.add_argument("--input", default="examples", help="输入图片目录")
    parser.add_argument("--output", default="results", help="结果输出目录")
    parser.add_argument("--confidence", type=float, default=0.5, help="检测置信度阈值")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, segmenter, categories = load_models(device)

    images = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not images:
        raise FileNotFoundError(f"未在 {input_dir} 找到图片")

    records = []
    for path in images:
        print(f"Processing {path.name} ...")
        records.append(process_image(
            path, detector, segmenter, categories, device, args.confidence
        ))

    summary = {
        "device": str(device),
        "image_count": len(records),
        "mean_elapsed_seconds": round(
            sum(r["elapsed_seconds"] for r in records) / len(records), 3
        ),
        "records": records,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
