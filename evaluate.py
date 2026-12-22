"""定量评估：person 检测 Precision/Recall（IoU>=0.5 贪心匹配）+ 人物分割 IoU。

输入：
  annotations/instances.json   人工标注真值（边界框）
  annotations/masks/*.png      人工标注人物掩码
  results/summary.json         模型检测结果（label/score/box）
  results/pred_masks/*.png     模型预测人物掩码
输出：
  results/eval_metrics.json
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IOU_THR = 0.5


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def evaluate_detection(gts, preds):
    tp = fp = fn = 0
    details = []
    used = set()
    for pred in sorted(preds, key=lambda d: d["score"], reverse=True):
        best_iou, best_idx = 0.0, -1
        for idx, gt in enumerate(gts):
            if idx in used:
                continue
            iou = box_iou(pred["box"], gt)
            if iou > best_iou:
                best_iou, best_idx = iou, idx
        hit = best_iou >= IOU_THR
        if hit:
            used.add(best_idx)
            tp += 1
        else:
            fp += 1
        details.append({"score": round(pred["score"], 3), "best_iou": round(best_iou, 3),
                        "match": bool(hit)})
    fn = len(gts) - len(used)
    return tp, fp, fn, details


def main():
    coco = json.loads((ROOT / "annotations" / "instances.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    preds_by_image = {r["image"]: r["detections"] for r in summary["records"]}

    gt_boxes = {}
    for ann in coco["annotations"]:
        img = next(i for i in coco["images"] if i["id"] == ann["image_id"])
        x, y, w, h = ann["bbox"]
        gt_boxes.setdefault((img["file_name"], ann["category_id"]), []).append([x, y, x + w, y + h])

    per_image = []
    tp_sum = fp_sum = fn_sum = 0
    ious = []
    for img in coco["images"]:
        name = img["file_name"]
        stem = Path(name).stem
        gts = gt_boxes.get((name, 1), [])
        preds = [d for d in preds_by_image.get(name, []) if d["label"] == "person"]
        tp, fp, fn, det = evaluate_detection(gts, preds)
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn

        gt_mask = np.array(Image.open(ROOT / "annotations" / "masks" / f"{stem}_person.png")) > 0
        pr_mask = np.array(Image.open(ROOT / "results" / "pred_masks" / f"{stem}_person.png")) > 0
        inter = np.logical_and(gt_mask, pr_mask).sum()
        union = np.logical_or(gt_mask, pr_mask).sum()
        iou = float(inter / union) if union else 0.0
        ious.append(iou)
        per_image.append({
            "image": name,
            "gt_person": len(gts),
            "pred_person": len(preds),
            "tp": tp, "fp": fp, "fn": fn,
            "detection_ap_detail": det,
            "mask_iou": round(iou, 4),
            "mask_pixel_precision": round(float(inter / pr_mask.sum()), 4) if pr_mask.sum() else 0.0,
            "mask_pixel_recall": round(float(inter / gt_mask.sum()), 4) if gt_mask.sum() else 0.0,
        })

    precision = tp_sum / (tp_sum + fp_sum) if tp_sum + fp_sum else 0.0
    recall = tp_sum / (tp_sum + fn_sum) if tp_sum + fn_sum else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics = {
        "eval_protocol": {
            "images": len(per_image),
            "iou_threshold": IOU_THR,
            "detection_classes": "person（handbag 仅作辅助观察，不计入 P/R 分母）",
            "mask_metric": "GT 人物掩码与预测人物掩码的像素 IoU",
            "note": "样本量 5 张，仅用于验证流程与演示，不代表数据集级精度（mAP）",
        },
        "detection": {
            "tp": tp_sum, "fp": fp_sum, "fn": fn_sum,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "segmentation": {
            "mean_iou": round(float(np.mean(ious)), 4),
            "min_iou": round(float(np.min(ious)), 4),
            "max_iou": round(float(np.max(ious)), 4),
        },
        "per_image": per_image,
    }
    (ROOT / "results" / "eval_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("detection", "segmentation")}, ensure_ascii=False, indent=2))
    for r in per_image:
        print(f"{r['image']}: GT {r['gt_person']} pred {r['pred_person']} TP{r['tp']} FP{r['fp']} FN{r['fn']} "
              f"maskIoU {r['mask_iou']} P {r['mask_pixel_precision']} R {r['mask_pixel_recall']}")


if __name__ == "__main__":
    main()
