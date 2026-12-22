"""生成人工标注（边界框 + 人物掩码）与可视化检查图。

边界框由人工在 3 倍放大网格图上逐图框选；人物掩码以人工框为初始矩形，
用 GrabCut 迭代精修后人工检查，输出 PNG 掩码与叠加预览图。
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ANNO = ROOT / "annotations"
MASKS = ANNO / "masks"
PREVIEW = ANNO / "preview"

# 人工标注的边界框 [x1, y1, x2, y2]
GT_BOXES = {
    "fashion_1.jpg": [
        {"label": "person", "box": [57, 14, 151, 246]},
    ],
    "fashion_2.jpg": [
        {"label": "person", "box": [76, 45, 152, 256]},
        {"label": "handbag", "box": [68, 172, 100, 228]},
    ],
    "fashion_3.jpg": [
        {"label": "person", "box": [60, 22, 148, 258]},
    ],
    "fashion_4.jpg": [
        {"label": "person", "box": [72, 2, 142, 236]},
    ],
    "fashion_5.jpg": [
        {"label": "person", "box": [130, 70, 382, 404]},
        {"label": "handbag", "box": [243, 282, 335, 348]},
    ],
}


def grabcut_mask(image_bgr, box):
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    rect = (max(1, x1), max(1, y1), max(2, x2 - x1), max(2, y2 - y1))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, mask, rect, bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    person = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
    kernel = np.ones((3, 3), np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, kernel, iterations=2)
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, kernel, iterations=1)
    # 只保留与框中心相连的最大连通域，去掉背景误检
    num, labels, stats, _ = cv2.connectedComponentsWithStats(person, 8)
    if num > 1:
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        best, best_area = 0, -1
        for idx in range(1, num):
            area = stats[idx, cv2.CC_STAT_AREA]
            if area > best_area and labels[cy, cx] != 0 and labels[cy, cx] == idx:
                best, best_area = idx, area
        if best == 0:
            for idx in range(1, num):
                area = stats[idx, cv2.CC_STAT_AREA]
                if area > best_area:
                    best, best_area = idx, area
        person = np.where(labels == best, 255, 0).astype("uint8")
    return person


def main():
    MASKS.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    coco = {
        "info": {"description": "时尚图像服装检测与解析演示系统 人工标注", "version": "1.0"},
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "fashion"},
            {"id": 2, "name": "handbag", "supercategory": "fashion"},
        ],
    }
    labelme_dir = ANNO / "labelme"
    labelme_dir.mkdir(exist_ok=True)
    ann_id = 1

    for name, items in GT_BOXES.items():
        path = EXAMPLES / name
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        image_id = len(coco["images"]) + 1
        person_mask_total = np.zeros((h, w), np.uint8)
        labelme_shapes = []

        for item in items:
            x1, y1, x2, y2 = item["box"]
            bw, bh = x2 - x1, y2 - y1
            coco["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": 1 if item["label"] == "person" else 2,
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            ann_id += 1
            labelme_shapes.append({
                "label": item["label"],
                "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {},
            })
            if item["label"] == "person":
                person_mask_total = np.maximum(person_mask_total, grabcut_mask(image, item["box"]))

        coco["images"].append({
            "id": image_id,
            "file_name": name,
            "width": w,
            "height": h,
            "person_mask": f"masks/{path.stem}_person.png",
        })

        cv2.imwrite(str(MASKS / f"{path.stem}_person.png"), person_mask_total)
        (labelme_dir / f"{path.stem}.json").write_text(json.dumps({
            "version": "5.2.1",
            "flags": {},
            "shapes": labelme_shapes,
            "imagePath": name,
            "imageData": None,
            "imageHeight": h,
            "imageWidth": w,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        # 检查图：原图 + 框 + 掩码轮廓
        vis = image.copy()
        for item in items:
            x1, y1, x2, y2 = item["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 120), 1)
            cv2.putText(vis, item["label"], (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 80), 1, cv2.LINE_AA)
        contours, _ = cv2.findContours(person_mask_total, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 60, 60), 1)
        overlay = vis.copy()
        overlay[person_mask_total > 0] = (0.5 * overlay[person_mask_total > 0]
                                          + 0.5 * np.array([80, 200, 255])).astype(np.uint8)
        scale = 3 if w < 300 else 2
        preview = cv2.resize(overlay, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(PREVIEW / f"{path.stem}_anno.png"), preview)
        ratio = float((person_mask_total > 0).mean())
        print(f"{name}: GT person mask ratio {ratio:.4f}, boxes {len(items)}")

    (ANNO / "instances.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", ANNO / "instances.json")


if __name__ == "__main__":
    main()
