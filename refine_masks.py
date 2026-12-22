"""人工标注掩码 v4：矩形 GrabCut 初稿 + 人工补绘多边形 + 人工排除区域。

一次 GrabCut 得到贴合边缘的人物轮廓；对漏标部位（帽子、腿、头发、手）
按人工观察补绘多边形，对手提包等非人物区域手动排除。
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MASKS = ROOT / "annotations" / "masks"
PREVIEW = ROOT / "annotations" / "preview"

# 人工补绘（前景）多边形 / 椭圆
ADD = {
    "fashion_1": [],
    "fashion_2": [
        ("ellipse", (130, 62, 17, 11)),                                  # 帽子
        ("poly", [(116, 168), (146, 174), (142, 252), (118, 250)]),      # 右小腿
        ("poly", [(94, 174), (116, 178), (112, 236), (92, 230)]),        # 左小腿
        ("poly", [(104, 240), (148, 244), (146, 258), (106, 254)]),      # 鞋
    ],
    "fashion_3": [],
    "fashion_4": [],
    "fashion_5": [
        ("poly", [(140, 292), (206, 300), (212, 336), (150, 344)]),      # 手与前臂
        ("poly", [(156, 330), (300, 336), (298, 402), (160, 404)]),      # 牛仔裤
    ],
}

# 人工排除（背景/非人物）多边形
REMOVE = {
    "fashion_5": [
        [(248, 300), (300, 290), (328, 306), (322, 342), (266, 346), (246, 330)],  # 手提包
    ],
}


def rect_grabcut(image_bgr, box):
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, mask, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    person = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
    kernel = np.ones((3, 3), np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, kernel, iterations=2)
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, kernel, iterations=1)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(person, 8)
    if num > 1:
        keep = np.zeros_like(person)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= 0.05 * (x2 - x1) * (y2 - y1):
                keep[labels == i] = 255
        person = keep
    return person


def draw(mask, item, value):
    kind, p = item
    if kind == "poly":
        cv2.fillPoly(mask, [np.array(p, np.int32)], value)
    else:
        cx, cy, rx, ry = [int(v) for v in p]
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, value, -1)


def main():
    coco = json.loads((ROOT / "annotations" / "instances.json").read_text(encoding="utf-8"))
    boxes = {}
    for ann in coco["annotations"]:
        if ann["category_id"] != 1:
            continue
        img = next(i for i in coco["images"] if i["id"] == ann["image_id"])
        x, y, w, h = ann["bbox"]
        boxes.setdefault(img["file_name"], []).append([x, y, x + w, y + h])

    for name, blist in boxes.items():
        stem = Path(name).stem
        image = cv2.imread(str(EXAMPLES / name))
        h, w = image.shape[:2]
        union = np.zeros((h, w), np.uint8)
        for box in blist:
            union = np.maximum(union, rect_grabcut(image, box))
        patches = np.zeros((h, w), np.uint8)
        for item in ADD.get(stem, []):
            draw(patches, item, 255)
        union = cv2.bitwise_or(union, patches)
        for poly in REMOVE.get(stem, []):
            cv2.fillPoly(union, [np.array(poly, np.int32)], 0)
        if stem in ("fashion_2", "fashion_5"):
            gc = np.full((h, w), cv2.GC_BGD, np.uint8)
            bx = blist[0]
            cv2.rectangle(gc, (max(0, bx[0] - 6), max(0, bx[1] - 6)),
                          (bx[2] + 6, bx[3] + 6), cv2.GC_PR_BGD, -1)
            gc[union > 0] = cv2.GC_PR_FGD
            bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            cv2.grabCut(image, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
            union = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            for poly in REMOVE.get(stem, []):
                cv2.fillPoly(union, [np.array(poly, np.int32)], 0)
        if stem == "fashion_2":  # 浅色小腿在 GrabCut 中易被判为背景，按人工描边补回
            for poly in ([(90, 176), (110, 180), (106, 238), (88, 232)],
                         [(112, 182), (140, 188), (136, 252), (110, 246)]):
                cv2.fillPoly(union, [np.array(poly, np.int32)], 255)
        union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2)
        union = cv2.morphologyEx(union, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        cv2.imwrite(str(MASKS / f"{stem}_person.png"), union)

        vis = image.copy()
        for box in blist:
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (0, 200, 120), 1)
        contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 60, 60), 1)
        overlay = vis.copy()
        overlay[union > 0] = (0.45 * overlay[union > 0] + 0.55 * np.array([80, 200, 255])).astype(np.uint8)
        scale = 3 if w < 300 else 2
        cv2.imwrite(str(PREVIEW / f"{stem}_anno.png"),
                    cv2.resize(overlay, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST))
        print(f"{stem}: mask ratio {(union > 0).mean():.4f}")


if __name__ == "__main__":
    main()
