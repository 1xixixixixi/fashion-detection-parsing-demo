"""用 DeepLabV3 重新推理，保存每个测试图的预测人物掩码，供评估脚本计算 IoU。"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
from torchvision.transforms.functional import to_tensor

PERSON_CLASS_ID = 15
ROOT = Path(__file__).resolve().parents[1]


def main():
    out_dir = ROOT / "results" / "pred_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).to(device).eval()

    records = {}
    for path in sorted((ROOT / "examples").iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        image = Image.open(path).convert("RGB")
        tensor = to_tensor(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            out = model(tensor)["out"][0]
        mask = out.argmax(0).cpu().numpy().astype(np.uint8)
        person = (mask == PERSON_CLASS_ID).astype(np.uint8) * 255
        Image.fromarray(person).save(out_dir / f"{path.stem}_person.png")
        records[path.name] = round(float((person > 0).mean()), 4)
        print(path.name, records[path.name])

    (out_dir / "pred_ratios.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
