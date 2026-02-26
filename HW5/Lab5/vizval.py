#!/usr/bin/env python3
"""
Visualize YOLO validation predictions vs. ground truth on ORIGINAL image size.
- Loads model weights
- Reads a validation list file (VOC-style: one image file name followed by N * 5 numbers per box: x1 y1 x2 y2 cls)
- Runs inference and draws:
    * GT boxes: green solid
    * Pred boxes: blue solid with score and best IoU to any GT
- Saves annotated images to an output folder.

Usage:
  python viz_val.py \
    --weights checkpoints/best_detector.pth \
    --val-list dataset/vocall_val.txt \
    --images-dir dataset/image \
    --out-dir vis_val \
    --num 8 \
    --conf-thres 0.30 \
    --nms-thres 0.40 

Notes:
- This script mirrors your Kaggle inference pipeline (predict_test.py) for consistency.
- If your weights are saved with DataParallel (keys start with 'module.'), we remove that prefix automatically.
"""

import argparse
from pathlib import Path
import random
import cv2
import numpy as np
import torch

from src.config import VOC_CLASSES, YOLO_IMG_DIM
from src.yolo import getODmodel

# We avoid importing dataset/albumentations here to keep dependencies minimal.
# Instead we implement a small image preprocessor compatible with your test pipeline.


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize YOLO val predictions vs GT")
    p.add_argument("--weights", type=Path, default=Path("checkpoints/best_map_detector.pth"))
    p.add_argument("--val-list", type=Path, default=Path("dataset/vocall_val.txt"))
    p.add_argument("--images-dir", type=Path, default=Path("dataset/image"))
    p.add_argument("--out-dir", type=Path, default=Path("vis_val"))
    p.add_argument("--num", type=int, default=8, help="How many images to visualize")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--conf-thres", type=float, default=0.50)
    p.add_argument("--nms-thres", type=float, default=0.50)
    return p.parse_args()


def set_device(device_flag: str) -> torch.device:
    if device_flag == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_flag)


def build_model(weights: Path, device: torch.device) -> torch.nn.Module:
    model = getODmodel(pretrained=False)
    state_dict = torch.load(weights, map_location=device)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        # Remove 'module.' prefix if present
        new_sd = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        model.load_state_dict(new_sd, strict=False)
    model.to(device).eval()
    return model


def preprocess_image(image_bgr: np.ndarray) -> torch.Tensor:
    """Resize to YOLO_IMG_DIM and normalize to [0,1], HWC->CHW.
    (Matches your test_data_pipelines basic behavior: Resize + Normalize + ToTensor)
    """
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (YOLO_IMG_DIM, YOLO_IMG_DIM), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # CHW
    tensor = torch.from_numpy(img).float()
    return tensor


def convert_detections(det_tensor: torch.Tensor, orig_w: int, orig_h: int, conf_thres: float):
    """Convert (xc,yc,w,h in 0..1) to pixel xyxy on original size; returns list of entries.
    Output format: [class_name, score, x1, y1, x2, y2]
    """
    boxes = []
    if det_tensor is None or (isinstance(det_tensor, torch.Tensor) and det_tensor.numel() == 0):
        return boxes
    arr = det_tensor.detach().cpu().numpy()
    for (xc, yc, w, h, obj_c, cls_c, cls_idx) in arr:
        score = float(obj_c) * float(cls_c)
        if score < conf_thres:
            continue
        w = min(max(float(w), 0.0), 1.0)
        h = min(max(float(h), 0.0), 1.0)
        xc = min(max(float(xc), 0.0), 1.0)
        yc = min(max(float(yc), 0.0), 1.0)
        x1 = int(round(max(0.0, min((xc - w/2.0)*orig_w, orig_w - 1))))
        y1 = int(round(max(0.0, min((yc - h/2.0)*orig_h, orig_h - 1))))
        x2 = int(round(max(0.0, min((xc + w/2.0)*orig_w, orig_w - 1))))
        y2 = int(round(max(0.0, min((yc + h/2.0)*orig_h, orig_h - 1))))
        if x2 <= x1 or y2 <= y1:
            continue
        class_name = VOC_CLASSES[int(cls_idx)]
        boxes.append([class_name, score, x1, y1, x2, y2])
    return boxes


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / ua if ua > 0 else 0.0


def parse_val_list(val_list: Path):
    """
    VOC-style lines:
      <filename> x1 y1 x2 y2 cls  x1 y1 x2 y2 cls  ...
    Returns: list of dicts: { 'filename': str, 'boxes': [(x1,y1,x2,y2), ...], 'labels': [int,...] }
    """
    items = []
    with val_list.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            fname = parts[0]
            rest = parts[1:]
            boxes, labels = [], []
            for i in range(0, len(rest), 5):
                x1 = float(rest[i+1-1])  # shift to 0-based: i -> i, but keep clarity
                y1 = float(rest[i+2-1])
                x2 = float(rest[i+3-1])
                y2 = float(rest[i+4-1])
                c = int(rest[i+5-1])
                boxes.append((x1, y1, x2, y2))
                labels.append(c)
            items.append({"filename": fname, "boxes": boxes, "labels": labels})
    return items


def draw_vis(image_bgr: np.ndarray, gt_boxes, gt_labels, preds):
    """
    Draw GT (green) and Pred (blue). Also annotate best IoU for each pred.
    """
    img = image_bgr.copy()
    # GT boxes
    for (x1, y1, x2, y2), cls in zip(gt_boxes, gt_labels):
        cls_name = VOC_CLASSES[int(cls)] if int(cls) < len(VOC_CLASSES) else str(int(cls))
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(img, f"GT:{cls_name}", (int(x1), max(0, int(y1)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    # Pred boxes
    gt_array = [(int(x1), int(y1), int(x2), int(y2)) for (x1,y1,x2,y2) in gt_boxes]
    for (cls_name, score, x1, y1, x2, y2) in preds:
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        # best IoU
        best_iou = 0.0
        for g in gt_array:
            best_iou = max(best_iou, iou_xyxy((x1,y1,x2,y2), g))
        cv2.putText(img, f"PD:{cls_name} {score:.2f} IoU~{best_iou:.2f}", (x1, min(img.shape[0]-2, y1+14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1, cv2.LINE_AA)
    return img


def main():
    args = parse_args()
    random.seed(args.seed)
    device = set_device(args.device)

    # Build model
    print(f"[Info] Loading model from {args.weights} on {device} ...")
    model = build_model(args.weights, device)

    # Read val list
    if not args.val_list.exists():
        raise FileNotFoundError(f"Validation list not found: {args.val_list}")
    items = parse_val_list(args.val_list)
    if len(items) == 0:
        raise RuntimeError(f"No items parsed from {args.val_list}")

    # Sample images
    num = min(args.num, len(items))
    picks = random.sample(items, k=num)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for it in picks:
        img_path = args.images_dir / it["filename"]
        if not img_path.exists():
            print(f"[Warn] Missing image: {img_path}")
            continue
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            print(f"[Warn] Cannot read image: {img_path}")
            continue
        orig_h, orig_w = image_bgr.shape[:2]

        # Inference
        tensor = preprocess_image(image_bgr).unsqueeze(0).to(device)
        with torch.no_grad():
            det = model.inference(tensor, conf_thres=args.conf_thres, nms_thres=args.nms_thres)[0]
        preds = convert_detections(det, orig_w, orig_h, conf_thres=args.conf_thres)

        # Draw
        out_img = draw_vis(image_bgr, it["boxes"], it["labels"], preds)
        out_name = f"vis_{Path(it['filename']).stem}.jpg"
        out_path = args.out_dir / out_name
        cv2.imwrite(str(out_path), out_img)
        print(f"[Save] {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
