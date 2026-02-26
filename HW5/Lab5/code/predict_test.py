import argparse
import csv
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms

from src.config import VOC_CLASSES, YOLO_IMG_DIM
from src.dataset import test_data_pipelines
from src.yolo import getODmodel


# 為了讓程式碼可執行，這裡只保留您提供的函數定義，並在必要處新增邏輯

# =======================================================================
# 新增的可視化函式
# =======================================================================

# 輔助函式：根據類別名稱提供穩定的顏色 (BGR格式)
def get_color(class_name: str) -> Tuple[int, int, int]:
    # 一組預設顏色 (BGR格式)
    colors = [
        (0, 255, 0),    # 綠色
        (0, 0, 255),    # 紅色
        (255, 0, 0),    # 藍色
        (0, 255, 255),  # 黃色
        (255, 255, 0),  # 青色
        (255, 0, 255),  # 洋紅色
        (0, 165, 255),  # 橙色
        (128, 0, 128),  # 紫色
    ]
    # 使用 hash 確保同一個 class_name 每次都得到相同的顏色
    color_index = hash(class_name)
    return colors[color_index % len(colors)]


def draw_boxes(image_name: str, boxes: List[List], image_dir: Path, output_dir: Path) -> None:
    """載入圖片，繪製邊界框和標籤，並儲存可視化結果"""
    image_path = image_dir / image_name
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Warning: Could not load image for visualization: {image_path}. Skipping.")
        return

    for box in boxes:
        # box format: [class_name, prob, x1, y1, x2, y2]
        class_name, prob, x1, y1, x2, y2 = box
        
        color = get_color(class_name)
        
        # 確保坐標是整數
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
        # 繪製邊界框 (線條寬度 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # 準備標籤文字
        label = f"{class_name}: {prob:.2f}"
        
        # 獲取文字尺寸
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (w, h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        
        c1 = (x1, y1) # 邊界框左上角
        c2 = (x1 + w, y1 - h - baseline) # 標籤背景的右下角

        # 繪製標籤背景 (實心矩形)
        cv2.rectangle(img, c1, c2, color, -1)
        
        # 放置標籤文字 (黑色文字)
        cv2.putText(img, label, (c1[0], c1[1] - baseline), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
        
    # 儲存可視化圖片
    output_path = output_dir / image_name
    cv2.imwrite(str(output_path), img)


# =======================================================================
# 修改後的推論腳本
# =======================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv3 inference on the Kaggle test split.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("checkpoints/best_map_detector.pth"),
        help="Path to the trained model weights.",
    )
    parser.add_argument(
        "--test-list",
        type=Path,
        default=Path("dataset/vocall_test.txt"),
        help="File containing test image names (one per line).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("dataset/image"),
        help="Directory containing the test images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("result.csv"),
        help="Where to write the prediction CSV (matching Kaggle result format).",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size.")
    parser.add_argument("--conf-thres", type=float, default=0.3, help="Confidence threshold.")
    parser.add_argument("--nms-thres", type=float, default=0.4, help="IOU threshold for NMS.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on (cuda, cpu, or auto).",
    )
    # 🌟 新增可視化輸出目錄參數
    parser.add_argument(
        "--visualize-dir",
        type=Path,
        default='test_vis',
        help="Optional directory to save visualized images with bounding boxes.",
    )
    parser.add_argument(
        "--tta-modes",
        type=str,
        default="orig",
        help="Comma separated list of TTA modes (supported: orig,hflip). Use single 'orig' to disable.",
    )
    return parser.parse_args()


# (build_model, preprocess_image, convert_detections, write_predictions 保持不變)
def build_model(weights_path: Path, device: torch.device) -> torch.nn.Module:
    print(f"[Info] Loading model from {weights_path} on {device}...")
    # 注意: 這裡假設 getODmodel, VOC_CLASSES, YOLO_IMG_DIM, test_data_pipelines 都已定義並可匯入
    model = getODmodel(pretrained=False)
    state_dict = torch.load(weights_path, map_location=device)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        # 處理模型結構不匹配的問題
        print("RuntimeError in loading model. Attempting strict=False load...")
        print("This usually means the Backbone or Head configuration has changed.")
        model.load_state_dict(state_dict, strict=False)
        print("Loaded with strict=False. Some layers might be initialized randomly.")
    
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: Path) -> Tuple[torch.Tensor, Tuple[int, int]]:
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    orig_h, orig_w = image_bgr.shape[:2]

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    transformed = test_data_pipelines(image=image_rgb, bboxes=[], cls_labels=[])
    tensor = transformed["image"]
    return tensor, (orig_w, orig_h)


def convert_detections(
    detections: torch.Tensor,
    orig_size: Tuple[int, int],
) -> List[List]:
    orig_w, orig_h = orig_size
    boxes = []
    for detection in detections:
        # x_center, y_center, width, height, obj_conf, cls_conf, cls_idx
        x_center, y_center, width, height, obj_conf, cls_conf, cls_idx = detection.tolist()
        prob = float(obj_conf * cls_conf)

        width = max(0.0, min(width, 1.0))
        height = max(0.0, min(height, 1.0))
        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)

        x1 = (x_center - width / 2.0) * orig_w
        y1 = (y_center - height / 2.0) * orig_h
        x2 = (x_center + width / 2.0) * orig_w
        y2 = (y_center + height / 2.0) * orig_h

        x1 = int(round(max(0.0, min(x1, orig_w - 1))))
        y1 = int(round(max(0.0, min(y1, orig_h - 1))))
        x2 = int(round(max(0.0, min(x2, orig_w - 1))))
        y2 = int(round(max(0.0, min(y2, orig_h - 1))))

        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(cls_idx)
        # ⚠️ 假設 VOC_CLASSES 已經定義並可匯入
        class_name = VOC_CLASSES[class_id] 
        boxes.append([class_name, round(prob, 6), x1, y1, x2, y2])
    return boxes


def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    out = boxes.clone()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    out[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    out[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    out[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return out


def _undo_hflip(detections: List[torch.Tensor]) -> List[torch.Tensor]:
    restored = []
    for det in detections:
        if det is None:
            restored.append(det)
        else:
            det_clone = det.clone()
            det_clone[:, 0] = 1.0 - det_clone[:, 0]
            restored.append(det_clone)
    return restored


def inference_with_tta(
    model: torch.nn.Module,
    images: torch.Tensor,
    modes: List[str],
    conf_thres: float,
    nms_thres: float,
) -> List[torch.Tensor]:
    outputs_per_mode: List[List[torch.Tensor]] = []

    with torch.no_grad():
        for mode in modes:
            if mode == "orig":
                aug_images = images
            elif mode == "hflip":
                aug_images = torch.flip(images, dims=[3])
            else:
                raise ValueError(f"Unsupported TTA mode: {mode}")

            mode_detections = model.inference(aug_images, conf_thres=conf_thres, nms_thres=nms_thres)
            if mode == "hflip":
                mode_detections = _undo_hflip(mode_detections)
            outputs_per_mode.append(mode_detections)

    merged_outputs: List[torch.Tensor] = []
    batch_size = images.size(0)
    for idx in range(batch_size):
        dets = [mode_det[idx] for mode_det in outputs_per_mode if mode_det[idx] is not None]
        if not dets:
            merged_outputs.append(None)
            continue
        cat = torch.cat(dets, dim=0)
        boxes_xyxy = _xywh_to_xyxy(cat[:, :4])
        scores = cat[:, 4] * cat[:, 5]
        labels = cat[:, 6]
        keep = batched_nms(boxes_xyxy, scores, labels, nms_thres)
        merged_outputs.append(cat[keep])
    return merged_outputs


def process_batch(
    model: torch.nn.Module,
    batch_tensors: List[torch.Tensor],
    batch_meta: List[Tuple[str, Tuple[int, int]]],
    device: torch.device,
    conf_thres: float,
    nms_thres: float,
    # 🌟 新增可視化參數
    visualize_dir: Path = None, 
    image_dir: Path = None,
    tta_modes: List[str] = None,
) -> List[Tuple[str, str]]:
    images = torch.stack(batch_tensors).to(device)
    if tta_modes and not (len(tta_modes) == 1 and tta_modes[0] == "orig"):
        detections = inference_with_tta(model, images, tta_modes, conf_thres, nms_thres)
    else:
        with torch.no_grad():
            detections = model.inference(images, conf_thres=conf_thres, nms_thres=nms_thres)

    batch_results: List[Tuple[str, str]] = []
    for det, (name, orig_size) in zip(detections, batch_meta):
        if det is None:
            boxes = []
            prediction_list = "[]"
        else:
            boxes = convert_detections(det.cpu(), orig_size)
            prediction_list = str(boxes)
        
        batch_results.append((name, prediction_list))

        # 🌟 如果指定了可視化目錄，則繪圖
        if visualize_dir is not None:
            draw_boxes(name, boxes, image_dir, visualize_dir)
            
    return batch_results


def run_inference(args: argparse.Namespace) -> None:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    image_dir = args.images_dir
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    # 🌟 處理可視化目錄
    visualize_dir = args.visualize_dir
    if visualize_dir is not None:
        visualize_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Info] Saving visualized images to: {visualize_dir}")

    with args.test_list.open() as f:
        image_names = [line.strip() for line in f if line.strip()]

    model = build_model(args.weights, device)

    results = []
    batch_tensors: List[torch.Tensor] = []
    batch_meta: List[Tuple[str, Tuple[int, int]]] = []

    tta_modes = [mode.strip() for mode in args.tta_modes.split(",") if mode.strip()]
    if not tta_modes:
        tta_modes = ["orig"]
    if len(tta_modes) == 1 and tta_modes[0] == "orig":
        print("[Info] Running inference without TTA.")
    else:
        print(f"[Info] Running inference with TTA modes: {tta_modes}")

    # 輔助函式，用於呼叫 process_batch 並傳遞可視化參數
    def run_process_batch(tensors, meta):
        return process_batch(
            model,
            tensors,
            meta,
            device,
            args.conf_thres,
            args.nms_thres,
            visualize_dir=visualize_dir,
            image_dir=image_dir,
            tta_modes=tta_modes,
        )

    for name in image_names:
        image_path = image_dir / name
        tensor, orig_size = preprocess_image(image_path)
        batch_tensors.append(tensor)
        batch_meta.append((name, orig_size))

        if len(batch_tensors) == args.batch_size:
            results.extend(run_process_batch(batch_tensors, batch_meta))
            batch_tensors.clear()
            batch_meta.clear()

    if batch_tensors:
        results.extend(run_process_batch(batch_tensors, batch_meta))

    write_predictions(args.output, results)


def write_predictions(output_path: Path, predictions: List[Tuple[str, str]]) -> None:
    with output_path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["id", "prediction_list"])
        for image_name, prediction_list in predictions:
            writer.writerow([image_name, prediction_list])


if __name__ == "__main__":
    run_inference(parse_args())
