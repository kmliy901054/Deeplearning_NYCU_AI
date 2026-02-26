import os
import random
import multiprocessing as mp

import cv2
import numpy as np
import torch
import torch.utils.data as DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.config import (
    VOC_IMG_MEAN,
    VOC_IMG_STD,
    YOLO_IMG_DIM,
    ANCHORS,
    GRID_SIZES,
)


# ============================================================
# 基礎 Augmentation Pipelines
# ============================================================

test_data_pipelines = A.Compose([
    A.Resize(height=YOLO_IMG_DIM, width=YOLO_IMG_DIM),
    A.Normalize(mean=VOC_IMG_MEAN, std=VOC_IMG_STD),
    ToTensorV2(),
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['cls_labels'])
)


train_data_pipelines = A.Compose([
    # --- 幾何變換 ---
    A.HorizontalFlip(p=0.5),
    A.Affine(
        translate_percent={'x': (-0.1, 0.1), 'y': (-0.1, 0.1)},
        scale=(0.9, 1.1),
        rotate=(-15, 15),
        p=0.5,
        border_mode=cv2.BORDER_CONSTANT,
        fill=0
    ),

    # --- 色彩變換 ---
    A.OneOf([
        A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.1),
        A.RandomGamma(gamma_limit=(80, 120)),
        A.CLAHE(clip_limit=2.0),
    ], p=0.4),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
    A.MotionBlur(p=0.1),
    A.MedianBlur(blur_limit=3, p=0.1),

    # --- 灰階 / 正則化 ---
    A.ToGray(p=0.05),
    A.CoarseDropout(
        num_holes_range=(2, 4),
        hole_height_range=(0.02, 0.05),
        hole_width_range=(0.02, 0.05),
        fill=0,
        p=0.15,
        bbox_safe=True,
    ),

], bbox_params=A.BboxParams(
    format='pascal_voc',
    label_fields=['cls_labels'],
    min_visibility=0.05
))


# ============================================================
# Dataset Class
# ============================================================

class VocDetectorDataset(DataLoader.Dataset):

    def __init__(self, root_img_dir, dataset_file, train, contain_labels=True,
                 num_classes=20, grid_sizes=[13, 26, 52],
                 transform=None, return_image_id=False, encode_target=True,
                 mosaic_prob=0.5, mixup_prob=0.5, copypaste_prob=0.1,
                 epoch_decay_fn=None, enable_multi_scale=False):
        """
        epoch_decay_fn: 函式型態，如 lambda epoch: max(0, 1 - epoch/total_epoch)
        用來在 dataloader 每個 epoch 動態更新 mosaic/mixup 機率
        """
        print(f"Initializing dataset (train={train}, with Mosaic/MixUp/CopyPaste support)")
        self.root = root_img_dir
        self.contain_labels = contain_labels
        self.train = train
        self.base_grid_sizes = grid_sizes
        self.strides = [YOLO_IMG_DIM // gs for gs in self.base_grid_sizes]
        self.image_size = YOLO_IMG_DIM
        self.grid_sizes = list(self.base_grid_sizes)
        self.num_classes = num_classes
        self.return_image_id = return_image_id
        self.encode_target = encode_target
        self.enable_multi_scale = enable_multi_scale and self.train

        # Keep base probabilities so we can decay without compounding rounding errors.
        self.base_mosaic_prob = mosaic_prob if self.train else 0.0
        self.base_mixup_prob = mixup_prob if self.train else 0.0
        self.mosaic_prob = self.base_mosaic_prob
        self.mixup_prob = self.base_mixup_prob
        self.copypaste_prob = copypaste_prob if self.train else 0.0
        if self.train:
            self._shared_mosaic_prob = mp.Value('d', self.mosaic_prob)
            self._shared_mixup_prob = mp.Value('d', self.mixup_prob)
        else:
            self._shared_mosaic_prob = None
            self._shared_mixup_prob = None
        self.epoch_decay_fn = epoch_decay_fn

        self.albumentations_transform = transform if self.train else None
        self.final_transform = self._build_final_transform(self.image_size)

        if self.enable_multi_scale:
            self._shared_img_size = mp.Value('i', self.image_size)
            self._shared_scale_version = mp.Value('i', 0)
        else:
            self._shared_img_size = None
            self._shared_scale_version = None
        self._local_scale_version = 0

        # 載入檔案列表與標註
        self.fnames, self.boxes, self.labels = [], [], []
        with open(dataset_file) as f:
            for line in f:
                split_line = line.strip().split()
                if len(split_line) <= 1: continue
                fname = split_line[0]
                num_boxes = (len(split_line) - 1) // 5
                box, label = [], []
                for i in range(num_boxes):
                    x1 = float(split_line[1 + 5 * i])
                    y1 = float(split_line[2 + 5 * i])
                    x2 = float(split_line[3 + 5 * i])
                    y2 = float(split_line[4 + 5 * i])
                    c = int(split_line[5 + 5 * i])
                    box.append([x1, y1, x2, y2])
                    label.append(c)
                self.fnames.append(fname)
                self.boxes.append(box)
                self.labels.append(label)
        self.num_samples = len(self.fnames)
        self.rare_indices = []

    # ============================================================
    def __len__(self):
        return self.num_samples

    def _sample_index(self):
        return random.randint(0, self.num_samples - 1)

    def set_epoch(self, epoch):
        """外部呼叫：每個 epoch 更新 mosaic/mixup 機率"""
        factor = 1.0
        if self.epoch_decay_fn:
            factor = max(0.0, min(1.0, self.epoch_decay_fn(epoch)))
        self.mosaic_prob = self.base_mosaic_prob * factor
        self.mixup_prob = self.base_mixup_prob * factor
        if self._shared_mosaic_prob is not None:
            with self._shared_mosaic_prob.get_lock():
                self._shared_mosaic_prob.value = self.mosaic_prob
        if self._shared_mixup_prob is not None:
            with self._shared_mixup_prob.get_lock():
                self._shared_mixup_prob.value = self.mixup_prob

    def set_input_dim(self, img_dim):
        """更新輸入尺寸（multi-scale 訓練用）"""
        if not self.enable_multi_scale:
            return
        img_dim = int(img_dim)
        if img_dim <= 0 or (img_dim % max(self.strides)) != 0:
            raise ValueError(f"img_dim ({img_dim}) 需為 {max(self.strides)} 的倍數")
        if self._shared_img_size is not None:
            with self._shared_img_size.get_lock():
                self._shared_img_size.value = img_dim
            with self._shared_scale_version.get_lock():
                self._shared_scale_version.value += 1
        self._set_img_size_internal(img_dim)

    # ============================================================
    def __getitem__(self, idx):
        while True:
            version_snapshot = self._get_scale_version()
            self._maybe_sync_img_size()
            self._maybe_sync_aug_probs()

            if self.train:
                r = random.random()
                if r < self.mosaic_prob:
                    img, boxes, labels = self.load_mosaic(idx)
                    if random.random() < self.mixup_prob:
                        mix_idx = self._sample_index()
                        img2, b2, l2 = self.load_mosaic(mix_idx)
                        img, boxes, labels = self.perform_mixup(img, boxes, labels, img2, b2, l2)
                elif r < self.mosaic_prob + self.mixup_prob:
                    img1, b1, l1 = self.load_image_and_boxes(idx)
                    mix_idx = self._sample_index()
                    img2, b2, l2 = self.load_image_and_boxes(mix_idx)
                    img, boxes, labels = self.perform_mixup(img1, b1, l1, img2, b2, l2)
                else:
                    img, boxes, labels = self.load_image_and_boxes(idx)

                if random.random() < self.copypaste_prob:
                    cp_idx = self._sample_index()
                    img2, b2, l2 = self.load_image_and_boxes(cp_idx)
                    img, boxes, labels = self.perform_copypaste(img, boxes, labels, img2, b2, l2)

                if self.albumentations_transform:
                    boxes, labels = self.clip_boxes(boxes, labels, *img.shape[:2])
                    boxes, labels = self.filter_small_boxes(boxes, labels)
                    boxes, labels = self.sanitize_boxes(boxes, labels)
                    try:
                        transformed = self.albumentations_transform(image=img, bboxes=boxes, cls_labels=labels)
                        img, boxes, labels = transformed['image'], transformed['bboxes'], transformed['cls_labels']
                    except Exception:
                        pass

                boxes, labels = self.clip_boxes(boxes, labels, *img.shape[:2])
                boxes, labels = self.filter_small_boxes(boxes, labels)
                boxes, labels = self.sanitize_boxes(boxes, labels)

            else:
                img, boxes, labels = self.load_image_and_boxes(idx)
                boxes, labels = self.clip_boxes(boxes, labels, *img.shape[:2])
                boxes, labels = self.filter_small_boxes(boxes, labels)
                boxes, labels = self.sanitize_boxes(boxes, labels)

            transformed = self.final_transform(image=img, bboxes=boxes, cls_labels=labels)
            img, boxes, labels = transformed['image'], transformed['bboxes'], transformed['cls_labels']

            if not self.enable_multi_scale or version_snapshot == self._get_scale_version():
                break

        if self.encode_target:
            target = self.encoder(img, boxes, labels)
            return img, target
        else:
            return img, boxes, labels

    # ============================================================
    # 以下為輔助函式
    # ============================================================
    def load_image_and_boxes(self, idx):
        img = cv2.imread(os.path.join(self.root, self.fnames[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Return copies so later augmentations don't mutate the dataset cache.
        boxes = [b.copy() for b in self.boxes[idx]]
        labels = self.labels[idx][:]
        return img, boxes, labels

    def load_mosaic(self, idx):
        h, w = self.image_size, self.image_size
        mosaic_img = np.full((h * 2, w * 2, 3), 128, dtype=np.uint8)
        mosaic_boxes, mosaic_labels = [], []
        indices = [idx] + [self._sample_index() for _ in range(3)]

        for i, index in enumerate(indices):
            img, boxes, labels = self.load_image_and_boxes(index)
            orig_h, orig_w = img.shape[:2]
            img = cv2.resize(img, (w, h))
            x_off, y_off = (w if i % 2 else 0), (h if i // 2 else 0)
            mosaic_img[y_off:y_off+h, x_off:x_off+w] = img
            sx = w / max(orig_w, 1)
            sy = h / max(orig_h, 1)
            for b, l in zip(boxes, labels):
                x1, y1, x2, y2 = b
                x1 = x1 * sx + x_off
                y1 = y1 * sy + y_off
                x2 = x2 * sx + x_off
                y2 = y2 * sy + y_off
                mosaic_boxes.append([x1, y1, x2, y2])
                mosaic_labels.append(l)
        return mosaic_img, mosaic_boxes, mosaic_labels

    def perform_mixup(self, img1, boxes1, labels1, img2, boxes2, labels2):
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        r = np.random.beta(8.0, 8.0)
        img = (img1 * r + img2 * (1 - r)).astype(np.uint8)
        return img, boxes1 + boxes2, labels1 + labels2

    def perform_copypaste(self, img1, boxes1, labels1, img2, boxes2, labels2, p=0.25):
        if random.random() > p or not boxes2:
            return img1, boxes1, labels1
        h, w = img1.shape[:2]
        candidate_indices = list(range(len(boxes2)))
        if not candidate_indices:
            return img1, boxes1, labels1

        num_to_paste = max(1, int(len(candidate_indices) * 0.6))
        num_to_paste = min(num_to_paste, len(candidate_indices))
        sampled_indices = random.sample(candidate_indices, num_to_paste)

        for idx in sampled_indices:
            b = boxes2[idx]
            l = labels2[idx]
            x1, y1, x2, y2 = map(int, b)
            patch = img2[y1:y2, x1:x2]
            if patch.size == 0: continue
            x_off, y_off = random.randint(0, w//2), random.randint(0, h//2)
            x2n = min(x_off + (x2 - x1), w)
            y2n = min(y_off + (y2 - y1), h)
            new_w = x2n - x_off
            new_h = y2n - y_off
            if new_w <= 1 or new_h <= 1:
                continue
            img1[y_off:y2n, x_off:x2n] = patch[:new_h, :new_w]
            boxes1.append([x_off, y_off, x_off + new_w, y_off + new_h])
            labels1.append(l)
        return img1, boxes1, labels1

    def clip_boxes(self, boxes, labels, img_h, img_w):
        new_boxes, new_labels = [], []
        for b, l in zip(boxes, labels):
            if b is None or not np.isfinite(b).all():
                continue
            x1, y1, x2, y2 = b
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            if x2 > x1 and y2 > y1:
                new_boxes.append([x1, y1, x2, y2])
                new_labels.append(l)
        return new_boxes, new_labels

    def filter_small_boxes(self, boxes, labels, min_size=1.0):
        filtered_boxes, filtered_labels = [], []
        for b, l in zip(boxes, labels):
            if b is None or not np.isfinite(b).all():
                continue
            if (b[2] - b[0]) >= min_size and (b[3] - b[1]) >= min_size:
                filtered_boxes.append(b)
                filtered_labels.append(l)
        return filtered_boxes, filtered_labels

    def sanitize_boxes(self, boxes, labels, min_size=1.0):
        """Drop boxes that are non-finite or nearly degenerate to stabilize Albumentations bbox ops."""
        safe_boxes, safe_labels = [], []
        for b, l in zip(boxes, labels):
            if b is None:
                continue
            if not np.isfinite(b).all():
                continue
            if (b[2] - b[0]) < min_size or (b[3] - b[1]) < min_size:
                continue
            safe_boxes.append(b)
            safe_labels.append(l)
        return safe_boxes, safe_labels

    def _compute_iou_wh(self, w1, h1, w2, h2):
        inter = min(w1, w2) * min(h1, h2)
        union = w1 * h1 + w2 * h2 - inter
        return inter / (union + 1e-7)

    def from_cxcy_to_gridxy(self, cx, cy, grid_size, image_size):
        stride_x = image_size[0] / grid_size
        stride_y = image_size[1] / grid_size
        grid_x, tx = divmod(cx, stride_x)
        grid_y, ty = divmod(cy, stride_y)
        return int(grid_x), int(grid_y), tx/stride_x, ty/stride_y

    def _build_final_transform(self, img_dim):
        return A.Compose([
            A.Resize(height=img_dim, width=img_dim),
            A.Normalize(mean=VOC_IMG_MEAN, std=VOC_IMG_STD),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['cls_labels']))

    def _set_img_size_internal(self, img_dim):
        if img_dim == self.image_size:
            return
        self.image_size = img_dim
        self.grid_sizes = [max(1, img_dim // stride) for stride in self.strides]
        self.final_transform = self._build_final_transform(img_dim)
        self._local_scale_version = self._get_scale_version()

    def _maybe_sync_img_size(self):
        if self._shared_img_size is None:
            return
        current = self._shared_img_size.value
        if current != self.image_size:
            self._set_img_size_internal(current)

    def _maybe_sync_aug_probs(self):
        if self._shared_mosaic_prob is not None:
            new_mosaic = self._shared_mosaic_prob.value
            if new_mosaic != self.mosaic_prob:
                self.mosaic_prob = new_mosaic
        if self._shared_mixup_prob is not None:
            new_mixup = self._shared_mixup_prob.value
            if new_mixup != self.mixup_prob:
                self.mixup_prob = new_mixup

    def _get_scale_version(self):
        if self._shared_scale_version is not None:
            return self._shared_scale_version.value
        return self._local_scale_version

    # ============================================================
    # Encoder (含 label smoothing + multi-anchor)
    # ============================================================
    def encoder(self, image, boxes, labels):
        num_scales = len(self.grid_sizes)
        image_h, image_w = image.shape[1], image.shape[2]
        target_boxes = [torch.zeros(gs, gs, 3, 4) for gs in self.grid_sizes]
        target_cls = [torch.zeros(gs, gs, 3, self.num_classes) for gs in self.grid_sizes]
        target_obj = [torch.zeros(gs, gs, 3) for gs in self.grid_sizes]
        anchors = torch.tensor(ANCHORS)
        smooth = 0.05

        for b, l in zip(boxes, labels):
            if b is None:
                continue
            if isinstance(b, (list, tuple)):
                x1, y1, x2, y2 = b
            else:
                x1, y1, x2, y2 = b.tolist()
            if not np.isfinite([x1, y1, x2, y2]).all():
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = (x2 - x1) / image_w, (y2 - y1) / image_h
            if w <= 0 or h <= 0:
                continue

            for s in range(num_scales):
                grid_size = self.grid_sizes[s]
                gx, gy, tx, ty = self.from_cxcy_to_gridxy(cx, cy, grid_size, (image_w, image_h))
                if gx >= grid_size or gy >= grid_size: continue
                for a in range(anchors.shape[1]):
                    aw, ah = anchors[s, a]
                    iou = self._compute_iou_wh(w, h, aw, ah)
                    if iou > 0.3:
                        target_obj[s][gy, gx, a] = 1.0
                        target_boxes[s][gy, gx, a] = torch.tensor([tx, ty, w, h])
                        target_cls[s][gy, gx, a, :] = smooth / (self.num_classes - 1)
                        target_cls[s][gy, gx, a, int(l)] = 1.0 - smooth

        return [torch.cat((target_boxes[i], target_obj[i].unsqueeze(-1), target_cls[i]), dim=-1)
                for i in range(num_scales)]


# ============================================================
# collate_fn
# ============================================================
def collate_fn(batch):
    images = []
    if len(batch[0]) == 2:
        targets_list = [[] for _ in range(len(GRID_SIZES))]
        for image, target in batch:
            images.append(image)
            for i in range(len(GRID_SIZES)):
                targets_list[i].append(target[i])
        targets = [torch.stack(t, 0) for t in targets_list]
        return torch.stack(images, 0), targets
    else:
        imgs, t_list = [], []
        for image, boxes, labels in batch:
            imgs.append(image)
            t_list.append([[*b, int(l)] for b, l in zip(boxes, labels)])
        return torch.stack(imgs, 0), t_list
