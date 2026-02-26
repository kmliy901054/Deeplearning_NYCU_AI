import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from src.config import GRID_SIZES
from src.config import ANCHORS
from src.config import YOLO_IMG_DIM


# =======================================================================
# Backbone
# =======================================================================
class Backbone(nn.Module):
    """
    Timm backbone (features_only=True)
    固定取得 8x/16x/32x 三層特徵，避免不同骨幹層級錯配
    回傳 (f5, f4, f3) = (32x, 16x, 8x)
    並暴露 c3,c4,c5 給 Head/Neck
    """
    def __init__(self, model_name="convnext_large.fb_in1k", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3)  # strides: 8x, 16x, 32x
        )
        chs = self.backbone.feature_info.channels()
        reds = self.backbone.feature_info.reduction()
        assert list(reds) == [8, 16, 32], f"Unexpected backbone strides: {list(reds)}"
        self.c3, self.c4, self.c5 = chs[0], chs[1], chs[2]

    def forward(self, x):
        f3, f4, f5 = self.backbone(x)  # 8x, 16x, 32x
        return f5, f4, f3  # 與現有 Head 介面一致 (f5, f4, f3)


# =======================================================================
# 基礎積木
# =======================================================================
def _make_group_norm(num_channels, max_groups=32):
    for groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return nn.GroupNorm(groups, num_channels)
    return nn.GroupNorm(1, num_channels)


class ConvBlock(nn.Module):
    """Conv + BN + SiLU"""
    def __init__(self, in_ch, out_ch, k=1, s=1, p=None):
        super().__init__()
        p = (k // 2) if p is None else p
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SEBlock(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // r, 1)
        self.fc2 = nn.Conv2d(c // r, c, 1)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class DecoupleConv(nn.Module):
    def __init__(self, in_ch, out_ch, num_layers=3, dropout=0.1):
        super().__init__()
        layers = []
        c = in_ch
        for _ in range(num_layers):
            layers += [
                nn.Conv2d(c, out_ch, 3, 1, 1, bias=False),
                _make_group_norm(out_ch),
                nn.SiLU(inplace=True),
                SEBlock(out_ch)
            ]
            c = out_ch
        self.layers = nn.Sequential(*layers)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        return self.drop(self.layers(x))


# =======================================================================
# Neck：簡化版 BiFPN（Top-Down）
# =======================================================================
class BiFPNLayer(nn.Module):
    """
    channels: (c3, c4, c5) 對應輸入的 (f3, f4, f5)
    forward 順序固定為 (f5, f4, f3)
    """
    def __init__(self, c3, c4, c5):
        super().__init__()
        self.conv3 = ConvBlock(c3 + c4, c3)
        self.conv4 = ConvBlock(c4 + c5, c4)
        self.conv5 = ConvBlock(c5, c5)  # 佔位，可擴成 bottom-up

    def forward(self, f5, f4, f3):
        f4_td = F.interpolate(f5, size=f4.shape[-2:], mode='nearest')
        f4 = self.conv4(torch.cat([f4, f4_td], 1))
        f3_td = F.interpolate(f4, size=f3.shape[-2:], mode='nearest')
        f3 = self.conv3(torch.cat([f3, f3_td], 1))
        return f5, f4, f3


# =======================================================================
# Attention Modules
# =======================================================================
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        # Channel attention
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        # Spatial attention
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel attention
        avg = F.adaptive_avg_pool2d(x, 1)
        max_ = F.adaptive_max_pool2d(x, 1)
        ca = torch.sigmoid(self.mlp(avg) + self.mlp(max_))
        x = x * ca
        # Spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.spatial(torch.cat([avg_out, max_out], dim=1))
        return x * sa



class ECALayer(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        k_size = k_size if k_size % 2 == 1 else k_size + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False)

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, 1)  # B,C,1,1
        y = y.squeeze(-1).squeeze(-1).unsqueeze(1)  # B,1,C
        y = torch.sigmoid(self.conv(y)).squeeze(1).unsqueeze(-1).unsqueeze(-1)
        return x * y


class ClassAttentionBlock(nn.Module):
    """輕量分類特徵強化：深度可分卷積 + ECA + 殘差"""
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        padding = kernel_size // 2
        self.dw = nn.Conv2d(channels, channels, kernel_size, padding=padding, groups=channels, bias=False)
        self.norm = _make_group_norm(channels)
        self.act = nn.SiLU(inplace=True)
        self.eca = ECALayer(channels, k_size=3)

    def forward(self, x):
        out = self.dw(x)
        out = self.norm(out)
        out = self.act(out)
        out = self.eca(out)
        return out + x


class ASFFBlock(nn.Module):
    """Adaptively fuse multi-scale features for a given level with internal compression."""
    def __init__(self, level, c5, c4, c3, asff_ch=256):
        super().__init__()
        self.level = level  # 0:最小grid, 1:中, 2:最大
        target_channels = c5 if level == 0 else (c4 if level == 1 else c3)

        self.reduce5 = nn.Conv2d(c5, asff_ch, 1, 1, 0)
        self.reduce4 = nn.Conv2d(c4, asff_ch, 1, 1, 0)
        self.reduce3 = nn.Conv2d(c3, asff_ch, 1, 1, 0)

        self.weight5 = nn.Conv2d(asff_ch, 1, 1, 1, 0)
        self.weight4 = nn.Conv2d(asff_ch, 1, 1, 1, 0)
        self.weight3 = nn.Conv2d(asff_ch, 1, 1, 1, 0)

        self.proj = nn.Sequential(
            nn.Conv2d(asff_ch, target_channels, 1, bias=False),
            _make_group_norm(target_channels),
            nn.SiLU(inplace=True)
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, 1, 1, bias=False),
            _make_group_norm(target_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, f5, f4, f3):
        # 對齊通道
        f5_r = self.reduce5(f5)
        f4_r = self.reduce4(f4)
        f3_r = self.reduce3(f3)

        # 依照 level 對齊解析度：統一使用 interpolate 避免 off-by-1
        if self.level == 0:
            target_size = f5_r.shape[-2:]
        elif self.level == 1:
            target_size = f4_r.shape[-2:]
        else:
            target_size = f3_r.shape[-2:]

        f5_r = F.interpolate(f5_r, size=target_size, mode='nearest')
        f4_r = F.interpolate(f4_r, size=target_size, mode='nearest')
        f3_r = F.interpolate(f3_r, size=target_size, mode='nearest')

        # 計算權重
        weight5 = self.weight5(f5_r)
        weight4 = self.weight4(f4_r)
        weight3 = self.weight3(f3_r)
        weights = torch.cat([weight5, weight4, weight3], dim=1)
        weights = F.softmax(weights, dim=1)
        w5, w4, w3 = torch.chunk(weights, chunks=3, dim=1)

        fused = w5 * f5_r + w4 * f4_r + w3 * f3_r
        return self.fuse_conv(self.proj(fused))


# =======================================================================
# SPPF & PAN
# =======================================================================
class SPPF(nn.Module):
    def __init__(self, c_in, c_out, pool_size=5):
        super().__init__()
        self.conv1 = ConvBlock(c_in, c_out, 1)
        self.pool = nn.MaxPool2d(kernel_size=pool_size, stride=1, padding=pool_size // 2)
        self.conv2 = ConvBlock(c_out * 4, c_out, 1)

    def forward(self, x):
        x = self.conv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        return self.conv2(torch.cat([x, y1, y2, y3], dim=1))


class PANLayer(nn.Module):
    def __init__(self, c3, c4, c5):
        super().__init__()
        # Top-down
        self.td4 = ConvBlock(c4 + c5, c4)
        self.td3 = ConvBlock(c3 + c4, c3)
        # Bottom-up
        self.bu4 = ConvBlock(c4 + c3, c4)
        self.bu5 = ConvBlock(c5 + c4, c5)

    def forward(self, f5, f4, f3):
        f4_td = F.interpolate(f5, size=f4.shape[-2:], mode='nearest')
        f4 = self.td4(torch.cat([f4, f4_td], 1))
        f3_td = F.interpolate(f4, size=f3.shape[-2:], mode='nearest')
        f3 = self.td3(torch.cat([f3, f3_td], 1))

        f4_bu = self.bu4(torch.cat([f4, F.max_pool2d(f3, 2)], 1))
        f5_bu = self.bu5(torch.cat([f5, F.max_pool2d(f4_bu, 2)], 1))
        return f5_bu, f4_bu, f3


# =======================================================================
# Hybrid YOLOv3 Head: CBAM + MHSA + SPPF + PAN
# =======================================================================
class YOLOv3Head(nn.Module):
    def __init__(self, num_classes, num_anchors, c3, c4, c5,
                 head_ch=None, num_dec_layers=4):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.neck = PANLayer(c3, c4, c5)

        if head_ch is None:
            head_ch = [256,256,256]

        # === f5 scale === (SPPF)
        self.sppf = SPPF(c5, c5)
        self.eca5 = ECALayer(c5, k_size=5)

        # ASFF 模組：多尺度融合後再送進 box/cls head
        asff_ch = min(c3, c4, c5, 256)  # 內部通道壓到 256 以降低算力
        self.asff_level_0 = ASFFBlock(level=0, c5=c5, c4=c4, c3=c3, asff_ch=asff_ch)
        self.asff_level_1 = ASFFBlock(level=1, c5=c5, c4=c4, c3=c3, asff_ch=asff_ch)
        self.asff_level_2 = ASFFBlock(level=2, c5=c5, c4=c4, c3=c3, asff_ch=asff_ch)
        
        self.post_asff_eca0 = ECALayer(c5, k_size=3)
        self.post_asff_eca1 = ECALayer(c4, k_size=3)
        self.post_asff_eca2 = ECALayer(c3, k_size=3)

        self.box1 = nn.Sequential(
            DecoupleConv(c5, head_ch[0], num_dec_layers),
            CBAM(head_ch[0])
        )
        self.cls1 = nn.Sequential(
            DecoupleConv(c5, head_ch[0], num_dec_layers),
            CBAM(head_ch[0]),
            ClassAttentionBlock(head_ch[0], kernel_size=5)
        )
        self.pred1_box = nn.Conv2d(head_ch[0], num_anchors * 4, 1)
        self.pred1_obj = nn.Conv2d(head_ch[0], num_anchors * 1, 1)
        self.pred1_cls = nn.Conv2d(head_ch[0], num_anchors * num_classes, 1)

        # === f4 scale === (CBAM)
        self.box2 = nn.Sequential(
            DecoupleConv(c4, head_ch[1], num_dec_layers),
            CBAM(head_ch[1])
        )
        self.cls2 = nn.Sequential(
            DecoupleConv(c4, head_ch[1], num_dec_layers),
            CBAM(head_ch[1]),
            ClassAttentionBlock(head_ch[1], kernel_size=5)
        )
        self.pred2_box = nn.Conv2d(head_ch[1], num_anchors * 4, 1)
        self.pred2_obj = nn.Conv2d(head_ch[1], num_anchors * 1, 1)
        self.pred2_cls = nn.Conv2d(head_ch[1], num_anchors * num_classes, 1)

        # === f3 scale === (CBAM)
        self.box3 = nn.Sequential(
            DecoupleConv(c3, head_ch[2], num_dec_layers),
            CBAM(head_ch[2])
        )
        self.cls3 = nn.Sequential(
            DecoupleConv(c3, head_ch[2], num_dec_layers),
            CBAM(head_ch[2]),
            ClassAttentionBlock(head_ch[2], kernel_size=3)
        )
        self.pred3_box = nn.Conv2d(head_ch[2], num_anchors * 4, 1)
        self.pred3_obj = nn.Conv2d(head_ch[2], num_anchors * 1, 1)
        self.pred3_cls = nn.Conv2d(head_ch[2], num_anchors * num_classes, 1)

    def forward(self, features):
        f5, f4, f3 = features
        f5, f4, f3 = self.neck(f5, f4, f3)
        f5 = self.sppf(f5)
        f5 = self.eca5(f5)

        fused_f5 = self.asff_level_0(f5, f4, f3)
        fused_f4 = self.asff_level_1(f5, f4, f3)
        fused_f3 = self.asff_level_2(f5, f4, f3)
        
        
        fused_f5 = self.post_asff_eca0(fused_f5)
        fused_f4 = self.post_asff_eca1(fused_f4)
        fused_f3 = self.post_asff_eca2(fused_f3)

        # === scale1 ===
        b1_feat = self.box1(fused_f5)
        cls1_feat = self.cls1(fused_f5)
        b1 = self.pred1_box(b1_feat)
        o1 = self.pred1_obj(b1_feat)  # obj 與 box 共用定位特徵，置信度更穩
        c1 = self.pred1_cls(cls1_feat)
        p1 = torch.cat([b1, o1, c1], 1).permute(0, 2, 3, 1).contiguous()

        # === scale2 ===
        b2_feat = self.box2(fused_f4)
        cls2_feat = self.cls2(fused_f4)
        b2 = self.pred2_box(b2_feat)
        o2 = self.pred2_obj(b2_feat)
        c2 = self.pred2_cls(cls2_feat)
        p2 = torch.cat([b2, o2, c2], 1).permute(0, 2, 3, 1).contiguous()

        # === scale3 ===
        b3_feat = self.box3(fused_f3)
        cls3_feat = self.cls3(fused_f3)
        b3 = self.pred3_box(b3_feat)
        o3 = self.pred3_obj(b3_feat)
        c3 = self.pred3_cls(cls3_feat)
        p3 = torch.cat([b3, o3, c3], 1).permute(0, 2, 3, 1).contiguous()

        return p1, p2, p3

    
# =======================================================================
# NMS / IoU
# =======================================================================
def non_max_suppression(prediction, conf_thres=0.3, nms_thres=0.4):
    """
    Removes detections with lower object confidence score than 'conf_thres'
    Non-Maximum Suppression to further filter detections.

    Optimized version using torchvision.ops.batched_nms for 10-50x speedup.

    Args:
        prediction: (batch_size, num_boxes, 5 + num_classes)
                   where 5 = (x, y, w, h, objectness)
                   num_boxes = total boxes from all scales
        conf_thres: object confidence threshold
        nms_thres: IOU threshold for NMS

    Returns:
        detections: List of detections for each image in batch
                   Each detection: (x, y, w, h, object_conf, class_conf, class_pred)
    """
    from torchvision.ops import batched_nms

    output = [None for _ in range(len(prediction))]

    for image_i, image_pred in enumerate(prediction):
        # Get score and class with highest confidence
        class_conf, class_pred = torch.max(image_pred[:, 5:], 1, keepdim=True)

        obj_conf = image_pred[:, 4]
        combined_conf = obj_conf * class_conf.squeeze()

        # Filter by COMBINED confidence (not just objectness)
        conf_mask = (combined_conf >= conf_thres)
        image_pred = image_pred[conf_mask]
        class_conf = class_conf[conf_mask]
        class_pred = class_pred[conf_mask]
        obj_conf = obj_conf[conf_mask]

        if conf_mask.sum() == 0:
            continue

        # Convert boxes from (x_center, y_center, w, h) to (x1, y1, x2, y2) for NMS
        boxes_xyxy = image_pred[:, :4].clone()
        boxes_xyxy[:, 0] = image_pred[:, 0] - image_pred[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = image_pred[:, 1] - image_pred[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = image_pred[:, 0] + image_pred[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = image_pred[:, 1] + image_pred[:, 3] / 2  # y2

        # Scores for NMS (combined objectness * class confidence)
        scores = obj_conf * class_conf.squeeze(-1)
        # Class labels
        labels = class_pred.squeeze(-1)
        # Apply batched NMS (GPU-accelerated, handles multiple classes)
        keep_indices = batched_nms(boxes_xyxy, scores, labels, nms_thres)

        # Build output detections: (x, y, w, h, obj_conf, class_conf, class_pred)
        # Keep original center format for compatibility
        output[image_i] = torch.cat([
            image_pred[keep_indices, :5],           # x, y, w, h, obj_conf
            class_conf[keep_indices].float(),       # class_conf
            class_pred[keep_indices].float()        # class_pred
        ], dim=1)

    return output

def bbox_iou(box1, box2):
    """
    Compute IoU between two sets of boxes.
    Boxes are in (x, y, w, h) format.
    """
    # Get coordinates of bounding boxes
    b1_x1, b1_y1 = box1[:, 0] - box1[:, 2] / 2, box1[:, 1] - box1[:, 3] / 2
    b1_x2, b1_y2 = box1[:, 0] + box1[:, 2] / 2, box1[:, 1] + box1[:, 3] / 2
    b2_x1, b2_y1 = box2[:, 0] - box2[:, 2] / 2, box2[:, 1] - box2[:, 3] / 2
    b2_x2, b2_y2 = box2[:, 0] + box2[:, 2] / 2, box2[:, 1] + box2[:, 3] / 2

    # Get intersection rectangle
    inter_rect_x1 = torch.max(b1_x1.unsqueeze(1), b2_x1)
    inter_rect_y1 = torch.max(b1_y1.unsqueeze(1), b2_y1)
    inter_rect_x2 = torch.min(b1_x2.unsqueeze(1), b2_x2)
    inter_rect_y2 = torch.min(b1_y2.unsqueeze(1), b2_y2)

    # Intersection area
    inter_area = torch.clamp(inter_rect_x2 - inter_rect_x1, min=0) * \
                 torch.clamp(inter_rect_y2 - inter_rect_y1, min=0)

    # Union area
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    iou = inter_area / (b1_area.unsqueeze(1) + b2_area - inter_area + 1e-16)

    return iou


# ============================================================================
# Object Detection Model
# ============================================================================
from src.config import ANCHORS
class ODModel(nn.Module):
    """
    Complete YOLO v3 Object Detection Model.
    Combines DenseNet backbone with YOLO v3 detection head.
    """
    def __init__(self, num_classes=20, num_anchors=3, pretrained=True, nms_thres=0.4, conf_thres=0.5):
        super(ODModel, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        #################YOU CAN CHANGE TO ANOTHER BACKBONE########################
        self.backbone = Backbone(pretrained=pretrained)
        ###########################################################################
        
        c3, c4, c5 = self.backbone.c3, self.backbone.c4, self.backbone.c5
        self.head = YOLOv3Head(num_classes=num_classes, num_anchors=num_anchors, c3=c3, c4=c4, c5=c5)
        
        self.anchors = ANCHORS
        self.nms_thres = nms_thres
        self.conf_thres = conf_thres
    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        # Get predictions at 3 scales
        predictions = self.head(features)

        return predictions
    def inference(self, x, conf_thres=None, nms_thres=None):
        """
        Run inference with NMS.

        Args:
            x: Input images tensor [B, 3, H, W]
            conf_thres: Confidence threshold (default: use model's conf_thres)
            nms_thres: NMS IoU threshold (default: use model's nms_thres)

        Returns:
            List of detections per image, each detection: (x, y, w, h, obj_conf, class_conf, class_pred)
        """
        # Use model defaults if not specified
        if conf_thres is None:
            conf_thres = self.conf_thres
        if nms_thres is None:
            nms_thres = self.nms_thres

        self.eval()
        with torch.no_grad():
            features = self.backbone(x)
            predictions = self.head(features)
            # Reshape and concatenate all predictions
            pred_13, pred_26, pred_52 = predictions

            # Apply sigmoid to predictions
            pred_13 = self._transform_predictions(pred_13, self.anchors[0])
            pred_26 = self._transform_predictions(pred_26, self.anchors[1])
            pred_52 = self._transform_predictions(pred_52, self.anchors[2])

            # Concatenate all scales
            batch_size = x.size(0)
            all_predictions = []

            for i in range(batch_size):
                # Concatenate predictions from all scales
                pred_i = torch.cat([
                    pred_13[i].view(-1, 5 + self.num_classes),
                    pred_26[i].view(-1, 5 + self.num_classes),
                    pred_52[i].view(-1, 5 + self.num_classes)
                ], dim=0)
                all_predictions.append(pred_i)

            all_predictions = torch.stack(all_predictions, dim=0) #will be (B, N, 5 + C)

            # Apply NMS with specified thresholds
            output = non_max_suppression(all_predictions, conf_thres, nms_thres)
            return output
    def _transform_predictions(self, pred, anchors):
        """
        Transform raw predictions to actual bbox coordinates.

        Args:
            pred: (B, H, W, num_anchors * (5 + num_classes))
            anchors: List of (w, h) tuples
            stride: Stride of the feature map

        Returns:
            Transformed predictions with actual coordinates
        """
        batch_size = pred.size(0)
        grid_size = pred.size(1)

        # Reshape: (B, H, W, num_anchors * (5 + C)) -> (B, H, W, num_anchors, 5 + C)
        pred = pred.view(batch_size, grid_size, grid_size, self.num_anchors, 5 + self.num_classes)
        # Get outputs
        x = torch.sigmoid(pred[..., 0])  # Center x
        y = torch.sigmoid(pred[..., 1])  # Center y
        w = pred[..., 2]  # Width
        h = pred[..., 3]  # Height
        obj_conf = torch.sigmoid(pred[..., 4])  # Objectness
        cls_conf = torch.softmax(pred[..., 5:], dim=-1)  # classification scores

        grid_x = torch.arange(grid_size, dtype=torch.float, device=pred.device).repeat(grid_size, 1).view(1, grid_size, grid_size, 1)
        grid_y = torch.arange(grid_size, dtype=torch.float, device=pred.device).repeat(grid_size, 1).t().view(1, grid_size, grid_size, 1)

        # Anchor dimensions
        anchor_w = torch.tensor([a[0] for a in anchors], dtype=torch.float, device=pred.device).view(1, 1, 1, self.num_anchors)
        anchor_h = torch.tensor([a[1] for a in anchors], dtype=torch.float, device=pred.device).view(1, 1, 1, self.num_anchors)

        # Add offset and scale with anchors
        # Clamp w and h before exp to prevent overflow (clamp to [-10, 10])
        w_clamped = torch.clamp(w, -10, 10)
        h_clamped = torch.clamp(h, -10, 10)

        pred_boxes = torch.zeros_like(pred[..., :4])
        pred_boxes[..., 0] = (x + grid_x) / grid_size  # Normalize to 0-1
        pred_boxes[..., 1] = (y + grid_y) / grid_size  # Normalize to 0-1
        pred_boxes[..., 2] = torch.exp(w_clamped) * anchor_w
        pred_boxes[..., 3] = torch.exp(h_clamped) * anchor_h

        # Concatenate predictions
        output = torch.cat([
            pred_boxes,
            obj_conf.unsqueeze(-1),
            cls_conf
        ], dim=-1)

        return output


def getODmodel(pretrained=True):
    """
    Factory function to create YOLO v3 model with DenseNet backbone.
    Renamed to keep compatibility with existing code.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet

    Returns:
        ODModel: Complete YOLO v3 object detection model
    """
    model = ODModel(num_classes=20, num_anchors=3, pretrained=pretrained)
    return model
