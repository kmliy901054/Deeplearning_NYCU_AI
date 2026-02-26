import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast

from src.config import CLASS_BALANCE_WEIGHTS

# ==============================================
# IoU (center-format) for ignore mask (vectorized)
# ==============================================
def bbox_iou(box1, box2, eps: float = 1e-9):
    """
    向量化 IoU 計算（中心格式）
    box1: (N, 4) in (cx, cy, w, h)
    box2: (K, 4) in (cx, cy, w, h)
    回傳: (N, K) IoU 矩陣
    """
    # shape 對齊：N,1,4 與 1,K,4
    b1 = box1.unsqueeze(1)   # (N,1,4)
    b2 = box2.unsqueeze(0)   # (1,K,4)

    # 轉為 x1y1x2y2
    b1_x1 = b1[..., 0] - b1[..., 2] * 0.5
    b1_y1 = b1[..., 1] - b1[..., 3] * 0.5
    b1_x2 = b1[..., 0] + b1[..., 2] * 0.5
    b1_y2 = b1[..., 1] + b1[..., 3] * 0.5

    b2_x1 = b2[..., 0] - b2[..., 2] * 0.5
    b2_y1 = b2[..., 1] - b2[..., 3] * 0.5
    b2_x2 = b2[..., 0] + b2[..., 2] * 0.5
    b2_y2 = b2[..., 1] + b2[..., 3] * 0.5

    # 交集
    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)
    inter_w  = (inter_x2 - inter_x1).clamp(min=0)
    inter_h  = (inter_y2 - inter_y1).clamp(min=0)
    inter    = inter_w * inter_h

    # 面積 + 聯集
    area1 = ((b1_x2 - b1_x1).clamp(min=0) * (b1_y2 - b1_y1).clamp(min=0))
    area2 = ((b2_x2 - b2_x1).clamp(min=0) * (b2_y2 - b2_y1).clamp(min=0))
    union = (area1 + area2 - inter).clamp(min=eps)

    return inter / union


# ============================================================================
# 1. Focal Loss
# ============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='none'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        inputs: 預測的 logits (未經 sigmoid)
        targets: ground truth 標籤 (0 或 1)
        """
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        probs = torch.sigmoid(inputs)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_loss = alpha_t * (1 - p_t) ** self.gamma * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ============================================================================
# 2. Box Loss (修復 NaN 問題)
# ============================================================================
class BoxLoss(nn.Module):
    def __init__(self, loss_type='giou'):
        super(BoxLoss, self).__init__()
        self.type = loss_type

    @staticmethod
    def _calculate_giou_loss(pred_xywh, target_xywh, eps=1e-7):
        """
        給定兩組 (cx, cy, w, h) 格式的 boxes，計算 GIoU loss
        所有輸入都應為 0-1 之間的正規化座標
        """
        px, py, pw, ph = pred_xywh
        tx, ty, tw, th = target_xywh

        # 轉為 (x1, y1, x2, y2)
        px1 = px - pw * 0.5
        py1 = py - ph * 0.5
        px2 = px + pw * 0.5
        py2 = py + ph * 0.5

        tx1 = tx - tw * 0.5
        ty1 = ty - th * 0.5
        tx2 = tx + tw * 0.5
        ty2 = ty + th * 0.5

        # 交集
        inter_w = (torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0)
        inter_h = (torch.min(py2, ty2) - torch.max(py1, ty1)).clamp(min=0)
        inter = inter_w * inter_h

        # 面積與聯集
        area_p = (pw * ph).clamp(min=eps)
        area_t = (tw * th).clamp(min=eps)
        union = (area_p + area_t - inter).clamp(min=eps)

        iou = inter / union

        # 外接框
        cx1 = torch.min(px1, tx1)
        cy1 = torch.min(py1, ty1)
        cx2 = torch.max(px2, tx2)
        cy2 = torch.max(py2, ty2)
        c_area = ((cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0)).clamp(min=eps)

        giou = iou - (c_area - union) / c_area
        giou_loss = 1.0 - giou
        return giou_loss

    def forward(self, pred_boxes, target_boxes, anchors):
        """
        pred_boxes: [B, G, G, A, 4] (raw: tx, ty, tw, th)
        target_boxes: [B, G, G, A, 4] (encoded: tx_off, ty_off, w, h; w,h 已是比例)
        anchors: list/array of (w, h)（比例）
        """
        bsz, grid, _, num_anchors, _ = pred_boxes.size()
        device = pred_boxes.device
        dtype = pred_boxes.dtype

        anchors = torch.as_tensor(anchors, device=device, dtype=dtype).view(1, 1, 1, num_anchors, 2)

        grid_range = torch.arange(grid, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(grid_range, grid_range, indexing='ij')
        gx = gx.view(1, grid, grid, 1, 1)
        gy = gy.view(1, grid, grid, 1, 1)

        eps = 1e-16

        if self.type == 'giou':
            # Decode predictions -> (cx, cy, w, h) ∈ [0,1]（相對於整張圖）
            px = (torch.sigmoid(pred_boxes[..., 0:1]) + gx) / grid
            py = (torch.sigmoid(pred_boxes[..., 1:2]) + gy) / grid

            # 防止 exp 溢位
            max_log_scale = 10.0
            pred_w_logit = pred_boxes[..., 2:3].clamp(-max_log_scale, max_log_scale)
            pred_h_logit = pred_boxes[..., 3:4].clamp(-max_log_scale, max_log_scale)

            pw = torch.exp(pred_w_logit) * anchors[..., 0:1]
            ph = torch.exp(pred_h_logit) * anchors[..., 1:2]

            # Decode targets -> (cx, cy, w, h) 既有為比例（資料來自 encoder）
            tx = (target_boxes[..., 0:1] + gx) / grid
            ty = (target_boxes[..., 1:2] + gy) / grid
            tw = target_boxes[..., 2:3].clamp(min=eps)   # 保護
            th = target_boxes[..., 3:4].clamp(min=eps)   # 保護

            giou_loss = self._calculate_giou_loss(
                pred_xywh=(px, py, pw, ph),
                target_xywh=(tx, ty, tw, th),
                eps=eps
            )
            return giou_loss.squeeze(-1)

        elif self.type == 'mse':
            # raw 參數的 MSE（YOLO-style）
            pred_tx = torch.sigmoid(pred_boxes[..., 0])
            pred_ty = torch.sigmoid(pred_boxes[..., 1])
            pred_tw_raw = pred_boxes[..., 2]
            pred_th_raw = pred_boxes[..., 3]

            target_tx = target_boxes[..., 0]
            target_ty = target_boxes[..., 1]

            # w,h 轉回 log 空間（加 eps 防止 log(0)）
            aw = anchors[..., 0].clamp(min=eps)
            ah = anchors[..., 1].clamp(min=eps)
            target_tw = torch.log((target_boxes[..., 2].clamp(min=eps) / aw).clamp(min=eps))
            target_th = torch.log((target_boxes[..., 3].clamp(min=eps) / ah).clamp(min=eps))

            loss_tx = (pred_tx - target_tx) ** 2
            loss_ty = (pred_ty - target_ty) ** 2
            loss_tw = (pred_tw_raw - target_tw) ** 2
            loss_th = (pred_th_raw - target_th) ** 2

            mse_loss = loss_tx + loss_ty + loss_tw + loss_th  # [B,G,G,A]
            return mse_loss
        else:
            raise NotImplementedError(f"Box loss type '{self.type}' not implemented.")


# ============================================================================
# 3. YOLOv3 Loss 
# ============================================================================
class YOLOv3Loss(nn.Module):
    def __init__(
        self,
        lambda_coord=2.0,
        lambda_obj=1.0,
        lambda_noobj=0.2,
        lambda_class=1.0,
        anchors=None,   # List[List[Tuple[w,h]]] 每個 scale 一組 anchors
        cls_weights=None,
    ):
        super().__init__()
        self.lambda_coord = lambda_coord
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_class = lambda_class

        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        self.focal_loss = FocalLoss(reduction='none')  
        self.box_loss = BoxLoss(loss_type='giou')
        self.anchors = anchors
        if cls_weights is None:
            cls_weights = CLASS_BALANCE_WEIGHTS
        self.register_buffer(
            "cls_weights",
            torch.tensor(cls_weights, dtype=torch.float32)
        )
    
    def _compute_scale_loss(self, pred, gt, anchors):
        """
        計算單一 scale 的 loss
        加入：ignore mask（與任一 GT IoU > 閾值者，不當成 noobj）
        """
        # from gt shape取 bsz、grid、A，確保與標註一致
        bsz, grid, _, num_anchors, _ = gt.shape

        # 保護：pred 長度要能被 A 整除
        feat_dim = pred.size(-1)
        assert feat_dim % num_anchors == 0, f"pred last dim({feat_dim}) 不是 A({num_anchors}) 的整數倍"
        # [B,G,G, A*(5+C)] -> [B,G,G,A,5+C]
        pred = pred.view(bsz, grid, grid, num_anchors, -1)

        # 1) 分離預測和目標
        pred_box_raw = pred[..., :4]       # (tx, ty, tw, th) raw
        pred_obj_logit = pred[..., 4]      # objectness logit
        pred_cls_logits = pred[..., 5:]    # class logits

        gt_boxes_enc = gt[..., :4]         # (tx_off, ty_off, w, h) encoded
        gt_obj = gt[..., 4]                # objectness (0 or 1)
        gt_cls = gt[..., 5:]               # one-hot class labels

        # 2) 建立 MASK
        obj_mask = (gt_obj == 1.0)
        noobj_mask = (gt_obj == 0.0)

        # ---------------------------
        # A) Box loss (GIoU) （與 ignore 無關）
        # ---------------------------
        box_loss_map = self.box_loss(pred_box_raw, gt_boxes_enc, anchors)
        box_loss = (box_loss_map * obj_mask).sum()

        # ---------------------------
        # B) ignore mask：高 IoU 候選自 noobj 排除
        # ---------------------------
        device = pred.device
        dtype = pred.dtype
        A = num_anchors

        _anchors = torch.as_tensor(anchors, device=device, dtype=dtype)  # [A,2]
        aw = _anchors[:, 0].view(1, 1, 1, A)
        ah = _anchors[:, 1].view(1, 1, 1, A)

        grid_range = torch.arange(grid, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(grid_range, grid_range, indexing='ij')
        gx = gx.view(1, grid, grid, 1)
        gy = gy.view(1, grid, grid, 1)

        # 解碼 pred 到 (cx,cy,w,h) 比例座標
        px = (pred[..., 0].sigmoid() + gx) / grid
        py = (pred[..., 1].sigmoid() + gy) / grid
        pw = pred[..., 2].clamp(-10, 10).exp() * aw
        ph = pred[..., 3].clamp(-10, 10).exp() * ah

        # 解碼 gt 到 (cx,cy,w,h) 比例座標
        tx = (gt_boxes_enc[..., 0] + gx) / grid
        ty = (gt_boxes_enc[..., 1] + gy) / grid
        tw = gt_boxes_enc[..., 2].clamp(min=1e-16)
        th = gt_boxes_enc[..., 3].clamp(min=1e-16)

        ignore_mask = torch.zeros_like(noobj_mask)  # [B,G,G,A]
        iou_thresh = 0.5

        with torch.no_grad():
            # 展平成 (B, N, 4)
            pred_xywh = torch.stack([px, py, pw, ph], dim=-1).view(bsz, -1, 4)     # N = G*G*A
            gt_xywh   = torch.stack([tx, ty, tw, th], dim=-1).view(bsz, -1, 4)
            obj_flat  = obj_mask.view(bsz, -1)

            for b in range(bsz):
                pos_idx = obj_flat[b].nonzero(as_tuple=False).squeeze(1)  # (K,)
                if pos_idx.numel() == 0:
                    continue
                # (N,K) IoU
                iou_b = bbox_iou(pred_xywh[b], gt_xywh[b, pos_idx])
                max_iou_b, _ = iou_b.max(dim=1)                           # (N,)
                ignore_b = (max_iou_b.view(grid, grid, A) > iou_thresh)
                ignore_mask[b] = ignore_b

        # 從 noobj 中剔除 ignore
        noobj_mask = noobj_mask & (~ignore_mask)

        # ---------------------------
        # C) Objectness / Class loss
        # ---------------------------
        # Obj (pos)
        obj_loss_pos_map = self.bce_loss(pred_obj_logit, gt_obj)
        obj_loss_pos = (obj_loss_pos_map * obj_mask).sum()

        # Obj (neg) 已剔除 ignore
        obj_loss_neg_map = self.bce_loss(pred_obj_logit, gt_obj)
        obj_loss_neg = (obj_loss_neg_map * noobj_mask).sum()

        # Class（僅在正樣本網格上）
        if pred_cls_logits.numel() > 0:
            cls_loss_map = self.bce_loss(pred_cls_logits, gt_cls)
            if self.cls_weights is not None:
                cls_loss_map = cls_loss_map * self.cls_weights.view(1, 1, 1, 1, -1)
            cls_loss = (cls_loss_map * obj_mask.unsqueeze(-1)).sum()
        else:
            cls_loss = torch.tensor(0.0, device=device)

        num_pos = obj_mask.sum().item()
        num_neg = noobj_mask.sum().item()

        return {
            "box": box_loss,
            "obj_pos": obj_loss_pos,
            "obj_neg": obj_loss_neg,
            "cls": cls_loss,
            "num_pos": num_pos,
            "num_neg": num_neg
        }

    def forward(self, predictions, targets):
        """
        predictions: list of 3 scales, 每個 [B, G, G, A*(5+C)]
        targets:     list of 3 scales, 每個 [B, G, G, A, (5+C)]
        self.anchors: list 長度 3；每個元素是該 scale 的 [(w,h), ...]（長度 A）
        """
        device = predictions[0].device
        device_type = device.type if device.type in {"cuda", "cpu", "xpu", "mps", "hip"} else "cpu"

        # 為避免 AMP 對 loss 造成 precision 問題，強制在 FP32 下計算
        predictions_fp32 = [pred.float() for pred in predictions]
        targets_fp32 = [t.float() for t in targets]

        with autocast(device_type=device_type, enabled=False):
            # 初始化累加器
            total_box_loss     = torch.tensor(0.0, device=device)
            total_obj_loss_pos = torch.tensor(0.0, device=device)
            total_obj_loss_neg = torch.tensor(0.0, device=device)
            total_cls_loss     = torch.tensor(0.0, device=device)
            total_num_pos = 0.0
            total_num_neg = 0.0

            # 逐 scale 累加
            for pred, gt, anchors in zip(predictions_fp32, targets_fp32, self.anchors):
                scale_losses = self._compute_scale_loss(pred, gt, anchors)
                total_box_loss     += scale_losses['box']
                total_obj_loss_pos += scale_losses['obj_pos']
                total_obj_loss_neg += scale_losses['obj_neg']
                total_cls_loss     += scale_losses['cls']
                total_num_pos      += scale_losses['num_pos']
                total_num_neg      += scale_losses['num_neg']

            # 標準化（避免 0 除）
            pos_denom = max(total_num_pos, 1.0)
            neg_denom = max(total_num_neg, 1.0)

            total_box_loss   = total_box_loss / pos_denom
            total_obj_loss   = total_obj_loss_pos / pos_denom
            total_noobj_loss = total_obj_loss_neg / neg_denom
            total_cls_loss   = total_cls_loss / pos_denom

            total_loss = (
                self.lambda_coord * total_box_loss +
                self.lambda_obj   * total_obj_loss +
                self.lambda_noobj * total_noobj_loss +
                self.lambda_class * total_cls_loss
            )
        
        return {
            'total': total_loss,
            'box': total_box_loss,
            'obj': total_obj_loss,
            'noobj': total_noobj_loss,
            'cls': total_cls_loss,
        }
