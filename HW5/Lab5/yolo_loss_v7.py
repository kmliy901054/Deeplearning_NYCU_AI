import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CLASS_BALANCE_WEIGHTS


# =========================================================
# IoU (cx, cy, w, h) 版，和第一份 bbox_iou 行為一致
# =========================================================
def bbox_iou_xywh(box1, box2, eps: float = 1e-7):
    """
    box1: (N,4)  (cx, cy, w, h)
    box2: (M,4)  (cx, cy, w, h)
    回傳: (N,M) IoU 矩陣
    """
    b1 = box1.unsqueeze(1)  # (N,1,4)
    b2 = box2.unsqueeze(0)  # (1,M,4)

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

    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h

    # 面積 + 聯集
    area1 = (b1_x2 - b1_x1).clamp(min=0) * (b1_y2 - b1_y1).clamp(min=0)
    area2 = (b2_x2 - b2_x1).clamp(min=0) * (b2_y2 - b2_y1).clamp(min=0)
    union = (area1 + area2 - inter).clamp(min=eps)

    return inter / union


# =========================================================
# CIoU Loss：吃 (px,py,pw,ph) / (tx,ty,tw,th)，輸出 1 - ciou
# shape 跟你 GIoU 版的 BoxLoss 相容
# =========================================================
class CIoULoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred_xywh, target_xywh, eps: float = 1e-7):
        """
        pred_xywh, target_xywh:
            tuple of (px, py, pw, ph), each shape [B, G, G, A]
        回傳: ciou_loss_map, shape [B, G, G, A]
        """
        px, py, pw, ph = pred_xywh
        tx, ty, tw, th = target_xywh

        # ---- 1) IoU ----
        px1 = px - pw * 0.5
        py1 = py - ph * 0.5
        px2 = px + pw * 0.5
        py2 = py + ph * 0.5

        tx1 = tx - tw * 0.5
        ty1 = ty - th * 0.5
        tx2 = tx + tw * 0.5
        ty2 = ty + th * 0.5

        inter_w = (torch.min(px2, tx2) - torch.max(px1, tx1)).clamp(min=0)
        inter_h = (torch.min(py2, ty2) - torch.max(py1, ty1)).clamp(min=0)
        inter = inter_w * inter_h

        area_p = (pw * ph).clamp(min=eps)
        area_t = (tw * th).clamp(min=eps)
        union = (area_p + area_t - inter).clamp(min=eps)
        iou = inter / union

        # ---- 2) 中心距離項 ----
        cw = torch.max(px2, tx2) - torch.min(px1, tx1)
        ch = torch.max(py2, ty2) - torch.min(py1, ty1)
        c2 = cw * cw + ch * ch + eps           # 外接框對角線平方
        rho2 = (px - tx) ** 2 + (py - ty) ** 2 # 中心距離平方

        # ---- 3) 長寬比項 ----
        v = (4.0 / (torch.pi ** 2)) * torch.pow(
            torch.atan(tw / (th + eps)) - torch.atan(pw / (ph + eps)), 2
        )
        with torch.no_grad():
            alpha = v / (1.0 - iou + v + eps)

        ciou = iou - (rho2 / c2) - alpha * v
        ciou_loss = 1.0 - ciou
        return ciou_loss  # shape: [B,G,G,A]


# =========================================================
# YOLOv7Loss：介面 / 行為 和 YOLOv3Loss 對齊，但 Box 用 CIoU
# =========================================================
class YOLOv7Loss(nn.Module):
    def __init__(
        self,
        lambda_coord=2.0,
        lambda_obj=1.0,
        lambda_noobj=0.2,
        lambda_class=1.0,
        anchors=None,   # List[List[(w,h)]]
        cls_weights=None,
        iou_ignore_thresh=0.5,
    ):
        super().__init__()
        self.lambda_coord = lambda_coord
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_class = lambda_class

        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        self.ciou_loss = CIoULoss()
        self.anchors = anchors
        self.iou_ignore_thresh = iou_ignore_thresh

        if cls_weights is None:
            cls_weights = CLASS_BALANCE_WEIGHTS
        self.register_buffer(
            "cls_weights",
            torch.tensor(cls_weights, dtype=torch.float32)
        )

    def _compute_scale_loss(self, pred, gt, anchors):
        """
        和 YOLOv3Loss._compute_scale_loss 介面完全一致：
        pred: [B, G, G, A*(5+C)]
        gt  : [B, G, G, A, (5+C)]
        anchors: [(w,h), ...]，長度 A
        """
        # 從 gt 取 bsz/grid/A
        bsz, grid, _, num_anchors, _ = gt.shape

        # 將 pred reshape 成 [B,G,G,A,5+C]
        feat_dim = pred.size(-1)
        assert feat_dim % num_anchors == 0, \
            f"pred last dim({feat_dim}) 不是 A({num_anchors}) 的整數倍"
        pred = pred.view(bsz, grid, grid, num_anchors, -1)

        # ---- split 預測 & GT ----
        pred_box_raw = pred[..., :4]     # (tx, ty, tw, th)
        pred_obj_logit = pred[..., 4]    # objectness logit
        pred_cls_logits = pred[..., 5:]  # class logits

        gt_boxes_enc = gt[..., :4]       # (tx_off, ty_off, w, h)
        gt_obj = gt[..., 4]              # 0/1
        gt_cls = gt[..., 5:]             # one-hot

        # ---- mask ----
        obj_mask = (gt_obj == 1.0)       # 正樣本
        noobj_mask = (gt_obj == 0.0)     # 負樣本（之後會扣掉 ignore）

        device = pred.device
        dtype = pred.dtype
        A = num_anchors

        anchors_t = torch.as_tensor(anchors, device=device, dtype=dtype)  # [A,2]
        aw = anchors_t[:, 0].view(1, 1, 1, A)
        ah = anchors_t[:, 1].view(1, 1, 1, A)

        grid_range = torch.arange(grid, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(grid_range, grid_range, indexing='ij')
        gx = gx.view(1, grid, grid, 1)
        gy = gy.view(1, grid, grid, 1)

        eps = 1e-16

        # ----------------------------------------------------
        # A) decode 到 (cx, cy, w, h)，用在：
        #    1) CIoU box loss
        #    2) ignore mask 計算 IoU
        # ----------------------------------------------------
        # pred decode
        tx = pred_box_raw[..., 0].sigmoid()
        ty = pred_box_raw[..., 1].sigmoid()
        tw_raw = pred_box_raw[..., 2].clamp(-10, 10)
        th_raw = pred_box_raw[..., 3].clamp(-10, 10)

        px = (tx + gx) / grid
        py = (ty + gy) / grid
        pw = torch.exp(tw_raw) * aw
        ph = torch.exp(th_raw) * ah

        # gt decode
        tx_off = gt_boxes_enc[..., 0]
        ty_off = gt_boxes_enc[..., 1]
        tw = gt_boxes_enc[..., 2].clamp(min=eps)
        th = gt_boxes_enc[..., 3].clamp(min=eps)

        gx_center = (tx_off + gx) / grid
        gy_center = (ty_off + gy) / grid

        # CIoU map （[B,G,G,A]）
        ciou_loss_map = self.ciou_loss(
            pred_xywh=(px, gy_center * 0 + py, pw, ph),
            target_xywh=(gx_center, gy_center, tw, th),
        )
        # 上面寫成這樣只是清楚展示 px/py/pw/ph、tx/ty/tw/th；
        # 其實 (px, py, pw, ph) / (gx_center, gy_center, tw, th) 直接丟也可以。

        box_loss = (ciou_loss_map * obj_mask).sum()

        # ----------------------------------------------------
        # B) ignore mask：高 IoU 候選，被從 noobj 拿掉
        # ----------------------------------------------------
        ignore_mask = torch.zeros_like(noobj_mask)  # [B,G,G,A]
        iou_thresh = self.iou_ignore_thresh

        with torch.no_grad():
            pred_xywh = torch.stack([px, py, pw, ph], dim=-1).view(bsz, -1, 4)
            gt_xywh = torch.stack([gx_center, gy_center, tw, th], dim=-1).view(bsz, -1, 4)
            obj_flat = obj_mask.view(bsz, -1)

            for b in range(bsz):
                pos_idx = obj_flat[b].nonzero(as_tuple=False).squeeze(1)
                if pos_idx.numel() == 0:
                    continue
                # (N,K) IoU
                iou_b = bbox_iou_xywh(pred_xywh[b], gt_xywh[b, pos_idx])
                max_iou_b, _ = iou_b.max(dim=1)   # (N,)
                ignore_b = (max_iou_b.view(grid, grid, A) > iou_thresh)
                ignore_mask[b] = ignore_b

        # 從 noobj 中剔除 ignore
        noobj_mask = noobj_mask & (~ignore_mask)

        # ----------------------------------------------------
        # C) Objectness & Class loss
        # ----------------------------------------------------
        # objectness（正樣本）
        obj_loss_map = self.bce_loss(pred_obj_logit, gt_obj)
        obj_loss_pos = (obj_loss_map * obj_mask).sum()

        # objectness（負樣本，已扣除 ignore）
        obj_loss_neg = (obj_loss_map * noobj_mask).sum()

        # class loss（僅正樣本）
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
        介面和 YOLOv3Loss 完全一致：
        predictions: list[3]，每個 [B, G, G, A*(5+C)]
        targets    : list[3]，每個 [B, G, G, A, (5+C)]
        anchors    : list[3]，每個是該 scale 的 [(w,h), ...]
        """
        device = predictions[0].device

        # 強制在 FP32 下算 loss（和你 YOLOv3Loss 相同）
        predictions_fp32 = [pred.float() for pred in predictions]
        targets_fp32 = [t.float() for t in targets]

        total_box_loss     = torch.tensor(0.0, device=device)
        total_obj_loss_pos = torch.tensor(0.0, device=device)
        total_obj_loss_neg = torch.tensor(0.0, device=device)
        total_cls_loss     = torch.tensor(0.0, device=device)
        total_num_pos = 0.0
        total_num_neg = 0.0

        for pred, gt, anchors in zip(predictions_fp32, targets_fp32, self.anchors):
            scale_losses = self._compute_scale_loss(pred, gt, anchors)
            total_box_loss     += scale_losses['box']
            total_obj_loss_pos += scale_losses['obj_pos']
            total_obj_loss_neg += scale_losses['obj_neg']
            total_cls_loss     += scale_losses['cls']
            total_num_pos      += scale_losses['num_pos']
            total_num_neg      += scale_losses['num_neg']

        # ---- 正規化（避免 0 除）----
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
            "total": total_loss,
            "box": total_box_loss,
            "obj": total_obj_loss,
            "noobj": total_noobj_loss,
            "cls": total_cls_loss,
        }
