"""Faster R-CNN (Ren et al., NIPS 2015) tren SoICT-24.

Thay doi duy nhat so voi Fast R-CNN: **nguon proposal**.
  Fast R-CNN : Selective Search tren CPU, ~28 s CPU/anh, khong hoc duoc
  Faster R-CNN: Region Proposal Network - mot mang conv nho dung CHUNG feature
                map voi dau phan loai, nen proposal gan nhu mien phi va duoc HOC

Backbone, RoI pooling, dau phan loai + hoi quy deu dung lai y nguyen tu
`models.FastRCNN`, nen bang so sanh chi khac dung mot bien.

Thiet ke anchor o day KHAC bai bao vi du lieu khac han:
  anchor goc (128,256,512) px cho recall@0.5 = 0.060 tren SoICT-24 (do thuc te),
  vi xe may trung vi chi 31 px. Dung (12,20,32,52,84,136,220) x (0.5,1,2).

Huan luyen: xap xi gop chung (approximate joint training) - mot mat mat 4 thanh phan
  L = L_rpn_cls + L_rpn_reg + L_roi_cls + L_roi_reg
gradient cua proposal khong truyen qua phep NMS (nhu ban cai dat goc).
"""
import argparse, json, math, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import nms

import common, models
from fast_rcnn import BBOX_STD, scale_of

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Anchor chon theo phan bo kich co thuc te cua SoICT-24 (xem phan tich trong README)
SCALES = [12, 20, 32, 52, 84, 136, 220]
RATIOS = [0.5, 1.0, 2.0]


def make_anchors(fh, fw, stride, scales=SCALES, ratios=RATIOS, device="cpu"):
    """Tra ve (k*fh*fw, 4) xyxy, thu tu KHOP voi layout kenh cua conv RPN:
    chi so = loai_anchor * (fh*fw) + vi_tri."""
    ys, xs = torch.meshgrid(torch.arange(fh, device=device, dtype=torch.float32),
                            torch.arange(fw, device=device, dtype=torch.float32),
                            indexing="ij")
    cx = (xs.reshape(-1) + 0.5) * stride
    cy = (ys.reshape(-1) + 0.5) * stride
    out = []
    for s in scales:
        for r in ratios:
            w = s * math.sqrt(r); h = s / math.sqrt(r)
            out.append(torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
    return torch.cat(out)


class RPN(nn.Module):
    """3x3 conv dung chung -> hai nhanh 1x1: objectness (k) va delta box (4k).

    Dung sigmoid + BCE cho objectness (tuong duong softmax 2k cua bai bao,
    it tham so hon mot nua).
    """

    def __init__(self, in_ch, n_anchors, mid=512):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, mid, 3, padding=1)
        self.obj = nn.Conv2d(mid, n_anchors, 1)
        self.reg = nn.Conv2d(mid, n_anchors * 4, 1)
        self.k = n_anchors
        for m in (self.conv, self.obj, self.reg):
            nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)

    def forward(self, fmap):
        t = F.relu(self.conv(fmap))
        o = self.obj(t)                                   # (B,k,fh,fw)
        d = self.reg(t)                                   # (B,4k,fh,fw)
        B, _, fh, fw = o.shape
        o = o.reshape(B, self.k * fh * fw)
        d = d.reshape(B, self.k, 4, fh, fw).permute(0, 1, 3, 4, 2).reshape(B, -1, 4)
        return o, d


def decode(anchors, deltas):
    """Ap delta vao anchor (cung tham so hoa nhu R-CNN)."""
    w = anchors[:, 2] - anchors[:, 0]; h = anchors[:, 3] - anchors[:, 1]
    cx = anchors[:, 0] + 0.5 * w;      cy = anchors[:, 1] + 0.5 * h
    nx = cx + deltas[:, 0] * w;        ny = cy + deltas[:, 1] * h
    nw = w * torch.exp(deltas[:, 2].clamp(-4, 4))
    nh = h * torch.exp(deltas[:, 3].clamp(-4, 4))
    return torch.stack([nx - nw / 2, ny - nh / 2, nx + nw / 2, ny + nh / 2], 1)


def encode(src, gt):
    w = (src[:, 2] - src[:, 0]).clamp(min=1e-3); h = (src[:, 3] - src[:, 1]).clamp(min=1e-3)
    cx = src[:, 0] + 0.5 * w; cy = src[:, 1] + 0.5 * h
    gw = (gt[:, 2] - gt[:, 0]).clamp(min=1e-3); gh = (gt[:, 3] - gt[:, 1]).clamp(min=1e-3)
    gcx = gt[:, 0] + 0.5 * gw; gcy = gt[:, 1] + 0.5 * gh
    return torch.stack([(gcx - cx) / w, (gcy - cy) / h,
                        torch.log(gw / w), torch.log(gh / h)], 1)


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return a.new_zeros((len(a), len(b)))
    ix1 = torch.max(a[:, None, 0], b[None, :, 0]); iy1 = torch.max(a[:, None, 1], b[None, :, 1])
    ix2 = torch.min(a[:, None, 2], b[None, :, 2]); iy2 = torch.min(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter).clamp(min=1e-9)


def box_ioa(a, b):
    """Giao / dien tich cua A (khong phai hop nhat). Dung de khop vung ignore:
    vung ignore la khoi dam dong lon nen mot anchor nho nam tron trong do co IoU
    rat thap ma IoA = 1. Cung quy uoc canh nhu box_iou o tren (khong +1)."""
    if len(a) == 0 or len(b) == 0:
        return a.new_zeros((len(a), len(b)))
    ix1 = torch.max(a[:, None, 0], b[None, :, 0]); iy1 = torch.max(a[:, None, 1], b[None, :, 1])
    ix2 = torch.min(a[:, None, 2], b[None, :, 2]); iy2 = torch.min(a[:, None, 3], b[None, :, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    aa = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])).clamp(min=1e-9)
    return inter / aa[:, None]


def iou_reduce(anchors, gt, chunk=1 << 16):
    """Thu gon box_iou(anchors, gt) THEO LO, khong dung ma tran day du.

    Can dung bon dai luong, khong can ca ma tran:
      max_iou, arg   : max/argmax theo chieu GT cho tung anchor (quy tac (a))
      best_v, best_i : max/argmax theo chieu ANCHOR cho tung GT  (quy tac (b))

    Vi sao phai chia lo: o stride 8, anh 1000px cho ~328k anchor; anh dong nhat
    cua CrowdHuman co 458 box -> ma tran 150M o, va box_iou tao bay ban trung
    gian cung kich thuoc -> OOM tren GPU 4 GB (da gap thuc te 2026-12-03).
    Chia lo theo anchor cho ket qua Y HET vi moi hang nam tron trong mot lo;
    bo nho dinh chi con chunk x len(gt).

    Hoa giai dong nhat: argmax cua torch lay o DAU TIEN khi bang nhau, nen o day
    dung 'cv > best_v' (lon hon ngat) de giu lo som hon -- khop voi ious.argmax(0).
    """
    A, G = len(anchors), len(gt)
    max_iou = anchors.new_zeros(A)
    arg = torch.zeros(A, dtype=torch.long, device=anchors.device)
    best_v = anchors.new_full((G,), -1.0)
    best_i = torch.zeros(G, dtype=torch.long, device=anchors.device)
    for st in range(0, A, chunk):
        en = min(st + chunk, A)
        m = box_iou(anchors[st:en], gt)
        mv, ma = m.max(1)
        max_iou[st:en] = mv
        arg[st:en] = ma
        cv, ci = m.max(0)
        upd = cv > best_v
        best_i[upd] = ci[upd] + st
        best_v[upd] = cv[upd]
        del m
    return max_iou, arg, best_v, best_i


def ioa_max(a, b, chunk=1 << 16):
    """max box_ioa(a, b) theo chieu b, tinh theo lo. Xem iou_reduce."""
    out = a.new_zeros(len(a))
    for st in range(0, len(a), chunk):
        en = min(st + chunk, len(a))
        out[st:en] = box_ioa(a[st:en], b).max(1).values
    return out


def rpn_targets(anchors, gt, img_h, img_w, pos_iou=0.7, neg_iou=0.3,
                n_sample=256, pos_frac=0.5, allow_outside=False,
                ig=None, ignore_ioa=0.5):
    """Gan nhan anchor: 1 duong, 0 nen, -1 bo qua.

    Hai quy tac cua bai bao:
      (a) IoU >= 0.7 voi bat ky GT -> duong;
      (b) anchor co IoU CAO NHAT voi moi GT cung la duong, ke ca < 0.7.
    Quy tac (b) la bat buoc o day: chi 29.5% GT co anchor dat 0.7 (stride 16),
    khong co (b) thi phan lon GT khong co mau duong nao.
    """
    A = len(anchors)
    labels = anchors.new_full((A,), -1, dtype=torch.long)
    if not allow_outside:                        # bai bao: bo anchor vuot bien khi huan luyen
        inside = ((anchors[:, 0] >= -8) & (anchors[:, 1] >= -8) &
                  (anchors[:, 2] < img_w + 8) & (anchors[:, 3] < img_h + 8))
    else:
        inside = torch.ones(A, dtype=torch.bool, device=anchors.device)
    reg_tgt = anchors.new_zeros((A, 4))
    if len(gt) == 0:
        labels[inside] = 0
    else:
        max_iou, arg, _, best_per_gt = iou_reduce(anchors, gt)
        labels[inside & (max_iou < neg_iou)] = 0
        labels[inside & (max_iou >= pos_iou)] = 1
        labels[best_per_gt] = 1                  # quy tac (b)
        reg_tgt = encode(anchors, gt[arg])

    # Anchor nam trong vung ignore: chuyen tu nen (0) sang bo qua (-1). Nhan -1
    # da la co che san cua ham nay nen khong phai them duong di moi. Chi doi nhung
    # anchor dang la 0 -- anchor duong (ke ca do quy tac (b)) van giu nguyen, cung
    # thu tu uu tien nhu luc cham diem: khop GT that thang vung ignore.
    if ig is not None and len(ig):
        in_ig = ioa_max(anchors, ig) >= ignore_ioa
        labels[in_ig & (labels == 0)] = -1

    pos = torch.nonzero(labels == 1).flatten()
    n_pos = int(min(len(pos), round(n_sample * pos_frac)))
    if len(pos) > n_pos:
        labels[pos[torch.randperm(len(pos), device=pos.device)[n_pos:]]] = -1
        pos = torch.nonzero(labels == 1).flatten()
    neg = torch.nonzero(labels == 0).flatten()
    n_neg = n_sample - len(pos)
    if len(neg) > n_neg:
        labels[neg[torch.randperm(len(neg), device=neg.device)[n_neg:]]] = -1
    return labels, reg_tgt


@torch.no_grad()
def gen_proposals(anchors, obj, deltas, img_h, img_w, pre_nms=12000, post_nms=2000,
                  nms_thr=0.7, min_size=8):
    """Giai ma anchor -> box, loc, NMS, giu top-N. Khong truyen gradient (nhu ban goc)."""
    scores = obj.detach().flatten()
    boxes = decode(anchors, deltas.detach())
    boxes[:, 0].clamp_(0, img_w - 1); boxes[:, 1].clamp_(0, img_h - 1)
    boxes[:, 2].clamp_(0, img_w - 1); boxes[:, 3].clamp_(0, img_h - 1)
    keep = ((boxes[:, 2] - boxes[:, 0]) >= min_size) & ((boxes[:, 3] - boxes[:, 1]) >= min_size)
    boxes, scores = boxes[keep], scores[keep]
    if len(boxes) == 0:
        return boxes
    if len(boxes) > pre_nms:
        top = scores.topk(pre_nms).indices
        boxes, scores = boxes[top], scores[top]
    k = nms(boxes.float(), scores.float(), nms_thr)[:post_nms]
    return boxes[k]


def roi_targets(props, gt_boxes, gt_labels, n_roi=128, fg_frac=0.25,
                fg_thr=0.5, bg_lo=0.0, ig=None, ignore_ioa=0.5):
    """Lay mau RoI cho dau phan loai: 25% foreground nhu Fast R-CNN.
    GT box duoc dua vao tap ung vien (giup on dinh khi RPN con kem o dau)."""
    if len(gt_boxes):
        props = torch.cat([props, gt_boxes])
    if len(props) == 0 or len(gt_boxes) == 0:
        n = min(n_roi, len(props))
        return props[:n], props.new_zeros(n, dtype=torch.long), props.new_zeros((n, 4))
    ious = box_iou(props, gt_boxes)
    max_iou, arg = ious.max(1)
    fg = torch.nonzero(max_iou >= fg_thr).flatten()
    is_bg = (max_iou < fg_thr) & (max_iou >= bg_lo)
    if ig is not None and len(ig):
        is_bg = is_bg & (box_ioa(props, ig).max(1).values < ignore_ioa)
    bg = torch.nonzero(is_bg).flatten()
    n_fg = int(min(len(fg), round(n_roi * fg_frac)))
    if len(fg) > n_fg:
        fg = fg[torch.randperm(len(fg), device=fg.device)[:n_fg]]
    n_bg = n_roi - len(fg)
    if len(bg) > n_bg:
        bg = bg[torch.randperm(len(bg), device=bg.device)[:n_bg]]
    elif len(bg) < n_bg and len(bg) > 0:
        bg = bg[torch.randint(0, len(bg), (n_bg,), device=bg.device)]
    sel = torch.cat([fg, bg])
    labels = torch.zeros(len(sel), dtype=torch.long, device=props.device)
    labels[:len(fg)] = gt_labels[arg[fg]] + 1
    tgt = props.new_zeros((len(sel), 4))
    if len(fg):
        std = torch.as_tensor(BBOX_STD, device=props.device)
        tgt[:len(fg)] = encode(props[fg], gt_boxes[arg[fg]]) / std
    return props[sel], labels, tgt


class FasterRCNN(nn.Module):
    def __init__(self, arch="vgg16", n_classes=4, pretrained=True, stride=16,
                 scales=SCALES, ratios=RATIOS):
        super().__init__()
        self.det = models.FastRCNN(arch, n_classes, pretrained, stride=stride)
        self.rpn = RPN(self.det.feat_c, len(scales) * len(ratios))
        self.stride, self.scales, self.ratios = stride, scales, ratios
        self.arch = arch
        self._cache = {}

    def anchors_for(self, fh, fw, device):
        key = (fh, fw, str(device))
        if key not in self._cache:
            self._cache[key] = make_anchors(fh, fw, self.stride, self.scales,
                                            self.ratios, device)
        return self._cache[key]

    def forward(self, img, gt_boxes=None, gt_labels=None, args=None, train=True,
                ig_boxes=None):
        fmap = self.det.backbone(img)
        B, _, fh, fw = fmap.shape
        assert B == 1, "Faster R-CNN o day chay 1 anh/iter nhu bai bao"
        anchors = self.anchors_for(fh, fw, fmap.device)
        obj, dlt = self.rpn(fmap)
        H, W = img.shape[2], img.shape[3]

        if not train:
            props = gen_proposals(anchors, obj[0].float(), dlt[0].float(), H, W,
                                  args.pre_nms_test, args.post_nms_test, args.rpn_nms)
            if len(props) == 0:
                return None, None, None
            rois = torch.cat([props.new_zeros(len(props), 1), props], 1)
            cs, bp = self.det.head(fmap, rois, chunk=args.roi_chunk)
            return props, cs, bp

        # --- mat mat RPN
        lab, rtgt = rpn_targets(anchors, gt_boxes, H, W, args.rpn_pos_iou,
                                args.rpn_neg_iou, args.rpn_batch, ig=ig_boxes)
        sel = lab >= 0
        l_rpn_cls = F.binary_cross_entropy_with_logits(
            obj[0][sel].float(), lab[sel].float())
        pos = lab == 1
        n_norm = max(int(sel.sum()), 1)
        l_rpn_reg = (models.smooth_l1(dlt[0][pos].float(), rtgt[pos], beta=1.0 / 9).sum()
                     / n_norm) if pos.any() else obj.sum() * 0

        # --- mat mat dau RoI
        props = gen_proposals(anchors, obj[0].float(), dlt[0].float(), H, W,
                              args.pre_nms_train, args.post_nms_train, args.rpn_nms)
        rois_b, rlab, rtg = roi_targets(props, gt_boxes, gt_labels, args.rois_per_img,
                                        ig=ig_boxes)
        rois = torch.cat([rois_b.new_zeros(len(rois_b), 1), rois_b], 1)
        cs, bp = self.det.head(fmap, rois)
        l_cls = F.cross_entropy(cs.float(), rlab)
        fgm = rlab > 0
        if fgm.any():
            bpv = bp.float().view(-1, cs.shape[1], 4)[fgm, rlab[fgm]]
            l_reg = models.smooth_l1(bpv, rtg[fgm]).sum() / max(len(rlab), 1)
        else:
            l_reg = cs.sum() * 0
        return (l_rpn_cls, l_rpn_reg, l_cls, l_reg), (cs, rlab), len(props)


# ------------------------------------------------------------------ du lieu
class DetDataset(Dataset):
    """Chi can anh + GT box. KHONG can proposal - do la toan bo y nghia cua RPN.

    (Fast R-CNN phai doc file proposal 53 MB da ton 90 phut CPU de sinh.)
    """

    def __init__(self, ids, anns, short=600, max_size=1000, flip=True,
                 aug=False, scales=None, hsv=(0.015, 0.7, 0.4), translate=0.1):
        """aug=False giu DUNG hanh vi cu (chi lat ngang p=0.5) nen moi ket qua
        truoc 2026-12-09 tai lap duoc y nguyen.

        aug=True them ba thu, chon theo dung loai ultralytics dung cho YOLOv8 va
        an toan voi toa do hop:
          - multi-scale: `short` lay ngau nhien trong `scales` (ung voi scale 0.5)
          - photometric: lech hue / gain saturation,value (ung voi hsv_*)
          - translate: dich anh toi da `translate` lan canh (ung voi translate 0.1)
        KHONG lam mosaic (phai viet lai pipeline ghep 4 anh) va KHONG lam
        rotation -- chinh du an nay da loai anh dem cua SoICT vi Roboflow xoay
        noi dung trong box, xem README muc "Du lieu".
        """
        self.ids = [i for i in ids if anns[i]["boxes"]]
        self.anns = anns
        self.short, self.max_size, self.flip = short, max_size, flip
        self.aug = aug
        self.scales = list(scales) if scales else [short]
        self.hsv, self.translate = hsv, translate

    def _photometric(self, img):
        """Lech hue, nhan gain cho saturation va value. Hop khong doi."""
        hg, sg, vg = self.hsv
        r = np.random.uniform(-1, 1, 3) * np.array([hg, sg, vg]) + 1
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
        x = np.arange(256, dtype=np.float32)
        lut_h = ((x * r[0]) % 180).astype(np.uint8)
        lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
        lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
        img = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s),
                         cv2.LUT(val, lut_v)))
        return cv2.cvtColor(img, cv2.COLOR_HSV2RGB)

    def _translate(self, img, boxes, labels, ig):
        """Dich anh, cat hop theo khung moi, BO hop con lai qua it.

        Tra ve None neu khong con hop nao -- luc do ben goi giu nguyen anh cu,
        vi mot anh khong co GT thi khong cho RPN hoc duoc gi.
        """
        h, w = img.shape[:2]
        dx = int(round(np.random.uniform(-self.translate, self.translate) * w))
        dy = int(round(np.random.uniform(-self.translate, self.translate) * h))
        if dx == 0 and dy == 0:
            return img, boxes, labels, ig
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        out = cv2.warpAffine(img, M, (w, h), borderValue=(114, 114, 114))
        b = boxes.copy()
        b[:, [0, 2]] += dx
        b[:, [1, 3]] += dy
        area0 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        # LUU Y: b[:, [0,2]] la ban sao (advanced indexing), nen
        # np.clip(..., out=b[:, [0,2]]) KHONG ghi vao b. Phai clip tung cot.
        for c, hi in ((0, w - 1), (2, w - 1), (1, h - 1), (3, h - 1)):
            b[:, c] = np.clip(b[:, c], 0, hi)
        bw = b[:, 2] - b[:, 0]; bh = b[:, 3] - b[:, 1]
        keep = (bw >= 2) & (bh >= 2) & ((bw * bh) >= 0.25 * np.maximum(area0, 1e-6))
        if not keep.any():
            return img, boxes, labels, ig
        g = ig
        if len(ig):
            g = ig.copy()
            g[:, [0, 2]] += dx
            g[:, [1, 3]] += dy
            for c, hi in ((0, w - 1), (2, w - 1), (1, h - 1), (3, h - 1)):
                g[:, c] = np.clip(g[:, c], 0, hi)
            g = g[(g[:, 2] - g[:, 0] >= 2) & (g[:, 3] - g[:, 1] >= 2)]
        return out, b[keep], labels[keep], g

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        a = self.anns[i]
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / a["file"])), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        short = (int(np.random.choice(self.scales)) if self.aug else self.short)
        # Giu ti le short/max_size cua cau hinh goc, neu khong thi voi anh
        # 1920x1080 moi muc short deu bi max_size ep ve cung mot kich thuoc.
        max_size = (int(round(short * self.max_size / self.short))
                    if self.aug else self.max_size)
        s = scale_of(H, W, short, max_size)
        img = cv2.resize(img, (int(round(W * s)), int(round(H * s))),
                         interpolation=cv2.INTER_LINEAR)
        boxes = np.asarray(a["boxes"], np.float32).reshape(-1, 4) * s
        labels = np.asarray(a["labels"], np.int64)
        # vung ignore phai di qua DUNG cung phep co gian va lat nhu hop GT,
        # neu khong no se che sai cho va con hai hon la khong co
        ig = np.asarray(a.get("ignore") or [], np.float32).reshape(-1, 4) * s
        if self.aug:
            img = self._photometric(img)
            img, boxes, labels, ig = self._translate(img, boxes, labels, ig)
        if self.flip and np.random.rand() < 0.5:
            img = img[:, ::-1].copy()
            w = img.shape[1]
            x1 = w - 1 - boxes[:, 2].copy(); x2 = w - 1 - boxes[:, 0].copy()
            boxes[:, 0], boxes[:, 2] = x1, x2
            if len(ig):
                gx1 = w - 1 - ig[:, 2].copy(); gx2 = w - 1 - ig[:, 0].copy()
                ig[:, 0], ig[:, 2] = gx1, gx2
        return (torch.from_numpy(img).permute(2, 0, 1).contiguous(),
                torch.from_numpy(boxes), torch.from_numpy(labels), i,
                torch.from_numpy(ig))


def collate1(batch):
    im, b, l, i, ig = batch[0]
    return im[None], b, l, i, ig


# ------------------------------------------------------------------ huan luyen
def train(net, ds, args, out, start_it=0, opt_sd=None):
    dl = DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.workers,
                    collate_fn=collate1, pin_memory=True, drop_last=True,
                    persistent_workers=args.workers > 0)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    if opt_sd:
        opt.load_state_dict(opt_sd); print(f"  tiep tuc tu iter {start_it}")
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    net.train()
    it = start_it; t0 = time.time(); hist = []
    run = {k: 0.0 for k in ("rc", "rr", "cc", "cr", "acc", "np")}; run["n"] = 0
    while it < args.iters:
        for img, gtb, gtl, _, igb in dl:
            if it >= args.iters:
                break
            lr = args.lr * (0.1 if it >= args.lr_step else 1.0)
            for g in opt.param_groups:
                g["lr"] = lr
            img = models.normalize(img.to(DEV, non_blocking=True), DEV)
            gtb = gtb.to(DEV); gtl = gtl.to(DEV); igb = igb.to(DEV)
            with torch.autocast("cuda", torch.float16, enabled=args.amp):
                losses, (cs, rlab), n_prop = net(img, gtb, gtl, args, train=True,
                                                 ig_boxes=igb)
            l_rc, l_rr, l_cc, l_cr = losses
            loss = l_rc + args.lam_rpn * l_rr + l_cc + args.lam_roi * l_cr
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update()
            for k, v in zip(("rc", "rr", "cc", "cr"), (l_rc, l_rr, l_cc, l_cr)):
                run[k] += float(v)
            run["acc"] += float((cs.argmax(1) == rlab).float().mean())
            run["np"] += n_prop; run["n"] += 1
            it += 1
            if it % args.log_every == 0:
                n = run["n"]; done = it - start_it; el = time.time() - t0
                print(f"  iter {it}/{args.iters}  rpn[cls {run['rc']/n:.3f} reg {run['rr']/n:.3f}] "
                      f"roi[cls {run['cc']/n:.3f} reg {run['cr']/n:.3f}]  acc {run['acc']/n:.3f}  "
                      f"prop {run['np']/n:.0f}  lr {lr:.1e}  {el/done*1000:.0f} ms/iter  "
                      f"con {(args.iters-it)*el/done/60:.0f} phut", flush=True)
                hist.append({"iter": it, "rpn_cls": run["rc"]/n, "rpn_reg": run["rr"]/n,
                             "roi_cls": run["cc"]/n, "roi_reg": run["cr"]/n,
                             "acc": run["acc"]/n, "n_prop": run["np"]/n, "lr": lr})
                run = {k: 0.0 for k in run}; run["n"] = 0
            if it % args.save_every == 0:
                tmp = out / "model.pt.tmp"
                torch.save({"arch": net.arch, "sd": net.state_dict(), "it": it,
                            "opt": opt.state_dict(), "stride": net.stride}, tmp)
                tmp.replace(out / "model.pt")
    torch.save({"arch": net.arch, "sd": net.state_dict(), "it": it,
                "opt": opt.state_dict(), "stride": net.stride}, out / "model.pt")
    return hist, time.time() - t0


# -------------------------------------------------------------------- suy dien
@torch.no_grad()
def detect(net, img, args):
    net.eval()
    H0, W0 = img.shape[:2]
    s = scale_of(H0, W0, args.short, args.max_size)
    im = cv2.resize(img, (int(round(W0 * s)), int(round(H0 * s))),
                    interpolation=cv2.INTER_LINEAR)
    x = models.normalize(torch.from_numpy(im).permute(2, 0, 1)[None].to(DEV), DEV)
    with torch.autocast("cuda", torch.float16, enabled=args.amp):
        props, cs, bp = net(x, args=args, train=False)
    if props is None:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), 0
    prob = F.softmax(cs.float(), 1).cpu().numpy()
    deltas = bp.float().view(-1, common.NC + 1, 4).cpu().numpy() * BBOX_STD
    boxes = (props.float().cpu().numpy() / s)            # ve toa do anh goc

    ob, os_, ol = [], [], []
    for c in range(common.NC):
        sc = prob[:, c + 1]
        keep = np.nonzero(sc > args.score_thr)[0]
        if len(keep) == 0:
            continue
        if args.topk and len(keep) > args.topk:
            keep = keep[np.argsort(-sc[keep])[:args.topk]]
        bb = boxes[keep]
        if not args.no_bbox_reg:
            bb = common.bbox_apply(bb, deltas[keep, c + 1])
        bb = common.clip_boxes(bb, W0, H0)
        k2 = nms(torch.from_numpy(bb).float(), torch.from_numpy(sc[keep]).float(),
                 args.nms_thr).numpy()
        ob.append(bb[k2]); os_.append(sc[keep][k2]); ol.append(np.full(len(k2), c))
    if not ob:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), len(props)
    return np.concatenate(ob), np.concatenate(os_), np.concatenate(ol), len(props)


def run_eval(net, ids, anns, args):
    dets, gts, times, nprops = {}, {}, [], []
    for k, i in enumerate(ids, 1):
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        torch.cuda.synchronize(); t0 = time.time()
        b, s, l, npr = detect(net, img, args)
        torch.cuda.synchronize(); times.append(time.time() - t0)
        nprops.append(npr)
        dets[i] = (b, s, l)
        gts[i] = (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4), anns[i]["labels"])
        if k % 50 == 0 or k == len(ids):
            print(f"  eval {k}/{len(ids)}  {np.mean(times)*1000:.0f} ms/anh", flush=True)
    mAP, aps = common.eval_detections(dets, gts, args.iou_thr,
                                      ignores=common.ignores_of(anns, gts))
    return mAP, aps, float(np.mean(times)), float(np.mean(nprops)), dets, gts


# ---- recall cua proposal do RPN sinh ra, de so truc tiep voi Selective Search
@torch.no_grad()
def rpn_recall(net, ids, anns, args):
    net.eval()
    hit5 = hit7 = tot = 0; ns = []
    for i in ids:
        img = cv2.cvtColor(cv2.imread(str(DATA / "images" / anns[i]["file"])),
                           cv2.COLOR_BGR2RGB)
        H0, W0 = img.shape[:2]
        s = scale_of(H0, W0, args.short, args.max_size)
        im = cv2.resize(img, (int(round(W0 * s)), int(round(H0 * s))))
        x = models.normalize(torch.from_numpy(im).permute(2, 0, 1)[None].to(DEV), DEV)
        with torch.autocast("cuda", torch.float16, enabled=args.amp):
            fmap = net.det.backbone(x)
            obj, dlt = net.rpn(fmap)
        A = net.anchors_for(fmap.shape[2], fmap.shape[3], fmap.device)
        p = gen_proposals(A, obj[0].float(), dlt[0].float(), x.shape[2], x.shape[3],
                          args.pre_nms_test, args.post_nms_test, args.rpn_nms)
        ns.append(len(p))
        gtb = np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4)
        if len(gtb) and len(p):
            m = common.iou_matrix(gtb, p.cpu().numpy() / s).max(1)
            hit5 += int((m >= 0.5).sum()); hit7 += int((m >= 0.7).sum())
        tot += len(gtb)
    return hit5 / max(tot, 1), hit7 / max(tot, 1), float(np.mean(ns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="vgg16", choices=["alexnet", "vgg16"])
    ap.add_argument("--stride", type=int, default=16, choices=[16, 8])
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-step", type=int, default=15000)
    ap.add_argument("--rois-per-img", type=int, default=128)
    ap.add_argument("--rpn-batch", type=int, default=256)
    ap.add_argument("--rpn-pos-iou", type=float, default=0.5,
                    help="bai bao dung 0.7; o SoICT-24 nguong do chi cho 14.6 anchor "
                         "duong/anh (ti le 1:17) vi vat the nho so voi stride 16, "
                         "0.5 cho 94 anchor duong/anh (1:2) - da do")
    ap.add_argument("--rpn-neg-iou", type=float, default=0.3)
    ap.add_argument("--rpn-nms", type=float, default=0.7)
    ap.add_argument("--pre-nms-train", type=int, default=12000)
    ap.add_argument("--post-nms-train", type=int, default=2000)
    ap.add_argument("--pre-nms-test", type=int, default=6000)
    ap.add_argument("--post-nms-test", type=int, default=300)
    ap.add_argument("--lam-rpn", type=float, default=1.0)
    ap.add_argument("--lam-roi", type=float, default=1.0)
    ap.add_argument("--short", type=int, default=600)
    ap.add_argument("--max-size", type=int, default=1000)
    ap.add_argument("--all-train", action="store_true",
                    help="dung CA 5392 anh train (RPN khong can proposal nen lam duoc)")
    ap.add_argument("--eval-imgs", type=int, default=0)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"])
    ap.add_argument("--score-thr", type=float, default=0.001)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--nms-thr", type=float, default=0.3)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--roi-chunk", type=int, default=2048)
    ap.add_argument("--no-bbox-reg", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    # Augment. Mac dinh TAT => moi run truoc 2026-12-09 tai lap duoc y nguyen.
    ap.add_argument("--aug", action="store_true",
                    help="bat multi-scale + photometric + translate khi train")
    ap.add_argument("--aug-scales", default="480,576,672,800",
                    help="cac gia tri --short lay ngau nhien khi --aug")
    ap.add_argument("--aug-hsv", default="0.015,0.7,0.4",
                    help="lech hue, gain saturation, gain value (nhu ultralytics)")
    ap.add_argument("--aug-translate", type=float, default=0.1)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--stage", default="all", choices=["all", "train", "eval"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--data", default="")
    args = ap.parse_args()
    args.amp = bool(args.amp)
    global DATA
    if args.data:
        DATA = Path(args.data)
    out = Path(args.out) if args.out else \
        ROOT / "runs" / f"fasterrcnn_{args.arch}_s{args.stride}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    anns, splits = common.load_data(DATA)
    # mac dinh dung DUNG 1200 anh train nhu Fast R-CNN de so sanh chi khac nguon proposal
    meta = DATA / "proposals_train_meta.json"
    if args.all_train or not meta.exists():
        ids_tr = splits["train"]
    else:
        ids_tr = json.loads(meta.read_text())["ids"]
    # Danh sach anh de cham lay tu proposals meta, KHONG tu splits.json: meta la
    # ban ghi thuc su da sinh proposal cho nhung anh nao, va thuong la tap con
    # (vd data/splits.json khai test=1000 nhung meta chi co 500). Doc tu meta la
    # cach bao dam moi mo hinh -- ke ca YOLO khong can proposal -- duoc cham tren
    # DUNG cung tap anh. Xem muc canh bao trong README.
    # Bo du lieu khong he co proposal (vd data_hust_*, chi dung cho Faster R-CNN
    # va YOLO) thi khong co meta; luc do splits.json la nguon duy nhat va dung.
    ev_meta = DATA / f"proposals_{args.eval_split}_meta.json"
    if ev_meta.exists():
        ids_ev = json.loads(ev_meta.read_text())["ids"]
    else:
        ids_ev = splits[args.eval_split]
        print(f"khong co {ev_meta.name} -> lay {len(ids_ev)} id tu splits.json"
              f"['{args.eval_split}']. Chi so sanh duoc voi run khac cung cham"
              f" tren dung tap nay.")
    if args.eval_imgs:
        ids_ev = sorted(ids_ev)[:args.eval_imgs]
    else:
        ids_ev = sorted(ids_ev)

    net = FasterRCNN(args.arch, common.NC, pretrained=True, stride=args.stride).to(DEV)
    ck = out / "model.pt"
    res = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    res.setdefault("config", {k: v for k, v in vars(args).items()
                              if isinstance(v, (int, float, str, bool, list))})
    res["config"]["anchor_scales"] = SCALES
    res["config"]["anchor_ratios"] = RATIOS
    # CHI ghi khi that su huan luyen. Buoc '--stage eval' chay sau do khong co
    # --all-train nen ids_tr cua no la 1200 id tu proposals_train_meta.json; gan
    # vo dieu kien o day se GHI DE len con so that (4998) va lam run all-train
    # trong nhu chi train 1200 anh. Da gap dem 2026-12-03 voi p_faster_s*_all.
    if args.stage in ("all", "train"):
        res["config"]["n_train_imgs"] = len(ids_tr)

    start_it, opt_sd = 0, None
    if args.resume and ck.exists():
        sd = torch.load(ck, map_location=DEV)
        net.load_state_dict(sd["sd"]); start_it = sd.get("it", 0); opt_sd = sd.get("opt")
        print(f"nap {ck}: da chay {start_it}/{args.iters} iter")
        if start_it >= args.iters:
            args.stage = "eval"
    if args.stage == "eval" and not ck.exists():
        # Truoc day dieu kien duoi la '... or not ck.exists()', nen --stage eval
        # thieu checkpoint se AM THAM huan luyen lai bang tham so mac dinh roi
        # ghi ket qua vao dung thu muc run do -- dem 2026-12-03 no tao ra
        # p_faster_s8_all mang nhan 'all-train 40k' nhung thuc chat la 1200 anh
        # x 20k iter. Thieu checkpoint la loi, phai bao chu khong doan.
        raise SystemExit(f"--stage eval nhung khong co {ck}. Chay train truoc.")
    if args.stage in ("all", "train"):
        ds = DetDataset(ids_tr, anns, args.short, args.max_size,
                        aug=args.aug,
                        scales=[int(x) for x in args.aug_scales.split(",")],
                        hsv=tuple(float(x) for x in args.aug_hsv.split(",")),
                        translate=args.aug_translate)
        if args.aug:
            print(f"AUGMENT bat: scales={args.aug_scales} hsv={args.aug_hsv} "
                  f"translate={args.aug_translate} flip=0.5", flush=True)
        print(f"[faster-rcnn {args.arch} stride {args.stride}] {len(ds)} anh train, "
              f"KHONG dung proposal ngoai")
        print(f"anchor: {len(SCALES)}x{len(RATIOS)} = {len(SCALES)*len(RATIOS)} loai/vi tri")
        print(f"=== Huan luyen gop chung, 4 thanh phan mat mat ({args.iters} iter) ===",
              flush=True)
        hist, sec = train(net, ds, args, out, start_it, opt_sd)
        res["train_hist"] = res.get("train_hist", []) + hist
        res["train_sec"] = (res.get("train_sec") or 0) + sec
        del ds
    elif not args.resume:
        net.load_state_dict(torch.load(ck, map_location=DEV)["sd"])
        print(f"nap model tu {ck}")

    print(f"=== Recall cua proposal RPN tren {args.eval_split} ===", flush=True)
    r5, r7, npr = rpn_recall(net, ids_ev[:100], anns, args)
    print(f"  {npr:.0f} proposal/anh  recall@0.5 = {r5:.4f}  recall@0.7 = {r7:.4f}"
          f"   (Selective Search: 11647 proposal/anh, recall@0.5 = 0.9021)")
    res["rpn_recall"] = {"recall@0.5": r5, "recall@0.7": r7, "n_props": npr,
                         "n_imgs": len(ids_ev[:100])}

    print(f"=== Danh gia tren {args.eval_split} ===", flush=True)
    mAP, aps, sec, npr2, dets, gts = run_eval(net, ids_ev, anns, args)
    print(f"\nmAP@{args.iou_thr} = {mAP:.4f}   ({sec*1000:.0f} ms/anh, {npr2:.0f} proposal/anh)")
    for c, a in zip(common.CLASSES, aps):
        print(f"  AP {c:10s} {a:.4f}")
    mAP75, aps75 = common.eval_detections(dets, gts, 0.75,
                                          ignores=common.ignores_of(anns, gts))
    print(f"mAP@0.75 = {mAP75:.4f}   <- ghi tu dong, dung de khuyen nghi mo hinh"
          f" chi bang mAP@0.5")
    res[f"eval_{args.eval_split}"] = {
        "mAP": mAP, "AP": dict(zip(common.CLASSES, aps)),
        "mAP75": mAP75, "AP75": dict(zip(common.CLASSES, aps75)),
        "sec_per_img": sec,
        "n_imgs": len(dets), "mean_props": npr2, "score_thr": args.score_thr,
        "nms_thr": args.nms_thr, "needs_selective_search": False}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"dets_{args.eval_split}.npz",
                        **{f"{k}|{n}": v[n] for k, v in dets.items() for n in range(3)})
    print(f"luu vao {out}")


if __name__ == "__main__":
    main()
