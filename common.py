"""Ham dung chung: IoU, bien doi box, mAP kieu VOC, nap du lieu."""
import json
from pathlib import Path

import numpy as np

CLASSES = ["motorbike", "car", "bus", "truck"]
NC = len(CLASSES)


def set_classes(names):
    """Doi bo lop dang dung cho ca chuong trinh.

    CLASSES/NC la bien cap module va duoc tra cuu luc chay o moi noi, tru hai
    cho tung bat NC lam gia tri mac dinh luc dinh nghia ham -- da sua thanh None
    roi phan giai luc goi. Neu them cho moi, dung `n=None` chu dung `n=NC`.
    """
    global CLASSES, NC
    CLASSES = list(names)
    NC = len(CLASSES)
    return CLASSES


def load_data(root="data"):
    root = Path(root)
    anns = json.loads((root / "annotations.json").read_text())
    splits = json.loads((root / "splits.json").read_text())
    sub = root / "subset.json"
    if sub.exists():
        splits.update(json.loads(sub.read_text()))
    # splits.json mang theo bo lop cua chinh dataset do (prep_data.py va
    # prep_crowdhuman.py deu ghi khoa "classes" la danh sach ten lop), nen doi
    # dataset khong phai sua code.
    names = splits.get("classes")
    if isinstance(names, list) and names and all(isinstance(x, str) for x in names):
        set_classes(names)
    return anns, splits


def iou_matrix(a, b):
    """a:(N,4) b:(M,4) xyxy -> (N,M). Box coi la vung dong [x1,x2] nen +1 pixel."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ar_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ar_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(ar_a[:, None] + ar_b[None, :] - inter, 1e-9)


def bbox_transform(src, gt):
    """Tham so hoa cua R-CNN (phu luc C): t = (dx,dy,dw,dh) bat bien ti le."""
    sw = src[:, 2] - src[:, 0]; sh = src[:, 3] - src[:, 1]
    sx = src[:, 0] + 0.5 * sw;  sy = src[:, 1] + 0.5 * sh
    gw = gt[:, 2] - gt[:, 0];   gh = gt[:, 3] - gt[:, 1]
    gx = gt[:, 0] + 0.5 * gw;   gy = gt[:, 1] + 0.5 * gh
    sw = np.maximum(sw, 1e-3); sh = np.maximum(sh, 1e-3)
    return np.stack([(gx - sx) / sw, (gy - sy) / sh,
                     np.log(np.maximum(gw, 1e-3) / sw),
                     np.log(np.maximum(gh, 1e-3) / sh)], 1)


def bbox_apply(src, deltas):
    sw = src[:, 2] - src[:, 0]; sh = src[:, 3] - src[:, 1]
    sx = src[:, 0] + 0.5 * sw;  sy = src[:, 1] + 0.5 * sh
    cx = sx + deltas[:, 0] * sw; cy = sy + deltas[:, 1] * sh
    w = sw * np.exp(np.clip(deltas[:, 2], -4, 4))
    h = sh * np.exp(np.clip(deltas[:, 3], -4, 4))
    return np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], 1)


def clip_boxes(b, w, h):
    b = b.copy()
    b[:, 0] = np.clip(b[:, 0], 0, w - 1); b[:, 1] = np.clip(b[:, 1], 0, h - 1)
    b[:, 2] = np.clip(b[:, 2], 0, w - 1); b[:, 3] = np.clip(b[:, 3], 0, h - 1)
    return b


def ioa_matrix(a, b):
    """Giao chia dien tich cua A (khong phai hop nhat). a:(N,4) b:(M,4) xyxy -> (N,M).

    Dung de khop du doan voi vung ignore. IoU khong dung duoc o day: vung ignore
    thuong la mot khoi dam dong lon, nen mot du doan nho nam tron trong do co IoU
    rat thap nhung IoA = 1. COCO xu ly `iscrowd` va CrowdHuman xu ly `ignore` cung
    theo cach nay.
    """
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1 + 1, 0, None) * np.clip(iy2 - iy1 + 1, 0, None)
    area_a = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    return inter / np.maximum(area_a[:, None], 1e-9)


def voc_ap(rec, prec):
    """AP bang dien tich duoi duong PR (noi suy don dieu, kieu VOC2010+/COCO)."""
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def ignores_of(anns, ids):
    """{id: (K,4)} lay tu khoa "ignore" cua annotations.json.

    Tra ve None neu dataset khong co vung ignore nao (nhu SoICT), de
    eval_detections chay y nguyen duong cu.
    """
    out = {}
    for i in ids:
        ig = anns[i].get("ignore")
        if ig:
            out[i] = np.asarray(ig, np.float64).reshape(-1, 4)
    return out or None


def eval_detections(dets, gts, iou_thr=0.5, n_classes=None,
                    ignores=None, ignore_ioa=0.5):
    """dets: {img_id: (boxes(N,4), scores(N,), labels(N,))}
       gts:  {img_id: (boxes(M,4), labels(M,))}
       ignores: {img_id: boxes(K,4)} hoac None -- cac vung KHONG cham diem

    Tra ve (mAP, [AP moi lop]) theo giao thuc VOC: moi GT khop toi da 1 det,
    det thua la duong tinh sai.

    Vung ignore (CrowdHuman `extra.ignore=1`, MOT distractor/crowd, COCO
    `iscrowd`): mot du doan bi LOAI khoi bang xep hang -- khong tinh la dung
    cung khong tinh la sai -- khi no vua khong khop GT that nao, vua co
    IoA >= ignore_ioa voi mot vung ignore. Thu tu nay quan trong: du doan bat
    dung mot GT that van la dung du no nam trong vung ignore.

    Vung ignore khong thuoc lop nao (class-agnostic) va khong vao mau so cua
    recall, dung voi ca CrowdHuman va MOT."""
    if n_classes is None:
        n_classes = NC
    aps = []
    for c in range(n_classes):
        recs = []
        npos = 0
        gt_by_img = {}
        for img, (gb, gl) in gts.items():
            m = np.asarray(gl) == c
            gb_c = np.asarray(gb, np.float64).reshape(-1, 4)[m]
            gt_by_img[img] = [gb_c, np.zeros(len(gb_c), bool)]
            npos += len(gb_c)
        if npos == 0:
            aps.append(float("nan")); continue
        for img, (db, ds, dl) in dets.items():
            m = np.asarray(dl) == c
            if m.sum() == 0:
                continue
            for box, sc in zip(np.asarray(db, np.float64).reshape(-1, 4)[m],
                               np.asarray(ds, np.float64)[m]):
                recs.append((sc, img, box))
        if not recs:
            aps.append(0.0); continue
        recs.sort(key=lambda r: -r[0])
        tp = np.zeros(len(recs)); fp = np.zeros(len(recs))
        keep = np.ones(len(recs), bool)
        for k, (sc, img, box) in enumerate(recs):
            gb_c, used = gt_by_img.get(img, [np.zeros((0, 4)), np.zeros(0, bool)])
            if len(gb_c):
                ious = iou_matrix(box[None], gb_c)[0]
                j = int(ious.argmax())
                if ious[j] >= iou_thr and not used[j]:
                    tp[k] = 1; used[j] = True
                    continue
            # khong khop GT that -> xem co roi vao vung ignore khong
            ig = ignores.get(img) if ignores else None
            if ig is not None and len(ig) and \
                    ioa_matrix(box[None], ig)[0].max() >= ignore_ioa:
                keep[k] = False
            else:
                fp[k] = 1
        tp = np.cumsum(tp[keep]); fp = np.cumsum(fp[keep])
        rec = tp / npos
        prec = tp / np.maximum(tp + fp, 1e-9)
        aps.append(voc_ap(rec, prec))
    valid = [a for a in aps if a == a]
    return (float(np.mean(valid)) if valid else float("nan")), aps


def proposal_recall(props, gtb, thrs=(0.5, 0.7)):
    if len(gtb) == 0:
        return {t: (0, 0) for t in thrs}
    m = iou_matrix(gtb, props)
    mx = m.max(1) if m.size else np.zeros(len(gtb))
    return {t: (int((mx >= t).sum()), len(gtb)) for t in thrs}
