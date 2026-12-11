"""Chon nguong conf VAN HANH tren tap val, cho TUNG LOP.

Vi sao can: moi so mAP trong du an nay cham o `--score-thr 0.001` va giu 200
hop/anh. Do la nguong de DO, khong phai nguong de DUNG -- dung no thi mot anh
ra hang tram hop rac. Module dem can mot nguong that, va thang diem conf cua
moi kien truc khac nhau nen khong duoc dung chung mot so giua cac mo hinh.

In hai nguong cho moi lop:
  F1   -- can bang precision/recall, dung khi can hop dung de ghep/track
  DEM  -- noi |so hop du doan - so hop GT| nho nhat, dung khi chi can DEM
Hai nguong nay khac nhau: dem co the dung nguong thap hon vi thieu va thua
bu tru nhau.

Khong chay GPU: tinh tu dets_val.npz da luu.

    pick_conf.py --data dv2_3c_all <run> [<run> ...]
"""
import argparse
from pathlib import Path

import numpy as np

import common

ROOT = Path(__file__).resolve().parent


def load_dets(path):
    out = {}
    with np.load(path) as z:
        for key in z.files:
            k, n = key.rsplit("|", 1)
            out.setdefault(k, [None] * 3)[int(n)] = z[key]
    return {k: tuple(v) for k, v in out.items()}


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def match(pb, ps, gb, iou_thr):
    """Ghep tham lam theo diem giam dan, moi GT khop toi da mot du doan."""
    if len(pb) == 0:
        return 0
    order = np.argsort(-ps)
    M = iou_mat(pb[order], gb)
    used = np.zeros(len(gb), bool); tp = 0
    for r in range(len(order)):
        if M.shape[1] == 0:
            break
        j = int(np.argmax(np.where(used, -1.0, M[r])))
        if M[r, j] >= iou_thr and not used[j]:
            used[j] = True; tp += 1
    return tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()

    anns, splits = common.load_data(ROOT / args.data)
    cls = list(common.CLASSES)
    ids = sorted(splits[args.split])
    # Luoi phai keo xuong duoi 0.05: thang diem cua YOLOv8 o canh dong nay
    # thap hon han Faster R-CNN, F1 cua no cham day luoi 0.05 (recall moi 0.61
    # trong khi con rat nhieu TP nam duoi). Mot luoi bat dau tu 0.05 se tra ve
    # dung bien chu khong phai dung cuc tri -- va con so do se bi dem di dung
    # nhu mot nguong da chon.
    grid = np.round(np.concatenate([np.arange(0.002, 0.05, 0.004),
                                    np.arange(0.05, 0.96, 0.025)]), 4)

    for run in args.runs:
        f = ROOT / "runs" / run / f"dets_{args.split}.npz"
        if not f.exists():
            print(f"(bo qua {run}: khong co dets_{args.split}.npz)"); continue
        dets = load_dets(f)
        print(f"\n=== {run}  ({args.split}, {len(ids)} anh, IoU {args.iou})")
        print(f"{'lop':12s} {'#GT':>6s} | {'conf F1':>8s} {'P':>6s} {'R':>6s} {'F1':>6s}"
              f" | {'conf DEM':>9s} {'#du doan':>9s} {'lech dem':>9s}")
        for c, name in enumerate(cls):
            ngt = sum(int((np.asarray(anns[i]["labels"]) == c).sum()) for i in ids)
            rows = []
            for t in grid:
                tp = npred = 0
                for i in ids:
                    db, ds, dl = dets[i]
                    db = np.asarray(db, np.float64).reshape(-1, 4)
                    m = (dl == c) & (ds >= t)
                    pb, ps = db[m], ds[m]
                    npred += len(pb)
                    gb = np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4)
                    gb = gb[np.asarray(anns[i]["labels"]) == c]
                    tp += match(pb, ps, gb, args.iou)
                p = tp / max(npred, 1); r = tp / max(ngt, 1)
                rows.append((t, p, r, 2 * p * r / max(p + r, 1e-9), npred))
            bf = max(rows, key=lambda x: x[3])
            bc = min(rows, key=lambda x: abs(x[4] - ngt))
            print(f"{name:12s} {ngt:6d} | {bf[0]:8.3f} {bf[1]:6.3f} {bf[2]:6.3f} {bf[3]:6.3f}"
                  f" | {bc[0]:9.3f} {bc[4]:9d} {bc[4]-ngt:+9d}")


if __name__ == "__main__":
    main()
