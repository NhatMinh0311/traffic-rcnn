"""Bang AP tung lop o CA HAI nguong IoU, tinh lai tu dets_<split>.npz da luu.

Vi sao can rieng mot script: `summary.py` doc `results.json`, ma results.json
chi co mAP o nguong ma run do da cham (0.5, va mAP75 chi voi cac run moi).
`error_analysis.py` thi tinh mAP@0.75 nhung khong in AP tung lop va loc run
theo config.data. Bang 3 lop BAT BUOC phai co AP tung lop: mAP trung binh deu
theo lop nen mot lop nho diem thap keo con so tieu de di rat xa.

Khong chay GPU, khong suy dien lai -- chi cham diem lai tu hop da luu.

    score_runs.py --data dv2_3c_all --split test <run> [<run> ...]
"""
import argparse, json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--iou", type=float, nargs="+", default=[0.5, 0.75])
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()

    data = ROOT / args.data
    anns, splits = common.load_data(data)      # dat common.CLASSES
    cls = list(common.CLASSES)

    rows = []
    for run in args.runs:
        f = ROOT / "runs" / run / f"dets_{args.split}.npz"
        if not f.exists():
            print(f"(bo qua {run}: khong co dets_{args.split}.npz)")
            continue
        dets = load_dets(f)
        ids = sorted(dets)
        # Chan tinh: moi run phai cham tren DUNG cung tap anh, neu khong thi
        # cac dong trong bang khong so sanh duoc voi nhau.
        if set(ids) != set(splits[args.split]):
            print(f"!! {run}: {len(ids)} anh, khong trung "
                  f"{args.split} ({len(splits[args.split])} anh) -- bo qua")
            continue
        gts = {i: (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4),
                   np.asarray(anns[i]["labels"])) for i in ids}
        ig = common.ignores_of(anns, ids)
        res = {}
        for t in args.iou:
            mAP, aps = common.eval_detections(dets, gts, iou_thr=t,
                                              n_classes=len(cls), ignores=ig)
            res[t] = (mAP, aps)
        rows.append((run, res))

    for t in args.iou:
        print(f"\n=== {args.data} / {args.split} ({len(splits[args.split])} anh), "
              f"IoU {t}")
        print(f"{'run':30s} " + " ".join(f"{c:>10s}" for c in cls) + f" {'mAP':>10s}")
        for run, res in sorted(rows, key=lambda r: -r[1][t][0]):
            mAP, aps = res[t]
            print(f"{run:30s} " +
                  " ".join(f"{a:10.4f}" if not np.isnan(a) else f"{'-':>10s}"
                           for a in aps) + f" {mAP:10.4f}")


if __name__ == "__main__":
    main()
