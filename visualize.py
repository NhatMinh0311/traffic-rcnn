"""Ve detection len anh de kiem tra bang mat (xanh = GT, do = du doan)."""
import argparse, json
from pathlib import Path

import cv2
import numpy as np

import common

ROOT = Path(__file__).parent
COLORS = [(255, 80, 80), (80, 200, 255), (80, 255, 120), (255, 200, 60)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="vd runs/rcnn_alexnet")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--score", type=float, default=None,
                    help="nguong diem; mac dinh = lay top-k theo so GT")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / f"vis_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    anns, _ = common.load_data(ROOT / "data")

    z = np.load(run / f"dets_{args.split}.npz")
    ids = sorted({k.split("|")[0] for k in z.files})[:args.n]
    for i in ids:
        img = cv2.imread(str(ROOT / "data" / "images" / anns[i]["file"]))
        b, s, l = z[f"{i}|0"], z[f"{i}|1"], z[f"{i}|2"]
        gtb, gtl = np.asarray(anns[i]["boxes"]).reshape(-1, 4), anns[i]["labels"]
        for bb in gtb:
            cv2.rectangle(img, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])),
                          (0, 255, 0), 1)
        if args.score is None:
            k = min(len(s), max(len(gtb), 1))
            sel = np.argsort(-s)[:k]
        else:
            sel = np.nonzero(s > args.score)[0]
        for j in sel:
            x1, y1, x2, y2 = b[j].astype(int)
            c = int(l[j])
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c % 4], 2)
            cv2.putText(img, f"{common.CLASSES[c][:4]} {s[j]:.2f}", (x1, max(y1 - 3, 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[c % 4], 1)
        cv2.putText(img, f"{i}  xanh=GT({len(gtb)})  mau=du doan({len(sel)})", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"{i}.jpg"), img)
    print(f"ve {len(ids)} anh vao {out}")


if __name__ == "__main__":
    main()
