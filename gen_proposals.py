"""Buoc 1: sinh vung de xuat bang Selective Search cho tung split, cache ra .npz.

Chay song song tren nhieu core CPU (SS la thuat toan CPU thuan).
Dong thoi do RECALL cua proposal - day la TRAN TREN cua mAP cho ca R-CNN
va Fast R-CNN, vi hai mo hinh nay chi phan loai lai cac vung duoc de xuat.
"""
import argparse, json, os, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import common
from selective_search import selective_search

ROOT = Path(__file__).parent


def pick_subset(ids, n):
    """Lay deu n anh (giu thu tu thoi gian, trai deu ca chuoi video)."""
    if n <= 0 or n >= len(ids):
        return list(ids)
    step = len(ids) / n
    return [ids[int(i * step)] for i in range(n)]


def _work(task):
    (img_id, file, img_dir, mode, side, min_box, ar_lo, ar_hi,
     area_min, cap) = task
    img = cv2.imread(str(Path(img_dir) / "images" / file))
    if img is None:
        return img_id, np.zeros((0, 4), np.int16)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    b = selective_search(img, mode=mode, short_side=side, min_box=min_box, max_boxes=0)
    if len(b):
        w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
        ar = w / np.maximum(h, 1)
        keep = (ar >= ar_lo) & (ar <= ar_hi) & (w * h >= area_min)
        b = b[keep]
    if cap and len(b) > cap:
        rng = np.random.default_rng(abs(hash(img_id)) % 2**31)
        b = b[rng.permutation(len(b))[:cap]]
    return img_id, b.astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=0, help="so anh lay tu split (0 = tat ca)")
    ap.add_argument("--mode", default="fast", choices=["single", "fast", "quality"])
    ap.add_argument("--side", type=int, default=480, help="canh ngan khi phan vung")
    ap.add_argument("--min-box", type=int, default=12)
    ap.add_argument("--ar", type=float, nargs=2, default=(0.2, 5.0))
    ap.add_argument("--area-min", type=int, default=256)
    ap.add_argument("--cap", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--data", default="data",
                    help="thu muc dataset (data = xe SoICT, data_person = CrowdHuman)")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.is_absolute():
        data = ROOT / data
    anns, splits = common.load_data(data)
    ids = pick_subset(splits[args.split], args.n)
    out_npz = data / f"proposals_{args.split}.npz"

    done = {}
    if out_npz.exists():
        with np.load(out_npz) as z:
            done = {k: z[k] for k in z.files}
        ids = [i for i in ids if i not in done]
        print(f"da co {len(done)} anh trong cache, con {len(ids)} anh")

    tasks = [(i, anns[i]["file"], str(data), args.mode, args.side, args.min_box,
              args.ar[0], args.ar[1], args.area_min, args.cap) for i in ids]
    t0 = time.time()
    wall = cpu_sec = None
    if tasks:
        with Pool(args.workers) as p:
            for k, (img_id, b) in enumerate(p.imap_unordered(_work, tasks, chunksize=1), 1):
                done[img_id] = b
                if k % 25 == 0 or k == len(tasks):
                    el = time.time() - t0
                    print(f"  {k}/{len(tasks)}  {el/k:.2f} s/anh (wall)  con {(len(tasks)-k)*el/k/60:.1f} phut",
                          flush=True)
                if k % 200 == 0:
                    np.savez_compressed(out_npz, **done)
        np.savez_compressed(out_npz, **done)
        wall = (time.time() - t0) / len(tasks)
        cpu_sec = wall * args.workers

    # bao cao recall - tran tren cua mAP
    sel = pick_subset(splits[args.split], args.n)
    tot = {0.5: [0, 0], 0.7: [0, 0]}
    counts = []
    for i in sel:
        if i not in done:
            continue
        counts.append(len(done[i]))
        r = common.proposal_recall(done[i].astype(np.float64), np.asarray(anns[i]["boxes"]))
        for t in tot:
            tot[t][0] += r[t][0]; tot[t][1] += r[t][1]
    print(f"\nsplit={args.split}  {len(counts)} anh  trung binh {np.mean(counts):.0f} proposal/anh "
          f"(min {np.min(counts)}, max {np.max(counts)})")
    for t in (0.5, 0.7):
        h, g = tot[t]
        print(f"  recall@IoU{t} = {h}/{g} = {h/max(g,1):.4f}   <-- tran tren cua mAP")
    meta = data / f"proposals_{args.split}_meta.json"
    meta.write_text(json.dumps({"ids": sel, "mode": args.mode, "side": args.side,
                                "min_box": args.min_box, "ar": args.ar,
                                "area_min": args.area_min, "cap": args.cap,
                                "mean_props": float(np.mean(counts)),
                                "workers": args.workers,
                                "wall_sec_per_img": wall,
                                "cpu_sec_per_img": cpu_sec,
                                "sec_per_img": wall,
                                "recall@0.5": tot[0.5][0] / max(tot[0.5][1], 1),
                                "recall@0.7": tot[0.7][0] / max(tot[0.7][1], 1)}, indent=1))


if __name__ == "__main__":
    main()
