"""Chuan hoa CrowdHuman ve dung schema ma pipeline SoICT dang dung.

Dau ra (mac dinh data_person/):
  images/<ID>.jpg          symlink tro ve anh da giai nen (khong copy 5.4 GB)
  annotations.json         <ID> -> {file, w, h, boxes, labels, ignore}
  splits.json              {classes: ["person"], train/val/test: [...]}

Khac SoICT o mot diem duy nhat nhung quan trong: moi anh co thong them danh sach
`ignore` -- cac vung khong duoc tinh diem. Trong CrowdHuman val co 28 235 hop nhu
vay tren tong 127 716 (22.1%), nen bo qua chung la lam sai lech mAP nghiem trong,
khong phai chi tiet nho.

Quy tac ignore da kiem chung tren du lieu that (annotation_val.odgt):
  tag=mask,   extra.ignore=1 : 24 601 hop
  tag=person, extra.ignore=1 :  3 634 hop
  tag=person, extra.ignore=0 : 99 481 hop  <- GT that su
Khong co hop mask nao ma ignore=0, va co 3 634 hop person bi danh ignore. Vay dieu
kien dung la `extra.ignore == 1`, KHONG phai `tag == "mask"` -- loc theo tag se bo
sot 3 634 hop va bien chung thanh duong tinh gia oan.

Hop GT lay tu `fbox` (full body) theo chuan benchmark CrowdHuman; `--box vbox` doi
sang hop phan nhin thay duoc.
"""
import argparse
import json
import os
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent


def load_odgt(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def xywh_to_xyxy_clipped(box, w, h):
    """xywh -> xyxy, cat ve trong bien anh. Tra None neu suy bien."""
    x, y, bw, bh = (float(v) for v in box)
    x1 = max(0.0, min(x, w - 1.0))
    y1 = max(0.0, min(y, h - 1.0))
    x2 = max(0.0, min(x + bw - 1.0, w - 1.0))
    y2 = max(0.0, min(y + bh - 1.0, h - 1.0))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def build(odgt, img_dir, box_key, min_side):
    """-> (anns, stats). Chi giu anh co file that tren dia."""
    anns = {}
    st = dict(rec=0, no_file=0, gt=0, ign=0, dropped=0, outside=0, too_small=0,
              no_gt=0)
    for r in odgt:
        st["rec"] += 1
        iid = r["ID"]
        f = img_dir / f"{iid}.jpg"
        if not f.exists():
            st["no_file"] += 1
            continue
        with Image.open(f) as im:          # chi doc header, khong giai ma pixel
            w, h = im.size
        boxes, ignore = [], []
        for b in r.get("gtboxes", []):
            raw = b.get(box_key)
            if raw is None:
                continue
            x, y, bw, bh = (float(v) for v in raw)
            if x < 0 or y < 0 or x + bw > w or y + bh > h:
                st["outside"] += 1
            xy = xywh_to_xyxy_clipped(raw, w, h)
            if xy is None:
                st["dropped"] += 1
                continue
            is_ign = b.get("extra", {}).get("ignore", 0) == 1
            if not is_ign and min(xy[2] - xy[0], xy[3] - xy[1]) + 1 < min_side:
                # qua nho de hoc/cham diem -> day sang ignore chu khong xoa han,
                # neu xoa thi detector bat dung no lai bi tinh la duong tinh gia
                st["too_small"] += 1
                is_ign = True
            if is_ign:
                ignore.append(xy)
                st["ign"] += 1
            else:
                boxes.append(xy)
                st["gt"] += 1
        if not boxes:
            st["no_gt"] += 1
            continue
        anns[iid] = {"file": f"{iid}.jpg", "w": w, "h": h,
                     "boxes": boxes, "labels": [0] * len(boxes),
                     "ignore": ignore}
    return anns, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="dataset_person",
                    help="thu muc chua crowdhuman/, crowdhuman_val/ va *.odgt")
    ap.add_argument("--out", default="data_person")
    ap.add_argument("--box", default="fbox", choices=["fbox", "vbox"],
                    help="fbox = ca nguoi (chuan benchmark), vbox = phan nhin thay")
    ap.add_argument("--min-side", type=int, default=12,
                    help="hop ngan hon nguong nay (px) bi day sang ignore")
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.data_root)
    if not src.is_absolute():
        src = ROOT / src
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out

    jobs = [("train", src / "annotation_train.odgt", src / "crowdhuman" / "Images"),
            ("valtest", src / "annotation_val.odgt", src / "crowdhuman_val" / "Images")]
    for _, a, d in jobs:
        for p in (a, d):
            if not p.exists():
                raise SystemExit(f"thieu {p} -- chay download_person_data.sh va giai nen truoc")

    anns, parts = {}, {}
    for name, a, d in jobs:
        part, st = build(load_odgt(a), d, args.box, args.min_side)
        parts[name] = sorted(part)
        anns.update(part)
        print(f"[{name}] {len(part)} anh dung duoc / {st['rec']} ban ghi "
              f"({st['no_file']} khong co anh tren dia, {st['no_gt']} khong con GT)")
        print(f"         GT {st['gt']}  ignore {st['ign']}  "
              f"({st['ign'] / max(st['gt'] + st['ign'], 1) * 100:.1f}% tong hop)")
        print(f"         {st['outside']} hop {args.box} vuot ra ngoai bien anh -> cat; "
              f"{st['too_small']} hop < {args.min_side}px -> ignore; "
              f"{st['dropped']} hop suy bien -> bo")

    # train tu train01; val va test cat tu bo val chinh thuc (nhan test khong cong khai)
    import random
    rng = random.Random(args.seed)
    tr = parts["train"][:]
    vt = parts["valtest"][:]
    rng.shuffle(tr)
    rng.shuffle(vt)
    if args.n_val + args.n_test > len(vt):
        raise SystemExit(f"bo val chi co {len(vt)} anh, khong du "
                         f"{args.n_val}+{args.n_test}")
    # "classes" la DANH SACH ten lop, giong prep_data.py -- common.load_data doc
    # khoa nay de tu dat so lop, nen khong duoc ghi thanh so.
    splits = {"classes": ["person"],
              "train": sorted(tr[:args.n_train]),
              "val": sorted(vt[:args.n_val]),
              "test": sorted(vt[args.n_val:args.n_val + args.n_test])}
    assert not (set(splits["val"]) & set(splits["test"])), "val/test giao nhau"

    (out / "images").mkdir(parents=True, exist_ok=True)
    n_link = 0
    for name, _, d in jobs:
        for iid in parts[name]:
            link = out / "images" / f"{iid}.jpg"
            if not link.exists():
                os.symlink((d / f"{iid}.jpg").resolve(), link)
                n_link += 1
    (out / "annotations.json").write_text(json.dumps(anns))
    (out / "splits.json").write_text(json.dumps(splits, indent=1))

    print()
    for k in ("train", "val", "test"):
        ids = splits[k]
        g = sum(len(anns[i]["boxes"]) for i in ids)
        ig = sum(len(anns[i]["ignore"]) for i in ids)
        print(f"{k:5s} {len(ids):5d} anh  {g:7d} GT ({g / len(ids):5.1f}/anh)  "
              f"{ig:6d} ignore")
    print(f"\n{n_link} symlink moi -> {out / 'images'}")
    print(f"luu {out / 'annotations.json'} va {out / 'splits.json'}")


if __name__ == "__main__":
    main()
