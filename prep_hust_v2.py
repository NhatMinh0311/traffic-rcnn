"""Dung dataset tu export hust-traffic-cnt1 v2 (1175 anh), TACH THEO QUY UOC NHAN.

Dung: prep_hust_v2.py <thu-muc-da-giai-nen>

Van de phai xu ly, do duoc bang check_labels.py:

  v2 tron HAI quy uoc nhan, chia theo video:
    A  hop xe chi bao CHIEC XE          v1-v10, v12, v13, v14   h/w ~ 0.66-0.93
    B  hop xe bao CA NGUOI LAI (guide)  v11, v15, v16           h/w ~ 1.52-1.63

  Khong chuyen B -> A duoc: tu mot hop bao ca nguoi khong suy lai duoc hop xe
  tran. Nen khong the "sua" du lieu; chi co the do xem tron vao thi co hai khong.

  May man: TOAN BO test la quy uoc A, va 120 anh test cu la tap con cua 320 anh
  test moi. Nen thuoc do khong bi tron, va so moi van so duoc voi so cu.

  Rui ro: ca 220 anh train moi va 70 anh val moi deu la quy uoc B.

Nen dung ra hai nhanh, TEST GIONG NHAU TUNG ANH:
    *_a    train 480 / val  85 / test 320   chi quy uoc A
    *_all  train 700 / val 155 / test 320   tron ca hai

So sanh hai nhanh la mot phep do co kiem soat: khac biet duy nhat la 290 anh
quy uoc B trong train/val. Hon -> giu du lieu moi. Kem -> phai bao nhom gan lai
v11/v15/v16 theo quy uoc A, hoac doi het sang B.

Lop: lam ca ba bo nhu truoc (person / veh / 3 lop) vi dau ra phan lop cua mo
hinh co so lop co dinh tu luc train.
"""
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

SRC_SPLIT = ("train", "valid", "test")

# Video gan nhan theo quy uoc B (hop xe bao ca nguoi lai). Lay tu h/w trung vi
# cua hop xe: A 0.66-0.93, B 1.52-1.63 -- cach biet khong the lan.
CONV_B = {"v11", "v15", "v16"}

# Gop bicycle vao motorbike cho bo "veh", theo yolo_eval.MAP_VEHICLE (COCO
# bicycle va motorcycle deu ve "motorbike"). car/bus/truck khong co GT nao ->
# common.eval_map tra nan va loai khoi trung binh, nen mAP = AP(motorbike).
VEH_CLASSES = ["motorbike", "car", "bus", "truck"]


def video_of(fn):
    m = re.match(r"(v\d+)[_-]", fn)
    if not m:
        raise SystemExit(f"khong doc duoc ten video tu {fn!r}")
    return m.group(1)


def load(src):
    recs, per_split = {}, {}
    for sp in SRC_SPLIT:
        f = src / sp / "_annotations.coco.json"
        if not f.exists():
            print(f"(khong co {sp}/ -> bo qua)")
            per_split[sp] = []
            continue
        d = json.loads(f.read_text())
        cats = {c["id"]: c["name"] for c in d["categories"]}
        by = {}
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            by.setdefault(a["image_id"], []).append(
                ([float(x), float(y), float(x + w), float(y + h)],
                 cats[a["category_id"]]))
        ids = []
        for im in d["images"]:
            iid = Path(im["file_name"]).stem
            if iid in recs:
                raise SystemExit(f"id trung giua cac split: {iid}")
            bs = by.get(im["id"], [])
            recs[iid] = {"file": im["file_name"], "w": im["width"],
                         "h": im["height"], "src": sp,
                         "video": video_of(im["file_name"]),
                         "boxes": [b for b, _ in bs], "names": [n for _, n in bs]}
            ids.append(iid)
        per_split[sp] = ids
    return recs, per_split


def build(recs, ids_of, out, classes, keep, src):
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    anns, stats, n_empty = {}, Counter(), 0
    for iid in sorted({i for v in ids_of.values() for i in v}):
        r = recs[iid]
        bs, ls = [], []
        for b, n in zip(r["boxes"], r["names"]):
            if n in keep:
                bs.append(b)
                ls.append(keep[n])
                stats[classes[keep[n]]] += 1
        anns[iid] = {"file": r["file"], "w": r["w"], "h": r["h"],
                     "boxes": bs, "labels": ls}
        if not bs:
            n_empty += 1
        dst = out / "images" / r["file"]
        if not dst.exists():
            os.link(src / r["src"] / r["file"], dst)
    (out / "annotations.json").write_text(json.dumps(anns))
    (out / "splits.json").write_text(json.dumps({
        "classes": classes, "train": ids_of["train"],
        "val": ids_of["val"], "test": ids_of["test"]}))
    print(f"  {out.name:22s} train {len(ids_of['train']):4d} / val "
          f"{len(ids_of['val']):3d} / test {len(ids_of['test']):3d}  "
          f"{sum(stats.values()):6d} hop {dict(stats)}"
          + (f"  (anh khong hop: {n_empty})" if n_empty else ""))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    SRC = Path(sys.argv[1]).resolve()
    recs, per = load(SRC)

    vids = {}
    for iid, r in recs.items():
        vids.setdefault(r["video"], Counter())[r["src"]] += 1
    print(f"nguon: {len(recs)} anh, {len(vids)} video")
    for v in sorted(vids, key=lambda s: int(s[1:])):
        print(f"  {v:5s} {dict(vids[v])}  quy uoc "
              f"{'B (bao ca nguoi lai)' if v in CONV_B else 'A (chi chiec xe)'}")

    is_a = {iid for iid, r in recs.items() if r["video"] not in CONV_B}
    for sp in ("train", "valid"):
        bad = [i for i in per[sp] if i not in is_a]
        print(f"{sp}: {len(per[sp])} anh, trong do {len(bad)} anh quy uoc B")
    bad_test = [i for i in per["test"] if i not in is_a]
    if bad_test:
        raise SystemExit(f"!! test co {len(bad_test)} anh quy uoc B -- thiet ke "
                         "nay gia dinh test thuan A. Phai xem lai truoc khi train.")
    print(f"test: {len(per['test'])} anh, THUAN quy uoc A (da kiem)")

    ALL = {"train": per["train"], "val": per["valid"], "test": per["test"]}
    A = {k: [i for i in v if i in is_a] for k, v in ALL.items()}

    for tag, ids_of in (("a", A), ("all", ALL)):
        print(f"\n--- nhanh _{tag} ---")
        build(recs, ids_of, f"dv2_person_{tag}", ["person"], {"person": 0}, SRC)
        build(recs, ids_of, f"dv2_veh_{tag}", VEH_CLASSES,
              {"motorbike": 0, "bicycle": 0}, SRC)
        build(recs, ids_of, f"dv2_3c_{tag}", ["person", "motorbike", "bicycle"],
              {"person": 0, "motorbike": 1, "bicycle": 2}, SRC)

    # 120 anh test cu, de so TRUC TIEP voi moi so da co
    old = json.loads(Path("data_hust_person_ft/splits.json").read_text())["test"]
    miss = [i for i in old if i not in recs]
    print(f"\ntest cu 120 anh: {len(old) - len(miss)} anh con trong v2"
          + (f", THIEU {len(miss)}" if miss else ", du ca 120"))
