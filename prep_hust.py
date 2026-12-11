"""Chuyen export COCO cua Roboflow (hust-traffic-cnt1) sang dinh dang du an.

Dung hai thu muc tu CUNG 685 anh, vi dau ra cua mo hinh co so lop co dinh tu
luc train nen bo du lieu phai khai dung danh sach lop do:

  data_hust_person  classes = ["person"]                       -> p_faster_s8_all
  data_hust_veh     classes = ["motorbike","car","bus","truck"] -> fasterrcnn_vgg16_s8_all

Ben _veh gop `bicycle` vao `motorbike`, dung quy uoc cua yolo_eval.MAP_VEHICLE
(COCO 1 bicycle va 3 motorcycle deu map ve "motorbike"). car/bus/truck khong co
GT nao -> common.eval_map tra nan cho chung va loai khoi trung binh, nen mAP se
dung bang AP(motorbike).

Split: `test` = CA 685 anh. Hop le vi khong mo hinh nao duoc huan luyen tren bo
nay -- day la do chuyen mien zero-shot, khong phai do tren tap test cua no.
`train`/`val` giu nguyen split goc cua Roboflow de dung ve sau neu co train.

Luu y ve tap goc: video v5 nam o CA train VA valid (train frame 480-24285,
valid 28962-35858). Chi thanh van de khi HUAN LUYEN tren bo nay.
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

SRC_SPLIT = ("train", "valid", "test")


def load(src):
    """Doc 3 file COCO. Tra (recs, cats) voi recs[id] = dict da chuan hoa."""
    recs, seen = {}, Counter()
    cats_seen = {}
    per_split = {}
    for sp in SRC_SPLIT:
        # Export co the chi co MOT tap (guide cua nhom: "de tat ca vao mot tap,
        # nhom tu chia theo video"). Roboflow dat ten tap do la train/ -> thieu
        # valid/ va test/ la binh thuong, khong phai loi.
        f = src / sp / "_annotations.coco.json"
        if not f.exists():
            print(f"(khong co {sp}/ -> bo qua)")
            per_split[sp] = []
            continue
        d = json.loads(f.read_text())
        cats = {c["id"]: c["name"] for c in d["categories"]}
        cats_seen.update(cats)
        by_img = {}
        for a in d["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        ids = []
        for im in d["images"]:
            iid = Path(im["file_name"]).stem
            if iid in recs:
                raise SystemExit(f"id trung giua cac split: {iid}")
            boxes, names = [], []
            for a in by_img.get(im["id"], []):
                x, y, w, h = a["bbox"]
                if w <= 0 or h <= 0:
                    continue
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
                names.append(cats[a["category_id"]])
                seen[cats[a["category_id"]]] += 1
            recs[iid] = {"file": im["file_name"], "w": im["width"],
                         "h": im["height"], "boxes": boxes, "names": names,
                         "src": sp}
            ids.append(iid)
        per_split[sp] = ids
    return recs, cats_seen, seen, per_split


def build(recs, per_split, out, classes, keep):
    """keep: ten lop nguon -> chi so lop dich. Lop nguon khong co trong keep bi bo."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    anns, stats, n_empty = {}, Counter(), 0
    for iid, r in recs.items():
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
            os.link(SRC / r["src"] / r["file"], dst)
    (out / "annotations.json").write_text(json.dumps(anns))
    (out / "splits.json").write_text(json.dumps({
        "classes": classes,
        "train": per_split.get("train", []),
        "val": per_split.get("valid", []),
        "test": sorted(anns),          # ca 685 anh
    }))
    print(f"  {out.name}: {len(anns)} anh, {sum(stats.values())} hop, "
          f"{dict(stats)}, anh khong co hop: {n_empty}")


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3:
        raise SystemExit("Dung: prep_hust.py <thu-muc-da-giai-nen> [--3c]")
    SRC = Path(sys.argv[1]).resolve()
    recs, cats, seen, per_split = load(SRC)
    print(f"nguon: {len(recs)} anh, lop goc {dict(seen)}")
    print(f"split goc: {   {k: len(v) for k, v in per_split.items()} }")
    build(recs, per_split, "data_hust_person", ["person"], {"person": 0})
    build(recs, per_split, "data_hust_veh",
          ["motorbike", "car", "bus", "truck"],
          {"motorbike": 0, "bicycle": 0})

    # Bo 3 lop RIENG, khong gop bicycle vao motorbike.
    #
    # Khong phai mac dinh, va ly do nam o con so: trong hust-traffic-cnt1 v1 co
    # 175 hop bicycle tren 30552 (0.6%), trong do train chi 73. Ba van de:
    #
    #   1. 73 hop khong du hoc mot lop. Nhat la khi hinh dang KHONG phan biet
    #      duoc: h/w trung vi bicycle 0.85 vs motorbike 0.84, canh ngan 82px vs
    #      80px. Dau hieu duy nhat la ket cau ben trong mot hop ~80px.
    #   2. mAP binh quan DEU theo lop. Mot lop AP ~0.1 keo mAP tu 0.75 xuong
    #      ~0.53 du no chiem 0.6% du lieu -- con so dau bang sut 0.22 vi mot lop
    #      ben le. Phai bao cao kem AP tung lop, khong chi mAP.
    #   3. AP(bicycle) tren test uoc luong tu 59 hop -> sai so lon hon ca hieu
    #      ung cua moi thay doi mo hinh ta da do duoc ca dot.
    #
    # Dung bo nay khi (a) phien ban moi co du hop bicycle, hoac (b) bai toan BAT
    # BUOC dem xe dap rieng. Kiem (a) truoc bang check_labels.py.
    if len(sys.argv) > 2 and sys.argv[2] == "--3c":
        build(recs, per_split, "data_hust_3c",
              ["person", "motorbike", "bicycle"],
              {"person": 0, "motorbike": 1, "bicycle": 2})
        print("  LUU Y: mo hinh 3 lop khong --resume tu checkpoint 1 lop (person)\n"
              "  hay 4 lop (SoICT) duoc: dau ra phan lop doi kich thuoc nen\n"
              "  load_state_dict strict se bao loi. Can them --init-from bo qua\n"
              "  khoa cua dau phan lop, hoac train tu dau.")
