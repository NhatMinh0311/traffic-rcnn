"""Bước 0: giải nén ảnh ban ngày SoICT-24 + dựng annotation sạch.

Xử lý 3 lỗi đã kiểm chứng của bộ dữ liệu:
  1. anh/cam_10_00500.jpg co nhan ten cam_10_000500.txt (thua 1 so 0)
  2. mot so dong nhan trung lap y nguyen
  3. anh dem (cam 03,05,08) bi Roboflow xoay noi dung trong box -> loai bo

Output:
  data/images/<cam>_<frame>.jpg          anh goc 1280x720
  data/annotations.json                  {img_id: {file, w, h, boxes:[[x1,y1,x2,y2]], labels:[int]}}
  data/splits.json                       {train:[img_id], val:[...], test:[...]}
"""
import argparse, json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path

CLASSES = ["motorbike", "car", "bus", "truck"]
DAY_CAMS = ["cam_01", "cam_02", "cam_04", "cam_06", "cam_07", "cam_09", "cam_10"]
SPLITS = {
    "train": ["cam_01", "cam_02", "cam_04", "cam_06", "cam_09"],
    "val":   ["cam_10"],
    "test":  ["cam_07"],
}
PREFIX = "train_20241023/daytime/"
IMG_W, IMG_H = 1280, 720


def frame_key(name):
    """cam_07_00123_jpg.rf.<hash>.jpg -> ('cam_07', 123). Chap nhan ca 5 va 6 chu so."""
    m = re.match(r"(cam_\d+)_(\d+)", name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="../tđn-vehicle-cnt/dataset/soict-24.zip")
    ap.add_argument("--out", default="data")
    ap.add_argument("--limit-per-cam", type=int, default=0,
                    help="0 = tat ca; >0 = lay deu n anh moi camera (de thu nghiem nhanh)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(args.zip)
    # gom theo (cam, frame): .jpg va .txt khong cung hash nen phai ghep bang frame_key
    jpgs, txts = {}, {}
    for info in zf.infolist():
        fn = info.filename
        if not fn.startswith(PREFIX) or info.is_dir():
            continue
        base = fn.split("/")[-1]
        key = frame_key(base)
        if key is None or key[0] not in DAY_CAMS:
            continue
        if base.endswith(".jpg"):
            jpgs.setdefault(key, []).append(fn)
        elif base.endswith(".txt"):
            txts.setdefault(key, []).append(fn)

    print(f"frame co anh: {len(jpgs)} | frame co nhan: {len(txts)}")
    dup_img = {k: v for k, v in jpgs.items() if len(v) > 1}
    if dup_img:
        print(f"  canh bao: {len(dup_img)} frame co >1 ban anh, chi giu ban dau tien")
    missing = sorted(set(jpgs) - set(txts))
    if missing:
        print(f"  canh bao: {len(missing)} frame khong co nhan: {missing[:5]}")

    keys = sorted(jpgs)
    if args.limit_per_cam:
        per = defaultdict(list)
        for k in keys:
            per[k[0]].append(k)
        keys = []
        for cam, ks in per.items():
            step = max(1, len(ks) // args.limit_per_cam)
            keys += ks[::step][: args.limit_per_cam]
        keys = sorted(keys)
        print(f"lay mau: {len(keys)} anh")

    anns, n_box, n_dup, stats = {}, 0, 0, defaultdict(int)
    for cam, fr in keys:
        img_id = f"{cam}_{fr:05d}"
        dst = out / "images" / f"{img_id}.jpg"
        if not dst.exists():
            with zf.open(jpgs[(cam, fr)][0]) as src:
                dst.write_bytes(src.read())

        boxes, labels, seen = [], [], set()
        for line in zf.read(txts[(cam, fr)][0]).decode().splitlines() if (cam, fr) in txts else []:
            parts = line.split()
            if len(parts) != 5:
                continue
            if line.strip() in seen:          # loi 2: dong trung lap
                n_dup += 1
                continue
            seen.add(line.strip())
            c, xc, yc, w, h = int(parts[0]), *map(float, parts[1:])
            if c > 3:                          # nhan dem lan vao (khong ky vong o daytime)
                c -= 4
            x1 = (xc - w / 2) * IMG_W; y1 = (yc - h / 2) * IMG_H
            x2 = (xc + w / 2) * IMG_W; y2 = (yc + h / 2) * IMG_H
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(IMG_W - 1.0, x2), min(IMG_H - 1.0, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
            labels.append(c)
            stats[CLASSES[c]] += 1
        anns[img_id] = {"file": f"{img_id}.jpg", "w": IMG_W, "h": IMG_H,
                        "boxes": boxes, "labels": labels}
        n_box += len(boxes)

    splits = {s: sorted(i for i in anns if i.rsplit("_", 1)[0] in cams)
              for s, cams in SPLITS.items()}

    (out / "annotations.json").write_text(json.dumps(anns))
    (out / "splits.json").write_text(json.dumps({"classes": CLASSES, **splits}))

    print(f"\n{len(anns)} anh, {n_box} box (bo {n_dup} dong trung)")
    for c in CLASSES:
        print(f"  {c:10s} {stats[c]:7d}")
    for s in SPLITS:
        nb = sum(len(anns[i]["boxes"]) for i in splits[s])
        print(f"  {s:5s}: {len(splits[s]):5d} anh, {nb:7d} box ({','.join(SPLITS[s])})")
    empty = [i for i in anns if not anns[i]["boxes"]]
    print(f"  anh khong co box: {len(empty)}")


if __name__ == "__main__":
    main()
