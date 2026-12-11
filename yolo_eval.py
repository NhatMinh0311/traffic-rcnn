"""Cham YOLOv8 bang DUNG cung thuoc do va cung tap anh voi ho R-CNN.

Vi sao can: de bai nhom nêu đích danh YOLOv8, nhung notebook baseline chi dem duoc
so vat the vi video cua nhom chua co nhan. SoICT-24 va CrowdHuman thi co nhan, nen
cham duoc mAP va dat YOLO canh R-CNN/Fast/Faster trong cung mot bang.

Day la ZERO-SHOT: dung trong so COCO, khong tinh chinh tren SoICT/CrowdHuman. Vay
no do "mo hinh co san dung ngay duoc den dau", khong phai "YOLO manh den dau".

Hai sai lech ve dinh nghia lop phai noi ro khi doc ket qua:
  - SoICT "motorbike" gop xe may/dap/dien; COCO tach motorcycle va bicycle ->
    anh xa ca hai vao motorbike.
  - COCO "truck" va "bus" ranh gioi khac SoICT (xe tai nho co the thanh car).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import common

ROOT = Path(__file__).resolve().parent

# COCO id -> ten lop cua dataset
MAP_VEHICLE = {3: "motorbike", 1: "motorbike",   # motorcycle, bicycle
               2: "car", 5: "bus", 7: "truck"}
MAP_PERSON = {0: "person"}
# Bo 3 lop cua nhom (dv2_3c_*): COCO co SAN ca ba lop nen khong phai gop gi.
# Khac han MAP_VEHICLE o cho COCO 1 (bicycle) ve dung `bicycle` chu khong ve
# `motorbike`. Hau qua: diem YOLO o bang 3 lop KHONG so sanh truc tiep duoc voi
# diem YOLO o bang 2 lop, vi cung mot hop xe dap truoc tinh la motorbike dung,
# gio tinh la bicycle.
MAP_3C = {0: "person", 3: "motorbike", 1: "bicycle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="duong dan yolov8*.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001,
                    help="thap de khong cat duoi duong PR -- mAP can ca phan duoi")
    ap.add_argument("--iou-thr", type=float, default=0.5)
    # Truoc 2026-12-08 chuong trinh KHONG truyen iou cho model.predict nen
    # ultralytics dung mac dinh 0.7 cua no, va gia tri do khong duoc ghi vao
    # results.json. Hau qua: YOLO duoc cham o NMS 0.7 con Faster R-CNN o 0.3,
    # tren CrowdHuman noi 55% hop GT chong nhau >0.3 -> so sanh lan bien.
    # Mac dinh de 0.7 de moi so cu tai lap duoc y nguyen; gio no duoc GHI LAI.
    ap.add_argument("--nms-iou", type=float, default=0.7,
                    help="nguong NMS cua YOLO (truoc day an theo mac dinh 0.7)")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--eval-imgs", type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data)
    if not data.is_absolute():
        data = ROOT / data
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    anns, _ = common.load_data(data)          # dat common.CLASSES tu splits.json
    if "bicycle" in common.CLASSES:
        cmap = MAP_3C
    elif common.CLASSES == ["person"]:
        cmap = MAP_PERSON
    else:
        cmap = MAP_VEHICLE
    name2idx = {c: i for i, c in enumerate(common.CLASSES)}
    coco2idx = {k: name2idx[v] for k, v in cmap.items() if v in name2idx}
    print(f"[{Path(args.weights).stem}] {len(common.CLASSES)} lop: {common.CLASSES}")
    print(f"  anh xa COCO -> dataset: {coco2idx}")

    # DUNG cung tap anh voi cac run khac: ids lay tu proposals meta da sap xep.
    # Bo du lieu khong co proposal (vd data_hust_*) thi dung splits.json.
    meta = data / f"proposals_{args.split}_meta.json"
    if meta.exists():
        ids = sorted(json.loads(meta.read_text())["ids"])
        src = meta.name
    else:
        splits = json.loads((data / "splits.json").read_text())
        ids = sorted(splits[args.split])
        src = f"splits.json['{args.split}'] (khong co {meta.name})"
    if args.eval_imgs:
        ids = ids[:args.eval_imgs]
    print(f"  {len(ids)} anh tu {src}")

    from ultralytics import YOLO
    model = YOLO(args.weights)

    dets, gts, times = {}, {}, []
    for k, i in enumerate(ids, 1):
        f = data / "images" / anns[i]["file"]
        t0 = time.time()
        r = model.predict(str(f), imgsz=args.imgsz, conf=args.conf,
                          iou=args.nms_iou, max_det=args.max_det,
                          verbose=False)[0]
        times.append(time.time() - t0)
        b = r.boxes
        xyxy = b.xyxy.cpu().numpy().astype(np.float64)
        conf = b.conf.cpu().numpy().astype(np.float64)
        cls = b.cls.cpu().numpy().astype(int)
        keep = np.array([c in coco2idx for c in cls], bool)
        if keep.any():
            lab = np.array([coco2idx[c] for c in cls[keep]], np.int64)
            dets[i] = (xyxy[keep], conf[keep], lab)
        else:
            dets[i] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64))
        gts[i] = (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4),
                  anns[i]["labels"])
        if k % 100 == 0 or k == len(ids):
            print(f"  {k}/{len(ids)}  {np.mean(times)*1000:.0f} ms/anh", flush=True)

    mAP, aps = common.eval_detections(dets, gts, args.iou_thr,
                                      ignores=common.ignores_of(anns, gts))
    print(f"\nmAP@{args.iou_thr} = {mAP:.4f}   ({np.mean(times)*1000:.0f} ms/anh)")
    for c, a in zip(common.CLASSES, aps):
        print(f"  AP {c:10s} {a:.4f}")

    res = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    res.setdefault("config", {"arch": Path(args.weights).stem, "data": args.data,
                              "imgsz": args.imgsz, "conf": args.conf,
                              "nms_iou": args.nms_iou,
                              "zero_shot_coco": True})
    res[f"eval_{args.split}"] = {
        "mAP": mAP, "AP": {c: a for c, a in zip(common.CLASSES, aps)},
        "sec_per_img": float(np.mean(times)), "n_imgs": len(dets),
        "needs_selective_search": False,
        "iou_thr": args.iou_thr, "score_thr": args.conf}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"dets_{args.split}.npz",
                        **{f"{k}|{n}": v[n] for k, v in dets.items() for n in range(3)})
    print(f"luu vao {out}")


if __name__ == "__main__":
    main()
