"""Suy dien toi thieu: anh -> hop + diem + TEN LOP.

Viet rieng cho viec ghep vao pipeline dem. `faster_rcnn.py` chi cham diem tren
tap co nhan; file nay nhan anh bat ky.

!! THU TU LOP: model tra ve nhan 0-based theo dung thu tu trong
`splits.json["classes"]`, voi bo 3 lop cua nhom la

    0 = person      1 = motorbike      2 = bicycle

KHAC thu tu cua repo traffic-yolo (0 person, 1 bicycle, 2 motorbike) va KHAC
thu tu cua export Roboflow COCO (0 la lop cha, 1 bicycle, 2 motorbike,
3 person -- Roboflow sap theo bang chu cai). **Hay ghep theo TEN, dung bao gio
ghep theo chi so.** Vi vay script nay in ten lop chu khong in so, va `--json`
cung xuat ten.

Nen cham diem (`conf`) KHONG dung chung giua cac kien truc: xem MODEL_CARD.md.
Mac dinh duoi day la nguong F1 chon tren val cua `v2_ft_3c_all_veh`.

    predict.py --ckpt runs/v2_ft_3c_all_veh/model.pt --classes person,motorbike,bicycle \
               --images anh.jpg [anh2.jpg ...] [--json ra.json] [--draw thu-muc-ra]

Nguong per-lop: --conf person=0.225,motorbike=0.300,bicycle=0.125
Mot nguong cho tat ca:  --conf 0.25
"""
import argparse, json, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import common
import faster_rcnn as F

# Tham so suy dien. Phai TRUNG voi luc cham diem, neu khong thi so bao cao va
# so chay thuc te khong con la cua cung mot mo hinh. Lay tu config cua run neu
# co results.json ben canh checkpoint.
# Day la DU va DUNG cac truong duong suy dien doc (train=False). Co tinh liet
# ke tay chu khong dung mot namespace tra None cho truong thieu: thieu mot
# truong thi phai bao loi ngay, chu dung chay voi gia tri khac luc cham diem.
INFER = dict(short=600, max_size=1000, amp=True, score_thr=0.001, topk=200,
             no_bbox_reg=False, nms_thr=0.3, pre_nms_test=6000,
             post_nms_test=300, rpn_nms=0.7, roi_chunk=2048)


def parse_conf(s, classes):
    if s is None:
        return {c: 0.0 for c in classes}
    if "=" not in s:
        return {c: float(s) for c in classes}
    out = {c: 0.0 for c in classes}
    for part in s.split(","):
        k, v = part.split("=")
        k = k.strip()
        if k not in out:
            raise SystemExit(f"!! --conf co lop {k!r} khong nam trong {classes}")
        out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--classes", required=True,
                    help="danh sach ten lop, dung THU TU model duoc huan luyen, "
                         "vd person,motorbike,bicycle")
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--conf", default="person=0.225,motorbike=0.300,bicycle=0.125")
    ap.add_argument("--arch", default="vgg16")
    ap.add_argument("--json", help="ghi ket qua ra file JSON")
    ap.add_argument("--draw", help="thu muc ghi anh da ve hop")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    conf = parse_conf(args.conf, classes)
    common.set_classes(classes)

    ck = Path(args.ckpt)
    cfg = dict(INFER)
    res = ck.parent / "results.json"
    if res.exists():
        saved = json.loads(res.read_text()).get("config", {})
        for k in cfg:
            if k in saved:
                cfg[k] = saved[k]
        print(f"doc tham so suy dien tu {res}")
    infer = SimpleNamespace(**cfg)

    F.DEV = torch.device(args.device)
    sd = torch.load(ck, map_location=F.DEV)
    stride = sd.get("stride", 8)
    net = F.FasterRCNN(args.arch, len(classes), pretrained=False, stride=stride).to(F.DEV)
    net.load_state_dict(sd["sd"])
    net.eval()
    if args.device == "cpu":
        infer.amp = False
    print(f"{ck}  arch={args.arch} stride={stride} it={sd.get('it')}  "
          f"{len(classes)} lop: {classes}")
    print(f"nguong conf: {conf}")
    print(f"short={infer.short} max_size={infer.max_size} nms_thr={infer.nms_thr}")

    out = {}
    for p in args.images:
        bgr = cv2.imread(p)
        if bgr is None:
            print(f"!! khong doc duoc {p}"); continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        b, s, l, _ = F.detect(net, rgb, infer)
        dt = time.time() - t0
        keep = np.array([s[i] >= conf[classes[int(l[i])]] for i in range(len(s))], bool) \
            if len(s) else np.zeros(0, bool)
        b, s, l = b[keep], s[keep], l[keep]
        names = [classes[int(x)] for x in l]
        out[p] = [{"box": [round(float(v), 1) for v in bb],
                   "score": round(float(sc), 4), "cls": nm}
                  for bb, sc, nm in zip(b, s, names)]
        tally = {c: names.count(c) for c in classes}
        print(f"{p}: {len(b)} hop  {tally}  ({dt*1000:.0f} ms)")
        if args.draw:
            d = Path(args.draw); d.mkdir(parents=True, exist_ok=True)
            vis = bgr.copy()
            col = {c: ((0, 200, 0), (0, 160, 255), (255, 80, 80))[i % 3]
                   for i, c in enumerate(classes)}
            for bb, sc, nm in zip(b, s, names):
                x1, y1, x2, y2 = [int(round(v)) for v in bb]
                cv2.rectangle(vis, (x1, y1), (x2, y2), col[nm], 2)
                cv2.putText(vis, f"{nm} {sc:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col[nm], 1)
            cv2.imwrite(str(d / Path(p).name), vis)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"ghi {args.json}")


if __name__ == "__main__":
    main()
