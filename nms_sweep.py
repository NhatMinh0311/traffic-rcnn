"""Quet nguong NMS tren VAL, chon nguong cho tung mo hinh, roi cham TEST mot lan.

Ly do: `--nms-thr` mac dinh 0.3 duoc lay theo quy uoc R-CNN/Fast R-CNN roi ap
cho ca CrowdHuman, noi 55% hop GT chong nhau >0.3 -> tran recall chi 72.2%.
Dong thoi yolo_eval.py KHONG truyen iou cho model.predict nen YOLO duoc cham o
mac dinh 0.7 cua ultralytics (tran 98.2%). Hai mo hinh duoi hai nguong khac
nhau => moi so sanh YOLO vs Faster R-CNN ben bo nguoi deu lan bien.

Chon nguong tren VAL roi moi cham TEST, de khong tinh chinh tren tap test.
Ket qua ghi vao runs/nms/** -- ngoai tam glob 'runs/*/results.json' cua
summary.py va benchmark.py, nen khong lam ban bang hien co.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "nms"
THRS = [0.3, 0.4, 0.5, 0.6, 0.7]
LOG = ROOT / "nms_sweep.log"

# (ten run goc, loai, dataset, cac co rieng)
JOBS = [
    ("p_faster_s16",      "faster", "data_person", ["--arch", "vgg16", "--stride", "16"]),
    ("p_faster_s16_40k",  "faster", "data_person", ["--arch", "vgg16", "--stride", "16"]),
    ("p_faster_s16_all",  "faster", "data_person", ["--arch", "vgg16", "--stride", "16"]),
    ("p_faster_s8",       "faster", "data_person", ["--arch", "vgg16", "--stride", "8"]),
    ("p_faster_s8_40k",   "faster", "data_person", ["--arch", "vgg16", "--stride", "8"]),
    ("p_faster_s8_all",   "faster", "data_person", ["--arch", "vgg16", "--stride", "8"]),
    ("p_fast_vgg16",      "fast",   "data_person", ["--arch", "vgg16", "--short", "600", "--max-size", "1000"]),
    ("p_fast_alexnet_s600",  "fast", "data_person", ["--arch", "alexnet", "--short", "600",  "--max-size", "1000"]),
    ("p_fast_alexnet_s800",  "fast", "data_person", ["--arch", "alexnet", "--short", "800",  "--max-size", "1333"]),
    ("p_fast_alexnet_s1000", "fast", "data_person", ["--arch", "alexnet", "--short", "1000", "--max-size", "1667"]),
    ("p_yolo_v8n",      "yolo", "data_person", ["--weights", "../yolov8n.pt", "--imgsz", "640"]),
    ("p_yolo_v8s",      "yolo", "data_person", ["--weights", "../yolov8s.pt", "--imgsz", "640"]),
    ("p_yolo_v8m",      "yolo", "data_person", ["--weights", "../yolov8m.pt", "--imgsz", "640"]),
    ("p_yolo_v8m_960",  "yolo", "data_person", ["--weights", "../yolov8m.pt", "--imgsz", "960"]),
    # doi chung: ben bo xe tran recall o 0.3 da la 99.7% nen nguong PHAI khong
    # anh huong. Do de xac nhan chu khong suy luan.
    ("fasterrcnn_vgg16_s8_all", "faster", "data", ["--arch", "vgg16", "--stride", "8"]),
    ("yolo_v8m",                "yolo",   "data", ["--weights", "../yolov8m.pt", "--imgsz", "640"]),
    # bo du lieu cua nhom, cho khop nguong
    ("hust_p_faster_s8_all", "faster", "data_hust_person", ["--arch", "vgg16", "--stride", "8"]),
    ("hust_faster_s8_all",   "faster", "data_hust_veh",    ["--arch", "vgg16", "--stride", "8"]),
]
# R-CNN bi loai khoi quet: 4.18 s/anh (300 anh x 5 nguong = 1.7 gio cho MOT run),
# va mAP cua no la 0.068-0.097 -- rang buoc that su la no khong phan loai noi
# vung dong, khong phai tran NMS. Ghi ro de khong ai tuong da do roi.


def say(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    with LOG.open("a") as f:
        f.write(m + "\n")


def run_one(name, kind, data, flags, split, thr):
    """Cham mot mo hinh o mot nguong. Tra mAP hoac None."""
    tag = f"{name}__{data}__{split}__nms{thr}"
    out = OUT / tag
    res = out / "results.json"
    key = f"eval_{split}"
    if res.exists():
        d = json.loads(res.read_text()).get(key)
        if isinstance(d, dict) and d.get("mAP") is not None:
            return d["mAP"], True            # da co
    out.mkdir(parents=True, exist_ok=True)
    if kind in ("faster", "fast"):
        src = ROOT / "runs" / name / "model.pt"
        if not src.exists():
            say(f"  !! thieu {src}")
            return None, False
        dst = out / "model.pt"
        if not dst.exists():
            try:
                dst.hardlink_to(src)
            except OSError:
                dst.symlink_to(src)
    if kind == "faster":
        cmd = [PY, "faster_rcnn.py", "--data", data, "--out", str(out),
               "--stage", "eval", "--eval-split", split, "--nms-thr", str(thr)] + flags
    elif kind == "fast":
        cmd = [PY, "fast_rcnn.py", "--data", data, "--out", str(out),
               "--stage", "eval", "--eval-split", split, "--nms-thr", str(thr)] + flags
    else:
        cmd = [PY, "yolo_eval.py", "--data", data, "--out", str(out),
               "--split", split, "--nms-iou", str(thr)] + flags
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        say(f"  !! THAT BAI {tag} ({time.time()-t0:.0f}s)")
        say("     " + (p.stderr.strip().splitlines() or ["(khong co stderr)"])[-1])
        return None, False
    d = json.loads((out / "results.json").read_text()).get(key, {})
    return d.get("mAP"), False


def main():
    say(f"\n{'='*70}\nBAT DAU {time.strftime('%F %H:%M:%S')}")
    fail = 0
    curves = {}
    for name, kind, data, flags in JOBS:
        row = {}
        for thr in THRS:
            mAP, cached = run_one(name, kind, data, flags, "val", thr)
            if mAP is None:
                fail += 1
            row[thr] = mAP
            say(f"  val  {name:<26} {data:<17} nms {thr}  "
                f"mAP {'-' if mAP is None else f'{mAP:.4f}'}{'  (cu)' if cached else ''}")
        curves[f"{name}|{data}"] = row
        (OUT / "curves_val.json").write_text(json.dumps(curves, indent=1))

    say(f"\n--- chon nguong tu VAL roi cham TEST mot lan ---")
    final = {}
    for name, kind, data, flags in JOBS:
        row = curves[f"{name}|{data}"]
        ok = {t: v for t, v in row.items() if v is not None}
        if not ok:
            say(f"  bo qua {name}: khong co diem val nao")
            continue
        best = max(ok, key=lambda t: ok[t])
        mAP, cached = run_one(name, kind, data, flags, "test", best)
        if mAP is None:
            fail += 1
        final[f"{name}|{data}"] = {"nms_chon_tu_val": best, "val": ok[best], "test": mAP,
                                  "val_curve": row}
        say(f"  test {name:<26} {data:<17} nms {best} (tu val)  "
            f"val {ok[best]:.4f}  test {'-' if mAP is None else f'{mAP:.4f}'}")
        (OUT / "final.json").write_text(json.dumps(final, indent=1))

    say(f"\nXONG {time.strftime('%F %H:%M:%S')}  so buoc that bai: {fail}")
    say(f"ket qua: {OUT/'curves_val.json'} va {OUT/'final.json'}")
    return fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
