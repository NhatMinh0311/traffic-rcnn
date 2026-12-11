"""Tong hop ket qua tat ca run thanh bang so sanh (markdown + json).

Hach toan thoi gian TRUNG THUC: ca R-CNN va Fast R-CNN deu phai chay
Selective Search truoc, va buoc nay nam tren CPU. Neu bo qua no thi bang
so sanh se noi doi ve toc do thuc te - do cung chinh la ly do Faster R-CNN
thay Selective Search bang RPN.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common

ROOT = Path(__file__).parent


def fmt(x, n=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{n}f}" if x == x else "n/a"
    return str(x)


def pos(x):
    """Chi giu so do thoi gian duong; nguoc lai -> None (khong do duoc)."""
    return x if isinstance(x, (int, float)) and x > 0 else None


def hms(sec):
    if sec is None:
        return "-"
    sec = float(sec)
    if sec < 60:
        return f"{sec:.0f}s"
    if sec < 3600:
        return f"{sec/60:.0f}m"
    return f"{sec/3600:.1f}h"


def run_data(cfg):
    """Thu muc dataset ma mot run da dung, duoi dang duong dan tuyet doi."""
    d = Path(cfg.get("data") or "data")
    return d if d.is_absolute() else ROOT / d


def same_subset(split, data, pat="*"):
    """Cham diem lai cac dets da luu tren GIAO cua cac tap anh.

    Can thiet vi khong phai run nao cung danh gia du so anh (R-CNN vgg16 chi
    chay 100/500 anh test vi 38.7 s/anh). So truc tiep hai o mAP cham tren hai
    tap anh khac nhau la so sai: tien to 100 anh dau de hon trung binh, nen o
    do bi doi len khoang +0.01..+0.04 so voi khi cham du 500 anh.
    """
    anns, _ = common.load_data(data)
    runs = {}
    for f in sorted((ROOT / "runs").glob(f"{pat}/dets_{split}.npz")):
        rj = f.parent / "results.json"
        if rj.exists() and run_data(json.loads(rj.read_text()).get("config", {})) != data:
            continue
        with np.load(f) as z:
            ids = sorted({k.split("|")[0] for k in z.files})
            runs[f.parent.name] = (ids, {i: tuple(z[f"{i}|{n}"] for n in range(3))
                                         for i in ids})
    if len(runs) < 2:
        return None
    sub = sorted(set.intersection(*[set(v[0]) for v in runs.values()]))
    if len({len(v[0]) for v in runs.values()}) == 1:
        return None                      # moi run cung so anh -> bang chinh da cong bang
    gts = {i: (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4),
               anns[i]["labels"]) for i in sub}
    ig = common.ignores_of(anns, sub)
    rows = []
    for name, (ids, dets) in runs.items():
        mAP, aps = common.eval_detections({i: dets[i] for i in sub}, gts, 0.5,
                                          ignores=ig)
        rows.append((name, len(ids), mAP, aps))
    rows.sort(key=lambda r: -r[2])
    out = [f"### {split}: cham lai tren cung {len(sub)} anh",
           "",
           f"Giao cua {len(runs)} run. Cot `#anh goc` la so anh run do tu danh gia; "
           "o nao khac so con lai thi mAP trong bang tren KHONG so truc tiep duoc.",
           "",
           "| run | #anh goc | mAP@0.5 | " + " | ".join(f"AP {c}" for c in common.CLASSES) + " |",
           "|" + "---|" * (3 + len(common.CLASSES))]
    for name, n, mAP, aps in rows:
        out.append(f"| {name} | {n} | **{mAP:.4f}** | "
                   + " | ".join(f"{a:.4f}" for a in aps) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data",
                    help="thu muc dataset (data = xe, data_person = CrowdHuman)")
    ap.add_argument("--runs", default="*",
                    help="mau thu muc run, vd 'p_*' cho cac run dữ liệu nguoi. "
                         "Bat buoc phai loc khi co nhieu dataset: tron run xe voi "
                         "run nguoi vao mot bang la tron ca bo lop khac nhau.")
    ap.add_argument("--out", default="benchmark",
                    help="ten file ket qua trong runs/ (khong duoi)")
    args = ap.parse_args()
    data = Path(args.data)
    if not data.is_absolute():
        data = ROOT / data
    # nap du lieu SOM: common.CLASSES duoc dat tu splits.json va moi tieu de bang
    # ben duoi deu doc bien nay
    common.load_data(data)

    runs = sorted((ROOT / "runs").glob(f"{args.runs}/results.json"))
    if not runs:
        print("chua co run nao trong runs/"); return

    ss_meta = {}
    for s in ("train", "val", "test"):
        f = data / f"proposals_{s}_meta.json"
        if f.exists():
            ss_meta[s] = json.loads(f.read_text())

    rows = []
    skipped = []
    for r in runs:
        res = json.loads(r.read_text())
        cfg = res.get("config", {})
        name = r.parent.name
        # CHAN TRON DATASET tai nguon: moi run ghi lai --data cua no trong config
        # ("" = mac dinh "data"). Loc theo day chac chan hon loc theo mau ten run,
        # vi tron hai bo lop khac nhau vao mot bang la sai am tham, khong bao loi.
        if run_data(cfg) != data:
            skipped.append(name)
            continue
        # bo tien to dataset ("p_" = du lieu nguoi) truoc khi nhan dang ho mo hinh,
        # va thu "faster" TRUOC "fast" vi "fasterrcnn" cung chua chuoi "fast".
        # error_analysis.label_of co ban sao cua logic nay -- sua thi sua ca hai.
        key = name[2:] if name.startswith("p_") else name
        if key.startswith("yolo"):
            family = "YOLOv8"          # zero-shot COCO, khong tinh chinh
        elif key.startswith(("fasterrcnn", "faster")):
            family = "Faster R-CNN"
        elif key.startswith(("fastrcnn", "fast")):
            family = "Fast R-CNN"
        else:
            family = "R-CNN"
        arch = cfg.get("arch", "?")
        train_sec = res.get("train_sec") or (
            (res.get("finetune_sec") or 0) + (res.get("extract_sec") or 0)
            + (res.get("svm_sec") or 0)) or None
        for key, ev in res.items():
            if not key.startswith("eval_") or not isinstance(ev, dict):
                continue
            split = key.replace("eval_", "")
            ss = ss_meta.get(split.split("_")[0], {})
            # Faster R-CNN tu sinh proposal bang RPN -> khong ton Selective Search
            if ev.get("needs_selective_search") is False or family == "Faster R-CNN":
                ss = {}
            rows.append(dict(
                run=name, family=family, arch=arch, split=split,
                mAP=ev.get("mAP"), AP=ev.get("AP", {}),
                # thoi gian <= 0 la vo nghia (dong ho he thong nhay lui giua lúc
                # chay) -> coi nhu khong do duoc, tuyet doi khong suy ra so khac
                net_sec=pos(ev.get("sec_per_img")),
                ss_sec=pos(ss.get("sec_per_img")),
                props=ev.get("mean_props"),
                recall=(res.get("rpn_recall", {}).get("recall@0.5")
                        if family == "Faster R-CNN" else ss.get("recall@0.5")),
                n_imgs=ev.get("n_imgs"), train_sec=train_sec,
                note=" ".join(filter(None, [
                    "SVD" if "svd" in key else "",
                    # stride cua feature map: khac biet duy nhat giua 2 lan chay Faster R-CNN
                    f"stride {cfg['stride']}" if family == "Faster R-CNN"
                    and cfg.get("stride") else "",
                    # phan biet run 1200 anh voi run dung ca 5392 anh train
                    f"{cfg['n_train_imgs']} anh train"
                    if cfg.get("n_train_imgs", 1200) != 1200 else "",
                    # ty le dau vao: chi co nghia voi Fast/Faster R-CNN. Thieu cai
                    # nay thi cac dong thi nghiem ty le giong het nhau trong bang.
                    f"short {cfg['short']}" if family != "R-CNN"
                    and cfg.get("short", 600) != 600 else ""]))))

    rows.sort(key=lambda d: (d["split"], -(d["mAP"] or 0)))
    lines = []
    lines.append("| Mo hinh | Backbone | Split | #anh | mAP@0.5 | " +
                 " | ".join(f"AP {c}" for c in common.CLASSES) +
                 " | t/anh (mang) | t/anh (+SS) | proposal/anh | recall@0.5 | t huan luyen |")
    lines.append("|" + "---|" * (11 + len(common.CLASSES)))
    for d in rows:
        # ss_sec thieu co hai nghia khac nhau: Faster R-CNN KHONG dung Selective
        # Search (-> dung 0, tong = thoi gian mang), con net_sec thieu la mat phep
        # do (-> tong khong biet, khong duoc cong nhu 0 roi bao ra nhu that)
        tot = None if d["net_sec"] is None else d["net_sec"] + (d["ss_sec"] or 0)
        lines.append(
            f"| {d['family']}{', '+d['note'] if d['note'] else ''} | {d['arch']} | {d['split']} "
            f"| {d['n_imgs']} | **{fmt(d['mAP'])}** | " +
            " | ".join(fmt(d["AP"].get(c)) for c in common.CLASSES) +
            f" | {fmt(d['net_sec'],3)}{'s' if d['net_sec'] is not None else ''} "
            f"| {fmt(tot,2)}{'s' if tot is not None else ''} | {fmt(d['props'],0)} "
            f"| {fmt(d['recall'],3)} | {hms(d['train_sec'])} |")

    table = "\n".join(lines)
    print(table)
    if skipped:
        print(f"\n(bo qua {len(skipped)} run thuoc dataset khac: "
              f"{', '.join(skipped)})")

    # so sanh toc do R-CNN vs Fast R-CNN tren cung split
    print("\n=== Tang toc Fast R-CNN so voi R-CNN (cung backbone, cung split) ===")
    speed = []
    for d in rows:
        if d["note"]:
            continue
        for e in rows:
            if (e["family"] == "R-CNN" and d["family"] == "Fast R-CNN"
                    and e["arch"] == d["arch"] and e["split"] == d["split"]
                    and e["net_sec"] and d["net_sec"]):
                sp = e["net_sec"] / d["net_sec"]
                if e["ss_sec"] is None or d["ss_sec"] is None:
                    continue
                tot_r = e["net_sec"] + e["ss_sec"]
                tot_f = d["net_sec"] + d["ss_sec"]
                speed.append(dict(arch=d["arch"], split=d["split"], x_net=sp,
                                  x_total=tot_r / tot_f,
                                  mAP_rcnn=e["mAP"], mAP_fast=d["mAP"]))
                print(f"  {d['arch']:8s} {d['split']:5s}: mang nhanh hon {sp:6.1f}x "
                      f"| ke ca Selective Search chi {tot_r/tot_f:4.1f}x "
                      f"| mAP {e['mAP']:.4f} -> {d['mAP']:.4f}")
    if not speed:
        print("  (can ca R-CNN va Fast R-CNN cung backbone+split)")

    out = {"rows": rows, "speedup": speed, "ss_meta": ss_meta}
    (ROOT / "runs" / f"{args.out}.json").write_text(json.dumps(out, indent=1))
    extra = [t for t in (same_subset(s, data, args.runs)
                         for s in ("val", "test")) if t]
    if extra:
        print("\n=== Cham lai tren cung tap anh ===")
        for t in extra:
            print("\n" + t)
    (ROOT / "runs" / f"{args.out}.md").write_text(
        "# R-CNN vs Fast R-CNN tren SoICT-24 (anh ban ngay)\n\n" + table + "\n"
        + ("\n## So sanh tren cung tap anh\n\n" + "\n\n".join(extra) + "\n"
           if extra else ""))
    print(f"\nluu runs/{args.out}.md va runs/{args.out}.json")


if __name__ == "__main__":
    main()
