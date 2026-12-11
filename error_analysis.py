"""Phan tich loai loi cua cac du doan duong tinh gia (kieu Hoiem 2012).

Voi moi mo hinh: lay K du doan diem cao nhat tren toan bo split, K = so hop GT
(tuc moi mo hinh duoc cap cung mot "ngan sach" du doan), roi phan loai tung cai:
  TP  IoU >= 0.5 voi mot GT dung lop chua ai khop
  Loc IoU trong [0.1, 0.5) voi GT dung lop  -> dinh vat nhung khung lech
  Dup trung mot GT da khop
  Cls IoU >= 0.5 voi GT nhung sai lop
  BG  khong dinh GT nao -> nen
Them mAP@0.75 va IoU trung binh cua TP de do rieng chat luong dinh vi.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common

ROOT = Path(__file__).resolve().parent


def load_dets(path):
    out = {}
    with np.load(path) as z:
        for key in z.files:
            k, n = key.rsplit("|", 1)
            out.setdefault(k, [None] * 3)[int(n)] = z[key]
    return {k: tuple(v) for k, v in out.items()}


def label_of(run):
    """Ten ngan cho bang, lay tu config cua run."""
    f = ROOT / "runs" / run / "results.json"
    cfg = json.loads(f.read_text()).get("config", {}) if f.exists() else {}
    # bo tien to dataset (vd "p_" cho du lieu nguoi) truoc khi nhan dang ho mo hinh;
    # va phai thu "faster" TRUOC "fast" vi "fasterrcnn" cung chua chuoi "fast"
    key = run[2:] if run.startswith("p_") else run
    if key.startswith("yolo"):
        name = "YOLOv8 zs"             # zs = zero-shot, trong so COCO
    elif key.startswith(("fasterrcnn", "faster")):
        name = f"Faster s{cfg.get('stride', '?')}"
        if cfg.get("n_train_imgs", 1200) != 1200:
            name += f" ({cfg['n_train_imgs']} anh)"
    elif key.startswith(("fastrcnn", "fast")):
        name = "Fast"
    else:
        name = "R-CNN"
    # --short chi anh huong Fast/Faster R-CNN (R-CNN warp crop ve 227 tu anh goc
    # nen bat bien); hien ra de ba dong thi nghiem ty le khong lan vao nhau
    if name not in ("R-CNN",) and not name.startswith("YOLO") \
            and cfg.get("short", 600) != 600:
        name += f" @{cfg['short']}"
    return f"{name} {cfg.get('arch', '?')}"


def analyse(run, split, anns, keep_ids=None):
    dets = load_dets(ROOT / "runs" / run / f"dets_{split}.npz")
    if keep_ids is not None:
        # phai cat CA dets, khong chi danh sach ids: eval_detections nhan dets va
        # gts roi rac, de lai anh khong co GT doi ung thi moi du doan tren do
        # thanh duong tinh gia va mAP sut gia tao
        dets = {i: v for i, v in dets.items() if i in keep_ids}
    ids = sorted(dets)
    gts = {i: (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4),
               np.asarray(anns[i]["labels"])) for i in ids}
    n_gt = sum(len(g[1]) for g in gts.values())

    flat = [(float(s[j]), i, b[j], int(l[j]))
            for i in ids for b, s, l in [dets[i]] for j in range(len(s))]
    flat.sort(key=lambda t: -t[0])
    K = min(n_gt, len(flat))

    ignores = common.ignores_of(anns, ids) or {}
    used = {i: np.zeros(len(gts[i][1]), bool) for i in ids}
    cnt = dict(TP=0, Loc=0, Dup=0, Cls=0, BG=0, Ign=0)
    tp_iou = []
    for _, i, box, lab in flat[:K]:
        gb, gl = gts[i]
        ious = common.iou_matrix(box[None], gb)[0] if len(gl) else np.zeros(0)
        same = gl == lab if len(gl) else np.zeros(0, bool)
        j = int(np.argmax(np.where(same, ious, -1.0))) if same.any() else -1
        iou_same = ious[j] if j >= 0 else 0.0
        if iou_same >= 0.5:
            if used[i][j]:
                cnt["Dup"] += 1
            else:
                used[i][j] = True
                cnt["TP"] += 1
                tp_iou.append(iou_same)
            continue
        # chua khop GT that -> vung ignore duoc uu tien truoc khi ket luan la loi
        ig = ignores.get(i)
        if ig is not None and len(ig) and \
                common.ioa_matrix(box[None], ig)[0].max() >= 0.5:
            cnt["Ign"] += 1
        elif iou_same >= 0.1:
            cnt["Loc"] += 1
        elif len(ious) and ious.max() >= 0.5:
            cnt["Cls"] += 1
        else:
            cnt["BG"] += 1

    return dict(run=run, label=label_of(run), split=split, n_gt=n_gt, K=K,
                n_imgs=len(ids), det_per_img=len(flat) / len(ids),
                mAP50=common.eval_detections(dets, gts, 0.5,
                                             ignores=ignores or None)[0],
                mAP75=common.eval_detections(dets, gts, 0.75,
                                             ignores=ignores or None)[0],
                tp_iou=float(np.mean(tp_iou)) if tp_iou else 0.0,
                **{k: v / K for k, v in cnt.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--runs", default="*",
                    help="mau thu muc run, vd 'p_*'. Phai loc khi co nhieu dataset: "
                         "id anh cua dataset khac khong co trong anns -> KeyError.")
    ap.add_argument("--same-imgs", action="store_true",
                    help="gioi han moi run ve GIAO cac tap anh. Can khi co run "
                         "danh gia it anh hon (R-CNN vgg16 chi 100/500 anh test) "
                         "-- tien to 100 anh dau de hon trung binh nen ty le loi "
                         "khong so truc tiep duoc voi run cham du 500 anh.")
    args = ap.parse_args()

    anns, _ = common.load_data(Path(args.data))
    want = Path(args.data)
    if not want.is_absolute():
        want = ROOT / want

    def run_data(run):
        f = ROOT / "runs" / run / "results.json"
        cfg = json.loads(f.read_text()).get("config", {}) if f.exists() else {}
        d = Path(cfg.get("data") or "data")
        return d if d.is_absolute() else ROOT / d

    # loc theo --data ma run da ghi trong config, khong theo mau ten: tron hai bo
    # lop khac nhau vao mot bang la sai am tham (va id anh khong co trong anns)
    runs = sorted(p.parent.name
                  for p in (ROOT / "runs").glob(f"{args.runs}/dets_{args.split}.npz"))
    drop = [r for r in runs if run_data(r) != want]
    runs = [r for r in runs if r not in drop]
    if drop:
        print(f"(bo qua {len(drop)} run thuoc dataset khac: {', '.join(drop)})")
    if not runs:
        print(f"khong co runs/{args.runs}/dets_{args.split}.npz")
        return

    keep = None
    if args.same_imgs:
        sets = [set(load_dets(ROOT / "runs" / r / f"dets_{args.split}.npz"))
                for r in runs]
        keep = set.intersection(*sets)
        print(f"--same-imgs: giao cua {len(runs)} run = {len(keep)} anh "
              f"(tung run co {sorted({len(x) for x in sets})})")
    rows = [analyse(r, args.split, anns, keep) for r in runs]
    # Nhan trung nhau thi bang khong doc duoc (da bi 3 lan: stride, short, mining).
    # Thay vi liet ke tung khoa config co the khac nhau, phat hien trung roi ghep
    # ten run vao -- dung cho moi khac biet, ke ca khac biet sau nay moi them.
    from collections import Counter
    dup = {k for k, n in Counter(d["label"] for d in rows).items() if n > 1}
    for d in rows:
        if d["label"] in dup:
            d["label"] = f"{d['label']} [{d['run']}]"
    rows.sort(key=lambda d: -d["mAP50"])

    w = max(len(d["label"]) for d in rows)
    hdr = (f"{'mo hinh':{w}s} {'#anh':>5s} {'#det/anh':>9s} {'mAP@.5':>7s} "
           f"{'mAP@.75':>8s} {'IoU TP':>7s} | "
           f"{'TP':>6s} {'Loc':>6s} {'Dup':>6s} {'Cls':>6s} {'BG':>6s} {'Ign':>6s}")
    print(f"\n=== Phan tich loi tren {args.split} ===")
    print(hdr)
    print("-" * len(hdr))
    for d in rows:
        print(f"{d['label']:{w}s} {d['n_imgs']:5d} {d['det_per_img']:9.0f} "
              f"{d['mAP50']:7.4f} {d['mAP75']:8.4f} {d['tp_iou']:7.3f} | " +
              " ".join(f"{d[k] * 100:5.1f}%"
                        for k in ("TP", "Loc", "Dup", "Cls", "BG", "Ign")))
    print(f"\n(ty le tinh tren K du doan diem cao nhat, K = so hop GT cua moi run)")

    # ten file ra phai theo DATASET, khong theo --runs: --runs gio chi la loc phu,
    # neu lay theo no thi chay bo nguoi se ghi de ket qua bo xe (da bi mot lan)
    tag = "" if want.name == "data" else "_" + want.name.replace("data_", "")
    f = (ROOT / "runs" / f"error_analysis_{args.split}{tag}"
                         f"{'_same' if args.same_imgs else ''}.json")
    f.write_text(json.dumps(rows, indent=1))
    print(f"luu {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
