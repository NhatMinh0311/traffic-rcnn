"""Tao checkpoint mam de tinh chinh sang bo lop KHAC so lop.

Van de: `faster_rcnn.py --resume` goi `net.load_state_dict(sd["sd"])` o che do
nghiem ngat. Checkpoint CrowdHuman co dau ra 2 lop (1 person + nen), checkpoint
SoICT co 5 (4 xe + nen); bo 3 lop can 4. Hai tensor `det.cls_score` va
`det.bbox_pred` lech hinh dang -> nap that bai. Moi phan con lai (backbone, RPN,
hai lop fc cua RoI head) hinh dang giong y nguyen va chinh la phan dang chuyen.

Script nay giu moi tensor trung hinh dang, de nguyen dau ra khoi tao moi cua
mo hinh 3 lop, roi ghi ra `model.pt` moi. Giu `it` cua nguon (nen --iters phai
dat la it + so buoc muon chay them, dung nhu loi chay dem) va BO `opt`: trang
thai Adam/SGD cua dau ra cu khong con y nghia, de None thi optimizer khoi tao
lai sach.

    seed_ckpt.py --src runs/p_faster_s8_all/model.pt --data dv2_3c_all \
                 --out runs/v2_ft_3c_all_person/model.pt
"""
import argparse
from pathlib import Path

import torch

import common
from faster_rcnn import FasterRCNN

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="vgg16")
    args = ap.parse_args()

    common.load_data(ROOT / args.data)          # dat common.CLASSES tu splits.json
    src = torch.load(args.src, map_location="cpu")
    stride = src.get("stride", 8)
    net = FasterRCNN(args.arch, common.NC, pretrained=True, stride=stride)
    tgt = net.state_dict()

    kept, reset, missing = [], [], []
    for k, v in tgt.items():
        if k not in src["sd"]:
            missing.append(k)
        elif src["sd"][k].shape == v.shape:
            tgt[k] = src["sd"][k]; kept.append(k)
        else:
            reset.append(f"{k} {tuple(src['sd'][k].shape)} -> {tuple(v.shape)}")
    extra = [k for k in src["sd"] if k not in tgt]

    print(f"{args.src} -> {args.data} ({common.NC} lop: {common.CLASSES})")
    print(f"  giu {len(kept)} tensor")
    for r in reset:   print(f"  khoi tao lai: {r}")
    for m in missing: print(f"  !! khong co trong nguon: {m}")
    for e in extra:   print(f"  !! chi co o nguon: {e}")
    # CHI hai lop dau ra (cls_score, bbox_pred -- moi lop co weight va bias,
    # tong 4 tensor) duoc phep lech. Lech cho khac la sai arch hoac sai stride,
    # va im lang nap tiep thi se ra mot run "tinh chinh" thuc ra la nua ngau
    # nhien -- dung loai confound da mat nhieu thoi gian nhat cua du an nay.
    bad = [r for r in reset
           if not r.startswith(("det.cls_score.", "det.bbox_pred."))]
    if bad or missing or extra:
        raise SystemExit(f"!! lech ngoai hai lop dau ra: {bad or missing or extra}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"!! {out} da ton tai -- khong ghi de")
    torch.save({"sd": tgt, "it": src.get("it", 0), "stride": stride}, out)
    print(f"  ghi {out}  (it={src.get('it', 0)}, bo opt)")


if __name__ == "__main__":
    main()
