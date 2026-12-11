"""Kiem tra mot export Roboflow TRUOC khi dung no. Khong GPU, khong phu thuoc du an.

Dung: check_labels.py <file.zip | thu-muc>

Doc duoc ca hai dinh dang Roboflow:
  COCO     <split>/_annotations.coco.json
  YOLOv8   data.yaml + <split>/labels/*.txt

In ra ba thu, va ca ba deu da tung lam toi ket luan sai neu khong kiem:

1. DANH SACH LOP + so hop moi lop. Lop chi co vai chuc hop khong the thanh mot
   lop rieng: mAP binh quan theo lop nen mot lop AP thap keo tut con so dau bang
   nhieu hon han ty trong thuc cua no trong du lieu.

2. TI LE h/w cua hop xe. Day la cach phat hien QUY UOC NHAN chi bang so:
   xe may bao ca nguoi lai thi hop cao hon rong (h/w ~ 1.8); hop chi bao chiec
   xe thi rong hon cao (h/w ~ 0.84). Hai quy uoc nay KHONG so sanh duoc voi
   nhau, va tron chung lai thi mAP@0.75 sut ve gan 0 ma khong bao loi.

3. TY LE person NAM TREN XE. Huong dan gan nhan cua nhom noi nguoi ngoi tren xe
   KHONG co box person rieng. Neu ty le nay cao thi export dang theo quy uoc
   NGUOC LAI (hoac la nhan may gan san chua sua).
"""
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

VEHICLE = {"motorbike", "motorcycle", "bicycle", "bike", "car", "truck", "bus",
           "large_vehicle", "van"}
PERSON = {"person", "pedestrian", "people"}


class Src:
    """Doc file trong zip hoac trong thu muc, cung mot giao dien."""

    def __init__(self, p):
        p = Path(p)
        self.zip = zipfile.ZipFile(p) if p.suffix == ".zip" else None
        self.root = None if self.zip else p
        self.names = (self.zip.namelist() if self.zip
                      else [str(q.relative_to(p)) for q in p.rglob("*") if q.is_file()])

    def read(self, name):
        return self.zip.read(name) if self.zip else (self.root / name).read_bytes()


def from_coco(src):
    """-> {(split, img): {lop: [[x1,y1,x2,y2], ...]}}"""
    out = {}
    files = [n for n in src.names if n.endswith("_annotations.coco.json")]
    if not files:
        return None
    for n in files:
        d = json.loads(src.read(n))
        sp = n.split("/")[0] if "/" in n else "."
        cats = {c["id"]: c["name"] for c in d["categories"]}
        size = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
        for im in d["images"]:
            out.setdefault((sp, im["id"]), {})
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            out.setdefault((sp, a["image_id"]), {}) \
               .setdefault(cats[a["category_id"]], []).append([x, y, x + w, y + h])
        _ = size
    return out


def from_yolo(src):
    """YOLOv8: toa do chuan hoa. Khong co kich thuoc anh trong file nhan, nen
    giu nguyen don vi chuan hoa -- ti le h/w va IoA van dung, chi 'px' la sai.
    Phai nhan lai ti le anh (1920/1080) de h/w so sanh duoc voi doi thuc."""
    ymls = [n for n in src.names if n.endswith(("data.yaml", "data.yml"))]
    labs = [n for n in src.names if "/labels/" in n and n.endswith(".txt")]
    if not (ymls and labs):
        return None
    txt = src.read(ymls[0]).decode("utf-8", "replace")
    # doc 'names:' khong can pyyaml: ca hai dang Roboflow hay xuat
    names = None
    for line in txt.splitlines():
        if line.strip().startswith("names:") and "[" in line:
            names = [s.strip().strip("'\"")
                     for s in line.split("[", 1)[1].rsplit("]", 1)[0].split(",")]
    if names is None:
        names, grab = [], False
        for line in txt.splitlines():
            if line.strip().startswith("names:"):
                grab = True
                continue
            if grab:
                s = line.strip()
                if s.startswith("- "):
                    names.append(s[2:].strip().strip("'\""))
                elif s and not s[0].isspace():
                    break
    if not names:
        raise SystemExit(f"khong doc duoc 'names:' trong {ymls[0]}")
    print(f"(YOLOv8: {len(names)} lop tu {ymls[0]}; toa do chuan hoa, da nhan "
          f"lai 1920x1080 de ti le h/w doc duoc)")
    out = {}
    for n in labs:
        sp = n.split("/")[0] if "/" in n else "."
        key = (sp, Path(n).stem)
        out.setdefault(key, {})
        for line in src.read(n).decode().splitlines():
            f = line.split()
            if len(f) < 5:
                continue
            c, cx, cy, w, h = int(f[0]), *map(float, f[1:5])
            if w <= 0 or h <= 0:
                continue
            x1, y1 = (cx - w / 2) * 1920, (cy - h / 2) * 1080
            out[key].setdefault(names[c], []).append(
                [x1, y1, x1 + w * 1920, y1 + h * 1080])
    return out


def ioa(a, b):
    """Phan dien tich cua a nam trong b. Dung IoA chu khong IoU: hop nguoi lai
    nho hon han hop xe nen IoU luon thap du nguoi nam tron trong xe."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / (((a[2] - a[0]) * (a[3] - a[1])) + 1e-9)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    src = Src(sys.argv[1])
    per = from_coco(src) or from_yolo(src)
    if per is None:
        raise SystemExit("khong thay _annotations.coco.json lan data.yaml+labels/")

    splits = Counter(sp for sp, _ in per)
    print(f"\n{len(per)} anh, split: {dict(splits)}")

    boxes = {}
    for g in per.values():
        for k, v in g.items():
            boxes.setdefault(k, []).extend(v)
    n_tot = sum(len(v) for v in boxes.values())

    print(f"\n{'lop':16s} {'#hop':>7s} {'%':>6s} {'h/w':>6s} {'canh ngan':>10s} "
          f"{'#anh':>6s}")
    print("-" * 56)
    for k in sorted(boxes, key=lambda k: -len(boxes[k])):
        b = boxes[k]
        hw = sorted((y2 - y1) / max(x2 - x1, 1e-9) for x1, y1, x2, y2 in b)
        sh = sorted(min(x2 - x1, y2 - y1) for x1, y1, x2, y2 in b)
        nim = sum(1 for g in per.values() if g.get(k))
        print(f"{k:16s} {len(b):7d} {len(b)/n_tot*100:5.1f}% "
              f"{hw[len(hw)//2]:6.2f} {sh[len(sh)//2]:9.0f}px {nim:6d}")
    print(f"{'TONG':16s} {n_tot:7d}")

    # --- quy uoc nhan ---
    veh = [k for k in boxes if k.lower() in VEHICLE]
    ppl = [k for k in boxes if k.lower() in PERSON]
    if not (veh and ppl):
        print("\n(khong co ca lop nguoi va lop xe -> bo qua kiem tra quy uoc)")
        return
    nv = sum(len(boxes[k]) for k in veh)
    npp = sum(len(boxes[k]) for k in ppl)
    v_hit = p_hit = 0
    for g in per.values():
        vs = [b for k in veh for b in g.get(k, [])]
        ps = [b for k in ppl for b in g.get(k, [])]
        v_hit += sum(1 for v in vs if any(ioa(p, v) > 0.3 for p in ps))
        p_hit += sum(1 for p in ps if any(ioa(p, v) > 0.3 for v in vs))

    print(f"\n=== Quy uoc nhan nguoi lai ===")
    print(f"hop xe co >=1 hop nguoi chong len (IoA>0.3): "
          f"{v_hit}/{nv} = {v_hit/max(nv,1)*100:.1f}%")
    print(f"hop nguoi nam >30% trong mot hop xe:         "
          f"{p_hit}/{npp} = {p_hit/max(npp,1)*100:.1f}%")
    print(f"ty le nguoi/xe: {npp/max(nv,1):.2f}")
    hw_v = sorted((y2-y1)/max(x2-x1,1e-9) for k in veh for x1,y1,x2,y2 in boxes[k])
    med = hw_v[len(hw_v)//2]
    print(f"h/w trung vi cua hop xe: {med:.2f}")
    if p_hit / max(npp, 1) > 0.15:
        print("\n-> NGUOI LAI CO BOX RIENG. Nguoc voi huong dan gan nhan cua nhom\n"
              "   ('nguoi ngoi tren xe KHONG co box person rieng'). Hoac export\n"
              "   nay la nhan may gan san chua sua, hoac nhom da doi quy uoc.\n"
              "   Phai chot truoc khi train: so do hai quy uoc KHONG so duoc.")
    elif med > 1.3:
        print("\n-> Hop xe BAO CA NGUOI LAI (h/w > 1.3), khop huong dan cua nhom\n"
              "   va khop quy uoc SoICT-24. Nhung KHONG khop hust-traffic-cnt1 v1\n"
              "   (h/w 0.84) -> moi so da cham tren v1 phai cham lai.")
    else:
        print("\n-> Hop xe chi bao CHIEC XE, va nguoi lai khong co box rieng.\n"
              "   Vay nguoi lai khong duoc gan nhan gi ca -- kiem lai bang mat.")


if __name__ == "__main__":
    main()
