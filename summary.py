"""Bang tom tat val/test cho mot dataset, doc truc tiep tu runs/*/results.json.

Dung rieng voi benchmark.py: file nay chi in mAP tong + so anh da cham diem,
cot khuyet thi de dau '-' chu khong vo. Loc run theo config.data ma chinh run
da ghi, giong benchmark.py, nen run person khong lot vao bang xe.

  python summary.py                 # data (xe)
  python summary.py data_person     # nguoi
"""
import json
import sys
from pathlib import Path


def cell(x, w=8, nd=4):
    return f"{'-':>{w}}" if x is None else f"{x:>{w}.{nd}f}"


def main(data="data"):
    rows = []
    for f in sorted(Path("runs").glob("*/results.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        # run cu khong ghi 'data' => mac dinh la 'data', giong benchmark.py
        if (d.get("config", {}).get("data") or "data") != data:
            continue
        v, t = d.get("eval_val") or {}, d.get("eval_test") or {}
        if v.get("mAP") is None and t.get("mAP") is None:
            continue
        rows.append((f.parent.name, v.get("mAP"), v.get("n_imgs"),
                     t.get("mAP"), t.get("n_imgs")))
    if not rows:
        print(f"Khong co run nao cho --data {data}")
        return
    # sap theo test, thieu test thi lay val, de run chua cham test khong len dau
    rows.sort(key=lambda r: -(r[3] if r[3] is not None else
                              (r[1] if r[1] is not None else -1)))
    w = max(max(len(r[0]) for r in rows), 3)
    print(f"\n=== {data} ===")
    print(f"{'run':{w}s} {'val':>8s} {'#':>5s} {'test':>8s} {'#':>5s}  "
          f"{'test-val':>9s}")
    for n, v, vn, t, tn in rows:
        dv = f"{t - v:+.4f}" if (t is not None and v is not None) else "-"
        print(f"{n:{w}s} {cell(v)} {str(vn) if vn else '-':>5} "
              f"{cell(t)} {str(tn) if tn else '-':>5}  {dv:>9}")
    print("\nCung dau vao thi chenh lech la do SPLIT, khong do mo hinh.")
    print("Dong nao so anh khac nhau thi so bang error_analysis --same-imgs.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
