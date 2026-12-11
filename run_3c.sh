#!/usr/bin/env bash
# BANG BENCHMARK 3 LOP (person / motorbike / bicycle) tren dv2_3c_all.
#
# Muc dich: dung lai dung bang kien truc cua muc 2.2.1 (R-CNN / Fast R-CNN /
# Faster R-CNN / YOLOv8 co san) nhung voi 3 lop, de bao cao co so cho ca lop
# bicycle. Da co san 2 dong: v2_scratch_3c_all va v2_scratch_3c_a.
#
# Tap test: 320 anh, GIU NGUYEN o moi dong. KHONG so truc tiep voi bang 2 lop
# -- vua khac tap test (320 vs 120), vua khac quy uoc anh xa lop cua YOLO
# (COCO bicycle truoc gop vao motorbike, gio la lop rieng).
#
# Ngan sach la THOI LUONG ke tu luc chay, khong phai moc gio tuyet doi: script
# nay restart duoc, mot moc tuyet doi se lam lan chay sau tu choi het moi run
# roi bao "XONG" (loi da gap dem 11/12).
set -u
cd "/home/minh/Documents/Study/Học sâu và ứng dụng/Project/rcnn-soict"
PY=~/miniconda3/envs/course/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=run_3c.log
DATA=dv2_3c_all
FAIL=0
BUDGET_H=${BUDGET_H:-5}
DEADLINE=$(( $(date +%s) + BUDGET_H * 3600 ))
echo "ngan sach ${BUDGET_H}h -> khong nhan run moi sau $(date -d "@$DEADLINE" '+%H:%M')" | tee -a $LOG

$PY -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('!! CUDA khong dung duoc')
torch.randn(64,64,device='cuda').sum().item(); print('  GPU ok:', torch.cuda.get_device_name(0))
" || exit 1

log()  { echo "" | tee -a $LOG; echo "===== $(date '+%F %H:%M:%S')  $*" | tee -a $LOG; }
step() { local d=$1; shift
         log "$d"
         if ! "$@" >>$LOG 2>&1; then
           FAIL=$((FAIL+1)); echo "!! THAT BAI: $d" | tee -a $LOG; return 1
         fi; }
# da co ket qua test chua
have() { $PY -c "
import json,sys
from pathlib import Path
f=Path('$1')/'results.json'
if not f.exists(): sys.exit(1)
d=json.loads(f.read_text()).get('eval_test')
sys.exit(0 if isinstance(d,dict) and d.get('mAP') is not None else 1)"; }
# con du thoi gian de BAT DAU khong. Run bi chem giua duong khong co
# results.json nen have() se cho chay lai tu dau -- mat ca phan da chay.
room() { local need=$1 name=$2
         local left=$(( DEADLINE - $(date +%s) ))
         if [ "$left" -lt "$need" ]; then
           echo "-- con $((left/60)) phut, can $((need/60)) -> bo qua: $name" | tee -a $LOG
           return 1
         fi; }

# ---------------- 1. Faster R-CNN 3 lop, TINH CHINH (2 nguon) ----------------
# Cung ngan sach 6000 iter nhu v2_scratch_3c_all, cung --aug, cung lr 1e-3
# => chenh lech so voi dong "tu dau" CHI do khoi tao.
# Hai nguon vi bo 3 lop khong thuoc hai mien nao: 20526 hop person (mien
# CrowdHuman) va 9189 hop xe (mien SoICT). Chay ca hai thi doc duoc mien nao
# chuyen tot hon, chay mot thi chi doc duoc mot nua.
ft3c() {  # ft3c <ten-run> <checkpoint-nguon>
  local out=runs/$1 src=runs/$2/model.pt
  have "$out" && { echo "-- da co, bo qua: $1" | tee -a $LOG; return 0; }
  room 2700 "$1" || return 0
  if [ ! -e "$out/model.pt" ]; then
    step "$1 -> tao checkpoint mam (doi dau ra sang 3 lop)" \
      $PY seed_ckpt.py --src "$src" --data $DATA --out "$out/model.pt" || return 1
  fi
  step "$1 -> train" \
    $PY faster_rcnn.py --data $DATA --out "$out" --arch vgg16 --stride 8 \
        --resume --iters 46000 --lr 1e-3 --lr-step 44500 --save-every 1000 \
        --aug --eval-split val \
  && step "$1 -> test" \
    $PY faster_rcnn.py --data $DATA --out "$out" --arch vgg16 --stride 8 \
        --stage eval --eval-split test
}
ft3c v2_ft_3c_all_person p_faster_s8_all
ft3c v2_ft_3c_all_veh    fasterrcnn_vgg16_s8_all

# ---------------- 2. Selective Search cho dv2_3c_all (~25 phut CPU) ----------
# R-CNN va Fast R-CNN chi phan loai lai vung de xuat nen bat buoc phai co.
# 684/1175 id trung NGUYEN VAN voi data_hust_person_ft -> nap lai tu cache cu,
# chi sinh moi 491 anh. Tham so cua cache cu dung mac dinh (fast/480/12/
# 0.2-5.0/256/12000) nen trung voi lenh duoi, hop moi va hop cu dong nhat.
step "2 nap lai proposal cu cho $DATA" $PY - "$DATA" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np
data = Path(sys.argv[1]); old = Path("data_hust_person_ft")
cache = {}
for s in ("train", "val", "test"):
    f = old / f"proposals_{s}.npz"
    if f.exists():
        with np.load(f) as z:
            cache.update({k: z[k] for k in z.files})
print(f"cache cu: {len(cache)} anh")
splits = json.loads((data / "splits.json").read_text())
for s in ("train", "val", "test"):
    out = data / f"proposals_{s}.npz"
    if out.exists():
        print(f"{s}: da co {out.name}, khong ghi de"); continue
    have = {i: cache[i] for i in splits[s] if i in cache}
    np.savez_compressed(out, **have)
    print(f"{s}: {len(have)}/{len(splits[s])} anh lay tu cache, "
          f"con {len(splits[s]) - len(have)} anh phai sinh moi")
PYEOF

for sp in train val test; do
  if [ ! -f "$DATA/proposals_${sp}_meta.json" ]; then
    room 2400 "SS $sp" || break
    step "2 Selective Search $sp" $PY gen_proposals.py --data $DATA --split $sp
  fi
done

# ---------------- 3. Fast R-CNN 3 lop tu dau ----------------
if ! have runs/v2_fast_3c_all && room 2400 "Fast R-CNN 3 lop"; then
  step "3 Fast R-CNN 3 lop tu dau" \
    $PY fast_rcnn.py --data $DATA --out runs/v2_fast_3c_all \
        --arch vgg16 --iters 6000 --lr-step 4500 --short 600 --max-size 1000 \
        --resume --eval-split val \
  && step "3 Fast R-CNN 3 lop -> test" \
    $PY fast_rcnn.py --data $DATA --out runs/v2_fast_3c_all \
        --arch vgg16 --short 600 --max-size 1000 --stage eval --eval-split test
fi

# ---------------- 4. R-CNN AlexNet 3 lop tu dau ----------------
# AlexNet chu khong VGG16, dung ly do nhu bang 2 lop: VGG16 mat 52 s/anh nen
# rieng cham 320 anh test da 4.6 gio, va ket luan (R-CNN sup tren canh dong)
# khong phu thuoc backbone. AlexNet: 2.2 s/anh -> test ~12 phut.
if ! have runs/v2_rcnn_3c_all && room 5400 "R-CNN 3 lop"; then
  step "4 R-CNN AlexNet 3 lop tu dau" \
    $PY rcnn.py --data $DATA --out runs/v2_rcnn_3c_all --arch alexnet \
        --eval-split val \
  && step "4 R-CNN 3 lop -> test" \
    $PY rcnn.py --data $DATA --out runs/v2_rcnn_3c_all --arch alexnet \
        --stage eval --eval-split test
fi

# ---------------- 5. YOLOv8m co san: chon nguong NMS tren VAL ---------------
# Bang 2 lop chon nguong NMS bang nms_sweep.py chu khong de mac dinh 0.7 cua
# ultralytics. Lam dung the o day, neu khong thi dong YOLO cua hai bang duoc
# cham theo hai luat khac nhau. Chon tren val, roi moi cham test.
for nms in 0.4 0.5 0.7; do
  o=runs/v2_yolo_3c_960_nms${nms}
  if [ ! -d "$o" ]; then
    step "5 YOLOv8m @960 val, nms $nms" \
      $PY yolo_eval.py --weights ../yolov8m.pt --data $DATA --split val \
          --out "$o" --imgsz 960 --nms-iou $nms
  fi
done
step "5 chon nguong tot nhat tren val roi cham test" $PY - "$DATA" <<'PYEOF'
import json, subprocess, sys
from pathlib import Path
best = max(("0.4", "0.5", "0.7"),
           key=lambda n: json.loads(
               (Path(f"runs/v2_yolo_3c_960_nms{n}/results.json")).read_text()
           )["eval_val"]["mAP"])
for n in ("0.4", "0.5", "0.7"):
    m = json.loads(Path(f"runs/v2_yolo_3c_960_nms{n}/results.json").read_text())
    print(f"  nms {n}: val mAP {m['eval_val']['mAP']:.4f}")
print(f"-> chon nms {best}")
out = f"runs/v2_yolo_3c_960_best"
if not Path(out, "results.json").exists():
    subprocess.run([sys.executable, "yolo_eval.py", "--weights", "../yolov8m.pt",
                    "--data", sys.argv[1], "--split", "test", "--out", out,
                    "--imgsz", "960", "--nms-iou", best], check=True)
PYEOF

# ---------------- 6. Bang ----------------
if [ "$FAIL" -ne 0 ]; then
  echo "!! $FAIL buoc that bai -- bang duoi day KHONG day du" | tee -a $LOG
fi
log "XONG ($FAIL buoc that bai)"
$PY score_runs.py --data $DATA --split test \
   v2_rcnn_3c_all v2_fast_3c_all v2_scratch_3c_all v2_scratch_3c_a \
   v2_ft_3c_all_person v2_ft_3c_all_veh \
   v2_yolo_v8m_3c_640 v2_yolo_v8m_3c_960 v2_yolo_3c_960_best 2>&1 | tee -a $LOG
$PY error_analysis.py --runs 'v2_*3c*' --split test 2>&1 | tee -a $LOG
exit $FAIL
