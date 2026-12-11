#!/usr/bin/env bash
# Ca bon huong, theo thu tu bat buoc. Giu lai TOAN BO checkpoint.
#
# P1 PHAI di dau: moi so ben bo nguoi hien bi nen boi nms_thr=0.3 (tran recall
# 72.2% tren CrowdHuman) va YOLO lai duoc cham o 0.7. Neu tinh chinh truoc roi
# so voi moc cu thi lai ra mot ket luan lan bien nua.
#
# Tinh chinh (P3) chay bang --resume: checkpoint luu `it`=40000 va code co
# `if start_it >= args.iters: stage=eval`, nen phai dat --iters 46000 de chay
# THEM 6000 iter, voi --lr-step 44500 (lr_step la so iter tuyet doi).
# 6000 iter / 480 anh = 12.5 luot/anh -- vung an toan theo do dac tren SoICT
# (1200 anh x 16.7 luot da bao hoa, x33 luot thi khop qua).
set -u
cd "/home/minh/Documents/Study/Học sâu và ứng dụng/Project/rcnn-soict"
PY=~/miniconda3/envs/course/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=all_hust.log
FAIL=0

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
# bo qua neu da co ket qua
have() { $PY -c "
import json,sys
from pathlib import Path
f=Path('$1')/'results.json'
if not f.exists(): sys.exit(1)
d=json.loads(f.read_text()).get('$2')
sys.exit(0 if isinstance(d,dict) and d.get('mAP') is not None else 1)"; }

# ---------------- P1: quet NMS (~1 gio) ----------------
step "P1 quet nguong NMS tren val, chon, roi cham test" $PY nms_sweep.py

# ---------------- P2: Selective Search cho bo cua nhom (~30 phut CPU) ----------------
# Can cho R-CNN va Fast R-CNN o P5/P6. Hai thu muc _ft dung CUNG anh nen sinh
# mot lan roi hardlink sang.
for sp in train val test; do
  if [ ! -f "data_hust_person_ft/proposals_${sp}.npz" ]; then
    step "P2 Selective Search $sp" \
      $PY gen_proposals.py --data data_hust_person_ft --split $sp
  fi
done
for sp in train val test; do
  for f in proposals_${sp}.npz proposals_${sp}_meta.json; do
    if [ -f "data_hust_person_ft/$f" ] && [ ! -f "data_hust_veh_ft/$f" ]; then
      ln "data_hust_person_ft/$f" "data_hust_veh_ft/$f" && echo "  hardlink $f -> veh_ft"
    fi
  done
done

# ---------------- P3: tinh chinh tu checkpoint (~50 phut) ----------------
ft() {  # ft <checkpoint-goc> <run-moi>
  mkdir -p "runs/$2"
  [ -e "runs/$2/model.pt" ] || ln "runs/$1/model.pt" "runs/$2/model.pt"
}
ft p_faster_s8_all          hust_ft_person
ft fasterrcnn_vgg16_s8_all  hust_ft_veh

if ! have runs/hust_ft_person eval_test; then
  step "P3 tinh chinh Faster R-CNN tu CrowdHuman -> person cua nhom" \
    $PY faster_rcnn.py --data data_hust_person_ft --out runs/hust_ft_person \
        --arch vgg16 --stride 8 --resume --iters 46000 --lr 1e-4 --lr-step 44500 \
        --save-every 1000 --eval-split val \
  && step "P3 tinh chinh person -> test" \
    $PY faster_rcnn.py --data data_hust_person_ft --out runs/hust_ft_person \
        --arch vgg16 --stride 8 --stage eval --eval-split test
fi

if ! have runs/hust_ft_veh eval_test; then
  step "P3 tinh chinh Faster R-CNN tu SoICT -> motorbike cua nhom" \
    $PY faster_rcnn.py --data data_hust_veh_ft --out runs/hust_ft_veh \
        --arch vgg16 --stride 8 --resume --iters 46000 --lr 1e-4 --lr-step 44500 \
        --save-every 1000 --eval-split val \
  && step "P3 tinh chinh veh -> test" \
    $PY faster_rcnn.py --data data_hust_veh_ft --out runs/hust_ft_veh \
        --arch vgg16 --stride 8 --stage eval --eval-split test
fi

# ---------------- P4: Faster R-CNN tu dau (~50 phut) ----------------
# Cung 6000 iter nhu P3 => chenh lech CHI do khoi tao, khong do ngan sach.
for cfg in "person data_hust_person_ft" "veh data_hust_veh_ft"; do
  set -- $cfg
  if ! have runs/hust_scratch_faster_$1 eval_test; then
    step "P4 Faster R-CNN tu dau -> $1" \
      $PY faster_rcnn.py --data $2 --out runs/hust_scratch_faster_$1 \
          --arch vgg16 --stride 8 --iters 6000 --lr 1e-3 --lr-step 4500 \
          --save-every 1000 --resume --eval-split val \
    && step "P4 tu dau $1 -> test" \
      $PY faster_rcnn.py --data $2 --out runs/hust_scratch_faster_$1 \
          --arch vgg16 --stride 8 --stage eval --eval-split test
  fi
done

# ---------------- P5: Fast R-CNN tu dau (~50 phut) ----------------
for cfg in "person data_hust_person_ft" "veh data_hust_veh_ft"; do
  set -- $cfg
  if ! have runs/hust_scratch_fast_$1 eval_test; then
    step "P5 Fast R-CNN tu dau -> $1" \
      $PY fast_rcnn.py --data $2 --out runs/hust_scratch_fast_$1 \
          --arch vgg16 --iters 6000 --lr-step 4500 --short 600 --max-size 1000 \
          --resume --eval-split val \
    && step "P5 Fast R-CNN $1 -> test" \
      $PY fast_rcnn.py --data $2 --out runs/hust_scratch_fast_$1 \
          --arch vgg16 --short 600 --max-size 1000 --stage eval --eval-split test
  fi
done

# ---------------- P6: R-CNN AlexNet tu dau (~90 phut) ----------------
# AlexNet chu khong VGG16: VGG16 mat 52 s/anh, rieng cham test da 1.7 gio, va
# ket luan (R-CNN sup tren canh dong) khong phu thuoc backbone.
for cfg in "person data_hust_person_ft" "veh data_hust_veh_ft"; do
  set -- $cfg
  if ! have runs/hust_scratch_rcnn_$1 eval_test; then
    step "P6 R-CNN AlexNet tu dau -> $1" \
      $PY rcnn.py --data $2 --out runs/hust_scratch_rcnn_$1 \
          --arch alexnet --eval-split val \
    && step "P6 R-CNN $1 -> test" \
      $PY rcnn.py --data $2 --out runs/hust_scratch_rcnn_$1 \
          --arch alexnet --stage eval --eval-split test
  fi
done

# ---------------- P7: bang ----------------
if [ "$FAIL" -ne 0 ]; then
  echo "!! $FAIL buoc that bai -- bang duoi day KHONG day du" | tee -a $LOG
fi
log "XONG ($FAIL buoc that bai)"
for d in data_hust_person_ft data_hust_veh_ft data_person data; do
  $PY summary.py $d 2>&1 | tee -a $LOG
done
exit $FAIL
