#!/usr/bin/env bash
# O 2x2: {tu checkpoint, tu dau} x {khong augment, co augment}.
# Bon run khong-augment DA CO (hust_ft_lr1e3_*, hust_scratch_faster_*), lo nay
# chay bon run co-augment voi MOI THAM SO KHAC GIU Y NGUYEN, nen chenh lech chi
# do augment. Khong lap lai loi lan bien lr cua dem 08/12.
#
# Augment: multi-scale 480/576/672/800 (max_size gian theo, giu ti le 0.6 cua
# cau hinh goc), photometric hsv 0.015/0.7/0.4, translate 0.1, flip 0.5 -- dung
# loai ultralytics dung cho YOLOv8. Khong mosaic, khong rotation.
#
# Gia thuyet dang kiem: YOLO hon ta +0.191 mAP@0.75 o person. Bao nhieu phan la
# do augment chu khong do kien truc?
set -u
cd "/home/minh/Documents/Study/Học sâu và ứng dụng/Project/rcnn-soict"
PY=~/miniconda3/envs/course/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=aug.log
FAIL=0

$PY -c "
import sys, torch
if not torch.cuda.is_available(): sys.exit('!! CUDA khong dung duoc')
torch.randn(64,64,device='cuda').sum().item(); print('  GPU ok:', torch.cuda.get_device_name(0))
" || exit 1

log()  { echo "" | tee -a $LOG; echo "===== $(date '+%F %H:%M:%S')  $*" | tee -a $LOG; }
step() { local d=$1; shift; log "$d"
         if ! "$@" >>$LOG 2>&1; then
           FAIL=$((FAIL+1)); echo "!! THAT BAI: $d" | tee -a $LOG; return 1
         fi; }
have() { $PY -c "
import json,sys
from pathlib import Path
f=Path('$1')/'results.json'
if not f.exists(): sys.exit(1)
d=json.loads(f.read_text()).get('$2')
sys.exit(0 if isinstance(d,dict) and d.get('mAP') is not None else 1)"; }

# ---------- tu checkpoint + augment ----------
for cfg in "person data_hust_person_ft p_faster_s8_all" \
           "veh    data_hust_veh_ft    fasterrcnn_vgg16_s8_all"; do
  set -- $cfg
  out=runs/hust_ft_aug_$1
  mkdir -p $out
  [ -e $out/model.pt ] || ln runs/$3/model.pt $out/model.pt
  if ! have $out eval_test; then
    step "tinh chinh + AUGMENT -> $1" \
      $PY faster_rcnn.py --data $2 --out $out --arch vgg16 --stride 8 --resume \
          --iters 46000 --lr 1e-3 --lr-step 44500 --save-every 1000 \
          --aug --eval-split val \
    && step "tinh chinh + augment $1 -> test" \
      $PY faster_rcnn.py --data $2 --out $out --arch vgg16 --stride 8 \
          --stage eval --eval-split test
  fi
done

# ---------- tu dau + augment ----------
for cfg in "person data_hust_person_ft" "veh data_hust_veh_ft"; do
  set -- $cfg
  out=runs/hust_scratch_aug_$1
  if ! have $out eval_test; then
    step "tu dau + AUGMENT -> $1" \
      $PY faster_rcnn.py --data $2 --out $out --arch vgg16 --stride 8 \
          --iters 6000 --lr 1e-3 --lr-step 4500 --save-every 1000 --resume \
          --aug --eval-split val \
    && step "tu dau + augment $1 -> test" \
      $PY faster_rcnn.py --data $2 --out $out --arch vgg16 --stride 8 \
          --stage eval --eval-split test
  fi
done

# ---------- bang, CO ca mAP@0.75 ----------
if [ "$FAIL" -ne 0 ]; then
  echo "!! $FAIL buoc that bai -- bang duoi day KHONG day du" | tee -a $LOG
fi
log "XONG ($FAIL buoc that bai)"
for d in data_hust_person_ft data_hust_veh_ft; do
  $PY error_analysis.py --data $d --split test 2>&1 | grep -vE '^\(bo qua' | tee -a $LOG
done
$PY - <<'PYEOF' 2>&1 | tee -a $LOG
import json, glob, os
print("\n=== O 2x2 augment, test 120 anh (mAP@0.5 / mAP@0.75) ===")
rows = {}
for f in glob.glob('runs/hust_*/results.json'):
    r = os.path.basename(os.path.dirname(f))
    d = json.load(open(f))
    e = d.get('eval_test')
    if not isinstance(e, dict): continue
    rows[r] = (e.get('mAP'), e.get('mAP75'), d.get('config', {}).get('aug'))
for cls in ('person', 'veh'):
    print(f"\n-- {cls}")
    print(f"{'run':<28}{'aug':>5}{'mAP@0.5':>10}{'mAP@0.75':>10}")
    for r in sorted(rows):
        if not r.endswith(cls): continue
        m50, m75, aug = rows[r]
        print(f"{r:<28}{str(aug):>5}"
              f"{(m50 if m50 else 0):>10.4f}"
              f"{(m75 if m75 is not None else float('nan')):>10.4f}")
PYEOF
exit $FAIL
