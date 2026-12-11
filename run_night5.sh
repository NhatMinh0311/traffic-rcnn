#!/usr/bin/env bash
# Dem 11/12, han 06:00. Du lieu moi: hust-traffic-cnt1 v2 (1175 anh).
#
# CAU HOI CHINH: 290 anh train/val moi cua nhom duoc gan theo quy uoc NGUOC
# (hop xe bao ca nguoi lai, h/w 1.52-1.63; cac video khac 0.66-0.93). Khong
# chuyen B -> A duoc. Vay tron vao thi co hai khong?
#
# Phep do co kiem soat: hai nhanh du lieu, TEST GIONG NHAU TUNG ANH (320 anh,
# thuan quy uoc A), khac biet duy nhat la 290 anh quy uoc B trong train/val:
#   _a    train 480 / val  85    (bicycle train:  73 hop)
#   _all  train 700 / val 155    (bicycle train: 688 hop)
#
# Moi tham so khac giu Y NGUYEN nhu lo augment 09/12 (--aug, lr 1e-3, cung so
# iter) de khong lan bien. So iter BANG NHAU giua hai nhanh: nhanh _all co nhieu
# anh hon nen it luot/anh hon -- day la "ngan sach iteration bang nhau", khong
# phai "da hoi tu". Phai ghi dung nhu vay khi bao cao.
set -u
cd "/home/minh/Documents/Study/Học sâu và ứng dụng/Project/rcnn-soict"
PY=~/miniconda3/envs/course/bin/python
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=night5.log
FAIL=0
# Ngan sach tinh theo GIO KE TU LUC CHAY, khong phai moc gio tuyet doi.
# Ban dau toi viet "today 05:50"; lo bi tat luc 01:57 vi het RAM, chay lai luc
# 11:19 thi room() se tu choi CA 7 run con lai ma khong bao gi ro rang. Moc gio
# tuyet doi trong script chay lai duoc la mot cai bay.
BUDGET_H=${BUDGET_H:-4}
DEADLINE=$(( $(date +%s) + BUDGET_H * 3600 ))
echo "ngan sach ${BUDGET_H}h -> dung nhan run moi sau $(date -d "@$DEADLINE" '+%H:%M')"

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
d=json.loads(f.read_text()).get('eval_test')
sys.exit(0 if isinstance(d,dict) and d.get('mAP') is not None else 1)"; }
# Dung truoc han thay vi bi cat giua run: run bi cat khong co results.json nen
# lan sau have() se chay lai tu dau, mat ca 30 phut.
room() { if [ "$(date +%s)" -gt "$((DEADLINE - $1))" ]; then
           echo "-- bo qua (khong con $1 s truoc han): $2" | tee -a $LOG; return 1
         fi; }

run() {   # run <ten> <data> <out> <ckpt|-> <iters> <lr-step>
  local name=$1 data=$2 out=$3 ck=$4 it=$5 ls=$6
  have "$out" && { echo "-- da co, bo qua: $name" | tee -a $LOG; return 0; }
  room 2400 "$name" || return 0
  mkdir -p "$out"
  [ "$ck" = "-" ] || [ -e "$out/model.pt" ] || ln "runs/$ck/model.pt" "$out/model.pt"
  step "$name -> train" \
    $PY faster_rcnn.py --data "$data" --out "$out" --arch vgg16 --stride 8 \
        --resume --iters "$it" --lr 1e-3 --lr-step "$ls" --save-every 1000 \
        --aug --eval-split val \
  && step "$name -> test" \
    $PY faster_rcnn.py --data "$data" --out "$out" --arch vgg16 --stride 8 \
        --stage eval --eval-split test
}

# ---- P1: cau hoi quy uoc, tinh chinh tu checkpoint SoICT (cau hinh tot nhat) ----
run "ft person ALL" dv2_person_all runs/v2_ft_person_all p_faster_s8_all        46000 44500
run "ft person A"   dv2_person_a   runs/v2_ft_person_a   p_faster_s8_all        46000 44500
run "ft veh ALL"    dv2_veh_all    runs/v2_ft_veh_all    fasterrcnn_vgg16_s8_all 46000 44500
run "ft veh A"      dv2_veh_a      runs/v2_ft_veh_a      fasterrcnn_vgg16_s8_all 46000 44500

# ---- P2: tu dau (Minh yeu cau ro) ----
run "scratch person ALL" dv2_person_all runs/v2_scratch_person_all - 6000 4500
run "scratch veh ALL"    dv2_veh_all    runs/v2_scratch_veh_all    - 6000 4500

# ---- P3: cau hoi 3 lop cua Minh. Tu dau vi dau phan lop doi kich thuoc nen
#          khong --resume tu checkpoint 1 lop / 4 lop duoc.
#          Day la cho cau hoi quy uoc QUAN TRONG NHAT: bicycle train 73 hop
#          (nhanh _a) so 688 hop (nhanh _all) -- toan bo nhan bicycle moi nam
#          trong 3 video quy uoc B.
run "scratch 3 lop ALL" dv2_3c_all runs/v2_scratch_3c_all - 6000 4500
run "scratch 3 lop A"   dv2_3c_a   runs/v2_scratch_3c_a   - 6000 4500

# ---------------- bang tong ket ----------------
[ "$FAIL" -ne 0 ] && echo "!! $FAIL buoc that bai -- bang duoi KHONG day du" | tee -a $LOG
log "XONG ($FAIL buoc that bai)"

for d in dv2_person_all dv2_veh_all dv2_3c_all; do
  $PY error_analysis.py --data $d --split test --runs 'v2_*' 2>&1 \
    | grep -vE '^\(bo qua' | tee -a $LOG
done

# Cham lai TRUNG 120 anh test cu, tu dets da luu -- khong ton GPU. Day la cach
# duy nhat so truc tiep voi moi so truoc 11/12 (truoc do test chi co 120 anh).
$PY - <<'PYEOF' 2>&1 | tee -a $LOG
import glob, json, os
import numpy as np
import common

old = set(json.loads(open("data_hust_person_ft/splits.json").read())["test"])
print(f"\n=== Cham lai tren dung 120 anh test CU (so truc tiep voi so da co) ===")
print(f"{'run':<26}{'#anh':>5}{'mAP@.5':>9}{'mAP@.75':>9}   test 320 anh: "
      f"{'mAP@.5':>8}{'mAP@.75':>9}")
for f in sorted(glob.glob("runs/v2_*/results.json")):
    run = os.path.basename(os.path.dirname(f))
    res = json.loads(open(f).read())
    cfg, ev = res.get("config", {}), res.get("eval_test")
    if not isinstance(ev, dict):
        continue
    data = cfg.get("data")
    anns, splits = common.load_data(data)
    npz = os.path.join("runs", run, "dets_test.npz")
    if not os.path.exists(npz):
        continue
    dets = {}
    with np.load(npz) as z:
        for key in z.files:
            k, n = key.rsplit("|", 1)
            dets.setdefault(k, [None] * 3)[int(n)] = z[key]
    dets = {k: tuple(v) for k, v in dets.items() if k in old}
    ids = sorted(dets)
    gts = {i: (np.asarray(anns[i]["boxes"], np.float64).reshape(-1, 4),
               np.asarray(anns[i]["labels"])) for i in ids}
    m50, _ = common.eval_detections(dets, gts, 0.5, ignores=common.ignores_of(anns, gts))
    m75, _ = common.eval_detections(dets, gts, 0.75, ignores=common.ignores_of(anns, gts))
    print(f"{run:<26}{len(dets):5d}{m50:9.4f}{m75:9.4f}"
          f"{'':>17}{ev.get('mAP', 0):8.4f}"
          f"{(ev.get('mAP75') if ev.get('mAP75') is not None else float('nan')):9.4f}")
PYEOF
exit $FAIL
