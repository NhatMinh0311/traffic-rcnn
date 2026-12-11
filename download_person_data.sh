#!/bin/bash
# Tai du lieu NGUOI cho phan 2.2.1. Chay BAN NGAY khi mang con tot.
#
# Tat ca link deu ho tro Accept-Ranges: bytes -> ngat giua duong thi chay lai
# script nay, wget -c tiep tu cho do, khong tai lai tu dau.
#
# CrowdHuman: 5.2 GB (bo qua 8.1 GB khong dung den -- xem ghi chu duoi)
# MOT20:      5.0 GB
# Tong:      10.2 GB  (dia con 101 GB)
#
# Giay phep: CrowdHuman CC-BY-NC-4.0 (nghien cuu/giao duc phi thuong mai,
# KHONG duoc phan phoi lai anh). MOT20 CC-BY-NC-SA 3.0. BTL dung duoc ca hai.

set -u
cd "$(dirname "$0")" || exit 1
mkdir -p dataset_person
cd dataset_person || exit 1

W="wget -c --tries=0 --timeout=30 --waitretry=10 --progress=dot:giga"

HF=https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main

echo "=== CrowdHuman: nhan truoc (nho, de kiem tra ngay) ==="
$W "$HF/annotation_train.odgt"
$W "$HF/annotation_val.odgt"

echo "=== CrowdHuman: anh (5.1 GB) ==="
# train01 (~5000 anh) du cho 1200 anh train ta dung
# -> KHONG tai train02 (2.88 GB) va train03 (2.15 GB)
$W "$HF/CrowdHuman_train01.zip"
# val (4370 anh) -> cat lam val 300 + test 500, roi rac nhau
$W "$HF/CrowdHuman_val.zip"
# KHONG tai CrowdHuman_test.zip (3.04 GB): nhan test khong cong khai

echo "=== MOT20 (5.0 GB) ==="
$W https://motchallenge.net/data/MOT20.zip
$W https://motchallenge.net/data/MOT20Labels.zip

echo
echo "=== Da tai ==="
ls -la
echo
echo "Kiem tra zip khong hong (doc toan bo, mat vai phut):"
for z in *.zip; do printf "%-28s " "$z"; unzip -tqq "$z" >/dev/null 2>&1 && echo OK || echo "HONG -> xoa roi chay lai script"; done
