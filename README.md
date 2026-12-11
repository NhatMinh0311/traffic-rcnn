# traffic-rcnn

Benchmark **R-CNN / Fast R-CNN / Faster R-CNN / YOLOv8 zero-shot** cho bài đếm
người và xe ở cổng Trần Đại Nghĩa. Mục **2.2.1 "Thử nghiệm mô hình có sẵn"** của
BTL IT4653 Học sâu và ứng dụng, HUST.

Repo song song với [`allking1/traffic-yolo`](https://github.com/allking1/traffic-yolo)
(pipeline detect + ByteTrack + đếm của nhóm). Cùng dữ liệu `hust-traffic-cnt1`,
khác mục đích: **bên đó chọn và chạy một model; bên này so các kiến trúc với
nhau.**

---

## ⚠️ Đọc trước khi cắm model này vào pipeline

| nguồn | id 0 | id 1 | id 2 |
|---|---|---|---|
| **repo này** | `person` | **`motorbike`** | **`bicycle`** |
| `traffic-yolo` | `person` | **`bicycle`** | **`motorbike`** |

`bicycle` và `motorbike` **đảo nhau**. Ghép theo chỉ số thì xe máy bị đếm thành
xe đạp, và **không có lỗi nào được báo**. Ghép theo **tên lớp**.

Chi tiết cả bốn thứ tự id đang tồn tại trong dự án (còn có COCO và export
Roboflow, mỗi cái một kiểu): [**MODEL_CARD.md**](MODEL_CARD.md).

---

## Tài liệu

| file | nội dung |
|---|---|
| [**MODEL_CARD.md**](MODEL_CARD.md) | **đọc cái này trước.** Framework, phiên bản, kiến trúc, id lớp, cỡ ảnh, ngưỡng conf chọn trên val, dữ liệu, quy ước nhãn người lái, kết quả |
| [FINDINGS.md](FINDINGS.md) | phân tích đầy đủ — vì sao mỗi con số ra như thế, giả thuyết nào bị bác bỏ |
| [LOG.md](LOG.md) | sổ theo thời gian: từng đợt chạy, lỗi đã sửa, việc chưa làm |
| `results/` | `results.json` của 77 run + `dets_*.npz` của các run 3 lớp |

## Kết quả, test 320 ảnh (`dv2_3c_all`)

| | person | motorbike | bicycle | mAP@.5 | mAP@.75 |
|---|---|---|---|---|---|
| **YOLOv8m @960 zero-shot, NMS 0.5** | **0.8235** | 0.7427 | **0.4777** | **0.6813** | 0.5047 |
| YOLOv8m @960 zero-shot, NMS 0.7 | 0.7850 | 0.7116 | 0.4720 | 0.6562 | **0.5186** |
| Faster R-CNN tinh chỉnh từ SoICT | 0.7580 | **0.7732** | 0.2246 | 0.5853 | 0.2194 |
| Faster R-CNN tinh chỉnh từ CrowdHuman | 0.7660 | 0.7521 | 0.1756 | 0.5646 | 0.2108 |
| Faster R-CNN từ đầu (ImageNet) | 0.6903 | 0.7191 | **0.2784** | 0.5626 | 0.1869 |
| YOLOv8m @640 zero-shot, NMS 0.7 | 0.7064 | 0.5620 | 0.2162 | 0.4949 | 0.3271 |
| Fast R-CNN từ đầu | 0.3074 | 0.4246 | 0.0469 | 0.2596 | 0.0282 |
| R-CNN AlexNet từ đầu | 0.0807 | 0.1420 | 0.0940 | 0.1056 | 0.0260 |

Ba điều phải nói kèm bảng này, nếu không nó bị đọc sai:

1. **Sàn nhiễu 0.002–0.008 mAP.** Hai run giống hệt nhau, khác duy nhất lần tung
   ngẫu nhiên, lệch nhau cỡ đó. Hiệu ứng nhỏ hơn là không đo được.
2. **Luôn kèm AP từng lớp.** mAP bình quân đều theo lớp nên 110 hộp `bicycle` có
   cùng trọng số với 9330 hộp `person`. Bản tinh chỉnh từ CrowdHuman hơn bản từ
   đầu +0.076 person và +0.033 motorbike mà mAP chỉ hơn +0.0020.
3. **Không so với `EXPERIMENTS.md` của `traffic-yolo`:** bên đó mAP50-95, bên này
   mAP@0.5 và @0.75 rời nhau; bên đó fine-tune, dòng YOLO bên này zero-shot.

Và **chưa ai đo sai số đếm qua vạch** — thước đo thật của đề tài. Mọi số trên là
mAP phát hiện trên ảnh rời.

## Chạy

Trọng số **không** nằm trong repo (1,1 GB/file, `runs/` tổng 43 GB). Nhưng mọi
con số trong bảng dựng lại được từ `results/`, **không cần GPU**:

```bash
python score_runs.py --data dv2_3c_all --split test \
  v2_ft_3c_all_veh v2_ft_3c_all_person v2_scratch_3c_all v2_yolo_3c_960_best
```

Suy diễn trên ảnh bất kỳ (cần checkpoint — nhắn Minh lấy qua Drive):

```bash
python predict.py --ckpt runs/v2_ft_3c_all_veh/model.pt \
  --classes person,motorbike,bicycle \
  --conf person=0.225,motorbike=0.300,bicycle=0.125 \
  --images frame.jpg --json ra.json --draw vis/
```

Kiểm tra một export Roboflow mới **trước khi dùng** — script này phát hiện ra
v11/v15/v16 gán nhãn theo quy ước khác 13 video còn lại:

```bash
python check_labels.py hust-traffic-cnt1.v3i.coco.zip
```

Chọn ngưỡng conf trên val cho một checkpoint:

```bash
python pick_conf.py --data dv2_3c_all v2_ft_3c_all_veh
```

## Script

| | |
|---|---|
| `faster_rcnn.py` `fast_rcnn.py` `rcnn.py` | ba kiến trúc, **tự viết** (không dùng `torchvision.models.detection`) |
| `models.py` `common.py` | backbone/head dùng chung; mAP, NMS, vùng ignore |
| `yolo_eval.py` | YOLOv8 zero-shot, chấm bằng **đúng** `common.eval_detections` như các dòng khác |
| `predict.py` | suy diễn tối thiểu: ảnh → hộp + **tên lớp** |
| `score_runs.py` | AP từng lớp ở cả hai ngưỡng IoU, tính lại từ `dets_*.npz` |
| `pick_conf.py` | chọn ngưỡng conf vận hành trên val, từng lớp |
| `error_analysis.py` | phân rã lỗi TP/Loc/Dup/Cls/BG theo Hoiem 2012 |
| `check_labels.py` | kiểm tra một export Roboflow: lớp, h/w, quy ước người lái |
| `prep_hust_v2.py` | dựng 6 bộ dữ liệu từ export v2, tách theo quy ước nhãn |
| `gen_proposals.py` `selective_search.py` | vùng đề xuất cho R-CNN và Fast R-CNN |
| `seed_ckpt.py` | đổi số lớp ở đầu ra của checkpoint để tinh chỉnh chéo bộ |
| `run_*.sh` | các lô đã chạy, giữ nguyên để truy lại tham số |

## Môi trường

```bash
conda create -n course python=3.12 && conda activate course
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Không commit

`*.pt`, `runs/`, thư mục dataset (`data*/`, `dv2_*/`), ảnh và video. Video quay
sinh viên trong trường — giữ ngoài repo, giống `traffic-yolo`.
