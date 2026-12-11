# Model card — Faster R-CNN 3 lớp (và YOLOv8m zero-shot)

Viết để ghép vào pipeline đếm của [`traffic-yolo`](https://github.com/allking1/traffic-yolo).
Trả lời đúng bảy mục teammate yêu cầu, theo thứ tự đó. Mọi số đều đo được, không
suy đoán; chỗ nào chưa đo thì ghi rõ là chưa đo.

---

## 0. ĐỌC TRƯỚC: thứ tự lớp của hai repo ĐẢO NHAU

Đây là lỗi im lặng, không có exception nào được ném ra.

| nguồn | id 0 | id 1 | id 2 | id 3 |
|---|---|---|---|---|
| **model trong repo này** | `person` | **`motorbike`** | **`bicycle`** | — |
| `traffic-yolo` (configs của nhóm) | `person` | **`bicycle`** | **`motorbike`** | — |
| COCO / ultralytics `yolov8m.pt` | `person` | `bicycle` | *(car)* | `motorcycle` |
| export Roboflow COCO `hust-traffic-cnt1` | *(lớp cha, 0 hộp)* | `bicycle` | `motorbike` | `person` |

Bốn nguồn, bốn thứ tự khác nhau. Cắm model của repo này vào pipeline rồi ghép
theo **chỉ số** thì mọi xe máy thành xe đạp và ngược lại, mà metric vẫn chạy
bình thường.

**Luôn ghép theo TÊN LỚP.** `predict.py` trong repo này chỉ xuất tên, không xuất
số, chính vì lý do đó.

Lưu ý thêm về "`id 0` của Faster R-CNN là nền": **đúng ở bên trong đầu phân
loại, sai ở đầu ra.** `det.cls_score` có `NC+1` = 4 nơ-ron và cột 0 là nền,
nhưng `faster_rcnn.detect()` đã bỏ cột đó (`prob[:, c+1]`) rồi mới trả về. Nhãn
nó trả ra là **0-based trên danh sách tên lớp**, nên `0` nghĩa là `person` chứ
không phải nền.

---

## 1. Framework, phiên bản, kiến trúc chính xác

**Không phải `fasterrcnn_resnet50_fpn_v2`, cũng không phải bất kỳ model có sẵn
nào của torchvision.** Đây là Faster R-CNN **tự viết** (`faster_rcnn.py` +
`models.py`), vì mục 2.2.1 của BTL phải so R-CNN với Fast R-CNN với Faster
R-CNN — dùng model đóng gói sẵn thì ba kiến trúc đó không còn khác nhau ở chỗ
cần so.

| | |
|---|---|
| Python | 3.12.12 |
| torch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 (chỉ lấy **trọng số backbone** ImageNet) |
| numpy | 2.4.3 |
| opencv | 5.0.0 |
| ultralytics | 8.4.192 — **chỉ dùng cho dòng YOLOv8 zero-shot** (`traffic-yolo` ghim 8.4.220) |
| GPU đã chạy | RTX 3050 Laptop 4 GB |

Kiến trúc Faster R-CNN:

| | |
|---|---|
| backbone | `torchvision.models.vgg16(VGG16_Weights.IMAGENET1K_V1).features`, **bỏ 2 maxpool cuối** → stride **8**, 512 kênh. **Không có FPN.** |
| RPN | conv 3×3 512 → 2 nhánh 1×1; **21 anchor/vị trí** = 7 scale `[12, 20, 32, 52, 84, 136, 220]` × 3 tỷ lệ `[0.5, 1.0, 2.0]` |
| RoI head | RoIPool **7×7** → fc 25088→4096→4096 (lấy từ `vgg16.classifier`) → `cls_score` (NC+1) + `bbox_pred` (4·(NC+1)) |
| batch | **1 ảnh/iteration**, đúng như bài báo |
| test-time | pre-NMS 6000 → post-NMS 300 proposal; NMS **từng lớp** ngưỡng **0.3** |

Scale anchor nhỏ (12 px) và stride 8 thay vì 16 là để bắt vật thể nhỏ ở cảnh
cổng; đây là thay đổi có đo, xem `FINDINGS.md`.

Dòng YOLO: `yolov8m.pt` **trọng số COCO, KHÔNG fine-tune**. Nó trả lời "model có
sẵn dùng ngay được đến đâu", không phải "YOLO mạnh đến đâu". `traffic-yolo` thì
fine-tune YOLOv8s/YOLO26s — hai chế độ khác nhau, đừng xếp cạnh nhau như cùng
một thí nghiệm.

---

## 2. Danh sách lớp theo đúng id model trả ra

```python
CLASSES = ["person", "motorbike", "bicycle"]   # nhãn trả ra = chỉ số trong list này
# 0 -> person      1 -> motorbike      2 -> bicycle
```

Đọc từ `dv2_3c_all/splits.json["classes"]` lúc chạy (`common.load_data`), nên
**thứ tự nằm trong dataset chứ không hardcode trong code**. Nếu teammate huấn
luyện lại với `splits.json` khác thì thứ tự đổi theo — kiểm tra bằng:

```bash
python -c "import json; print(json.load(open('dv2_3c_all/splits.json'))['classes'])"
```

`predict.py` bắt buộc truyền `--classes person,motorbike,bicycle` để không có
thứ tự ngầm nào.

`car` và `large_vehicle`: **export không có một hộp nào**, dù guide của nhóm khai
5 lớp. Nghĩa là mọi ô tô trong ảnh hiện là **nền không nhãn** — model này sẽ
không bao giờ báo ô tô, và nếu có báo thì đó là FP theo đúng cách tính.

---

## 3. Cỡ ảnh lúc train

Tham số: `--short 600 --max-size 1000`. Nhưng ảnh của nhóm là **1920×1080**, nên

```
scale = min(600/1080, 1000/1920) = min(0.5556, 0.5208) = 0.5208
-> ảnh vào mạng là 1000 x 562
```

**`max_size` ép, không phải `short`.** Cạnh ngắn thực tế là **562 px, không phải
600**. Đây là chỗ đã làm hỏng một đợt đo của tôi: mọi giá trị `--short` khác
nhau đều bị `max_size` ép về cùng một kích thước, làm multi-scale vô hiệu.
`faster_rcnn.py` giờ co `max_size` theo tỷ lệ khi augment multi-scale.

Lúc augment, scale cạnh ngắn `480 / 576 / 672 / 800` với `max_size` co theo cùng
tỷ lệ. **Suy diễn dùng đúng 600/1000 như lúc train** (`predict.py` đọc lại từ
`results.json` của chính run đó).

YOLOv8m: `imgsz=960`. Đã đo cả 640 — kém hơn rõ (mAP@0.5 0.4949 vs 0.6562), vì
vật thể ở cảnh này nhỏ.

---

## 4. Ngưỡng conf chọn trên val

**Đừng dùng chung một số giữa các kiến trúc** — thang điểm khác nhau hẳn, đo
được bên dưới. Và **đừng dùng `score_thr=0.001`** trong `results.json`: đó là
ngưỡng để *đo* mAP (giữ tới 200 hộp/ảnh), không phải ngưỡng để *dùng*.

Chọn trên val (155 ảnh), IoU 0.5, bằng `pick_conf.py`:

| model | lớp | conf F1-max | P | R | F1 | conf cân bằng ĐẾM |
|---|---|---|---|---|---|---|
| **Faster R-CNN** `v2_ft_3c_all_veh` | person | **0.225** | 0.847 | 0.762 | 0.802 | 0.002 |
| | motorbike | **0.300** | 0.783 | 0.626 | 0.696 | 0.150 |
| | bicycle | **0.125** | 0.754 | 0.274 | 0.402 | 0.050 |
| **YOLOv8m @960** NMS 0.5 | person | **0.022** | 0.767 | 0.709 | 0.737 | 0.018 |
| | motorbike | **0.050** | 0.669 | 0.576 | 0.619 | 0.034 |
| | bicycle | **0.275** | 0.628 | 0.484 | 0.547 | 0.150 |

Chênh **~10 lần** ở lớp `person` giữa hai kiến trúc (0.225 vs 0.022). Đúng như
teammate cảnh báo về `0.467` của exp06.

Hai cột ngưỡng khác nhau vì hai mục đích khác nhau:

- **F1-max** — khi cần hộp đúng để ghép/track. Dùng cái này với ByteTrack.
- **cân bằng đếm** — nơi `|số hộp dự đoán − số hộp GT|` nhỏ nhất. Thấp hơn, vì
  thiếu và thừa bù trừ nhau. Chỉ dùng khi chỉ cần con số tổng, **không** dùng
  cho tracking: nó cho vào nhiều hộp rác, ByteTrack sẽ sinh track giả.

**Hai cảnh báo về chính bảng này:**

1. Lưới ngưỡng ban đầu của tôi bắt đầu từ 0.05 và trả về đúng 0.050 cho YOLO
   person — **đó là biên của lưới, không phải cực trị**. Kéo lưới xuống 0.002
   mới ra 0.022 với F1 cao hơn (0.737 vs 0.716). Nếu teammate tự chọn ngưỡng,
   kiểm tra giá trị trả về có đang dính biên lưới hay không.
2. **Val bị rò rỉ nhẹ**: video `v5` có mặt ở **cả train (50 ảnh) và val (25
   ảnh)** — 16% của val. Ngưỡng chọn trên val vì thế lạc quan một chút. Tập
   **test thì sạch**: v6/v9/v12/v13/v14 không xuất hiện ở train hay val.

---

## 5. Dữ liệu train/val và số test

Bộ `dv2_3c_all`, dựng từ export `hust-traffic-cnt1.v2i.coco.zip` (1175 ảnh,
1920×1080) bằng `prep_hust_v2.py`:

| split | ảnh | person | motorbike | bicycle | video |
|---|---|---|---|---|---|
| train | 700 | 20 526 | 8 501 | 688 | v1·37 v2·37 v3·109 v4·117 v5·50 v7·65 v8·65 v11·90 v15·130 |
| val | 155 | 7 085 | 2 286 | 157 | v5·25 v10·60 v16·70 |
| **test** | **320** | 9 330 | 3 717 | 110 | v6·50 v9·70 v12·100 v13·30 v14·70 |

Chia **theo video**, không theo frame. Test không chung video nào với train.
`v5` nằm ở cả train và val — xem mục 4.

Số này trùng khít `gate_v2` của `traffic-yolo` (700/155/320), và `dv2_3c_a`
(480/85/120) trùng `gate_v1` kể cả số hộp từng lớp. Cùng một dữ liệu.

Hai bộ phụ dùng để tiền huấn luyện, **không** phải dữ liệu của nhóm:
SoICT-24 (4 lớp xe) và CrowdHuman (person). Checkpoint tinh chỉnh bắt đầu từ đó.

---

## 6. Quy ước nhãn người lái

Đo bằng `check_labels.py`, **không đọc từ guide** — vì guide và dữ liệu thực
không khớp nhau.

Export v2 **trộn hai quy ước, chia theo video**, nhận ra bằng trung vị h/w của
hộp xe:

| quy ước | video | h/w hộp xe | ảnh |
|---|---|---|---|
| **A** — hộp bao **chỉ chiếc xe**, người lái có box `person` riêng (kiểu COCO) | v1–v10, v12, v13, v14 | 0.66–0.93 | 885 |
| **B** — hộp bao **cả người lái** | **v11, v15, v16** | **1.52–1.63** | 290 |

**Tập test thuần quy ước A** (`prep_hust_v2.py` có assert cứng chặn chuyện này).
Quy ước A là cái `traffic-yolo/docs` ghi, nên **nhóm "người trên xe" chạy được**:
40.3% hộp `person` nằm hơn 30% bên trong một hộp xe.

**Phải dùng IoA, không dùng IoU**, để ghép người lái với xe: hộp người nhỏ hơn
hẳn hộp xe nên IoU luôn thấp dù người nằm trọn trong xe. Công thức trong
`check_labels.py`:

```python
def ioa(a, b):   # phần diện tích của a nằm trong b
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / (((a[2] - a[0]) * (a[3] - a[1])) + 1e-9)
```

**Nhưng 290 ảnh của v11/v15/v16 theo quy ước B.** Model huấn luyện trên
`dv2_3c_all` **đã thấy cả hai quy ước**. Hệ quả cụ thể: với frame giống v11/v15/
v16, nó có thể trả hộp `motorbike` bao cả người lái — và nhóm "người trên xe" ở
những frame đó sẽ ra 0, đúng như teammate dự đoán. Chưa đo được tần suất.

Bản `dv2_3c_a` (480 ảnh, **chỉ quy ước A**) tránh được chuyện đó, nhưng chỉ có
73 hộp `bicycle` train nên lớp `bicycle` coi như không hoạt động (AP 0.0243 so
với 0.2784). **Phải chọn một trong hai**, không có bản nào vừa thuần quy ước vừa
có đủ xe đạp. Nhóm nên gán lại v11/v15/v16 theo quy ước A.

Guide `labeling_guide.md` bản 2026-12-07 trên máy tôi ghi **ngược lại** ("người
ngồi trên xe KHÔNG có box person riêng"). `traffic-yolo/docs` thì ghi kiểu COCO.
Dữ liệu thực nghiêng về COCO (13/16 video). Nếu guide đó còn hiệu lực thì phải
sửa, vì 13 video đã gán theo kiểu khác.

---

## 7. Kết quả đã chấm

Test 320 ảnh (`dv2_3c_all`), AP từng lớp, IoU 0.5 / 0.75. Dựng lại bằng
`score_runs.py` từ `results/<run>/dets_test.npz`, không cần GPU.

| | person | motorbike | bicycle | mAP@.5 | mAP@.75 |
|---|---|---|---|---|---|
| **YOLOv8m @960 zero-shot, NMS 0.5** | **0.8235** | 0.7427 | **0.4777** | **0.6813** | 0.5047 |
| YOLOv8m @960 zero-shot, NMS 0.7 | 0.7850 | 0.7116 | 0.4720 | 0.6562 | **0.5186** |
| Faster R-CNN tinh chỉnh từ SoICT | 0.7580 | **0.7732** | 0.2246 | 0.5853 | 0.2194 |
| Faster R-CNN tinh chỉnh từ CrowdHuman | 0.7660 | 0.7521 | 0.1756 | 0.5646 | 0.2108 |
| Faster R-CNN từ đầu (ImageNet) | 0.6903 | 0.7191 | 0.2784 | 0.5626 | 0.1869 |
| YOLOv8m @640 zero-shot, NMS 0.7 | 0.7064 | 0.5620 | 0.2162 | 0.4949 | 0.3271 |
| Fast R-CNN từ đầu | 0.3074 | 0.4246 | 0.0469 | 0.2596 | 0.0282 |
| R-CNN AlexNet từ đầu | 0.0807 | 0.1420 | 0.0940 | 0.1056 | 0.0260 |

**Không so trực tiếp được với `EXPERIMENTS.md` của `traffic-yolo`:** bên đó báo
**mAP50-95**, bên này là **mAP@0.5 và mAP@0.75** rời nhau. Và dòng YOLO ở đây là
**zero-shot**, bên đó là **fine-tune**.

**Luôn kèm AP từng lớp, đừng chỉ đưa mAP.** mAP bình quân đều theo lớp nên 110
hộp `bicycle` có cùng trọng số với 9330 hộp `person`. Ví dụ cụ thể: bản tinh
chỉnh từ CrowdHuman hơn bản từ đầu **+0.076 person** và **+0.033 motorbike** mà
mAP chỉ hơn **+0.0020** — vì bicycle −0.103. Đọc mAP một mình sẽ kết luận ngược.

**Sàn nhiễu đo được: 0.002–0.008 mAP.** Hai run giống hệt nhau, khác duy nhất
lần tung ngẫu nhiên, lệch nhau cỡ đó. Mọi hiệu ứng nhỏ hơn là không đo được.
Dùng con số này trước khi tin bất kỳ cải thiện nào trong bảng.

**Chưa đo:** sai số **đếm qua vạch** — thước đo thật của đề tài. Mọi số ở trên
là mAP phát hiện trên ảnh rời, không phải độ chính xác đếm trên video.

---

## Lấy trọng số ở đâu

`model.pt` **không nằm trong repo**: 1,1 GB mỗi file, tổng `runs/` là 43 GB.
Repo chỉ chứa `results.json` (cấu hình + lịch sử loss + AP) và `dets_*.npz` (hộp
dự đoán) của các run 3 lớp — đủ để chấm lại mọi con số mà không cần GPU:

```bash
python score_runs.py --data dv2_3c_all --split test \
  v2_ft_3c_all_veh v2_ft_3c_all_person v2_scratch_3c_all v2_yolo_3c_960_best
```

Cần checkpoint để chạy thật thì nhắn Minh — gửi qua Drive như `traffic-yolo`
đang làm. Hai file đáng lấy:

| run | dùng khi | mAP@.5 |
|---|---|---|
| `v2_ft_3c_all_veh` | tốt nhất trong các bản tự train | 0.5853 |
| `v2_scratch_3c_all` | khi cần `bicycle` tốt nhất phía Faster R-CNN | 0.5626 |

Chạy:

```bash
python predict.py --ckpt runs/v2_ft_3c_all_veh/model.pt \
  --classes person,motorbike,bicycle \
  --conf person=0.225,motorbike=0.300,bicycle=0.125 \
  --images frame.jpg --json ra.json --draw vis/
```

## Khuyến nghị

Cho module đếm: **YOLOv8m @960 zero-shot**, NMS 0.5, ngưỡng conf ở mục 4. Nó
thắng cả ba lớp, và thắng đậm nhất ở `bicycle` — 688 hộp xe đạp của nhóm cho AP
0.2784, còn trọng số COCO chưa từng thấy một hộp nào của nhóm thì cho 0.4720.
Với lớp hiếm, dữ liệu tiền huấn luyện ăn hẳn dữ liệu trong miền.

Dù vậy `traffic-yolo` fine-tune YOLOv8s trên đúng dữ liệu này và đạt mAP50 0.782
trên `gate_v1` — cao hơn mọi số ở đây. Nếu chỉ chọn một model để chạy thật thì
lấy bản fine-tune của bên đó; bảng trong repo này là để **so kiến trúc**, không
phải để chọn model.
