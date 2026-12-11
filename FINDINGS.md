# R-CNN và Fast R-CNN trên SoICT-24 (phần 2.2.1 BTL IT4653)

Cài đặt lại hai mô hình phát hiện vật thể kinh điển **từ đầu** trên dữ liệu
giao thông Việt Nam, rồi so sánh chúng về độ chính xác và tốc độ.

Không dùng `torchvision.models.detection` (ở đó chỉ có Faster R-CNN) — R-CNN và
Fast R-CNN được dựng lại bằng tay, kể cả Selective Search, vì cả hai mô hình này
**không tự sinh vùng đề xuất**: đó mới là điểm Faster R-CNN khắc phục bằng RPN.

## Dữ liệu

| | |
|---|---|
| Nguồn | `tđn-vehicle-cnt/dataset/soict-24.zip`, chỉ thư mục `train_20241023/daytime/` |
| Ảnh | 6 892 ảnh 1280×720, 99 030 box, 4 lớp `motorbike / car / bus / truck` |
| Phân bố lớp | motorbike 65 586 (66%), car 17 547, bus 4 029, truck 11 868 |
| Chia tập | **theo camera** để không rò rỉ: train `cam_01,02,04,06,09` · val `cam_10` · test `cam_07` |

Ba lỗi của bộ dữ liệu đã xử lý trong `prep_data.py`:

1. Ảnh `cam_10_00500.jpg` có nhãn tên `cam_10_000500.txt` (thừa một số 0) → ghép
   ảnh–nhãn bằng *số thứ tự frame* thay vì tên file, nên cả 6 892 ảnh đều có nhãn.
2. 32 dòng nhãn trùng lặp y nguyên → loại.
3. **Ảnh đêm (cam 03, 05, 08) bị loại hoàn toàn.** Roboflow đã tăng cường chúng
   bằng cách *xoay nội dung bên trong box*, tạo hai bản sao cùng tâm nhưng lệch
   w/h 3–4%. R-CNN sống bằng crop, nên crop có viền xoay sẽ làm nhiễu phép đo.

Vật thể **rất nhỏ**: cạnh ngắn trung vị 39 px trên ảnh 1280×720; riêng xe máy là
31 px, 36% box có cạnh ngắn dưới 32 px. Đây là nguồn khó chính của cả hai mô hình.

## Bước 1 — Selective Search (`selective_search.py`)

Cài lại theo Uijlings et al., IJCV 2013:

1. Phân vùng ban đầu bằng Felzenszwalb–Huttenlocher (`scikit-image`).
2. Đặc trưng mỗi vùng: histogram màu 25 bin/kênh, histogram texture (đạo hàm
   Gauss 8 hướng × 10 bin/kênh), diện tích, bbox.
3. Gộp tham lam cặp vùng lân cận giống nhau nhất theo
   `s = s_màu + s_texture + s_size + s_fill`; mỗi vùng sinh ra là một proposal.
4. Đa chiến lược ("fast mode" của bài báo): 2 không gian màu (HSV, Lab) × 2 giá
   trị k (50, 100) × 2 tổ hợp độ đo = 8 lượt, rồi hợp và khử trùng.

`cv2.ximgproc` (bản Selective Search của OpenCV) **không có** trong môi trường
này, nên bản cài lại bằng numpy là bắt buộc. Muốn bản C++ nhanh hơn thì cài
`opencv-contrib-python`.

Các lựa chọn đã **đo** chứ không đoán (xem phần Kết quả):

| Lựa chọn | Kết luận |
|---|---|
| Độ phân giải phân vùng | cạnh ngắn **480** px. Full-res không tăng recall mà chậm 3× |
| Số proposal | **giữ tất cả ~12 000/ảnh**. Mọi cách rút xuống 2 000 đều mất recall nặng |
| Xếp hạng bằng "consensus" (nhiều chiến lược cùng tìm ra) | *kém hơn ngẫu nhiên* — box nhiều chiến lược đồng thuận là vùng lớn (trời, mặt đường), xe máy nhỏ chỉ 1 chiến lược thấy |
| Lấy mẫu phân tầng theo kích cỡ | chỉ hơn ngẫu nhiên ~1–4 điểm, không đáng |

## Bước 2 — R-CNN (`rcnn.py`)

Bốn giai đoạn **rời rạc** đúng như bài báo 2014:

| GĐ | Việc | Chi tiết |
|---|---|---|
| 1 | Tinh chỉnh CNN bằng softmax | crop warp 227² (AlexNet) / 224² (VGG-16) + 16 px ngữ cảnh; fg: IoU ≥ 0.5; batch 128 = 32 fg + 96 bg |
| 2 | Trích đặc trưng fc7 | mỗi proposal **một lượt forward CNN riêng** |
| 3 | SVM tuyến tính 1-vs-rest | positive = **chỉ GT box**, negative = IoU < 0.3, kèm hard negative mining |
| 4 | Hồi quy bbox bằng ridge | riêng từng lớp, trên proposal IoU ≥ 0.6, λ = 1000 |

Hai chỗ lệch có chủ ý so với bài báo, đều vì ràng buộc phần cứng:

* **Lấy mẫu theo ảnh** khi tinh chỉnh (8 ảnh × 16 crop thay vì 128 crop rải khắp
  tập). Đọc 128 ảnh 1280×720 mỗi batch làm GPU chờ I/O ~5 lần; tỉ lệ 25%
  foreground vẫn giữ nguyên.
* **Hồi quy bbox dùng fc7 (4096-d)** thay vì pool5 (9216-d với AlexNet, 25088-d
  với VGG-16) cho nhẹ bộ nhớ.

## Bước 3 — Fast R-CNN (`fast_rcnn.py`)

Dùng **chung hệt** bộ proposal với R-CNN, nên so sánh là công bằng. Ba thay đổi:

1. **Một lượt conv cho cả ảnh** + RoI pooling trên feature map dùng chung. Bỏ
   maxpool cuối của backbone để stride còn 16 (thủ thuật của bài báo).
2. **Huấn luyện một lần** bằng mất mát đa nhiệm `L = L_cls + λ·[u≥1]·L_loc`
   (smooth L1) → không còn SVM và ridge rời rạc.
3. **Lấy mẫu theo ảnh** N=2 ảnh × R=64 RoI: các RoI cùng ảnh chia nhau một
   feature map nên backward rẻ hơn ~64 lần.
4. Có sẵn **SVD cắt ngắn** cho fc6/fc7 (`--svd-rank`) như mục 3.1 bài báo.

## Chạy

```bash
PY=~/miniconda3/envs/course/bin/python
$PY prep_data.py                                   # giải nén + làm sạch nhãn
OMP_NUM_THREADS=1 $PY gen_proposals.py --split val   --n 300  --workers 10
OMP_NUM_THREADS=1 $PY gen_proposals.py --split test  --n 500  --workers 10
OMP_NUM_THREADS=1 $PY gen_proposals.py --split train --n 1200 --workers 10

$PY rcnn.py      --arch alexnet                    # R-CNN  (4 giai đoạn)
$PY fast_rcnn.py --arch vgg16                      # Fast R-CNN (1 giai đoạn)
$PY faster_rcnn.py --arch vgg16                    # Faster R-CNN (RPN, không cần SS)
$PY faster_rcnn.py --arch vgg16 --stride 8 --iters 12000 --out runs/fasterrcnn_vgg16_s8
$PY benchmark.py                                   # bảng so sánh
$PY error_analysis.py                              # phân loại lỗi FP
$PY visualize.py --run runs/rcnn_alexnet --split val
```

## Đo đạc trên RTX 3050 Laptop (4 GB)

| | |
|---|---|
| AlexNet, crop 227², fp16 | 5 317 crop/s |
| VGG-16, crop 224², fp16 | 201 crop/s |
| VGG-16 conv5, ảnh 600×1000 | 42 ms |
| → R-CNN + AlexNet, 12k proposal | ≈ 2 s/ảnh |
| → R-CNN + VGG-16, 12k proposal | **≈ 52 s/ảnh** (Girshick báo cáo 47 s/ảnh trên K40) |
| → Fast R-CNN + VGG-16 | ≈ 0.1–0.5 s/ảnh, VRAM đỉnh 2.8 GB |

Chi phí Selective Search (~28 s CPU/ảnh, 2.5 s thực với 10 worker) **nằm ngoài**
các số trên và áp cho *cả hai* mô hình — bảng benchmark hạch toán riêng cột đó,
vì nếu bỏ qua thì con số tăng tốc của Fast R-CNN sẽ bị thổi phồng.

## Bước 4 — Faster R-CNN (`faster_rcnn.py`)

Dùng lại **nguyên xi** backbone, RoI pooling và đầu phân loại + hồi quy của
`models.FastRCNN`. Khác biệt duy nhất trong bảng so sánh là **nguồn proposal**:

| | Fast R-CNN | Faster R-CNN |
|---|---|---|
| Nguồn proposal | Selective Search | Region Proposal Network |
| Chi phí proposal | ~28 s CPU/ảnh | dùng chung feature map, gần như miễn phí |
| Có học được không | **không** | **có** — huấn luyện cùng mạng |
| Proposal/ảnh khi test | ~11 800 | 300 |

RPN: conv 3×3 (512 kênh) dùng chung → hai nhánh 1×1, một cho objectness (k kênh,
sigmoid + BCE) và một cho delta box (4k kênh). Huấn luyện xấp xỉ gộp chung
(*approximate joint training*): một mất mát 4 thành phần
`L = L_rpn_cls + L_rpn_reg + L_roi_cls + L_roi_reg`, gradient không truyền qua NMS.

### Thiết kế anchor: hai chỗ phải lệch khỏi bài báo

Cả hai đều do **vật thể quá nhỏ** (xe máy trung vị 31 px) so với stride 16, và cả
hai đều quyết định bằng số đo trên 300 ảnh val chứ không theo mặc định:

**1. Kích cỡ anchor.** Anchor gốc của bài báo vô dụng hoàn toàn ở đây:

| Cấu hình anchor | #anchor | recall@0.5 | recall@0.7 |
|---|---|---|---|
| Bài báo: (128, 256, 512) × (0.5, 1, 2) | 45 570 | **0.060** | 0.026 |
| (32, 64, 128, 256) × (0.5, 1, 2) | 26 040 | 0.840 | 0.240 |
| **(12, 20, 32, 52, 84, 136, 220) × (0.5, 1, 2)** | 45 570 | **0.898** | 0.295 |
| cùng anchor, stride 8 | 183 750 | **0.996** | 0.565 |

Con số 0.898 ở stride 16 gần **đúng bằng** recall của Selective Search (0.902) —
nên so sánh ở cùng stride là phép so sánh sạch "RPN vs SS": cùng trần trên,
khác nhau 100× về chi phí. Còn stride 8 đạt 0.996, tức RPN *vượt* được giới hạn
mà Selective Search không bao giờ với tới.

**2. Ngưỡng gán anchor dương: 0.5 thay vì 0.7.** Số anchor dương mỗi ảnh
(bài báo lấy mẫu 256 anchor, tối đa 128 dương):

| stride | ngưỡng dương | anchor dương/ảnh | tỉ lệ dương:âm |
|---|---|---|---|
| 16 | 0.7 (bài báo) | 14.6 | 1:17 |
| 16 | **0.5** | **94.0** | **1:2** |
| 8 | 0.7 | 31.6 | 1:7 |
| 8 | 0.5 | 126.0 | 1:1 |

Ở ngưỡng 0.7 thì toàn bộ anchor dương đến từ quy tắc (b) của bài báo ("anchor có
IoU cao nhất với mỗi GT cũng là dương"), tỉ lệ 1:17 sẽ đẩy RPN về phía học
"không có gì cả". Quy tắc (b) vì vậy là **bắt buộc** ở đây, không phải tuỳ chọn.

### Một lợi thế kéo theo

Faster R-CNN không cần proposal ngoài nên dùng được **cả 5 392 ảnh** train
(`--all-train`), trong khi R-CNN/Fast R-CNN bị giới hạn ở 1 200 ảnh vì Selective
Search tốn 90 phút CPU cho 2 000 ảnh. Để so sánh công bằng, mặc định vẫn train
trên đúng 1 200 ảnh đó.

## Kết quả

val = 300 ảnh `cam_10`, 8 761 hộp (motorbike 6 858 / car 1 303 / truck 497 /
bus 103). Cả 6 cấu hình train trên **cùng** 1 200 ảnh, cùng seed.

| Mô hình | Backbone | mAP@0.5 | motorbike | car | bus | truck | t/ảnh (mạng) | t/ảnh (+SS) | proposal/ảnh | recall@0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN, stride 8 | vgg16 | **0.6584** | 0.7740 | 0.8565 | 0.3447 | 0.6583 | 0.069s | 0.07s | 298 | 0.976 |
| Faster R-CNN, stride 16 | vgg16 | **0.6580** | 0.6856 | 0.8314 | 0.4924 | 0.6226 | 0.058s | 0.06s | 300 | 0.966 |
| R-CNN | alexnet | 0.4893 | 0.4220 | 0.7105 | 0.4269 | 0.3977 | 4.588s | 7.07s | 11 647 | 0.902 |
| R-CNN † | vgg16 | 0.4714 | 0.3315 | 0.6460 | 0.6291 | 0.2789 | 37.629s | 40.11s | 11 590 | 0.902 |
| Fast R-CNN | vgg16 | 0.4178 | 0.3569 | 0.6647 | 0.3711 | 0.2787 | 0.329s | 2.81s | 11 647 | 0.902 |
| Fast R-CNN | alexnet | 0.3529 | 0.2930 | 0.4823 | 0.3760 | 0.2602 | 0.128s | 2.61s | 11 647 | 0.902 |

† chỉ đánh giá được trên 60 ảnh: 37.6 s/ảnh × 300 ảnh = 3.1 giờ chỉ để đo. Các
số của dòng này nhiễu hơn hẳn 5 dòng còn lại.

Hai điều cần nói rõ, vì chúng **ngược với bài báo**:

1. R-CNN + AlexNet (0.4893) **thắng** Fast R-CNN + VGG-16 (0.4178).
2. Ablation stride 8 **không** làm tăng mAP (0.6584 vs 0.6580).

### Trên test (500 ảnh `cam_07`, 4 967 hộp)

| Mô hình | Backbone | mAP@0.5 | motorbike | car | bus | truck | #ảnh |
|---|---|---|---|---|---|---|---|
| Faster R-CNN, stride 8 | vgg16 | **0.7962** | 0.8130 | 0.7525 | 0.7758 | 0.8435 | 500 |
| Faster R-CNN, stride 16, 5 392 ảnh train | vgg16 | 0.7671 | 0.7329 | 0.7588 | 0.7341 | 0.8425 | 500 |
| Faster R-CNN, stride 16 | vgg16 | 0.7553 | 0.7348 | 0.7299 | 0.7416 | 0.8148 | 500 |
| R-CNN † | vgg16 | 0.6139 | 0.6389 | 0.5760 | 0.6468 | 0.5939 | **100** |
| R-CNN | alexnet | 0.6089 | 0.6327 | 0.6309 | 0.5528 | 0.6192 | 500 |
| Fast R-CNN | vgg16 | 0.5042 | 0.3903 | 0.5839 | 0.6669 | 0.3759 | 500 |
| Fast R-CNN | alexnet | 0.4989 | 0.3919 | 0.5124 | 0.5302 | 0.5611 | 500 |

Thứ tự ba họ mô hình giống hệt val, nên kết luận chính không phụ thuộc split.
Mọi mô hình đều cao hơn trên test: `cam_07` có 9.9 hộp/ảnh so với 29.2 của
`cam_10` — thưa hơn gấp ba. **Đừng đọc chênh lệch test − val như tiến bộ.**

### ⚠️ Hai ô mAP chấm trên hai tập ảnh khác nhau thì không so được

Dòng † chỉ đánh giá 100/500 ảnh (38.7 s/ảnh × 500 = 5.4 giờ chỉ để đo một ô).
Đọc bảng trên theo cột mAP sẽ thấy R-CNN vgg16 (0.6139) *thắng* R-CNN alexnet
(0.6089). Chấm lại cả hai trên đúng 100 ảnh đó thì **ngược lại**:

| R-CNN | val (cùng 60 ảnh) | test (cùng 100 ảnh) |
|---|---|---|
| alexnet | **0.4748** | **0.6214** |
| vgg16 | 0.4714 | 0.6139 |

Cả hai khoảng cách chỉ ~0.005 nên thực chất là **hoà**, nhưng hướng nhất quán ở
cả hai split, còn cách so thô cho ra dấu *ngược*. Nguyên nhân: 100 ảnh đầu (sắp
theo tên) dễ hơn trung bình — recall@0.5 của Selective Search trên tiền tố đó là
0.9638 so với 0.9330 trên cả 500 ảnh.

Lệnh tạo bảng đã chấm lại: `benchmark.py` (mục "So sánh trên cùng tập ảnh") và
`error_analysis.py --split test --same-imgs`.

**Đổi backbone không giúp R-CNN** (hoà), trong khi nó giúp Fast R-CNN rõ rệt
(val 0.3529 → 0.4178). Khớp với kết luận ở hai mục dưới: điểm nghẽn của R-CNN là
chất lượng proposal và cơ chế mẫu âm khó, không phải sức biểu diễn của backbone —
nên cấp thêm tham số cho backbone không mua được gì. Fast R-CNN thì đọc vật thể
qua feature map, nên chất lượng feature map ảnh hưởng trực tiếp.

Một chỗ VGG-16 *có* hơn: mAP@**0.75** cao hơn ở cả hai split, vẫn chấm trên cùng
tập ảnh (val 0.1448 so với 0.1168; test 0.2264 so với 0.2018). Nó khoanh khung
chặt hơn khi đã bắt đúng, chỉ là bắt được ít hơn.

### Phân tích lỗi (`error_analysis.py`)

Lấy K = 8 761 dự đoán điểm cao nhất trên toàn split (K = số hộp GT, tức mọi mô
hình được cấp cùng một "ngân sách" dự đoán) rồi phân loại từng cái theo Hoiem
2012: **Loc** = IoU ∈ [0.1, 0.5) với GT đúng lớp (dính vật nhưng khung lệch),
**Dup** = trùng một GT đã khớp, **Cls** = khớp GT nhưng sai lớp, **BG** = nền.

| Mô hình | #det/ảnh | mAP@0.5 | mAP@0.75 | IoU của TP | TP | Loc | Dup | Cls | BG |
|---|---|---|---|---|---|---|---|---|---|
| R-CNN alexnet | 94 | 0.4893 | 0.1021 | 0.700 | 49.2% | 27.2% | 0.2% | 0.9% | 22.6% |
| R-CNN vgg16 | 85 | 0.4714 | 0.1448 | 0.695 | 44.8% | 32.1% | 0.3% | 2.6% | 20.2% |
| Fast alexnet | 199 | 0.3529 | 0.0667 | 0.675 | 40.4% | 29.3% | 0.1% | 2.2% | 28.1% |
| Fast vgg16 | 123 | 0.4178 | 0.0895 | 0.681 | 47.5% | 24.6% | 0.1% | 1.2% | 26.5% |
| Faster vgg16 s16 | 151 | 0.6580 | 0.1976 | 0.700 | 70.3% | 15.6% | 0.1% | 2.1% | 11.9% |
| Faster vgg16 s8 | 121 | 0.6584 | **0.2319** | **0.734** | **75.8%** | **6.8%** | 0.0% | 3.8% | 13.5% |

Cột **Cls** ≤ 3.8% ở mọi mô hình: phân loại 4 lớp xe không phải chỗ khó. Toàn bộ
chênh lệch mAP nằm ở **Loc** và **BG** — tức ở chất lượng vùng đề xuất và ở khả
năng loại nền, không phải ở sức mạnh của backbone.

### Tại sao Faster R-CNN hơn cả hai: recall@0.7, không phải recall@0.5

Cả bốn dòng đo trên **cùng 100 ảnh đầu** của val (RPN chỉ được đo trên 100 ảnh
vì `faster_rcnn.py` gọi `rpn_recall(net, ids_ev[:100], ...)`; recall của
Selective Search vì vậy cũng được tính lại trên đúng tiền tố đó thay vì trên cả
300 ảnh — xem phần ⚠️ bên dưới về việc tại sao không được so chéo tập ảnh).

| Nguồn proposal | proposal/ảnh | recall@0.5 | recall@0.7 |
|---|---|---|---|
| Selective Search | 11 574 | 0.9020 | **0.4375** |
| RPN, stride 16 | 300 | 0.9659 | **0.8049** |
| RPN, stride 8 | 281 | 0.9755 | **0.8252** |
| RPN, stride 16, 5 392 ảnh train | 300 | 0.9765 | **0.8273** |

Ở ngưỡng 0.5 khoảng cách nhỏ (+0.06…+0.07) — nếu chỉ nhìn cột đó thì kết luận sẽ
là RPN *xấp xỉ* Selective Search với số proposal ít hơn 39 lần, một thắng lợi về
tốc độ chứ không về chất lượng. Ở ngưỡng 0.7 thì Selective Search sụp xuống 0.44
còn RPN giữ 0.80–0.83, tức **gần gấp đôi**: Selective Search *có* chạm vào vật
thể, nhưng khung bám rất lỏng. Đó
chính là cột Loc 25–32% của R-CNN/Fast R-CNN, và là lý do mAP@0.75 của chúng chỉ
còn 0.07–0.14. Hồi quy khung không cứu được, vì nó được huấn luyện để tinh chỉnh
chứ không để dịch chuyển lớn.

RPN không gặp vấn đề này vì proposal của nó **đã là đầu ra của một bộ hồi quy
khung** học trên chính dữ liệu này; proposal của Selective Search chỉ là biên
của các vùng đồng nhất màu/texture, không biết gì về xe cộ.

Thêm một tác động số học: 11 647 proposal/ảnh so với 300 nghĩa là Fast R-CNN
phải *bác bỏ* nhiều hơn 39 lần số ứng viên. Với cùng một tỉ lệ dương tính giả
trên mỗi proposal thì số FP tuyệt đối cũng gấp 39 lần — thấy rõ ở cột BG
(26–28% so với 12–14%).

### Tại sao R-CNN thắng Fast R-CNN

Hai mô hình **ăn đúng cùng một bộ proposal** nên khác biệt phải nằm ở cách xử lý
chúng. Cột BG trả lời: 22.6% (R-CNN AlexNet) so với 28.1% (Fast AlexNet).

- **Khai thác mẫu âm khó.** R-CNN có hẳn giai đoạn 3 chuyên việc này: SVM được
  huấn luyện trên 16 547 mẫu dương và **441 376 mẫu âm khó** đã sàng qua nhiều
  vòng hard negative mining. Fast R-CNN mỗi iteration chỉ lấy 48 RoI nền *ngẫu
  nhiên* trong số ~11 600 proposal nền của một ảnh — gần như toàn bộ là mẫu dễ.
  Hàm mất mát đa nhiệm nhanh hơn nhiều, nhưng đổi lại nó từ bỏ cơ chế duy nhất
  mà R-CNN dùng để học ranh giới nền/vật.
- **Độ phân giải của vật nhỏ.** R-CNN warp mỗi crop lên 227² nên một xe máy
  57 px (cạnh trung bình trong val) được nhìn ở độ phân giải đầy đủ. Fast R-CNN
  đọc nó từ feature map stride 16, tức ~3.6 ô. AP motorbike: 0.4220 (R-CNN
  AlexNet) so với 0.2930 (Fast AlexNet).

Đây không phải lỗi cài đặt mà là hệ quả của ngân sách: ở 1 200 ảnh / 12 000
iteration, Fast R-CNN chưa đi hết không gian mẫu âm mà R-CNN sàng vét cạn bằng
tay. Bài báo huấn luyện trên VOC07 trainval (5 011 ảnh) với 40 000 iteration.

### Ablation stride: tại sao mAP không đổi

> ⚠️ Hai run so ở mục này **lệch ngân sách huấn luyện** (s8 chạy 12 000 iter, s16
> chạy 20 000). Xem "Ablation stride ở ngân sách bằng nhau" ở cuối file cho bản
> so công bằng — kết luận không đổi, nhưng con số thì đổi.

mAP@0.5 đứng yên (0.6584 vs 0.6580) nhưng thành phần thay đổi hẳn:

| | motorbike | car | truck | bus |
|---|---|---|---|---|
| #hộp trong val | 6 858 | 1 303 | 497 | **103** |
| stride 16 → 8 | +0.088 | +0.025 | +0.036 | **−0.148** |

Ba lớp có đủ mẫu đều tăng; chỉ bus giảm, mà bus có 103 hộp nên AP của nó dao
động theo vài chục dự đoán. mAP là trung bình **không trọng số** trên 4 lớp nên
nhiễu của bus một mình triệt tiêu mức tăng của 8 658 hộp còn lại.

Các thước đo không bị hiệu ứng đó đều xác nhận stride 8 tốt hơn thật:
mAP@0.75 0.1976 → **0.2319**, IoU trung bình của TP 0.700 → **0.734**, Loc
15.6% → **6.8%**, recall@0.7 của RPN 0.805 → **0.825** (vượt hẳn trần 0.438 mà
Selective Search không bao giờ với tới). Giá phải trả: feature map 4 lần lớn
hơn, 231 ms/iter so với 201, VRAM 3.6/4.0 GB.

Kết luận: với dữ liệu giao thông dày đặc vật nhỏ, **stride của feature map là
tham số đáng chỉnh**, và mAP@0.5 trên tập có lớp mất cân bằng nặng là thước đo
quá thô để thấy điều đó.

## Mở rộng: CrowdHuman (`data_person`)

Mục đích: kiểm xem các kết luận trên có phụ thuộc dataset hay không, và kiểm trực
tiếp giả thuyết "độ phân giải" ở mục [Tại sao R-CNN thắng Fast R-CNN](#tại-sao-r-cnn-thắng-fast-r-cnn).

Chuẩn hoá bằng `prep_crowdhuman.py` về đúng schema của `data/`: train 1 200 / val
300 / test 500 ảnh; 23 056 / 6 581 / 11 236 hộp GT; 5 545 / 2 055 / 3 539 **vùng
ignore**. Vùng ignore là điểm khác về bản chất so với SoICT và được xử lý ở cả
chấm điểm (`common.eval_detections(..., ignores=)`) lẫn huấn luyện.

### Trần trên mới: Selective Search sụp trên đám đông

| | proposal/ảnh | recall@0.5 | recall@0.7 |
|---|---|---|---|
| SoICT val | 11 647 | 0.9021 | 0.4211 |
| CrowdHuman val | 9 542 | **0.7661** | **0.2545** |

R-CNN và Fast R-CNN **không thể vượt 0.766** ở đây. Nhưng RPN cũng tụt tương
đương (0.966 → 0.802 ở stride 16), nên khoảng cách tương đối giữa hai họ gần như
không đổi: Faster/Fast = 1.575 trên xe, 1.652 trên người. Tức đám đông làm khó
**cả hai** nguồn proposal, không riêng Selective Search.

### Kết quả trên val (300 ảnh)

| Mô hình | Backbone | mAP@0.5 | mAP@0.75 | TP | Loc | BG | Ign |
|---|---|---|---|---|---|---|---|
| Faster R-CNN, stride 8 | vgg16 | **0.5114** | 0.1757 | 64.5% | 19.0% | 6.8% | 9.3% |
| Faster R-CNN, stride 16 | vgg16 | 0.4694 | 0.1301 | 56.8% | 25.8% | 7.8% | 9.4% |
| Fast R-CNN | vgg16 | 0.2841 | 0.0458 | 33.8% | 22.0% | 35.9% | 8.2% |
| Fast R-CNN, short 1000 | alexnet | 0.2513 | 0.0385 | 31.2% | 27.6% | 31.5% | 9.6% |
| Fast R-CNN, short 800 | alexnet | 0.2422 | 0.0313 | 30.6% | 27.1% | 34.0% | 8.1% |
| Fast R-CNN, short 600 | alexnet | 0.2196 | 0.0281 | 28.9% | 30.2% | 32.2% | 8.6% |
| R-CNN | vgg16 | 0.0813 | 0.0080 | 20.2% | 7.7% | 59.4% | 12.6% |
| R-CNN | alexnet | 0.0686 | 0.0031 | 18.3% | 12.4% | 64.3% | 4.9% |

Dòng R-CNN **không phải lỗi cài đặt** — xem
[Cú sụp của R-CNN](#cú-sụp-của-r-cnn-trên-dữ-liệu-đông-là-vấn-đề-kiến-trúc).
(vgg16 chấm trên 100 ảnh nên không so trực tiếp với các dòng 300 ảnh.)

Cột `Ign` = 4.6–9.6% (bộ xe toàn 0.0%): khoảng **9% dự đoán rơi vào vùng ignore**.
Không xử lý ignore thì toàn bộ số đó bị tính oan là dương tính giả, và mọi mAP ở
bảng này thấp đi một cách giả tạo.

### Thí nghiệm tỷ lệ đầu vào: giả thuyết độ phân giải được xác nhận

`rcnn.py` **không có** `--short`: nó warp mọi crop về 227²/224² từ ảnh **gốc**, nên
bất biến với tỷ lệ đầu vào. Fast R-CNN đọc vật thể qua feature map nên chịu ảnh
hưởng trực tiếp. Vậy đổi `--short` của Fast R-CNN là đo đúng biến cần đo:

| short | hệ số co trung vị | người sau co | mAP | TP | Loc |
|---|---|---|---|---|---|
| 600 | 0.81 | 51 px | 0.2196 | 28.9% | 30.2% |
| 800 | 1.07 | 68 px | 0.2422 | 30.6% | 27.1% |
| 1000 | 1.34 | 85 px | **0.2513** | 31.2% | 27.6% |

Đơn điệu tăng, +0.032 khi tăng tỷ lệ 1.67 lần, TP tăng đều và Loc giảm. **Độ phân
giải là một nguyên nhân thật**, không chỉ là cách nói.

Lưu ý một tiền đề đã bị bác: ghi chú ban đầu của tôi nói người CrowdHuman có cạnh
trung vị 101 px nên "to hơn xe máy SoICT". Đo lại trên 196 839 hộp: **68 px** ở ảnh
gốc, **51.5 px** sau co giãn mặc định — tức *nhỏ ngang* xe máy SoICT (57 px), và
3.22 ô trên feature map stride 16 so với ~3.6. Nên thí nghiệm phải chuyển sang đổi
tỷ lệ trực tiếp thay vì dựa vào "người to hơn".

### Lỗi: vùng ignore không tới được SVM

Bản sửa vùng ignore đầu tiên của tôi chỉ tới được GD1. Hai chỗ khác tính lại tập
mẫu âm trực tiếp từ `c["iou"]`, bỏ qua mặt nạ ignore:

| dòng | giai đoạn | dùng gì |
|---|---|---|
| 99 | GD1 tinh chỉnh CNN | `c["bg"]` ✓ |
| 297 | GD2 — mẫu âm huấn luyện SVM | `c["iou"]` ✗ |
| 339 | GD3 — hard negative mining | `c["iou"]` ✗ |

Nghĩa là **chính cái SVM sinh ra điểm phát hiện** được huấn luyện với người trong
đám đông làm mẫu âm. GD3 tệ hơn GD2: mining chọn đúng những proposal SVM cho điểm
cao — tức những cái *giống người nhất* — nên nó dạy SVM từ chối người trong đám
đông một cách có hệ thống, rồi nạp 114 136 mẫu như vậy vào huấn luyện lại. Hệ quả
thấy ở cột BG: **64.7%** dự đoán của R-CNN là nền, so với 22.6% trên bộ xe.

Đã sửa cả hai chỗ sang `c["bg"]` (`build_cache` được gọi với `bg_hi =
args.svm_bg_thr` nên hai tập trùng khít khi không có vùng ignore — bộ xe không đổi
một chỉ số nào). `fast_rcnn.py` và `faster_rcnn.py` đã audit: sạch.

Bài học: tôi in ra "845 171 proposal bị loại vì nằm trong vùng ignore" và coi đó
là bằng chứng bản sửa hoạt động. Con số đó chỉ mô tả tập `bg` — mà GD2 và GD3
không dùng tập đó. **Một chỉ số chỉ chứng minh được điều gì nếu nó nằm trên đúng
đường dữ liệu mà ta muốn kiểm.**

**Nhưng sửa xong thì mAP không đổi** — xem mục dưới. Lỗi là lỗi thật và phải sửa,
nhưng nó *không* phải nguyên nhân của cú sụp.

### Cú sụp của R-CNN trên dữ liệu đông là vấn đề KIẾN TRÚC

Bốn can thiệp, không cái nào cứu được:

| can thiệp | mAP | so với mốc | BG |
|---|---|---|---|
| mốc (có lỗi ignore) | 0.0683 | — | 64.7% |
| sửa lỗi ignore ở GD2 + GD3 | 0.0686 | **+0.0003** | 64.3% |
| mining rải trên 1 200 cảnh thay vì 200 | 0.0651 | −0.0032 | 65.6% |
| chấm bằng softmax (GD1) thay SVM (GD3) | 0.0504 | −0.0182 | 71.9% |
| đổi backbone sang VGG-16 (100 ảnh) | 0.0813 | — | 59.4% |

Bất biến qua mọi biến thể: **BG 59–72%**. Đối chứng: Fast R-CNN ăn **đúng cùng bộ
proposal** mà đạt 0.2196, gấp 3.2 lần.

Phép thử `--score-by softmax` là cái khoanh vùng được lỗi. Nếu lỗi nằm ở giai đoạn
SVM + hard negative mining thì bỏ SVM đi phải tốt hơn. Thực tế **kém hơn** (0.0504
so với 0.0686) — tức SVM vẫn đang *giúp*, y như trên bộ xe. Lỗi nằm trước đó, ở
**biểu diễn**.

Cơ chế, đo được: trên CrowdHuman **70.2%** proposal bị gán nhãn nền thực ra nằm
trong một hộp người thật (SoICT: 17.5%), và chúng là mảnh rất nhỏ — diện tích
trung vị **1.7%** hộp đó, 97.2% nhỏ hơn 1/4 hộp. Tức crop bàn tay, bàn chân, vạt
áo.

R-CNN warp từng proposal lên 227² và xét **độc lập**. Nhìn riêng một mảnh thân
người thì nó *thực sự* nhập nhằng: không thấy phần cơ thể xung quanh thì không
biết đó là một mảnh. Fast R-CNN lấy đặc trưng từ feature map của **cả ảnh**, vùng
cảm thụ trải rộng ra ngoài RoI, nên ngữ cảnh đó có sẵn.

Lưu ý điều này **không** sửa được bằng cách loại các mảnh đó khỏi tập mẫu âm: một
crop bàn chân *đúng là* mẫu âm hợp lệ cho bộ phát hiện người, và ngưỡng IoA không
tách được "bàn chân trong hộp người" khỏi "crop cỡ cả người" vì cả hai đều IoA ≈ 1.
Cờ `--neg-max-ioa` có trong `rcnn.py` nhưng mặc định tắt vì lý do đó.

**Hệ quả cho kết luận ở bộ xe:** mục [Tại sao R-CNN thắng Fast R-CNN](#tại-sao-r-cnn-thắng-fast-r-cnn)
đúng, nhưng chỉ trong điều kiện vật thể **ít chồng lấn**. Ở đó hard negative mining
là lợi thế của R-CNN. Ở dữ liệu đông, thiết kế xét-từng-crop-độc-lập là một **trần
cứng** mà không lượng mining nào vượt được — và đó chính là vấn đề mà RoI pooling
của Fast R-CNN giải quyết, ngoài chuyện tốc độ.

## YOLOv8 zero-shot: mô hình có sẵn dùng ngay được đến đâu

Đề bài nêu đích danh YOLOv8, nên cần một dòng cho nó. Đây là **trọng số COCO,
không tinh chỉnh** (`yolo_eval.py`), chấm bằng đúng `common.eval_detections` và
đúng danh sách ảnh như mọi dòng khác. Nó trả lời "mô hình có sẵn dùng ngay được
đến đâu", **không** phải "YOLO mạnh đến đâu" — đặt cạnh R-CNN đã tinh chỉnh là
so hai chế độ khác nhau.

Hai chỗ định nghĩa lớp lệch nhau, phải nói rõ vì nó ảnh hưởng trực tiếp tới số:
SoICT gộp máy/đạp/điện vào `motorbike` nên cả `motorcycle` **và** `bicycle` của
COCO đều ánh xạ về đó; ranh giới `truck`/`bus`/`car` của COCO cũng không trùng
SoICT.

| | val | test |
|---|---|---|
| YOLOv8n zs | 0.4687 | 0.3392 |
| YOLOv8s zs | 0.5745 | 0.4027 |
| YOLOv8m zs | 0.6085 | 0.4990 |
| *Faster R-CNN s8 (tinh chỉnh)* | *0.6584* | *0.7962* |
| YOLOv8n zs — người | 0.5169 | 0.5312 |
| YOLOv8s zs — người | 0.5318 | 0.5544 |
| YOLOv8m zs — người | 0.5520 | 0.5717 |
| *Faster R-CNN s8 — người (tinh chỉnh)* | *0.5114* | *0.5267* |

**Kết quả đáng chú ý nhất: trên dữ liệu người, YOLOv8m chưa tinh chỉnh (test
0.5717) VƯỢT Faster R-CNN đã tinh chỉnh (0.5267); trên dữ liệu xe thì kém rất
xa (0.4990 so với 0.7962).** Lý do nằm ở khoảng cách giữa COCO và từng bộ:
`person` là lớp giàu nhất của COCO, còn giao thông Việt Nam với lớp `motorbike`
gộp ba loại xe thì xa COCO. Nói cách khác, giá trị của việc tinh chỉnh không
phải một hằng số — nó tỷ lệ với khoảng cách giữa dữ liệu đích và dữ liệu tiền
huấn luyện.

Một điều cần cẩn thận khi đọc bảng này: YOLO xuất 100–170 hộp/ảnh còn Faster
R-CNN chỉ 18–20. Trên dữ liệu người, Faster R-CNN có tỷ lệ TP **cao hơn**
(0.6455 so với 0.5434) mà mAP vẫn **thấp hơn** — vì nó không đủ hộp để với tới
phần recall cao, chỗ mà AP vẫn còn cộng điểm.

### Độ phân giải: không đơn điệu, và lý do thì đo được

Fast R-CNN cho thấy tăng `--short` là cải thiện thật (0.2196 → 0.2513). Thử
lại trên YOLOv8m bằng `--imgsz 640 → 1280`:

| | mAP val | TP | Loc | Cls | BG |
|---|---|---|---|---|---|
| xe, 640 | 0.6085 | 0.5185 | 0.1857 | 0.0476 | 0.2034 |
| xe, 1280 | **0.3386** | 0.4289 | **0.1660** | **0.0915** | **0.2811** |
| người, 640 | 0.5520 | 0.5434 | 0.2466 | 0 | 0.0421 |
| người, 1280 | **0.5774** | 0.5683 | **0.2343** | 0 | 0.0406 |

Tăng độ phân giải **giúp định vị ở cả hai bộ** (Loc giảm 0.0197 và 0.0123) —
đúng như giả thuyết. Nhưng trên bộ xe nó đồng thời làm **nhầm lớp tăng gần gấp
đôi** (0.0476 → 0.0915) và **nhận nền tăng mạnh** (0.2034 → 0.2811), còn số hộp
tụt 155 → 105/ảnh; cộng lại thành −0.27. Bộ người chỉ có một lớp nên `Cls` bằng
0 về mặt cấu trúc, BG đứng yên, và phần lợi định vị hiện ra nguyên vẹn: +0.0253.

Bài học: "độ phân giải cao hơn thì tốt hơn" chỉ đúng cho **định vị**, và chỉ an
toàn khi mô hình **được huấn luyện ở độ phân giải đó**. YOLOv8 huấn luyện ở 640;
đẩy lên 1280 lúc suy luận là dùng nó ngoài thang đo nó đã học. Fast R-CNN được
tinh chỉnh lại ở từng `--short` nên mới đơn điệu.

### Chênh lệch val/test không phải "test dễ hơn"

Mọi mô hình tinh chỉnh đều được +0.08…+0.14 khi chuyển từ val (`cam_10`) sang
test (`cam_07`), nên dễ kết luận `cam_07` dễ hơn. YOLO zero-shot đi **ngược**
(−0.11), và điều đó bác bỏ cách giải thích "khó/dễ" vì nó phải áp dụng cho mọi
mô hình. Tách theo lớp mới thấy cơ chế thật:

| lớp | thể hiện val → test | Faster R-CNN | YOLOv8m zs |
|---|---|---|---|
| bus | 174 → 447 | **+0.4311** | +0.0039 |
| truck | 835 → 1913 | +0.1852 | +0.0530 |
| car | 2162 → 1654 | −0.1040 | −0.1617 |
| motorbike | 11429 → 5852 | +0.0390 | **−0.3329** |

Hai chuyện khác nhau trộn vào nhau. Thứ nhất, **val chỉ có 174 thể hiện `bus`**
nên AP bus trên val là một con số không đáng tin, và nó kéo mAP val xuống; sang
test có 447 thể hiện thì nó bật lên +0.43. Đó là hiện vật của phép đo, không
phải mô hình tốt hơn. Thứ hai, `car` thực sự khó hơn trên test với **cả hai** mô
hình. Thứ ba, motorbike trên test nhỏ hơn rõ rệt (trung vị 51 px so với 72 px
trên val) — mô hình tinh chỉnh chịu được vì nó học trên trung vị 54 px, còn
YOLO zero-shot sụp từ 0.4450 xuống 0.1121.

Nên phát biểu đúng là: **phần lớn khoảng cách val/test của các mô hình tinh
chỉnh là hiện vật của việc val quá ít thể hiện lớp hiếm**, chứ không phải
`cam_07` dễ hơn — và dấu của khoảng cách đó phụ thuộc vào mô hình.

### Thêm dữ liệu và chạy lâu hơn: một hiệu ứng dữ liệu, một câu hỏi hội tụ

> **Mục này đã viết lại HAI lần, mỗi lần sau một phép đối chứng.**
> *Bản 1* kết luận "thêm dữ liệu sửa lỗi định vị" và nói nó lặp lại bốn lần. Sai
> vì **lẫn biến**: mọi run `_all` chạy 40 000 iter còn baseline 1 200 ảnh chỉ
> chạy 20 000, nên "hiệu ứng dữ liệu" gộp cả "2× số bước gradient"; bốn lần
> "lặp lại" chỉ là một phép so lặp lại bốn lần, không phải bốn bằng chứng.
> *Bản 2* chạy đối chứng trên CrowdHuman, thấy hiệu ứng chia 50/50 và kết luận
> ngược lại: "chạy lâu hơn sửa `Loc`, dữ liệu chỉ mua recall". Cũng sai, nhưng
> theo kiểu khác — **suy rộng từ một bộ dữ liệu ra cả hai**. Đối chứng bộ xe
> (04/12) cho kết quả gần như ngược hẳn. Bản hiện tại không phát biểu một cơ chế
> chung nữa, vì đo được là không có.

Phép đối chứng: **cùng 1 200 ảnh đó nhưng chạy đúng 40 000 iter** (`lr_step
30000` như bản `_all`). Không truyền `--all-train` nên nó đọc đúng 1 200 id từ
`proposals_train_meta.json`, đã kiểm khớp từng id với `splits.json.bak1200`.

| stride 16, người | mAP50 | mAP75 | TP | Loc | BG | recall | precision |
|---|---|---|---|---|---|---|---|
| 1 200 ảnh × 20k | 0.4694 | 0.1301 | 0.5683 | 0.2577 | 0.0781 | 0.5072 | 0.5683 |
| 1 200 ảnh × 40k | 0.4825 | 0.1499 | 0.6042 | 0.2280 | 0.0707 | 0.5106 | 0.6042 |
| 4 998 ảnh × 40k | 0.4992 | 0.1712 | 0.5746 | 0.2302 | 0.0877 | 0.5329 | 0.5746 |
| **do chạy lâu hơn** | +0.0131 | +0.0197 | +0.0359 | **−0.0297** | −0.0075 | +0.0034 | **+0.0359** |
| **do thêm dữ liệu** | +0.0167 | +0.0213 | −0.0296 | **+0.0022** | **+0.0170** | **+0.0223** | −0.0296 |

| stride 8, người | mAP50 | mAP75 | TP | Loc | BG | recall | precision |
|---|---|---|---|---|---|---|---|
| 1 200 ảnh × 20k | 0.5114 | 0.1757 | 0.6455 | 0.1899 | 0.0683 | 0.5387 | 0.6455 |
| 1 200 ảnh × 40k | 0.5330 | 0.2021 | 0.6718 | 0.1627 | 0.0625 | 0.5552 | 0.6718 |
| 4 998 ảnh × 40k | 0.5537 | 0.2221 | 0.6537 | 0.1659 | 0.0800 | 0.5748 | 0.6537 |
| **do chạy lâu hơn** | +0.0216 | +0.0264 | +0.0263 | **−0.0272** | −0.0058 | +0.0165 | **+0.0263** |
| **do thêm dữ liệu** | +0.0206 | +0.0200 | −0.0181 | **+0.0032** | **+0.0175** | **+0.0196** | −0.0181 |

Hiệu ứng chia gần **50/50**, và hai nửa đó làm hai việc khác nhau:

**Chạy lâu hơn sửa lỗi ĐỊNH VỊ.** `Loc` giảm −0.0297 và −0.0272, `BG` cũng giảm
nhẹ, precision tăng, recall gần như đứng. Đây mới là thứ sửa `Loc` — không phải
dữ liệu.

**Thêm dữ liệu tăng RECALL và phải trả bằng precision.** `Loc` **không đổi**
(+0.0022, +0.0032), `BG` **tăng** (+0.0170, +0.0175), tỷ lệ TP **giảm** — nhưng
recall tăng +0.0223 và +0.0196, và mAP vẫn tăng. Nghịch lý TP-giảm-mà-mAP-tăng
tan ngay khi xem số tuyệt đối: số TP đi từ 3 360 lên 3 507 hộp (stride 16) trong
khi tổng số dự đoán tăng từ 5 561 lên 6 103. Mô hình **bắt được nhiều vật hơn**,
đồng thời đoán bừa nhiều hơn; AP vẫn cộng điểm cho phần recall mới.

Trên CrowdHuman, nói gọn: **dữ liệu mua recall, thời gian mua precision.** Cả
hai đều làm tăng mAP nên nhìn mAP một mình thì không phân biệt được — đúng cái
bẫy đã làm bản 1 của mục này sai.

#### Nhưng trên bộ xe thì ngược, và đó mới là phát hiện chính

`fasterrcnn_vgg16_s8_40k` (04/12) là đối chứng tương ứng cho bộ xe: cùng 1 200
ảnh đó, 40 000 iter, `lr_step 30000`. Nhờ nó, phép so với bản `_all` **chỉ còn
lệch đúng một biến** là số ảnh (1 200 vs 5 392) — cùng iter, cùng lr schedule,
cùng nhãn (`annotations.json` không bị ghi lại từ 29/11, đã kiểm bằng mtime).

| stride 8, xe, val | mAP50 | mAP75 | TP | Loc | Cls | det/ảnh | TP tuyệt đối |
|---|---|---|---|---|---|---|---|
| 1 200 ảnh × 20k | 0.6665 | 0.2638 | 0.7670 | 0.0710 | 0.0314 | 117.3 | 6 720 |
| 1 200 ảnh × 40k | 0.6673 | 0.2580 | 0.7584 | 0.0773 | 0.0348 | 81.7 | 6 644 |
| 5 392 ảnh × 40k | 0.6968 | 0.3078 | 0.7811 | 0.0648 | 0.0252 | 118.1 | 6 843 |
| **do chạy lâu hơn** | **+0.0008** | −0.0058 | −0.0087 | **+0.0063** | +0.0034 | −35.6 | −76 |
| **do thêm dữ liệu** | **+0.0295** | +0.0498 | +0.0227 | **−0.0124** | −0.0096 | +36.4 | +199 |

Trên test cùng chiều: chạy lâu hơn **−0.0039** mAP50, thêm dữ liệu +0.0133; `Loc`
+0.0016 so với −0.0083.

Hai điều ngược với bộ người:

**Thời gian huấn luyện không mua được gì.** +0.0008 trên val và *âm* trên test.
1 200 ảnh xe đã bão hoà trước 20 000 iter — khớp với việc bản 12 000 iter cũng
chỉ kém 20 000 iter có +0.0081. Dấu hiệu khớp quá đọc được ở `det/ảnh`: 117 →
82, mô hình co lại thành dè dặt hơn mà không chính xác hơn.

**Dữ liệu mới là thứ sửa `Loc` ở đây** (−0.0124 val, −0.0083 test), và sửa cả
`Cls` (−0.0096). Chạy lâu hơn làm `Loc` *xấu đi*. Trên CrowdHuman thì đúng chiều
ngược lại.

Nên con số `Loc` 15.6% → 11.8% của bộ xe, thứ từng bị treo cảnh báo lẫn biến,
**giờ đứng vững** — nhưng đứng vững vì một phép đo mới, không phải vì bản 1 đã
đúng. Bản 1 vẫn sai: nó khẳng định một cơ chế chung dựa trên bằng chứng không
tách được biến, và tình cờ đúng ở một trong hai bộ.

#### Tại sao hai bộ lại khác nhau: không phải hai cơ chế, mà là hội tụ

Giả thuyết đầu của tôi là phần dữ liệu thêm vào khác nhau *về bản chất*: SoICT
chia theo camera nên 1 200 → 5 392 ảnh là thêm góc nhìn mới, còn CrowdHuman chia
ngẫu nhiên nên chỉ là thêm ảnh cùng phân phối. **Giả thuyết này sai, và kiểm
được mà không cần GPU:**

| | số ảnh | số camera | hộp/ảnh |
|---|---|---|---|
| xe, tập 1 200 | 1 200 | **5** | 13.8 |
| xe, tập đầy đủ | 5 392 | **5** | 13.8 |

Tập 1 200 trải đúng cả 5 camera và là mẫu đều ~22.2% của *từng* camera (id
`cam_01_00001, 00005, 00009…` — mỗi 4 frame lấy 1). Phần thêm vào không có góc
nhìn nào mới, và còn dư thừa hơn CrowdHuman vì là các frame kề nhau về thời gian.

Đọc lại các con số thì câu chuyện đơn giản hơn nhiều:

| | lợi từ dữ liệu | lợi từ thời gian |
|---|---|---|
| người, stride 8 | +0.0207 | **+0.0216** |
| xe, stride 8 | +0.0295 | **+0.0008** |

**Hiệu ứng dữ liệu nhất quán trên cả hai bộ. Chỉ hiệu ứng thời gian là khác, và
nó khác vì bộ xe đã hội tụ còn bộ người thì chưa.** Đường bão hoà của bộ xe đo
được: 12k → 20k cho +0.0081, 20k → 40k cho +0.0008. Chiều của `Loc` là *hệ quả*
của chuyện đó — iter thêm vào bên người là học thật nên `Loc` giảm, bên xe là
khớp quá nên `Loc` tăng — chứ không phải một cơ chế riêng của "thời gian".

Tổng lượng giám sát cũng không phải lời giải thích: ở 40 000 iter, hai bộ thấy
~551 000 và ~769 000 lượt hộp GT, và tập 1 200 của cả hai đều bị lặp đúng 33.3
lượt/ảnh.

Còn một điều đáng chú ý: 4 192 frame thêm vào bên xe gần như trùng nhau về thị
giác mà vẫn cho +0.0295. Nên lợi ích của dữ liệu ở đây phần lớn là **giảm số lượt
lặp lại mỗi ảnh** (33.3 → 7.4), tức chống khớp quá, chứ không phải thêm thông tin
mới. Kiểm được bằng đường cong liều–đáp: 1 200 / 2 400 / 5 392 ảnh ở cùng 40 000
iter. Chưa chạy.

#### Điều nên mang sang phần viết

Đừng phát biểu "thêm dữ liệu/chạy lâu hơn làm X". Mục này viết lại ba lần, và
mỗi lần một phát biểu dạng đó bị một phép đo mới bác bỏ — lần cuối bị bác bởi
một phép đếm camera tốn 2 giây, không phải bởi một run GPU. Phát biểu đo được
là có điều kiện: *trên bộ nào, và run đó đã hội tụ chưa.*

Và trước khi dựng giả thuyết về dữ liệu, hãy **đếm dữ liệu trước**. Tôi viết cả
một đoạn giải thích bằng "camera mới" mà chưa từng kiểm tập 1 200 có bao nhiêu
camera.

### Ablation stride ở ngân sách bằng nhau

`fasterrcnn_vgg16_s8` ban đầu chỉ chạy 12 000 iter so với 20 000 của s16, nên kết
luận cũ bị nhiễu ngân sách. Chạy lại s8 ở đúng 20 000 iter / `lr_step 15000`:

| bộ xe, 1 200 ảnh | mAP50 | mAP75 | TP | Loc |
|---|---|---|---|---|
| stride 16, 20k | 0.6580 | 0.1976 | 0.7029 | 0.1560 |
| stride 8, 12k (cũ) | 0.6584 | 0.2319 | 0.7579 | 0.0685 |
| stride 8, **20k** | **0.6665** | **0.2638** | **0.7670** | **0.0710** |

Kết luận cũ **đứng vững**, chỉ mạnh thêm chút: ở ngân sách bằng nhau stride 8 hơn
+0.0085 trên mAP@0.5 (trước là −0.0004), nhưng hơn **+0.0662** trên mAP@0.75 và
giảm `Loc` xuống **chưa tới một nửa**. Tức mAP@0.5 vẫn là thước đo quá thô để
thấy lợi ích của stride, đúng như đã phân tích — lỗ hổng ngân sách có thật nhưng
không phải nguyên nhân.

### Ô 2×2: stride × dữ liệu, trên cả hai bộ

Ô này chỉ đọc được nếu mọi ô cùng ngân sách, nên cột giữa là các run đối chứng
1 200 ảnh × 40 000 iter, không phải bản 20 000 iter.

| mAP50 val | 1 200 ảnh × 20k | 1 200 ảnh × 40k | đầy đủ ảnh × 40k | lợi từ dữ liệu (cùng 40k) |
|---|---|---|---|---|
| người, stride 16 | 0.4694 | 0.4825 | 0.4992 | +0.0167 |
| người, stride 8 | 0.5114 | 0.5330 | **0.5537** | +0.0207 |
| *lợi từ stride* | *+0.0420* | *+0.0505* | *+0.0545* | |
| xe, stride 16 | 0.6580 | — | 0.6827 | *chưa đo* |
| xe, stride 8 | 0.6665 | 0.6673 | **0.6968** | +0.0295 |
| *lợi từ stride* | *+0.0085* | — | *+0.0141* | |

Trên **bộ người**, nơi cả bốn ô đã có đối chứng, tính hiệp lực vẫn đứng sau khi
cân ngân sách: stride 8 được lợi nhiều hơn từ dữ liệu (+0.0207 so với +0.0167),
và dữ liệu thêm làm lợi ích của stride lớn dần (+0.0420 → +0.0505 → +0.0545).
Bản đồ đặc trưng mịn hơn có chỗ để dùng dữ liệu, còn stride 16 bị trần phân giải
chặn trước.

Trên **bộ xe thì chỉ xác nhận được một nửa**: thiếu ô `stride 16, 1 200 ảnh ×
40k` (~2.2 giờ) nên "lợi từ dữ liệu" của hàng stride 16 chưa tách được khỏi
ngân sách, và hai số *+0.0085 → +0.0141* vẫn là so lệch iter. Đừng dẫn tính hiệp
lực như kết quả trên cả hai bộ.

Hai mô hình tốt nhất hiện tại:
`fasterrcnn_vgg16_s8_all` (xe) val **0.6996** / test **0.8060**;
`p_faster_s8_all` (người) val 0.6479 / test **0.6556**.

> ⚠️ **Các số bộ người ở mục này đã được chấm lại ngày 2026-12-08** và cao hơn
> bản trước 0.08–0.10. Bản trước dùng `nms_thr=0.3` cho Faster R-CNN nhưng để
> YOLO chạy ở mặc định 0.7 của ultralytics — xem "Lỗi NMS" ở cuối file. Mọi số
> bộ người trong các mục *trên* đây vẫn là số cũ chưa sửa; dùng bảng ở mục đó.

Câu trong bản trước — *"YOLOv8m zero-shot vẫn hơn trên bộ người"* — **sai**, và
sai vì hai mô hình được chấm dưới hai ngưỡng NMS khác nhau. Ở ngưỡng chọn công
bằng (mỗi mô hình lấy ngưỡng tốt nhất của nó trên val), Faster R-CNN **hơn**
YOLOv8m trên bộ người: **0.6556 so với 0.5738**. Trên bộ xe thì vẫn hơn hẳn
(0.8060 so với 0.4993).

### Đường cong `imgsz`: có điểm tối ưu, không đơn điệu

| imgsz | mAP val (người) | ms/ảnh |
|---|---|---|
| 640 | 0.5520 | 33 |
| 960 | 0.5745 | 57 |
| 1280 | **0.5774** | 77 |
| 1600 | 0.5700 | 116 |

Hai điểm thành một đường cong: tăng độ phân giải có lợi tới ~1280 rồi **quay
đầu**. Phần lợi 640 → 960 (+0.0225) lớn hơn 960 → 1280 (+0.0029) nhiều, mà giá
tính toán thì tăng đều — nên 960 là điểm đáng chọn trong thực tế, không phải
1280. Và vì YOLOv8 được huấn luyện ở 640, việc đẩy xa khỏi đó cuối cùng cũng
phản tác dụng, khớp với cú sụp trên bộ xe ở 1280.

## Trên dữ liệu của chính nhóm (`hust-traffic-cnt1`)

685 ảnh 1920×1080 có nhãn từ video cổng Trần Đại Nghĩa, gán nhãn trên Roboflow:
`person` 21 210 hộp, `motorbike` 9 167, `bicycle` 175 (gộp vào `motorbike` theo
đúng quy ước `MAP_VEHICLE` đã dùng từ đầu). Chia 480 train / 85 val / 120 test;
test là video v6+v9, không video nào trùng train.

| test, 120 ảnh | person | motorbike |
|---|---|---|
| **Faster R-CNN tinh chỉnh từ checkpoint** | **0.7537** | **0.7384** |
| YOLOv8m @960, zero-shot | 0.7552 | 0.6555 |
| Faster R-CNN từ đầu (ImageNet) | 0.7006 | 0.6778 |
| Fast R-CNN từ đầu | 0.2476 | 0.3410 |
| R-CNN AlexNet từ đầu | 0.0656 | 0.1324 |

**Thứ hạng kiến trúc lặp lại lần thứ ba** — sau SoICT và CrowdHuman, giờ trên
video thật của nhóm: Faster ≫ Fast ≫ R-CNN, cùng một khoảng cách rất lớn.

Ở lớp `person`, YOLOv8m zero-shot và mô hình tinh chỉnh **bằng nhau** — chênh
0.0015 trên 120 ảnh là nhiễu, không phải thứ hạng. Ở lớp `motorbike` thì tinh
chỉnh hơn **+0.0829**. Đúng quy luật đã rút: giá trị của việc tự huấn luyện tỷ
lệ với khoảng cách tới COCO, mà COCO rất mạnh về người còn mật độ xe máy Việt
Nam thì không.

### Learning rate quan trọng hơn khởi tạo, và nó từng làm tôi kết luận sai

| test | person | motorbike |
|---|---|---|
| tinh chỉnh, `lr 1e-3` | **0.7537** | **0.7384** |
| từ đầu, `lr 1e-3` | 0.7006 | 0.6778 |
| tinh chỉnh, `lr 1e-4` | 0.6800 | 0.6707 |

Lần đo đầu tôi cho bản tinh chỉnh chạy `lr 1e-4` theo thói quen "tinh chỉnh thì
hạ lr 10 lần", còn bản từ đầu chạy `lr 1e-3`. Kết quả: tinh chỉnh **thua**, và
tôi gần như viết ra kết luận "chuyển giao âm" kèm một lời giải thích rất hợp lý
(checkpoint SoICT mang quy ước hộp *xe + người lái*, tỷ lệ cao/rộng 1.78, nên
phải quên nó để học về 0.84).

Lời giải thích đó sai, vì phép so lẫn biến: khác **cả** khởi tạo **cả** learning
rate. Chạy lại tinh chỉnh ở đúng `lr 1e-3` thì nó thắng, +0.053 và +0.061. Toàn
bộ "chuyển giao âm" là do learning rate.

Riêng trong nhóm tinh chỉnh, hạ lr xuống `1e-4` làm mất **−0.074** và **−0.068**.
Với ngân sách ngắn (6 000 iter / 480 ảnh), lr thấp khiến mô hình gần như không
rời khỏi checkpoint — mà checkpoint đó đang mang quy ước hộp sai cho bài này.
Quy ước "tinh chỉnh thì hạ lr" không phải luật.

> Bài học khác với ba lần trước trong file này: ở đây **dự đoán ban đầu của tôi
> đúng**, phép đo mới sai. Một thí nghiệm lẫn biến không chỉ che mất kết quả
> thật — nó **chế ra** một kết quả bất ngờ, kèm sẵn một lời giải thích nghe hay.
> Nên quy tắc "liệt kê mọi khác biệt giữa hai lần đo" phải áp lúc **thiết kế**
> thí nghiệm, chứ áp lúc đọc kết quả thì đã muộn.

### mAP@0.5 một mình chọn sai mô hình

Mọi con số mAP trong file này là **mAP@0.5** (`iou_thr` mặc định 0.5). Trên dữ
liệu của nhóm, thêm cột mAP@0.75 thì thứ hạng đổi:

| test, 120 ảnh | person @0.5 | person @0.75 | motorbike @0.5 | motorbike @0.75 |
|---|---|---|---|---|
| YOLOv8m @960 zero-shot | **0.7552** | **0.5181** | 0.6555 | **0.3958** |
| Faster R-CNN tinh chỉnh + augment | 0.7474 | 0.3363 | **0.7545** | 0.3424 |
| Faster R-CNN tinh chỉnh | 0.7537 | 0.3268 | 0.7384 | 0.3220 |
| Faster R-CNN từ đầu | 0.7006 | 0.2685 | 0.6778 | 0.2762 |

(hàng augment chạy sau, xem [Augment](#augment-đo-rồi-và-nó-không-phải-lời-giải))

Ở ngưỡng nghiêm, YOLO thắng **cả hai** lớp, kể cả `motorbike` nơi mô hình tốt
nhất của chúng ta hơn +0.099 ở mAP@0.5. Mô hình của chúng ta **tìm thấy** vật
nhiều hơn YOLO (TP 84.7% so với 73.9%, `BG` 4.9% so với 9.5%) nhưng **khoanh hộp
lỏng hơn**: IoU của TP chỉ 0.747–0.750 so với 0.843.

Lý do hợp lý: YOLOv8 có FPN, dùng DFL loss cho hồi quy hộp, và được huấn luyện
trên lượng dữ liệu lớn hơn nhiều với augment mạnh. Còn ở đây chỉ có VGG16 stride
8 và 480 ảnh. Phần "augment mạnh" đã được đo riêng ở mục dưới và **chỉ giải
thích ~5%** khoảng cách, nên phần còn lại thuộc về kiến trúc và dữ liệu.

Với bài đếm qua vạch thì hộp lệch là đếm sai, nên mAP@0.75 sát thực tế hơn
mAP@0.5 → **chọn YOLOv8m @960**.

> ⚠️ Nhưng cả hai thước đo đều **không phải** thước đo của bài toán. Bài toán là
> *đếm số lượt qua vạch*, nên thước đo thật là sai số đếm trên video có nhãn.
> Chưa ai đo. Thứ hạng theo thước đo đó có thể khác hẳn, vì đếm còn phụ thuộc
> tracking và độ ổn định của hộp qua các frame, không chỉ định vị từng frame.

### Augment: đo rồi, và nó không phải lời giải

Ba mô hình của chúng ta ban đầu chỉ dùng horizontal flip p=0.5
(`faster_rcnn.py`, `fast_rcnn.py`, `rcnn.py`) — đúng như bài báo gốc, nhưng rất
ít so với chuẩn hiện nay. YOLOv8 thì **không** như vậy: trọng số COCO mang sẵn
mosaic 1.0, scale 0.5, translate 0.1, hsv 0.015/0.7/0.4, erasing 0.4,
randaugment. Nên khoảng cách mAP@0.75 ở trên không phải so kiến trúc với kiến
trúc — nó là "VGG16 + flip + 480 ảnh" so với "YOLOv8 + 9 loại augment + COCO".

`faster_rcnn.py --aug` (mặc định **tắt**, nên mọi kết quả trước 09/12 tái lập y
nguyên) thêm: multi-scale 4 mức 450×800 / 540×960 / 630×1120 / 750×1333,
photometric HSV 0.015/0.7/0.4 theo đúng cách ultralytics làm, translate 0.1 với
`borderValue=114`, flip 0.5. Không mosaic (phải viết lại pipeline ghép 4 ảnh),
không rotation (chính dự án này đã loại ảnh đêm SoICT vì nó).

Ô 2×2 `{tinh chỉnh, từ đầu} × {không augment, có augment}`, mọi tham số khác
giữ y nguyên:

| test, 120 ảnh | mAP@0.5 | Δ | mAP@0.75 | Δ |
|---|---|---|---|---|
| person, tinh chỉnh | 0.7537 → 0.7474 | −0.0063 | 0.3268 → **0.3363** | +0.0095 |
| person, từ đầu | 0.7006 → 0.6881 | −0.0125 | 0.2685 → **0.2777** | +0.0092 |
| motorbike, tinh chỉnh | 0.7384 → **0.7545** | +0.0161 | 0.3220 → **0.3424** | +0.0204 |
| motorbike, từ đầu | 0.6778 → **0.7103** | +0.0325 | 0.2762 → 0.2659 | −0.0103 |

Trung bình 4 ô: **+0.0075** ở mAP@0.5 và **+0.0072** ở mAP@0.75.

**Augment giải thích khoảng 5% khoảng cách với YOLO**, không hơn. Ở person,
chênh lệch mAP@0.75 từ 0.1913 còn 0.1818. Bằng chứng sát nhất không phải mAP mà
là IoU trung bình của TP:

| | IoU của TP (person) |
|---|---|
| YOLOv8m @960 zero-shot | **0.843** |
| Faster R-CNN tinh chỉnh, không augment | 0.747 |
| Faster R-CNN tinh chỉnh, có augment | 0.750 |

Augment nhích độ khít của hộp lên **+0.003**. Khoảng cách 0.093 gần như không
giảm. Phần còn lại nằm ở FPN, ở DFL loss cho hồi quy hộp, và ở lượng dữ liệu
tiền huấn luyện — tức khác biệt kiến trúc và dữ liệu, đúng nghĩa.

Hai điều phải nói rõ:

1. **Hiệu ứng này ở mức nhiễu.** Test chỉ 120 ảnh; các Δ ±0.01 không phân biệt
   được với dao động từ seed, và tôi không chạy nhiều seed. Kết luận an toàn
   duy nhất là "augment không mua được nhiều", **không** phải "augment làm giảm
   mAP@0.5 ở person".
2. **Ngân sách iteration giữ nguyên, và điều đó có thể bất lợi cho augment.**
   Augment làm bài toán khó hơn nên thường cần nhiều iteration hơn mới ăn. Tôi
   cố ý giữ 6000 (từ đầu) / 46000 (tinh chỉnh) để không lẫn biến thời gian —
   nhưng thế thì đây là "augment ở ngân sách bằng nhau", chưa phải "augment đã
   hội tụ". Muốn biết thì phải chạy 12000 iter có và không augment. Chưa chạy.

Run tốt nhất cả đợt trên bộ của nhóm giờ là `hust_ft_aug_veh`: 0.7545 @0.5 và
0.3424 @0.75. **Đề xuất cho module đếm không đổi: YOLOv8m @960** — ở ngưỡng
nghiêm YOLO vẫn thắng cả hai lớp (person +0.182, motorbike +0.053).

## Dữ liệu v2 của nhóm: sàn nhiễu, quy ước nhãn, và lớp `bicycle`

Bản `hust-traffic-cnt1` v2 có 1175 ảnh (v1 là tập con **nguyên vẹn**: 685 ảnh cũ
giữ nguyên từng hộp và nguyên split). Nhưng nó **trộn hai quy ước nhãn**, chia
theo video, phát hiện được chỉ bằng tỷ lệ h/w của hộp xe:

| quy ước | video | h/w hộp xe | ảnh |
|---|---|---|---|
| A — hộp chỉ bao **chiếc xe** | v1–v10, v12, v13, v14 | 0.66–0.93 | 885 |
| B — hộp bao **cả người lái** (đúng guide của nhóm) | v11, v15, v16 | 1.52–1.63 | 290 |

Không chuyển B→A được. Toàn bộ 220 ảnh train mới và 70 ảnh val mới đều là quy
ước B; test 320 ảnh thuần quy ước A (`prep_hust_v2.py` có assert cứng chặn việc
này) và chứa đủ 120 ảnh test cũ, nên vẫn so được với mọi số trước đó.

### Sàn nhiễu: lặp lại một run y nguyên lệch 0.002–0.008

Hai cặp run có **cùng dữ liệu, cùng mọi tham số**, khác duy nhất lần tung ngẫu
nhiên, chấm trên cùng 120 ảnh:

| | mAP@0.5 | mAP@0.75 |
|---|---|---|
| person, hai run giống hệt | 0.7474 vs 0.7406 | 0.3363 vs 0.3285 |
| motorbike, hai run giống hệt | 0.7567 vs 0.7545 | 0.3402 vs 0.3424 |
| **lệch** | **0.0022–0.0068** | **0.0022–0.0079** |

Con số này cần cho mọi bảng khác trong file: hai cặp nên nó là chặn dưới, không
phải độ lệch chuẩn đầy đủ. Áp vào mục Augment ở trên: hiệu ứng augment ở person
(+0.0095 @0.75) **không phân biệt được với 0**; ở motorbike (+0.0204) thì ~2.6×
sàn nhiễu nên có thể thực.

### Trộn quy ước: không ảnh hưởng gì đo được

Tinh chỉnh + augment, test giống nhau từng ảnh, chấm trên 120 ảnh cũ:

| | A (480 ảnh) | ALL (700 ảnh) | Δ |
|---|---|---|---|
| person @0.5 / @0.75 | 0.7406 / 0.3285 | 0.7449 / 0.3368 | +0.0043 / +0.0083 |
| motorbike @0.5 / @0.75 | 0.7567 / 0.3402 | 0.7533 / 0.3296 | −0.0034 / −0.0106 |

Độ lớn ≤ sàn nhiễu, **và dấu ngược nhau giữa hai lớp**. Dấu ngược nhau là bằng
chứng mạnh hơn cả độ lớn nhỏ: một cơ chế thực thì phải cùng dấu.

### Nhưng với `bicycle` thì 290 ảnh đó là toàn bộ vấn đề

Mô hình 3 lớp, từ đầu, test 320 ảnh:

| lớp | A (bicycle train **73** hộp) | ALL (bicycle train **688** hộp) | Δ |
|---|---|---|---|
| person | 0.6950 | 0.6903 | −0.0047 |
| motorbike | 0.7266 | 0.7191 | −0.0075 |
| **bicycle** | **0.0243** | **0.2784** | **+0.2541 (×11.5)** |
| mAP | 0.4820 | 0.5626 | +0.0806 |

Toàn bộ nhãn `bicycle` mới nằm trong ba video quy ước B. Nên hai câu hỏi "có nên
tách lớp bicycle" và "có nên nhận dữ liệu quy ước B" là **cùng một câu hỏi**.

### Cái giá của một mô hình 3 lớp chung

| | AP@0.5 khi học riêng | AP@0.5 trong mô hình 3 lớp | giá |
|---|---|---|---|
| person | 0.7196 | 0.6903 | −0.0293 |
| motorbike | 0.7453 | 0.7191 | −0.0262 |

Khoảng 0.03 mỗi lớp, trên sàn nhiễu nên là thực. Và `Cls` = **2.5%** — lần đầu
loại lỗi này khác 0 trong cả dự án, đúng là `bicycle`↔`motorbike` lẫn nhau, đúng
như hình học đã báo trước (h/w 0.85 vs 0.84, cạnh ngắn 82px vs 80px).

Cái bẫy mAP đã xảy ra đúng như dự đoán: mAP 0.5626 trông như thảm họa so với
0.72–0.75, nhưng person 0.6903 và motorbike 0.7191 gần như không kém. Toàn bộ cú
sụt là lớp `bicycle` kéo trung bình xuống. **Báo cáo mô hình 3 lớp phải kèm AP
từng lớp, không được chỉ mAP.**

### Lưu ý khi đọc mọi số từ 11/12

Test 320 ảnh cho điểm **cao hơn** 120 ảnh trên cùng checkpoint (0.7770 vs
0.7449). Không phải mô hình tốt hơn — 200 ảnh mới (v12/v13/v14) dễ hơn v6+v9.
Mọi so sánh với số trước 11/12 phải chấm trên đúng 120 ảnh cũ; số trên 320 chỉ
dùng để so các run mới với nhau.

## Bảng benchmark 3 lớp (person / motorbike / bicycle)

Nhóm chốt 3 lớp. Dựng lại đúng bảng kiến trúc của mục 2.2.1 trên `dv2_3c_all`
(700 train / 155 val / **320 test giữ nguyên ở mọi dòng**).

Trước khi chạy phải sửa một lỗi: `yolo_eval.py` chọn bảng ánh xạ bằng
`MAP_PERSON if CLASSES == ["person"] else MAP_VEHICLE`, nên bộ 3 lớp rơi vào
`MAP_VEHICLE` → COCO `bicycle` bị gộp vào `motorbike` và COCO `person` không có
trong bảng, tức AP(person) = 0. Nó chạy trót lọt và in ra một con số vô nghĩa.
Thêm `MAP_3C = {0: person, 3: motorbike, 1: bicycle}` — COCO có sẵn cả ba lớp.
**Hệ quả: dòng YOLO của bảng này không so trực tiếp được với dòng YOLO của bảng
2 lớp** — khác tập test (320 vs 120) và khác luật ánh xạ lớp.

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

Ngưỡng NMS của YOLO chọn trên val (0.4 → 0.6308, **0.5 → 0.6318**, 0.7 →
0.6029) đúng như bảng 2 lớp, không để mặc định. Trên test nó đổi một thứ lấy một
thứ: mAP@0.5 +0.0251 nhưng mAP@0.75 −0.0139, vì `Dup` tụt 12.4% → 2.4% mà `Loc`
tăng 12.1% → 16.4%. **Phải ghi ngưỡng NMS cạnh mỗi dòng YOLO.**

### Tinh chỉnh thắng hai lớp lớn, thua lớp nhỏ — bẫy mAP chạy ngược

| so với bản từ đầu | person | motorbike | bicycle | mAP |
|---|---|---|---|---|
| tinh chỉnh từ SoICT | +0.0677 | +0.0541 | **−0.0538** | +0.0227 |
| tinh chỉnh từ CrowdHuman | +0.0757 | +0.0330 | **−0.1028** | +0.0020 |

Lần nhân bản thứ **năm** của "tinh chỉnh > từ đầu", nhưng lần đầu nó không thắng
toàn bộ. Bản tinh chỉnh từ CrowdHuman hơn +0.076 ở person và +0.033 ở motorbike
— cả hai trên sàn nhiễu, tức là thật — mà mAP chỉ hơn **+0.0020**, tức không đo
được. Lý do duy nhất là bicycle −0.103. Nếu báo cáo chỉ nhìn mAP thì sẽ kết luận
"tinh chỉnh vô dụng ở bài 3 lớp", trong khi thật ra nó tốt hơn rõ ở 29 715 trong
29 825 hộp GT và tệ hơn ở 110 hộp còn lại.

### Hộp `bicycle` bị đoán thành gì (110 hộp GT, test 320 ảnh)

Dự đoán điểm cao nhất có IoU ≥ 0.5 với từng hộp GT `bicycle`:

| | →person | →motorbike | →bicycle | không hộp nào khớp |
|---|---|---|---|---|
| từ đầu | 3.6% | 52.7% | **12.7%** | 30.9% |
| tinh chỉnh từ SoICT | 3.6% | **62.7%** | 6.4% | 27.3% |
| tinh chỉnh từ CrowdHuman | 2.7% | **62.7%** | 7.3% | 27.3% |
| YOLOv8m @960 | 0.9% | 27.3% | **52.7%** | 19.1% |

Hai mô hình tinh chỉnh **tìm hộp tốt hơn** (72.7% khớp so với 69.1%) nhưng gọi
tên sai nhiều hơn: lỗi nằm ở đầu phân loại, không nằm ở RPN.

Giả thuyết ban đầu của tôi — SoICT GỘP `bicycle` vào `motorbike` nên đặc trưng
nguồn đẩy bicycle → motorbike — **bị số liệu bác bỏ**: bản tinh chỉnh từ
CrowdHuman, miền không có một chiếc xe nào, cho đúng 62.7% y hệt. Cơ chế vì thế
chung hơn: đặc trưng tốt làm hai lớp lớn học nhanh hơn, và đầu phân loại mới
tinh với 688 hộp trong 6000 iter bị lớp áp đảo kéo theo. Chưa tách được khỏi
"chỉ là lr/ngân sách" — cần một run có trọng số lớp hoặc lr riêng cho đầu ra.

### R-CNN và Fast R-CNN: trần nằm ở hộp đề xuất

Selective Search trên `dv2_3c_all` (tham số mặc định, trùng cache cũ):

| split | ảnh | prop/ảnh | recall@0.5 | recall@0.7 |
|---|---|---|---|---|
| train | 700 | 6723 | 0.9394 | 0.4863 |
| val | 155 | 7879 | 0.9249 | 0.4379 |
| test | 320 | 6968 | **0.9298** | **0.4371** |

recall@0.5 theo lớp trên test: person 0.9189, motorbike 0.9567, **bicycle
0.8818** (97/110).

`recall@0.7 = 0.4371` là lời giải thích gọn cho hai dòng chót: mAP@0.75 của Fast
R-CNN (0.0282) và R-CNN (0.0260) bị chặn bởi chính hộp đề xuất chứ không bởi bộ
phân loại. Bảng lỗi khớp: Fast R-CNN `Loc` 28.5% + `BG` 28.0%; R-CNN `BG`
**69.8%** với 274 det/ảnh.

R-CNN còn một ví dụ bẫy mAP ở đáy bảng: AP(bicycle) 0.0940 **cao hơn**
AP(person) 0.0807. Không phải nó nhận xe đạp giỏi — nó đoán bừa đủ nhiều để vài
hộp trong 110 hộp lọt, còn 9330 hộp person thì tỷ lệ lọt thấp hơn.

### Kết luận cho báo cáo

**YOLOv8m @960 zero-shot**, không đổi — và ở bài 3 lớp nó thắng rộng hơn bài 2
lớp: thắng cả ba lớp, mAP@0.5 0.6813 so với 0.5853 của bản ta tốt nhất,
mAP@0.75 0.5186 so với 0.2194. Chỗ nó thắng đậm nhất lại chính là lớp hiếm:
**688 hộp xe đạp của nhóm cho AP 0.2784, còn trọng số COCO chưa từng thấy một
hộp nào của nhóm thì cho 0.4720.** Với lớp hiếm, dữ liệu tiền huấn luyện ăn hẳn
dữ liệu trong miền.
