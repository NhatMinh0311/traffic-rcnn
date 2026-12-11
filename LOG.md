# Trạng thái — 2026-12-01

## Benchmark xe: XONG, 14/14 ô

`runs/benchmark.md` (bảng chính + mục "So sánh trên cùng tập ảnh"),
`runs/error_analysis_{val,test}.json` và `..._{val,test}_same.json`.
README mục "Kết quả" đã cập nhật và đã đối chiếu từng số với `benchmark.json`
bằng script ánh xạ tường minh — 7/7 dòng test và 6/6 dòng val khớp.

| | val (300 ảnh `cam_10`) | test (500 ảnh `cam_07`) |
|---|---|---|
| Faster R-CNN vgg16 stride 8 | 0.6584 | **0.7962** |
| Faster R-CNN vgg16 s16, 5 392 ảnh | **0.6827** | 0.7671 |
| Faster R-CNN vgg16 stride 16 | 0.6580 | 0.7553 |
| R-CNN alexnet | 0.4893 | 0.6089 |
| R-CNN vgg16 | 0.4714 (60 ảnh) | 0.6139 (100 ảnh) |
| Fast R-CNN vgg16 | 0.4178 | 0.5042 |
| Fast R-CNN alexnet | 0.3529 | 0.4989 |

## Ba cái bẫy đã sập trong buổi này — đọc trước khi viết báo cáo

**1. Hai ô mAP chấm trên hai tập ảnh khác nhau không so được.**
R-CNN vgg16 chỉ đánh giá 100/500 ảnh test. So thô thì nó thắng R-CNN alexnet
(0.6139 > 0.6089); chấm lại trên đúng 100 ảnh đó thì **ngược** (0.6214 >
0.6139). 100 ảnh đầu dễ hơn trung bình: recall@0.5 của Selective Search là
0.9638 trên tiền tố so với 0.9330 trên cả 500.
→ Dùng `benchmark.py` (mục cuối) và `error_analysis.py --same-imgs`.

**2. Bảng recall trong README trước đây so chéo tập ảnh.** `rpn_recall` được đo
trên `ids_ev[:100]` (xem `faster_rcnn.py:538`) còn recall của Selective Search
lưu trong `data/proposals_val_meta.json` là trên cả 300 ảnh. Đã tính lại SS trên
cùng tiền tố 100 ảnh; kết luận **vững và mạnh hơn**: SS recall@0.7 = 0.4375 so
với RPN 0.8049–0.8273, với 39 lần ít proposal hơn. Các số RPN cũ trong README
(0.6208 / 0.7098) là phép đo đã bị ghi đè, không còn tồn tại ở đâu.

**3. Đồng hồ hệ thống nhảy lùi giữa lúc chạy** → `sec_per_img` của
`rcnn_vgg16/eval_test` bị ghi −212.87, kéo bảng tăng tốc ra "−677.4x". Đã
đánh dấu `null` (không bịa lại số; phép đo đó mất rồi) và `benchmark.py` giờ
chặn mọi thời gian ≤ 0 qua hàm `pos()`. Lưu ý `ss_sec` thiếu có **hai nghĩa**:
Faster R-CNN không dùng Selective Search (→ coi là 0) so với mất phép đo (→ tổng
để trống).

## Kết luận chính (đã kiểm trên cả hai split)

1. **Faster R-CNN thắng nhờ recall@0.7, không phải recall@0.5.** Ở 0.5 chỉ hơn
   0.06–0.07; ở 0.7 là gần gấp đôi. Loc 25–32% → 6.8%.
2. **R-CNN thắng Fast R-CNN** (val 0.4893 vs 0.4178, test 0.6089 vs 0.5042), dồn
   vào motorbike. Hai nguyên nhân: hard negative mining (441 376 mẫu âm khó so
   với 48 RoI nền ngẫu nhiên/iteration) và độ phân giải (warp 227² so với ~3.6 ô).
3. **Đổi backbone không giúp R-CNN** (hoà) nhưng giúp Fast R-CNN rõ (0.3529 →
   0.4178) — nhất quán với (2): nghẽn của R-CNN không ở backbone.
4. **Thêm dữ liệu sửa lỗi định vị, không sửa lỗi nhận nền.** 1 200 → 5 392 ảnh:
   Loc 15.6% → 11.8% nhưng BG 11.9% → 12.5%; RPN recall@0.7 0.805 → 0.827.
5. **Stride 8 không đổi mAP@0.5** (0.6584 vs 0.6580) vì bus chỉ có 103 hộp trong
   val và mAP là trung bình không trọng số. Mọi thước đo khác đều cho stride 8
   tốt hơn: mAP@0.75 0.1976 → 0.2319, IoU của TP 0.700 → 0.734.
6. **Đừng đọc chênh test − val như tiến bộ.** `cam_07` thưa gấp ba `cam_10`
   (9.9 so với 29.2 hộp/ảnh).

## Dữ liệu người — 7/8 run xong, 1 run phải làm lại

Bảng: `runs/benchmark_person.md`, `runs/error_analysis_val_person{,_same}.json`.
README có mục "Mở rộng: CrowdHuman" với toàn bộ số đã đối chiếu.

| val 300 ảnh | mAP@0.5 |
|---|---|
| Faster R-CNN vgg16 stride 8 | **0.5114** |
| Faster R-CNN vgg16 stride 16 | 0.4694 |
| Fast R-CNN vgg16 | 0.2841 |
| Fast R-CNN alexnet short 1000 | 0.2513 |
| Fast R-CNN alexnet short 800 | 0.2422 |
| Fast R-CNN alexnet short 600 | 0.2196 |
| ~~R-CNN alexnet~~ | ~~0.0683~~ ← **không dùng được, xem lỗi dưới** |

**Đã xác nhận: độ phân giải là nguyên nhân thật.** Fast R-CNN theo `--short`
600/800/1000 → 0.2196 / 0.2422 / 0.2513, đơn điệu, TP tăng và Loc giảm. R-CNN
không có `--short` (warp về 227² từ ảnh gốc) nên bất biến — đó là lý do thiết kế
được phép đo này.

**Trần proposal:** Selective Search trên CrowdHuman val chỉ recall@0.5 = 0.7661
(xe: 0.9021). Nhưng RPN cũng tụt tương đương (0.966 → 0.802), nên tỷ lệ
Faster/Fast gần như không đổi: 1.575 trên xe, 1.652 trên người.

**Cột `Ign` = 4.6–9.6%** (xe toàn 0.0%): ~9% dự đoán rơi vào vùng ignore. Không
xử lý thì toàn bộ số đó bị tính oan là dương tính giả.

### ĐÃ GIẢI QUYẾT: cú sụp của R-CNN là vấn đề kiến trúc, không phải lỗi

Bốn can thiệp, không cái nào cứu được (val 300 ảnh, trừ vgg16 100 ảnh):

| | mAP | so với mốc | BG |
|---|---|---|---|
| mốc | 0.0683 | — | 64.7% |
| sửa lỗi ignore ở GD2+GD3 | 0.0686 | **+0.0003** | 64.3% |
| mining rải 1 200 cảnh | 0.0651 | −0.0032 | 65.6% |
| chấm bằng softmax thay SVM | 0.0504 | −0.0182 | 71.9% |
| vgg16 (100 ảnh) | 0.0813 | — | 59.4% |

Đối chứng: Fast R-CNN **cùng bộ proposal** đạt 0.2196 — gấp 3.2 lần.

**Phép thử khoanh vùng được lỗi** là `--score-by softmax`: nếu lỗi ở giai đoạn SVM
+ mining thì bỏ SVM phải tốt hơn, thực tế **kém hơn** (0.0504 so với 0.0686). Tức
SVM vẫn đang giúp, y như bộ xe. Lỗi nằm ở **biểu diễn**, trước đó.

**Cơ chế:** 70.2% proposal bị gán nhãn nền trên CrowdHuman thực ra nằm trong một
hộp người thật (SoICT: 17.5%), và là mảnh rất nhỏ — diện tích trung vị 1.7% hộp
đó, 97.2% nhỏ hơn 1/4 hộp. R-CNN warp từng proposal lên 227² và xét **độc lập**;
nhìn riêng một mảnh thân người thì thực sự nhập nhằng. Fast R-CNN lấy đặc trưng từ
feature map cả ảnh, vùng cảm thụ trải ra ngoài RoI nên có ngữ cảnh đó.

**Không sửa được bằng cách loại các mảnh đó khỏi tập âm:** crop bàn chân *đúng là*
mẫu âm hợp lệ, và IoA không tách được "bàn chân trong hộp người" khỏi "crop cỡ cả
người" (cả hai IoA ≈ 1). Cờ `--neg-max-ioa` có trong `rcnn.py`, mặc định **tắt**.

**Hệ quả cho kết luận (2) ở bộ xe:** nó đúng nhưng chỉ khi vật thể ít chồng lấn.
Ở dữ liệu đông, thiết kế xét-từng-crop-độc-lập là trần cứng mà mining không vượt
được — và đó là vấn đề RoI pooling giải quyết, ngoài chuyện tốc độ.

Ba giả thuyết của tôi bị bác trong lượt này (ignore, đa dạng nền, SVM/mining).
Ghi lại để khỏi đoán lại: cả ba đều về *giai đoạn huấn luyện*, còn nguyên nhân
nằm ở *đầu vào của mọi giai đoạn*.

### Hai lỗi của tôi khi vận hành, ghi lại để tránh

1. `--stage eval` **ghi vào `results.json` và `dets_val.npz`** của thư mục run. Một
   lần thử nhanh 3 ảnh đã xoá kết quả 300 ảnh của `p_rcnn_alexnet_igfix`. Khôi phục
   được vì `svm.npz` còn nguyên (chỉ cần chạy lại eval, 18 phút). **Mọi chẩn đoán
   phải dùng `--out` riêng** — xem `runs/p_rcnn_alexnet_softmax`.
2. Thử khô `run_person_rcnn.sh` bằng `sed` khớp 2 dấu cách đầu dòng, nhưng lệnh
   bước 3 nằm trong khối `if` nên thụt 4 dấu cách → nó chạy thật vgg16 2 phút.
   **Sinh file rồi `grep` xác nhận không còn lệnh nào sót, RỒI mới chạy.**

### Lọc run theo dataset — đã chuyển sang `config.data`

`benchmark.py` và `error_analysis.py` giờ lọc theo `--data` mà mỗi run đã ghi
trong `config`, không theo mẫu tên, nên **không cần `--runs`** nữa:

```
python benchmark.py --data data_person --out benchmark_person
python error_analysis.py --data data_person --split val
```

Ba lỗi cùng loại đã sập trong lúc dựng hai bảng này, ghi lại để khỏi tái phạm:
1. `benchmark.py` có bộ nhận dạng họ mô hình **riêng** với `error_analysis.label_of`
   — sửa một chỗ không sửa chỗ kia, cả 7 dòng người thành "R-CNN". Phải thử
   `faster` trước `fast` và bỏ tiền tố `p_`.
2. `--runs "*"` mặc định hút cả run người vào bảng xe (21 dòng thay vì 14), âm
   thầm, không báo lỗi.
3. Tên file ra của `error_analysis.py` lấy theo `--runs`, nên chạy bộ người **ghi
   đè** kết quả bộ xe. Giờ lấy theo tên dataset.

## Việc đã xong trước đó cho dữ liệu người

Đã xong và đã kiểm chứng:
- `data_person/` đúng schema của `data/` (train 1 200 / val 300 / test 500 ảnh;
  23 056 / 6 581 / 11 236 GT; 5 545 / 2 055 / 3 539 ignore).
- `common.eval_detections(..., ignores=, ignore_ioa=0.5)` dùng **IoA** chứ không
  IoU (vùng ignore là khối đám đông lớn; dùng IoU thì gần như không bao giờ kích
  hoạt — COCO xử lý `iscrowd` cùng cách). Thứ tự: **khớp GT thật trước, xét
  ignore sau**, để dự đoán bắt đúng người thật vẫn là TP dù nằm trong vùng ignore.
- `common.set_classes` + `load_data` tự áp `splits["classes"]`.
  ⚠️ Hai chỗ từng bắt `NC` làm giá trị mặc định **lúc định nghĩa hàm** đã sửa
  (`common.py`, `fast_rcnn.py`) — nếu không, chương trình âm thầm chạy 4 lớp trên
  dữ liệu 1 lớp mà không báo lỗi. Thêm chỗ mới thì dùng `n=None`, đừng `n=NC`.
- 7/7 phép thử ngữ nghĩa đạt; hồi quy 7 run × 8 chỉ số lệch **0.00e+00**.
- Quy tắc ignore đúng là `extra.ignore == 1`, **không** phải `tag == "mask"`
  (tài liệu CrowdHuman sai: còn 3 634 hộp `tag=person, ignore=1`).

MOT20 vẫn chưa giải nén (chỉ có `MOT20Labels.zip`), và chỉ nên dùng làm bài kiểm
định tính, không dùng để tính mAP: 4 chuỗi, 3 độ phân giải, mật độ 62–227.

## Đêm 2026-12-03: hai cái bẫy nữa, cả hai đều thuộc loại "số sai mà im lặng"

### 1. `--stage eval` âm thầm huấn luyện lại khi thiếu checkpoint

`faster_rcnn.py` có điều kiện:

```python
if args.stage in ("all", "train") or not ck.exists():   # <-- nửa sau là cái bẫy
```

Bước train `p_faster_s8_all` chết vì CUDA OOM nên không có `model.pt`. Bước
`--stage eval` ngay sau đó rơi vào nhánh `or not ck.exists()`, **huấn luyện lại
từ đầu bằng tham số mặc định** (1 200 ảnh, 20 000 iter thay vì 4 998 ảnh,
40 000 iter) rồi ghi `results.json` vào đúng thư mục run mang tên `_all`. Số
0.5274 đó hoàn toàn thật, chỉ là nó đo một thứ khác hẳn cái tên nó mang.

Phát hiện ra nhờ `config` mà chính run tự ghi: `all_train: False, iters: 20000`.
**Bài học: luôn ghi cấu hình thật vào `results.json` và đọc lại nó, đừng tin
tên thư mục.**

Đã sửa: thiếu checkpoint thì `--stage eval` báo lỗi và dừng. Run cũ đổi tên
thành `p_faster_s8_rerun` kèm `note` giải thích, và giữ lại vì nó tình cờ thành
một phép đo nhiễu giữa các lần chạy (0.5274 so với 0.5267 ⇒ ~0.0007).

### 2. CUDA OOM ở `rpn_targets` chỉ xuất hiện khi tăng dữ liệu

`box_iou(anchors, gt)` dựng ma trận đầy đủ. Ở stride 8, ảnh 1 000 px cho ~328 k
anchor; ảnh đông nhất của CrowdHuman có 274 hộp GT + 184 vùng ignore. Ma trận
328 k × 274 cùng **vài bản trung gian cùng kích thước** trong `box_iou` là quá
sức GPU 4 GB. Tập 1 200 ảnh có tối đa 296 hộp nên vừa đủ sống; tập 4 998 ảnh có
ảnh 458 hộp nên chết — **lỗi chỉ lộ ra khi đổi dữ liệu, không phải khi đổi code.**

Đã sửa bằng `iou_reduce`/`ioa_max`: thu gọn theo lô trên chiều anchor. Chỉ cần
bốn đại lượng (`max/argmax` theo chiều GT, `max/argmax` theo chiều anchor) nên
không cần giữ cả ma trận; bộ nhớ đỉnh còn `chunk × len(gt)`. Hoà giải đồng nhất
dùng `>` ngặt để khớp đúng hành vi "lấy chỉ số đầu tiên" của `torch.argmax`.
Đã kiểm khớp từng bit với bản cũ trên 6 trường hợp (kể cả anchor trùng lặp để
bắt lỗi tie) và kiểm nhãn `rpn_targets` không đổi theo kích thước lô. Đỉnh bộ
nhớ trên 4 ảnh đông nhất: 2.50/3.68 GiB.

### Kỷ luật rút ra

`step()` trong script lô chạy bước eval **dù bước train đã thất bại**. Hai bước
phụ thuộc nhau thì bước sau phải kiểm tiền đề của chính nó, chứ đừng tin là
bước trước đã xong — ở đây tiền đề là "có `model.pt`", và giờ `faster_rcnn.py`
tự kiểm.

### 3. `n_train_imgs` bị bước eval ghi đè (cùng họ với lỗi 1)

`res.setdefault("config", ...)` giữ đúng `all_train`/`iters` của lần train, nhưng
dòng ngay sau đó gán **vô điều kiện**:

```python
res["config"]["n_train_imgs"] = len(ids_tr)
```

Bước `--stage eval` chạy sau không có `--all-train` nên `ids_tr` của nó là 1 200
id từ `proposals_train_meta.json` → ghi đè con số thật 4 998. Kết quả là
`p_faster_s*_all` có `config` tự mâu thuẫn: `all_train: True, iters: 40000,
n_train_imgs: 1200`. mAP vẫn đúng (log huấn luyện ghi rõ 4 998 ảnh), chỉ trường
này sai.

Đã sửa: chỉ ghi khi `args.stage in ("all","train")`. Đã sửa tay lại hai run.

**Mẫu chung của cả ba lỗi đêm nay:** một bước chạy *sau* bước chính lại ghi vào
cùng `results.json`, và nó dùng tham số dòng lệnh của **chính nó** để điền các
trường vốn thuộc về bước chính. Khi thêm bước hậu kỳ nào ghi vào run dir, phải
hỏi: trường nào thuộc bước này, trường nào thuộc bước trước?

## Đêm 2026-12-04: lỗi phương pháp lớn nhất của cả đợt

**Mọi so sánh "thêm dữ liệu" đều lẫn biến với số bước huấn luyện.** Baseline
1 200 ảnh chạy 20 000 iter, bản `_all` chạy 40 000. Tôi đã viết vào README rằng
"thêm dữ liệu sửa lỗi định vị, không sửa lỗi nhận nền" và còn nói nó **lặp lại
được bốn lần** — trong khi bốn lần đó chỉ là cùng một phép so lẫn biến, lặp lại.

Phép đối chứng (1 200 ảnh × 40 000 iter) cho thấy hiệu ứng chia gần **50/50**,
và hai nửa làm hai việc **khác nhau**:

| | Loc | BG | recall | precision |
|---|---|---|---|---|
| chạy lâu hơn | **−0.029** | −0.007 | +0.003 | **+0.036** |
| thêm dữ liệu | +0.002 | **+0.017** | **+0.022** | −0.030 |

Tức **thời gian huấn luyện mua precision, dữ liệu mua recall** — và chính thời
gian huấn luyện mới là thứ sửa `Loc`, ngược hẳn điều tôi đã viết.

**Vì sao tôi không thấy:** cả hai cơ chế đều làm mAP tăng, nên mAP một mình
không phân biệt được. Tôi có phân tích lỗi theo Hoiem và vẫn sai, vì tôi so hai
run **khác nhau ở hai biến** rồi gán toàn bộ chênh lệch cho biến tôi đang quan
tâm. Phân tích lỗi chi tiết đến đâu cũng không cứu được một phép so lẫn biến.

**Kỷ luật:** trước khi gán nguyên nhân cho một biến, liệt kê **mọi** thứ khác
nhau giữa hai run — `iters`, `lr_step`, số ảnh, seed — rồi hỏi biến nào chưa
được giữ cố định. `results.json` đã ghi đủ `iters` và `n_train_imgs` để phát
hiện điều này ngay từ đầu; tôi chỉ không đọc chúng cạnh nhau.

Con số bộ xe (`Loc` 15.6% → 11.8%) **vẫn còn mang lỗ hổng này** — chưa chạy đối
chứng 1 200 ảnh × 40 000 iter cho bộ xe. Đã ghi cảnh báo trong README.

### Lỗ hổng ngân sách ở ablation stride: có thật nhưng vô hại

`fasterrcnn_vgg16_s8` chạy 12 000 iter so với 20 000 của s16. Chạy lại ở 20 000:
mAP@0.5 0.6584 → 0.6665 (s16: 0.6580), mAP@0.75 0.2319 → 0.2638. Kết luận "mAP@0.5
quá thô để thấy lợi ích của stride" **đứng vững**. Đây là trường hợp đáng nhớ
theo hướng ngược: tìm ra lẫn biến thì vẫn phải đo, chứ không được đoán là nó đã
làm sai kết luận.

## 2026-12-04 11:40: GPU chet vi driver bi nang cap, can reboot

Lo dem 4 (`run_night4.sh`) da soan xong nhung **chua chay duoc**. Khong phai loi code:

| | phien ban |
|---|---|
| module kernel dang nap (tu luc boot 29/11 09:57) | 580.178.04 |
| `libcuda` / `libnvidia-ml` userspace | 580.196.07 |

`unattended-upgrades` nang driver trong luc may dang chay, sau khi lo dem 3 ket
thuc luc 02:36. Hau qua: `nvidia-smi` bao "Driver/library version mismatch",
torch bao `CUDA error 804: forward compatibility was attempted on non supported HW`,
`torch.cuda.is_available()` tra `False`.

Da kiem tra truoc khi ket luan: `dkms status` = `nvidia/580.196.07,
7.0.0-44-generic: installed`, va `/lib/modules/7.0.0-44-generic/updates/dkms/nvidia.ko.zst`
co `version 580.196.07` + `vermagic 7.0.0-44-generic`. Tuc module moi da build
dung cho kernel dang chay -> **reboot thuong la du**, khong can cai lai gi.
(`nvidia-driver-550` con trong `dpkg -l` nhung la vo rong, chi co `/usr/share`.)

Khong go module nong duoc: `nvidia` co use count 35 va `nvidia_drm` dang ganh
man hinh.

**Sau khi reboot:**

```bash
cd "/home/minh/Documents/Study/Học sâu và ứng dụng/Project/rcnn-soict"
./run_night4.sh          # ~2.6 gio, co --resume nen ngat giua duong chay lai duoc
```

Script tu chot 2 tien de roi moi chiem GPU: (1) CUDA chay thuc su, (2)
`data/proposals_train_meta.json` va `data/annotations.json` khong bi ghi lai sau
khi `fasterrcnn_vgg16_s8_20k` huan luyen. Tien de (2) da dat luc soan
(meta 29/11 22:10 < run 03/12 23:59), va da luu
`data/proposals_train_meta.json.bak1200` lam moc cho cac doi chung sau.

**Lo nay tra loi gi:** `fasterrcnn_vgg16_s8_20k` (1200 anh, 20k) val 0.6665 ->
`fasterrcnn_vgg16_s8_all` (5392 anh, 40k) val 0.6968 dang lan hai bien, dung
confound ma ben bo nguoi vua phat hien. Doi chung `fasterrcnn_vgg16_s8_40k` =
1200 anh x 40000 iter. Neu ket qua lap lai ben nguoi (chay lau hon -> Loc giam,
precision tang; them du lieu -> recall tang, BG tang) thi do la phat hien manh
nhat cua muc 2.2.1 va go duoc canh bao ⚠️ con lai trong README.

## 2026-12-04 14:55: doi chung bo xe XONG — khong lap lai ket qua bo nguoi

`fasterrcnn_vgg16_s8_40k` (1200 anh x 40000 iter, lr_step 30000). Chay 12:17 ->
14:55, GPU dinh 3335/4096 MiB, khong OOM.

| stride 8, xe | val | test |
|---|---|---|
| 1200 x 20k | 0.6665 | 0.7964 |
| **1200 x 40k (doi chung)** | **0.6673** | **0.7925** |
| 5392 x 40k | 0.6968 | 0.8058 |

**Thoi gian huan luyen khong mua gi tren bo xe**: +0.0008 val, -0.0039 test.
Toan bo +0.0303 la do du lieu. Ben bo nguoi hieu ung chia 50/50.

Nguoc chieu o ca thanh phan loi:

| | Loc (xe) | Loc (nguoi) |
|---|---|---|
| chay lau hon | **+0.0063** (xau di) | **-0.0272** (tot len) |
| them du lieu | **-0.0124** (tot len) | **+0.0032** (dung yen) |

Tuc ket luan "chay lau hon sua Loc, du lieu mua recall" chi dung cho CrowdHuman.
Toi da suy rong no ra ca hai bo trong ban viet lai dem 03/12. README nay da
viet lai lan 3, khong con phat bieu co che chung.

Dau hieu bao hoa cua bo xe doc duoc o `det/anh`: 117.3 -> 81.7 khi tang iter,
mo hinh co lai dè dat hon ma khong chinh xac hon. Khop voi viec ban 12000 iter
chi kem ban 20000 iter +0.0081.

**Gia thuyet cho su khac nhau (CHUA DO):** SoICT chia theo camera nen 1200 ->
5392 anh la them GOC NHIN MOI (sua duoc Loc/Cls); CrowdHuman chia ngau nhien nen
1200 -> 4998 anh la them anh CUNG PHAN PHOI (chi mua recall). Kiem duoc bang
cach lay 5392 anh xe nhung gioi han trong dung so camera cua tap 1200.

**Con thieu dung 1 o:** `stride 16, xe, 1200 anh x 40000 iter` (~2.2 gio). Thieu
no thi hang stride 16 cua o 2x2 ben xe van lan bien, va tinh hiep luc stride x
du lieu chi xac nhan duoc tren bo nguoi. Da ghi ro trong README.

### Loi cua toi trong lo nay (khong phai loi code)

1. Theo doi nen dat bang `until ! pgrep -f 'run_night4\.sh'` — mau pgrep khop
   luon dong lenh cua chinh vong lap, nen no khong bao gio thoat. Run xong luc
   14:55 nhung Minh phai tu hoi luc 16:00 moi biet. Lan sau: loc PID cua chinh
   minh (`pgrep -f ... | grep -v $$`) hoac bam vao file (`[ -f runs/X/results.json ]`)
   thay vi bam vao ten tien trinh.
2. Lo dem 3 khong chay duoc luc 11:37 vi `unattended-upgrades` nang driver
   NVIDIA 580.178.04 -> 580.196.07 trong luc may dang chay. Reboot la xong. Neu
   gap `CUDA error 804` thi so `cat /proc/driver/nvidia/version` voi
   `nvidia-smi --version` truoc khi nghi den code.

## 2026-12-07: cham checkpoint da co len bo du lieu CUA NHOM (hust-traffic-cnt1)

Teammate xuat 685 anh co nhan tu video cong Tran Dai Nghia (Roboflow, COCO).
Dung `prep_hust.py` -> `data_hust_person` (classes ["person"], 21210 hop) va
`data_hust_veh` (classes 4 lop xe, 9342 hop, gop bicycle vao motorbike).
Khong huan luyen gi; khong checkpoint nao tung thay anh nao trong bo nay nen
dung ca 685 anh lam tap danh gia.

| tren 685 anh cua nhom | person | motorbike |
|---|---|---|
| YOLOv8m zero-shot 960 | **0.7798** | **0.6995** |
| YOLOv8m zero-shot 640 | 0.6968 | 0.5629 |
| Faster R-CNN cua toi | 0.4680 | 0.1255 |

### Con so 0.1255 KHONG phai diem cua mo hinh

Hinh hoc hop GT:

| | rong | cao | ty le cao/rong |
|---|---|---|---|
| SoICT motorbike (mo hinh hoc tu day) | 31 | 57 | **1.78** |
| nhom motorbike (dang cham) | 99 | 88 | **0.84** |

Hop SoICT bao CA NGUOI LAI; nhom gan nhan rieng xe va nguoi. Phan tich loi khop:
`Loc 39.0%`, **mAP@0.75 = 0.0006**. Mo hinh tim thay xe nhung hop khong bao gio
khop vi hai ben do hai vat khac nhau.

Chung minh bang `data_hust_veh_rider` (gop hop xe voi hop nguoi lai, 7976/9342
cap gop duoc): ty le cao/rong 0.84 -> 1.12, va **mAP 0.1255 -> 0.2421** ma khong
doi gi trong mo hinh. Phan con lai cua khoang cach la doi mien thuc: camera cua
nhom gan hon ~3 lan (hop 99x88 px so voi 31x57 px).

Phan ra:
- 0.806 tren test cua chinh SoICT
- 0.2421 tren bo cua nhom, quy uoc nhan tuong thich  <- doi mien THUC
- 0.1255 tren bo cua nhom, quy uoc cua nhom          <- cong them loi NHAN

### Ket luan thuc dung

YOLOv8m zero-shot o 960 dat 0.7798 / 0.6995 tren dung quy uoc nhan cua nhom,
khong can huan luyen. Thang vi dinh nghia COCO (motorcycle = cai xe, person =
nguoi) khop voi cach nhom gan nhan, va COCO co da dang goc nhin. Mo hinh cua
toi hoc tu MOT bo camera voi MOT quy uoc.

=> Module dem nen dung YOLOv8m @960. Day la de xuat dua tren so do tren dung
du lieu cua nhom, khong phai tren bo cong khai.

### Neu muon tinh chinh (chua chay)

`data_hust_*` hien co test = CA 685 anh, dung cho zero-shot nhung SAI cho tinh
chinh (480 anh train nam trong do). Phai dung cap thu muc thu hai:
train 480 / val 60 (chi v10, BO 25 anh v5 vi v5 co ca trong train) / test 120
(v6+v9, sach). Luc do canh bao v5 moi thanh van de thuc.
~242 ms/iter; 6000 iter = 12.5 luot/anh ~ 24 phut moi mo hinh.

## 2026-12-08: lo 4 huong, 00:17 -> 05:10, 0 buoc that bai

### P1. Loi NMS -- loi lon nhat ca dot, dao mot ket luan dau bang

`--nms-thr` mac dinh 0.3 (quy uoc R-CNN/Fast R-CNN) duoc ap cho ca CrowdHuman,
noi 55% hop GT chong nhau >0.3 => tran recall chi **72.2%**. Dong thoi
`yolo_eval.py` KHONG truyen `iou` cho `model.predict` nen YOLO an mac dinh
**0.7** cua ultralytics (tran 98.2%) -- gia tri do khong he duoc ghi vao
results.json, nen doc README ba lan khong thay.

Da sua: `yolo_eval.py` nhan `--nms-iou` (mac dinh 0.7, giu nguyen hanh vi cu)
va GHI no vao config. Chon nguong tren VAL roi cham TEST mot lan (`nms_sweep.py`).

| test, nguong chon tu val | moi | cu @0.3 | chenh |
|---|---|---|---|
| p_faster_s8_all (nms 0.6) | **0.6556** | 0.5600 | **+0.0956** |
| p_faster_s8_40k (0.6) | 0.6359 | 0.5405 | +0.0954 |
| p_faster_s16_all (0.5) | 0.5955 | 0.5101 | +0.0854 |
| p_fast_vgg16 (0.5) | 0.3285 | 0.2853 | +0.0432 |
| p_yolo_v8m (0.6) | 0.5738 | 0.5717 | +0.0021 |
| fasterrcnn_vgg16_s8_all (0.4) | 0.8060 | 0.8058 | **+0.0002** |

**Dao ket luan:** cau "YOLOv8m zero-shot hon Faster R-CNN tren bo nguoi"
(0.5717 vs 0.5600) la SAI. O nguong cong bang: **0.6556 vs 0.5738**, Faster
R-CNN hon +0.0818. Da sua trong README.

Hai dieu KHONG doi: (a) thu hang noi bo cac mo hinh cua toi giu nguyen
(s8_all > s8_40k > s8 > s16_all > s16_40k > s16), nen moi ket luan ve stride va
du lieu van dung; (b) bo xe +0.0002, dung nhu du doan tu tran recall 99.7% --
lan nay du doan DUNG va duoc do chu khong suy luan.

Nguong tot nhat khac nhau theo mo hinh (0.4-0.7), nen mot gia tri chung duy
nhat se sai cho vai mo hinh. Day la ly do phai quet thay vi chon mot so.

### P2-P6. Huan luyen tren bo du lieu cua nhom (480 train / 85 val / 120 test)

Test = v6+v9, khong video nao trung voi train. Val giu ca 85 anh ke ca 25 anh
v5 (xem data_hust_person_ft/GHICHU.md cho phep do ro ri va ly do).

| test 120 anh | person | motorbike |
|---|---|---|
| YOLOv8m @960 zero-shot | **0.7552** | 0.6555 |
| Faster R-CNN tu dau, 480 anh | 0.7006 | **0.6778** |
| Faster R-CNN tinh chinh tu checkpoint | 0.6800 | 0.6707 |
| Fast R-CNN tu dau | 0.2476 | 0.3410 |
| R-CNN AlexNet tu dau | 0.0656 | 0.1324 |

**Thu hang kien truc lap lai lan thu ba** (SoICT, CrowdHuman, gio la bo cua
nhom): Faster >> Fast >> R-CNN. Day la noi dung chinh cua muc 2.2.1 va gio da
do duoc tren video that cua nhom.

**YOLO thang o person (0.7552 vs 0.7006) nhung thua o motorbike (0.6555 vs
0.6778)** -- khop quy luat da rut: gia tri cua viec tu huan luyen ti le voi
khoang cach tới COCO. COCO rat manh ve nguoi; mat do xe may VN thi khong.

### LOI THIET KE CUA TOI TRONG LO NAY -- CHUA GIAI QUYET

Tu dau (0.7006/0.6778) hon tinh chinh (0.6800/0.6707). Nhung **phep so nay lan
bien**: tinh chinh chay `lr 1e-4`, tu dau chay `lr 1e-3`. Khac CA khoi tao VA
learning rate. KHONG duoc ket luan "chuyen giao am" tu so nay.

Can chay: tinh chinh lai o `lr 1e-3` (da soan `run_ft_lr.sh`, ~50 phut, 2 mo
hinh). Lenh bi permission classifier chan, dang cho Minh cho phep.

Day la lan thu ba trong mot tuan toi tu dung mot phep so lan bien, va lan nay
toi dung no vao thiet ke cua chinh minh ngay sau khi viet ba muc README canh bao
ve dung loi do. Quy tac "liet ke MOI khac biet truoc khi gan nhan nguyen nhan"
phai ap luc THIET KE thi nghiem, khong phai luc doc ket qua.

## 2026-12-08 12:28: go lan bien lr -- tinh chinh THANG, dao ket qua dem qua

| test | person | motorbike |
|---|---|---|
| tinh chinh, lr 1e-3 | **0.7537** | **0.7384** |
| tu dau, lr 1e-3 | 0.7006 | 0.6778 |
| tinh chinh, lr 1e-4 | 0.6800 | 0.6707 |

Toan bo "chuyen giao am" dem qua la do LEARNING RATE, khong do khoi tao. Khop
lr thi tinh chinh thang +0.053 (person) va +0.061 (motorbike).

Trong nhom tinh chinh, ha lr 1e-3 -> 1e-4 mat -0.074 / -0.068. Voi 6000 iter /
480 anh, lr thap khien mo hinh khong roi khoi checkpoint -- ma checkpoint do
mang quy uoc hop sai cho bai nay (SoICT: xe+nguoi lai, ty le 1.78; nhom: chi xe,
0.84). Quy uoc "tinh chinh thi ha lr 10 lan" KHONG phai luat.

Bang cuoi cung tren 120 anh test cua nhom:

| | person | motorbike |
|---|---|---|
| Faster R-CNN tinh chinh | **0.7537** | **0.7384** |
| YOLOv8m @960 zero-shot | 0.7552 | 0.6555 |
| Faster R-CNN tu dau | 0.7006 | 0.6778 |
| Fast R-CNN tu dau | 0.2476 | 0.3410 |
| R-CNN AlexNet | 0.0656 | 0.1324 |

person: bang nhau (chenh 0.0015 tren 120 anh = nhieu).
motorbike: tinh chinh hon +0.0829.

=> De xuat cho module dem: **Faster R-CNN tinh chinh** (runs/hust_ft_lr1e3_*).
Thay cho de xuat "dung YOLOv8m @960" hom 07/12 -- de xuat do dua tren bang luc
chua co mo hinh tinh chinh dung lr.

### Bai hoc khac ba lan truoc

Lan nay DU DOAN BAN DAU CUA TOI DUNG, phep do moi sai. Mot thi nghiem lan bien
khong chi che ket qua that -- no CHE RA mot ket qua bat ngo kem san mot loi giai
thich nghe rat hop ly (toi da gan viet ra "chuyen giao am vi quy uoc hop lech").
Neu khong chay bu, do se thanh mot muc trong bao cao.

## 2026-12-09: mAP@0.75 dao de xuat -- YOLO thang ca hai lop

Minh hoi "luc train co augment khong, kia la mAP50 a". Hai cau tra loi:

**Augment: CHI horizontal flip p=0.5** (`flip=True` mac dinh o ca ba model --
faster_rcnn.py:362, fast_rcnn.py:105, rcnn.py:105). Khong color/scale jitter,
khong rotation, khong mosaic. Dung nhu bai bao goc, nhung rat it so voi chuan
hien nay -- va bo cua nhom chi co 480 anh train, nen augment manh hon la mot
don re CHUA THU.

**Dung, moi so trong moi bang la mAP@0.5** (`iou_thr` mac dinh 0.5, co ghi
trong config). mAP@0.75 chi do error_analysis.py tinh, va toi CHUA chay no cho
cac run tren bo cua nhom khi dua ra de xuat.

Chay roi thi de xuat DAO. Cung 120 anh test:

| person | mAP@0.5 | mAP@0.75 |
|---|---|---|
| YOLOv8m @960 zero-shot | 0.7552 | **0.5181** |
| Faster R-CNN tinh chinh | 0.7537 | 0.3268 |

| motorbike | mAP@0.5 | mAP@0.75 |
|---|---|---|
| YOLOv8m @960 zero-shot | 0.6555 | **0.3958** |
| Faster R-CNN tinh chinh | **0.7384** | 0.3220 |

O nguong nghiem YOLO thang CA HAI lop, ke ca motorbike noi ta hon +0.083 o
mAP@0.5. Chenh o person la +0.191.

Mo hinh cua toi TIM THAY vat ngang YOLO nhung KHOANH HOP long hon han. `Loc`
10.8-15.0%, IoU cua TP chi ~0.745. YOLOv8 co FPN + DFL loss + huan luyen tren
luong du lieu lon hon rat nhieu voi augment manh; ta co VGG16 stride 8, flip-only,
480 anh.

=> **De xuat cho module dem: YOLOv8m @960.** Dao lai de xuat "Faster R-CNN tinh
chinh" hom 08/12, vi hom do toi chi xem mAP@0.5.

### Loi cua toi

Toi da viet BA muc trong README rang mAP@0.5 qua tho de thay chat luong dinh vi
(ablation stride: +0.0085 o 0.5 nhung +0.0662 o 0.75), roi dua ra khuyen nghi
quan trong nhat chi bang mAP@0.5. Bai hoc da ghi khong tu dong duoc ap dung --
phai co buoc kiem bat buoc, khong phai tri nho.

### Con thieu, va day moi la thuoc do dung

Ca mAP@0.5 lan mAP@0.75 deu KHONG phai thuoc do cua bai toan. Bai toan la DEM
so luot qua vach. Thuoc do that la sai so dem tren video co nhan. Chua ai do.
Hai mo hinh co the xep hang khac han theo thuoc do do, vi dem con phu thuoc
tracking va on dinh hop qua cac frame, khong chi dinh vi tung frame.

## 2026-12-09 20:22: o 2x2 augment -- augment KHONG giai thich khoang cach voi YOLO

Minh duyet "dung augment di, train tu checkpoint, train tu dau luon". Da chay
`run_aug.sh`: 4 run, 18:31 -> 20:22, 0 buoc that bai. Moi tham so giu y nguyen
nhu cac run khong-augment, chi them `--aug` -- lan nay thiet ke khong lan bien
ngay tu dau thay vi phat hien sau (xem muc 08/12 12:28).

Augment da cai (`faster_rcnn.py`, mac dinh TAT): multi-scale 4 muc
(450x800 / 540x960 / 630x1120 / 750x1333), photometric HSV 0.015/0.7/0.4 kieu
ultralytics, translate 0.1 voi borderValue 114, flip 0.5. KHONG mosaic (phai
viet lai pipeline ghep 4 anh), KHONG rotation (chinh du an nay da loai anh dem
SoICT vi no).

### Ket qua: 4 o, hieu ung be va doi dau

| o (test 120 anh) | mAP@0.5 khong-aug -> aug | delta | mAP@0.75 khong-aug -> aug | delta |
|---|---|---|---|---|
| person, tinh chinh | 0.7537 -> 0.7474 | **-0.0063** | 0.3268 -> 0.3363 | **+0.0095** |
| person, tu dau     | 0.7006 -> 0.6881 | **-0.0125** | 0.2685 -> 0.2777 | **+0.0092** |
| motorbike, tinh chinh | 0.7384 -> 0.7545 | **+0.0161** | 0.3220 -> 0.3424 | **+0.0204** |
| motorbike, tu dau  | 0.6778 -> 0.7103 | **+0.0325** | 0.2762 -> 0.2659 | **-0.0103** |

Trung binh 4 o: +0.0075 o mAP@0.5, +0.0072 o mAP@0.75. Tang 3/4 o o nguong
nghiem, tang 2/4 o o nguong long.

### Tra loi cau hoi dat ra trong header script

Gia thuyet dang kiem: "YOLO hon ta +0.191 mAP@0.75 o person. Bao nhieu phan la
do augment chu khong do kien truc?"

**Khoang 5%.** Augment mua +0.0095 tren 0.1913 chenh lech. Sau augment van con
0.1818. Tren motorbike kha hon -- dong +0.0204 tren 0.0738, tuc 28% -- nhung o
day diem goc da gan hon nhieu.

Bang chung sat nhat khong phai mAP ma la **IoU trung binh cua TP**:

| | IoU cua TP |
|---|---|
| YOLOv8m @960 zero-shot (person) | **0.843** |
| Faster R-CNN tinh chinh, khong augment | 0.747 |
| Faster R-CNN tinh chinh, CO augment | 0.750 |

Augment nhich do khit cua hop len **+0.003**. Khoang cach 0.093 voi YOLO gan nhu
khong he giam. Vay phan con lai khong nam o augment -- no nam o FPN, o DFL loss
cho hoi quy hop, va o luong du lieu tien huan luyen. Do la khac biet KIEN TRUC
va DU LIEU, dung nghia.

### Thu hang thay doi mot cho

`hust_ft_aug_veh` gio la **run tot nhat ca dot tren bo cua nhom**: 0.7545 @0.5 va
0.3424 @0.75, thang ca mAP@0.5 lan mAP@0.75 so voi moi run Faster R-CNN khac.
Tren motorbike no hon YOLO +0.099 o mAP@0.5 (0.7545 vs 0.6555) nhung van kem
-0.053 o mAP@0.75.

**De xuat cho module dem KHONG doi: YOLOv8m @960.** O nguong nghiem YOLO van
thang ca hai lop (person +0.182, motorbike +0.053).

### Hai dieu phai noi ro, khong duoc im

1. **Hieu ung nay o muc nhieu.** Test chi 120 anh. Cac delta +-0.01 khong phan
   biet duoc voi dao dong ngau nhien tu seed. Toi khong chay nhieu seed. Ket
   luan an toan duy nhat: augment KHONG mua duoc nhieu, chu khong phai "augment
   lam giam mAP@0.5 o person".
2. **Ngan sach iteration giu nguyen, va dieu do co the bat loi cho augment.**
   Augment lam bai toan kho hon nen thuong can NHIEU iteration hon moi an. Toi
   co tinh giu 6000 (tu dau) / 46000 (tinh chinh) de khong lan bien thoi gian --
   nhung the thi con so nay la "augment o ngan sach bang nhau", khong phai
   "augment da hoi tu". Muon biet thi phai chay tu dau 12000 iter co va khong
   augment. Chua chay.

### Da sua de khong lap lai loi hom nay

`faster_rcnn.py` gio **ghi `mAP75` va `AP75` vao `results.json` o moi lan cham**,
kem dong in nhac. Hom nay toi dua ra khuyen nghi quan trong nhat cua du an chi
bang mAP@0.5 -- dung thuoc do ma chinh README da ba lan noi la qua tho. Bai hoc
ghi trong tai lieu khong tu dong duoc ap dung; no phai nam trong code.

Cac run cu (truoc 09/12) khong co `mAP75` trong `results.json` -> hien `nan` o
bang tong. So @0.75 cua chung lay tu `error_analysis.py`, no tu tinh.

### Smoke test bat 2 loi truoc khi ton GPU

1. `np.clip(b[:, [0,2]], 0, w-1, out=b[:, [0,2]])` **khong co tac dung**:
   `b[:, [0,2]]` la advanced indexing nen tra ve BAN SAO, `out=` ghi vao ban sao
   roi bo di. Hop bi translate ra ngoai anh ma khong bao gio bi cat -- 41 ca
   trong 200 mau. Phai clip tung cot. Neu khong kiem thi da huan luyen 2 gio
   tren nhan sai.
2. **Multi-scale gan nhu vo hieu**: anh 1920x1080 nen `max_size=1000` moi la
   rang buoc chu khong phai `short`; short 576/672/800 deu bi ep ve cung kich
   thuoc, chi con 2 muc that. Da cho `max_size` gian theo `short` (giu ti le
   0.6) -> 4 kich thuoc that. Muc lon nhat nhieu hon 1.8 lan pixel, nen da chay
   thu 60 iter: dinh VRAM 2.67/3.68 GiB, 283 ms/iter -- an toan.

### Tien ich moi

`runs/hust_yolo_ft_person` va `runs/hust_yolo_ft_veh` la hardlink cua
`runs/nms/hust_yolo_*__test__nms0.{4,5}` (YOLO o nguong NMS chon tren val).
Can vi `error_analysis.py` quet `runs/<mau>/dets_*.npz` khong de quy, nen run
nam trong `runs/nms/` khong vao bang duoc.

## 2026-12-11: nhom gan nhan them, va phat hien XUNG DOT QUY UOC NHAN

Minh dua link https://universe.roboflow.com/le-quang-phuc/hust-traffic-cnt1/ va
hoi "hinh nhu can phan biet 3 doi tuong person, motorbike, bicycle".

Khong fetch duoc trang Roboflow (403 voi moi truy cap tu dong, va can tai khoan
cua nhom) -> **ban export moi chua co tren may**. Tren dia chi co
`~/Downloads/hust-traffic-cnt1.v1i.coco.zip` (v1, tai 07/12 23:26).

### v1 DA co 3 lop -- toi gop bicycle vao motorbike co y

| lop | #hop | % | h/w trung vi | canh ngan | #anh |
|---|---|---|---|---|---|
| person | 21210 | 69.4% | 1.94 | 54px | 685 |
| motorbike | 9167 | 30.0% | **0.84** | 80px | 672 |
| bicycle | **175** | **0.6%** | **0.85** | 82px | 134 |

Train chi co **73 hop bicycle**. Va bicycle voi motorbike **khong phan biet
duoc bang hinh hoc**: h/w 0.85 vs 0.84, canh ngan 82px vs 80px, dien tich 8667
vs 8449 px^2. Dau hieu duy nhat la ket cau ben trong mot hop ~80px.

Ba ly do khong tach:
1. 73 hop khong du hoc mot lop fine-grained.
2. mAP binh quan **deu** theo lop. Mot lop AP ~0.1 keo mAP tu 0.75 xuong ~0.53
   du no chiem 0.6% du lieu. Con so dau bang sut 0.22 vi mot lop ben le.
3. AP(bicycle) tren test uoc luong tu **59 hop** -> sai so lon hon ca hieu ung
   cua moi thay doi mo hinh do duoc ca dot (±0.01-0.03).

Da them `prep_hust.py <dir> --3c` -> `data_hust_3c` cho khi can, khong mac dinh.

### VAN DE LON HON: v1 nguoc quy uoc cua chinh nhom

`~/Downloads/labeling_guide.md` (tai lieu nhom, 07/12 20:15) khai **5 lop**:
`person, bicycle, motorbike, car, large_vehicle`, va quy uoc ro rang:

> "Nguoi ngoi tren xe may hoac xe dap **KHONG** co box `person` rieng. Chi co
> mot box xe bao ca nguoi."

v1 lam **nguoc lai**, do duoc bang so:

- h/w trung vi hop xe **0.84** -> hop chi bao chiec xe (SoICT bao ca nguoi: 1.78)
- **45.6%** hop person (9664/21210) nam >30% trong mot hop xe
- **83.4%** hop xe co >=1 hop person chong len
- ty le person/xe = **2.27**
- **khong co `car`, khong co `large_vehicle`** -> moi o to trong anh la nen
  khong nhan, tuc day mo hinh triet tieu o to

v1 rat co the la **nhan may gan san chua sua**: guide liet ke dung cac loi nay
("nguoi lai con box person thua", "box motorbike chi bao mot phan xe").

Hau qua: neu ban moi theo guide thi **moi so da cham tren bo nhom phai cham
lai**, khong chi doi nhan lop. Lop person mat toan bo nguoi lai (~45% hop);
hop motorbike cao gan gap doi. Day la dung loai loi da lam mAP@0.75 cua
`hust_faster_s8_all` sut ve **0.0006** -- so sai ma khong he bao loi.

### Cong cu moi: `check_labels.py`

Chay doc lap, khong GPU, khong phu thuoc du an, doc ca COCO va YOLOv8 (guide bao
nhom xuat YOLOv8), nhan zip hoac thu muc. In: danh sach lop + so hop + h/w +
canh ngan moi lop, ty le person-nam-tren-xe, va **tu canh bao** quy uoc nao dang
dung. Phai chay no truoc moi export moi.

Ly do co file nay: toi da phat hien lech quy uoc SoICT/nhom hom 07/12 bang tay,
sau khi da cham xong va dua ra so. Giờ no la mot lenh.

### Chan: chua co du lieu moi

Roboflow 403 moi truy cap tu dong. Minh phai tu Generate version (Preprocessing:
bo het, Augmentation: khong co -- dung nhu guide) va tai zip ve. Cho vao mot thu
muc rong rieng. Sau do: `check_labels.py <zip>` truoc, roi moi quyet dinh so lop.

### Quyet dinh dang cho Minh / nhom chot

1. Quy uoc nao la that: rider trong box xe (guide) hay box person rieng (v1)?
2. Bai toan co BAT BUOC dem xe dap rieng, hay bicycle gop vao "xe hai banh"?
3. 5 lop (co car, large_vehicle) hay 3 lop? Mo hinh SoICT cua ta la 4 lop
   motorbike/car/bus/truck -- `large_vehicle` gop bus+truck lai.
4. Mot mo hinh 3-5 lop chung, hay giu hai mo hinh rieng (1 lop person + 4 lop xe)?
   Mot mo hinh chung sach hon va la cach ca nhom dang lam, nhung
   `net.load_state_dict` dang strict nen **khong --resume duoc** khi so lop doi
   -> can them `--init-from` bo qua khoa cua dau phan lop, hoac train tu dau.

## 2026-12-11 01:35: v2 (1175 anh) -- TRON HAI QUY UOC NHAN, va lo dem 5

Minh tai duoc `~/Downloads/hust-traffic-cnt1.v2i.coco.zip` (189 MB, COCO,
preprocessing bo het, augmentation khong co -- dung yeu cau). Da giai nen vao
thu muc rong rieng `../_src_hust_v2/`.

### v1 la tap con NGUYEN VEN cua v2

So tung anh: **685/685 anh cu con nguyen, so hop moi lop KHONG DOI mot anh nao,
split KHONG DOI** (test->test 120, train->train 480, valid->valid 85). v2 =
v1 + 490 anh moi. Nen moi so da do tu truoc van so duoc, khong phai cham lai.

### Phat hien chinh: hai quy uoc nhan, chia theo video

`check_labels.py` + h/w hop xe theo tung video:

| quy uoc | video | h/w hop xe | so anh |
|---|---|---|---|
| A — hop chi bao CHIEC XE | v1-v10, v12, v13, v14 | 0.66-0.93 | 885 |
| B — hop bao CA NGUOI LAI (dung guide) | **v11, v15, v16** | **1.52 / 1.63 / 1.55** | 290 |

Cach biet 0.93 vs 1.52 khong the lan: xe may + nguoi lai thi cao hon rong, xe
tran thi rong hon cao. Doi chieu: SoICT-24 la 1.78 (bao ca nguoi).

Ba dieu quan trong:

1. **TEST (320 anh) thuan quy uoc A.** `prep_hust_v2.py` co assert cung: thay
   anh quy uoc B trong test thi dung han, khong train. Thuoc do khong bi tron.
2. **120 anh test cu la tap con cua 320 anh test moi**, con du ca 120 -> cham
   lai rieng tren dung 120 anh do thi so sanh truc tiep duoc voi moi so cu.
   Test to hon 2.7 lan -> nhieu giam han; cac delta ±0.01 cua lo 09/12 truoc day
   khong phan biet duoc voi nhieu, gio thi co the.
3. **TOAN BO 220 anh train moi va 70 anh val moi deu la quy uoc B.** Tuc du lieu
   train moi khong dung truc tiep duoc: no day mot dinh nghia hop khac, trong
   khi test cham theo dinh nghia cu.

Khong chuyen B -> A duoc (tu hop bao ca nguoi khong suy lai duoc hop xe tran).
Chuyen A -> B thi duoc bang union voi hop nguoi lai, nhung se phai lam voi CA
test -> nhan test thanh tong hop. Khong lam: nhan test khong duoc la do suy ra.

### Thiet ke: hai nhanh, test giong nhau tung anh

| nhanh | train | val | test | bicycle train |
|---|---|---|---|---|
| `_a` (chi quy uoc A) | 480 | 85 | 320 | **73 hop** |
| `_all` (tron ca hai) | 700 | 155 | 320 | **688 hop** |

Khac biet duy nhat la 290 anh quy uoc B. So iter BANG NHAU -> day la "ngan sach
iteration bang nhau", KHONG phai "da hoi tu"; nhanh `_all` nhieu anh hon nen it
luot/anh hon. Phai ghi dung nhu vay.

**Va day la cho cau hoi 3 lop cua Minh ngoat lai:** toan bo nhan bicycle moi nam
trong 3 video quy uoc B. Nhanh `_a` chi co 73 hop bicycle train (y nguyen nhu
v1), nhanh `_all` co 688. Nen lop bicycle CHI hoc duoc neu nhan ca du lieu quy
uoc B. Hai cau hoi hoa ra la mot.

### Lo dem 5 (`run_night5.sh`), chay 01:35, han 05:50

8 run x ~30 phut. `--aug`, lr 1e-3, moi tham so khac giu y nguyen nhu lo 09/12.
`room()` dung truoc han thay vi de bi cat giua run (run bi cat khong co
results.json nen lan sau chay lai tu dau, mat ca 30 phut). `have()` bo qua run
da xong.

P1 quy uoc, tinh chinh tu checkpoint SoICT:
`v2_ft_person_all`, `v2_ft_person_a`, `v2_ft_veh_all`, `v2_ft_veh_a`
P2 tu dau: `v2_scratch_person_all`, `v2_scratch_veh_all`
P3 3 lop (tu dau -- dau phan lop doi kich thuoc nen khong --resume duoc):
`v2_scratch_3c_all`, `v2_scratch_3c_a`

Bang tong ket cham CA tren 320 anh va tren dung 120 anh cu (tu `dets_test.npz`,
khong ton GPU). Da thu khoi do trua tren `hust_ft_aug_person`: ra dung
0.7474 / 0.3363 nhu da biet.

### Smoke test truoc khi chay

20 iter tren `dv2_3c_all`: doc dung 3 lop tu splits.json, augment bat, 700 anh
train, eval 155 anh val, 69 ms/anh (-> test 320 anh chi ~22 s). Khong co loi
so lop.

### Van con thieu trong v2

**Khong co `car`, khong co `large_vehicle`** du guide khai 5 lop. Moi o to trong
anh la nen khong nhan -> dang day mo hinh triet tieu o to. Phai bao nhom.

## 2026-12-11 14:17: lo 8 run XONG. San nhieu do duoc, va cau hoi quy uoc co loi giai

Lo bi tat 01:57 vi het RAM (3126 tien trinh `docker system dial-stdio` giu
21.4 GB, khong phai viec train). Chay lai 11:20 -> 14:17, 8/8 run, 0 that bai.

**Loi cua toi trong script**: `DEADLINE=$(date -d 'today 05:50')` la moc gio
TUYET DOI. Chay lai luc 11:19 thi `room()` se tu choi ca 7 run con lai roi bao
"XONG (0 buoc that bai)" -- script bao thanh cong ma khong lam gi. Da doi sang
ngan sach theo gio ke tu luc chay (`BUDGET_H`, mac dinh 4).

### 1. SAN NHIEU -- con so quan trong nhat ca dot

`v2_ft_person_a` va `hust_ft_aug_person` co CUNG 480 anh train, CUNG val 85,
CUNG moi tham so. Khac biet duy nhat: lan tung ngau nhien. Cham tren cung 120 anh:

| | mAP@0.5 | mAP@0.75 |
|---|---|---|
| person: hai run giong nhau hoan toan | 0.7474 vs 0.7406 | 0.3363 vs 0.3285 |
| | **lech 0.0068** | **lech 0.0079** |
| veh: hai run giong nhau hoan toan | 0.7567 vs 0.7545 | 0.3402 vs 0.3424 |
| | **lech 0.0022** | **lech 0.0022** |

=> Lap lai mot run y nguyen lech **0.002-0.008**. Day la thuoc do toi thieu-
can-vuot. Hai cap, khong phai do lech chuan tu nhieu seed, nen dung lam chan
duoi chu khong phai uoc luong day du.

**Ap vao lo augment 09/12, va no doi cach doc:**

| o | delta augment @0.75 | so voi san nhieu |
|---|---|---|
| person tinh chinh | +0.0095 | ~ bang nhieu, KHONG ket luan duoc |
| person tu dau | +0.0092 | ~ bang nhieu, KHONG ket luan duoc |
| motorbike tinh chinh | +0.0204 | ~2.6x nhieu, co the thuc |
| motorbike tu dau | -0.0103 | ~ bang nhieu |

Toi da viet "hieu ung nay o muc nhieu" nhung luc do chua do nhieu -- gio co so.
Ket luan 09/12 ("augment chi giai thich ~5% khoang cach voi YOLO") van dung,
nhung ly do manh hon: +0.0095 khong phan biet duoc voi 0.

### 2. Quy uoc tron vao: KHONG anh huong gi do duoc

Tinh chinh + augment, test GIONG NHAU tung anh. Cham tren 120 anh cu:

| | A (480 anh) | ALL (700 anh, +220 quy uoc B) | delta |
|---|---|---|---|
| person @0.5 / @0.75 | 0.7406 / 0.3285 | 0.7449 / 0.3368 | +0.0043 / +0.0083 |
| motorbike @0.5 / @0.75 | 0.7567 / 0.3402 | 0.7533 / 0.3296 | **-0.0034 / -0.0106** |

Tren 320 anh: person +0.0028/+0.0030, motorbike -0.0027/-0.0085. Cung mot buc
tranh: **do lon <= san nhieu, VA dau NGUOC nhau giua hai lop**. Hai dau nguoc
nhau la bang chung manh hon ca do lon nho: neu co co che thuc thi no phai cung
dau.

=> 290 anh quy uoc B khong hai, cung khong loi, cho person va motorbike.

### 3. Nhung voi lop bicycle thi no la TOAN BO van de

`v2_scratch_3c_*`, 3 lop, tu dau, test 320 anh:

| lop | A (bicycle train **73** hop) | ALL (bicycle train **688** hop) | delta |
|---|---|---|---|
| person | 0.6950 | 0.6903 | -0.0047 |
| motorbike | 0.7266 | 0.7191 | -0.0075 |
| **bicycle** | **0.0243** | **0.2784** | **+0.2541 (x11.5)** |
| mAP | 0.4820 | 0.5626 | +0.0806 |

Chinh xac nhu du doan tu truoc khi chay: 290 anh quy uoc B khong doi gi o
person/motorbike (ca hai trong san nhieu) va la **ly do duy nhat** lop bicycle
ton tai. 0.0243 la "khong hoat dong"; 0.2784 la "hoat dong kem".

### 4. Cai gia cua mo hinh 3 lop chung

| | AP@0.5 rieng | AP@0.5 trong mo hinh 3 lop | gia |
|---|---|---|---|
| person (tu dau, ALL) | 0.7196 | 0.6903 | -0.0293 |
| motorbike (tu dau, ALL) | 0.7453 | 0.7191 | -0.0262 |

~0.03 moi lop, tren san nhieu nen la that. Cong them: `Cls` **2.5%** -- lan dau
tien loai loi nay khac 0 trong ca du an, dung la bicycle<->motorbike lan nhau,
dung nhu hinh hoc da bao (h/w 0.85 vs 0.84).

Va cai bay mAP da xay ra dung nhu canh bao: mAP 3 lop 0.5626 trong nhu tham hoa
so 0.72-0.75, nhung person 0.6903 / motorbike 0.7191 gan nhu khong kem. Toan bo
cu sut la do lop bicycle keo trung binh. **Bao cao mo hinh 3 lop PHAI kem AP
tung lop, khong duoc chi mAP.**

### 5. Tinh chinh > tu dau, lan thu tu

test 320: person 0.7770 vs 0.7196 (+0.0574); motorbike 0.7667 vs 0.7453 (+0.0214).

### 6. Run tot nhat ca du an

`v2_ft_veh_a`: 0.7694 @0.5 va **0.3846 @0.75** tren 320 anh -- mAP@0.75 cao nhat
tu dau den gio cua phia ta. `v2_ft_person_all`: 0.7770 / 0.3597.

De xuat module dem **khong doi: YOLOv8m @960**. Tren 120 anh (cho duy nhat so
duoc) YOLO van hon: person 0.5181 vs 0.3368 (+0.1813), motorbike 0.3958 vs
0.3402 (+0.0556) o mAP@0.75.

### Luu y khi doc so

Test 320 anh cho diem CAO HON 120 anh tren cung checkpoint (vd 0.7770 vs
0.7449). Khong phai mo hinh tot hon -- 200 anh moi (v12/v13/v14) de hon v6+v9.
Moi so so voi truoc 11/12 phai cham tren 120 anh cu; so tren 320 chi dung de so
cac run moi voi nhau. Bang tong ket trong `run_night5.sh` in ca hai.

### Chua lam

- YOLOv8 chua cham tren 320 anh moi -> bang so sanh voi YOLO van dua tren 120 anh.
- Thuoc do thuc cua bai toan (sai so DEM tren video co nhan) van chua ai do.
- v2 van **thieu `car` va `large_vehicle`** du guide khai 5 lop.

## 2026-12-11 18:32: bảng benchmark 3 lớp XONG (6 run, 0 thất bại, 15:57→18:32)

Minh chốt 3 lớp cho báo cáo. Dựng lại đúng bảng kiến trúc của mục 2.2.1 nhưng
với `person` / `motorbike` / `bicycle`, trên `dv2_3c_all` (700 train / 155 val /
**320 test giữ nguyên ở mọi dòng**).

### Lỗi phải sửa trước khi chạy

`yolo_eval.py` chọn bảng ánh xạ bằng `MAP_PERSON if CLASSES == ["person"] else
MAP_VEHICLE`. Bộ 3 lớp rơi vào `MAP_VEHICLE` → COCO `bicycle` bị gộp vào
`motorbike` (đúng cho bảng 2 lớp, sai hẳn ở đây) và COCO `person` không có
trong bảng → AP(person) = 0. Nó sẽ chạy trót lọt và in một con số vô nghĩa.
Thêm `MAP_3C = {0: person, 3: motorbike, 1: bicycle}`; COCO có sẵn cả ba lớp.

**Hệ quả:** dòng YOLO ở bảng 3 lớp KHÔNG so trực tiếp được với dòng YOLO ở bảng
2 lớp — cùng một hộp xe đạp, trước tính là `motorbike` đúng, giờ tính là
`bicycle`. Hai bảng là hai luật chấm, chưa kể hai tập test (320 vs 120).

### Bảng, test 320 ảnh

| | person | motorbike | bicycle | mAP@.5 | mAP@.75 |
|---|---|---|---|---|---|
| YOLOv8m @960, NMS 0.5 (chọn trên val) | **0.8235** | 0.7427 | **0.4777** | **0.6813** | 0.5047 |
| YOLOv8m @960, NMS 0.7 (mặc định) | 0.7850 | 0.7116 | 0.4720 | 0.6562 | **0.5186** |
| Faster R-CNN 3c tinh chỉnh từ SoICT | 0.7580 | **0.7732** | 0.2246 | 0.5853 | 0.2194 |
| Faster R-CNN 3c tinh chỉnh từ CrowdHuman | 0.7660 | 0.7521 | 0.1756 | 0.5646 | 0.2108 |
| Faster R-CNN 3c từ đầu (ALL) | 0.6903 | 0.7191 | **0.2784** | 0.5626 | 0.1869 |
| YOLOv8m @640, NMS 0.7 | 0.7064 | 0.5620 | 0.2162 | 0.4949 | 0.3271 |
| Faster R-CNN 3c từ đầu (chỉ quy ước A) | 0.6950 | 0.7266 | 0.0243 | 0.4820 | 0.1670 |
| Fast R-CNN 3c từ đầu | 0.3074 | 0.4246 | 0.0469 | 0.2596 | 0.0282 |
| R-CNN AlexNet 3c từ đầu | 0.0807 | 0.1420 | 0.0940 | 0.1056 | 0.0260 |

### Tinh chỉnh thắng ở hai lớp lớn, THUA ở lớp nhỏ

Lần nhân bản thứ **năm** của "tinh chỉnh > từ đầu" — nhưng lần đầu nó không
thắng toàn bộ:

| so với `v2_scratch_3c_all` | person | motorbike | bicycle | mAP |
|---|---|---|---|---|
| ft từ SoICT | +0.0677 | +0.0541 | **−0.0538** | +0.0227 |
| ft từ CrowdHuman | +0.0757 | +0.0330 | **−0.1028** | +0.0020 |

**Bẫy mAP chạy theo chiều ngược lại.** `v2_ft_3c_all_person` hơn bản từ đầu
+0.076 ở person và +0.033 ở motorbike — cả hai trên sàn nhiễu 0.002–0.008, tức
là thật — nhưng mAP chỉ hơn **+0.0020**, tức là KHÔNG đo được. Lý do duy nhất
là bicycle −0.103. Báo cáo chỉ nhìn mAP sẽ kết luận "tinh chỉnh vô dụng ở bài 3
lớp", trong khi sự thật là "tinh chỉnh tốt hơn rõ ở 29 715 trong 29 825 hộp GT
và tệ hơn ở 110 hộp còn lại".

### Hộp bicycle bị đoán thành gì (110 hộp GT, test 320)

Dự đoán điểm cao nhất có IoU ≥ 0.5 với từng hộp GT bicycle:

| | →person | →motorbike | →bicycle | không hộp nào khớp |
|---|---|---|---|---|
| từ đầu | 3.6% | 52.7% | **12.7%** | 30.9% |
| ft từ SoICT | 3.6% | **62.7%** | 6.4% | 27.3% |
| ft từ CrowdHuman | 2.7% | **62.7%** | 7.3% | 27.3% |
| YOLOv8m @960 | 0.9% | 27.3% | **52.7%** | 19.1% |

Hai mô hình tinh chỉnh **tìm được hộp tốt hơn** (72.7% khớp so với 69.1% của
bản từ đầu) nhưng gọi tên sai nhiều hơn. Lỗi không nằm ở RPN, nằm ở đầu phân
loại.

**Giả thuyết của tôi bị số liệu bác bỏ.** Tôi đoán cơ chế là SoICT GỘP bicycle
vào motorbike nên đặc trưng chuyển sang đẩy bicycle → motorbike. Nếu đúng thì
bản tinh chỉnh từ CrowdHuman (không có một chiếc xe nào trong miền đó) phải
khác. Nó cho **đúng 62.7%**, y hệt. Nên cơ chế không phải là quy ước nhãn của
miền nguồn, mà chung hơn: đặc trưng tốt làm hai lớp lớn học nhanh hơn, và đầu
phân loại mới tinh với 688 hộp bicycle trong 6000 iter bị lớp áp đảo kéo theo.
Chưa tách được điều này khỏi "chỉ là lr/ngân sách" — cần một run tinh chỉnh với
trọng số lớp hoặc lr riêng cho đầu ra mới nói chắc.

### R-CNN và Fast R-CNN: trần nằm ở proposal

Selective Search trên `dv2_3c_all` (mặc định `fast`/480/12/0.2–5.0/256/12000,
trùng tham số cache cũ nên hộp mới và hộp cũ đồng nhất):

| split | ảnh | prop/ảnh | recall@0.5 | recall@0.7 |
|---|---|---|---|---|
| train | 700 | 6723 | 0.9394 | 0.4863 |
| val | 155 | 7879 | 0.9249 | 0.4379 |
| test | 320 | 6968 | **0.9298** | **0.4371** |

recall@0.5 theo lớp trên test: person 0.9189, motorbike 0.9567, **bicycle
0.8818** (97/110).

Đây là lời giải thích gọn cho hai dòng chót: **recall@0.7 chỉ 0.4371**, nên
mAP@0.75 của Fast R-CNN (0.0282) và R-CNN (0.0260) bị chặn bởi chính hộp đề
xuất, không phải bởi bộ phân loại. Bảng lỗi khớp: Fast R-CNN `Loc` 28.5% +
`BG` 28.0%; R-CNN `BG` **69.8%** với 274 det/ảnh.

R-CNN còn một ví dụ nữa của bẫy mAP, lần này ở đáy bảng: AP(bicycle) 0.0940
**cao hơn** AP(person) 0.0807. Không phải nó nhận xe đạp giỏi — nó dự đoán bừa
đủ nhiều để vài hộp trong 110 hộp lọt, trong khi 9330 hộp person thì tỉ lệ lọt
thấp hơn.

### Ngưỡng NMS cho YOLO

Chọn trên val như bảng 2 lớp, không để mặc định 0.7 của ultralytics:
val mAP 0.4 → 0.6308, **0.5 → 0.6318**, 0.7 → 0.6029. Chênh 0.4 vs 0.5 là
0.0010, dưới sàn nhiễu; cái thật là so với 0.7.

Trên test, NMS 0.5 đổi một thứ lấy một thứ: mAP@0.5 **0.6813** (hơn +0.0251)
nhưng mAP@0.75 **0.5047** (kém −0.0139). `Dup` tụt 12.4% → 2.4% và `Loc` tăng
12.1% → 16.4%. NMS gắt hơn dọn trùng lặp (được ở ngưỡng lỏng) nhưng đôi khi bỏ
đúng cái hộp khít nhất (mất ở ngưỡng gắt). **Báo cáo phải ghi rõ ngưỡng NMS
cạnh mỗi dòng YOLO**, nếu không hai dòng cùng tên mô hình lại chấm theo hai
luật.

### Code mới

- `seed_ckpt.py` — `--resume` gọi `load_state_dict` nghiêm ngặt, checkpoint
  CrowdHuman có đầu ra 2 lớp và SoICT có 5, bộ 3 lớp cần 4 → nạp thất bại. Giữ
  36 tensor trùng hình dạng (backbone + RPN + hai fc của RoI head), khởi tạo lại
  `det.cls_score` và `det.bbox_pred`, bỏ `opt`, giữ `it=40000`. **Dừng lại nếu
  có tensor nào khác lệch** — lệch chỗ khác là sai arch/stride, nạp im lặng sẽ
  ra một run "tinh chỉnh" thực chất nửa ngẫu nhiên, đúng loại confound đã ngốn
  nhiều thời gian nhất của dự án.
- `score_runs.py` — AP **từng lớp** ở cả IoU 0.5 và 0.75, tính lại từ
  `dets_<split>.npz` đã lưu, không chạy GPU. `summary.py` chỉ đọc mAP trong
  `results.json`; `error_analysis.py` tính mAP@0.75 nhưng không in AP từng lớp.
  Bảng 3 lớp bắt buộc phải có AP từng lớp. Đã kiểm chứng: tái tạo đúng
  0.6903/0.7191/0.2784 → 0.5626 của run cũ.
- `run_3c.sh` — ngân sách theo THỜI LƯỢNG (`BUDGET_H`), không phải mốc giờ
  tuyệt đối. 684/1175 id trùng nguyên văn với `data_hust_person_ft` nên nạp lại
  proposal cũ, chỉ sinh mới 491 ảnh (25 phút CPU thay vì 60).

### Khuyến nghị cho báo cáo

Không đổi: **YOLOv8m @960 zero-shot**. Ở bài 3 lớp nó thắng rộng hơn bài 2 lớp:
thắng cả ba lớp, mAP@0.5 0.6813 vs 0.5853 của bản ta tốt nhất, mAP@0.75 0.5186
vs 0.2194. Và chỗ nó thắng đậm nhất chính là lớp nhỏ — **688 hộp xe đạp của
nhóm cho AP 0.2784, còn trọng số COCO chưa thấy một hộp nào của nhóm thì cho
0.4720**. Đó là luận điểm đáng viết: với lớp hiếm, dữ liệu tiền huấn luyện ăn
hẳn dữ liệu trong miền.
