# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26s.pt` (trọng số COCO).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): `30` ảnh test (thuộc 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng cộng `93` box gồm `76 car`, `9 truck`, `8 pedestrian`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python3 tools/al.py init --seed 42` để chọn 20 ảnh trải đều qua 7 đoạn ghi trong pool (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2), các ảnh trong cùng đoạn ghi cách nhau ít nhất 3 giây để đảm bảo đa dạng bối cảnh và tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Tuân thủ theo [GUIDELINE.md](docs/GUIDELINE.md) (bỏ qua box cao dưới `16 px`, xe buýt, rơ-moóc, ảnh phản chiếu trên kính/capo); không phát sinh quy ước riêng ngoài hướng dẫn.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.920 | 0.821 | 0.935 | 0.874 | 0.951 | 0.890 | 0.919 |
| round0 | 20 | 0.781 | 0.841 | 0.796 | 0.818 | 0.915 | 0.551 | 0.877 |
| round1 | 35 | 0.719 | 0.798 | 0.849 | 0.823 | 0.897 | 0.466 | 0.793 |
| round2 | 50 | 0.691 | 0.802 | 0.871 | 0.835 | 0.903 | 0.369 | 0.800 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 10 / 0 / 3 / 4 | `d19_113.jpg` (uncertainty `0.8964`, 7 box ở ngưỡng `0.05`): nhiều xe ở xa/bị che khuất và 1 box `truck` sát ngưỡng `17 px` khiến model phân vân vị trí và chồng box. |
| round2 | 15 / 15 | 37 / 2 / 0 / 1 / 2 | `d19_023.jpg` (uncertainty `0.7259`, 4 box ở ngưỡng `0.05`): các xe ở xa cao sát ngưỡng `17–18 px` và xe bị cắt ở mép phải nên độ tin cậy dao động quanh `0.5`. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Baseline `yolo26s.pt` đạt `mAP50 = 0.920` (`car 0.951`, `truck 0.890`, `pedestrian 0.919`). Sau khi fine-tune (`freeze=23`) trên 20 → 35 → 50 ảnh, `mAP50` giảm xuống `0.781` (`round0`), `0.719` (`round1`), `0.691` (`round2`); tuy nhiên **Recall** tăng đều qua các vòng train (`0.796 → 0.849 → 0.871`) và **F1** cải thiện (`0.818 → 0.823 → 0.835`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `car` giữ ổn định nhất (`AP50 = 0.903` ở `round2`, `TP = 73/76`, Recall `0.961`) do chiếm đa số dữ liệu train (`140` box qua 3 vòng: `37 + 70 + 33`). `truck` kém nhất (giảm từ `0.890` xuống `0.369`, `TP = 2/9`, `FN = 7`) vì quá ít mẫu train (chỉ `6` box: `3` ở `round0`, `3` ở `round1`, `0` ở `round2`), khiến đầu phân loại bị lệch sang `car` và hay nhận nhầm `truck` thành `car`. `pedestrian` giảm từ `0.919` xuống `0.800` do chỉ có `13` box train (`4 + 2 + 7`).
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - *Bỏ sót (FN, round2):* `d19_084.jpg` bỏ sót `pedestrian` tại `(388, 137, 399, 163)` (box hẹp `11 × 26 px` ở xa, độ tương phản thấp); ngoài ra `d19_037.jpg` bỏ sót `truck` tại `(156, 125, 405, 211)` do model dự đoán nhầm sang lớp `car`.
  - *Nhận nhầm (FP, round2):* `d19_037.jpg` dự đoán nhầm `car` (`conf = 0.935`) tại `(155, 122, 387, 210)` trên vị trí của `truck` (do dữ liệu train thiếu mẫu `truck`); `d19_042.jpg` nhận nhầm `pedestrian` (`conf = 0.545`) tại `(368, 133, 380, 164)`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 lấy mẫu đều trên 7 đoạn ghi (`R01–R03`, `R07–R10`), còn các vòng active learning (`round1`, `round2`) tập trung vào ảnh đông xe, xe nhỏ ở xa hoặc bị che khuất (đến `round2` chỉ còn 4 đoạn ghi `R01`, `R03`, `R07`, `R08`), nhưng vẫn không chọn được thêm ảnh nào có `truck` ở `round2`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Số lượng mẫu rất nhỏ, đặc biệt `truck` chỉ có `9` box và `pedestrian` có `8` box nên chỉ cần sai lệch 1–2 vật là `AP50` biến động mạnh; đồng thời 3 đoạn ghi (`R04`, `R05`, `R06`) chưa đại diện đầy đủ cho các bối cảnh và điều kiện ánh sáng khác nhau.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Dừng ở `round2` (50 ảnh train) theo lộ trình chính của bài lab (dù đã sinh sẵn `selections/round3.txt` và `prelabels/round3.xml`). Nếu có thêm 2 giờ, sẽ hoàn thành tiếp `round3`, chủ động bổ sung thêm ảnh chứa `truck` và `pedestrian` để cân bằng lớp và thử điều chỉnh siêu tham số (như giảm `lr0`) để giảm hiện tượng model quên đặc trưng `truck` của COCO.
