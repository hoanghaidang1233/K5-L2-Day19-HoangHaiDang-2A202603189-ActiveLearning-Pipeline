# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), giữ nguyên cho baseline và mọi vòng. Cấu hình: 50 epoch, imgsz 640, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (đoạn R04, R05, R06): `car` 69, `truck` 12, `pedestrian` 10.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. Danh sách rải đều 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh; hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Lý do: phủ đa dạng bối cảnh khi model chưa có tín hiệu bất định, tránh khung gần trùng nhau. Có 4 ảnh trống, 43 box.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước riêng; tuân theo `docs/GUIDELINE.md`, gồm ngưỡng box cao ≥ 16 px, pickup/van theo bảng edge case, bỏ khối xe đỗ xa đã hòa thành một khối.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.737 | 0.755 | 0.813 | 0.783 | 0.888 | 0.791 | 0.531 |
| round0 | 20 | 0.690 | 0.755 | 0.780 | 0.768 | 0.912 | 0.690 | 0.469 |
| round1 | 35 | 0.637 | 0.737 | 0.802 | 0.768 | 0.893 | 0.402 | 0.616 |
| round2 | 50 | 0.600 | 0.703 | 0.780 | 0.740 | 0.883 | 0.315 | 0.602 |

Số box nhãn train theo vòng (từ `labels/roundN.xml`):

| Vòng | car | truck | pedestrian |
|---|---:|---:|---:|
| round0 (20 ảnh) | 31 | 7 | 5 |
| round1 (15 ảnh) | 51 | 10 | 5 |
| round2 (15 ảnh) | 46 | 2 | 3 |
| Tổng | 128 | 19 | 13 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 3 / 5 / 2 / 3 | d19_239 (0,950; 8 box), d19_246 (0,948; 7 box), d19_086 (0,905; 9 box). Cảnh đông xe nhỏ, chồng nhau nên model lẫn `car`/`truck` (5 box đổi lớp). |
| round2 | 15 / 15 | 46 / 0 / 1 / 4 / 4 | d19_271 (0,938; 6 box), d19_012 (0,775; 5 box), d19_093 (0,746; 8 box). Xe xa sát ngưỡng 16 px nên chủ yếu thêm/xóa box (4/4); điểm bất định đã giảm (0,50–0,94). |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

Vòng 3: có `selections/round3.txt` và pre-label nhưng chưa duyệt nhãn.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model cuối (round2) kém baseline: mAP50 0,737 → 0,600. `car` 0,888 → 0,883, `truck` 0,791 → 0,315, `pedestrian` 0,531 → 0,602. mAP50 giảm qua mọi vòng, chủ yếu do `truck`.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `pedestrian` tăng nhiều nhất (+0,071) nhưng TP vẫn 4/10, nằm trong biên nhiễu. `truck` kém nhất (TP 9 → 4): 7/8 `truck` bị sót ở round2 được khoanh đúng nhưng gán `car`. Lý do: nhãn train lệch về `car` (128 `car`, 19 `truck`) và `freeze=23` chỉ train head nên dễ bị kéo về lớp đông.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót:* d19_084 có 2 `car` rất lớn (cao 122, 164 px) bị sót ở cả 4 model; xe sát camera, bị cắt mép, khác phân bố xe nhỏ trong pool.
  - *Nhận nhầm:* d19_272 có 4 FP `car` (cao 19–37 px); có thể là dãy xe đỗ xa hòa thành khối nên không gán nhãn nhưng model vẫn tách từng xe.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Ảnh model chọn đông xe hơn (round1 4,4 box/ảnh so với 2,15 ở vòng 0), ít ảnh trống, nhưng gần như không thêm `truck`/`pedestrian`. Chọn theo bất định ưu tiên cảnh nhiều `car` nên làm mất cân bằng lớp nặng hơn.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Chỉ có 12 `truck` và 10 `pedestrian` nên một box đúng/sai làm AP50 lớp đó lệch 0,05–0,10. Lỗi dồn vào vài ảnh của R04–R06 và mỗi vòng chỉ chạy một seed, nên chỉ xu hướng giảm của `truck` là đáng tin.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở vòng 2 vì mAP50 giảm qua mỗi vòng và vòng 3 không bắt buộc. Nếu có thêm thời gian: soát lại nhãn `truck`, chọn ảnh ưu tiên lớp hiếm, thử `freeze` nhỏ hơn và chạy thêm seed.
