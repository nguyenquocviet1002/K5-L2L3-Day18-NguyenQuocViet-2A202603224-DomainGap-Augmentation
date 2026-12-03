# Báo cáo Day 18

Mã số: 2A202603224
Link fork GitHub: https://github.com/<ten-github-cua-ban>/K5-L2L3-Day18-NguyenQuocViet-2A202603224-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): GPU (device 0, Colab/Kaggle)

## 1. Dữ liệu và rà nhãn

Quá trình rà nhãn được thực hiện trên 24 ảnh tập `test_real` và 30 ảnh tập `real_train` thông qua `offline/label_test.html` và `offline/label_train.html`, sau đó xuất ra dữ liệu YOLO bằng lệnh `python scripts/lab.py labels` (tạo `results/test_labels.jpg` và `results/train_labels.jpg`). Các lỗi gán nhãn ban đầu của prelabel chủ yếu là bỏ sót vật thể nhỏ hoặc bị che khuất một phần, và gán nhầm người đang đi xe máy/xe đạp thành `person`. Trường hợp khó quyết định nhất là các vật thể ở rìa ảnh hoặc bị che khuất hơn một nửa thân (như `real_train` và `test_real` có các xe/người ở xa gần ngưỡng 12×12 pixel), cần căn cứ đúng quy tắc chỉ giữ box sát phần nhìn thấy và loại bỏ vật quá nhỏ.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 61.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.8 | 60.8 | 44.7 | 79.9 |
| synth_only | 34.0 | 39.4 | 28.7 | 95.5 |

Mô hình `synth_only` đạt AP50 rất cao trên ảnh mô phỏng (95.5) nhưng giảm mạnh xuống 34.0 trên ảnh thật, tạo ra domain gap lên tới 61.5 điểm AP50. Quan sát `results/synth_only_misses.jpg`, mô hình thường bỏ sót các vật thể nhỏ, bị che khuất hoặc nằm trong vùng ánh sáng/bóng đổ phức tạp trên ảnh thật. Nguyên nhân chính là ảnh mô phỏng từ simulator có ánh sáng, kết cấu bề mặt và độ tương phản đồng nhất hơn nhiều so với ảnh chụp thực tế.

## 3. Quá trình thử nghiệm

- **thu1** (`real: 1`, `synth.count: 200`): Giả thuyết thêm 200 ảnh mô phỏng sẽ giúp cải thiện AP50 trên ảnh thật. Kết quả AP50 thật tăng từ 52.8 lên 61.8 (`car`: 68.8, `person`: 54.7), cho thấy dữ liệu tổng hợp giúp ích rõ rệt khi kết hợp với ảnh thật. Quyết định thử giảm lượng ảnh mô phỏng để kiểm tra tỷ lệ tối ưu.
- **thu2** (`real: 1`, `synth.count: 100`): Giả thuyết giảm xuống 100 ảnh mô phỏng để cân bằng hơn với 30 ảnh thật. Kết quả AP50 thật đạt 60.7 (thấp hơn `thu1` 1.1 điểm, nhưng `person` tăng lên 56.9). Quyết định giữ mức 100 ảnh mô phỏng làm nền để thử nghiệm augmentation.
- **thu3** (`thu2` + `augment.fliplr: 0.5`): Giả thuyết thêm lật ngang đơn giản sẽ tăng đa dạng góc nhìn mà không làm biến dạng cấu trúc ảnh. Kết quả AP50 thật tăng lên 63.4 (`car`: 69.6, `person`: 57.2). Quan sát `results/thu3_batch.jpg`, box vẫn khớp sát vật thể sau khi lật. Quyết định giữ `fliplr` và thử thêm augmentation nâng cao.
- **thu4** (`thu3` + `mosaic: 0.5`, `mixup: 0.1`): Giả thuyết ghép ảnh nâng cao giúp mô hình tổng quát hóa tốt hơn với các vật thể bị che khuất và nhiều kích thước. Kết quả AP50 thật đạt 64.3 (`car`: 70.2, `person`: 58.5), cao nhất trong các lượt. Kiểm tra `results/thu4_batch.jpg` và `results/thu4_misses.jpg` cho thấy số lượng vật thể tìm được tăng lên (78 TP trên ảnh thật).

## 4. Kết quả và kết luận

| Cấu hình | AP50 thật | AP50 car | AP50 person | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.8 | 60.8 | 44.7 | 79.9 |
| synth_only | 34.0 | 39.4 | 28.7 | 95.5 |
| thu1 | 61.8 | 68.8 | 54.7 | 99.8 |
| thu2 | 60.7 | 64.4 | 56.9 | 100.0 |
| thu3 | 63.4 | 69.6 | 57.2 | 99.4 |
| thu4 | 64.3 | 70.2 | 58.5 | 99.8 |

Cấu hình được chọn là **`thu4`** (`real: 1`, `synth.count: 100`, `fliplr: 0.5`, `mosaic: 0.5`, `mixup: 0.1`), đạt AP50 thật **64.3**, tăng **+11.5 điểm AP50** so với baseline `real_only` (52.8). Việc kết hợp dữ liệu mô phỏng với augmentation hợp lý giúp thu hẹp đáng kể domain gap. Tuy nhiên, một giới hạn lớn là toàn bộ quá trình chọn cấu hình đều đánh giá trên cùng một tập 24 ảnh thật (`test_real`), nên kết quả có nguy cơ bị overfit nhẹ vào tập kiểm thử nhỏ này khi điều chỉnh nhiều lượt liên tiếp.
