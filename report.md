# Báo cáo Day 17

- **Số ảnh train (`n_train`) và máy chạy**: `n_train = 55,000` (val `5,000`, test `10,000`), `epochs = 2` cho phân loại, chạy trên `cpu` (`torch 2.15.0+cu132`).

## 1. MLP và CNN

| Model | Config | Tham số | `val_acc` qua 3 seed | `test_acc` qua 3 seed |
|---|---|---:|---:|---:|
| `raw_mlp` | `default` | 50,890 | 0.9523 ± 0.0041 (95.23 ± 0.41%) | 0.9583 ± 0.0034 (95.83 ± 0.34%) |
| `cnn` | `w8-flatten` | 9,098 | 0.9809 ± 0.0011 (98.09 ± 0.11%) | 0.9846 ± 0.0009 (98.46 ± 0.09%) |

`cnn` (`w8-flatten`) đạt `val_acc` cao hơn `raw_mlp` **+2,86 điểm phần trăm** dù dùng **ít hơn 5,59 lần** số tham số (`9,098` so với `50,890`). Trong `raw_mlp`, mỗi vị trí pixel cần bộ trọng số riêng tới từng nơ-ron ẩn (`784 × 64`), nên đặc trưng học ở vùng này không dùng lại cho vùng khác. Ngược lại, `conv2d` dùng chung **cùng một** bộ kernel `3×3` cho mọi ô trên ảnh thông qua `F.unfold` + nhân ma trận, giúp giảm mạnh số tham số và tái sử dụng các bộ dò nét/cạnh cục bộ ở bất kỳ vị trí nào trên lưới 28×28.

## 2. Xáo pixel ở seed 0

| Model | Config | `val_acc` ảnh gốc | `val_acc` ảnh xáo | Chênh lệch (điểm phần trăm) | `test_acc` ảnh xáo |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 0.9482 | 0.9528 | +0.46 | 0.9586 |
| `cnn` | `w8-flatten` | 0.9818 | 0.9466 | -3.52 | 0.9495 |

Khi xáo pixel bằng một hoán vị cố định cho cả train, val và test, `raw_mlp` gần như không bị ảnh hưởng (+0,46 điểm phần trăm, nằm trong dao động ngẫu nhiên theo seed/batch) vì MLP xem ảnh như một vector 784 chiều không có thứ tự không gian. Trái lại, `cnn` giảm mạnh **3,52 điểm phần trăm** trên `val_acc` (và 3,49 điểm phần trăm trên `test_acc`, từ `0.9844` xuống `0.9495`), thấp hơn cả `raw_mlp`. Việc xáo pixel phá vỡ cấu trúc lân cận 2D, khiến các kernel `3×3` và `MaxPool2d(2)` gom các pixel không liên quan thay vì nét chữ liên tục.

## 3. Thử nghiệm ở seed 0

Ngưỡng lọc từ CNN gốc (`w8-flatten`, `val_acc = 0.9818` ở seed 0): `val_acc >= 0.9818 - 0.005 = 0.9768`.

| Model | Config | Họ kiến trúc | `val_acc` | `val_shift4` | `params` | `p95_ms` | `train_s` | Đạt ngưỡng |
|---|---|---|---:|---:|---:|---:|---:|---|
| `cnn` | `w8-flatten` (gốc) | CNN | 0.9818 | 0.6114 | 9,098 | 0.369 | 21.4 | Baseline |
| `cnn` | `w8-flatten-aug2` | CNN | 0.9802 | **0.9094** | 9,098 | 0.379 | 21.2 | Đạt (Chọn) |
| `cnn` | `w8-flatten-bn` | CNN | 0.9810 | 0.6426 | 9,146 | 0.449 | 25.0 | Đạt |
| `cnn` | `w8-gap` | CNN | 0.6624 | 0.6488 | 1,418 | 0.397 | 22.7 | Không đạt |
| `cnn_attn` | `default` | CNN+attention | 0.9758 | 0.8722 | 15,306 | 0.678 | 30.3 | Không đạt |
| `gru` | `default` | recurrence | 0.9714 | 0.5264 | 22,762 | 1.097 | 16.9 | Không đạt |
| `lstm` | `default` | recurrence | 0.9668 | 0.4868 | 24,714 | 0.432 | 9.7 | Không đạt |
| `mamba` | `default` | state-space | 0.9626 | 0.3996 | 18,474 | 8.535 | 132.1 | Không đạt |
| `vit` | `default` | Transformer | 0.9322 | 0.5450 | 19,594 | 1.050 | 23.4 | Không đạt |
| `rnn` | `default` | recurrence | 0.9248 | 0.5350 | 13,066 | 0.491 | 7.1 | Không đạt |

**Phân tích sự đánh đổi:**
- **CNN gốc vs. `cnn_attn`**: `cnn_attn` ghép conv stem với một block self-attention rồi lấy trung bình 49 token, cho khả năng chịu dịch rất cao ngay cả khi không augment (`val_shift4 = 0.8722`, `15,306` tham số), nhưng độ trễ tăng ~1,8 lần (`0.678` so với `0.369 ms`) và `val_acc = 0.9758` hụt 0,10 điểm phần trăm so với ngưỡng `0.9768`.
- **CNN gốc vs. các model đọc theo hàng (`gru`, `lstm`, `rnn`, `mamba`)**: `lstm` (`9.7 s`) và `rnn` (`7.1 s`) train nhanh hơn CNN gốc và `gru` đạt `0.9714` `val_acc`, nhưng việc đọc tuần tự từng hàng 28 pixel khiến các vector đầu vào lệch vị trí theo chiều ngang khi ảnh dịch (`val_shift4` chỉ còn `0.3996–0.5264`). `mamba` dùng vòng lặp Python trên CPU nên rất chậm (`132.1 s` train, `p95_ms = 8.535`).
- **CNN gốc vs. `vit`**: Thiếu thiên kiến quy nạp tích chập với 2 epoch train, `vit` (`patch 4×4`) chỉ đạt `0.9322` `val_acc` và `p95_ms = 1.050`.
- **Các thay đổi trên CNN**: `w8-gap` giữ độ chính xác gần như không đổi khi dịch 4 pixel (`0.6624` → `0.6488`) vì global average pooling bỏ vị trí không gian, nhưng với 16 kênh và 2 epoch, mất vị trí làm `val_acc` tụt xuống `0.6624`. `w8-flatten-bn` giữ `val_acc = 0.9810` và cải thiện nhẹ `val_shift4` (`0.6426`), trong khi `w8-flatten-aug2` cho thấy chữ số dịch `±2 px` ngay lúc train nên `val_shift4` tăng vọt lên `0.9094` mà không tăng tham số hay chi phí suy luận.

## 4. Cấu hình đề xuất

- **Model và config chọn**: `cnn`, `w8-flatten-aug2` (`--model cnn --augment 2`).
- **Lý do chọn**: Tại seed 0, trong các cấu hình đạt ngưỡng `val_acc >= 0.9768` (`w8-flatten-aug2` đạt `0.9802` và `w8-flatten-bn` đạt `0.9810`), `w8-flatten-aug2` có `val_shift4` cao nhất (`0.9094` so với `0.6426`).

| Model | Config | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` |
|---|---|---:|---:|---:|---:|---:|
| `cnn` | `w8-flatten` (CNN gốc) | 0.9809 ± 0.0011 | 0.6027 ± 0.0148 | 0.9846 ± 0.0009 | 0.9526 ± 0.0072 | 0.6289 ± 0.0154 |
| `cnn` | `w8-flatten-aug2` (đề xuất) | 0.9791 ± 0.0011 | 0.9013 ± 0.0072 | 0.9852 ± 0.0007 | 0.9770 ± 0.0008 | 0.9105 ± 0.0059 |

Qua ba seed, `w8-flatten-aug2` giữ `test_acc` ở mức `98.52 ± 0.07%` (tương đương/nhỉnh hơn CNN gốc `98.46 ± 0.09%`), tăng `shift2_acc` từ `95.26%` lên `97.70%` và tăng `shift4_acc` thêm **+28,16 điểm phần trăm** (`62.89%` → `91.05%`) với cùng `9,098` tham số.

- **Rủi ro khi dùng thực tế**: Augmentation lúc train chỉ dịch trong phạm vi `±2 px` trên nền sạch của MNIST; nếu ảnh thực tế dịch lệch lớn hơn (`≥4 px`, nơi `shift4_acc` vẫn giảm ~7,5 điểm phần trăm xuống `91.05%`), bị xoay, đổi tỉ lệ, đảo độ tương phản (nền sáng chữ tối), nhiễu nền hoặc cắt mất nét ở rìa khung hình, độ chính xác sẽ suy giảm đáng kể nếu không bổ sung tiền xử lý căn giữa và augmentation đa dạng hơn.

## Phần cộng điểm · Diffusion (`TinyUNet`, 3 epochs, `T = 200`)

Huấn luyện `TinyUNet` (`349,633` tham số, `n_train = 55,000`, `seed = 0`) trên CPU mất `854.2 s` (`loss` giảm từ `0.1323` → `0.0422` → `0.0364`), lấy mẫu batch 64 ảnh bằng `ddim_eta1`:

| Số lần gọi mạng | `seconds_for_64` | `ms_per_call` | Ảnh mẫu | Nhận xét chất lượng |
|---:|---:|---:|---|---|
| 200 | 23.43 | 117.1 | `samples_200.png` | Nét chữ sắc, nền đen sạch, hình dạng chữ số rõ ràng |
| 20 | 2.25 | 112.5 | `samples_20.png` | Nhanh hơn ~10,4 lần; nét vẫn khá gọn nhưng vài chữ hơi thô |
| 5 | 0.54 | 108.7 | `samples_5.png` | Nhanh hơn ~43,4 lần; nét mờ, đứt/nhòe và còn nhiễu nền |

Thời gian sinh ảnh tỉ lệ gần như tuyến tính với số lần gọi mạng (`~109–117 ms` mỗi lượt cho 64 ảnh), thể hiện rõ sự đánh đổi giữa chất lượng và tốc độ: `20` bước DDIM giữ được phần lớn cấu trúc chữ số với tốc độ nhanh gấp ~10 lần so với `200` bước, còn `5` bước quá ít để khử nhiễu mịn các nét cạnh.
