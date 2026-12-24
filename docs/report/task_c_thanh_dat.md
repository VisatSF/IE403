# Báo cáo Task C – Mô hình DeepCas, Random Walk và Kết quả Huấn luyện (Thành Đạt)

## 1. Kiến trúc mô hình DeepCas đã cài đặt

Pipeline Task C được cài đặt hoàn chỉnh bằng PyTorch (không dùng đặc trưng thủ công) từ dữ liệu đầu vào `outp/global_graph.txt` và `outp/cascades/cascade_*.txt`:

- **Bước 1 (`task_c/data_loader.py`, `task_c/build_walks.py`, `task_c/deepcas_walk.py`):** Đọc đồ thị nền `G` (133,857 nút, 2,266,378 cạnh; hỗ trợ LF/CRLF và 1/2 tab) và các cascade theo định dạng 7 trường `docs/CASCADE_FORMAT.md` (cũng như định dạng 5 trường cũ). Với mỗi cascade $g_c^t$, lấy mẫu $K = 200$ chuỗi, mỗi chuỗi dài tối đa $T = 10$ nút với $\alpha = 0.01$, lưu cache dạng memory-mapped `.npy` (`node_id + 1`, dành `0` cho `PAD`).
- **Bước 2 (`task_c/deepcas_model.py`):** Ánh xạ mã nút qua lớp `Embedding(133858, 50, padding_idx=0)`, đưa qua `Bi-GRU` 1 tầng với $H_g = 32$ mỗi chiều (vector $h_i^k \in \mathbb{R}^{64}$). Dùng `pack_padded_sequence` để chiều ngược bắt đầu đúng ở nút thật cuối cùng và gán $0$ cho vị trí `PAD`. Khi không dùng dropout, các chuỗi trùng nhau trong batch được gom qua `torch.unique` trước khi qua `Bi-GRU` để tăng tốc trên CPU mà vẫn giữ nguyên kết quả forward và gradient.
- **Bước 3 – Attention hai tầng (công thức 4):**
  $$h(g_c) = \sum_{k=0}^{K-1} \sum_{i=1}^{T} (1 - a_c)^{\lfloor k/B \rfloor} a_c \cdot \lambda_i \cdot h_i^k, \qquad a_c = p_{\text{geo}}^{\lfloor \log_2(\text{sz}(g_c) + 1) \rfloor}$$
  với $B = 5$, $\text{sz}(g_c)$ là `num_nodes` tại $t$, một tham số $p_{\text{geo}} \in (0, 1)$ học qua `sigmoid`, và $\lambda_1 \dots \lambda_T$ học qua `softmax`.
- **Bước 4:** Vector $h(g_c) \in \mathbb{R}^{64}$ đi qua `MLP(64 → 32 → 16 → 1)` tối ưu MSE trên nhãn $y = \log_2(\Delta s + 1)$.

## 2. Chuỗi random walk trên dữ liệu thật và đối chiếu với tác giả

Kết quả đo trực tiếp trên bộ dữ liệu bản cuối (`outp/cascades`, `K = 200`, `T = 10`, `α = 0.01`, `seed = 42`):

| Chế độ | Tập | Số cascade | Cascade không cạnh | Độ dài TB (toàn tập) | Độ dài TB (có cạnh) | Cắt vì nút cụt (toàn tập) | Cắt vì nút cụt (có cạnh) |
|---|---|---:|---:|---:|---:|---:|---:|
| `deg_G` | train | 122,797 | 65.71% | 2.778 | 6.186 | 81.69% | 46.59% |
| `deg_G` | val / test | 21,927 / 21,336 | 77.85% / 80.38% | 2.057 / 1.907 | 5.773 / 5.621 | 89.16% / 90.72% | 51.05% / 52.71% |
| `edge` | train | 122,797 | 65.71% | 2.901 | 6.544 | 81.52% | 46.11% |
| `edge` | val / test | 21,927 / 21,336 | 77.85% / 80.38% | 2.203 / 2.039 | 6.431 / 6.294 | 88.21% / 89.86% | 46.78% / 48.32% |

So với `gen_walks.py` / `node2vec.py` trong repo `chengli-um/DeepCas`, cả hai cài đặt đều **cắt chuỗi khi gặp nút cụt** thay vì nhảy tiếp trong cùng một chuỗi như mô tả Markov ở mục 3.3 của bài. Dựa trên số đo trên, nhóm quyết định **không thêm bước nhảy vào bên trong chuỗi**: vì 65.71%–80.38% cascade ở bản cuối không có cạnh cảm sinh nào, nối bước nhảy sang nút khác sẽ tạo các cặp nút liên tiếp không có cạnh trích dẫn trong `g_c` làm nhiễu `Bi-GRU`; trong khi trên nhóm cascade có cạnh, chuỗi đã đạt trung bình 6.186–6.544 bước (tỉ lệ cắt còn 46.11%–48.32%) và việc khởi tạo chuỗi tiếp theo trong $K = 200$ chuỗi đã đóng vai trò nhảy về phân phối gốc $P(v)$. Khác biệt còn lại là `gen_walks.py` chọn nút xuất phát không hoàn lại theo vòng và bỏ qua cascade không cạnh, còn `deepcas_walk.py` lấy mẫu có hoàn lại đúng theo công thức (3) và giữ đủ nút cô lập.

## 3. Kết quả huấn luyện và đánh giá

Ba lần chạy được thực hiện trên CPU (`Intel Core i7-6700`, `seed = 42`, `Adam lr = 2e-3`, `batch_size = 256`, trần thời gian `360s`, `--max-train 12000` lấy mẫu ngẫu nhiên không hoàn lại để khống chế thời gian CPU; `val` và `test` đánh giá 100% tập, `test` chỉ chạy một lần duy nhất bằng checkpoint tốt nhất trên `val`):

| Lần chạy | Bộ dữ liệu | Chế độ | Best epoch | Train MSE | Val MSE | Test MSE | `p_geo` |
|---|---|---|---:|---:|---:|---:|---:|
| **(a)** `run_a_legacy_degG` | Bản cũ 5 cột (`644d4e8e`, 248k/60k/62k) | `deg_G` | 1 / 6 (chạm trần 360s) | 0.556151 | 0.514155 | 0.495306 | 0.5162 |
| **(b)** `run_b_final_degG` | Bản cuối 7 cột (`outp/cascades`, 122k/21.9k/21.3k) | `deg_G` | 2 / 6 | 0.809585 | 0.654055 | 0.620137 | 0.5311 |
| **(c)** `run_c_final_edge` | Bản cuối 7 cột (`outp/cascades`, 122k/21.9k/21.3k) | `edge` | 2 / 6 | 0.792358 | 0.645779 | 0.610506 | 0.5316 |

Nhận xét từ số đo thực tế:
- Chọn mô hình qua `val` ngăn hiệu quả hiện tượng overfit embedding tác giả: từ epoch 3 đến 6 trên bản cuối, `Train MSE` giảm mạnh xuống `0.5067` (`edge`) nhưng `Val MSE` tăng từ `0.6458` lên `0.7514`.
- Chế độ `edge` đạt `Test MSE = 0.610506`, tốt hơn `deg_G` (`0.620137`) và thấp hơn mức dự đoán hằng số trung bình tập train (`mean(y_train) = 0.4973` có `Val MSE = 0.666970`, `Test MSE = 0.634361`). Trọng số cạnh từ `G` giúp chuỗi walk trên cascade có cạnh dài hơn (`6.544` so với `6.186`).
- Attention vị trí học được tập trung vào 2 bước đầu ($\lambda_1 \approx 0.124$, $\lambda_2 \approx 0.127$ so với $\sim 0.093$ ở các bước sau), phù hợp với dữ liệu có nhiều chuỗi ngắn.
- Bản cũ `(a)` có MSE thấp hơn không phải vì tốt hơn, mà do tỉ lệ $\Delta s = 0$ cao hơn (`76.24%` so với `74.16%`) khiến phương sai nhãn thấp hơn và cạnh sinh theo clique làm mất tính cảm sinh của `G`.

## 4. Các điểm chưa khớp với bài báo gốc

1. **Chưa khởi tạo embedding bằng `node2vec` trên toàn đồ thị `G`:** hiện ma trận embedding `133,858 × 50` học từ đầu, dễ overfit trên các tác giả xuất hiện ít trong tập con train.
2. **Quy mô và độ thưa dữ liệu khác xa Table 1 của bài:** tập train của nhóm có `122,797` cascade, trung bình `2.65` nút và `65.71%` không cạnh (so với `3,044` cascade, trung bình `16.4` nút trong bài), và phải dùng `--max-train 12000` (giả định của nhóm để chạy CPU trong trần `360s`), nên không so ngang trị số MSE tuyệt đối với Table 2 của bài.
3. **Khác biệt chi tiết huấn luyện:** bài gốc và repo tác giả dùng `RMSProp` kèm điều chuẩn L2, đồng thời chọn nút xuất phát không hoàn lại ở vòng đầu trong `gen_walks.py`.

## 5. Cập nhật sau khi dựng lại bộ cascade (bổ sung của quản lý dự án)

Các mục 2 và 3 ở trên đo trên bộ cascade cũ (122,797 / 21,927 / 21,336 cascade). Bộ cascade bản cuối dùng ngưỡng kích thước V^t >= 10 (3,979 / 443 / 405 cascade), và các số đo trên bộ mới nằm trong `task_c/README.md` mục "Cập nhật cuối" và `docs/report/BAO_CAO_TONG_HOP.md`. Tóm tắt:

- Trên bộ mới chỉ còn 1.9% cascade train không có cạnh (trước đây 65.7%), nên lý do không thêm bước nhảy ở mục 2 (nhiều cascade không cạnh) không còn đúng với bộ mới. Chuỗi dài trung bình 6.96 (`edge`) và 6.06 (`deg_G`), nhưng 46% và 51% chuỗi vẫn bị cắt vì nút cụt. Việc có cài bước nhảy sang nút bất kỳ như mô tả của bài hay không chưa được thử trên bộ mới.
- Test MSE trên bộ mới: 1.627 (`edge`) và 1.635 (`deg_G`) khi khởi tạo node2vec và giữ cố định; 2.048 khi embedding học từ đầu (quá khớp). Điểm chưa khớp số 1 ở mục 4 (chưa khởi tạo node2vec) đã được xử lý bằng `task_c/embed_nodes.py`.
- DeepCas chưa vượt các baseline đặc trưng thủ công trên bộ dữ liệu này (kiểm định ghép cặp, p < 0.001); xem báo cáo tổng hợp.
