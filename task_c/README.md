# Task C – Mô hình DeepCas (Thành Đạt)

Phần này cài DeepCas (Li, Ma, Guo, Mei, WWW 2017) từ bước đọc đồ thị, lấy mẫu random walk, tạo cache memmap đến huấn luyện và đánh giá trên dữ liệu AMiner thật bằng PyTorch.

| File | Nội dung |
| --- | --- |
| `deepcas_walk.py` | Bước 1: lấy K = 200 chuỗi random walk × T = 10 nút (`edge`, `deg_c`, `deg_G`) |
| `deepcas_model.py` | Bước 2–4: embedding → Bi-GRU → attention hai tầng (công thức 4) → MLP |
| `data_loader.py` | Bộ đọc `author_id_map.tsv`, `global_graph.txt` (LF/CRLF, 1/2 tab) và `cascade_*.txt` (7 cột chuẩn & 5 cột cũ) |
| `build_walks.py` | Sinh walks cho toàn bộ tập cascade, lưu cache `.npy` (memmap), đo độ dài & tỉ lệ nút cụt |
| `train_deepcas.py` | Huấn luyện có `--max-train`, trần thời gian `--time-limit`, chọn mô hình theo `val`, test 1 lần ở cuối, xuất `.json`/`.csv`/`_loss.png` |
| `embed_nodes.py` | Khởi tạo embedding bằng node2vec (p = q = 1) trên G, xuất `.npy` cho `--pretrained-emb` |
| `test_*.py` | Bộ kiểm thử đơn vị cho walk, model, data loader và vòng huấn luyện |
| `results/` | Kết quả `.json`, đường cong loss `_loss.png` và bảng tổng hợp `runs_summary.csv` |
| [`docs/Tom_tat_DeepCas.md`](../docs/Tom_tat_DeepCas.md) | Bản tóm tắt mô hình theo công thức (4) |
| [`docs/gen_walks_note.md`](../docs/gen_walks_note.md) | Số đo walk trên dữ liệu thật, quyết định về trạng thái nhảy và đối chiếu `gen_walks.py` |
| [`docs/report/task_c_thanh_dat.md`](../docs/report/task_c_thanh_dat.md) | Báo cáo cá nhân phần Task C |

## Cài đặt và chạy lại bằng một lệnh

Cài thư viện (từ thư mục gốc repo, PyTorch CPU là đủ):

```bash
pip install -r task_c/requirements.txt
pytest -q task_c
```

Khi đã có `outp/global_graph.txt`, `outp/author_id_map.tsv` và 3 file `outp/cascades/cascade_{train,val,test}.txt` theo `docs/CASCADE_FORMAT.md`, chạy lại toàn bộ pipeline bằng **một lệnh duy nhất** (khi thay file cascade, cache tự nhận diện qua SHA-256 và sinh lại):

```bash
python task_c/train_deepcas.py \
  --run-name run_b_final_degG \
  --cascade-dir outp/cascades \
  --walk-mode deg_G \
  --max-train 12000 \
  --epochs 6 \
  --batch-size 256 \
  --eval-batch-size 1024 \
  --lr 2e-3 \
  --time-limit 360 \
  --seed 42
```

Thử nhanh trên tập con hoặc chạy toàn tập có khống chế thời gian:

```bash
python task_c/train_deepcas.py --max-train 2000 --epochs 2 --time-limit 60 --seed 42
```

## Siêu tham số và quy ước thực nghiệm

- **Kiến trúc chuẩn bài báo**: `K = 200`, `T = 10`, `B = 5`, `α = 0.01`, `emb_dim = 50` (từ điển `133,857` nút + `PAD = 0`), `gru_hidden = 32` (`Bi-GRU = 64`), `mlp_dims = (32, 16)`, `dropout = 0.0`.
- **Tối ưu hóa**: `Adam(lr=2e-3, weight_decay=0.0)`, `batch_size = 256`, `eval_batch_size = 1024`, `clip_grad_norm = 5.0`, `seed = 42`, trần thời gian vòng huấn luyện `--time-limit 360` giây.
- **Bộ lọc dữ liệu**:
  - `val` và `test` giữ **100% tập bàn giao của Task B**, không lọc thêm; tập `test` chỉ đánh giá đúng 1 lần ở cuối bằng checkpoint có `val_mse` nhỏ nhất.
  - Tập `train` dùng `--max-train 12000` (lấy mẫu ngẫu nhiên không hoàn lại theo `seed = 42`) — đây là **giả định thử nghiệm của nhóm** để khống chế thời gian chạy trên CPU (`Intel Core i7-6700`, không GPU).

## Kết quả 3 lần chạy (MSE trên nhãn `log2(Δs + 1)`)

| Lần chạy | Dữ liệu | Chế độ walk | Seed | Train dùng / Tổng | Val / Test | Best epoch | Thời gian (walk / train / tổng) | Train MSE | Val MSE | Test MSE | `p_geo` |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **(a)** `run_a_legacy_degG` | Bản cũ 5 cột (`644d4e8e`) | `deg_G` | 42 | 12,000 / 248,179 | 60,060 / 62,098 | 1 / 6 (dừng trần 360s) | 535.36s / 398.54s / 509.81s | 0.556151 | 0.514155 | 0.495306 | 0.5162 |
| **(b)** `run_b_final_degG` | Bản cuối 7 cột (`outp/cascades`) | `deg_G` | 42 | 12,000 / 122,797 | 21,927 / 21,336 | 2 / 6 | 244.23s / 249.02s / 293.32s | 0.809585 | 0.654055 | 0.620137 | 0.5311 |
| **(c)** `run_c_final_edge` | Bản cuối 7 cột (`outp/cascades`) | `edge` | 42 | 12,000 / 122,797 | 21,927 / 21,336 | 2 / 6 | 285.97s / 251.72s / 296.28s | 0.792358 | 0.645779 | 0.610506 | 0.5316 |

*(Ghi chú: thời gian `walk` đo ở lần sinh cache đầu tiên qua `build_walks.py`; khi chạy lại `train_deepcas.py` đã có cache memmap nên bước nạp cache mất `< 0.6s`. Ở bản cuối, mức tham chiếu dự đoán hằng số trung bình tập train `mean(y_train) = 0.4973` cho `Val MSE = 0.666970` và `Test MSE = 0.634361`.)*

Lệnh chạy lại lần lượt cho `(a)` và `(c)`:

```bash
# (a) Dữ liệu bản cũ 5 cột, chế độ deg_G
python task_c/train_deepcas.py --run-name run_a_legacy_degG --cascade-dir task_c/data_legacy --walk-mode deg_G --max-train 12000 --epochs 6 --batch-size 256 --eval-batch-size 1024 --lr 2e-3 --time-limit 360 --seed 42

# (c) Dữ liệu bản cuối 7 cột, chế độ edge
python task_c/train_deepcas.py --run-name run_c_final_edge --cascade-dir outp/cascades --walk-mode edge --max-train 12000 --epochs 6 --batch-size 256 --eval-batch-size 1024 --lr 2e-3 --time-limit 360 --seed 42
```

- Chi tiết từng lần chạy (cấu hình, lịch sử theo epoch, trọng số `λ` và `p_geo`): [`task_c/results/runs_summary.csv`](results/runs_summary.csv) và các file `task_c/results/*.json`.
- Đường cong loss: `task_c/results/run_a_legacy_degG_loss.png`, `task_c/results/run_b_final_degG_loss.png`, `task_c/results/run_c_final_edge_loss.png`. Trên cả 3 lần chạy, chọn checkpoint theo `val` giúp dừng đúng lúc (epoch 1–2) trước khi mô hình overfit mã tác giả ở các epoch sau.

## Cập nhật cuối: embedding node2vec và kết quả trên bộ cascade mới

Bộ cascade được dựng lại với ngưỡng kích thước V^t >= 10 (3,979 / 443 / 405 cascade, xem `docs/report/task_b_tien_duc.md`), nên các lần chạy `run_a`, `run_b`, `run_c` ở trên (bộ 122,797 cascade) không so sánh trực tiếp với các lần chạy dưới đây.

Tuỳ chọn mới của `train_deepcas.py`: `--pretrained-emb file.npy` (ma trận n_nodes x emb_dim, sinh bằng `embed_nodes.py`), `--freeze-emb`, và mỗi lần chạy ghi thêm `<run>_preds.npz` (dự đoán từng cascade val và test) cho kiểm định ghép cặp trong `compare_models.py`.

| Lần chạy | Embedding | Chế độ | Val MSE | Test MSE |
|---|---|---|---:|---:|
| `full_edge` | học từ đầu | `edge` | 2.128 | 2.048 |
| `n2v_frozen_edge` | node2vec, cố định | `edge` | 1.759 | 1.627 |
| `n2v_frozen_degG` | node2vec, cố định | `deg_G` | 1.765 | 1.635 |
| `n2v_finetune_edge` | node2vec, tinh chỉnh | `edge` | 2.349 | 2.499 |
| `n2v_size_degG_s42` | node2vec, cố định, `--size-feature` | `deg_G` | 1.399 | 1.392 |
| `n2v_size_degG_s43` | như trên | `deg_G` | 1.392 | 1.315 |
| `n2v_size_degG_s44` | như trên | `deg_G` | 1.419 | 1.349 |

`--size-feature` là mở rộng của nhóm (không có trong bài): nối log2(sz + 1) / 4 vào h(g_c) trước MLP; ba seed cho test MSE trung bình 1.352 ± 0.039. Lần `n2v_finetune_edge` chỉ chạy được 3 epoch trong trần thời gian nên chưa kết luận được. Dự đoán hằng số có test MSE 1.684, các baseline đặc trưng 1.19 đến 1.22; so sánh đầy đủ và kiểm định t ghép cặp ở `docs/report/BAO_CAO_TONG_HOP.md`. Thống kê walk trên bộ mới (train): chuỗi dài trung bình 6.96 (`edge`) và 6.06 (`deg_G`), 1.9% cascade không có cạnh, 46% (`edge`) và 51% (`deg_G`) chuỗi bị cắt vì nút cụt.
