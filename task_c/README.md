# Task C – Mô hình DeepCas (Thành Đạt)

Phần này cài DeepCas (Li, Ma, Guo, Mei, WWW 2017) từ random walk đến dự đoán, bằng PyTorch.

| File | Nội dung |
| --- | --- |
| `deepcas_walk.py` | Bước 1: lấy K = 200 chuỗi random walk × T = 10 nút từ một cascade (tuần 1) |
| `deepcas_model.py` | Bước 2–4: embedding → Bi-GRU → attention hai tầng (công thức 4) → MLP |
| `test_deepcas_walk.py`, `test_deepcas_model.py` | Kiểm thử, có cả bài chạy thử overfit 20 mẫu giả |
| [`docs/Tom_tat_DeepCas.md`](../docs/Tom_tat_DeepCas.md) | Bản tóm tắt bài, đã sửa theo công thức (4) |
| [`docs/gen_walks_note.md`](../docs/gen_walks_note.md) | So sánh với `gen_walks.py` của tác giả, kèm ghi chú định dạng file cho nhóm |

## Cài đặt và chạy lại từ đầu

```bash
cd task_c
pip install -r requirements.txt   # torch bản CPU là đủ
pytest -q                         # toàn bộ test của walk và model
python deepcas_model.py           # in shape + overfit 20 mẫu giả với K = 200, T = 10
```

## Cách dùng

```python
import torch
from deepcas_walk import RandomWalkSampler
from deepcas_model import DeepCas, walks_to_tensor

sampler = RandomWalkSampler(G, mode="deg_G", K=200, T=10, seed=42)   # G: nx.DiGraph từ Task A
walks = [sampler.sample(g) for g in cascades]        # cascades: list nx.DiGraph, mã nút số nguyên >= 0
x = walks_to_tensor(walks, K=200, T=10)              # (N, 200, 10), mã + 1, 0 là PAD
sizes = torch.tensor([g.number_of_nodes() for g in cascades])

model = DeepCas(n_nodes=133_857)                     # số dòng của author_id_map.tsv
pred = model(x, sizes)                               # (N,) ≈ log2(Δs + 1)
loss = torch.nn.functional.mse_loss(pred, y)
```

## Quy ước

- Mã nút lấy theo `outp/author_id_map.tsv` (0..n_nodes−1). `walks_to_tensor` cộng 1 để dành mã 0 cho PAD.
- Attention theo công thức (4): trọng số của chuỗi k là (1 − a_c)^(k // B) · a_c, với a_c = p_geo^⌊log2(sz + 1)⌋ và B = 5. Trọng số của vị trí i là λ_i = softmax(·)_i, dùng chung cho mọi cascade. Chuỗi được đánh số từ 0, nên nhóm đầu có đủ B chuỗi, giống code TensorFlow của tác giả.
- Bi-GRU chạy qua `pack_padded_sequence`, nên GRU ngược bắt đầu từ nút thật cuối cùng, và vị trí đệm có h = 0.
- Siêu tham số mặc định lấy theo bài và code tác giả: embedding 50, GRU 32 mỗi chiều, MLP 32 → 16 → 1.
- `sz` là số nút của cascade tại t (trường `num_nodes` trong `cascade_*.txt`).

## Kết quả kiểm tra

Chạy ngày 05/12/2026 trên CPU, Python 3.11, torch 2.15.0+cpu:

- `pytest -q`: 35 test đều qua, mất khoảng 9 giây (22 test cho walk, 13 test cho model).
- Hình dạng: walks (4, 200, 10) → h(g_c) (4, 64) → f(g_c) (4,). Mô hình có 23,814 tham số khi `n_nodes = 100`.
- Overfit 20 mẫu giả với K = 200, T = 10 và Adam lr = 0.01: MSE giảm từ 20.84 (bước 1) xuống 0.006 (bước 100), rồi 0.000000 (bước 300). Chạy mất khoảng 33 giây.

Test của model kiểm tra các điểm sau:

- Hình dạng đầu ra.
- Trọng số chuỗi đúng dạng hình học theo nhóm B = 5, với a_c = p_geo^⌊log2(sz+1)⌋.
- λ có tổng bằng 1.
- h(g_c) khớp với công thức (4) khi tính tay bằng vòng lặp.
- Vị trí đệm có h = 0, và GRU ngược không đọc PAD.
- Mọi tham số đều nhận được gradient, trừ dòng PAD.
- Chạy thử overfit 20 mẫu.
