# Task C – Tóm tắt mô hình DeepCas (bản sửa, tuần 2)

> Bài gốc: Cheng Li, Jiaqi Ma, Xiaoxiao Guo, Qiaozhu Mei. *DeepCas: an End-to-end Predictor of Information Cascades.* **WWW 2017** (arXiv:1611.05373). Số mục và số công thức dưới đây theo bản arXiv.

DeepCas biến một đồ thị cascade thành tập đường đi ngẫu nhiên, mã hoá chúng bằng Bi-GRU, gộp lại bằng attention rồi hồi quy ra log2(Δs + 1). Toàn bộ học end-to-end, không cần đặc trưng thủ công.

**Thay đổi so với bản 23/10:**

1. Bước 3 bị đảo hai phân phối. Đúng theo công thức (4): **phân phối hình học** áp lên các **nhóm mini-batch** của chuỗi (B = 5), còn **phân phối đa thức λ** áp lên **T vị trí nút** trong chuỗi.
2. Chỉ có **một** tham số p_geo. Mỗi cascade dùng a_c = p_geo^⌊log2(sz(g_c)+1)⌋. λ dùng chung cho mọi cascade. Bản cũ ghi sai rằng cả λ và p_geo được chia theo nhóm log2|V_c|.
3. Đã chốt B = 5 theo mục 4.4, bỏ dòng "cần đối chiếu lại".
4. Sửa tên hội nghị thành WWW 2017 (không phải KDD) và sửa số mục: random walk nằm ở mục 3.3–3.4, mạng nơ-ron ở mục 3.5.
5. Viết lại công thức GRU (bản PDF cũ bị vỡ) và mô tả lại chuỗi Markov của random walk (có trạng thái nhảy J).

---

## Bài toán (mục 3.1)

Đầu vào là đồ thị cascade g_c^t = (V_c^t, E_c^t), là đồ thị con của đồ thị toàn cục G, gồm các nút đã tham gia cascade c tính đến thời điểm t. Đầu ra f(g_c^t) dự đoán nhãn

  y_c = log2(Δs_c + 1),  với Δs_c = |V_c^(t+Δt)| − |V_c^t|.

Ở bộ AMiner, một nút là một tác giả, cascade c ứng với một bài báo, và G là đồ thị trích dẫn giữa các tác giả trong giai đoạn 1992–2002 (Task A). Cạnh A → B nghĩa là A từng được B trích dẫn.

## Bước 1 – Biểu diễn cascade bằng random walk (mục 3.3–3.4)

Walker chạy trên chuỗi Markov có 4 trạng thái: S (xuất phát) → N (đang ở một nút) → J (nhảy) → T (kết thúc).

- Từ S, walker chọn nút xuất phát theo công thức (3):
  P(u) = (sc_j(u) + α) / Σ_{s∈V_c} (sc_j(s) + α).
- Ở N, với xác suất 1 − p_j walker đi tiếp sang một hàng xóm đi ra u ∈ N_c(v) theo công thức (2):
  P(u | v) = (sc_t(u) + α) / Σ_{s∈N_c(v)} (sc_t(s) + α).
- Với xác suất p_j walker nhảy sang J. Từ J, với xác suất p_o nó chọn một nút bất kỳ trong g_c theo (3) và bắt đầu chuỗi mới. Với xác suất 1 − p_o nó sang T và dừng hẳn.
- α = 0.01 là hệ số làm trơn, giúp nút có điểm 0 vẫn có cơ hội được chọn.

| Chế độ | sc_t(u) khi đi từ v sang u | sc_j(u) khi chọn nút xuất phát |
| --- | --- | --- |
| edge (DeepCas-edge) | trọng số cạnh weight(v, u) | Σ_{s∈N_c(u)} weight(u, s) |
| deg (DeepCas-deg) | bậc ra của u trong g_c | bậc ra của u trong g_c |
| DEG (DeepCas-DEG) | bậc của u trong G | bậc của u trong G |

Bài không cố định p_j và p_o. Thay vào đó, nó lấy K = 200 chuỗi, mỗi chuỗi T = 10 nút, rồi để attention ở Bước 3 học xem cần đọc bao nhiêu chuỗi (thay cho p_o) và đọc bao xa trong mỗi chuỗi (thay cho p_j).

## Bước 2 – Embedding nút và Bi-GRU (mục 3.5)

Mỗi nút là vector one-hot q ∈ R^|V|, nhân với ma trận embedding học được A ∈ R^(H×|V|) để ra x = A·q. Bài dùng H = 50 cho AMiner, khởi tạo bằng node2vec. Một chuỗi trở thành dãy x_1, …, x_T.

GRU đọc dãy theo từng bước i:

- u_i = σ(W_u x_i + U_u h_{i−1} + b_u)  (cổng cập nhật)
- r_i = σ(W_r x_i + U_r h_{i−1} + b_r)  (cổng đặt lại)
- h̃_i = tanh(W_h x_i + r_i ⊙ (U_h h_{i−1}) + b_h)
- h_i = u_i ⊙ h̃_i + (1 − u_i) ⊙ h_{i−1}

Bi-GRU chạy một GRU xuôi và một GRU ngược trên cùng chuỗi rồi ghép hai trạng thái ẩn, cho ra h_i^k ∈ R^(2H): biểu diễn nút thứ i trong chuỗi thứ k, mang ngữ cảnh cả trước lẫn sau nó.

## Bước 3 – Attention gộp thành vector đồ thị (mục 3.5, công thức 4)

Attention có hai tầng, thay cho việc cố định số chuỗi và độ dài chuỗi:

  h(g_c) = Σ_{k=1}^{K} Σ_{i=1}^{T} ( (1 − a_c)^⌊k/B⌋ · a_c ) · λ_i · h_i^k,  với a_c = p_geo^⌊log2(sz(g_c)+1)⌋

- **Giữa các chuỗi: phân phối hình học trên các nhóm mini-batch.** K chuỗi được chia thành các nhóm B = 5 chuỗi liên tiếp. Chuỗi thứ k nằm ở nhóm thứ ⌊k/B⌋ + 1. Nhóm đầu có trọng số a_c, nhóm sau (1 − a_c)·a_c, rồi (1 − a_c)²·a_c, và cứ thế. Số nhóm kỳ vọng được đọc là 1/a_c, nên học p_geo tức là học số chuỗi hiệu dụng (thay cho p_o).
- **p_geo theo kích thước cascade.** Một p_geo riêng cho mỗi cascade sẽ có quá nhiều bậc tự do. Bài dựa vào nhận xét rằng cascade lớn cần nhiều chuỗi hơn, nên dùng một p_geo chung rồi nâng lũy thừa theo ⌊log2(sz(g_c) + 1)⌋, với sz(g_c) là số nút của g_c. Cascade càng lớn thì a_c càng nhỏ, và trọng số trải ra nhiều nhóm hơn.
- **Trong một chuỗi: phân phối đa thức λ_1, …, λ_T trên T vị trí nút**, với Σ λ_i = 1. Bài nói tầng này cũng có thể dùng cách tương tự (hình học), nhưng thực tế phân phối đa thức chuẩn đã đủ tốt. λ dùng chung cho mọi cascade và thay cho p_j (độ dài chuỗi hiệu dụng).

Cả p_geo và λ được học cùng lúc với phần còn lại của mạng.

## Bước 4 – MLP đầu ra và hàm mất mát

Vector h(g_c) đi qua một MLP gồm vài tầng kết nối đầy đủ, tầng cuối là tầng tuyến tính một chiều: f(g_c) = MLP(h(g_c)). Code của tác giả dùng hai tầng ẩn 32 và 16. Toàn bộ tham số (A, Bi-GRU, λ, p_geo, MLP) được học bằng lan truyền ngược, tối thiểu hoá MSE trên P cascade huấn luyện:

  O = (1/P) Σ_{c=1}^{P} ( f(g_c) − log2(Δs_c + 1) )²

## Luồng tổng và phần bàn giao của Task C

```
G (Task A, global_graph.txt) ─┐
                              ├─> Random walk (deepcas_walk.py): K = 200 chuỗi × T = 10 nút
g_c^t (Task B/Đức, cascade_*.txt) ┘
   -> Embedding x = A·q -> Bi-GRU h_i^k -> Attention (p_geo theo nhóm B = 5, λ theo vị trí)
   -> MLP f(g_c) -> MSE với y = log2(Δs + 1) (nhãn từ cascade_*.txt)
```

Chỉ Bước 1 đọc trực tiếp đồ thị. Từ Embedding trở đi, mọi thứ là tham số học được.

- [`task_c/deepcas_walk.py`](../task_c/deepcas_walk.py): cài Bước 1. Hàm `sample_walks(cascade, global_graph, mode, K=200, T=10, alpha=0.01, seed)` trả về K danh sách mã nút.
- [`task_c/deepcas_model.py`](../task_c/deepcas_model.py): cài Bước 2–4 bằng PyTorch. `walks_to_tensor` đổi các chuỗi sang tensor (N, K, T), rồi `DeepCas(n_nodes)(walks, sizes)` trả về f(g_c).
- [`gen_walks_note.md`](gen_walks_note.md): so sánh `deepcas_walk.py` với `gen_walks.py` trong repo của tác giả.
