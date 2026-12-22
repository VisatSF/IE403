# Báo cáo tổng hợp: tái hiện DeepCas trên AMiner (IE403)

Bài tham chiếu: Cheng Li, Jiaqi Ma, Xiaoxiao Guo, Qiaozhu Mei, *DeepCas: an End-to-end Predictor of Information Cascades*, WWW 2017 (arXiv 1611.05373).
Phạm vi: AMiner DBLP Citation Network V8, t = 1 năm, Δt = 1 năm. Twitter, t = 2 và 3 năm nằm ngoài phạm vi.

## 1. Tóm tắt kết quả

- Dựng được đủ pipeline từ dữ liệu thô đến dự đoán, chạy lại được từ đầu (mục 7).
- Bộ dữ liệu là **bản tái hiện gần đúng**: số cascade train và số nút trung bình gần Table 1, nhưng val và test khác bài. Cách bài chọn cascade không được nêu, nên ngưỡng kích thước cascade là giả định của nhóm.
- **Kết quả chính:** trên bộ dữ liệu của nhóm, DeepCas đúng bài (test MSE 1.63) chỉ nhỉnh hơn mức dự đoán hằng số (1.68) và **kém đáng kể** so với các baseline đặc trưng thủ công (1.19 đến 1.21). Chênh lệch với baseline có ý nghĩa thống kê (kiểm định t ghép cặp, p < 0.001); chênh lệch với mức hằng số thì không (p = 0.37). Đây khác với kết luận của bài gốc, và nhóm báo đúng số đo được.
- **Cải tiến thử nghiệm (mở rộng, không có trong bài):** nối kích thước cascade log2(sz + 1) vào đầu vào MLP đưa test MSE xuống **1.352 ± 0.039** (3 seed), tốt hơn mức hằng số có ý nghĩa thống kê (p < 0.001) nhưng vẫn kém baseline đặc trưng (p từ 0.006 đến 0.015).

## 2. Dữ liệu và đồ thị toàn cục G

| Chỉ số | Nhóm | Bài (Table 1) |
|---|---:|---:|
| Số nút | 133,857 | 131,415 |
| Số cạnh | 2,266,378 | 842,542 |

- Nút là tác giả, cạnh A -> B nếu A được B trích dẫn, G dựng từ trích dẫn 1992 đến 2002, trọng số cạnh bằng số cặp (bài được trích dẫn, bài trích dẫn) nối hai tác giả.
- Số nút lệch +1.86%, phù hợp với việc nút là tác giả. Số cạnh gấp 2.69 lần bài; nhiều khả năng do tích Descartes giữa các nhóm đồng tác giả, nhưng nhóm chưa tách riêng yếu tố này.
- Hai cách dựng khác (chỉ tác giả đầu; đếm ở mức bài báo) đã chạy lại và lặp lại đúng kết quả cũ. Cách mức bài báo có 717,353 cạnh (trong khoảng 20% quanh 842,542) nhưng nút là bài báo (309,761 nút), sai thực thể.
- 26.1% nút không có cạnh đi ra. Tên tác giả chưa chuẩn hóa: chuẩn hóa chuỗi đơn giản chỉ gộp được 29 nút (`docs/NAME_NORMALIZATION.md`).

## 3. Bộ cascade và nhãn

Chi tiết trong `docs/report/task_b_tien_duc.md` và `docs/CASCADE_FORMAT.md`.

- V^t gồm tác giả bài gốc và tác giả các bài trích dẫn trong năm y đến y+1; cạnh là đồ thị con của G cảm sinh bởi V^t; nhãn y = log2(Δs + 1), Δs = |V^(t+Δt)| - |V^t|.
- Giảm 50% cascade Δs = 0 trong từng tập; chia theo năm: train 2003 đến 2007, val 2008, test 2009.
- **Cấu hình chính: kích thước V^t >= 10 (giả định của nhóm).** Không lọc thì có hơn 120,000 cascade train với 2.9 nút trung bình, xa Table 1 (3,044 cascade, 16.4 nút). Ngưỡng 10 nút đưa số liệu về gần nhất trong các ngưỡng thử.

| | Train | Val | Test |
|---|---:|---:|---:|
| Số cascade (nhóm / bài) | 3,979 / 3,044 | 443 / 509 | 405 / 517 |
| Nút TB (nhóm / bài) | 15.97 / 16.4 | 16.94 / 10.6 | 16.07 / 8.8 |
| Cạnh TB (nhóm / bài) | 23.55 / 56.8 | 16.99 / 29.5 | 11.87 / 22.6 |

Độ lệch còn lại: cascade val, test của nhóm lớn hơn bài (nút trung bình 16 so với 10.6 và 8.8) và số cạnh trung bình thấp hơn bài. Vì vậy **không so MSE tuyệt đối với Table 2 của bài**.

## 4. Mô hình DeepCas

Chi tiết trong `docs/report/task_c_thanh_dat.md` và `docs/Tom_tat_DeepCas.md`.

- K = 200 chuỗi random walk, T = 10 nút, alpha = 0.01, ba chế độ xác suất chuyển (`edge`, `deg_c`, `deg_G`).
- Embedding 50 chiều, Bi-GRU 32 mỗi chiều, attention hai tầng theo công thức (4): phân phối hình học trên nhóm B = 5 chuỗi với a_c = p_geo^floor(log2(sz + 1)), phân phối đa thức λ trên T vị trí; MLP 32, 16, 1; mất mát MSE.
- Embedding được khởi tạo bằng node2vec (p = q = 1) trên G bằng `task_c/embed_nodes.py`, như bài.
- Random walk cắt chuỗi ở nút cụt, giống code của tác giả và khác mô tả của bài (chi tiết trong `docs/gen_walks_note.md`). Trên cascade mới: chuỗi dài trung bình 6.96 (`edge`) và 6.06 (`deg_G`) ở tập train; 46% (`edge`) và 51% (`deg_G`) chuỗi bị cắt vì nút cụt.

## 5. Kết quả thực nghiệm

Thước đo: MSE trên y = log2(Δs + 1). Tập test có 405 cascade. Số liệu đọc từ `outp/model_comparison.json`, `outp/baseline_results.json` và `task_c/results/*.json`.

| Mô hình | Số seed | Val MSE | Test MSE |
|---|---:|---:|---:|
| Dự đoán hằng số (trung bình train) | 1 | 1.873 | 1.684 |
| Hồi quy tuyến tính (8 đặc trưng) | 1 | 1.792 | 1.190 |
| Gradient Boosting (8 đặc trưng) | 3 | 1.266 | 1.211 ± 0.012 |
| Features-deep, MLP (8 đặc trưng) | 3 | 1.285 | 1.193 ± 0.010 |
| DeepCas đúng bài, node2vec cố định, `deg_G` | 1 | 1.765 | 1.635 |
| DeepCas đúng bài, node2vec cố định, `edge` | 1 | 1.759 | 1.627 |
| DeepCas đúng bài, embedding học từ đầu, `edge` | 1 | 2.128 | 2.048 |
| **DeepCas + kích thước cascade (mở rộng), `deg_G`** | 3 | 1.403 | **1.352 ± 0.039** |

Ghi chú về các dòng DeepCas:
- Embedding học từ đầu cho 133,857 tác giả trên chỉ 3,979 cascade bị quá khớp nặng (train MSE 1.24, val 2.13, test 2.05, tệ hơn mức hằng số). Khởi tạo node2vec và giữ cố định cải thiện rõ.
- Cấu hình tinh chỉnh embedding (khởi tạo node2vec, dropout 0.2, lr 1e-3) chỉ chạy được 3 epoch trong trần thời gian vì máy bị tranh chấp CPU, test MSE 2.50, **chưa kết luận được**; không đưa vào bảng so sánh.
- Dòng `edge` không có dự đoán từng mẫu nên không tham gia kiểm định ghép cặp; dòng `deg_G` có.
- Dòng "DeepCas + kích thước cascade" là **mở rộng của nhóm**, không phải kiến trúc của bài: log2(sz + 1) / 4 được nối vào h(g_c) trước MLP (tuỳ chọn `--size-feature`). Ba seed 42, 43, 44 cho test MSE 1.392, 1.315, 1.349. Mỗi lần chạy dùng trần thời gian 1800 giây và dừng ở epoch 14 hoặc 15; epoch tốt nhất theo val là 12, 14 và 13, tức gần cuối quá trình, nên số này có thể còn cải thiện chút ít nếu huấn luyện lâu hơn.

**Kiểm định t ghép cặp** trên bình phương sai số từng cascade test (với nhóm nhiều seed, dùng sai số bình phương trung bình qua seed; chênh lệch âm nghĩa là DeepCas tốt hơn):

| DeepCas | So với | Chênh lệch MSE | CI 95% | p |
|---|---|---:|---:|---:|
| Đúng bài | Dự đoán hằng số | -0.049 | [-0.158, +0.060] | 0.374 |
| Đúng bài | Hồi quy tuyến tính | +0.445 | [+0.250, +0.640] | < 0.0001 |
| Đúng bài | Gradient Boosting | +0.424 | [+0.221, +0.627] | < 0.0001 |
| Đúng bài | Features-deep (MLP) | +0.442 | [+0.233, +0.651] | < 0.0001 |
| + kích thước | Dự đoán hằng số | -0.332 | [-0.462, -0.202] | < 0.0001 |
| + kích thước | Hồi quy tuyến tính | +0.162 | [+0.046, +0.277] | 0.0061 |
| + kích thước | Gradient Boosting | +0.141 | [+0.028, +0.255] | 0.0150 |
| + kích thước | Features-deep (MLP) | +0.159 | [+0.044, +0.274] | 0.0068 |

Quan sát thêm: trong Gradient Boosting, `num_nodes` (kích thước cascade) là đặc trưng quan trọng nhất (44.4%). DeepCas chỉ nhận kích thước qua trọng số attention a_c, nên đây có thể là một lý do nó không khai thác được tín hiệu này. Giả thuyết này được ủng hộ một phần bởi thí nghiệm mở rộng ở trên: nối kích thước vào MLP giảm test MSE từ 1.635 xuống 1.352. Nhưng mô hình mở rộng vẫn kém baseline đặc trưng khoảng 0.14 đến 0.16 MSE, nên phần còn lại chưa được giải thích; có thể do chưa huấn luyện đủ lâu hoặc do 8 đặc trưng thủ công (mật độ, bậc trong G, PageRank) chứa thông tin mà embedding cố định không có.

## 6. Hạn chế

1. Ngưỡng kích thước cascade là giả định; cách bài chọn cascade chưa xác nhận được. Cascade val, test và số cạnh trung bình khác bài.
2. Huấn luyện chỉ trên CPU, mỗi lần chạy có trần thời gian (900 đến 1800 giây); DeepCas đúng bài chỉ có một seed (42), cấu hình mở rộng có ba seed; siêu tham số chưa tinh chỉnh. Cấu hình `edge` dừng ở trần thời gian khi epoch 15 chưa chạy hết; kết quả phụ thuộc phần nào vào tốc độ máy. Chưa dùng RMSProp và điều chuẩn L2 như tác giả.
3. Random walk cắt chuỗi ở nút cụt (khác mô tả của bài) vì không có bước nhảy sang nút bất kỳ.
4. Nhãn của bài gốc 2007 dùng trích dẫn đến hết 2009; thời gian chỉ chính xác đến năm.
5. Tên tác giả chưa chuẩn hóa sâu; G dày hơn G của bài.
6. DeepCas đúng bài chỉ có một seed nên chưa có khoảng tin cậy qua nhiều lần huấn luyện; kiểm định t chỉ phản ánh độ biến thiên giữa các cascade test.

## 7. Chạy lại từ đầu

```bash
pip install -r requirements.txt -r task_c/requirements.txt scikit-learn gensim python-pptx
# dblp.v8/dblp.txt: tải dblp.v8.tgz từ trang AMiner Citation (không đưa lên git)
python build_global_graph.py                               # G, author_id_map.tsv, global_graph.txt
python build_cascades.py --input dblp.v8/dblp.txt          # 3 file cascade, README Task B (khoảng 3 phút)
python baseline_cascade.py --cascade-dir outp/cascades     # baseline
python task_c/embed_nodes.py --out outp/node2vec_50.npy    # node2vec
python task_c/train_deepcas.py --run-name n2v_frozen_degG --walk-mode deg_G \
    --pretrained-emb outp/node2vec_50.npy --freeze-emb --epochs 15 --batch-size 64 \
    --eval-batch-size 256 --lr 2e-3 --time-limit 900 --seed 42
python task_c/train_deepcas.py --run-name n2v_size_degG_s42 --walk-mode deg_G \
    --pretrained-emb outp/node2vec_50.npy --freeze-emb --size-feature --epochs 15 --batch-size 64 \
    --eval-batch-size 256 --lr 2e-3 --time-limit 1800 --seed 42     # lặp lại với --seed 43, 44
python compare_models.py --deepcas task_c/results/n2v_frozen_degG_preds.npz \
    --group "DeepCas + kích thước=task_c/results/n2v_size_degG_s42_preds.npz,task_c/results/n2v_size_degG_s43_preds.npz,task_c/results/n2v_size_degG_s44_preds.npz"
python make_slides.py
```

Kiểm thử: `python -m unittest test_build_cascades test_baseline_cascade` và `cd task_c && pytest -q`.
