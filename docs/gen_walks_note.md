# Đối chiếu `deepcas_walk.py` với `gen_walks.py` của tác giả

Nguồn: [chengli-um/DeepCas](https://github.com/chengli-um/DeepCas), các file `gen_walks/gen_walks.py`, `gen_walks/node2vec.py` và `tensorflow/preprocess.py`. Mình chỉ đọc để tham khảo, không chép code, vì repo không có giấy phép.

## Khác biệt chính

1. **Nút cụt.** Theo bài (mục 3.3), khi gặp nút cụt walker sang trạng thái nhảy J, chọn một nút bất kỳ trong g_c theo công thức (3) rồi đi tiếp. Cả `node2vec_walk` của tác giả (lệnh `break`) lẫn `deepcas_walk.py` đều **cắt chuỗi** khi gặp nút cụt, nên chuỗi có thể ngắn hơn T. Sau đó `preprocess.py` đệm −1 cho đủ T = 10. Ở điểm này code của mình giống code tác giả, chỉ khác bài. Cả hai đều không cài bước nhảy ngẫu nhiên với xác suất p_j ở nút còn hàng xóm; phần này để attention λ học thay.
2. **Cách chọn nút xuất phát.** `gen_walks` lấy mẫu **không hoàn lại** theo từng vòng. Vòng đầu lấy min(|V_c|, K) nút trong mọi nút. Các vòng sau chỉ lấy trong các nút có cạnh đi ra (`roots_noleaf`), đến khi đủ K chuỗi. Vì thế mỗi nút lá xuất phát nhiều nhất một lần, và cascade nhỏ được phủ hết các nút ngay vòng đầu. `deepcas_walk.py` thì lấy K lần **có hoàn lại** trên mọi nút, nên nút lá có thể tạo ra rất nhiều chuỗi dài 1.
3. **Điểm của nút xuất phát.** Ở cả ba chế độ, `gen_walks` dùng bậc ra có trọng số trên đồ thị đã gán trọng số chuyển: P(v) ∝ Σ_{u∈N_c(v)} (sc(u) + α). Nút lá được gán α. `deepcas_walk.py` dùng đúng công thức (3) của bài: P(v) ∝ sc(v) + α. Ở chế độ edge, mình cộng trọng số cạnh mà không cộng α cho từng cạnh.
4. **Trọng số ở chế độ edge.** `gen_walks` luôn lấy trọng số cạnh (v, u) từ `global_graph.txt`. Cạnh không có trong G có trọng số 0 + α. `deepcas_walk.py` lấy trọng số trong cascade trước, không có mới tra trong G, và mặc định là 1.
5. **Cascade không có cạnh.** `gen_walks` dựng đồ thị chỉ từ danh sách cạnh, nên cascade chỉ có nút gốc sẽ không sinh chuỗi nào (và nút cô lập bị bỏ qua). `deepcas_walk.py` trả về K chuỗi `[gốc]`.

Phần giống nhau: node2vec với p = q = 1 chính là random walk bậc nhất, P(u | v) ∝ sc(u) + α, cùng α = 0.01, K = 200, T = 10. Code tác giả lấy mẫu bằng bảng alias, còn code mình tìm nhị phân trên CDF; hai cách cho cùng phân phối.

## Việc nên làm tiếp

- Thêm vào `deepcas_walk.py` tuỳ chọn `start="author"` để chọn nút xuất phát giống điểm 2–3 (không hoàn lại, vòng sau bỏ nút lá), rồi so sánh MSE của hai cách.

## Định dạng file cần báo nhóm (Khoa, Đức)

- `global_graph.txt` của tác giả ngăn mã nút và danh sách hàng xóm bằng **hai tab**: `node_id\t\tnbr:w\tnbr:w…` (nút không có hàng xóm ghi `null`). File `outp/global_graph.txt` hiện chỉ dùng một tab và có xuống dòng kiểu CRLF.
- Mỗi dòng cascade của tác giả có **6 trường**: `graph_id \t các nút gốc (cách nhau bởi dấu cách) \t org_date \t num_nodes \t source:target:weight … \t nhãn`. `preprocess.py` đọc kích thước ở **trường thứ 4** (`profile[3]`) và nhãn ở trường cuối. Nhãn là Δs thô (có thể nhiều giá trị cho nhiều Δt, cách nhau bởi dấu cách), rồi mới tự tính log2(Δs + 1). Bảng phân công mô tả 5 trường (không có `org_date`). Nhóm nên chốt một trong hai: giữ đúng 6 trường như tác giả, hoặc ghi rõ thứ tự trường trong README của Đức.
- `size_bucket` trong `deepcas_model.py` dùng `num_nodes` (số nút tại t) làm sz(g_c), giống `preprocess.py`.
