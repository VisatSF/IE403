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

## Số đo thực tế trên dữ liệu cascade và quyết định về trạng thái nhảy

Đo bằng `task_c/build_walks.py` (`K = 200`, `T = 10`, `α = 0.01`, `seed = 42`):

| Bộ dữ liệu | Chế độ | Tập | Số cascade | Không cạnh (%) | Độ dài TB | Độ dài TB (có cạnh) | Cắt vì nút cụt (%) | Cắt vì nút cụt (có cạnh, %) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Bản cuối (`outp/cascades`) | `deg_G` | train | 122,797 | 65.71% | 2.778 | 6.186 | 81.69% | 46.59% |
| Bản cuối (`outp/cascades`) | `deg_G` | val | 21,927 | 77.85% | 2.057 | 5.773 | 89.16% | 51.05% |
| Bản cuối (`outp/cascades`) | `deg_G` | test | 21,336 | 80.38% | 1.907 | 5.621 | 90.72% | 52.71% |
| Bản cuối (`outp/cascades`) | `edge` | train | 122,797 | 65.71% | 2.901 | 6.544 | 81.52% | 46.11% |
| Bản cuối (`outp/cascades`) | `edge` | val | 21,927 | 77.85% | 2.203 | 6.431 | 88.21% | 46.78% |
| Bản cuối (`outp/cascades`) | `edge` | test | 21,336 | 80.38% | 2.039 | 6.294 | 89.86% | 48.32% |
| Bản cũ (`644d4e8e`, 5 cột) | `deg_G` | train | 248,179 | 82.39% | 2.257 | 8.138 | 86.30% | 22.21% |

Lệnh chạy lại trên bản cuối:

```bash
python task_c/build_walks.py --cascade-dir outp/cascades --mode deg_G --seed 42
python task_c/build_walks.py --cascade-dir outp/cascades --mode edge --seed 42
```

**Quyết định: KHÔNG cài trạng thái nhảy nối tiếp bên trong cùng một chuỗi dài `T = 10`**, tiếp tục giữ cơ chế cắt chuỗi khi gặp nút cụt và đệm `PAD = 0` (khớp với `node2vec_walk` trong `chengli-um/DeepCas`), vì:

1. **65.71%–80.38% cascade bản cuối không có cạnh cảm sinh** (tỉ lệ cắt toàn tập 81.69%–90.72% chủ yếu đến từ các cascade chỉ gồm nút cô lập, có độ dài chuỗi bằng 1). Nếu nhảy sang một nút bất kỳ rồi nối tiếp vào cùng chuỗi, Bi-GRU sẽ học các cặp nút kề nhau không hề tồn tại cạnh trích dẫn trong `g_c`, làm nhiễu đại diện chuỗi trên đa số dữ liệu.
2. **Trên nhóm cascade thực sự có cạnh** (34.29% tập train), độ dài chuỗi trung bình đã đạt **6.186** (`deg_G`) và **6.544** (`edge`) trên tối đa `T = 10`, tỉ lệ cắt vì nút cụt chỉ còn **46.59%** (`deg_G`) và **46.11%** (`edge`). Việc dừng chuỗi tại nút cụt để sang chuỗi kế tiếp trong `K = 200` chuỗi đóng vai trò bước nhảy về phân phối khởi tạo công thức (3) mà không làm biến dạng thứ tự cạnh trong một chuỗi Bi-GRU.

## Định dạng file (đã chốt với nhóm ở Tuần 3)

- `outp/global_graph.txt`: dùng 1 tab (`node_id\tnbr:w...`), bộ đọc `task_c/data_loader.py` chấp nhận cả LF và CRLF, cả 1 tab và 2 tab.
- `outp/cascades/cascade_*.txt`: đã chuyển sang định dạng chuẩn **7 trường** theo [`docs/CASCADE_FORMAT.md`](CASCADE_FORMAT.md) (`cascade_id`, `start_node_id`, `num_nodes`, `node_ids`, `edges`, `delta_s`, `label`); `data_loader.py` hỗ trợ tự nhận diện cả định dạng 7 trường mới và 5 trường cũ.
- `size_bucket` trong `deepcas_model.py` dùng `num_nodes` (số nút tại t) làm sz(g_c), giống `preprocess.py`.
