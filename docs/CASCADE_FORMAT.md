# Định dạng tệp cascade

Các tệp `cascade_train.txt`, `cascade_val.txt` và `cascade_test.txt` lưu mỗi
cascade trên một dòng. Tệp dùng mã hóa UTF-8, không có dòng tiêu đề; mỗi dòng
có đúng **7 trường**, ngăn cách bằng ký tự tab:

| Vị trí | Tên trường | Kiểu dữ liệu | Ý nghĩa |
|---:|---|---|---|
| 1 | `cascade_id` | chuỗi | Mã bài báo AMiner làm bài gốc của cascade. |
| 2 | `start_node_id` | số nguyên | ID của tác giả đầu tiên bài gốc, tra trong `outp/author_id_map.tsv`. |
| 3 | `num_nodes` | số nguyên không âm | Số nút được liệt kê ở trường 4. |
| 4 | `node_ids` | các số nguyên, cách nhau bằng dấu cách | ID của toàn bộ tác giả trong cascade; mỗi ID lấy từ `outp/author_id_map.tsv`. |
| 5 | `edges` | các bộ ba cách nhau bằng dấu cách, hoặc `null` | Mỗi cạnh có dạng `source:target:weight`. Chỉ xuất cạnh từ `outp/global_graph.txt` khi cả hai đầu mút đều nằm trong trường 4. |
| 6 | `delta_s` | số nguyên không âm | Mức tăng quy mô thô: `|V^(t+Δt)| - |V^t|`. |
| 7 | `label` | số thực hữu hạn | Nhãn hồi quy: `log2(delta_s + 1)`. |

Ví dụ minh họa cấu trúc một dòng (ký hiệu `<TAB>` đại diện cho một ký tự tab):

```text
paper_id<TAB>start_id<TAB>3<TAB>start_id other_id third_id<TAB>start_id:other_id:2 other_id:third_id:1<TAB>4<TAB>2.32192809489
```

Đây chỉ là ví dụ về cú pháp; ID và trọng số trong dữ liệu được tạo ra lấy từ
các tệp đầu vào của dự án. Nếu cascade không có cạnh cảm sinh, trường 5 ghi
đúng chữ `null`. Cascade không rỗng vẫn phải liệt kê các nút ở trường 4. Nút
xuất phát là tác giả đầu tiên của bài gốc và phải có mặt trong danh sách nút.

## Hướng dẫn đọc tệp

Tách mỗi dòng theo tab và yêu cầu đúng 7 trường. Đọc trường 2 và các giá trị ở
trường 4 thành số nguyên; kiểm tra `num_nodes` bằng số ID trong trường 4. Đọc
trường 5 là `null` hoặc danh sách bộ ba phân tách bằng dấu cách; tách từng bộ
ba theo dấu `:` để lấy ID nguồn, ID đích và trọng số dạng số nguyên. Đọc
trường 6 thành số nguyên và trường 7 thành số thực. Kiểm tra mọi đầu mút cạnh
đều thuộc danh sách nút, nút xuất phát thuộc danh sách nút, và nhãn bằng
`log2(delta_s + 1)` trong sai số số thực cho phép.

Dự án có tệp mẫu thật gồm 1.000 dòng tại
[`cascade_sample_1000.txt`](cascade_sample_1000.txt).
