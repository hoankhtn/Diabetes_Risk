# Nhật ký sử dụng LLM
## `Phu_01_collection_exploration.ipynb`

- **Yêu cầu.** Kiểm tra Collection theo template của đề, rút gọn nội dung, bổ sung Numerical columns, kiểm tra mục tổng kết và xác định phần phụ lục nào có thể bỏ. Giải thích đoạn kiểm tra ngoài miền, chỉ số `ca_hai_n` và các kết luận về ngoại lệ, dữ liệu phân loại.
- **Hỗ trợ như trợ giảng.** LLM đối chiếu notebook với PDF. Phần đối chiếu giúp xác định những gì cần giữ trong Collection, Data exploration và kế hoạch tiền xử lý.
- **Kiểm tra chất lượng dữ liệu số.** LLM đọc notebook để xác định `source_violation` được dùng để đếm giá trị ngoài miền theo cột và đánh dấu hồ sơ có ít nhất một giá trị ngoài miền. LLM cũng giải thích `ca_hai_n` đếm số ô được cả IQR và z-score gắn cờ trong từng cột. Khi đếm theo hồ sơ trên toàn bộ mẫu, hai phương pháp có 397 hồ sơ trùng nhau, nên tổng số hồ sơ có ít nhất một cờ là 1.279.
- **Diễn giải dữ liệu phân loại.** LLM giải thích cách đọc tỷ lệ của các mức vận động và các nhóm ít gặp như `Other` và `Vegan`. LLM làm rõ ý nghĩa của kiểm tra danh mục hợp lệ, dữ liệu thiếu ở cột bắt buộc và khoảng trắng thừa. Trong bảng tần suất, nhóm `<MISSING>` ghi nhận ô trống riêng để số đếm của các câu trả lời như `Never` phản ánh đúng dữ liệu đã ghi nhận.

## `Phu_02_analysis.ipynb`

- **Yêu cầu.** Giải thích và diễn đạt lại Câu 1, kiểm tra D1 và D3, nêu lý do chọn mốc 7 giờ, gợi ý Câu 2 theo D2 và D4.
- **Hỗ trợ như trợ giảng.** LLM giải thích phép ghép nhiều–một, biến dẫn xuất, cách dùng `pivot` trên ví dụ minh họa và cách đối chiếu tỷ lệ chung với tỷ lệ trong từng nhóm tuổi. Tôi chọn câu về mức vận động và tuổi từ các phương án gợi ý.

## `Phu_03_ml_question.ipynb`

- **Yêu cầu.** Gộp phần câu hỏi non-ML vào notebook 03, giữ tên tệp, rút gọn nội dung, đồng bộ câu hỏi với notebook 02 và cập nhật các phát hiện khi đổi Câu 2.
- **Hỗ trợ như trợ giảng.** LLM đối chiếu tiêu chí D1–D4 và giải thích cách trình bày động lực, tiêu chí và phát hiện chính.
- **Biên tập trực tiếp.** LLM viết lại bản nháp dựa trên nội dung có sẵn trong notebook. Khi tôi yêu cầu đổi đoạn mở đầu, LLM biên tập lại. Sau đó, LLM bổ sung phát hiện của Câu 2 vào phần cảm nhận theo yêu cầu của tôi.
