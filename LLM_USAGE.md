## LLM Report
- **Date:**
- **Tool Used:**
- **Prompt:**
- **Purpose:**
- **Student overview:** 
==============================
**Date: 01/11/2026 10:32 PM**
- **Tool Used: Google Gemini**
- **Prompt: Với numpy hoặc pandas để tính sự tương quan giữa các biến số và bảng chéo nên dùng các methods gì**
- **Purpose: Hỏi về methods nên dùng do chưa thông thạo về pandas/numpy**
- **Student overview: Kiểm tra lại các methods có đúng theo yêu cầu hay không** 
==============================
**Date: 08/11/2026 10:43 PM**
- **Tool Used: Google Gemini**
- **Prompt: Cho 1 câu hỏi ví dụ tương ứng với tiêu chí D1-D6**
- **Purpose: Hiểu được mỗi tiêu chí đòi hỏi gì từ câu hỏi**
- **Student overview: Hiểu ý nghĩa mỗi tiêu chí để đặt ra câu hỏi** 
==============================
**Date: 03/12/2026 3:47 PM**
- **Tool Used: ChatGPT**
- **Prompt: Câu hỏi ML sau có phù hợp với 6 tiêu chí đã nêu trong phần Requirements for the ML Question không? "Có thể sử dụng các thông tin cá nhân và lối sống để đánh giá nguy cơ tiểu đường của một người hay không?"**
- **Purpose: Kiểm tra mức độ phù hợp của câu hỏi Machine Learning đã lựa chọn với 6 tiêu chí, từ đó sửa lại câu hỏi hoặc đưa ra câu hỏi khác**
- **Student overview: Xem độ phù hợp của câu hỏi cho từng tiêu chí và điều chỉnh câu hỏi cho phù hợp** 
==============================
**Date: 04/12/2026 9:28 PM**
- **Tool Used: ChatGPT**
- **Prompt: Hàm tính Bootstrap CI/ML Pipeline cơ bản là gì?**
- **Purpose: Hiểu được ý nghĩa của 2 hàm trước khi viết các hàm trong code**
- **Student overview:** 
==============================
**Date:**
- **Tool Used: ChatGPT**
- **Prompt: [01_collection_exploration.ipynb] Kiểm tra phần Collection theo template của đề, rút gọn nội dung, bổ sung Numerical columns, kiểm tra mục tổng kết và xác định phần phụ lục có thể bỏ; giải thích đoạn kiểm tra ngoài miền (`source_violation`), chỉ số `ca_hai_n` và các kết luận về ngoại lệ, dữ liệu phân loại.**
- **Purpose: Đối chiếu notebook với yêu cầu PDF để xác định nội dung cần giữ trong Collection, Data exploration và kế hoạch tiền xử lý; hiểu rõ cách kiểm tra chất lượng dữ liệu số và cách diễn giải dữ liệu phân loại.**
- **Student overview: Rà soát lại cấu trúc notebook theo đề, xác nhận vai trò của `source_violation` (đếm giá trị ngoài miền theo cột và đánh dấu hồ sơ có ít nhất một giá trị ngoài miền) và `ca_hai_n` (đếm số ô được cả IQR và z-score gắn cờ trong từng cột; toàn mẫu có 397 hồ sơ trùng và 1.279 hồ sơ có ít nhất một cờ). Hiểu cách đọc tỷ lệ mức vận động, các nhóm ít gặp (`Other`, `Vegan`), kiểm tra danh mục hợp lệ, dữ liệu thiếu ở cột bắt buộc/khoảng trắng thừa và ý nghĩa của nhóm `<MISSING>` để số đếm các câu trả lời như `Never` phản ánh đúng dữ liệu đã ghi nhận.**
==============================
**Date:**
- **Tool Used: ChatGPT**
- **Prompt: [02_analysis.ipynb] Giải thích và diễn đạt lại Câu 1, kiểm tra tiêu chí D1 và D3, nêu lý do chọn mốc 7 giờ và gợi ý Câu 2 theo tiêu chí D2 và D4.**
- **Purpose: Hiểu rõ kỹ thuật xử lý dữ liệu (phép ghép nhiều–một, biến dẫn xuất, cách dùng `pivot` qua ví dụ minh họa) và cách đối chiếu tỷ lệ chung với tỷ lệ trong từng nhóm tuổi để hoàn thiện Câu 1 và chọn Câu 2 phù hợp.**
- **Student overview: Nắm được cách dùng phép ghép nhiều–một, biến dẫn xuất, `pivot` và cách đối chiếu tỷ lệ chung với từng nhóm tuổi; tự chọn câu hỏi về mức vận động và tuổi từ các phương án gợi ý.**
==============================
**Date:**
- **Tool Used: ChatGPT**
- **Prompt: [03_ml_question.ipynb] Gộp phần câu hỏi non-ML vào notebook 03, giữ tên tệp, rút gọn nội dung, đồng bộ câu hỏi với notebook 02 và cập nhật các phát hiện khi đổi Câu 2.**
- **Purpose: Đối chiếu tiêu chí D1–D4, nắm cách trình bày động lực, tiêu chí và phát hiện chính; nhờ LLM biên tập trực tiếp bản nháp dựa trên nội dung có sẵn trong notebook.**
- **Student overview: Kiểm tra bản nháp do LLM viết lại từ nội dung sẵn có, yêu cầu biên tập lại đoạn mở đầu và bổ sung phát hiện của Câu 2 vào phần cảm nhận cho đồng bộ với `02_analysis.ipynb`.**
- ==============================
- Tool Used: ChatGPT 
- Prompt: [01_collection_exploration.ipynb] Hãy hướng dẫn cách khám phá các cột phân loại trong bộ dữ liệu bằng pandas: kiểm tra số lượng giá trị khác nhau, tần suất từng nhóm, giá trị phổ biến, cách viết không nhất quán và cách trình bày các phát hiện trong notebook.
- Purpose: Hiểu cách đánh giá phân bố của từng biến phân loại, nhận diện những nhóm giá trị cần rà soát và trình bày kết quả khám phá dữ liệu có hệ thống.
================================
- Tool Used: ChatGPT 
- Prompt: [01_collection_exploration.ipynb] Với các cột smoking_status, alcohol_consumption và income_bracket, hãy gợi ý cách phân tích dữ liệu thiếu bằng pandas: tính số lượng và tỷ lệ thiếu theo cột, số dòng có giá trị thiếu, các tổ hợp cột cùng thiếu và cách phân biệt NaN với chuỗi rỗng hoặc chỉ chứa khoảng trắng.
- Purpose: Hiểu đầy đủ mức độ và mẫu hình dữ liệu thiếu trước khi chọn phương pháp xử lý; tránh nhầm chuỗi rỗng với một nhãn phân loại hợp lệ hoặc tự ý xóa hồ sơ.
==================================
- Tool Used: ChatGPT 
- Prompt: [src/preprocessing.py] Hãy giúp thiết kế các hàm tiền xử lý biến phân loại trong pandas theo hướng không sửa trực tiếp DataFrame đầu vào: loại bỏ khoảng trắng thừa, chuyển chuỗi rỗng thành giá trị thiếu, sau đó điền Unknown cho những cột được chỉ định; giải thích cách tách từng bước thành hàm dễ kiểm thử.
- Purpose: Hiểu cách tổ chức mã tiền xử lý thành các hàm có nhiệm vụ rõ ràng, giữ lại số dòng và biểu thị minh bạch những giá trị không được cung cấp thay vì xem chúng là dữ liệu đã khôi phục.
==================================
- Tool Used: ChatGPT 
- Prompt: [src/preprocessing.py] Hãy đề xuất cách tìm file diabetes_risk.csv từ thư mục gốc dự án mà không phụ thuộc vào thư mục chạy hiện tại, rồi xuất DataFrame đã xử lý vào data/processed/diabetes_risk.csv với encoding phù hợp để đọc lại bằng Excel và pandas.
- Purpose: Hiểu cách xử lý đường dẫn tương đối ổn định giữa notebook và script, đồng thời chuẩn hóa vị trí và encoding của file dữ liệu sau tiền xử lý.
================================
- Tool Used: ChatGPT 
- Prompt: [environment.yml] Hãy đối chiếu các lệnh import trong notebook và thư mục src với danh sách dependency của Conda, chỉ ra thư viện nào cần khai báo và cách tổ chức phần dependencies để thành viên khác có thể tạo lại môi trường chạy dự án.
- Purpose: Kiểm tra tính nhất quán giữa thư viện thực tế được sử dụng và file môi trường, hạn chế lỗi thiếu package khi cài đặt dự án trên máy khác.
===============================
- Tool Used: ChatGPT 
- Prompt: [03_ml_question.ipynb] Giúp xây dựng câu hỏi Non-ML về hiệu áp, được tính bằng huyết áp tâm thu trừ huyết áp tâm trương, để so sánh nhóm High và Low; câu hỏi cần đáp ứng D3 và D5, nêu rõ biến dẫn xuất, phép so sánh/kiểm định và khoảng tin cậy 95%, kèm motivation.
- Purpose: Chuyển tiêu chí D3–D5 thành một câu hỏi có biến dẫn xuất và bằng chứng định lượng cụ thể; làm rõ lý do câu hỏi đáng nghiên cứu và giới hạn diễn giải.
===============================
- Tool Used: ChatGPT 
- Prompt: [03_ml_question.ipynb] Giúp diễn đạt câu hỏi Non-ML về sự khác biệt BMI giữa các nhóm nguy cơ Low, Moderate và High khi phân tầng/kiểm soát nhóm tuổi; đồng thời yêu cầu kiểm tra độ ổn định của kết luận khi thay đổi cách xử lý ngoại lai BMI. Câu hỏi cần gắn với D4 và D6, có motivation và nêu được bằng chứng cần báo cáo.
- Purpose: Xây dựng câu hỏi phân tích có yếu tố kiểm soát tuổi và phân tích độ nhạy, tránh chỉ so sánh BMI chung mà bỏ qua khả năng khác biệt về cơ cấu tuổi hoặc ảnh hưởng của ngoại lai.
===============================
- Tool Used: ChatGPT 
- Prompt: [02_analysis.ipynb] Hãy rà soát cách trình bày phần phân tích BMI theo nhóm nguy cơ và nhóm tuổi: giải thích vì sao dùng Kruskal–Wallis, cách so sánh các phương án xử lý ngoại lai IQR, và cách phân biệt ý nghĩa thống kê với độ lớn khác biệt thực tế.
- Purpose: Hiểu cách trình bày quy trình phân tích và diễn giải kết quả thận trọng; không kết luận rằng mọi cặp nhóm đều khác nhau chỉ từ kiểm định Kruskal–Wallis hoặc xem p-value nhỏ là bằng chứng về tác động lớn.