# Diabetes_Risk — Phân tích và dự đoán nguy cơ đái tháo đường

Nhóm 16 phân tích các yếu tố liên quan đến nhãn nguy cơ cao và đánh giá khả năng phân loại ba mức nguy cơ khi chưa có kết quả đường huyết lúc đói và HbA1c.

## Thành viên và phân công

Bảng phân công dựa trên 30 đầu việc trong `Jira.csv`, mỗi thành viên phụ trách 10 đầu việc.

| Thành viên | MSSV | Tài khoản Jira | Câu hỏi phụ trách |
| --- | --- | --- | --- |
| Lê Hữu Minh Phú | 24127103 | PH Plus | 1 và 2 |
| Nguyễn Tài Hoàn | 24127375 | Hoàn Nguyễn Tài | 3 và 4 |
| Hồ Gia Phúc | 24127217 | hogiaphuca | 5 và 6 (ML) |

| Giai đoạn | Minh Phú | Tài Hoàn | Gia Phúc |
| --- | --- | --- | --- |
| Khởi động và thu thập dữ liệu | Tìm và đánh giá bộ dữ liệu, xin giảng viên duyệt, viết phần thu thập dữ liệu. | Khởi tạo kho GitHub, tổ chức thư mục và thiết lập môi trường Conda. | Rà soát notebook công khai và tạo khung nhật ký `LLM_USAGE.md`. |
| Khám phá dữ liệu | Khảo sát phân phối và ngoại lai của các biến số. | Mô tả kích thước, ý nghĩa và kiểu dữ liệu của các cột, khảo sát biến phân loại và dữ liệu thiếu. | Kiểm tra dòng trùng, dòng trống và cột dư thừa, phân tích quan hệ giữa các biến và tổng kết phần khám phá. |
| Xây dựng mã nguồn | Viết hàm kiểm tra số dòng, phép gộp bảng và làm sạch cột số. | Viết hàm làm sạch chuỗi, xử lý dữ liệu thiếu và xuất dữ liệu đã xử lý. | Xây dựng các hàm tạo đặc trưng, trực quan hóa, thống kê và học máy. |
| Thiết kế và phân tích câu hỏi | Nêu lý do chọn câu 1–2, phân tích và trực quan hóa kết quả. | Nêu lý do chọn câu 3–4, phân tích và trực quan hóa kết quả. | Thiết kế câu 5–6, phân tích và trực quan hóa câu 5, xây dựng và đánh giá mô hình cho câu 6, kiểm soát rò rỉ dữ liệu. |
| Tổng kết và rà soát | Viết phát hiện chính và README, rà soát câu 3–4. | Viết phần hạn chế, rà soát câu 5–6 và tổng hợp nhật ký sử dụng LLM. | Viết hướng phát triển và kiểm tra khả năng tái lập kết quả. |
| Slide và thuyết trình | Trình bày phần mở đầu và câu 1–2. | Soạn slide mở đầu, khám phá dữ liệu và câu 3–4. Trình bày phần khám phá và câu 3–4. | Soạn slide câu 1–2, câu 5–6 và tổng kết, xuất PDF. Trình bày câu 5–6 và kết luận. |

Cả ba thành viên cùng viết phần suy ngẫm cá nhân, tập dượt thuyết trình và hướng dẫn nhau sử dụng mã nguồn.

## Cấu trúc dự án

```text
Diabetes_Risk/
├── data/
│   ├── raw/diabetes_risk.csv
│   └── processed/diabetes_risk.csv
├── notebooks/
│   ├── 01_collection_exploration.ipynb
│   ├── 02_analysis.ipynb
│   └── 03_ml_question.ipynb
├── src/
│   ├── features.py
│   ├── preprocessing.py
│   ├── stats_and_ml.py
│   ├── utils.py
│   └── visualization.py
├── docs/preprocessing.md
├── tests/test_preprocessing.py
├── environment.yml
├── LLM_USAGE.md
└── README.md
```

## Dữ liệu

- **Nguồn** — [Diabetes Risk Prediction trên Kaggle](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction) do Mansi Aggarwal (`mansiaggarwal88`) công bố. Nhóm sử dụng phiên bản 1 ngày 13/08/2026 với giấy phép [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
- **Quy mô** — [CSV gốc](data/raw/diabetes_risk.csv) gồm 15.000 hồ sơ, 19 cột và 15.000 mã `patient_id` khác nhau. Mỗi dòng mô tả một hồ sơ với thông tin nhân khẩu học, tiền sử gia đình, lối sống, số đo cơ thể, huyết áp và xét nghiệm.
- **Biến mục tiêu** — `diabetes_risk` gồm 9.000 hồ sơ `Low` (60%), 3.750 `Moderate` (25%) và 2.250 `High` (15%). Tỷ lệ `High` trong các phân tích là tỷ lệ hồ sơ mang nhãn nguy cơ cao.
- **Dữ liệu thiếu** — Notebook 01 gán nhãn `Unknown` cho giá trị thiếu ở `smoking_status`, `alcohol_consumption` và `income_bracket`. Notebook 03 đọc lại CSV gốc và xử lý giá trị thiếu trong quy trình huấn luyện.

## Câu hỏi và phát hiện chính

### Sáu câu hỏi nghiên cứu

Các câu hỏi dưới đây theo phần I và II của [notebook 03](notebooks/03_ml_question.ipynb).

1. **Giấc ngủ và BMI** — Tỷ lệ `High` ở nhóm vừa ngủ ít vừa có BMI cao khác thế nào so với các nhóm chỉ có một hoặc không có cả hai đặc điểm? BMI cao được xác định theo trung vị của nhóm cùng tuổi và giới trong mẫu.
2. **Mức vận động và tuổi (D2 + D4)** — Tỷ lệ `High` khác nhau thế nào giữa ba mức vận động, và chênh lệch đó có còn xuất hiện khi so sánh những người cùng nhóm tuổi không?
3. **Hiệu áp** — Hiệu áp (huyết áp tâm thu trừ huyết áp tâm trương) chênh lệch bao nhiêu giữa nhóm `High` và `Low`? Chênh lệch có ý nghĩa thống kê không và khoảng tin cậy 95% là bao nhiêu?
4. **BMI và tuổi** — Khi so sánh trong cùng nhóm tuổi, BMI có còn khác nhau giữa ba mức nguy cơ không? Kết luận có thay đổi theo cách xử lý ngoại lai của BMI không?
5. **Vòng eo và tuổi** — Trong từng nhóm tuổi, tỷ lệ `High` giữa hai nhóm trên và dưới ngưỡng vòng eo có khác biệt có ý nghĩa thống kê không? Mức chênh lệch thay đổi thế nào theo tuổi?
6. **Phân loại nguy cơ bằng học máy** — Khi chưa có kết quả đường huyết lúc đói và HbA1c, mô hình có thể phân loại nguy cơ dựa trên thông tin cá nhân, tiền sử gia đình và các chỉ số cơ thể không?

### Phát hiện chính

Phần III của notebook 03 tổng hợp sáu phát hiện từ quá trình khám phá và phân tích dữ liệu.

1. **Ngủ ít và BMI cao** — Nhóm có cả hai đặc điểm có tỷ lệ `High` cao nhất, **21,53%** (443/2.058 hồ sơ), cao hơn nhóm chỉ có BMI cao 2,09 điểm phần trăm.
2. **Giờ ngủ theo từng mức BMI** — So với nhóm ngủ từ 7 giờ mỗi đêm, nhóm ngủ dưới 7 giờ có tỷ lệ `High` cao hơn 1,64 điểm phần trăm khi BMI không cao và 2,09 điểm phần trăm khi BMI cao. Hai mức chênh chỉ cách nhau **0,45 điểm phần trăm**.
3. **Vận động sau khi chuẩn hóa theo tuổi** — Nhóm vận động nhiều có tỷ lệ `High` thấp hơn nhóm ít vận động ở cả bốn nhóm tuổi. Sau chuẩn hóa, chênh lệch chung giảm từ **11,23 xuống 8,50 điểm phần trăm**.
4. **Vận động theo nhóm tuổi** — Chênh lệch tỷ lệ `High` giữa nhóm vận động ít và nhiều là **0,57 điểm phần trăm** ở tuổi 18–29 và **14,38 điểm phần trăm** ở tuổi từ 60 trở lên.
5. **Tương quan giữa các chỉ số** — BMI và vòng eo có tương quan mạnh (r = 0,936). Đường huyết lúc đói và HbA1c cũng có tương quan mạnh (r = 0,913).
6. **Tiền sử gia đình** — Tỷ lệ `High` ở nhóm có tiền sử gia đình mắc đái tháo đường là **19,7%**, so với **12,5%** ở nhóm không có tiền sử gia đình.

### Kết quả mô hình cho câu 6

Notebook 03 chia dữ liệu theo `patient_id` với 70% để huấn luyện và 30% để kiểm tra. Mô hình loại mã hồ sơ, `fasting_blood_sugar` và `hba1c_level` khỏi đầu vào. Macro F1 lấy trung bình F1 của ba lớp với trọng số bằng nhau.

| Mô hình | Macro F1 trên tập kiểm tra |
| --- | ---: |
| DummyClassifier (luôn dự đoán lớp phổ biến nhất) | 0,251 |
| Logistic Regression | 0,400 |
| Random Forest | 0,400 |

Cả hai mô hình đều vượt mức cơ sở nhưng khả năng phân loại còn hạn chế. BMI, tuổi và vòng eo là ba biến nổi bật theo phép đo tầm quan trọng bằng hoán vị của Random Forest.

## Cách chạy dự án

CSV đã có trong kho mã nguồn. Trên Windows, mở Anaconda Prompt tại thư mục chứa `environment.yml`. Tệp môi trường cố định một số bản dựng riêng cho Windows.

```bash
conda env create -n datascience -f environment.yml
conda activate datascience
jupyter lab
```

Trong JupyterLab, chọn kernel Python của môi trường `datascience` và chạy **Run All Cells** cho từng notebook theo thứ tự sau.

1. 01_collection_exploration.ipynb — kiểm tra nguồn, phân phối, ngoại lai, dữ liệu thiếu và tương quan.
2. 02_analysis.ipynb — tái hiện các bảng, kiểm định và biểu đồ cho câu 1–5.
3. 03_ml_question.ipynb — huấn luyện và so sánh các mô hình cho câu 6, xem câu hỏi và lý do chọn đề tài cho câu 1–5, sau đó đọc phần tổng kết và hạn chế.

Cả ba notebook đều đọc dữ liệu gốc. Để kiểm thử phần tiền xử lý, chạy lệnh sau tại thư mục gốc trong môi trường đã kích hoạt.

```bash
python -m unittest discover -s tests -v
```

## Mã nguồn

- `utils.py`: các hàm tiện ích kiểm tra số dòng (`track_rows`) và kiểm chứng phép gộp bảng (`verify_merge`).
- `preprocessing.py`: làm sạch cột số, thay placeholder, phát hiện/lọc ngoại lai, theo dõi thay đổi số dòng, đồng thời chuẩn hóa nhãn phân loại, tách nhóm thiếu thành `Unknown` và xuất dữ liệu đã xử lý.
- `features.py`: tạo biến dẫn xuất hiệu áp (D3) và biến thời gian (D2).
- `stats_and_ml.py`: bootstrap, pipeline ML, GroupShuffleSplit, các mô hình baseline/Logistic Regression/Random Forest và permutation importance.
- `visualization.py`: vẽ phân phối, scatter và số lượng theo nhóm, biểu đồ có tiêu đề, nhãn trục và đơn vị.

Xem thêm [quy trình tiền xử lý](docs/preprocessing.md) và [nhật ký sử dụng LLM](LLM_USAGE.md).
