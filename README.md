# Diabetes_Risk

Dự án phân tích và dự đoán nhóm nguy cơ đái tháo đường trên bộ dữ liệu tổng hợp `Diabetes Risk Prediction`.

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
├── non_ml_question.md
└── README.md
```

## Thứ tự nội dung trong notebooks

- `01_collection_exploration.ipynb`: **Phần 1 — Thu thập dữ liệu**; **Phần 2 — Khám phá dữ liệu**, sắp xếp theo I. Tổng quát, II. Thống kê mô tả và kiểm tra chất lượng, III. Phân loại các cột, IV. Dữ liệu bị thiếu, V. Phân tích tương quan.
- `02_analysis.ipynb`: phân tích Non-ML theo thứ tự câu hỏi 1 đến 5. Câu hỏi 2 hiện chỉ có câu hỏi và motivation trong tài liệu nguồn, chưa có notebook/kết quả phân tích.
- `03_ml_question.ipynb`: câu hỏi ML, các câu hỏi Non-ML 1–5 theo thứ tự, sau đó là tóm tắt và suy ngẫm.

## Mã nguồn

- `utils.py`: các hàm tiện ích kiểm tra số dòng (`track_rows`) và kiểm chứng phép gộp bảng (`verify_merge`).
- `preprocessing.py`: làm sạch cột số, thay placeholder, phát hiện/lọc ngoại lai, theo dõi thay đổi số dòng; đồng thời chuẩn hóa nhãn phân loại, tách nhóm thiếu thành `Unknown` và xuất dữ liệu đã xử lý.
- `features.py`: tạo biến dẫn xuất hiệu áp (D3) và biến thời gian (D2).
- `stats_and_ml.py`: bootstrap, pipeline ML, GroupShuffleSplit, các mô hình baseline/Logistic Regression/Random Forest và permutation importance.
- `visualization.py`: vẽ phân phối, scatter và số lượng theo nhóm; biểu đồ có tiêu đề, nhãn trục và đơn vị.

## Thiết lập môi trường

Dùng Conda để tạo môi trường từ `environment.yml`:

```bash
conda env create -f environment.yml
conda activate datascience
jupyter lab
```

Môi trường giữ bộ dependency trong bản NTHoan, bao gồm các thư viện được import trong notebooks và mã nguồn (NumPy, pandas, SciPy, scikit-learn, Matplotlib, missingno, seaborn, statsmodels và pyampute).

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Tài liệu chi tiết về quy trình làm sạch số, ngoại lai, kiểm tra số dòng và gộp bảng nằm tại `docs/preprocessing.md`. Danh sách câu hỏi Non-ML và motivation gốc được giữ tại `non_ml_question.md`. Các README và bản environment gốc khác nhau được lưu trong `archive/` để đối chiếu; cache `.pyc` cũ cũng được lưu ngoài `src/` để không ảnh hưởng mã nguồn đã gộp.
