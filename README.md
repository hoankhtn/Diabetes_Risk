# Diabetes_Risk
- LLM_USAGE.md: Những hoạt động dùng AI
- __init__.py: File này để nhận diện src đang ở đâu và chạy
- utils.py: Các hàm tiện ích, kiểm tra số dòng (Row count check)
- preprocessing.py: Làm sạch dữ liệu số, chuỗi, ngoại lai, missing data
- features.py: Gộp bảng (D1), tách năm/tháng/ngày/thứ từ cột ngày (D2), tạo biến phái sinh áp lực mạch (D3)
- stats_and_ml.py: Kiểm định/Bootstrap (D5), Robustness (D6) & ML Pipeline
- visualization.py: Vẽ phân phối, scatter và số lượng theo nhóm; biểu đồ có tiêu đề, nhãn trục kèm đơn vị và chú giải
