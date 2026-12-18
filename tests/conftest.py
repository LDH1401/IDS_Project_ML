"""Cấu hình chung khi chạy test."""
import os

# Dữ liệu test chỉ vài trăm dòng: XGBoost chạy một luồng nhanh hơn nhiều luồng (đồng bộ giữa các luồng tốn hơn
# phần tính toán), nhất là test tune fit hàng chục mô hình. Đặt trước khi xgboost được import; đặt sẵn biến
# môi trường này thì giữ giá trị đã đặt.
os.environ.setdefault("OMP_NUM_THREADS", "1")
