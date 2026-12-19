# B7 · Ghép Hệ lai 2 tầng (Phân loại trước, Bất thường sau)

> **File code:** [src/models/hybrid.py](file:///d:/IDS_Project_ML/src/models/hybrid.py), [scripts/04_run_anomaly_hybrid.py](file:///d:/IDS_Project_ML/scripts/04_run_anomaly_hybrid.py)  
> **Test:** [tests/test_hybrid.py](file:///d:/IDS_Project_ML/tests/test_hybrid.py) · **Notebook:** [notebooks/B02_anomaly_hybrid.ipynb](file:///d:/IDS_Project_ML/notebooks/B02_anomaly_hybrid.ipynb) (Mục 3)

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Mục tiêu & Kiến trúc Hệ lai 2 tầng
Mỗi tầng có thế mạnh và điểm mù riêng:
- **Tầng 2 (Có giám sát — `BEST_CLASSIFIER = "xgb"`):** Phân loại cực chính xác **đúng tên họ tấn công đã biết**, nhưng lại dễ tin nhầm một cuộc tấn công lạ (**zero-day**) là `Benign`.
- **Tầng 1 (Không giám sát — `HYBRID_DETECTOR = "iforest"` + Conformal `α = 0,01`):** Không phân biệt được tên họ, nhưng nhạy với mọi lưu lượng lệch khỏi `Benign` chuẩn.

**Quy tắc ghép (`hybrid.combine` — phân loại trước, bất thường sau):**
```text
Flow mới ──▶ Tầng 2 (XGBoost)
              ├─ Đoán là họ tấn công X  ──▶ CẢNH BÁO có tên X (giữ nguyên)
              └─ Đoán là Benign         ──▶ Chuyển xuống Tầng 1 (Isolation Forest + Conformal)
                                              ├─ p-value ≤ α (0,01) ──▶ CẢNH BÁO "unknown" (nghi zero-day)
                                              └─ p-value > α        ──▶ BÌNH THƯỜNG (Benign)
```

---

## 2. Hai tính chất toán học quan trọng
1. **Tính đơn điệu của Detection Rate:** Tầng 1 **chỉ THÊM cảnh báo**, không bao giờ xoá cảnh báo của Tầng 2 → luôn đảm bảo $\text{DR}_{\text{hybrid}} \ge \text{DR}_{\text{clf}}$.
2. **Kiểm soát chặt chi phí báo động giả:** Khi Traffic bình thường ở test cùng phân phối với `cal`, Tầng 1 chỉ cộng thêm tối đa $\alpha = 1\%$ FPR.

---

## 3. Giải thích đoạn code quan trọng ([src/models/hybrid.py](file:///d:/IDS_Project_ML/src/models/hybrid.py))

```python
if pred.dtype.kind in "biuf" and isinstance(unknown_label, (int, np.integer)):
    out = pred.copy()
else:
    out = pred.astype(object, copy=True)

rescue_mask = (pred == benign_label) & (pval <= alpha)
out[rescue_mask] = unknown_label
```
- **Bẫy đã xử lý:** Nếu mảng dự đoán chuỗi có độ dài cố định ngắn (ví dụ `<U6` cho `"benign"`), gán `"unknown"` (7 ký tự) trực tiếp sẽ bị cắt cụt thành `"unknow"`! Chuyển `dtype=object` cho nhánh chuỗi giúp giữ nguyên vẹn `"unknown"`, đồng thời nhánh số nguyên vẫn giữ `int` cho kịch bản nhị phân **S4** (`benign_label=0, unknown_label=1`).
- **Quy ước đánh giá (`evaluate.py`):** Nhãn `"unknown"` được tính là **có cảnh báo** (tăng `detection_rate` khi đoán đúng tấn công, tăng `fpr` nếu đoán nhầm Benign), nhưng **không phải 1 lớp trong `macro_f1`** (vì nhãn thật không có lớp `unknown`).

---

## 4. Kết quả thực nghiệm trên S1 & S2 ([b7_hybrid-s1-s2.csv](file:///d:/IDS_Project_ML/results/metrics/b7_hybrid-s1-s2.csv))

| Bộ & Kịch bản | DR (`xgb`) | DR (`hybrid`) | Δ DR | FPR (`xgb`) | FPR (`hybrid`) | Δ FPR | Ca `unknown` cứu thêm *(atk / ben)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **UNSW S1** | 0,9993 | **0,9994** | +0,0001 | 0,0039 | 0,0134 | **+0,0095** | 6.539 *(2 / 6.537)* |
| **UNSW S2** | 0,9984 | **0,9989** | +0,0005 | 0,0105 | 0,0182 | **+0,0077** | 1.599 *(6 / 1.593)* |
| **CIC-2018 S1** | 0,9866 | **0,9869** | +0,0004 | 0,2976 | 0,3070 | **+0,0095** | 2.386 *(19 / 2.367)* |
| **CIC-2018 S2** | 0,9773 | **0,9776** | +0,0003 | 0,1101 | 0,1195 | **+0,0094** | 479 *(5 / 474)* |

- **Kết luận:** Trên S1 & S2 (không có zero-day), `xgb` vốn đã bắt tới `97,7%–99,9%` tấn công, nên Tầng 1 chỉ cần cứu thêm vài ca sót với mức trả giá `ΔFPR` luôn **+0,77% đến +0,95% (< 1%)**. Giá trị thực sự của hệ lai sẽ thể hiện ở **Mốc B8 (Kịch bản Zero-day S3)**.
