# B13 — So sánh hai cách xếp Hệ lai 2 tầng: Phân loại trước vs Lọc bất thường trước

> Tài liệu giải thích phần **B13 (mở rộng)**: kiểm chứng bằng số liệu thực nghiệm xem nên đặt `XGBoost` trước (`combine`) hay `Isolation Forest` trước (`combine_filter_first`).
> File liên quan: [src/models/hybrid.py](file:///d:/IDS_Project_ML/src/models/hybrid.py), [B05_conformal.ipynb](file:///d:/IDS_Project_ML/notebooks/B05_conformal.ipynb), [b13_order-comparison.csv](file:///d:/IDS_Project_ML/results/metrics/b13_order-comparison.csv), [b13_order-comparison.png](file:///d:/IDS_Project_ML/results/figures/b13_order-comparison.png).

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Hai kiến trúc đối lập nhau như thế nào?

Giả sử ta có sẵn dự đoán của Tầng 2 (`XGBoost`) và Conformal p-value của Tầng 1 (`Isolation Forest`, $\alpha = 0,01$):

| Tình huống đầu vào | Cách 1: **Phân loại trước (`combine`)** [Đề tài chọn] | Cách 2: **Lọc bất thường trước (`combine_filter_first`)** |
|---|---|---|
| `XGBoost` nói tấn công `dos`, nhưng Tầng 1 nói bình thường ($p > 0,01$) | Giữ nhãn **`dos`** (tin Tầng 2 cho tấn công đã biết) | Bị **xoá thành `benign`** (không bao giờ tới được `XGBoost`) |
| `XGBoost` nói `dos` VÀ Tầng 1 thấy bất thường ($p \le 0,01$) | Giữ nhãn **`dos`** | Giữ nhãn **`dos`** |
| `XGBoost` nói `benign`, nhưng Tầng 1 thấy bất thường ($p \le 0,01$) | Cứu thành **`unknown`** | Cứu thành **`unknown`** |
| Cả hai đều nói bình thường | **`benign`** | **`benign`** |

---

## 2. Kết quả thực nghiệm trên S2 và 6 kịch bản S3 ($\alpha = 0,01$)

| Bộ dữ liệu / Kịch bản | `xgb_only` DR / Macro-F1 | `classify_first` DR / Macro-F1 | `filter_first` DR / Macro-F1 | Chênh lệch DR (`filter` vs `classify`) |
|---|---:|---:|---:|---:|
| `unsw / S2` | 99,84% / 0,5962 | **99,89%** / 0,5955 | **22,29%** / 0,3448 | **-77,60 điểm %** |
| `unsw / S3-dos` (`DR_zd`) | 98,71% / 0,4973 | **99,42%** / 0,4954 | **30,66%** / 0,4943 | **-68,76 điểm %** |
| `unsw / S3-exploit-web` (`DR_zd`) | 66,72% / 0,4862 | **72,90%** / 0,4862 | **16,84%** / 0,4675 | **-56,06 điểm %** |
| `unsw / S3-recon` (`DR_zd`) | 96,59% / 0,4974 | **96,86%** / 0,4954 | **59,26%** / 0,4968 | **-37,60 điểm %** |
| `cic2018 / S2` | 97,73% / 0,7300 | **97,76%** / 0,7291 | **16,94%** / 0,3628 | **-80,82 điểm %** |
| `cic2018 / S3-bruteforce` (`DR_zd`) | 0,95% / 0,4589 | **85,79%** / 0,4631 | **84,84%** / 0,4963 | -0,95 điểm % |
| `cic2018 / S3-dos` (`DR_zd`) | 65,14% / 0,3962 | **80,13%** / 0,4214 | **16,90%** / 0,3545 | **-63,23 điểm %** |
| `cic2018 / S3-other` (`DR_zd`) | 0,22% / 0,4780 | **1,23%** / 0,4758 | **1,21%** / 0,4758 | -0,02 điểm % |

---

## 3. Lý giải toán học: Vì sao `filter_first` tự khoá trần ở Tầng 1?

- Ở cách **`filter_first`**, Tầng 1 đóng vai **cổng kiểm soát nối tiếp (nút cổ chai)**: bất kỳ flow nào có $p(x) > \alpha$ đều bị loại bỏ ngay lập tức, nên **tỉ lệ phát hiện tối đa không bao giờ vượt quá khả năng của Tầng 1**:
  $$\text{DR}_{\text{filter\_first}} \le \text{DR}_{\text{anomaly}}$$
  Vì ở ngưỡng gắt $\alpha = 0,01$, `iforest` chỉ bắt được `16,9% – 22,3%` tấn công (do các tấn công phổ biến như DoS hoặc Exploit có nhiều điểm gần vùng `Benign`), kiến trúc `filter_first` vứt bỏ tới **77% – 81% lượng tấn công mà `XGBoost` vốn đã nhận diện chính xác!**
  *(Lưu ý: Trên `cic2018 S2`, `filter_first` có `FPR = 0,96%` thấp hơn `11,95%` chỉ vì nó thẳng tay tắt luôn bộ lọc `XGBoost`, đánh đổi bằng việc để lọt 83% tấn công thật!)*

- Ngược lại, ở cách **`classify_first` (`combine`)**, hai tầng lấy **hợp** cảnh báo:
  $$\text{DR}_{\text{classify\_first}} \ge \max\bigl(\text{DR}_{\text{clf}}, \text{DR}_{\text{anomaly}}\bigr)$$
  Nó vừa giữ trọn **97%–99% tấn công đã biết có tên họ** từ `XGBoost`, vừa dùng `Isolation Forest` cứu thêm được các ca zero-day như `bruteforce` (**`0,95% → 85,79%`**) hay `S3-dos` (**`65,14% → 80,13%`**).

---

## 4. Đoạn code cốt lõi `combine_filter_first` trong `src/models/hybrid.py`

```python
out = np.full(pred.shape, benign_label, dtype=dtype)
is_anom = pval <= alpha
clf_attack = is_anom & (pred != benign_label)
clf_benign = is_anom & (pred == benign_label)
out[clf_attack] = pred[clf_attack]
out[clf_benign] = unknown_label
```
