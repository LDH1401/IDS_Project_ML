# B9 — Phân tích Ma trận nhầm lẫn (Confusion Matrix)

> Tài liệu giải thích phần thực nghiệm **B9**: đọc hiểu ma trận nhầm lẫn chuẩn hoá theo hàng trên S2 (đa lớp), S3 (`cic2018 S3-bruteforce`) và S4 (nhị phân).
> File liên quan: [B03_scenarios_s3_s4.ipynb](file:///d:/IDS_Project_ML/notebooks/B03_scenarios_s3_s4.ipynb), [b9_top-confusions.csv](file:///d:/IDS_Project_ML/results/metrics/b9_top-confusions.csv), [b9_confusion-s2.png](file:///d:/IDS_Project_ML/results/figures/b9_confusion-s2.png), [b9_confusion-s3-s4.png](file:///d:/IDS_Project_ML/results/figures/b9_confusion-s3-s4.png).

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Tại sao phải dùng Ma trận nhầm lẫn chuẩn hoá theo hàng (Row-normalized)?

Trong bài toán phát hiện xâm nhập, số lượng dòng giữa các lớp chênh lệch rất lớn (`Benign` trên UNSW S2 có hơn `207.000` flow, trong khi `bot-backdoor` chỉ có `236` flow). Nếu chỉ in số đếm thô, các ô nhỏ sẽ trắng xoá và không thể nhìn thấy tỷ lệ lọt của lớp hiếm.

Vì vậy, trong `B03_scenarios_s3_s4.ipynb`, mỗi ô `(hàng i, cột j)` thể hiện **2 thông tin cùng lúc**:
- **Số % chuẩn hoá theo hàng (`pct_of_true`):** Trong 100% số flow thật thuộc lớp `i`, có bao nhiêu % bị mô hình đoán thành lớp `j`? (Màu tô theo tỷ lệ % này, đường chéo chính càng đậm màu xanh càng tốt).
- **Số lượng flow thực tế (`count`):** Giúp phân biệt tỷ lệ % cao do ít mẫu với lỗi ảnh hưởng lớn tới hệ thống SOC.

---

## 2. Giải mã các cặp nhầm lẫn lớn nhất (Top Confusions)

### A. Trên S2 đa lớp (`XGBoost`) — Hình `b9_confusion-s2.png`

| Tập dữ liệu | Lớp thật → Lớp đoán nhầm | Số flow nhầm | Tỉ lệ theo hàng | Ý nghĩa kỹ thuật |
|---|---|---:|---:|---|
| `cic2018 S2` | `benign -> other` | **5.540** | **11,01%** | Nguồn gốc duy nhất làm FPR nền của `xgb` lên 11% |
| `cic2018 S2` | `dos -> exploit-web` | **2.249** | **15,40%** | Lưu lượng DoS HTTP trùng hành vi với Web attack |
| `cic2018 S2` | `other -> benign` | 386 | 27,71% | *Infilteration* ẩn mình trong lưu lượng nội bộ bình thường |
| `cic2018 S2` | `exploit-web -> dos` | 185 | 27,95% | Nhầm qua lại giữa 2 họ tấn công tầng ứng dụng |
| `unsw S2` | `benign -> exploit-web` | 1.380 | 0,67% | Chiếm phần lớn báo động giả của `xgb` trên UNSW |
| `unsw S2` | `exploit-web -> dos` | 603 | 6,31% | Nhầm lẫn chéo đặc trưng lưu lượng Web/Fuzzers & DoS |
| `unsw S2` | `dos -> exploit-web` | 244 | 21,33% | Tương tự ở chiều ngược lại |
| `unsw S2` | `recon -> bot-backdoor` | 125 | 27,90% | Quét cổng & kết nối điều khiển cùng có đặc trưng gói nhỏ |
| `unsw S2` | `bot-backdoor -> recon` | 56 | 23,73% | Cặp nhầm lẫn đối xứng điển hình trên UNSW |

> **Điểm rút ra quan trọng cho phần A6/B7:** Ở `UNSW`, các cặp nhầm như `exploit-web ↔ dos` hay `recon ↔ bot-backdoor` làm giảm `Macro-F1` (vì đoán sai tên họ), nhưng khi quy về **cảnh báo nhị phân (`Attack` vs `Benign`)** thì hệ thống **vẫn báo động đúng là có tấn công**!

---

### B. Trên `cic2018 S3-bruteforce`: `xgb` vs `hybrid` — Hình `b9_confusion-s3-s4.png`

Đây là bức ảnh trực quan nhất giải thích giá trị của **Hệ lai 2 tầng**:
1. **Ma trận của `xgb` một mình:**
   - Cột `bruteforce` đoán đúng gần như 0%. Ở hàng `bruteforce` (1.689 flow), **`1.673` flow (`99,05%`) đổ dồn sang cột `benign`** — tức bị thả lọt hoàn toàn!
2. **Ma trận của `hybrid` (thêm cột `unknown` ở rìa phải):**
   - Tầng 1 (`iforest` + Conformal `α = 0,01`) giữ nguyên các ô dự đoán tấn công của `xgb` và chỉ quét lại cột `benign`.
   - Kết quả: **`1.433` flow `bruteforce` (`84,84%`) chuyển từ ô `benign` sang ô `unknown`**, số ca bị lọt thực sự chỉ còn `240` flow (`14,21%`).
   - Chi phí phải trả là ô `benign -> unknown`: `473` flow (`0,94%` của `50.337` flow Benign) — khớp khít ngưỡng $\alpha = 1\%$.

---

### C. Trên S4 Cross-dataset (`xgb`) — Hình `b9_confusion-s3-s4.png`

- **`unsw -> cic2018`:** `53.394` flow tấn công (**`93,11%`**) rơi vào ô `attack -> benign`, đồng thời `17.888` flow bình thường (**`10,66%`**) bị báo nhầm thành `attack`.
- **`cic2018 -> unsw`:** `39.376` flow tấn công (**`97,70%`**) bị thả thành `benign` (DR chỉ còn `2,30%`).

---

## 3. Đoạn code cốt lõi tính cặp nhầm lẫn lớn nhất

```python
cm = confusion_matrix(y_true, y_pred, labels=labels)
row_sum = cm.sum(axis=1, keepdims=True)
cm_pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)

# Lọc tất cả ô ngoài đường chéo chính (y_true != y_pred) có số mẫu >= 50
for i, yt in enumerate(labels):
    for j, yp in enumerate(labels):
        if i != j and cm[i, j] >= 50:
            conf_rows.append({
                "y_true": yt, "y_pred": yp,
                "count": int(cm[i, j]), "pct_of_true": float(cm_pct[i, j]),
            })
```
