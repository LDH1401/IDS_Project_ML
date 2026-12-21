# B5 · Bộ phát hiện bất thường (Unsupervised Anomaly Detection)

> **File code:** [src/models/anomaly.py](file:///d:/IDS_Project_ML/src/models/anomaly.py), [src/conformal.py](file:///d:/IDS_Project_ML/src/conformal.py), [scripts/04_run_anomaly_hybrid.py](file:///d:/IDS_Project_ML/scripts/04_run_anomaly_hybrid.py)  
> **Notebook:** [notebooks/B02_anomaly_hybrid.ipynb](file:///d:/IDS_Project_ML/notebooks/B02_anomaly_hybrid.ipynb) · **Test:** [tests/test_anomaly_conformal.py](file:///d:/IDS_Project_ML/tests/test_anomaly_conformal.py)

---

## 1. Mục tiêu của bước B5
Thay vì học từ nhãn tấn công như Tầng 2 (có giám sát), Tầng 1 **chỉ được phép nhìn 80% dữ liệu bình thường (`Benign`)** trong tập `train` để học thế nào là “lưu lượng mạng bình thường”. Sau đó, khi gặp bất kỳ flow mới nào, mô hình sẽ chấm một **điểm bất thường $s(x)$** (điểm càng cao càng đáng nghi) để phát hiện các cuộc tấn công lạ (**zero-day**) mà Tầng 2 có thể bỏ sót.

---

## 2. Lý thuyết dễ hiểu về 4 thuật toán

Cả 4 thuật toán đều chạy sau bước tiền xử lý `build_preprocessor(kind="distance")`: biến đổi `log1p` cho các cột độ lớn (byte, gói, thời gian, thông lượng), chuẩn hoá `StandardScaler`, và `OneHotEncoder` phần nguyên của `PROTOCOL` & `L7_PROTO`.

1. **Isolation Forest (`iforest`):**
   - *Trực giác:* Chọn ngẫu nhiên một đặc trưng và một ngưỡng cắt để chia đôi dữ liệu. Điểm bình thường nằm trong đám đông dày nên cần rất nhiều nhát cắt; điểm bất thường nằm tách biệt ngoài rìa nên bị **cô lập chỉ sau vài nhát cắt** (độ sâu cây nông).
   - *Điểm mạnh:* Chạy rất nhanh $O(t \psi \log \psi)$ trên hàng trăm nghìn flow; dùng làm bộ phát hiện chính (`HYBRID_DETECTOR = "iforest"`) trong hệ lai.
2. **One-Class SVM (`ocsvm` = `Nystroem` + `SGDOneClassSVM`):**
   - *Trực giác:* Đưa dữ liệu `Benign` vào không gian đặc trưng phi tuyến (kernel RBF) rồi vẽ một siêu mặt bao bọc vùng `Benign` tách khỏi gốc toạ độ.
   - *Vì sao dùng `Nystroem + SGDOneClassSVM`?* `OneClassSVM` cổ điển tốn bộ nhớ/thời gian $O(n^2\text{–}n^3)$ nên sẽ treo khi train trên 400.000 flow. Kết hợp xấp xỉ kernel `Nystroem(n_components=300)` + `SGDOneClassSVM(nu=0.05)` giảm chi phí xuống tuyến tính $O(n)$ nhưng vẫn giữ biên cong phi tuyến.
   - *Giới hạn số dòng (C6):* `Nystroem` biến mỗi flow thành 300 số thực, nên bộ nhớ tăng theo số dòng train. Vì vậy chỉ fit trên tối đa 2.000.000 flow Benign (`OCSVM_MAX_TRAIN_ROWS`, lấy mẫu xác định với seed 42) và chấm điểm theo lô 200.000 flow. Chỉ S1 của CIC-2018 đầy đủ (khoảng 9,3 triệu flow Benign) vượt giới hạn này; mọi kịch bản khác vẫn fit trên toàn bộ và ra đúng điểm như trước.
3. **Local Outlier Factor (`lof`, `novelty=True`):**
   - *Trực giác:* So sánh **mật độ cục bộ** quanh điểm $x$ với mật độ của 20 láng giềng gần nhất. Nếu $x$ nằm ở vùng thưa hơn hẳn hàng xóm xung quanh thì là bất thường.
   - *Lưu ý kỹ thuật:* Bắt buộc đặt `novelty=True` để chấm điểm cho tập `cal`/`test` mới; dùng `_SubsampleScoreWrapper(max_samples=10_000)` để tránh tìm láng giềng quá chậm trên tập lớn.
4. **K-Means (`KMeansDetector`, `n_clusters=8`):**
   - *Trực giác:* Gom lưu lượng `Benign` thành 8 cụm hành vi chính (DNS, HTTPS, FTP...). Độ bất thường của flow mới chính là **khoảng cách Euclid tới tâm cụm gần nhất**.

---

## 3. Giải thích các đoạn code quan trọng

### Quy ước đổi dấu điểm bất thường (`src/models/anomaly.py`)
Trong `scikit-learn`, hàm `score_samples(X)` mặc định **càng cao càng bình thường**. Dự án quy ước ngược lại: **càng cao càng bất thường** để khớp với `evaluate.py` (`pr_auc`, `fpr_at_dr95`) và công thức Conformal:

```python
# KMeansDetector.score_samples trả về -khoảng_cách (theo chuẩn sklearn)
return -np.concatenate(dists).astype(float, copy=False)

# anomaly_score() đổi dấu cho đồng nhất mọi mô hình
scores = -np.asarray(raw, dtype=float)  # càng cao càng bất thường
```

### Ngưỡng Conformal (đã cài sớm ở `src/conformal.py`)
Thay vì chọn ngưỡng cảm tính, `scripts/04_run_anomaly_hybrid.py` chấm điểm 20% tập `Benign` sạch (`cal` — mô hình chưa từng nhìn thấy lúc fit) rồi tính p-value bằng `np.searchsorted` ở độ phức tạp $O((n+m)\log n)$:

$$p(x) = \frac{1 + \#\{s_i \ge s(x)\}}{n + 1}$$

Nếu $p(x) \le \alpha$ (với $\alpha = 0{,}01$), mô hình bật cảnh báo (`is_alert = 1`), đảm bảo tỉ lệ báo động giả **FPR xấp xỉ $\le 1\%$** trên dữ liệu cùng phân phối.

---

## 4. Kết quả thực nghiệm trên dữ liệu chuẩn 39 đặc trưng (S2 — đã khử trùng lặp)

| Bộ dữ liệu | Mô hình | Detection Rate | FPR *(mục tiêu ≤ 0,01)* | PR-AUC | FPR @ DR95% | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| **UNSW S2** | `lof` | **0,2351** | 0,0105 | 0,3644 | 0,5465 | **0,6525** |
| **UNSW S2** | `kmeans` | 0,2333 | 0,0102 | **0,5597** | **0,0831** | 0,6521 |
| **UNSW S2** | `iforest` | 0,2229 | **0,0099** | 0,4831 | 0,1133 | 0,6465 |
| **UNSW S2** | `ocsvm` | 0,1785 | 0,0100 | 0,4656 | 0,2144 | 0,6179 |
| **CIC-2018 S2** | `iforest` | **0,1694** | **0,0096** | **0,8108** | **0,2702** | **0,5770** |
| **CIC-2018 S2** | `ocsvm` | 0,1122 | 0,0099 | 0,7182 | 0,6014 | 0,5301 |
| **CIC-2018 S2** | `kmeans` | 0,0864 | 0,0097 | 0,7456 | 0,4662 | 0,5076 |
| **CIC-2018 S2** | `lof` | 0,0034 | 0,0104 | 0,5391 | 0,3250 | 0,4279 |

- **Điểm cần nhớ:** `FPR` của cả 4 mô hình trên cả 2 bộ đều giữ cực sát `0,010` (0,96%–1,05%). Trên CIC-2018 S2, `iforest` có `PR-AUC = 0,8108` và bắt **`bruteforce` tới 85,21%**, nhưng `DR` tổng chỉ 16,94% vì đa số tập test là `dos` (16,68% tại FPR 1%) và `other` (*Infilteration*, chỉ 1,08% do giống hệt `Benign`).
