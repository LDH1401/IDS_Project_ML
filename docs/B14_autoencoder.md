# B14 — Autoencoder (PyTorch) so với Isolation Forest xuyên suốt S1 → S4

> Tài liệu giải thích phần **B14 (tuỳ chọn · R4)**: cài đặt **mạng nơ-ron học sâu không giám sát Autoencoder** bằng PyTorch, đặt song song với `Isolation Forest` trên cả 12 kịch bản (`S1`, `S2`, `6×S3`, `S4`), ghép Hệ lai 2 tầng trên nền `xgb (none)` (A7), kiểm chứng Conformal và đo thời gian chạy CPU.  
> File liên quan: [src/models/anomaly.py](file:///d:/IDS_Project_ML/src/models/anomaly.py), [scripts/04_run_autoencoder.py](file:///d:/IDS_Project_ML/scripts/04_run_autoencoder.py), [B06_autoencoder.ipynb](file:///d:/IDS_Project_ML/notebooks/B06_autoencoder.ipynb), [b14_ae-vs-iforest.csv](file:///d:/IDS_Project_ML/results/metrics/b14_ae-vs-iforest.csv), [b14_alert-rate-by-family.csv](file:///d:/IDS_Project_ML/results/metrics/b14_alert-rate-by-family.csv), [b14_hybrid-ae-vs-iforest.csv](file:///d:/IDS_Project_ML/results/metrics/b14_hybrid-ae-vs-iforest.csv), [b14_conformal-sweep.csv](file:///d:/IDS_Project_ML/results/metrics/b14_conformal-sweep.csv), [b14_loss-curves.csv](file:///d:/IDS_Project_ML/results/metrics/b14_loss-curves.csv).

---

## 1. Lý thuyết Autoencoder phát hiện bất thường

Khác với `Isolation Forest` (dùng cây chia ngẫu nhiên để cô lập điểm thưa) hay `K-Means` (đo khoảng cách tới tâm cụm), **Autoencoder** học cách **nén rồi giải nén lại chính lưu lượng bình thường (`Benign`)**:

$$\hat{x} = D\bigl(E(x)\bigr), \qquad s(x) = \text{MSE}(x, \hat{x}) = \frac{1}{d} \sum_{j=1}^{d} (x_j - \hat{x}_j)^2$$

- **Kiến trúc `Encoder – Bottleneck – Decoder`:**
  - **Encoder:** `Linear(d, 64) → LayerNorm(64) → ReLU → Dropout(0.1) → Linear(64, 32) → ReLU → Linear(32, 16)`.
  - **Nút cổ chai (`latent_dim = 16`):** Ép mạng phải học các **mối tương quan phi tuyến** giữa 39 đặc trưng (sau one-hot khoảng ~90–100 cột) của lưu lượng `Benign`, không thể “copy nguyên xi” đầu vào.
  - **Decoder:** `Linear(16, 32) → ReLU → Linear(32, 64) → ReLU → Linear(64, d)`.
- **Vì sao chỉ train trên 80% `Benign` của `train`?**
  - Mạng chỉ được tập tái tạo traffic bình thường → khi gặp tấn công (hoặc zero-day mới tinh), đặc trưng phá vỡ quy luật bình thường nên lỗi tái tạo $\text{MSE}(x, \hat{x})$ **tăng vọt**.
  - Lưu ý quan trọng để ghép với `conformal_pvalues`: `score_samples` trả về **`−MSE`** (theo quy ước `sklearn`: càng cao càng bình thường), rồi `anomaly.anomaly_score` đổi dấu lại thành **`+MSE`** (càng cao càng bất thường).
- **Kỹ thuật ổn định khi huấn luyện dữ liệu bảng NetFlow:**
  1. Tiền xử lý nhánh `distance` (`log1p` + `StandardScaler` + one-hot) + chặn biên `[-20, 20]` tránh giá trị cực đoan làm nổ gradient.
  2. `LayerNorm(64)` + `Dropout(0.1)` + `AdamW(lr=1e-3, weight_decay=1e-4)` + `clip_grad_norm_(1.0)`.
  3. Tách **10% nội bộ** từ `Benign` của `train` (tuyệt đối không chạm `cal` hay `test`) để **early stopping** (`patience = 4`, `epochs = 20`) và khôi phục trọng số tốt nhất.

---

## 2. Kết quả đối chiếu Autoencoder vs Isolation Forest (`α = 0,01`)

### A. Toàn cảnh S1 → S4 (`b14_ae-vs-iforest.csv`, hình `b14_ae-vs-iforest-s1-s4.png`)

| Bộ · Kịch bản | `iforest` DR | `autoencoder` DR | `iforest` PR-AUC | `autoencoder` PR-AUC | `iforest` FPR | `autoencoder` FPR | `fit` (IF / AE) | `predict` (IF / AE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unsw · S1` | 32,29% | **85,41%** (+53,1) | 0,4253 | **0,7872** | 1,00% | 0,98% | 7,2s / 53,1s | 19,4s / **3,0s** |
| `unsw · S2` | 22,29% | **57,35%** (+35,1) | 0,4831 | **0,7196** | 0,99% | 1,00% | 2,4s / 40,0s | 5,5s / **1,0s** |
| `unsw · S3-dos` | 30,66% | **54,08%** (+23,4) | 0,2992 | **0,4844** | 0,99% | 1,00% | 2,4s / 39,7s | 5,3s / **1,0s** |
| `unsw · S3-exploit-web` | 16,84% | **58,15%** (+41,3) | 0,6711 | **0,8653** | 0,99% | 1,00% | 1,5s / 18,0s | 2,9s / **0,6s** |
| `unsw · S3-recon` | **59,26%** | 42,27% (-17,0) | **0,2756** | 0,2329 | 0,99% | 1,00% | 1,5s / 17,6s | 2,7s / **0,5s** |
| `unsw · S4` | 33,67% | 99,99% | **0,5044** | 0,2743 | **11,57%** | **98,93%** | 2,0s / 33,0s | 2,9s / **0,6s** |
| `cic2018 · S1` | 22,40% | **53,49%** (+31,1) | 0,6986 | **0,8842** | 0,96% | 0,99% | 1,4s / 21,0s | 4,3s / **0,9s** |
| `cic2018 · S2` | 16,94% | **39,99%** (+23,1) | 0,8108 | **0,8587** | 0,96% | 0,94% | 0,7s / 9,9s | 1,1s / **0,2s** |
| `cic2018 · S3-bruteforce` | 84,84% | **86,15%** (+1,3) | 0,8845 | **0,9211** | 0,96% | 0,94% | 0,5s / 8,0s | 0,9s / **0,2s** |
| `cic2018 · S3-dos` | 16,90% | **42,88%** (+26,0) | 0,9337 | **0,9599** | 0,96% | 0,94% | 1,3s / 18,3s | 2,6s / **0,4s** |
| `cic2018 · S3-other` | 1,21% | **2,48%** (+1,3) | 0,1074 | **0,1183** | 0,96% | 0,94% | 1,3s / 19,1s | 1,7s / **0,3s** |
| `cic2018 · S4` | 17,03% | 71,57% | 0,0379 | **0,0613** | **42,90%** | **95,46%** | 1,6s / 27,5s | 11,2s / **3,4s** |

**Điểm sáng lớn về hiệu năng vận hành:** Mặc dù `fit` của Autoencoder trên CPU chậm hơn `iforest` (`8–53s` so với `0,5–7,2s`), **thời gian `predict` (chấm điểm cả `cal + test`) lại nhanh hơn ~3×–6,5×** (`0,17–3,42s` so với `0,88–19,43s`) nhờ phép nhân ma trận tuần tự theo lô.

### B. Phân tích theo từng họ ở S2 (`b14_alert-rate-by-family.csv`, hình `b14_alert-rate-by-family.png`)
- **UNSW S2:** Autoencoder vượt trội trên `exploit-web` (`16,9% → 57,9%`), `dos` (`30,6% → 52,5%`), `other` (`42,3% → 60,1%`), `bot-backdoor` (`72,9% → 81,4%`). Riêng `recon`, `iforest` (`56,9%`) tốt hơn `autoencoder` (`40,0%`).
- **CIC-2018 S2:** Autoencoder vượt trội trên `dos` (`16,7% → 43,2%`), `bot-backdoor` (`0,0% → 33,3%`), `exploit-web` (`4,7% → 11,9%`), `bruteforce` (`85,2% → 87,2%`). Riêng `other` (*Infilteration*) cả hai đều rất thấp (`1,1%` vs `2,3%`).

### C. Khi ghép Hệ lai 2 tầng trên S2 & S3 Zero-day (`b14_hybrid-ae-vs-iforest.csv`, hình `b14_hybrid-s3-zeroday.png`)

| Bộ · Kịch bản | `xgb_only` DR / FPR | `hybrid_iforest` DR / FPR | `hybrid_autoencoder` DR / FPR | Chênh lệch (`hyb_ae - hyb_if`) |
|---|---:|---:|---:|---:|
| `unsw · S2` | 93,92% / 0,46% | 95,29% / 1,33% | 95,14% / **1,27%** | -0,15 điểm % |
| `unsw · S3-dos` (`DR_zd`) | 92,50% / 0,59% | 94,26% / 1,42% | **95,46%** / **1,36%** | **+1,20 điểm %** |
| `unsw · S3-exploit-web` (`DR_zd`) | 45,23% / 0,16% | 54,23% / 1,09% | **76,45%** / **1,07%** | **+22,22 điểm %** |
| `unsw · S3-recon` (`DR_zd`) | 78,13% / 0,57% | 79,06% / 1,40% | **79,67%** / **1,35%** | +0,60 điểm % |
| `cic2018 · S2` | 94,22% / 0,13% | 94,25% / 1,08% | 94,25% / **1,06%** | 0,00 điểm % |
| `cic2018 · S3-bruteforce` (`DR_zd`) | 0,89% / 0,20% | 85,73% / 1,15% | **86,20%** / **1,14%** | +0,47 điểm % |
| `cic2018 · S3-dos` (`DR_zd`) | 32,68% / 0,26% | 49,56% / 1,21% | **72,75%** / **1,19%** | **+23,19 điểm %** |
| `cic2018 · S3-other` (`DR_zd`) | 0,15% / 0,00% | 1,21% / 0,96% | **2,48%** / **0,94%** | +1,27 điểm % |

> *(Ghi chú tái lập: `iforest` khớp `B5` trên `main` tới 4 chữ số thập phân; `xgb` trên `cic2018 S2` khớp `0,9422`; riêng `unsw S2` lệch rất nhỏ `0,9392` vs `0,9440` trên Linux do tie-breaking float32 của XGBoost khác phiên bản HĐH/Python.)*

### D. Hội tụ MSE & Sụp đổ Conformal ở S4 (`b14_loss-curves.csv`, `b14_conformal-sweep.csv`, hình `b14_loss-and-conformal.png`)
- **Hội tụ đẹp trên S2:** `val_mse` giảm mượt `0,0916 → 0,0079` (UNSW, `best_epoch = 19`) và `0,1945 → 0,0161` (CIC-2018, `best_epoch = 20`). Lưu ý `val_mse < train_mse` vì **`Dropout(0.1)` chỉ bật lúc `model.train()`** và tắt khi đánh giá.
- **Conformal trên S2:** Cả hai giữ sát đường lý thuyết `y = α` (`α = 0,01` ra `1,00%` UNSW / `0,94%` CIC; tại `α = 0,05` trên UNSW S2, `autoencoder` đạt DR **`98,25%`**, tại `α = 0,10` đạt **`100,0%`**!).
- **Conformal trên S4 (mặt trái chí tử):** Vì Autoencoder học bám sát **manifold phi tuyến** của `Benign` mạng nguồn, khi gặp mạng đích có dịch chuyển mạnh (24/39 cột `KS ≥ 0,50`), gần như mọi flow `Benign` mạng mới đều rơi khỏi manifold → MSE tăng vọt → **FPR nổ lên `98,93%` (`unsw → cic`) và `95,46%` (`cic → unsw`)**, nặng hơn hẳn `iforest` (`11,57%` / `42,90%`).

---

## 3. Đoạn code cốt lõi trong `src/models/anomaly.py`

```python
class AutoencoderDetector(BaseEstimator):
    def score_samples(self, X) -> np.ndarray:
        """Theo quy ước sklearn: càng cao càng bình thường, tức là trả về −MSE tái tạo."""
        import torch
        check_is_fitted(self, "model_")
        X_arr = self._to_clean_array(X)
        self.model_.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(X_arr), self.score_batch_size):
                xb = torch.from_numpy(np.ascontiguousarray(X_arr[start : start + self.score_batch_size]))
                recon = self.model_(xb)
                mse = ((recon - xb) ** 2).mean(dim=1).cpu().numpy()
                chunks.append(-mse.astype(np.float64, copy=False))
        return np.concatenate(chunks)
```

---

## 4. Kết luận khi nào nên dùng Autoencoder vs Isolation Forest

- **Trong một mạng ổn định (hoặc có thể thu thập `Benign` tại chỗ để re-train + re-calibrate Conformal):** **Autoencoder vượt trội hoàn toàn** (`+23` đến `+53` điểm % DR ở S1/S2, `+22–23` điểm % ở `S3-exploit-web`/`S3-dos`, và `predict` nhanh hơn `3×–6,5×`).
- **Trong kịch bản chưa kịp hiệu chuẩn lại khi chuyển mạng (S4) hoặc cần chạy nhanh trên máy yếu:** `Isolation Forest` nhẹ hơn, train nhanh hơn (`< 3s`) và **bớt nhạy quá mức** khi phân phối nền dịch chuyển (`FPR 11,57%` so với `98,93%` của Autoencoder).
