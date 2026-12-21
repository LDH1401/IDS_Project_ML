# B14 — Autoencoder (PyTorch) so với Isolation Forest xuyên suốt S1 → S4

> Tài liệu giải thích phần **B14 (tuỳ chọn · R4)**: cài đặt **mạng nơ-ron học sâu không giám sát Autoencoder** bằng PyTorch, đặt song song với `Isolation Forest` trên cả 12 kịch bản (`S1`, `S2`, `6×S3`, `S4`), ghép Hệ lai 2 tầng với dự đoán `xgb` (bản `none`, A7) đã lưu của `make classify` (giống B7), kiểm chứng Conformal và đo thời gian chạy CPU.  
> File liên quan: [src/models/anomaly.py](../src/models/anomaly.py), [scripts/04_run_autoencoder.py](../scripts/04_run_autoencoder.py), [B06_autoencoder.ipynb](../notebooks/B06_autoencoder.ipynb), [b14_ae-vs-iforest.csv](../results/metrics/b14_ae-vs-iforest.csv), [b14_alert-rate-by-family.csv](../results/metrics/b14_alert-rate-by-family.csv), [b14_hybrid-ae-vs-iforest.csv](../results/metrics/b14_hybrid-ae-vs-iforest.csv), [b14_conformal-sweep.csv](../results/metrics/b14_conformal-sweep.csv), [b14_loss-curves.csv](../results/metrics/b14_loss-curves.csv).  
> Số liệu dưới đây là bản chạy lại ngày 21/12 trên cùng máy với các kết quả B5–B13 (`make autoencoder`, khoảng 6 phút, RAM đỉnh khoảng 4 GB).

---

## 1. Lý thuyết Autoencoder phát hiện bất thường

Khác với `Isolation Forest` (dùng cây chia ngẫu nhiên để cô lập điểm thưa) hay `K-Means` (đo khoảng cách tới tâm cụm), **Autoencoder** học cách **nén rồi giải nén lại chính lưu lượng bình thường (`Benign`)**:

$$\hat{x} = D\bigl(E(x)\bigr), \qquad s(x) = \text{MSE}(x, \hat{x}) = \frac{1}{d} \sum_{j=1}^{d} (x_j - \hat{x}_j)^2$$

- **Kiến trúc `Encoder – Bottleneck – Decoder`:**
  - **Encoder:** `Linear(d, 64) → LayerNorm(64) → ReLU → Dropout(0.1) → Linear(64, 32) → ReLU → Linear(32, 16)`.
  - **Nút cổ chai (`latent_dim = 16`):** Ép mạng phải học các **mối tương quan phi tuyến** giữa 39 đặc trưng (sau one-hot `PROTOCOL`, `L7_PROTO` thành `d` = 52–61 cột tuỳ bộ và kịch bản) của lưu lượng `Benign`, không thể “copy nguyên xi” đầu vào.
  - **Decoder:** `Linear(16, 32) → ReLU → Linear(32, 64) → ReLU → Linear(64, d)`.
- **Vì sao chỉ train trên 80% `Benign` của `train`?**
  - Mạng chỉ được tập tái tạo traffic bình thường → khi gặp tấn công (hoặc zero-day mới tinh), đặc trưng phá vỡ quy luật bình thường nên lỗi tái tạo $\text{MSE}(x, \hat{x})$ **tăng vọt**.
  - Lưu ý quan trọng để ghép với `conformal_pvalues`: `score_samples` trả về **`−MSE`** (theo quy ước `sklearn`: càng cao càng bình thường), rồi `anomaly.anomaly_score` đổi dấu lại thành **`+MSE`** (càng cao càng bất thường).
- **Kỹ thuật ổn định khi huấn luyện dữ liệu bảng NetFlow:**
  1. Tiền xử lý nhánh `distance` (`log1p` + `StandardScaler` + one-hot) + chặn biên `[-20, 20]` tránh giá trị cực đoan làm nổ gradient.
  2. `LayerNorm(64)` + `Dropout(0.1)` + `AdamW(lr=1e-3, weight_decay=1e-4)` + `clip_grad_norm_(1.0)`.
  3. Tách **10% nội bộ** từ `Benign` của `train` (tuyệt đối không chạm `cal` hay `test`) để **early stopping** (`patience = 4`, `epochs = 20`) và khôi phục trọng số tốt nhất. Ở lần chạy này epoch tốt nhất luôn là epoch 19 hoặc 20, nên early stopping **chưa kích hoạt lần nào** (xem mục 2D).

---

## 2. Kết quả đối chiếu Autoencoder vs Isolation Forest (`α = 0,01`)

### A. Toàn cảnh S1 → S4 (`b14_ae-vs-iforest.csv`, hình `b14_ae-vs-iforest-s1-s4.png`)

| Bộ · Kịch bản | `iforest` DR | `autoencoder` DR | `iforest` PR-AUC | `autoencoder` PR-AUC | `iforest` FPR | `autoencoder` FPR | `fit` (IF / AE) | `predict` (IF / AE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unsw · S1` | 32,29% | **84,36%** (+52,1) | 0,4253 | **0,7889** | 1,00% | 0,98% | 3,6s / 25,8s | 11,4s / **2,3s** |
| `unsw · S2` | 22,29% | **57,34%** (+35,0) | 0,4831 | **0,7193** | 0,99% | 1,01% | 1,5s / 27,1s | 3,2s / **1,0s** |
| `unsw · S3-dos` | 30,66% | **54,31%** (+23,7) | 0,2992 | **0,4820** | 0,99% | 1,01% | 2,4s / 24,1s | 4,4s / **0,7s** |
| `unsw · S3-exploit-web` | 16,84% | **58,21%** (+41,4) | 0,6711 | **0,8659** | 0,99% | 1,01% | 1,5s / 21,9s | 3,6s / **0,8s** |
| `unsw · S3-recon` | **59,26%** | 41,81% (−17,5) | **0,2756** | 0,2256 | 0,99% | 1,01% | 1,6s / 20,7s | 3,2s / **0,7s** |
| `unsw · S4` | 33,67% | 99,99% | **0,5044** | 0,2788 | **11,57%** | **98,82%** | 2,3s / 27,7s | 5,1s / **0,8s** |
| `cic2018 · S1` | 22,40% | **53,49%** (+31,1) | 0,6986 | **0,8806** | 0,96% | 0,99% | 1,9s / 25,3s | 5,4s / **1,4s** |
| `cic2018 · S2` | 16,94% | **40,90%** (+24,0) | 0,8108 | **0,8681** | 0,96% | 0,91% | 1,5s / 10,7s | 1,3s / **0,4s** |
| `cic2018 · S3-bruteforce` | 84,84% | **86,15%** (+1,3) | 0,8845 | **0,9162** | 0,96% | 0,91% | 1,0s / 9,4s | 1,4s / **0,3s** |
| `cic2018 · S3-dos` | 16,90% | **43,99%** (+27,1) | 0,9337 | **0,9647** | 0,96% | 0,91% | 0,8s / 10,5s | 1,6s / **0,5s** |
| `cic2018 · S3-other` | 1,21% | **2,67%** (+1,5) | 0,1074 | **0,1137** | 0,96% | 0,91% | 0,8s / 9,2s | 1,0s / **0,2s** |
| `cic2018 · S4` | 17,03% | 68,62% | 0,0379 | **0,0612** | **42,90%** | **95,82%** | 0,9s / 15,7s | 6,2s / **1,7s** |

**Điểm sáng về hiệu năng vận hành:** Mặc dù `fit` của Autoencoder trên CPU chậm hơn `iforest` `7,2×–18,5×` (`9,2–27,7s` so với `0,8–3,6s`), **thời gian `predict` (chấm điểm cả `cal + test`) lại nhanh hơn `3,0×–6,6×`** (`0,19–2,32s` so với `1,05–11,42s`) nhờ chỉ là vài phép nhân ma trận theo lô.

### B. Phân tích theo từng họ ở S2 (`b14_alert-rate-by-family.csv`, hình `b14_alert-rate-by-family.png`)
- **UNSW S2:** Autoencoder vượt trội trên `exploit-web` (`16,9% → 58,0%`), `dos` (`30,6% → 52,9%`), `other` (`42,3% → 60,0%`), `bot-backdoor` (`72,9% → 79,2%`). Riêng `recon`, `iforest` (`56,9%`) tốt hơn `autoencoder` (`38,6%`).
- **CIC-2018 S2:** Autoencoder vượt trội trên `dos` (`16,7% → 44,3%`), `bot-backdoor` (`0,0% → 33,3%`, chỉ 36 flow), `exploit-web` (`4,7% → 12,4%`), `bruteforce` (`85,2% → 87,2%`). Riêng `other` (*Infilteration*) cả hai đều rất thấp (`1,1%` vs `2,4%`).

### C. Khi ghép Hệ lai 2 tầng trên S2 & S3 Zero-day (`b14_hybrid-ae-vs-iforest.csv`, hình `b14_hybrid-s3-zeroday.png`)

| Bộ · Kịch bản | `xgb_only` DR / FPR | `hybrid_iforest` DR / FPR | `hybrid_autoencoder` DR / FPR | Chênh lệch (`hyb_ae − hyb_if`) |
|---|---:|---:|---:|---:|
| `unsw · S2` | 94,40% / 0,49% | 95,60% / 1,35% | 95,32% / 1,29% | −0,28 điểm % |
| `unsw · S3-dos` (`DR_zd`) | 92,68% / 0,59% | 94,36% / 1,42% | 95,46% / 1,36% | **+1,10 điểm %** |
| `unsw · S3-exploit-web` (`DR_zd`) | 44,33% / 0,16% | 53,46% / 1,09% | 76,26% / 1,07% | **+22,80 điểm %** |
| `unsw · S3-recon` (`DR_zd`) | 78,13% / 0,58% | 79,06% / 1,41% | 79,46% / 1,35% | +0,40 điểm % |
| `cic2018 · S2` | 94,22% / 0,15% | 94,26% / 1,10% | 94,26% / 1,06% | +0,00 điểm % |
| `cic2018 · S3-bruteforce` (`DR_zd`) | 0,89% / 0,21% | 85,73% / 1,16% | 86,20% / 1,12% | +0,47 điểm % |
| `cic2018 · S3-dos` (`DR_zd`) | 31,66% / 0,23% | 48,55% / 1,19% | 72,81% / 1,14% | **+24,26 điểm %** |
| `cic2018 · S3-other` (`DR_zd`) | 0,15% / 0,00% | 1,21% / 0,96% | 2,67% / 0,91% | **+1,46 điểm %** |

> *(Ghi chú tái lập: tầng 2 dùng dự đoán `xgb` đã lưu của `make classify` (như B7) thay vì train lại XGBoost, nên `xgb_only` và `hybrid_iforest` trùng đúng số B7/B8 trên mọi máy; script in số dòng `hybrid_iforest` khác dự đoán hệ lai đã lưu, ở lần chạy này là `0` cho cả 8 kịch bản. `iforest` khớp B5. Số của Autoencoder phụ thuộc máy (PyTorch trên CPU): so với bản chạy đầu trên Windows, DR lệch tới khoảng `1` điểm % (UNSW S1 `85,41%` → `84,36%`, CIC-2018 S2 `39,99%` → `40,90%`), kết luận không đổi.)*

### D. Đường cong MSE (chưa hội tụ) & Sụp đổ Conformal ở S4 (`b14_loss-curves.csv`, `b14_conformal-sweep.csv`, hình `b14_loss-and-conformal.png`)
- **Chưa hội tụ trong 20 epoch:** trên S2, `val_mse` giảm `0,0916 → 0,0077` (UNSW, tốt nhất ở epoch 19) và `0,1945 → 0,0152` (CIC-2018, tốt nhất ở epoch 20), nhưng 5 epoch cuối vẫn giảm thêm `10,8%` (UNSW) và `21,7%` (CIC-2018). Cả 12 lần train đều có epoch tốt nhất là 19 hoặc 20, nên early stopping (`patience = 4`) chưa kích hoạt lần nào: số của Autoencoder có thể còn tăng nếu tăng `epochs`. Lưu ý `val_mse < train_mse` vì **`Dropout(0.1)` chỉ bật lúc `model.train()`** và tắt khi đánh giá.
- **Conformal trên S2:** Cả hai giữ sát đường lý thuyết `y = α` (`α = 0,01` ra `1,01%` UNSW / `0,91%` CIC; tại `α = 0,05` trên UNSW S2, `autoencoder` đạt DR **`97,63%`** với FPR `4,92%`, tại `α = 0,10` bắt được toàn bộ tấn công (DR `100%`, FPR `9,82%`); `iforest` ở hai mức này chỉ đạt `68,83%` và `93,25%`).
- **Conformal trên S4 (mặt trái chí tử):** Vì Autoencoder học bám sát **manifold phi tuyến** của `Benign` mạng nguồn, khi gặp mạng đích có dịch chuyển mạnh (24/39 cột `KS ≥ 0,50`), gần như mọi flow `Benign` mạng mới đều rơi khỏi manifold → MSE tăng vọt → **FPR nổ lên `98,82%` (`unsw → cic`) và `95,82%` (`cic → unsw`)**, nặng hơn hẳn `iforest` (`11,57%` / `42,90%`).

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

- **Trong một mạng ổn định (hoặc có thể thu thập `Benign` tại chỗ để re-train + re-calibrate Conformal):** **Autoencoder vượt trội rõ rệt** (`+24` đến `+52` điểm % DR ở S1/S2, hệ lai thêm `+23–24` điểm % ở `S3-exploit-web`/`S3-dos`, và `predict` nhanh hơn `3,0×–6,6×`), dù mới train 20 epoch và chưa hội tụ.
- **Trong kịch bản chưa kịp hiệu chuẩn lại khi chuyển mạng (S4) hoặc cần chạy nhanh trên máy yếu:** `Isolation Forest` nhẹ hơn, train nhanh hơn (`< 4s`) và **bớt nhạy quá mức** khi phân phối nền dịch chuyển (`FPR 11,57%` so với `98,82%` của Autoencoder).
