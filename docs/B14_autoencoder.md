# B14 — Autoencoder (PyTorch) so với Isolation Forest xuyên suốt S1 → S4

> Tài liệu giải thích phần **B14 (tuỳ chọn · R4)**: cài đặt **mạng nơ-ron học sâu không giám sát Autoencoder** bằng PyTorch, đặt song song với `Isolation Forest` trên cả 12 kịch bản (`S1`, `S2`, `6×S3`, `S4`), ghép Hệ lai 2 tầng với dự đoán `xgb` (bản `none`, A7) đã lưu của `make classify` (giống B7), kiểm chứng Conformal và đo thời gian chạy CPU.
> File liên quan: [src/models/anomaly.py](../src/models/anomaly.py), [scripts/04_run_autoencoder.py](../scripts/04_run_autoencoder.py), [B06_autoencoder.ipynb](../notebooks/B06_autoencoder.ipynb), [b14_ae-vs-iforest.csv](../results/metrics/b14_ae-vs-iforest.csv), [b14_alert-rate-by-family.csv](../results/metrics/b14_alert-rate-by-family.csv), [b14_hybrid-ae-vs-iforest.csv](../results/metrics/b14_hybrid-ae-vs-iforest.csv), [b14_conformal-sweep.csv](../results/metrics/b14_conformal-sweep.csv), [b14_loss-curves.csv](../results/metrics/b14_loss-curves.csv).
> Số liệu dưới đây là bản chạy lại ngày 21/12 trên cùng máy với các kết quả B5–B13 (`make autoencoder`, khoảng 16 phút, RAM đỉnh khoảng 4 GB), Autoencoder train tới khi early stopping tự dừng.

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
  3. Tách **10% nội bộ** từ `Benign` của `train` (tuyệt đối không chạm `cal` hay `test`) để **early stopping** (`patience = 4`) và khôi phục trọng số tốt nhất. Script đặt giới hạn `--epochs 200` (`MAX_EPOCHS`) đủ cao để early stopping tự quyết định: ở lần chạy này mọi lần train dừng ở epoch 38–141 (epoch tốt nhất 34–137, giới hạn 200). Bản đầu chặn ở 20 epoch nên early stopping chưa lần nào kích hoạt (epoch tốt nhất luôn là 19–20).

---

## 2. Kết quả đối chiếu Autoencoder vs Isolation Forest (`α = 0,01`)

### A. Toàn cảnh S1 → S4 (`b14_ae-vs-iforest.csv`, hình `b14_ae-vs-iforest-s1-s4.png`)

| Bộ · Kịch bản | `iforest` DR | `autoencoder` DR | `iforest` PR-AUC | `autoencoder` PR-AUC | `iforest` FPR | `autoencoder` FPR | `fit` (IF / AE) | `predict` (IF / AE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unsw · S1` | 32,29% | **85,09%** (+52,8) | 0,4253 | **0,8441** | 1,00% | 0,99% | 3,6s / 57,8s | 10,7s / **2,1s** |
| `unsw · S2` | 22,29% | **63,42%** (+41,1) | 0,4831 | **0,7435** | 0,99% | 1,03% | 1,3s / 107,7s | 2,9s / **0,6s** |
| `unsw · S3-dos` | 30,66% | **61,47%** (+30,8) | 0,2992 | **0,5108** | 0,99% | 1,03% | 1,3s / 93,4s | 2,8s / **0,6s** |
| `unsw · S3-exploit-web` | 16,84% | **63,89%** (+47,0) | 0,6711 | **0,8800** | 0,99% | 1,03% | 1,3s / 115,4s | 3,5s / **0,7s** |
| `unsw · S3-recon` | **59,26%** | 56,05% (−3,2) | **0,2756** | 0,2692 | 0,99% | 1,03% | 2,3s / 113,2s | 3,8s / **0,6s** |
| `unsw · S4` | 33,67% | 99,99% | **0,5044** | 0,2889 | **11,57%** | **99,23%** | 2,1s / 45,7s | 3,9s / **0,7s** |
| `cic2018 · S1` | 22,40% | **61,73%** (+39,3) | 0,6986 | **0,8966** | 0,96% | 1,02% | 1,6s / 47,3s | 4,8s / **0,8s** |
| `cic2018 · S2` | 16,94% | **50,74%** (+33,8) | 0,8108 | **0,8456** | 0,96% | 1,06% | 0,7s / 38,6s | 1,1s / **0,2s** |
| `cic2018 · S3-bruteforce` | 84,84% | **86,38%** (+1,5) | 0,8845 | **0,9330** | 0,96% | 1,06% | 0,8s / 39,4s | 0,9s / **0,3s** |
| `cic2018 · S3-dos` | 16,90% | **55,72%** (+38,8) | 0,9337 | **0,9527** | 0,96% | 1,06% | 0,9s / 53,7s | 1,6s / **0,4s** |
| `cic2018 · S3-other` | 1,21% | **4,67%** (+3,5) | 0,1074 | **0,1369** | 0,96% | 1,06% | 0,7s / 43,6s | 1,0s / **0,2s** |
| `cic2018 · S4` | 17,03% | 93,51% | **0,0379** | 0,0340 | **42,90%** | **99,17%** | 0,8s / 95,0s | 6,0s / **1,9s** |

**Điểm sáng về hiệu năng vận hành:** Mặc dù `fit` của Autoencoder trên CPU chậm hơn `iforest` `16,0×–118,3×` (`38,6s–115,4s` so với `0,7s–3,6s`), **thời gian `predict` (chấm điểm cả `cal + test`) lại nhanh hơn `3,1×–6,4×`** (`0,19s–2,11s` so với `0,94s–10,75s`) nhờ chỉ là vài phép nhân ma trận theo lô.

### B. Phân tích theo từng họ ở S2 (`b14_alert-rate-by-family.csv`, hình `b14_alert-rate-by-family.png`)
- **UNSW S2:** Autoencoder báo động nhiều hơn trên `exploit-web` (`16,9% → 63,7%`), `dos` (`30,6% → 62,0%`), `other` (`42,3% → 65,0%`), `bot-backdoor` (`72,9% → 76,3%`). Ngoại lệ là `recon` (`56,9% → 52,2%`): ở họ này `iforest` bắt tốt hơn.
- **CIC-2018 S2:** Autoencoder báo động nhiều hơn ở mọi họ: `bot-backdoor` (`0,0% → 100,0%`, chỉ 36 flow), `dos` (`16,7% → 55,6%`), `exploit-web` (`4,7% → 11,0%`), `other` (`1,1% → 4,2%`), `bruteforce` (`85,2% → 87,4%`).

### C. Khi ghép Hệ lai 2 tầng trên S2 & S3 Zero-day (`b14_hybrid-ae-vs-iforest.csv`, hình `b14_hybrid-s3-zeroday.png`)

| Bộ · Kịch bản | `xgb_only` DR / FPR | `hybrid_iforest` DR / FPR | `hybrid_autoencoder` DR / FPR | Chênh lệch (`hyb_ae − hyb_if`) |
|---|---:|---:|---:|---:|
| `unsw · S2` | 94,40% / 0,49% | 95,60% / 1,35% | 95,24% / 1,31% | −0,36 điểm % |
| `unsw · S3-dos` (`DR_zd`) | 92,68% / 0,59% | 94,36% / 1,42% | 95,46% / 1,39% | **+1,10 điểm %** |
| `unsw · S3-exploit-web` (`DR_zd`) | 44,33% / 0,16% | 53,46% / 1,09% | 80,80% / 1,11% | **+27,34 điểm %** |
| `unsw · S3-recon` (`DR_zd`) | 78,13% / 0,58% | 79,06% / 1,41% | 79,33% / 1,38% | +0,27 điểm % |
| `cic2018 · S2` | 94,22% / 0,15% | 94,26% / 1,10% | 94,27% / 1,19% | +0,02 điểm % |
| `cic2018 · S3-bruteforce` (`DR_zd`) | 0,89% / 0,21% | 85,73% / 1,16% | 86,44% / 1,26% | +0,71 điểm % |
| `cic2018 · S3-dos` (`DR_zd`) | 31,66% / 0,23% | 48,55% / 1,19% | 85,58% / 1,28% | **+37,03 điểm %** |
| `cic2018 · S3-other` (`DR_zd`) | 0,15% / 0,00% | 1,21% / 0,96% | 4,67% / 1,06% | **+3,47 điểm %** |

> *(Ghi chú tái lập: tầng 2 dùng dự đoán `xgb` đã lưu của `make classify` (như B7) thay vì train lại XGBoost, nên `xgb_only` và `hybrid_iforest` trùng đúng số B7/B8 trên mọi máy; script in số dòng `hybrid_iforest` khác dự đoán hệ lai đã lưu, ở lần chạy này là `0` cho cả 8 kịch bản. `iforest` khớp B5. Số của Autoencoder phụ thuộc máy (PyTorch trên CPU) và số epoch: bản đầu trên Windows (20 epoch) cho UNSW S1 `85,41%`, CIC-2018 S2 `39,99%`.)*

### D. Đường cong MSE (dừng nhờ early stopping) & Sụp đổ Conformal ở S4 (`b14_loss-curves.csv`, `b14_conformal-sweep.csv`, hình `b14_loss-and-conformal.png`)
- **Dừng nhờ early stopping (`patience = 4`):** mọi lần train dừng ở epoch 38–141 (epoch tốt nhất 34–137, giới hạn 200). Trên S2, `val_mse` giảm từ `0,09160` xuống `0,00295` ở epoch 114, thấp hơn `62,5%` so với ở epoch 20 (UNSW) và từ `0,19448` xuống `0,00679` ở epoch 85, thấp hơn `55,3%` so với ở epoch 20 (CIC-2018); đường cong đã thoải nhưng chưa phẳng hẳn: 20 epoch trước điểm tốt nhất `val_mse` chỉ còn giảm `12,6%` (UNSW) và `10,7%` (CIC-2018), nên tăng `patience` có thể còn cải thiện chút ít. So với bản chặn ở 20 epoch, DR của Autoencoder: UNSW S1 `84,36%` → `85,09%`, UNSW S2 `57,34%` → `63,42%`, CIC-2018 S1 `53,49%` → `61,73%`, CIC-2018 S2 `40,90%` → `50,74%`. Lưu ý `val_mse < train_mse` vì **`Dropout(0.1)` chỉ bật lúc `model.train()`** và tắt khi đánh giá.
- **Conformal trên S2:** Cả hai giữ sát đường lý thuyết `y = α` (`α = 0,01` ra `1,03%` UNSW / `1,06%` CIC; tại `α = 0,05` trên UNSW S2, `autoencoder` đạt DR **`96,67%`** với FPR `5,03%`, tại `α = 0,10` bắt được toàn bộ tấn công (DR `100%`, FPR `9,85%`); `iforest` ở hai mức này chỉ đạt `68,83%` và `93,25%`).
- **Conformal trên S4 (mặt trái chí tử):** Vì Autoencoder học bám sát **manifold phi tuyến** của `Benign` mạng nguồn, khi gặp mạng đích có dịch chuyển mạnh (24/39 cột `KS ≥ 0,50`), gần như mọi flow `Benign` mạng mới đều rơi khỏi manifold → MSE tăng vọt → **FPR nổ lên `99,23%` (`unsw → cic`) và `99,17%` (`cic → unsw`)**, nặng hơn hẳn `iforest` (`11,57%` / `42,90%`).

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

- **Trong một mạng ổn định (hoặc có thể thu thập `Benign` tại chỗ để re-train + re-calibrate Conformal):** **Autoencoder vượt trội rõ rệt** (`+34` đến `+53` điểm % DR ở S1/S2, hệ lai thêm `+27–37` điểm % ở `S3-exploit-web`/`S3-dos`, và `predict` nhanh hơn `3,1×–6,4×`).
- **Trong kịch bản chưa kịp hiệu chuẩn lại khi chuyển mạng (S4) hoặc cần chạy nhanh trên máy yếu:** `Isolation Forest` nhẹ hơn, train nhanh hơn (`< 4s`) và **bớt nhạy quá mức** khi phân phối nền dịch chuyển (`FPR 11,57%` so với `99,23%` của Autoencoder).
