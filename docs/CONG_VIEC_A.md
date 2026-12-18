# Tài liệu Chuyển giao cho Thành viên A (`CONG_VIEC_A`)

> **Ngày cập nhật:** 18/12/2026  
> **Phạm vi:** Tổng hợp toàn bộ phần việc của Thành viên B đã hoàn thành và đẩy lên GitHub (**B5, B6, B7, B8, B9, B10, B11, B13**), điểm cần đồng bộ sau PR #12 (`a7-imbalance`) của Thành viên A, và lộ trình các việc Thành viên A cần làm tiếp (**A8 → A15**, ghép chung **B12, B15, B16**).  
> **Nguyên tắc phối hợp đã tuân thủ:** Toàn bộ quá trình chạy của B giữ nguyên trạng `results/logs/experiments_A.csv` và `scripts/03_run_classifiers.py`, tách toàn bộ log của B vào `results/logs/experiments_B.csv`.

---

## 1. Tổng quan phần việc B đã hoàn thành & bàn giao

Thành viên B đã chạy trên bộ dữ liệu 39 đặc trưng (sau C1 bỏ `DNS_QUERY_ID`) theo chuỗi **5 nhánh Git kế thừa tuyến tính** từ `main` (`f34bd53` — sau PR #11 `a6-classifiers`), đã kiểm thử `pytest` (`118 passed, 1 skipped` — chỉ skip test của `A12: project`) và đẩy lên `origin`:

| Thứ tự | Nhánh Git (`origin/...`) | Commit | Nhiệm vụ | Sản phẩm chính bàn giao |
|---:|---|---|---|---|
| 1 | `b5-b6-anomaly` | `63c9925` | B5, B6 | Chạy 4 bộ bất thường (`iforest`, `ocsvm`, `lof`, `kmeans`) S1/S2; so sánh S1 vs S2 toàn bộ 11 mô hình (`b5_*`, `b6_*`), notebook `B02` (mục 1–2) & `B03` (mục 1) |
| 2 | `b7-hybrid` | `0b014fc` | B7 | Cài `hybrid.combine` (`src/models/hybrid.py`) + `tests/test_hybrid.py`; cập nhật `scripts/04_run_anomaly_hybrid.py` (`--hybrid-only`); chạy hệ lai S1/S2 (`b7_hybrid-s1-s2.csv`, `b7_hybrid-vs-clf.png`), notebook `B02` (mục 3–4) |
| 3 | `b8-b9-s3-s4` | `ffd90f2` | B8, B9 | Chạy 7 bộ phân loại A6 + 4 bộ B5 + hệ lai trên 6 kịch bản S3 & 2 chiều S4 (ghi vào `experiments_B.csv`); `b8_s3-zeroday.csv`, `b8_s4-cross-dataset.csv`, `b9_top-confusions.csv`; hình `b8_*`, `b9_*`; notebook `B03` (đầy đủ 5 mục) |
| 4 | `b10-shift` | `8957a4f` | B10 | Cài `shift.adversarial_validation` và `shift.ks_table` (`src/shift.py`) + `tests/test_shift.py`; `b10_adv-validation.csv`, `b10_ks-table.csv`; hình `b10_*`; notebook `B04` |
| 5 | `b11-b13-conformal` | `ff90685` | B11, B13 | Cài `hybrid.combine_filter_first` + unit test; quét ngưỡng Conformal $\alpha \in \{0{,}005..0{,}10\}$ ở S1/S2 và S4 (`b11_conformal-s1-s2.csv`, `b11_conformal-s4.csv`); so sánh 2 thứ tự hệ lai (`b13_order-comparison.csv`); hình `b11_*`, `b13_*`; notebook `B05` |

### Tài liệu tham khảo B viết sẵn trong `docs/`
- Giải thích từng bước & mã nguồn: `docs/B05_bo_phat_hien_bat_thuong.md` → `docs/B13_so_sanh_hai_cach_xep.md`.
- Tài liệu phục vụ báo cáo, slide & phản biện chéo (C7):
  - `docs/B_report.md` (khung đề mục Chương 2–6, tên file hình/CSV chuẩn để ghép Google Docs).
  - `docs/SLIDE_NOTICE.md` (các con số điểm nhấn & gợi ý hình cho Slide 3, 6, 7, 8, 10, 13 và 4 slide chung).
  - `docs/B_knowledge.md` (bản chất thuật toán, lý do thiết kế & câu hỏi phản biện mẫu phần B).

---

## 2. Lưu ý đồng bộ QUAN TRỌNG sau PR #12 (`a7-imbalance`) của Thành viên A

Khi đối chiếu `origin/main` (commit `8d94d9f`, PR #12 `a7-imbalance`), Thành viên A đã chuyển mặc định `classifiers.DEFAULT_IMBALANCE` từ `"class_weight"` sang **`"none"`** (không xử lý mất cân bằng):
- Kết quả A7 mới trên S2 cho thấy ở CIC-2018, `xgb` giảm **FPR từ `11,46%` (`class_weight`) xuống còn `0,15%` (`none`)**, đồng thời Macro-F1 tăng lên **`0,769`** (UNSW đạt `0,581`, FPR `0,49%`).
- Do **5 nhánh B5 → B13 của B tách từ `f34bd53` (trước PR #12)**, nên toàn bộ phần chạy ghép với `xgb` của B (`B6` phần A6, `B7`, `B8`, `B9`, `B13`) hiện phản ánh kết quả `xgb` chạy với **`class_weight="balanced"`** (nơi FPR nền của `xgb` trên CIC-2018 là ~`11,0%`).

### Ảnh hưởng cụ thể khi merge `b11-b13-conformal` và `main` lại với nhau:
1. **Không bị ảnh hưởng (giữ nguyên 100%):**
   - **B5** (4 bộ phát hiện bất thường chỉ train trên `Benign`).
   - **B10** (Adversarial Validation `CV ROC-AUC = 0,999999` & KS test trên `Benign`).
   - **B11** (Conformal kiểm chứng `FPR ≤ α` trên S1/S2 và sụp đổ trên S4).
2. **Cần chạy đồng bộ lại sau khi merge `main` (`8d94d9f`) với `b11-b13-conformal`:**
   - **B6, B7, B8, B9, B13** (vì dùng dự đoán `xgb` S1/S2/S3/S4).
   - **Cách đồng bộ rất nhanh (không cần train lại B5 từ đầu):**
     1. Merge `b11-b13-conformal` vào `main` (hoặc tạo nhánh mới từ `main` sau merge).
     2. Chạy `make classify SCENARIOS="S1 S2 S3 S4"` (hoặc chạy bổ sung `"S3 S4"` nếu máy đã có `"S1 S2"` của A7 trong `results/preds/`) để tạo đủ file `results/preds/{dataset}_{scenario}_xgb.parquet` theo `DEFAULT_IMBALANCE="none"`.
     3. Chạy nhanh hệ lai tái sử dụng điểm Tầng 1 đã lưu:
        ```bash
        python scripts/04_run_anomaly_hybrid.py --dataset all --scenarios S1 S2 S3 S4 --detectors iforest --hybrid-only
        ```
     4. Chạy lại các notebook `B02`, `B03`, `B05` để cập nhật bảng/hình hệ lai theo nền `xgb (none)` (dự kiến lúc đó FPR hệ lai CIC-2018 S2 sẽ giảm từ `11,95%` xuống chỉ còn **`~1,1%`** vì `xgb` nền chỉ còn `0,15%` + Tầng 1 `~0,94%`!).

---

## 3. Danh sách công việc tiếp theo của Thành viên A (theo `docs/PhanCong.md`)

Sau khi hoàn thành **A1–A7**, đây là các đầu việc còn lại của A xếp theo thứ tự phụ thuộc hợp lý nhất:

### Bước 0 · Review & Merge chuỗi nhánh của B vào `main`
- Vì 5 nhánh `b5-b6-anomaly` → `b7-hybrid` → `b8-b9-s3-s4` → `b10-shift` → `b11-b13-conformal` kế thừa nhau, A chỉ cần review theo mốc và **merge `b11-b13-conformal` vào `main`** (sau đó xoá/đóng các PR trung gian nếu không cần giữ nhánh con), rồi chạy `pytest -q tests` xác nhận môi trường sạch.
- Chạy `make classify SCENARIOS="S3 S4"` (theo `DEFAULT_IMBALANCE="none"` mới nhất của A7) để lấy bộ dự đoán S3/S4 mới dùng chung cho A9, A10 và đồng bộ B7/B8/B9/B13.

### A8 · Tuning mô hình tốt nhất (🟡 · tuần 3)
- Cài `classifiers.tune` (Optuna, `StratifiedKFold(5)`, tối ưu `macro-F1`) trên nền `DEFAULT_IMBALANCE="none"`.
- Ghi log tham số vào `results/logs/experiments_A.csv` bằng `tracking.log_experiment`.
- Nếu A8 chốt tham số tốt hơn cho `xgb`, thông báo để cập nhật luôn bộ dự đoán `*_xgb.parquet` cho hệ lai (B7/B8).

### A9 · SHAP & đối chiếu với B10 (🔴 · tuần 3–4 — ưu tiên cao)
- Cài `explain.shap_values` trong `src/explain.py`, vẽ Beeswarm ở **S1/S2** và **S4** trên notebook `A03_shap_shortcut.ipynb`.
- **Giao điểm với B10 cần đối chiếu:** Kết quả B10 (`results/metrics/b10_adv-validation.csv`, `b10_ks-table.csv`) đã chỉ ra `Benign` của 2 mạng tách biệt với `CV ROC-AUC = 0,999999` và **24/39 cột có `KS ≥ 0,50`**, đứng đầu là:
  - `L4_DST_PORT` (`KS = 0,8479`, AdvImp `#1`)
  - Nhóm truyền lại TCP `RETRANSMITTED_*` (`KS = 0,8188–0,8423`)
  - `MIN_IP_PKT_LEN` (`0,7435`), `MIN_TTL` (`0,7432`), `MAX_TTL` (`0,7429`)
  - A hãy kiểm tra xem **top đặc trưng SHAP** giúp `xgb` đạt điểm cao ở S1/S2 và khiến `xgb` sụp ở S4 (`DR = 6,89%` / `2,30%` ở bản `balanced`) có trùng với danh sách shortcut/dịch chuyển này hay không.

### A10 · Thí nghiệm loại bỏ shortcut (🟡 · tuần 4)
- Cài `explain.shortcut_ablation`: train lại mô hình khi truyền `exclude_groups` vào `preprocessing.feature_columns` (các nhóm đã khai báo sẵn trong `configs/features.yaml → shortcut_candidates`: `ttl`, `port`, `l7`, `duration`).
- So sánh sự đánh đổi giữa điểm S1/S2 (giảm bao nhiêu) và độ tổng quát hoá sang S4 (tăng hay vẫn kẹt do các cột `RETRANSMITTED_*` còn dịch chuyển).

### A11 · Case study các ca bỏ sót (🟡 · tuần 4)
- Cài `explain.worst_misses`: lọc 10–20 flow tấn công bị mô hình phân loại tự tin đoán nhầm thành `Benign`, vẽ SHAP waterfall và giải thích.
- Gợi ý vùng dữ liệu từ B9 (`results/metrics/b9_top-confusions.csv`):
  - Trên CIC-2018: tập trung vào `other` (*Infilteration* — bị thả về `Benign` vì hành vi lưu lượng trùng nền bình thường) và các ca `dos` / `exploit-web` bị nhầm.
  - Trên UNSW: xem các cặp nhầm sang `Benign` hoặc nhầm chéo `recon ↔ bot-backdoor`, `exploit-web ↔ dos`.

### A12 · Threat model & Tấn công đối kháng mức 1 (🟡 · tuần 4 — **mở khoá trực tiếp cho B12**)
- **Kiểm tra trước khi code:** Mở `configs/features.yaml` (mục `attacker_controllable`, `derived`, `protected`) và **đối chiếu công thức chính xác** của 2 cột dẫn xuất `SRC_TO_DST_AVG_THROUGHPUT` và `SRC_TO_DST_SECOND_BYTES` theo tài liệu NetFlow v2 (vì `SRC_TO_DST_SECOND_BYTES` ở CIC-2018 từng có 59 dòng tới `6,6e304` — cần khớp đơn vị giây/ms khi tính lại).
- Cài `attacks.project`, `attacks.random_attack`, `attacks.greedy_attack` trong `src/attacks.py` sao cho `tests/test_attacks.py` chạy qua 100% (hiện đang có 1 case skipped `A12: project`).
- Chạy `scripts/05_run_adversarial.py` và `A04_adversarial.ipynb`:
  - Xuất đường cong Recall theo $\epsilon$ cho SVM, RF, XGBoost → `results/metrics/a12_recall-vs-eps.csv` và hình `a12_recall-vs-eps.png`.
- **Sản phẩm bàn giao bắt buộc cho B12:**
  - Lưu bộ flow tấn công **đã né thành công bộ phân loại (`xgb`)** cùng dự đoán/metadata (`row_id`, các cột đặc trưng 39 cột đã nhiễu, `epsilon`, `y_true`, `y_clf_pred`) vào file thống nhất (gợi ý `data/processed/adv_{dataset}.parquet` hoặc `results/preds/{dataset}_S2_adv.parquet`) và **ghi rõ đường dẫn/cấu trúc cột** khi mở PR để B chạy tiếp mục 3 của `B05_conformal.ipynb` (B12) và hoàn thiện TODO trong `scripts/05_run_adversarial.py`.

### A13 · Phòng vệ đối kháng (🟢 · tuần 5) & A14 · TabPFN (🟢 tuỳ chọn)
- `attacks.adversarial_training` (2–3 vòng) so sánh với tăng cường nhiễu ngẫu nhiên và feature squeezing; lập bảng đánh đổi độ bền vs FPR.
- Nếu còn thời gian và GPU, thử A14 (TabPFN trên tập con $\le 10\text{k}$ flow).

### A15 · Viết báo cáo & Slide phần A (🔴 · tuần 5)
- Hoàn thiện tiếp Google Docs: mục 3.2–3.3 (bổ sung A7, A8), Chương 5 (SHAP, shortcut A10, case study A11), Chương 6 (tấn công & phòng vệ đối kháng A12–A13).
- Chuẩn bị **5 slide của A**: Slide 4 (Kiến trúc 2 tầng), Slide 5 (Thước đo & lý do bỏ Accuracy), Slide 9 (SHAP & shortcut), Slide 11 (Tấn công đối kháng Recall theo $\epsilon$), Slide 12 (Phòng vệ & đánh đổi).

---

## 4. Giao diện & hàm dùng sẵn từ B để A gọi trực tiếp (khi cần cho A12/B12 hoặc notebook A)

1. **Bộ phát hiện bất thường + Conformal (`src/models/anomaly.py`, `src/conformal.py`):**
   - `anomaly.make_detector("iforest" | "ocsvm" | "lof" | "kmeans")` (fit trên `Benign` train sau `build_preprocessor(kind="distance")`).
   - `anomaly.anomaly_score(detector, X)` → điểm **càng cao càng bất thường**.
   - `conformal.conformal_pvalues(cal_scores, test_scores)` và `conformal.alert(pvalues, alpha=0.01)`.
   - Lưu ý: các dự đoán Tầng 1 và Conformal điểm `1 - pvalues` trên S1, S2, S3, S4 đã được lưu sẵn cục bộ ở `results/preds/{dataset}_{scenario}_{detector}.parquet` (không commit lên Git do `.gitignore`).
2. **Hệ lai (`src/models/hybrid.py`):**
   - `hybrid.combine(clf_pred, pvalues, alpha=0.01)` (phân loại trước — mặc định).
   - `hybrid.combine_filter_first(clf_pred, pvalues, alpha=0.01)` (lọc bất thường trước — dùng cho B13).
3. **Dịch chuyển phân phối (`src/shift.py`):**
   - `shift.adversarial_validation(X_unsw_benign, X_cic_benign)` → trả `(cv_auc, imp_series)`.
   - `shift.ks_table(X_unsw_benign, X_cic_benign)` → DataFrame `feature, statistic, pvalue`.

---

## 5. Đầu việc ghép chung tiếp theo (sau khi A xong A8–A12)

1. **B chạy B12:** Lấy flow đối kháng từ A12, cho đi qua `iforest` + Conformal để đo tỉ lệ Tầng 1 bắt lại được (`b12_*.png`, cập nhật `B05_conformal.ipynb` mục 3).
2. **Đồng bộ & chốt B15 (`C01_results_summary.ipynb`, `make report`):** Ghép bảng `experiments_A.csv` (nền `"none"` + kết quả A8 tuning) với `experiments_B.csv` tạo `results/metrics/b15_main-table.csv` và biểu đồ `b15_s1-s4-drop.png`.
3. **C4–C7 & B16:** Tổng hợp Chương 1, 3, 4, 5, 6, 7 trên Google Docs, ghép 15 slide hoàn chỉnh (dùng `docs/SLIDE_NOTICE.md`), chạy kiểm chứng sạch từ đầu (`C6`) và tập bảo vệ chéo (`C7`).
