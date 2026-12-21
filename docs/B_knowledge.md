# Sổ tay kiến thức thuyết trình & phản biện cho Thành viên B (`B_knowledge`)

> Tài liệu tích luỹ xuyên suốt các bước B5 → B13 để bạn nắm chắc bản chất, hiểu code mình viết và tự tin trả lời mọi câu hỏi phản biện của giảng viên (kể cả phần giao thoa với A).

> **Cập nhật 19/12:** số liệu dưới đây là của bản chạy ngày 18/12, khi bộ phân loại (và XGBoost trong hệ lai) còn dùng `class_weight="balanced"`. Từ A7, mặc định là `DEFAULT_IMBALANCE = "none"`; số mới nằm ở phần nhận xét của notebook B02, B03, B05, các file `results/metrics/b*.csv` và bản tóm tắt `docs/B_report.md`. Số của các bộ phát hiện bất thường (B5, B11) và B10 không đổi.

---

## 1. Nền tảng dữ liệu & 39 đặc trưng NetFlow v2 (liên quan mật thiết tới B)
- **Vì sao dùng 39 đặc trưng thay vì 43?**
  - Bỏ `IPV4_SRC_ADDR`, `IPV4_DST_ADDR` (tránh học thuộc IP lab — rò rỉ dữ liệu).
  - Bỏ `L4_SRC_PORT` (cổng nguồn ngẫu nhiên theo phiên).
  - Bỏ `DNS_QUERY_ID` (chốt ở C1: mã truy vấn DNS ngẫu nhiên làm 2 flow DNS giống hệt nhau bị coi là khác nhau, khiến khử trùng lặp ở S2/S3/S4 bị sót tới 63,1% trên CIC-2018).
- **2 “lối tắt” (shortcuts) lớn nhất cần nhớ:**
  1. `MIN_TTL` / `MAX_TTL`: Ở UNSW Benign có TTL=31; ở CIC Benign có TTL=0/128 còn tấn công hay có TTL=63/127. Mô hình học mẹo này đạt điểm cao ở S1/S2 nhưng sẽ **sụp đổ ở S4**.
  2. `FLOW_DURATION_MILLISECONDS`: Nhiều giá trị ~4,29 triệu ms thực chất là **lỗi tràn số uint32** ($2^{32}/1000$), không phải thời lượng thật.

## 2. Bộ phát hiện bất thường — Tầng 1 (B5)
- **Nguyên tắc sống còn:** Chỉ fit trên **80% flow `Benign`** của tập `train`. **Tuyệt đối không** cho Tầng 1 nhìn flow tấn công hay 20% `cal`.
- **Tại sao phải dùng `kind="distance"` (`log1p` + `StandardScaler` + one-hot)?**
  - Các cột byte/gói lệch đuôi cực mạnh (từ vài chục byte tới hàng trăm triệu byte). Nếu không lấy `log1p` và chuẩn hoá, `KMeansDetector`, `LOF` và `OCSVM` sẽ bị cột `IN_BYTES` nuốt chửng mọi đặc trưng khác.
- **Tại sao `ocsvm` dùng `Nystroem + SGDOneClassSVM` và `lof` dùng `_SubsampleScoreWrapper`?**
  - `OneClassSVM` chuẩn và `LOF` có độ phức tạp bậc 2–3 theo số dòng train; trên ~400.000 flow Benign sẽ treo máy hoặc tràn RAM. Xấp xỉ `Nystroem` (300 thành phần RBF) + `SGDOneClassSVM` chạy tuyến tính $O(n)$, còn `LOF` fit trên 10.000 mẫu Benign xác định rồi chấm điểm theo lô 25.000 dòng.
- **Quy ước dấu điểm bất thường (`anomaly_score`):**
  - `sklearn` quy ước `score_samples` **càng cao càng bình thường**. Code của B đổi dấu (`-score_samples`) để điểm **càng cao càng bất thường**.

## 3. Ảnh hưởng của trùng lặp — S1 vs S2 (B6)
- **Bẫy học thuật:** S1 chia ngẫu nhiên khi còn trùng lặp → 69%–77% dữ liệu lặp lại → test gặp lại bản sao y hệt từ train → kết quả đẹp giả tạo.
- **Điểm tinh tế giữa Supervised vs Unsupervised trên CIC-2018:**
  - Tại sao ở CIC-2018 `iforest` S2 (`PR-AUC = 0,8108`) lại cao hơn S1 (`0,6986`)? Vì Tầng 1 chỉ học trên `Benign`: khi bỏ `DNS_QUERY_ID` và khử trùng lặp, các cụm Benign DNS lặp hàng trăm nghìn lần không còn làm lệch phân phối chuẩn và ngưỡng hiệu chuẩn nữa.

## 4. Bộ câu hỏi phản biện mẫu (cập nhật dần)
- **Hỏi:** *Tại sao `iforest` ở S2 UNSW chỉ bắt được 22,3% tấn công, CIC-2018 chỉ 16,9%? Có phải mô hình quá tệ?*
  - **Trả lời:** Không. Thứ nhất, ta đang ép `FPR ≤ 1%` trên Traffic bình thường (`cal`) — một ngưỡng cực khắt khe để không làm đội SOC bị ngập báo động giả. Thứ hai, `PR-AUC` của `iforest` trên CIC đạt **0,8108** và bắt riêng `bruteforce` tới **85,21%**; DR tổng thấp vì tập test bị chi phối bởi `dos` (16,7%) và `Infilteration` (chỉ 1,08% vì hành vi giống hệt Benign). Thứ ba, trong kiến trúc **hệ lai 2 tầng**, Tầng 1 không thay thế Tầng 2 mà chỉ là lớp lưới an toàn phía sau để bắt thêm các ca **zero-day** mà Tầng 2 bỏ lọt.
- **Hỏi:** *Tại sao không dùng Accuracy để đánh giá mô hình IDS?*
  - **Trả lời:** Vì UNSW có tới **96,02% Benign**; một mô hình đoán 100% là Benign vẫn đạt 96% Accuracy nhưng hoàn toàn vô dụng. Ta phải dùng `Macro-F1` (đánh giá công bằng các họ hiếm), `Detection Rate`, `FPR`, `PR-AUC` và `FPR@DR95%`.

## 5. Hệ lai 2 tầng — Phân loại trước, Bất thường sau (B7)
- **Vì sao đặt Tầng 2 (XGBoost) chạy TRƯỚC Tầng 1 (Isolation Forest), không làm ngược lại?**
  - Khi đặt Tầng 2 trước, mọi tấn công đã biết được gọi **đúng tên họ** (`dos`, `exploit-web`...), Tầng 1 chỉ kiểm tra lại những flow bị Tầng 2 đoán là `Benign` để cứu zero-day bằng nhãn `"unknown"`. Nhờ vậy $\text{DR}_{\text{hybrid}} \ge \text{DR}_{\text{clf}}$ **luôn đúng về mặt toán học**, không bao giờ làm rơi tấn công đã biết như cách "lọc bất thường trước" (sẽ kiểm chứng ở B13).
- **Nhãn `"unknown"` được tính điểm ra sao?**
  - Được tính là **1 cảnh báo** (nằm trong `detection_rate` nếu là tấn công, nằm trong `fpr` nếu là Benign), nhưng **không tính là 1 lớp** khi tính `macro_f1` (đoán `unknown` cho `dos` là sai tên họ trong `macro_f1`, nên `macro_f1` của hệ lai trên S1/S2 giảm cực nhẹ `~0,001`).
- **Câu hỏi phản biện:** *Tại sao ở CIC-2018 S2, `FPR_hybrid` lên tới 11,95%? Tầng 1 bị hỏng Conformal à?*
  - **Trả lời:** Không! Tầng 1 chỉ cộng thêm đúng **+0,94%** (`11,01% → 11,95%`), hoàn toàn nằm trong bảo đảm $\alpha = 1\%$. Con số `11,01%` nền là do `XGBoost` với `class_weight="balanced"` (A6) đẩy mạnh trọng số cho lớp hiếm `other`/*Infilteration* nên đoán nhầm nhiều Benign DNS thành tấn công.

## 6. Kịch bản S3 (Zero-day), S4 (Cross-dataset) & Ma trận nhầm lẫn (B8, B9)
- **Hiểu đúng cách đánh giá S3:** Tập `test` của `S3-F` vẫn chứa cả `Benign` + các họ tấn công đã biết + họ `F` bị ẩn. Khi báo cáo kết quả S3, ta đo **2 con số quan trọng**: `DR_zeroday` (tính riêng trên các flow thuộc họ `F`) và `FPR` (trên `Benign`).
- **Khi nào Tầng 1 cứu được Zero-day (`S3-bruteforce` 0,95% → 85,79%, `S3-dos` 65,14% → 80,13%)?**
  - Khi họ tấn công mới có cấu trúc NetFlow khác hẳn `Benign` (nhiều kết nối lặp, gói/byte bất thường) nhưng lại khác đặc trưng với các họ tấn công cũ nên Tầng 2 không nhận ra.
- **Khi nào cả Hệ lai lẫn Tầng 1 đều bất lực (`S3-other` / *Infilteration* chỉ đạt 1,23%)?**
  - Khi tấn công giả dạng lưu lượng nội bộ bình thường (Infilteration) ở mức metadata NetFlow v2. Bằng chứng đắt giá: khi bỏ `other` khỏi tập train ở `S3-other`, FPR của `xgb` lập tức rớt từ **11,01% → 0,002%**.
- **Vì sao `unsw S3-dos` (98,71%) và `unsw S3-recon` (96,59%) không cần Tầng 1 mà `xgb` vẫn bắt cao?**
  - Vì ở UNSW, `dos` và `recon` có nhiều đặc trưng giao thoa với `exploit-web` và `other` còn nằm trong tập train. `xgb` đoán nhầm chúng sang nhãn tấn công khác (sai tên họ, nhưng vẫn đúng là `Attack`).
- **Ma trận nhầm lẫn S2 (`b9_confusion-s2.png`) nói gì?**
  - Các lỗi lớn nhất trên UNSW đều là nhầm giữa các họ tấn công gần nhau (`exploit-web ↔ dos`, `recon ↔ bot-backdoor`), ít nhầm sang `Benign` (`0,67%`). Còn trên CIC-2018, điểm nghẽn lớn nhất là `benign -> other` (**5.540 flow, 11,01%**).
- **Câu hỏi phản biện:** *Tại sao trên S4, `Naive Bayes` (`unsw -> cic2018`) có DR tới 96,42%, cao hơn nhiều `XGBoost` (6,89%)?*
  - **Trả lời:** Vì `Naive Bayes` có `FPR = 65,85%` (gần 2/3 traffic bình thường cũng bị hô là tấn công)! Một mô hình báo động bừa thì DR lúc nào cũng cao; nhìn sang `FPR` và `PR-AUC` (`0,34`) sẽ thấy nó không dùng được trong thực tế.

## 7. Dịch chuyển phân phối giữa hai mạng (B10)
- **Tại sao gọi là Adversarial Validation?**
  - Thông thường Random Forest học phân biệt `Attack` vs `Benign`. Ở đây ta đảo mục tiêu: bỏ `Attack` đi, chỉ giữ `Benign` của 2 mạng và bắt mô hình đoán `0 = UNSW`, `1 = CIC-2018`. Nếu AUC cao gần `1,0`, chứng tỏ hai môi trường mạng có chữ ký nền hoàn toàn khác nhau — thuật ngữ gọi là **covariate shift**.
- **2 con số cốt lõi của B10:**
  - `5-fold CV ROC-AUC = 0,999999` (phân biệt `Benign` UNSW vs CIC chính xác gần 100%).
  - **24 / 39 đặc trưng** có `KS statistic ≥ 0,50` (`p-value ≈ 0`). Đứng đầu là `L4_DST_PORT` (`KS = 0,8479`), `RETRANSMITTED_OUT_PKTS` (`0,8423`), `RETRANSMITTED_IN_BYTES` (`0,8223`), `RETRANSMITTED_OUT_BYTES` (`0,8188`), `MIN_IP_PKT_LEN` (`0,7435`), `MIN_TTL` (`0,7432`), `MAX_TTL` (`0,7429`).
- **Câu hỏi phản biện:** *Nếu `L4_DST_PORT` và `TTL` gây dịch chuyển nặng như vậy, sao không xoá bỏ luôn chúng?*
  - **Trả lời:** Có thí nghiệm **A10** (của Thành viên A) khảo sát việc bỏ từng nhóm shortcut (`ttl`, `port`, `l7`, `duration`). Tuy nhiên nếu bỏ quá nhiều đặc trưng hạ tầng, khả năng nhận diện trong mạng gốc giảm đi (ví dụ `recon` hay tấn công web dựa mạnh vào cổng đích), trong khi vẫn còn hàng loạt cột TCP/gói (`RETRANSMITTED_*`, `MIN_IP_PKT_LEN`) dịch chuyển do cấu hình phòng lab. Giải pháp căn cơ hơn là **hiệu chuẩn lại (re-calibrate)** hoặc **fine-tune trên chính traffic Benign của mạng đích**.

## 8. Conformal Anomaly Detection (B11) & Thứ tự lọc Hệ lai (B13)
- **Vì sao Conformal chỉ cần 1 dòng chia `(1 + #{s_i >= s(x)}) / (n + 1)` lại bảo đảm được `FPR ≤ α`?**
  - Vì tập `cal` và tập `Benign` trong `test` đều là các mẫu ngẫu nhiên rút từ cùng một phân phối chuẩn (tính hoán vị — *exchangeability*). Do đó thứ hạng điểm của một flow Benign mới rơi đều từ `1` đến `n+1`, xác suất nó lọt vào top $\alpha$ lớn nhất không vượt quá $\alpha$.
- **Tại sao cộng thêm `1` vào tử và mẫu trong công thức p-value?**
  - Để tránh `p-value = 0` khi gặp một điểm cao hơn toàn bộ tập `cal`, và đảm bảo bất đẳng thức $\mathbb{P}(p \le \alpha) \le \alpha$ chặt chẽ về mặt toán học với mẫu hữu hạn.
- **Tại sao B13 chứng minh `combine` (Phân loại trước) hơn hẳn `combine_filter_first` (Lọc bất thường trước)?**
  - `combine_filter_first` biến Tầng 1 thành cổng chặn nối tiếp: bất kỳ flow tấn công đã biết nào có điểm bất thường chưa vượt ngưỡng `α = 1%` đều bị xoá thành `Benign` trước khi kịp tới `XGBoost`, khiến DR tụt từ **`99,89% → 22,29%`** (UNSW) và **`97,76% → 16,94%`** (CIC).
- **Câu hỏi phản biện:** *Tại sao trên `b11_conformal-s1-s2.csv`, ở một vài điểm nhỏ (ví dụ `unsw S2 lof α=0,01`), `actual_fpr = 0,0105` hơi nhỉnh hơn `0,01` một chút (0,05%)?*
  - **Trả lời:** Bảo đảm Conformal là bảo đảm theo **kỳ vọng (expected coverage)** trên các lần lấy mẫu ngẫu nhiên `cal`/`test` hữu hạn (ở đây $n_{\text{cal}} \approx 96\text{k}$ hoặc $23\text{k}$), nên từng tập test đơn lẻ có dao động lấy mẫu rất nhỏ cỡ $\pm 0,05\%$ là hoàn toàn đúng lý thuyết (khác hẳn sự sụp đổ hàng chục lần ở S4!).
- **Tóm tắt phạm vi đã làm vs còn chờ Thành viên A:**
  - Đã hoàn thành 100% phần độc lập của B: **B5, B6, B7, B8, B9, B10, B11, B13** (và **B12, B15** đã được ghép xong trên `main`).

## 9. Autoencoder (PyTorch) vs Isolation Forest (B14 — mở rộng R4)
- **Vì sao Autoencoder mạnh hơn hẳn `Isolation Forest` ở S1, S2 và `S3-exploit-web`/`S3-dos`?**
  - `Isolation Forest` cắt ngẫu nhiên từng trục một (axis-aligned splits) nên khó nắm bắt các ràng buộc phi tuyến đa biến giữa 39 đặc trưng NetFlow. Ngược lại, **Autoencoder** nén toàn bộ đầu vào qua nút cổ chai 16 chiều (`64 → 32 → 16 → 32 → 64`), học được *đường cong (manifold)* của traffic `Benign` — nên bất kỳ tấn công nào phá vỡ mối liên hệ giữa byte/gói/cờ TCP/thời lượng đều có lỗi tái tạo MSE vọt lên ngay (`unsw S2`: `22,3% → 63,4%`; `hybrid_ae` `unsw S3-exploit-web`: `53,5% → 80,8%`).
- **Vì sao trên biểu đồ `b14_loss-and-conformal.png`, đường `val_mse` lại THẤP HƠN `train_mse`?**
  - Không phải lỗi rò rỉ dữ liệu! Khi tính `train_mse` ở chế độ `model.train()`, lớp **`Dropout(0.1)`** ngẫu nhiên tắt 10% nơ-ron ở tầng ẩn đầu nên việc tái tạo khó hơn. Khi tính `val_mse` ở chế độ `model.eval()`, toàn bộ nơ-ron đều hoạt động nên MSE thấp hơn một cách lành mạnh.
- **Câu hỏi phản biện:** *Autoencoder thắng tới +41 điểm % DR ở S2, sao không thay hẳn `Isolation Forest` làm Tầng 1 mặc định?*
  - **Trả lời:** Hai lý do thực tế rất rõ: (1) Ở **S4 cross-dataset**, vì học bám quá sát manifold `Benign` mạng nguồn, Autoencoder nổ **`FPR = 99,23%` / `99,17%`** (gần như báo nhầm 100% traffic bình thường mạng mới!), trong khi `iforest` chỉ `11,57%` / `42,90%`; (2) `Isolation Forest` không cần cài PyTorch và train rất nhanh (`0,7s–3,6s` vs `38,6s–115,4s` trên CPU). Do đó, **`iforest` là lựa chọn an toàn cho baseline tổng quát**, còn **Autoencoder là lựa chọn nâng cấp xuất sắc khi có dữ liệu `Benign` ngay tại mạng đích để re-train & re-calibrate Conformal**.
- **Câu hỏi phản biện:** *Autoencoder đã hội tụ chưa?*
  - **Trả lời:** Train tới khi early stopping kích hoạt chứ không chặn cứng: script đặt `--epochs 200` chỉ làm trần; early stopping (`patience = 4`) dừng mọi lần train ở epoch 38–141 (epoch tốt nhất 34–137), rồi khôi phục trọng số của epoch tốt nhất. Đường `val_mse` đã thoải nhưng chưa phẳng hẳn (20 epoch trước điểm tốt nhất `val_mse` chỉ còn giảm `12,6%` (UNSW) và `10,7%` (CIC-2018)), nên tăng `patience` có thể còn cải thiện chút ít. Bản đầu chặn ở 20 epoch (epoch tốt nhất luôn là 19–20, early stopping chưa kích hoạt); train tới khi dừng đổi DR: UNSW S1 `84,36%` → `85,09%`, UNSW S2 `57,34%` → `63,42%`, CIC-2018 S1 `53,49%` → `61,73%`, CIC-2018 S2 `40,90%` → `50,74%`, còn kết luận so với Isolation Forest không đổi.
