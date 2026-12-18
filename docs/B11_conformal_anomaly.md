# B11 — Conformal Anomaly Detection: Lý thuyết, Kiểm chứng S1/S2 và Sụp đổ ở S4

> Tài liệu giải thích phần **B11**: cách biến mọi điểm bất thường thô thành **ngưỡng cảnh báo có bảo đảm toán học `FPR ≤ α`**, và lý do bảo đảm đó gãy ở S4.
> File liên quan: [src/conformal.py](file:///d:/IDS_Project_ML/src/conformal.py), [B05_conformal.ipynb](file:///d:/IDS_Project_ML/notebooks/B05_conformal.ipynb), [b11_conformal-s1-s2.csv](file:///d:/IDS_Project_ML/results/metrics/b11_conformal-s1-s2.csv), [b11_conformal-s4.csv](file:///d:/IDS_Project_ML/results/metrics/b11_conformal-s4.csv), [b11_conformal-fpr-s1-s2.png](file:///d:/IDS_Project_ML/results/figures/b11_conformal-fpr-s1-s2.png), [b11_conformal-s4-breakdown.png](file:///d:/IDS_Project_ML/results/figures/b11_conformal-s4-breakdown.png).

---

## 1. Conformal Anomaly Detection giải quyết vấn đề gì?

Bốn bộ phát hiện bất thường ở B5 có thang điểm khác nhau hoàn toàn (`iforest` trả điểm quanh `0,3–0,7`, `KMeans` trả khoảng cách Euclid từ `0` tới hàng chục đơn vị, `OCSVM` và `LOF` có thang đo khác nữa). Nếu đặt ngưỡng cứng theo cảm tính, ta không bao giờ biết sẽ gây ra bao nhiêu **báo động giả (`FPR`)** cho đội SOC.

**Inductive Conformal Anomaly Detection (ICAD)** giải quyết triệt để vấn đề này qua 2 bước cực kỳ gọn:
1. Tách riêng **20% `Benign`** của tập `train` làm tập hiệu chuẩn **`cal`** ($n$ flow sạch chưa từng dùng để fit detector). Tính điểm bất thường $s_1, s_2, \dots, s_n$ trên `cal` (quy ước điểm **càng cao càng bất thường**).
2. Với mỗi flow kiểm thử $x$ có điểm $s(x)$, tính **Conformal p-value**:
   $$p(x) = \frac{1 + \#\{s_i \in \text{cal} : s_i \ge s(x)\}}{n + 1}$$
   - **Ý nghĩa trực giác:** $p(x)$ là tỷ lệ số flow bình thường trong `cal` có vẻ “kỳ quặc ngang bằng hoặc hơn” flow $x$.
   - Nếu $p(x) \le \alpha$ (ví dụ $\alpha = 0{,}01$), nghĩa là flow $x$ nằm trong nhóm **1% kỳ lạ nhất** so với traffic bình thường chuẩn → **Báo động!**

---

## 2. Định lý bảo đảm & Kiểm chứng trên S1 / S2

**Định lý:** Nếu các mẫu bình thường trong tập `cal` và tập `test` **cùng phân phối / hoán vị được (exchangeable)**, thì với mọi mức $\alpha \in (0, 1)$, xác suất báo nhầm một flow bình thường mới luôn bị chặn trên:
$$\mathbb{P}(\text{báo nhầm Benign}) \le \alpha$$

### Kết quả thực nghiệm khi quét $\alpha \in \{0,005; 0,01; 0,02; 0,05; 0,10\}$ (`b11_conformal-s1-s2.csv`):

| Kịch bản | Ngưỡng $\alpha$ | `iforest` FPR | `ocsvm` FPR | `lof` FPR | `kmeans` FPR |
|---|---:|---:|---:|---:|---:|
| `unsw / S2` | 0,005 | 0,0051 | 0,0052 | 0,0052 | 0,0049 |
| `unsw / S2` | **0,010** | **0,0099** | **0,0100** | **0,0105** | **0,0102** |
| `unsw / S2` | 0,050 | 0,0496 | 0,0491 | 0,0504 | 0,0491 |
| `unsw / S2` | 0,100 | 0,1001 | 0,1003 | 0,1007 | 0,0977 |
| `cic2018 / S2` | **0,010** | **0,0096** | **0,0099** | **0,0104** | **0,0097** |
| `cic2018 / S2` | 0,050 | 0,0509 | 0,0516 | 0,0472 | 0,0510 |
| `cic2018 / S2` | 0,100 | 0,0993 | 0,1022 | 0,1000 | 0,0986 |

- Toàn bộ đường cong ở hình `b11_conformal-fpr-s1-s2.png` **bám sát đường chéo $y = \alpha$** cho cả 4 mô hình không cần tinh chỉnh siêu tham số nào!
- Khi nới ngưỡng lên $\alpha = 0,05$ hoặc `0,10`, tỷ lệ bắt được tấn công của Tầng 1 tăng rất mạnh (ví dụ `unsw S2 kmeans`: DR `23,33% → 75,42% → 99,96%`; `cic2018 S2 iforest`: `16,94% → 73,26% → 87,13%`).

---

## 3. Sụp đổ bảo đảm ở S4 vì Dịch chuyển phân phối (`b11_conformal-s4-breakdown.png`)

Khi chạy chéo hai mạng ở S4 (hiệu chuẩn trên `cal` của mạng nguồn, đo `FPR` trên `Benign` của mạng đích), giả định **exchangeability** sụp đổ hoàn toàn (`CV AUC = 0,999999` đã chứng minh ở B10):

| Chiều S4 | Ngưỡng đặt $\alpha$ | `iforest` FPR (Gấp) | `kmeans` FPR (Gấp) | `ocsvm` FPR (Gấp) | `lof` FPR (Gấp) |
|---|---:|---:|---:|---:|---:|
| `unsw -> cic2018` | **0,01** | 11,57% (**11,6x**) | 71,00% (**71,0x**) | 72,32% (**72,3x**) | 79,05% (**79,0x**) |
| `cic2018 -> unsw` | **0,01** | 42,90% (**42,9x**) | 50,14% (**50,1x**) | 69,38% (**69,4x**) | 4,23% (4,2x) |

- Ở $\alpha = 0,10$, hầu hết mô hình đẩy FPR lên **91% – 99,999%** — tức gần như toàn bộ traffic bình thường của mạng mới bị coi là dị thường!
- **Bài học triển khai thực tế:** Muốn dùng Conformal tại một mạng mới, bắt buộc phải thu thập tập `cal` **ngay tại mạng mới đó** (dù chỉ cần vài nghìn flow Benign không cần gán nhãn tấn công) để hiệu chuẩn lại ngưỡng.

---

## 4. Đoạn code tính Conformal $O((n+m)\log n)$ trong `src/conformal.py`

Nhờ sắp xếp `cal_scores` một lần rồi tìm nhị phân (`np.searchsorted`), code chạy dưới 0,05 giây cho hàng trăm nghìn flow:

```python
cal_sorted = np.sort(cal)
n = len(cal_sorted)
n_ge = n - np.searchsorted(cal_sorted, test, side="left")
return (1.0 + n_ge) / (n + 1.0)
```
