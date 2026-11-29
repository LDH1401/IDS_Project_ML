# Kiến trúc hệ thống · Đề tài 3 (IDS)

## 1. Kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph SRC["Nguồn dữ liệu · NetFlow v2"]
        direction LR
        UNSW[("NF-UNSW-NB15-v2<br/>~2,4 triệu flow")]
        CIC[("NF-CSE-CIC-IDS2018-v2<br/>~18,9 triệu flow")]
        UNSW ~~~ CIC
    end

    PREP["Chuẩn bị dữ liệu<br/>làm sạch · bỏ IP<br/>subsample phân tầng<br/>thống nhất nhãn"]

    subgraph SCN["4 kịch bản đánh giá"]
        direction LR
        S1["S1<br/>ngẫu nhiên"]
        S2["S2<br/>khử trùng lặp"]
        S3["S3<br/>zero-day"]
        S4["S4<br/>cross-dataset"]
        S1 ~~~ S2 ~~~ S3 ~~~ S4
    end

    PIPE["Tiền xử lý<br/>log1p · chuẩn hoá · one-hot<br/>chỉ học trên tập train"]

    subgraph HYB["Hệ lai 2 tầng"]
        T2["Tầng 2<br/>Phân loại có giám sát<br/>LR · NB · KNN · DT<br/>SVM · RF · XGBoost"]
        T1["Tầng 1<br/>Phát hiện bất thường<br/>Isolation Forest · OCSVM<br/>LOF · K-Means<br/>+ ngưỡng conformal"]
        DEC{"Gộp<br/>kết quả"}
    end

    subgraph OUTS["Đầu ra"]
        direction LR
        OUT1["Cảnh báo có tên<br/>họ tấn công X"]
        OUT2["Cảnh báo chưa xác định<br/>nghi zero-day"]
        OUT3["Bình thường"]
        OUT1 ~~~ OUT2 ~~~ OUT3
    end

    subgraph EVAL["Đánh giá và phân tích"]
        direction LR
        MET["Thước đo<br/>Macro-F1 · Detection Rate<br/>FPR · PR-AUC"]
        ERR["Phân tích lỗi<br/>SHAP · shortcut<br/>dịch chuyển phân phối"]
        ADV["Tấn công đối kháng<br/>đưa flow đã sửa qua hệ lai<br/>adversarial training"]
        MET ~~~ ERR ~~~ ADV
    end

    RES[("Kết quả<br/>bảng · biểu đồ · báo cáo")]

    SRC --> PREP --> SCN --> PIPE
    PIPE -->|"train: mọi flow có nhãn"| T2
    PIPE -->|"train: chỉ flow Benign"| T1
    T2 --> DEC
    T1 --> DEC
    DEC --> OUTS
    OUTS --> EVAL
    EVAL --> RES

    classDef sup fill:#DBEAFE,stroke:#2563EB,color:#0F172A
    classDef ano fill:#DCFCE7,stroke:#16A34A,color:#0F172A
    classDef proc fill:#EEF2F7,stroke:#64748B,color:#0F172A
    classDef store fill:#FFFFFF,stroke:#94A3B8,color:#0F172A
    classDef alert fill:#FEE2E2,stroke:#DC2626,color:#0F172A
    classDef unk fill:#FFEDD5,stroke:#EA580C,color:#0F172A
    classDef ok fill:#D1FAE5,stroke:#059669,color:#0F172A
    classDef adv fill:#FEF3C7,stroke:#D97706,color:#0F172A
    class T2 sup
    class T1 ano
    class PREP,S1,S2,S3,S4,PIPE,DEC,MET,ERR proc
    class UNSW,CIC,RES store
    class OUT1 alert
    class OUT2 unk
    class OUT3 ok
    class ADV adv
```

---

## 2. Hệ lai 2 tầng

### 2a. Huấn luyện

```mermaid
flowchart LR
    TR["Tập train<br/>Benign + tấn công"]
    T2F["Huấn luyện tầng 2<br/>phân loại có giám sát"]
    BEN{"Flow Benign<br/>chia 80% / 20%"}
    T1F["Huấn luyện tầng 1<br/>phát hiện bất thường"]
    CAL["Tập hiệu chuẩn<br/>không dùng để train"]
    CS["Điểm hiệu chuẩn<br/>s1 … sn"]

    TR -->|"toàn bộ flow + nhãn"| T2F
    TR -->|"chỉ Benign"| BEN
    BEN -->|"80%"| T1F
    BEN -->|"20%"| CAL
    T1F -. "chấm điểm" .-> CS
    CAL --> CS

    classDef sup fill:#DBEAFE,stroke:#2563EB,color:#0F172A
    classDef ano fill:#DCFCE7,stroke:#16A34A,color:#0F172A
    classDef proc fill:#EEF2F7,stroke:#64748B,color:#0F172A
    classDef store fill:#FFFFFF,stroke:#94A3B8,color:#0F172A
    class T2F sup
    class BEN,T1F,CAL ano
    class TR proc
    class CS store
```

### 2b. Phát hiện, với mỗi flow mới

```mermaid
flowchart TB
    X["Flow mới"]
    PP["Tiền xử lý"]
    T2["Tầng 2<br/>dự đoán nhãn"]
    D1{"Kết quả?"}
    ALX["CẢNH BÁO<br/>tấn công X"]
    T1["Tầng 1<br/>điểm bất thường s(x)"]
    PV["p-value conformal<br/>so với điểm hiệu chuẩn"]
    D2{"p ≤ α ?"}
    UNK["CẢNH BÁO<br/>chưa xác định<br/>nghi zero-day"]
    OK["BÌNH THƯỜNG"]

    X --> PP --> T2 --> D1
    D1 -->|"tấn công X"| ALX
    D1 -->|"Benign"| T1 --> PV --> D2
    D2 -->|"có"| UNK
    D2 -->|"không"| OK

    classDef sup fill:#DBEAFE,stroke:#2563EB,color:#0F172A
    classDef ano fill:#DCFCE7,stroke:#16A34A,color:#0F172A
    classDef proc fill:#EEF2F7,stroke:#64748B,color:#0F172A
    classDef alert fill:#FEE2E2,stroke:#DC2626,color:#0F172A
    classDef unk fill:#FFEDD5,stroke:#EA580C,color:#0F172A
    classDef ok fill:#D1FAE5,stroke:#059669,color:#0F172A
    class T2 sup
    class T1,PV ano
    class X,PP,D1,D2 proc
    class ALX alert
    class UNK unk
    class OK ok
```

- Tầng 1 chỉ **thêm** cảnh báo, không xoá cảnh báo của tầng 2, nên hệ lai bắt được ít nhất bằng tầng 2 đứng một mình.
- Với α = 1%, tầng 1 thêm tối đa khoảng 1% báo động giả (khi traffic bình thường mới giống tập hiệu chuẩn).
