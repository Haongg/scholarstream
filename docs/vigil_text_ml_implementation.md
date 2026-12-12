# Tài Liệu Thiết Kế & Hiện Thực ML Theo Kiến Trúc VIGIL Cho Dữ Liệu Văn Bản (ScholarStream)

Tài liệu này đặc tả chi tiết việc hiện thực hệ thống Multi-Label Class-Incremental Learning (MLCIL) có kiểm soát rủi ro (risk-controlled) cho **ScholarStream** dựa trên bài báo:

> **VIGIL: Valid incremental gating with incomplete labels for risk control in continual learning** (IJCAI '27 submission, file gốc tại [`docs/_IJCAI_27__VIGIL__Valid_incremental_gating_with_incomplete_labels_for_risk_control_in_continual_learning.pdf`](./_IJCAI_27__VIGIL__Valid_incremental_gating_with_incomplete_labels_for_risk_control_in_continual_learning.pdf)).

Khác với bài báo gốc sử dụng **frozen image encoder (ViT-B/16)** trên PASCAL VOC / MS-COCO, tài liệu này **chuyển đổi toàn bộ tầng trích xuất đặc trưng sang frozen scientific text encoder (SPECTER2 / BGE / SciBERT)** phù hợp với dữ liệu bài báo khoa học (`title` + `abstract`) từ tầng Gold của ScholarStream, đồng thời giữ nguyên toàn bộ đảm bảo toán học finite-sample của **PACE** và **TAIL$_H$**.

---

## Mục Lục

1. [Tổng Quan Kiến Trúc VIGIL Cho Dữ Liệu Text](#1-tổng-quan-kiến-trúc-vigil-cho-dữ-liệu-text)
2. [Thiết Kế Bài Toán & Đảm Bảo Toán Học](#2-thiết-kế-bài-toán--đảm-bảo-toán-học)
3. [Chuyển Đổi Image Encoder → Frozen Text Encoder](#3-chuyển-đổi-image-encoder--frozen-text-encoder)
4. [Data Firewall & Cách Ly Dữ Liệu (Roles & Isolation)](#4-data-firewall--cách-ly-dữ-liệu-roles--isolation)
5. [Tầng Học Tăng Dần Trên Text Embeddings (Frozen-Feature Learners)](#5-tầng-học-tăng-dần-trên-text-embeddings-frozen-feature-learners)
6. [PACE: Engine Chứng Nhận Theo Vòng Đời](#6-pace-engine-chứng-nhận-theo-vòng-đời)
7. [TAIL$_H$: Kiểm Toán Lớp Cũ Với Nhãn Thiếu Dưới Ngân Sách Cứng](#7-tail_h-kiểm-toán-lớp-cũ-với-nhãn-thiếu-dưới-ngân-sách-cứng)
8. [Ánh Xạ Với Dữ Liệu Gold & Hạ Tầng ScholarStream](#8-ánh-xạ-với-dữ-liệu-gold--hạ-tầng-scholarstream)
9. [Cấu Trúc Mã Nguồn Đề Xuất (`ml/` & `api/`)](#9-cấu-trúc-mã-nguồn-đề-xuất-ml--api)
10. [Kế Hoạch Kiểm Thử & Đánh Giá](#10-kế-hoạch-kiểm-thử--đánh-giá)
11. [Rủi Ro, Giới Hạn & Lưu Ý Thực Chiến](#11-rủi-ro-giới-hạn--lưu-ý-thực-chiến)

---

## 1. Tổng Quan Kiến Trúc VIGIL Cho Dữ Liệu Text

VIGIL tách biệt hoàn toàn **quá trình học (learning)** khỏi **quá trình triển khai (serving)**. Một chủ đề (topic / class $c$) chỉ được phép trả về dự đoán khi có một cặp `(scorer f_c, threshold \tau_c)` được chứng nhận đồng thời (jointly certified) cho phase hiện tại; ngược lại hệ thống **từ chối dự đoán (`ABSTAIN` / $\bot$)** thay vì dùng ngưỡng chưa kiểm định.

```mermaid
flowchart LR
    subgraph Input["Gold Layer (OpenAlex Works)"]
        S["Text Stream (title + abstract)<br/>Partial Labels: chỉ có nhãn lớp mới C_p"]
    end

    subgraph Encoder["Frozen Text Encoder (Thay cho Frozen ViT-B/16)"]
        E["SPECTER2 / BGE (Frozen)<br/>x -> z in R^d (L2-norm)<br/>Cache Parquet trên MinIO/S3"]
    end

    subgraph Firewall["Data Firewall (Deterministic Hash)"]
        FW{"Hash(work_id, phase, class)"}
    end

    subgraph Learning["Vùng Học (Không bao giờ Serve)"]
        W["Working Learner<br/>(WPS / L3A / RanPAC-ML)"]
        C["Frozen Candidate<br/>(Snapshot trước exam / phase)"]
    end

    subgraph PACE["PACE - Certification Lifecycle"]
        CURR["Current-Class NP Certification<br/>(Fresh Exam Data)"]
        HELD["Held Re-Certification<br/>(Previous Serving Pair)"]
        TAIL["TAIL_H - Old-Class Auditor<br/>(Uniform Anchor + Adaptive Scan<br/>dưới Hard Label Cap beta)"]
        SEL["Chọn Cặp Được Chứng Nhận<br/>(FPR Zone Gate)"]
    end

    subgraph Serving["Serving (FastAPI + MLflow)"]
        DEC{"Có Certificate hợp lệ<br/>cho phase hiện tại?"}
        SRV["SERVE: 1[f_c(z) > tau_c]"]
        ABS["ABSTAIN (⊥)<br/>Chuyển review / fallback"]
    end

    S --> E --> FW
    FW -->|"Learning Split"| W
    FW -->|"Fresh Current-Class Exam"| CURR
    FW -->|"Old-Class Exam (U_P, U_N)"| TAIL
    FW -->|"Held Exam"| HELD

    W -->|"Freeze Scorer"| C
    C --> CURR
    C --> TAIL
    CURR --> SEL
    TAIL --> SEL
    HELD --> SEL
    SEL --> DEC
    DEC -->|"Yes"| SRV
    DEC -->|"No"| ABS
    SRV -.->|"Chuyển phase mới -> suspend thành Held"| HELD
```

### Bốn vai trò (Roles) của một class predictor

| Vai trò | Định nghĩa | Quy tắc cách ly |
|---|---|---|
| **Working** | Bộ học đang cập nhật liên tục khi dữ liệu mới đến | **Không bao giờ phục vụ (serve)** trực tiếp |
| **Candidate** | Bản sao đóng băng (frozen snapshot) của `Working` gửi đi chứng nhận | Đóng băng trước khi exam mở (lớp mới) hoặc trước khi phase bắt đầu (lớp cũ) |
| **Held** | Cặp `Serving` của phase trước `(f_H, t_H)`, bị tạm treo khi bước sang phase mới | Không được serve lại cho đến khi pass **Held Re-certification** |
| **Serving** | Cặp `(f_c, \tau_c)` có chứng chỉ hợp lệ cho phase hiện tại | Nếu không có cặp hợp lệ → hệ thống trả về `ABSTAIN` ($\bot$) |

---

## 2. Thiết Kế Bài Toán & Đảm Bảo Toán Học

### 2.1. Thiết lập MLCIL trên luồng bài báo
- Dữ liệu đến theo từng **phase** $p = 1, 2, \dots$; mỗi phase giới thiệu tập chủ đề mới $\mathcal{C}_p$ và kéo dài một hoặc nhiều **round** (ví dụ: mỗi tuần hoặc mỗi batch $N$ bài báo).
- Bài báo mới trong phase $p$ chỉ có nhãn cho các chủ đề hiện tại $\mathcal{C}_p$. Nhãn của các chủ đề cũ $c \in \bigcup_{p' < p} \mathcal{C}_{p'}$ bị ẩn (missing). Để biết nhãn thật của cặp `(work_id, old_topic_id)`, hệ thống phải thực hiện **1 truy vấn (query)** tới oracle (con người gán nhãn hoặc oracle mô phỏng trong thực nghiệm).
- Quy tắc dự đoán cho mỗi lớp đã thấy $c$:
  $$d_c(x) = \begin{cases} \mathbf{1}[f_c(x) > \tau_c] & \text{nếu có certificate hợp lệ cho phase } p \\ \bot \text{ (ABSTAIN)} & \text{ngược lại} \end{cases}$$

### 2.2. Đảm bảo FPR toàn vòng đời (Lifetime FPR Validity — Eq. 1)
Mỗi lớp $c$ có ngưỡng giới hạn False Positive Rate $\alpha_c$ (ví dụ `0.10` hoặc `0.05`) và ngân sách xác suất vi phạm toàn vòng đời $\delta_c$ (ví dụ `0.05`). Đánh chỉ số tất cả các chứng chỉ được cấp trong suốt vòng đời lớp $c$ là $j = 1, 2, \dots$, ta yêu cầu:

$$\Pr\left\{\exists j : \mathrm{FPR}_j > \alpha_c\right\} \le \delta_c$$

Trong đó $\mathrm{FPR}_j$ là FPR quần thể (population FPR) của cặp được chứng nhận thứ $j$ dưới phân phối mục tiêu (pooled phase law) của phase tương ứng.

### 2.3. Ngân sách truy vấn cứng (Hard Label Cap — Eq. 2)
Gọi $N_{p,t}$ là số bài báo quan sát được trong phase $p$ tính đến thời điểm $t$, và $Q_{c,p,t}$ là số truy vấn nhãn cho lớp cũ $c$ trong cùng giai đoạn. Với tỷ lệ truy vấn tối đa $\beta$ (mặc định $\beta = 0.10$ hoặc $0.05$):

$$Q_{c,p,t} \le \lfloor \beta N_{p,t} \rfloor \quad \text{tại mọi thời điểm } t$$

- Giới hạn $\beta$ áp dụng **độc lập cho từng lớp cũ $c$**.
- Mỗi cặp `(work_id, c)` chỉ bị truy vấn **tối đa 1 lần**; nhãn sau khi truy vấn được cache và tái sử dụng miễn phí ở các slot/milestone sau.
- Truy vấn 1 bài báo cho $m$ lớp cũ tiêu tốn $m$ queries (1 query/lớp).

### 2.4. Phân tầng (Stratification) cho kiểm toán lớp cũ
Trong phase $p$, luồng bài báo được chia thành 2 tầng (strata) dựa hoàn toàn trên nhãn lớp hiện tại $\mathcal{C}_p$ (đã biết sẵn):
- **$U_P$**: tập các bài báo có **ít nhất một nhãn dương** thuộc $\mathcal{C}_p$.
- **$U_N$**: tập các bài báo **không có nhãn dương nào** thuộc $\mathcal{C}_p$.

Khi cả hai tầng đều được chứng nhận với ngưỡng $\tau_P$ và $\tau_N$, ngưỡng cuối cùng $\tau = \max(\tau_P, \tau_N)$ đảm bảo kiểm soát FPR gộp (pooled FPR) với **mọi tỷ lệ pha trộn** giữa $U_P$ và $U_N$ (theo Assumption 1 & Proposition 2).

### 2.5. Giả định cốt lõi (Assumption 1)
Để các định lý (Theorem 1, Theorem 2, Proposition 1–2) có hiệu lực finite-sample:
1. **Lớp cũ**: Có điều kiện trên lịch sử phase trước, scorer lớp cũ đã đóng băng, thiết kế phân tầng cố định trước, và nhãn thật: điểm số (scores) của các mẫu âm (true negatives) là các mẫu độc lập cùng phân phối (i.i.d.) từ phân phối điểm âm mục tiêu trong từng tầng.
2. **Lớp hiện tại**: Candidate độc lập với tập kiểm định tươi (fresh exam items) của nó; điểm số các mẫu âm tươi là i.i.d. từ phân phối âm mục tiêu (gộp hoặc theo từng tầng). Để có Recall lower bound, điểm mẫu dương tươi cũng phải i.i.d. và độc lập với mẫu âm tươi.
3. **Anchor hash**: Hàm băm chọn mẫu neo độc lập hoàn toàn với điểm số và nhãn.
4. **Lưu ý quan trọng**: Cách ly dữ liệu (Data Firewall) là điều kiện cần nhưng **không tự đảm bảo** phân phối kiểm định trùng khớp phân phối triển khai nếu có concept/covariate shift trong nội bộ một phase.

---

## 3. Chuyển Đổi Image Encoder → Frozen Text Encoder

Trong bài báo VIGIL, phần chứng nhận (PACE & TAIL$_H$) là **model-agnostic**: nó chỉ nhận đầu vào là điểm vô hướng $f_c(x) \in \mathbb{R}$ từ một scorer đã đóng băng. Do đó, việc thay thế **Frozen ViT-B/16** bằng **Frozen Text Encoder** không làm thay đổi bất kỳ định lý nào của VIGIL — miễn là tuân thủ chặt chẽ tính **đóng băng (frozen)** và **tính tất định (determinism)**.

### 3.1. Bảng ánh xạ thiết kế (Image → Text)

| Thành phần | Trong bài báo VIGIL (Image) | Hiện thực cho ScholarStream (Text) |
|---|---|---|
| **Input thô $x$** | Ảnh RGB (VOC / COCO) | Bài báo học thuật (`title`, `abstract`) từ `dim_works` |
| **Backbone** | Frozen `ViT-B/16` (ImageNet-21k → 1k) | Frozen **SPECTER2** (`allenai/specter2_base` + adapter `allenai/specter2` `classification`) |
| **Chiều vector $d$** | $d = 768$ | $d = 768$ (giữ nguyên độ phức tạp tính toán của WPS / L3A / RanPAC-ML) |
| **Tiền xử lý** | Resize / CenterCrop / Normalize | Ghép `title + [SEP] + abstract`, làm sạch whitespace, truncate `max_length=512` |
| **Pooling & Norm** | CLS token | CLS token (chuẩn SPECTER2) hoặc Mean pooling (nếu dùng BGE/E5) + **L2 normalization** |
| **Lưu trữ đặc trưng** | Precomputed feature vectors | Feature store Parquet phân vùng theo `publication_date` + `encoder_version` trên MinIO/S3 |
| **Chi phí phần cứng** | GPU tính 1 lần | GPU chỉ dùng cho backfill lịch sử; embedding hằng ngày & train VIGIL chạy **CPU** |

> **Bằng chứng từ chính bài báo (Table 5)**: VIGIL đã được kiểm chứng trên dữ liệu văn bản **RCV1** (102 lớp, 300,000 tài liệu) với L3A và RanPAC-ML — đạt Exposure $\le 0.001$ và giữ lại **94%** recall của full-label NP trong khi chỉ truy vấn ~7–8% nhãn lớp cũ.

### 3.2. Lựa chọn Text Encoder & So sánh

| Encoder | Kích thước | Chiều $d$ | Ưu điểm cho ScholarStream | Nhược điểm |
|---|---|---|---|---|
| **`allenai/specter2_base` + `classification` adapter** *(Khuyến nghị mặc định)* | ~110M | 768 | Được huấn luyện chuyên biệt trên cặp `(title, abstract)` của bài báo khoa học + đồ thị trích dẫn; tối ưu cho phân loại topic học thuật; khớp `README.md` | Giới hạn 512 tokens; cần `adapters` (hoặc dùng `specter2_base` thuần với `transformers`) |
| **`BAAI/bge-base-en-v1.5`** | ~109M | 768 | Nhanh, chất lượng phân tách tuyến tính (linear separability) rất cao cho prototype/ridge classifier, không cần thư viện `adapters` | Tổng quát, ít chuyên sâu thuật ngữ CS hơn SPECTER2 |
| **`allenai/scibert_scivocab_uncased`** | ~110M | 768 | Từ vựng khoa học (`scivocab`), nhẹ | Representation chưa được contrastive-tuned như SPECTER2 |
| **TF-IDF + TruncatedSVD** *(Baseline nhẹ / CI test)* | Không cần GPU | 256–512 | Cực nhanh, chạy unit test / debug pipeline không cần tải weights | Chất lượng ngữ nghĩa thấp hơn; lưu ý: phải fit vectorizer cố định trước phase 1 để không rò rỉ dữ liệu |

### 3.3. Quy tắc tiền xử lý văn bản (Text Formatting & Edge Cases)

Dựa trên schema thực tế của [`dbt/models/gold/dim_works.sql`](../dbt/models/gold/dim_works.sql):
- Cột văn bản: `title`, `abstract`, `has_abstract`, `language`, `work_type`, `is_retracted`.

1. **Định dạng đầu vào cho SPECTER2**:
   ```python
   def format_work_text(title: str | None, abstract: str | None, sep_token: str) -> str:
       t = (title or "").strip()
       a = (abstract or "").strip()
       if t and a:
           return f"{t}{sep_token}{a}"
       return t or a
   ```
2. **Xử lý bài báo thiếu abstract (`has_abstract = False`)**:
   - **Tùy chọn A (Khuyến nghị cho giai đoạn đầu)**: Lọc `has_abstract = True` và `is_retracted = False` và `language = 'en'` ngay trước khi đưa vào luồng ML. Điều này giữ phân phối embedding đồng nhất và giảm nhiễu đáng kể cho Assumption 1.
   - **Tùy chọn B (Phục vụ toàn bộ bài báo)**: Cho phép `title`-only nhưng thêm một cột flag `has_abstract` trong metadata để theo dõi drift / phân tích subgroup exposure (vì bài không có abstract thường có phân phối điểm khác biệt).
3. **Chuẩn hóa vector (L2 Normalization)**:
   - Sau khi lấy embedding $z \in \mathbb{R}^{768}$, luôn chuẩn hóa:
     $$\hat{z} = \frac{z}{\max(\|z\|_2, 10^{-12})}$$
   - Việc chuẩn hóa L2 giúp các bộ học tuyến tính / prototype (WPS, L3A, RanPAC-ML) ổn định số học, tránh hiện tượng văn bản dài/ngắn gây lệch chuẩn vector.
4. **Tính bất biến của Encoder (Strict Freezing)**:
   - **Tuyệt đối không fine-tune encoder** giữa các phase. Nếu đổi phiên bản encoder (ví dụ từ `specter2_v1` sang `bge_v1.5`), phải coi đó là một hệ thống mới (reset chứng chỉ hoặc chứng nhận lại toàn bộ từ đầu) để không vi phạm Assumption 1.
   - Lưu `encoder_id` và `text_schema_version` vào mọi file Parquet embedding và vào metadata của mọi Certificate trong MLflow.

### 3.4. Schema Feature Store cho Embeddings

Lưu tại `s3://ml-features/embeddings/encoder=<encoder_id>/publication_date=YYYY-MM-DD/part-0.parquet`:

| Cột | Kiểu dữ liệu | Mô tả |
|---|---|---|
| `work_id` | `string` | Khóa chính từ `dim_works` |
| `publication_date` | `date` | Ngày xuất bản (partition key) |
| `has_abstract` | `bool` | Cờ có abstract hay không |
| `token_count` | `int32` | Số token thực tế trước khi truncate |
| `embedding` | `fixed_size_list<float32>[768]` | Vector đã L2-normalize |
| `encoder_version` | `string` | Định danh bất biến của model + tokenizer |

---

## 4. Data Firewall & Cách Ly Dữ Liệu (Roles & Isolation)

Data Firewall là thành phần bắt buộc để đảm bảo tính độc lập thống kê trong Assumption 1. Mọi lỗi rò rỉ dữ liệu (data leakage) giữa tập huấn luyện và tập kiểm định sẽ làm vô hiệu hóa đảm bảo FPR.

### 4.1. Định tuyến bằng hàm băm tất định (Deterministic Hashing)
Sử dụng hàm băm mật mã ổn định (ví dụ `BLAKE2b` hoặc `SHA-256`) chuyển về số thực $u \in [0, 1)$:

```python
import hashlib

def deterministic_unit_hash(salt: str, *parts: str) -> float:
    h = hashlib.blake2b(digest_size=8)
    h.update(salt.encode("utf-8"))
    for p in parts:
        h.update(b"\x1f")
        h.update(p.encode("utf-8"))
    val = int.from_bytes(h.digest(), "big")
    return val / (1 << 64)
```

Dùng các **salt độc lập** cho từng mục đích:
1. **Current-class exam routing** (`salt="curr_exam_v1"`, key=`(work_id, phase_id)`):
   - Tách một tỷ lệ cố định (hoặc giữ toàn bộ fresh stream chưa đưa vào `Working` cho đến khi exam đóng) vào vùng kiểm định lớp hiện tại.
   - Các lần kiểm định (attempt $k = 1, 2, \dots$) của cùng một lớp hiện tại $c$ phải dùng các tập mẫu **rời nhau (disjoint)**.
   - Chỉ sau khi exam đóng (closed), các mẫu đó mới được giải phóng để đưa vào huấn luyện `Working` (cho các lần sau).
2. **TAIL$_H$ uniform anchor** (`salt="tailh_anchor_v1"`, key=`(work_id, phase_id, class_id, stratum)`):
   - Chọn mẫu neo $A \subset U$ với xác suất $b = \min(0.10, \beta / 2)$, độc lập hoàn toàn với điểm số $f_c(x)$ và nhãn.
3. **Held recertification uniform sample** (`salt="held_recheck_v1"`, key=`(work_id, phase_id, class_id, stratum)`):
   - Chọn mẫu ngẫu nhiên độc lập từ phần không kích hoạt (non-firing items) của `Held`.

### 4.2. Quy tắc cách ly bắt buộc
- **Lớp hiện tại ($c \in \mathcal{C}_p$)**: Candidate $f_c$ phải được đóng băng **trước khi** xem bất kỳ điểm số nào của tập exam tươi; điều kiện mở exam chỉ được phép nhìn **số lượng nhãn** (`n_neg`, `n_pos`), tuyệt đối không nhìn điểm số.
- **Lớp cũ ($c \notin \mathcal{C}_p$)**: Candidate $f_c$ được đóng băng **trước khi phase $p$ bắt đầu**. Các nhãn lớp cũ thu được qua truy vấn (anchor hoặc adaptive scan) **không bao giờ** được dùng để huấn luyện Candidate đó (chỉ có thể dùng cho `Working` ở phase tiếp theo nếu muốn).
- **Serving**: Dự đoán ở round $r$ chỉ được sử dụng các cặp đã được chứng nhận **trước round $r$**.

---

## 5. Tầng Học Tăng Dần Trên Text Embeddings (Frozen-Feature Learners)

Vì text encoder đã đóng băng ($z \in \mathbb{R}^{768}$), bộ phân loại đa nhãn (multi-label learner) chỉ cần hoạt động trên không gian vector $d = 768$. Điều này giúp huấn luyện **rất nhanh trên CPU** và loại bỏ hoàn toàn vấn đề catastrophic forgetting ở backbone.

Bài báo đánh giá 4 bộ học trên frozen features; dưới đây là 3 lựa chọn phù hợp nhất để hiện thực trong ScholarStream:

### 5.1. L3A (Label-Augmented Analytic Adaptation) — *Khuyến nghị bắt đầu trước (đơn giản, cực nhanh, mạnh trên text RCV1)*
- **Ý tưởng**: Sử dụng hồi quy tuyến tính có điều chuẩn Ridge (analytic closed-form solution) trên đặc trưng mở rộng (hoặc trực tiếp $z \in \mathbb{R}^d$), cập nhật tăng dần qua ma trận hiệp phương sai $G = \sum z z^\top + \lambda I$ và ma trận tương quan $C = \sum z y^\top$ mà **không cần lưu dữ liệu thô** (replay-free).
- **Xử lý nhãn thiếu lớp cũ**: Khi phase mới đến, với các lớp cũ chưa có nhãn, dùng mô hình đã đóng băng của phase trước để sinh **pseudo-labels** (soft probabilities hoặc thresholded) điền vào cột nhãn cũ trong $y$, rồi cập nhật giải tích:
  $$W = (G + \lambda I)^{-1} C$$
- **Ưu điểm**: Cập nhật 1 lần/phase bằng đại số tuyến tính thuần (NumPy/SciPy), không cần SGD/GPU, đạt kết quả xuất sắc trên RCV1 text trong Table 5 của bài báo.

### 5.2. RanPAC-ML (Random Projections + Analytic Classification)
- **Ý tưởng**: Chiếu vector text $z \in \mathbb{R}^{768}$ lên không gian chiều cao hơn $M$ (ví dụ $M = 2048$ hoặc $4096$) bằng ma trận ngẫu nhiên cố định $P \in \mathbb{R}^{d \times M}$ (Gaussian chuẩn hóa) qua phi tuyến ReLU:
  $$h(z) = \mathrm{ReLU}(z P)$$
- Sau đó áp dụng hồi quy Ridge tăng dần trên $h(z)$ (tương tự L3A với ma trận Gram $G \in \mathbb{R}^{M \times M}$ và $C \in \mathbb{R}^{M \times K}$).
- **Ưu điểm**: Tách tuyến tính tốt hơn nhiều so với đặc trưng gốc 768 chiều, hoàn toàn closed-form, không quên kiến thức cũ ở tầng chiếu ngẫu nhiên.

### 5.3. WPS (Whitened Prototype Stacking) — *Bộ học mặc định trong bài báo*
- Kết hợp 3 thành phần:
  1. **Whitened Class Prototypes (FeCAM)**: Tính tâm lớp (positive/negative prototypes) và làm trắng bằng ma trận hiệp phương sai co cụm (shrunk covariance matrix $\Sigma_{\text{reg}}^{-1/2}$) để tính khoảng cách Mahalanobis / cosine trên không gian làm trắng.
  2. **PU-calibrated scoring (Elkan & Noto)**: Xử lý bài toán chỉ có nhãn dương và chưa gán nhãn.
  3. **RanPAC-style stacking**: Kết hợp điểm prototype với đầu ra bộ phân loại tuyến tính trên chiếu ngẫu nhiên.
- **Ưu điểm**: Hỗ trợ cập nhật **trong nội bộ phase (within-phase updates)** nên có thể gửi nhiều `Candidate` trong cùng một phase để cải thiện recall sớm.

> **Lộ trình triển khai khuyến nghị**: Bắt đầu bằng **RanPAC-ML** (hoặc **L3A**) làm baseline chuẩn vì dễ hiện thực chính xác trong ~100 dòng NumPy/PyTorch và đã chứng minh giữ 94% recall trên RCV1 text; sau đó nâng cấp lên **WPS** nếu cần cập nhật `Working` theo từng round trong phase.

---

## 6. PACE: Engine Chứng Nhận Theo Vòng Đời

PACE điều phối toàn bộ ngân sách lỗi $\delta_c$, quyết định khi nào mở kiểm định lớp mới, khi nào tái chứng nhận `Held`, khi nào gọi `TAIL_H` cho lớp cũ, và chọn cặp cuối cùng đưa vào `Serving`.

### 6.1. Thống kê thứ tự Neyman–Pearson (NP Order Statistic — Eq. 3)
Cho $n$ điểm số của các mẫu âm i.i.d. (đã sắp xếp giảm dần: $s_{(1)} \ge s_{(2)} \ge \dots \ge s_{(n)}$), giới hạn FPR $\alpha \in (0, 1)$, và mức lỗi $\varepsilon \in (0, 1)$:

$$r_\varepsilon(n) = \max\left\{ r \in \{1, \dots, n\} : \Pr\left(\mathrm{Bin}(n, \alpha) \le r - 1\right) \le \varepsilon \right\}$$

- Nếu tập khả thi rỗng (xảy ra khi $(1 - \alpha)^n > \varepsilon$), trả về $\tau = +\infty$ (không cấp chứng chỉ).
- Ngược lại, trả về ngưỡng $\tau = s_{(r_\varepsilon(n))}$ (điểm số lớn thứ $r_\varepsilon(n)$ trong $n$ mẫu âm).
- **Yêu cầu cỡ mẫu tối thiểu (Corollary 1a)**:
  $$n_{\min}(\alpha, \varepsilon) = \left\lceil \frac{\log(1/\varepsilon)}{-\log(1 - \alpha)} \right\rceil$$
  Ví dụ: với $\alpha = 0.05$ và $\varepsilon = 10^{-3}$, cần ít nhất $n_{\min} \approx 135$ mẫu âm; với $\varepsilon = 10^{-4}$, cần $n_{\min} \approx 180$ mẫu âm.

```python
from scipy.stats import binom
import numpy as np

def np_rank(n: int, alpha: float, eps: float) -> int | None:
    """Trả về r_eps(n) in {1..n}, hoặc None nếu không khả thi."""
    if n <= 0 or (1.0 - alpha) ** n > eps:
        return None
    # Tìm r lớn nhất sao cho CDF Bin(n, alpha) tại r - 1 <= eps
    # Dùng tìm kiếm nhị phân cho nhanh và chính xác số học
    lo, hi, best = 1, n, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if binom.cdf(mid - 1, n, alpha) <= eps:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best

def np_threshold(neg_scores: np.ndarray, alpha: float, eps: float) -> float:
    r = np_rank(len(neg_scores), alpha, eps)
    if r is None:
        return float("inf")
    sorted_desc = np.sort(neg_scores)[::-1]
    return float(sorted_desc[r - 1])
```

### 6.2. Chứng nhận lớp hiện tại (Current-Class Certification)
Khi lớp $c \in \mathcal{C}_p$ đang ở phase giới thiệu:
- **Quy tắc mở kiểm định (chỉ dùng số đếm nhãn)**:
  - **Chế độ gộp (Pooled)**: mở khi có ít nhất `300` mẫu âm tươi và `15` mẫu dương tươi (hoặc tại thời điểm đóng phase nếu còn đủ mẫu khả thi).
  - **Chế độ phân tầng (Stratified — Proposition 2, khuyến nghị cho ScholarStream)**: chia mẫu âm tươi theo việc bài báo có chứa một lớp hiện tại khác hay không; mở khi mỗi tầng đạt tối thiểu $n_{\min}(\alpha, \eta_k/4)$ mẫu âm và tổng cộng có ít nhất `15` mẫu dương tươi. Ngưỡng cuối cùng là $\tau = \max(\tau_P, \tau_N)$.
- **Phân bổ lỗi theo lần thử $k = 1, 2, \dots$**:
  $$\eta_k = \frac{\delta_c}{k(k + 1)}$$
  - Dùng $\varepsilon = \eta_k / 2$ cho chứng nhận FPR gộp (hoặc $\eta_k / 4$ cho mỗi tầng nếu phân tầng).
  - Dùng $\eta_k / 2$ trên tập mẫu dương tươi độc lập để tính **cận dưới Recall (Clopper–Pearson one-sided lower bound)** (Proposition 1):
    $$\underline{R} = \mathrm{Beta}^{-1}\left(\frac{\eta_k}{2};\; k^+, \; n^+ - k^+ + 1\right)$$
    (với $k^+$ là số mẫu dương tươi có điểm $> \tau$; nếu $k^+ = 0$ thì $\underline{R} = 0$).

### 6.3. Phân bổ ngân sách toàn vòng đời (Lifetime Error Spending — Eq. 4)
Sau $K$ lần thử ở phase giới thiệu, tổng ngân sách đã dùng cho lớp hiện tại là $\sum_{k=1}^K \frac{\delta_c}{k(k+1)} = \delta_c \left(1 - \frac{1}{K+1}\right)$, nên phần còn lại $\frac{\delta_c}{K+1}$ được dành trọn cho tất cả các phase tương lai.

Ở tuổi lớp $q = p - p_0(c) \ge 1$ (số phase kể từ khi lớp $c$ xuất hiện) và slot $j$ trong phase $p$:

$$\eta_{q,j} = \frac{\delta_c / (K + 1)}{q(q + 1)} \cdot w_p(j), \qquad \sum_j w_p(j) \le 1$$

Có 2 quy tắc trọng số $w_p(j)$ (phải ấn định trước khi phase $p$ bắt đầu):
1. **Registered rule** (khi biết trước kích thước phase có $J_p$ mốc milestone + 1 mốc đóng phase):
   $$w_p(j) = \frac{1}{J_p + 1}$$
2. **Open rule** *(khuyến nghị cho luồng dữ liệu liên tục của ScholarStream khi chưa biết trước tổng số bài báo trong phase)*:
   - Mốc đóng phase (closing slot): $w_p(\text{close}) = \frac{1}{2}$
   - Các mốc milestone $j = 0, 1, 2, \dots$:
     $$w_p(j) = \frac{1}{2(j + 1)(j + 2)}$$
   Tổng trọng số: $\frac{1}{2} + \frac{1}{2}\sum_{j=0}^{\infty} \frac{1}{(j+1)(j+2)} = \frac{1}{2} + \frac{1}{2} = 1$.

Các slot bị bỏ qua (skipped) vẫn giữ nguyên phần phân bổ không sử dụng — đảm bảo union bound hợp lệ mà không cần độc lập giữa các lần kiểm định (Theorem 2).

### 6.4. Tái chứng nhận Held (Held Re-Certification)
Khi bước vào phase mới $p$, cặp `Serving` cũ trở thành `Held` $(f_H, t_H)$ và bị tạm dừng serve:
- Nếu tồn tại `Held` tại đầu phase, mỗi slot chia đôi ngân sách: $\eta_H = \eta_C = \eta_{q,j} / 2$. Nếu không có `Held`, $\eta_C = \eta_{q,j}$.
- Quy trình kiểm định `Held` trong từng tầng $s \in \{P, N\}$ (mỗi tầng dùng lỗi $\eta_H / 2$):
  1. **Truy vấn toàn bộ tập kích hoạt (firing set)**: $F_s = \{x \in U_s : f_H(x) > t_H\}$. Đếm số mẫu âm bị báo động giả $v_s = |\{x \in F_s : y_c(x) = 0\}|$.
  2. **Lấy mẫu neo độc lập trên phần không kích hoạt** $U_s \setminus F_s$ bằng hash độc lập để tính cận trên siêu bội (hypergeometric upper bound) cho số mẫu dương ẩn $\overline{M}_{\text{rest}}$, từ đó suy ra cận dưới số mẫu âm $L_s^-$ trong tầng $s$ (bao gồm cả $v_s$).
  3. Tính cận trên Clopper–Pearson (one-sided) cho FPR của `Held` với số lỗi $v_s$ trên cỡ mẫu âm $L_s^-$ (cộng dồn lỗi giữa bước bound mẫu âm và bước Clopper–Pearson sao cho tổng $\le \eta_H / 2$).
  4. `Held` chỉ vượt qua nếu cận trên FPR $\le \alpha_c$ ở **cả hai tầng** $U_P$ và $U_N$.
  5. Nếu ngân sách cứng $\lfloor \beta N_{p,t} \rfloor$ không đủ để truy vấn hết tập $F_s$ hoặc mẫu neo bắt buộc → `Held` không được chứng nhận ở slot này.

### 6.5. Cổng vùng FPR (Optional FPR Zone Gate)
Thay vì chỉ dùng 1 ngưỡng cứng $\alpha$, có thể cấu hình thêm ngưỡng ưu tiên chặt hơn $\alpha_0 < \alpha$ (ví dụ $\alpha_0 = 0.05, \alpha = 0.10$):
- Tính đồng thời $\tau_0$ (tại $\alpha_0$, đặt $= +\infty$ nếu bất khả thi) và $\tau_\alpha$ (tại $\alpha$), luôn có $\tau_0 \ge \tau_\alpha$.
- Mặc định chọn $\tau_0$; chỉ chuyển sang $\tau_\alpha$ khi ước lượng mức tăng recall $\Delta R$ và mức tăng FPR $\Delta F$ thỏa mãn:
  $$\Delta R > 5\,\Delta F \quad \text{và} \quad \Delta R \ge 0.02$$
- Vì mọi lựa chọn đều thỏa $\tau \ge \tau_\alpha$, cổng vùng **không tiêu tốn thêm ngân sách lỗi $\delta_c$** cho đảm bảo tại $\alpha$.

---

## 7. TAIL$_H$: Kiểm Toán Lớp Cũ Với Nhãn Thiếu Dưới Ngân Sách Cứng

`TAIL_H` được PACE gọi để chứng nhận `Candidate` của lớp cũ $c$ tại các mốc milestone đặt trước:
$$\min(|U_P|, |U_N|) \ge 150 \cdot 2^j \quad (j = 0, 1, 2, \dots)$$
và tại thời điểm đóng phase.

### 7.1. Phân bổ mức lỗi $\varepsilon$
Với ngân sách slot $\eta_C$ dành cho Candidate, `TAIL_H` đặt:
$$\varepsilon = \frac{\eta_C}{6}$$
gồm **3 sự kiện lỗi cho mỗi tầng** $\times$ **2 tầng** ($U_P, U_N$):
1. Sự kiện cận trên siêu bội $\overline{M} < n^+$ (xác suất $\le \varepsilon$).
2. Sự kiện ngưỡng neo $\tau_{\text{uni}}$ có $\mathrm{FPR} > \alpha$ (xác suất $\le \varepsilon$).
3. Sự kiện ngưỡng quét $\tau_{\text{scan}}$ có $\mathrm{FPR} > \alpha$ (xác suất $\le \varepsilon$).

### 7.2. Cận trên siêu bội (Hypergeometric Upper Bound)
Trong một tầng $U$ kích thước $n$, chọn tập neo $A \subset U$ bằng hàm băm độc lập với tỷ lệ $b = \min(0.10, \beta / 2)$. Gọi $m_A = |A|$ và $k_A = \sum_{x \in A} y_c(x)$ là số mẫu dương quan sát được trong $A$.

Cận trên tin cậy $(1 - \varepsilon)$ cho tổng số mẫu dương thật $n^+$ trong $U$ là:
$$\overline{M} = \max\left\{ M \in \{k_A, \dots, n - (m_A - k_A)\} : \Pr\left(\mathrm{HyperGeom}(n, M, m_A) \le k_A\right) > \varepsilon \right\}$$

Từ đó:
- Cận dưới số mẫu âm trong $U$: $L = n - \overline{M}$.
- Thứ hạng an toàn cố định (fixed safe rank): $\rho = r_\varepsilon(L)$.

```python
from scipy.stats import hypergeom

def hypergeom_upper_bound(n: int, m_anchor: int, k_pos: int, eps: float) -> int:
    """Tìm M lớn nhất sao cho P(HyperGeom(N=n, K=M, n=m_anchor) <= k_pos) > eps."""
    lo = k_pos
    hi = n - (m_anchor - k_pos)
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        # scipy.stats.hypergeom.cdf(k, M=population, n=successes_in_pop, N=draws)
        if hypergeom.cdf(k_pos, n, mid, m_anchor) > eps:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
```

### 7.3. Quét thích ứng (Adaptive Scan) & Kết hợp ngưỡng (Eq. 5–6)
Gọi $\mathcal{K} \subset U$ là tập các mẫu **đã được xác minh là dương** (verified positives) từ anchor và quá trình scan.

1. **Khởi tạo**:
   - Kiểm tra ngân sách cứng cho toàn bộ batch anchor của cả $U_P$ và $U_N$ trước khi bộc lộ bất kỳ nhãn nào. Nếu vượt cap $\lfloor \beta N_{p,t} \rfloor$ → **từ chối cấp chứng chỉ** cho Candidate ở slot này.
   - Tính $\overline{M}_s$, $L_s = n_s - \overline{M}_s$, $\rho_s = r_\varepsilon(L_s)$ cho cả $s \in \{P, N\}$.
   - Tính ngưỡng nhánh neo $\tau_{\text{uni}, s}$ bằng NP order statistic trên các mẫu âm trong anchor $A_s$ với lỗi $\varepsilon$.
2. **Định nghĩa ngưỡng quét**:
   $$\tau_{\text{scan}, s} = \text{điểm số lớn thứ } \rho_s \text{ trong } U_s \setminus \mathcal{K}_s$$
   (nếu $\rho_s$ không xác định hoặc $|U_s \setminus \mathcal{K}_s| < \rho_s$, đặt $\tau_{\text{scan}, s} = +\infty$).
3. **Vòng lặp quét thích ứng (Adaptive Scan Loop)**:
   - Xác định tầng nút cổ chai (bottleneck stratum) $s^* = \arg\max_{s \in \{P, N\}} \min(\tau_{\text{uni}, s}, \tau_{\text{scan}, s})$.
   - Trong tầng $s^*$, duyệt các phần tử chưa truy vấn theo thứ tự **điểm số giảm dần**, cho đến và bao gồm vị trí của phần tử thứ $\rho_{s^*}$ ngoài $\mathcal{K}_{s^*}$ (biên quét). Nếu biên quét không xác định → dừng, không truy vấn thêm.
   - Trước mỗi batch truy vấn, oracle kiểm tra ngân sách cứng:
     $$Q_{c,p,t} + |\text{new queries}| \le \lfloor \beta N_{p,t} \rfloor$$
     Nếu không đủ ngân sách → dừng an toàn (stopping tại bất kỳ điểm nào sau khi đã có đủ 2 anchor đều giữ nguyên tính hợp lệ theo **Theorem 1**).
   - Với mỗi nhãn trả về:
     - Nếu là **dương** ($y = 1$): thêm vào $\mathcal{K}_{s^*}$ → loại khỏi $U_{s^*} \setminus \mathcal{K}_{s^*}$ → đẩy biên thứ hạng $\rho_{s^*}$ xuống sâu hơn, giúp **giảm ngưỡng $\tau_{\text{scan}, s^*}$** và tăng recall mà không bao giờ loại bỏ mẫu âm thật.
     - Nếu là **âm** ($y = 0$): giữ nguyên trong $U_{s^*} \setminus \mathcal{K}_{s^*}$, thứ hạng không đổi.
4. **Ngưỡng cuối cùng**:
   $$\tau_s = \min(\tau_{\text{uni}, s}, \tau_{\text{scan}, s}), \qquad \tau = \max(\tau_P, \tau_N)$$

---

## 8. Ánh Xạ Với Dữ Liệu Gold & Hạ Tầng ScholarStream

### 8.1. Nguồn dữ liệu từ tầng Gold
Đọc trực tiếp từ bucket `gold` trên MinIO/S3 (đã qua Polars quality gate `_QUALITY_OK` và dbt tests):
- `dim_works`: `work_id`, `title`, `abstract`, `has_abstract`, `publication_date`, `work_type`, `language`, `is_retracted`.
- `fact_work_topics`: `work_id`, `topic_id`, `rank`, `score`, `is_primary`.
- `dim_topics`: `topic_id`, `topic_name`, `subfield_id`, `field_id`.
- `dim_topic_history`: lịch sử phân cấp SCD Type 2 của topic (phát hiện topic bị OpenAlex chuyển ra khỏi Computer Science).

### 8.2. Thiết kế Phase & Round trên ScholarStream
1. **Chọn tập chủ đề mục tiêu**: Chọn Top-$C$ topics thuộc Computer Science (ví dụ $C = 50$ hoặc $100$ topics có lượng bài ổn định), chia thành $P$ phase:
   - Ví dụ **B20-C10** (Phase 1: 20 topics gốc; các phase sau mỗi phase thêm 10 topics mới) hoặc **B40-C10**.
2. **Đảm bảo kích thước phase đủ lớn để tránh abstention quá mức**:
   - Theo **Corollary 1(a)** và thực nghiệm trên VOC vs COCO/RCV1 trong bài báo: nếu một phase chỉ có ~1,500 mẫu (như VOC), tỷ lệ abstention sẽ cao (chỉ serve ~37% class-rounds).
   - Với ScholarStream, mỗi phase nên chứa tối thiểu **5,000–15,000 bài báo** (hoặc gom theo chu kỳ 2–4 tuần/phase tùy lưu lượng OpenAlex CS) để cả $U_P$ và $U_N$ nhanh chóng vượt mốc `150 * 2^j` và đạt tối thiểu `160–300` mẫu âm ở mức $\alpha = 0.05$.
3. **Xử lý topic bị OpenAlex chuyển khỏi CS (`dim_topic_history`)**:
   - Như ghi nhận trong `README.md`, OpenAlex có thể chuyển một topic (ví dụ T10682) sang ngành khác làm bài báo của topic đó biến mất khỏi luồng mới.
   - Cơ chế VIGIL xử lý tình huống này rất tự nhiên: khi topic đó không còn xuất hiện mẫu dương hoặc bị shift phân phối, `Held` có thể bị giữ hoặc `ABSTAIN` thay vì phục vụ ngưỡng lỗi thời; đồng thời cần đánh dấu trạng thái `DEPRECATED_OUT_OF_SCOPE` trong registry nếu `dim_topic_history` ghi nhận `field_id != 17`.
4. **Oracle nhãn lớp cũ (Simulation vs Production)**:
   - **Chế độ đánh giá / mô phỏng (Offline Benchmark)**: Ẩn nhãn lớp cũ trong `fact_work_topics` khỏi pipeline học và kiểm định; khi `TAIL_H` hoặc `Held` gọi `oracle.query(work_id, topic_id)`, oracle đọc nhãn thật từ `fact_work_topics` (có kiểm tra hard cap $\lfloor \beta N_{p,t} \rfloor$ và log toàn bộ truy vấn).
   - **Chế độ vận hành thật (Production HITL)**: Khi một bài báo mới chỉ có nhãn cho nhóm topic mới, các yêu cầu truy vấn của `TAIL_H` được đẩy vào hàng đợi gán nhãn (Labeling Queue trong Postgres), chờ chuyên gia hoặc LLM-judge đã kiểm định trả nhãn rồi mới đóng slot chứng nhận.

### 8.3. Tích hợp với Airflow, MLflow & FastAPI
- **Airflow DAGs**:
  1. `ml_embed_daily`: Chạy sau `silver_to_gold`, chỉ embed các `work_id` mới chưa có trong feature store Parquet (idempotent).
  2. `ml_vigil_round`: Chạy theo lịch round (ví dụ hàng tuần), định tuyến dữ liệu qua Data Firewall, cập nhật `Working`, kiểm tra điều kiện mở exam / milestone, chạy PACE & TAIL$_H$, và đăng ký chứng chỉ mới lên MLflow.
- **MLflow Tracking & Registry**:
  - Mỗi certificate được lưu như một artifact JSON + model weights (hoặc vector trọng số $w_c$ của lớp $c$), gồm các trường:
    `certificate_id`, `topic_id`, `phase_id`, `slot_id`, `role` (`CANDIDATE`/`HELD`), `encoder_version`, `learner_type`, `threshold_tau`, `alpha`, `alpha_0`, `delta_spent`, `recall_lower_bound`, `queries_used`, `created_at`.
- **FastAPI Serving (`api/`)**:
  - Endpoint `POST /predict`: nhận `{"title": "...", "abstract": "..."}`.
  - Encode bằng cùng **Frozen Text Encoder** → tính điểm $f_c(\hat{z})$ cho mọi topic đã biết.
  - Trả về cấu trúc rõ ràng phân biệt 3 trạng thái:
    ```json
    {
      "encoder_version": "allenai/specter2_base+classification@v1",
      "phase_id": 3,
      "predicted_topics": [
        {"topic_id": "T10123", "score": 0.87, "threshold": 0.74, "fpr_limit": 0.10, "certificate_id": "cert_..."}
      ],
      "abstained_topics": ["T10456", "T10789"],
      "metadata": {"served_ratio": 0.92}
    }
    ```

---

## 9. Cấu Trúc Mã Nguồn Đề Xuất (`ml/` & `api/`)

```text
ml/
├── config.py                    # VIGILConfig (alpha, alpha_0, delta, beta, spending_rule, encoder_id)
├── embeddings/
│   ├── __init__.py
│   ├── text_encoder.py          # FrozenTextEncoder (SPECTER2 / BGE / SciBERT + L2 norm)
│   ├── formatter.py             # Ghép title + abstract, xử lý missing abstract, filter
│   └── store.py                 # Đọc/ghi Parquet embeddings trên MinIO/S3 (idempotent theo ngày)
├── firewall/
│   ├── __init__.py
│   ├── hashing.py               # Deterministic BLAKE2b unit hash với salt độc lập
│   ├── stream.py                # Chia phase/round từ Gold, tách Learning vs Exam, phân tầng U_P/U_N
│   └── oracle.py                # CappedLabelOracle: cache (work_id, topic_id) + hard cap floor(beta * N)
├── learners/
│   ├── __init__.py
│   ├── base.py                  # Interface FrozenFeatureLearner (partial_fit, snapshot, score)
│   ├── l3a.py                   # Analytic Ridge + pseudo-label augmentation
│   ├── ranpac_ml.py             # Random projection + ReLU + incremental Ridge
│   └── wps.py                   # Whitened Prototype Stacking (FeCAM + PU + stacking)
├── certification/
│   ├── __init__.py
│   ├── bounds.py                # np_rank, np_threshold, clopper_pearson_lower/upper, hypergeom_upper_bound
│   ├── tail_h.py                # Thuật toán TAIL_H (anchor + adaptive scan + bottleneck stratum)
│   ├── held.py                  # Held re-certification (firing set + non-firing uniform sample)
│   ├── spending.py              # Error spending (current-class attempt k, lifetime registered/open rule)
│   ├── fpr_zone.py              # Optional FPR zone gate (tau_0 vs tau_alpha)
│   └── pace.py                  # PACE orchestrator (mở exam, gọi TAIL_H/Held, phát hành Certificate)
├── lifecycle/
│   ├── __init__.py
│   ├── registry.py              # Quản lý trạng thái Working/Candidate/Held/Serving + MLflow logging
│   └── runner.py                # Chạy end-to-end theo phase/round
└── evaluation/
    ├── __init__.py
    ├── metrics.py               # R/round, R/end, Test-valid recall, Kept, Exposure, Detectably wrong
    └── stress_test.py           # Mô phỏng synthetic kiểm chứng finite-sample validity (như Table 2)

api/
├── main.py                      # FastAPI app (/predict, /health, /certificates)
└── predictor.py                 # Load FrozenTextEncoder + active Serving certificates từ MLflow/MinIO
```

### Phụ thuộc Python đề xuất (`requirements-ml.txt`)
Tách riêng khỏi `requirements.txt` cốt lõi để không làm nặng container Airflow/Polars:
```text
torch>=2.2
transformers>=4.40
adapters>=0.2.2          # Chỉ cần nếu dùng SPECTER2 classification adapter
numpy>=1.26
scipy>=1.12
scikit-learn>=1.4
mlflow>=2.12
fastapi>=0.111
uvicorn>=0.29
```

---

## 10. Kế Hoạch Kiểm Thử & Đánh Giá

### 10.1. Unit Tests Toán Học & Cách Ly (`tests/test_ml_*.py`)
1. **Kiểm thử bất biến thống kê (`test_bounds.py`)**:
   - Kiểm tra `np_rank(n, alpha, eps)` trả về `None` đúng khi $(1-\alpha)^n > \varepsilon$ và thỏa `binom.cdf(r-1, n, alpha) <= eps < binom.cdf(r, n, alpha)`.
   - Kiểm tra `hypergeom_upper_bound` thỏa `hypergeom.cdf(k, n, M, m) > eps` và tại `M+1` thì `<= eps`.
   - Kiểm tra tổng ngân sách lỗi `spending.py`: với mọi $K \ge 1$, tổng $\sum_{k=1}^K \eta_k + \sum_{q \ge 1} \sum_j \eta_{q,j} \le \delta_c$.
2. **Kiểm thử Data Firewall (`test_firewall.py`)**:
   - Chứng minh 0% trùng lặp `work_id` giữa tập `Working` và các tập exam đang mở.
   - Chứng minh các attempt $k_1 \ne k_2$ của cùng một lớp hiện tại hoàn toàn disjoint.
   - Chứng minh `CappedLabelOracle` không bao giờ cho phép $Q_{c,p,t} > \lfloor \beta N_{p,t} \rfloor$ và tái sử dụng nhãn đã cache với chi phí 0.
3. **Stress Test Finite-Sample (`ml/evaluation/stress_test.py`)**:
   - Tái hiện thí nghiệm Table 2 của bài báo trên dữ liệu tổng hợp (2 tầng, tỷ lệ dương từ `0.02` đến `0.30`, bao gồm trường hợp **score inversion / forgetting**): chạy hàng chục nghìn exam và xác minh tỷ lệ vi phạm thực nghiệm của `TAIL_H` không vượt quá ngân sách lỗi $\eta$.

### 10.2. Bộ chỉ số đánh giá trên dữ liệu ScholarStream (Table 1 của bài báo)

| Chỉ số | Định nghĩa | Mục tiêu |
|---|---|---|
| **R/round** ($\uparrow$) | Recall trung bình trên tất cả các class-rounds đã thấy (Abstention tính là 0 / miss) | Càng cao càng tốt |
| **R/end** ($\uparrow$) | Recall tại thời điểm kết thúc phase | Càng cao càng tốt |
| **Test-valid recall** ($\uparrow$) | `R/end`, nhưng đặt về `0` nếu lớp đó có Test FPR vượt ngưỡng $\alpha_c$ | Đo recall thực sự an toàn |
| **Kept** ($\uparrow$) | Tỷ số `R/round` của VIGIL so với NP có đầy đủ 100% nhãn lớp cũ | Kỳ vọng ~0.90–0.94 khi phase đủ lớn |
| **Exposure** ($\downarrow$) | Tỷ lệ class-rounds được serve nhưng có Test FPR $> \alpha_c$ | Giảm mạnh về gần `0.001` |
| **Detectably wrong** ($\downarrow$) | Số chứng chỉ có cận dưới Clopper–Pearson 95% của Test FPR vượt quá $\alpha_c$ | Gần bằng 0 |
| **Served share ($S$)** | Tỷ lệ class-rounds có chứng chỉ hợp lệ (không bị Abstain) | Theo dõi tradeoff độ phủ vs an toàn |

### 10.3. Baseline so sánh
So sánh trên cùng tập text embeddings và cùng hard cap $\beta \in \{0.05, 0.10\}$:
1. **Baseline (Reused thresholds)**: Dùng lại ngưỡng cũ qua các phase (để thấy Exposure tăng cao khi phân phối/scorer dịch chuyển).
2. **+PACE only**: Có PACE cho lớp mới nhưng bỏ kiểm toán lớp cũ (abstain toàn bộ lớp cũ).
3. **+TAIL$_H$ only**: Có kiểm toán lớp cũ nhưng giữ lại Serving cũ chưa tái chứng nhận.
4. **Uniform NP**: Chỉ dùng nhánh neo ngẫu nhiên $\tau_{\text{uni}}$ (không quét thích ứng).
5. **Full-label NP (Oracle Upper Bound)**: Biết 100% nhãn lớp cũ để tính tỷ lệ `Kept`.
6. **Full VIGIL (PACE + TAIL$_H$ + Held Recertification + FPR Zone)**.

---

## 11. Rủi Ro, Giới Hạn & Lưu Ý Thực Chiến

1. **Giới hạn 3 topics/bài báo của OpenAlex**:
   - OpenAlex chỉ gán tối đa 3 topics cho mỗi bài báo, do đó bản thân nhãn ground-truth cũng có thể thiếu nhãn phụ (incomplete ground truth). Trong tài liệu đánh giá cần ghi rõ: mô hình đang được chứng nhận FPR theo **phân phối nhãn của OpenAlex**, không phải nhãn gán tay toàn phần.
2. **Drift nội bộ trong phase (Within-Phase Distribution Shift)**:
   - VIGIL cho phép phân phối thay đổi **giữa các phase** (thông qua tái chứng nhận) và cho phép thay đổi tỷ lệ giữa hai tầng $U_P / U_N$. Tuy nhiên, nếu phân phối điểm âm thay đổi đột ngột **bên trong cùng một phase** (ví dụ: có hội nghị lớn nộp hàng nghìn bài báo cùng một chủ đề hẹp trong 1 tuần), Assumption 1 có thể bị vi phạm. Giải pháp thực tiễn: giữ thời lượng phase hợp lý và theo dõi `Test exposure` / `sub-period drift` trong hệ thống monitoring.
3. **Bảo đảm theo từng lớp (Per-Class) vs Toàn cục (Familywise)**:
   - Đảm bảo mặc định của VIGIL là **per-class** ($\delta_c = 0.05$ cho mỗi topic). Nếu muốn đảm bảo đồng thời trên toàn bộ $C$ topics (familywise error rate), cần chia $\delta_c = \delta / C$, khi đó số mẫu âm tối thiểu theo Corollary 1(a) sẽ tăng nhẹ theo $\log C$ và tỷ lệ abstention tăng lên.
4. **Chi phí bộ nhớ và thời gian cho Text Embedding**:
   - Với ~100,000 bài báo, ma trận embedding `float32[768]` chỉ chiếm ~300 MB RAM/disk (nén Parquet còn ~200 MB), hoàn toàn phù hợp chạy cục bộ trên máy cá nhân với 8 GB RAM mà không cần cụm Spark.
