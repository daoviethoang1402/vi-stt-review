# Metric

Hai nhóm: **độ chính xác** (model nghe đúng tới đâu) và **tài nguyên** (model tốn bao nhiêu). Không gộp
thành một điểm: một model tốt ở metric này, tệ ở metric kia là **thông tin**, không phải lỗi. Code:
[scoring.py](../scoring.py).

| Nhóm | Metric | Đo ở lượt |
|---|---|---|
| Độ chính xác | WER · Recall · Precision · FA/1k (kèm số đếm TP, FA) | `off` **và** `on`, cùng công thức |
| Tài nguyên | precision · latency p50/p95 · throughput · `peak_rss` · `peak_vram` · `model_size` | `on` (`off` nếu model không chạy `on`) |

- **Lượt `off`**: model chạy **không** có hotword. Đo khả năng tự thân. Đây là bảng so công bằng duy
  nhất cho model không nhận hotword (vd. `qwen3-asr-1.7b` qua API).
- **Lượt `on`**: model được nạp danh sách keyword (hotword) để ưu tiên nhận ra chúng. Đo mức hotword
  kéo Recall lên và cái giá phải trả (bịa thêm).

Không so dòng `off` của model này với dòng `on` của model khác: hai bảng trả lời hai câu hỏi khác nhau.

## Chuẩn hoá

`normalize(s)`: chuẩn Unicode NFC → chữ thường → mọi dấu câu thành dấu cách → gộp dấu cách. Áp dụng
như nhau cho **nhãn** (`ref`, câu đúng) và **output** (câu model in ra). **Giữ dấu thanh**:
`hóa` ≠ `hoa`.

**Token** là một từ sau chuẩn hoá (tách theo dấu cách). Âm tiết tiếng Việt, từ tiếng Anh, keyword đều
tính là một token như nhau.

**Không hậu xử lý output**: không ghép chữ cái rời, không đổi `nờ` thành `n`, không sửa chính tả. Model
in gì chấm nấy.

## Keyword

**Keyword** là các từ trong `hotwords.yaml`, hiện đều là từ viết tắt (acronym) như `HDL`, `NADH`. Mỗi
keyword có một **canonical** (dạng chuẩn, vd. `ADH`); sau chuẩn hoá nó là đúng một token (`adh`).

Với mỗi mẫu, hàm chấm dựng hai **tập** keyword:

| Tập | Nghĩa |
|---|---|
| `A` | keyword **model in ra**: canonical nào của `hotwords.yaml` (kể cả keyword "mồi") có trong output |
| `L` | keyword **có trong nhãn**: các canonical trong `spoken_form` của mẫu |
| `A∩L` | nghe đúng |
| `A \ L` | **bịa** (false alarm): in ra keyword mà nhãn không có |

Quy tắc so khớp:

- **Chỉ canonical.** Dạng đánh vần hay phiên âm (`a dê hát`, `A D H`) **không bao giờ** được tính.
- **Không phân biệt hoa thường**: `ADH`, `adh`, `Adh` là một.
- **Nguyên token**: `adhd` không chứa `adh`.
- **Tập trên từng mẫu**: một keyword nói hai lần trong cùng câu chỉ tính một lần (lần lặp dư vẫn bị WER
  phạt).

| Nhãn | Output | `A` | `L` | Đúng | Bịa |
|---|---|---|---|---:|---:|
| `… nồng độ adh tăng` | `… nồng độ ADH tăng` | {adh} | {adh} | 1 | 0 |
| `… nồng độ adh tăng` | `… nồng độ a dê hát tăng` | ∅ | {adh} | 0 | 0 |
| `… nồng độ adh tăng` | `… nồng độ ADN tăng` | {adn} | {adh} | 0 | 1 |
| `… xét nghiệm hdl` | `… xét nghiệm HDL và MRI` | {hdl, mri} | {hdl} | 1 | 1 |

Nghe `ADH` thành `ADN` (dòng 3) bị tính **hai lần**: sót ở Recall và bịa ở FA. Đúng với thực tế: model
vừa mất keyword thật, vừa đưa một keyword sai vào câu.

**Canonical không được trùng một từ thường trong nhãn.** `AI` đã bị bỏ vì "ai" là từ tiếng Việt: giữ lại
thì mỗi chữ "ai" đúng trong output thành một lần bịa. Bước kiểm dataset chặn trường hợp này
([DATASET.md](DATASET.md)).

## Bốn metric độ chính xác

Mọi metric là **micro**: cộng tử số của mọi mẫu, cộng mẫu số của mọi mẫu, rồi mới chia (không tính
từng mẫu rồi lấy trung bình). Câu dài vì vậy có trọng số lớn hơn câu ngắn.

| Metric | Trả lời câu hỏi | Công thức | Tốt khi |
|---|---|---|---|
| **WER** (Word Error Rate) | sai bao nhiêu phần trăm số từ | Σ(S + D + I) / ΣN | thấp |
| **Recall** | trong các keyword được nói, model bắt được bao nhiêu | Σ\|A∩L\| / Σ\|L\| | cao |
| **Precision** | khi model in ra một keyword, tin được bao nhiêu | Σ\|A∩L\| / Σ\|A\| | cao |
| **FA/1k** | model bịa bao nhiêu keyword trên mỗi 1 000 từ nhãn | Σ\|A \ L\| / ΣN × 1000 | thấp |

- `N` = số token của nhãn. `S`, `D`, `I` = số từ bị thay, bị mất, bị chèn thêm. `S + D + I` là số phép
  sửa ít nhất để biến output thành nhãn (khoảng cách Levenshtein theo token).
- Kèm hai số đếm: **TP** = Σ\|A∩L\| (keyword nghe đúng) và **FA** = Σ\|A \ L\| (keyword bịa). Từ đó kiểm
  lại được: Recall = TP / Σ\|L\|, Precision = TP / (TP + FA). Σ\|L\| là hằng số của dataset, ghi một lần
  dưới bảng toàn dataset.
- FA/1k chia cho số từ **nhãn** (không đổi giữa các model), nên so được giữa các model. Nếu chia cho độ
  dài output thì model chèn nhiều từ rác lại có FA thấp hơn.
- Bộ 90 mẫu có Σ\|L\| = 33, nên một keyword đổi trạng thái ≈ 3 điểm % Recall. Luôn đọc kèm TP, FA.
- **Không báo cáo**: FIR (bằng đúng 1 − Precision), trung bình macro, KER, ΔRecall.

### Ô `—` và `n/a`

| Ký hiệu | Nghĩa | Ví dụ |
|---|---|---|
| `—` | **không xác định, cần xem lại** | Precision khi model không in nổi keyword nào (Σ\|A\| = 0) |
| `n/a` | **không áp dụng** | Recall, Precision của nhóm mà nhãn không có keyword; mọi ô của lượt `on` với model không chạy `on` |

Khi Σ\|A\| = 0, model vẫn ở trong bảng, kèm ghi chú. Đọc `text_raw` trong `per_sample/` để phân biệt:
output có dạng đánh vần (`a đê hát`) là **giới hạn của model**; output trống hay lạ là **lỗi adapter**.

### Theo nhóm

Mỗi lượt có hai bảng: toàn dataset và theo `data_class`. Với bộ 90 mẫu:

| Metric | `vi` | `vi-en` | `vi-en-acro` | toàn bộ |
|---|---|---|---|---|
| WER | ✅ | ✅ | ✅ | ✅ |
| Recall, Precision | `n/a` | `n/a` | ✅ | ✅ |
| FA/1k, FA | ✅ | ✅ | ✅ | ✅ |

Ở nhóm `vi` và `vi-en`, FA/1k là con số duy nhất cho biết model có bịa keyword khi không có keyword nào
để nghe hay không.

## Tài nguyên

Mỗi model chạy trong một process riêng, nên các số dưới đây là của riêng model đó.

| Cột | Cách đo |
|---|---|
| `precision` | kiểu số của trọng số lúc chạy (`fp32`, `bf16`), khai ở `config.dtype` trong `registry.yaml` |
| `model_size` | dung lượng trọng số: file trên đĩa (ONNX, CTranslate2) hoặc tổng tham số trong bộ nhớ (PyTorch) |
| p50 / p95 latency | thời gian của **một** lần `transcribe()`: 50 % / 95 % số câu xong trong khoảng thời gian này |
| throughput | Σ độ dài audio / Σ thời gian xử lý. Bằng 10 nghĩa là xử lý nhanh gấp 10 lần thời gian thực. `resource.csv` có thêm `rtf` = nghịch đảo |
| `peak_rss` | RAM cao nhất của process (`VmHWM` do Linux ghi), gồm cả Python, thư viện, thư viện CUDA |
| `peak_vram` | VRAM (bộ nhớ GPU) cao nhất của process: đọc `nvidia-smi` mỗi 0,1 s, từ trước khi nạp model đến hết lượt cuối |

- `peak_vram` có hai cách đo, ghi ở cột `vram_method` của `resource.csv`:
  - `per_process`: driver thấy process, đọc đúng phần của nó;
  - `device_delta`: trong container (vd. Kaggle) driver thường không thấy process. Khi đó lấy VRAM
    cao nhất của cả card trừ mức trước khi nạp model. Đúng vì lúc đó không có gì khác chạy trên GPU.
- `peak_rss` và `peak_vram` là hai vùng nhớ khác nhau trên T4, **không cộng lại**.
- Model qua API (`provider: remote`) không có `model_size`, `peak_rss`, `peak_vram`; latency của nó gồm
  cả thời gian truyền mạng.
- Mọi model, kể cả model streaming, nhận **cả câu** một lần. Latency là chi phí xử lý một câu, không phải
  độ trễ khi nói tới đâu chữ hiện tới đó.

Điều kiện đo (process riêng, warm-up, cùng decoder ở `off` và `on`): [PIPELINE.md](PIPELINE.md).
