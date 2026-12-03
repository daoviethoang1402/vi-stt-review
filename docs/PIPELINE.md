# Pipeline khảo sát mô hình STT — model-agnostic

Metric: [METRIC.md](METRIC.md) là ground truth, tài liệu này không định nghĩa lại. Format dữ liệu:
[DATASET.md](DATASET.md). Kiến trúc code: [CODEBASE.md](CODEBASE.md).

## Yêu cầu

Chọn model speech-to-text (STT, chuyển giọng nói thành chữ) cho **lễ tân ảo** chạy on-device:

| # | Yêu cầu |
|---|---|
| 1 | Chạy được trên **Jetson Orin NX 8 GB Unified Memory** (CPU và GPU dùng chung 8 GB), không cần TensorRT |
| 2 | Bắt được **từ tiếng Anh** lẫn trong câu tiếng Việt |
| 3 | Nạp được **keyword** (hiện là từ viết tắt) của công ty, tổ chức, phòng ban |

Khảo sát **không** tìm "model tốt nhất": nó trả lời *mỗi model đánh đổi những gì*, nên output là bảng
nhiều chiều, không có điểm tổng hợp. Không có ngưỡng loại model: model nào nạp được thì được đo và báo
cáo đầy đủ.

**Máy chạy: Kaggle T4.** Số tài nguyên là số của T4, không phải số Jetson: dùng để so giữa các model,
không suy ra tuyệt đối cho Orin. Riêng `qwen3-asr-1.7b` chạy qua API trong mạng công ty (xem
[Model qua API](#model-qua-api)).

## Nguyên tắc

1. **Harness không biết model.** Không có `if model == ...` ngoài `adapters/`.
2. **Thêm model = thêm 1 mục trong `registry.yaml`** (+ 1 adapter nếu là runtime mới). Không sửa dữ liệu, không sửa metric.
3. **Khác biệt của runtime nằm ở adapter**: precision, cách đưa hotword vào model, hoa thường của vocab.
4. **Đo cái quan sát được.** RAM/VRAM đọc từ OS và driver, không lấy từ log của model.
5. **"Nhận hotword" chưa chắc là "dùng hotword".** sherpa-onnx nhận hotword rồi lặng lẽ bỏ qua nếu cấu
   hình sai hoặc hotword sai hoa thường. Registry chặn cấu hình sai đã biết; adapter đối chứng
   `boostable` trong test chứng minh harness thật sự truyền hotword đi.
6. **Không gộp điểm.**

## Quy trình trên mỗi model

Mỗi model chạy trong **một process riêng**: RAM đỉnh (`VmHWM`) của một process chỉ tăng chứ không giảm,
và hai model chung một process sẽ làm lẫn số VRAM.

| Bước | Làm gì | Báo cáo |
|---|---|---|
| nạp | `adapter.load(config)` | lỗi ⇒ model bị bỏ qua, ghi lý do |
| warm-up | chạy `run.warmup_samples` mẫu đầu (mặc định 3) một lần cho "nóng máy", không ghi lại. Tắt bằng `--warmup false` | — |
| `off` | **1 lượt** toàn dataset, **không** hotword | WER, Recall, Precision, FA/1k (bảng toàn bộ + bảng theo nhóm) |
| `on` | **1 lượt** toàn dataset, **có** hotword | cùng metric, cùng hai bảng; và tài nguyên |

- `--hotword_mode no` chỉ chạy `off`, `yes` chỉ chạy `on`, `both` (mặc định) chạy cả hai.
- Model có `hotword_enabled: false` không chạy `on`: dòng của nó ở bảng `on` ghi `n/a`, tài nguyên đo
  ở `off`.
- **Hai lượt dùng cùng một bộ giải mã (decoder), chỉ khác hotword.** chunkformer và parakeet là model
  CTC; mặc định chúng giải mã greedy (chọn ký tự xác suất cao nhất ở mỗi bước). Harness cho cả hai lượt
  chạy beam search (giữ nhiều phương án cùng lúc) của pyctcdecode, vì hotword chỉ dùng được với beam
  search. Nếu `off` dùng greedy còn `on` dùng beam, chênh lệch giữa hai lượt sẽ trộn hiệu ứng beam
  search với hiệu ứng hotword.

## Kiến trúc

```
   run.py  →  kiểm dataset, đọc + kiểm registry.yaml, mỗi model một process
                              │
   datasets/<bộ>/   manifest + audio + hotwords.yaml   ← dùng chung cho mọi model (--manifest)
                              │
   HARNESS   nạp → warm-up → off → on → đo tài nguyên → chấm → report
                              │  chỉ gọi qua interface adapter (mục dưới)
   ADAPTER   1 file / runtime: sherpa (offline + streaming) · chunkformer · parakeet_ctc
                              · faster_whisper · qwen3_asr · qwen3_asr_api   (đối chứng nằm trong tests/)
                              │
   MODEL     chỉ là dữ liệu trong registry.yaml; tải bằng scripts/download_models.py
```

Model nạp lỗi (thiếu file, hết bộ nhớ) hay không truy cập được (API) thì bị **bỏ qua**: harness chạy
tiếp model sau và ghi lý do vào bảng *Models not measured / failed* của `summary.md`. Không model nào đo
được ⇒ `run.py` thoát mã 1.

## Các mô hình

| `name` trong registry | Repo nguồn | Adapter | Precision | Hotword đi vào model qua | `hotword_case` |
|---|---|---|---|---|---|
| `chunkformer-ctc-large-vie` | [khanhld/chunkformer-ctc-large-vie](https://huggingface.co/khanhld/chunkformer-ctc-large-vie) | `chunkformer` | fp32 | `hotwords=` của pyctcdecode | `lower` |
| `parakeet-ctc-0.6b-vi` | [nvidia/parakeet-ctc-0.6b-Vietnamese](https://huggingface.co/nvidia/parakeet-ctc-0.6b-Vietnamese) | `parakeet-ctc` | fp32 | NeMo, chiến lược `pyctcdecode` | `upper` |
| `phowhisper-medium` | [vinai/PhoWhisper-medium](https://huggingface.co/vinai/PhoWhisper-medium) → CTranslate2 float32 | `faster-whisper` | fp32 | tham số `hotwords` (prompt của decoder) | `as_is` |
| `qwen3-asr-0.6b` | [Qwen/Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) | `qwen3-asr` | fp32 hoặc bf16 | prompt của request | `as_is` |
| `qwen3-asr-1.7b` | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), API công ty | `qwen3-asr-api` | bf16 (server) | — (API không nhận) | `as_is` |
| `zipformer-30m` | [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) | `sherpa-offline` | fp32 | `hotwords_file` của sherpa-onnx | `upper` |
| `zipformer-291m` | [stdo/PengChengStarling](https://huggingface.co/stdo/PengChengStarling) (streaming, 8 ngôn ngữ) | `sherpa-online` | fp32 | `hotwords_file` của sherpa-onnx | `upper` |

Commit đã pin nằm trong `scripts/download_models.py`. Cả bộ khoảng 11,5 GB, gồm 3 GB checkpoint
PhoWhisper gốc và 3 GB bản CTranslate2 float32 (script tự convert một lần). Repo
`hynt/Zipformer-30M-RNNT-6000h` để bảng token dưới tên `config.json`; script lưu lại thành `tokens.txt`.

### Precision của `qwen3-asr-0.6b`

Checkpoint gốc là bf16. Key `convert_to_fp32` trong `config` chọn precision lúc chạy, và `dtype` phải
khớp (registry từ chối cấu hình lệch, nên cột `precision` luôn là precision thật đã chạy):

| `convert_to_fp32` | `dtype` | Trọng số | Ghi chú |
|---|---|---:|---|
| `true` (mặc định) | `fp32` | ~2 985 MB | đổi bf16 → fp32 lúc nạp, không mất thông tin |
| `false` | `bf16` | ~1 492 MB | T4 không hỗ trợ bf16 bằng phần cứng: vẫn chạy và đúng, nhưng **latency không đại diện** cho GPU có bf16 như Orin |

### Hotword nạp vào model

Mọi model nạp **canonical** (`ADH`), không nạp dạng đánh vần (`a dê hát`):

- Model ưu tiên từ trong lúc giải mã (sherpa, pyctcdecode) mà được nạp dạng đánh vần thì càng hay in ra
  dạng đánh vần, mà dạng đó không bao giờ được tính đúng ([METRIC.md](METRIC.md)).
- Model nhận prompt (Whisper, Qwen) tự hiểu ngữ cảnh: nghe "a dê hát" rồi viết `ADH` nhờ prompt.

`hotword_case` đổi hoa thường cho khớp vocab của model: hotword sai hoa thường bị sherpa-onnx bỏ qua
im lặng. Model không in nổi canonical (vd. vocab thiếu chữ Latin) là một **kết quả khảo sát**, không lách
bằng cách nạp dạng đánh vần.

### Model qua API

`qwen3-asr-1.7b` gọi `http://192.168.0.47:3979/transcribe_qwen3_asr`. Lúc nạp, adapter gửi thử
`ping_attempts` (mặc định 2) request với 1 giây im lặng. Không request nào thành công thì model có trạng
thái `unavailable` và bị bỏ qua. Trên Kaggle luôn như vậy. Chạy riêng model này trên máy có mạng công ty:

```bash
python run.py --manifest datasets/data/manifest.jsonl --model qwen3-asr-1.7b --output report-qwen
```

Hợp đồng request (đã đối chiếu `/openapi.json` của server ngày 30/11/2026): gửi multipart `file`, nhận
`{"transcript": ...}`. API **không có trường nhận hotword**, nên model này đặt `hotword_enabled: false`
và chỉ chạy `off`.

## Interface adapter & Registry

**Interface** ([adapters/base.py](../adapters/base.py)). Harness chỉ gọi:

| Thao tác | Vào | Ra |
|---|---|---|
| `load(config)` | `config` của registry + `num_threads` | — (lỗi ⇒ `load_failed`; `ModelUnavailable` ⇒ `unavailable`) |
| `open_session(hotwords, boost_level)` | danh sách canonical đã đổi hoa thường (rỗng ở `off`) + `off`/`on` | `Session` |
| `session.transcribe(segment)` | `Segment(id, audio)`: WAV 16 kHz mono | chuỗi output nguyên văn: **đây là vùng đo latency** |
| `session.close()` · `close()` | — | — |
| `weights_mb()` | — | dung lượng trọng số; `None` với model qua API |

Adapter không được tự chuẩn hoá hay sửa output. Output nguyên văn được lưu ở trường `text_raw` của
`per_sample/`.

Ba adapter đối chứng chỉ dùng trong test, không có trong registry: `oracle` (trả đúng `ref`), `dummy`
(trả rỗng), `boostable` (chỉ in canonical khi keyword có trong hotword được cấp). Chỉ chúng đặt
`needs_ground_truth = True` để được thấy nhãn.

**Registry**: `registry.yaml` là nơi duy nhất biết về model. Khoá mức gốc: `version`, `run`
(`num_threads`, `warmup_samples`), `models`. Mỗi model chỉ có `name` + `config`; **mọi tham số nằm
trong `config`**, không có cờ CLI nào ghi đè. Hợp đồng key của từng adapter nằm ở `adapters.CONTRACTS`
và được kiểm lúc nạp ([harness/registry.py](../harness/registry.py)). Những lỗi sau làm dừng ngay,
trước khi nạp model nào:

- key lạ hoặc thiếu key bắt buộc;
- `provider` hoặc `hotword_case` lạ;
- `hotword_score ≤ 0`; thiếu `hotword_prompt` ở model chỉ nhận prompt;
- `dtype` không khớp `convert_to_fp32`;
- `decoding_method` khác `modified_beam_search` khi bật hotword cho sherpa.

| Key trong `config` | Ý nghĩa |
|---|---|
| `adapter` · `dtype` | runtime, và precision báo cáo ở cột `precision` |
| `provider` | `cuda` · `cpu` · `remote` (API) |
| `hotword_enabled` | `false` ⇒ không chạy `on` |
| `hotword_case` | `as_is` · `upper` · `lower`: khớp hoa thường của vocab |
| `hotword_score` · `hotword_score_param` | mức ưu tiên hotword, và tên thật của tham số đó trong runtime |
| `hotword_prompt` | mẫu prompt có `{words}`, cho model nhận hotword qua prompt |
| `convert_to_fp32` | riêng `qwen3-asr`: `true` = chạy fp32, `false` = giữ bf16 |
| `path` · `encoder` · `beam_size` · … | tham số riêng của từng runtime |
| `note` | chú thích cho người đọc |

## Artifact

`python run.py --manifest M --output <dir>` ghi vào `<dir>` (mặc định `report/`). Report chỉ được ghi
**sau khi mọi model chạy xong**. Mỗi thư mục là **một lần chạy tự chứa**:

| File | Nội dung |
|---|---|
| `summary.md` | 5 bảng: độ chính xác `off` toàn bộ · `off` theo nhóm · `on` toàn bộ · `on` theo nhóm · tài nguyên. Kèm bảng model không đo được, ghi chú và cách đọc. `--hotword_mode no` thì không có hai bảng `on` |
| `accuracy.csv` | 1 dòng / *(model, lượt, nhóm)*: số thô `n e a l tp fa` và các tỉ lệ |
| `resource.csv` | 1 dòng / model: trạng thái và mọi cột tài nguyên, kèm `vram_method` |
| `per_sample/<model>.jsonl` | từng mẫu × lượt: `ref`, `text_raw`, output đã chuẩn hoá, `heard` (A), `label` (L), số thô, latency |
| `fingerprint.json` | máy (GPU, CPU, RAM, OS), Python, git sha, `--hotword_mode`, warm-up, sha256 của manifest và hotwords |

## Dữ liệu

Format manifest, `hotwords.yaml` và bước kiểm dataset (chạy trước khi nạp model nào):
[DATASET.md](DATASET.md). Các bộ có sẵn: [datasets/data/README.md](../datasets/data/README.md) (90
mẫu, có keyword) và [datasets/datatest/README.md](../datasets/datatest/README.md) (mic, chỉ WER).

## Kiểm soát công bằng

| Hạng mục | Quy tắc |
|---|---|
| Audio | cùng file, 16 kHz mono. Hai adapter sherpa đệm thêm 500 ms im lặng cuối câu, vì model transducer cần một đoạn audio sau khi hết tiếng để in ra từ cuối |
| Hotword | cùng danh sách canonical cho mọi model; chỉ được đổi hoa thường (`hotword_case`) |
| Decoder | `off` và `on` dùng cùng decoder, chỉ khác hotword |
| Chấm điểm | cùng `hotwords.yaml`, cùng một hàm, không hậu xử lý output ([METRIC.md](METRIC.md)) |
| Đo đạc | mỗi model một process; cùng máy, cùng `num_threads`; warm-up không tính |
| Revision | model pin commit trong `scripts/download_models.py`; bộ 90 mẫu pin revision trong `datasets/data/prepare_dataset.py`; sha256 của manifest và hotwords ghi trong `fingerprint.json` |

## Rủi ro

| Rủi ro | Xử lý |
|---|---|
| Adapter nhận hotword nhưng thật ra bỏ qua | registry chặn cấu hình sai đã biết; so `off`/`on` trong `per_sample/`; test `boostable` |
| Hotword sai hoa thường ⇒ sherpa bỏ qua im lặng | `hotword_case` khai theo vocab của từng model |
| Keyword trùng từ thường ⇒ bịa oan | bước kiểm dataset chặn trên nhãn; soi `per_sample/` khi FA cao |
| Runtime tự chạy CPU mà không báo | `cuda_env.py` đặt `LD_LIBRARY_PATH` trước khi nạp CUDA; model `cuda` có `peak_vram` < 50 MB được report ghi chú *likely fell back to CPU*. sherpa-onnx còn cần CUDA runtime ≥ 12.9 ([README](../README.md#cài-đặt)) |
| API công ty không truy cập được | adapter gửi thử trước; model bị bỏ qua với trạng thái `unavailable` |
| Số của T4 bị đọc thành số Jetson | `fingerprint.json` ghi GPU; chỉ so giữa các model |
| Recall dao động mạnh vì ít keyword | bộ 90 mẫu chỉ có 33 keyword: đọc kèm TP, FA |
| `ref` rỗng làm WER cao (vd. bộ `datatest`) | bước kiểm dataset in số mẫu `ref` rỗng; xem `datasets/datatest/README.md` |
