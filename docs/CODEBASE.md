# Code base — kiến trúc và phụ thuộc

Đi kèm [PIPELINE.md](PIPELINE.md) (quy trình), [METRIC.md](METRIC.md) (cách chấm) và
[DATASET.md](DATASET.md) (format dữ liệu). File này trả lời ba câu: *code nằm ở đâu*, *tầng nào gọi tầng
nào*, *ranh giới nào không được vượt*. Docstring và thông báo của code viết bằng tiếng Anh; tài liệu
trong `docs/` giữ tiếng Việt.

## Bốn tầng

```
  ENTRY      run.py                         scripts/download_models.py (độc lập)
                │
  ĐIỀU PHỐI  harness/  cli · dataset · registry · runner · report · probe    biết *quy trình*, không biết runtime
                │
  ADAPTER    adapters/  base · sherpa · chunkformer · parakeet_ctc · faster_whisper · qwen3_asr · qwen3_asr_api
                │
  LÁ         scoring.py · cuda_env.py

  DỮ LIỆU    datasets/<bộ>/  manifest.jsonl + hotwords.yaml + audio   (không lên git)
                    datasets/data/prepare_dataset.py · datasets/datatest/build_manifest.py   (tooling, ngoài đường đo)
```

Mũi tên chỉ **hướng gọi**, không có cạnh đi ngược lên. `scoring.py` không import gì trong dự án.
Harness chỉ đọc file được truyền bằng `--manifest` / `--hotwords`, không import gì trong `datasets/`.
Tooling dữ liệu chỉ mượn `scoring.normalize` để dùng chung một cách chuẩn hoá.

## Vai trò từng file

| File | Trách nhiệm |
|---|---|
| `run.py` | entry: đặt `LD_LIBRARY_PATH` rồi chạy lại chính mình, sau đó giao cho `harness.cli` |
| `harness/cli.py` | đọc cờ · kiểm dataset · nạp registry · **mỗi model một process con** (cờ ẩn `--single`) · gom kết quả · ghi report · mã thoát |
| `harness/dataset.py` | **kiểm dataset trước khi nạp model** (mọi dataset đúng format): schema, audio, `ref` đã chuẩn hoá, luật `spoken_form`, `hotwords.yaml`. Lỗi thì dừng; đặc điểm riêng của từng bộ chỉ là ghi chú |
| `harness/registry.py` | đọc + **kiểm** `registry.yaml` theo `adapters.CONTRACTS`, dựng danh sách `ModelSpec` |
| `harness/runner.py` | nạp manifest và keyword · `ModelSpec` / `RunContext` / `ModelResult` · nạp → warm-up → `off` → `on` cho một model · chấm từng mẫu · đo tài nguyên · ghi chú · trạng thái `ok` / `unavailable` / `load_failed` / `run_failed` |
| `harness/report.py` | `summary.md`, `accuracy.csv`, `resource.csv`, `per_sample/`, `fingerprint.json` |
| `harness/probe.py` | `peak_rss_mb` (VmHWM), `VramSampler` (đọc VRAM mỗi 0,1 s), fingerprint máy |
| `adapters/base.py` | interface `Adapter` / `Session` / `Segment`, `ModelUnavailable`, đọc audio, đệm im lặng cuối câu, đo trọng số |
| `adapters/__init__.py` | `FACTORIES` (tên adapter → lớp) · `COMMON_KEYS` · `CONTRACTS` (key bắt buộc / tuỳ chọn trong `config` của từng adapter) |
| `adapters/sherpa.py` | zipformer offline (`sherpa-offline`) và streaming (`sherpa-online`) dùng chung code |
| `adapters/<runtime>.py` | nạp model, dịch `config` thành tham số thật của runtime, đưa hotword vào model |
| `scoring.py` | `normalize` · `keyword_vocab` · `score_record` (A, L, E của một mẫu) · `Aggregate` (cộng micro) · `by_group` |
| `cuda_env.py` | tìm thư viện CUDA của môi trường Python rồi chạy lại tiến trình (`execv`) |
| `scripts/download_models.py` | tải model (pin commit Hugging Face) vào đúng đường dẫn của registry; convert PhoWhisper sang CTranslate2 float32 |
| `datasets/data/prepare_dataset.py` | tạo lại bộ 90 mẫu và `hotwords.yaml` từ nguồn đã pin revision |
| `datasets/datatest/build_manifest.py` | dựng manifest bộ mic từ `mic_transcript.json` |
| `tests/controls.py` | adapter đối chứng `oracle` / `dummy` / `boostable`, chỉ đăng ký khi chạy test |
| `tests/test_*.py` | hàm chấm · harness + CLI trên adapter đối chứng · registry · kiểm dataset. Dùng dữ liệu giả, không cần GPU, model hay dataset thật |

## Ranh giới bất biến

| Ranh giới | Vì sao | Test chặn |
|---|---|---|
| `scoring.py` không import gì trong dự án | mọi model chấm bằng cùng một hàm, không phụ thuộc harness | `test_scoring_imports_nothing_from_the_project` |
| Hàm chấm không có tham số lượt (`off`/`on`) | cùng output phải ra cùng điểm ở mọi lượt | `test_score_has_no_condition_parameter` |
| Chỉ canonical được tính, không bao giờ dạng đánh vần | yêu cầu gốc của khảo sát | `test_spelled_or_phonetic_forms_never_count`, `test_boostable_needs_hotwords_and_spelled_forms_never_count` |
| Tính micro: cộng rồi mới chia | đúng định nghĩa ở METRIC.md | `test_micro_average_sums_before_dividing` |
| `harness/` không có `if model == ...` | thêm model không phải sửa harness | rà soát thủ công |
| Key bắt buộc trong `adapters.CONTRACTS` phải thật sự được adapter đọc | chặn kiểu khai `path` mà adapter lại đọc `config["model"]` | `test_required_keys_are_read_by_the_adapter` |
| Chỉ adapter đối chứng đặt `needs_ground_truth = True` | adapter thật không bao giờ được thấy nhãn | đối chứng nằm ngoài `adapters/` |
| Canonical không trùng từ thường trong nhãn | tránh bịa oan | `test_keyword_equal_to_an_ordinary_word_is_caught` |
| Dataset lỗi thì không model nào được nạp | không phí GPU-giờ cho một lần chạy sai | `test_cli_check_data_exit_code`, `test_manifest_is_required` |

Kết quả của adapter đối chứng (test fail ⇒ **hàm chấm hoặc harness sai**, không phải model sai):

| Adapter | Kỳ vọng |
|---|---|
| `oracle` (trả đúng `ref`) | WER 0, Recall 100 %, Precision 100 %, FA 0 |
| `dummy` (trả rỗng) | WER 100 %, không in keyword nào ⇒ Precision `—` |
| `boostable` (chỉ in canonical khi được cấp hotword) | Recall `off` 0 %, `on` 100 % |

## Một lần chạy, theo thứ tự gọi

1. `run.py` → `cuda_env.ensure_process_env(...)`: chạy lại chính nó với `LD_LIBRARY_PATH` trỏ vào thư
   viện CUDA của môi trường, **trước** khi bất kỳ thư viện CUDA nào được nạp. Bỏ bước này thì sherpa-onnx
   và CTranslate2 lặng lẽ chạy CPU.
2. `harness.cli.main()`: thiếu `--manifest` (trừ `--list`) thì dừng. `--hotwords` mặc định là
   `hotwords.yaml` cùng thư mục với manifest.
3. `registry.load(path, only=--model)`: đọc YAML, kiểm, dựng `ModelSpec[]`.
4. `dataset.check(manifest, hotwords)`: có lỗi thì dừng, chưa nạp model nào. `--check_data` dừng ở đây.
5. `run_isolated()` chạy `python -m harness.cli --single <name> --out <pickle> ...` cho **từng** model,
   lần lượt.
6. Trong process con: `build_context()` dựng `RunContext` (mẫu, keyword, lượt, warm-up) → `run_model()`:
   - `VramSampler.start()` lấy mốc VRAM;
   - `adapters.create(name)`, rồi `adapter.load(config)`, rồi warm-up;
   - `off`, rồi `on`: với mỗi mẫu, `session.transcribe()` (đo thời gian) → `scoring.score_record()`;
   - `_resource()` trên lượt `on` (lượt `off` nếu không chạy `on`), rồi ghi chú.
7. Process cha gom `ModelResult`. Model không đo được thì in lý do và chạy tiếp. Sau model cuối:
   `report.write_all()`, rồi thoát mã 1 nếu không model nào đo được.

## Thêm một model

1. **Runtime đã có adapter** (vd. một zipformer khác):
   - thêm một mục vào `models` trong `registry.yaml` (`name` + `config`);
   - thêm một recipe (repo + commit + file + thư mục) vào `MODELS` trong `scripts/download_models.py`,
     khoá là `name` trong registry.

   Không sửa harness.
2. **Runtime mới**:
   - viết `adapters/<runtime>.py`: `load`, `open_session`, `weights_mb`, `close`; session có
     `transcribe(segment) -> str` và `close()`. Output trả nguyên văn, không chuẩn hoá;
   - thêm một dòng vào `FACTORIES` và khai key của `config` trong `CONTRACTS` (`adapters/__init__.py`);
   - rồi làm như bước 1. Không sửa `harness/`.
3. Kiểm tra:
   ```bash
   python -m unittest discover -s tests -t .
   python scripts/download_models.py --model <name>
   python run.py --manifest datasets/data/manifest.jsonl --model <name> --output /tmp/smoke
   ```
