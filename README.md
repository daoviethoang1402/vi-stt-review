# Khảo sát mô hình STT tiếng Việt

Chọn model speech-to-text (chuyển giọng nói thành chữ) cho **lễ tân ảo** chạy on-device trên Jetson
Orin NX 8 GB: nghe được tiếng Việt lẫn từ tiếng Anh, và nạp được **keyword** (từ viết tắt) của công ty.
Mỗi model chỉ là một mục trong `registry.yaml`, nên đánh giá model mới không phải sửa code.

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/PIPELINE.md](docs/PIPELINE.md) | yêu cầu, nguyên tắc, quy trình trên mỗi model, các model được khảo sát, `registry.yaml`, file kết quả, kiểm soát công bằng, rủi ro |
| [docs/METRIC.md](docs/METRIC.md) | metric dùng để chấm và cách tính |
| [docs/DATASET.md](docs/DATASET.md) | format dữ liệu đầu vào: cột manifest, `hotwords.yaml`, ràng buộc, cách thêm dataset |
| [docs/CODEBASE.md](docs/CODEBASE.md) | kiến trúc code, vai trò từng file, ranh giới bất biến, cách thêm model |
| [datasets/data/README.md](datasets/data/README.md) | bộ 90 mẫu (FLEURS + ViMedCSS): nguồn, trạng thái kiểm định, cách tạo lại |
| [datasets/datatest/README.md](datasets/datatest/README.md) | bộ ghi âm mic do công ty cấp riêng, chỉ đo WER |

## Cài đặt

### Môi trường nhỏ: kiểm dataset và chạy test

Không cần GPU hay model. Python ≥ 3.11:

```bash
pip install pyyaml==6.0.3 soundfile==0.14.0 numpy==2.4.6
```

Kiểm dataset:

```bash
python run.py --manifest datasets/data/manifest.jsonl --check_data
```

Chạy test (dùng dữ liệu giả, không cần dataset thật):

```bash
python -m unittest discover -s tests -t .
```

### Môi trường đầy đủ: chạy model (Kaggle: GPU T4 ×1, bật Internet)

Python 3.11 hoặc 3.13, CUDA 12. **Chạy đúng thứ tự:**

```bash
pip install -r requirements.txt
pip install --no-deps chunkformer==1.2.2 pyctcdecode==0.5.0 pygtrie==2.6.2 hypothesis==6.170.15
pip install --no-deps nvidia-cuda-runtime-cu12==12.9.79
pip uninstall -y torchvision
```

- Dòng 2: hai gói này khai phụ thuộc sai (chỉ cần khi huấn luyện, hoặc đòi numpy cũ), nên cài không
  kèm phụ thuộc.
- Dòng 3: sherpa-onnx cần CUDA runtime ≥ 12.9, còn torch kéo về 12.4. Thiếu dòng này, hai model
  zipformer lặng lẽ chạy CPU (report ghi chú "peak VRAM is 0 MB"). Chạy lại dòng 1 thì phải chạy lại
  dòng 3.
- Dòng 4 (Kaggle/Colab): `torchvision` có sẵn trong image lệch với torch vừa cài, làm hỏng mọi import
  `transformers`. Dự án không dùng nó.

Chi tiết từng pin nằm trong phần chú thích đầu [requirements.txt](requirements.txt). `run.py` tự đặt
`LD_LIBRARY_PATH` cho CUDA, không cần `export` tay.

## Tải model

Cần môi trường đầy đủ. Model được tải từ Hugging Face, pin commit, vào `models/` (cả bộ ~11,5 GB). Chạy
lại thì file đã tải đủ được bỏ qua, nên bị ngắt giữa chừng chỉ cần chạy lại lệnh.

Liệt kê các model và commit đã pin:
```bash
python scripts/download_models.py --list
```

Tải tất cả các model:
```bash
python scripts/download_models.py
```

Tải 1 hoặc vài model:
```bash
python scripts/download_models.py --model zipformer-30m   # bao nhiêu model thì liệt kê sau --model
```

*Model nào tải lỗi thì script vẫn tải tiếp các model sau, rồi in danh sách model lỗi.*

## Chạy

Cần môi trường đầy đủ và model đã tải. `--manifest` là bắt buộc với mọi lệnh trừ `--list`.

**Chạy mọi model:**
```bash
python run.py --manifest datasets/data/manifest.jsonl
```

**Chạy 1 hoặc vài model:**
```bash
python run.py --manifest datasets/data/manifest.jsonl --model zipformer-30m   # bao nhiêu model thì liệt kê sau --model
```

**Chỉ chạy lượt không hotword** (vd. bộ `datatest`, không có keyword):
```bash
python run.py --manifest datasets/datatest/manifest.jsonl --hotword_mode no
```

**Chạy thử nhanh một model** (~1 phút):
```bash
python run.py --manifest datasets/data/manifest.jsonl --model zipformer-30m --output /tmp/smoke
```

**Xem danh sách các model:**
```bash
python run.py --list
```

Các model chạy lần lượt, mỗi model trong một process riêng: nạp → warm-up → lượt `off` (không hotword)
→ lượt `on` (có hotword). Model nạp lỗi thì bị bỏ qua, lý do ghi vào `summary.md`. Report chỉ được ghi
sau khi model cuối chạy xong. `qwen3-asr-1.7b` chạy qua API trong mạng công ty, nên trên Kaggle luôn bị
bỏ qua ([PIPELINE.md](docs/PIPELINE.md#model-qua-api)).

Mọi cờ:

| Cờ | Ý nghĩa | Mặc định |
|---|---|---|
| `--manifest` | **bắt buộc** (trừ `--list`): dataset đầu vào, đúng format ở [docs/DATASET.md](docs/DATASET.md) | |
| `--hotwords` | danh sách keyword: vừa nạp vào model ở lượt `on`, vừa dùng để chấm | `hotwords.yaml` cùng thư mục với manifest |
| `--model NAME ...` | chỉ chạy các model này | tất cả |
| `--list` | liệt kê model rồi thoát | |
| `--check_data` | kiểm `--manifest` và `--hotwords` rồi thoát, không chạy model | |
| `--hotword_mode no\|yes\|both` | `no`: chỉ `off` · `yes`: chỉ `on` · `both`: `off` rồi `on` | `both` |
| `--warmup true\|false` | chạy `run.warmup_samples` mẫu đầu một lần trước khi đo, không ghi lại | `true` |
| `--registry` · `--output` · `--threads` | registry · thư mục report · số thread | `registry.yaml` · `report/` · `run.num_threads` |

Tham số của model không có cờ CLI: chúng nằm trong `config` của từng model trong `registry.yaml`.

## Kết quả

Mỗi thư mục `--output` là một lần chạy tự chứa: `summary.md` (5 bảng: độ chính xác `off` và `on`, mỗi
lượt một bảng toàn bộ và một bảng theo nhóm, cộng bảng tài nguyên), `accuracy.csv`, `resource.csv`,
`per_sample/` (output từng mẫu để soát lại) và `fingerprint.json` (thông tin máy và lần chạy). Chi tiết:
[PIPELINE.md](docs/PIPELINE.md#artifact). Cách đọc từng cột: [METRIC.md](docs/METRIC.md).
