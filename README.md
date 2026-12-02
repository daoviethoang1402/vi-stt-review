# Khảo sát mô hình STT tiếng Việt

Chọn model speech-to-text cho **lễ tân ảo** chạy on-device:

| # | Yêu cầu |
|---|---|
| 1 | Chạy được trên **Jetson Orin NX 8 GB Unified Memory**, không cần TensorRT |
| 2 | Bắt được **từ tiếng Anh** lẫn trong câu tiếng Việt |
| 3 | Nạp được **keyword** (hiện là từ viết tắt) liên quan đến công ty/tổ chức/phòng ban |

Khảo sát **không** tìm "model tốt nhất". Nó trả lời *mỗi model đánh đổi những gì*, nên output là
bảng nhiều chiều, không phải một điểm tổng hợp. Harness cho phép đánh giá nhiều model trên cùng một
dataset mà không sửa code: mỗi model chỉ là một mục trong `registry.yaml`.

Máy chạy: **Kaggle T4**. `qwen3-asr-1.7b` chạy qua API trên mạng công ty và được tự động bỏ qua khi
không truy cập được.

## Tài liệu

| File | Nội dung |
|---|---|
| [docs/METRIC.md](docs/METRIC.md) | **Ground truth** về cách chấm: WER, Recall, Precision, FA/1k, resource footprint |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Quy trình, danh sách model, interface adapter, `registry.yaml`, artifact, dữ liệu |
| [docs/CODEBASE.md](docs/CODEBASE.md) | Kiến trúc code và phụ thuộc giữa các module |
| [datasets/data/README.md](datasets/data/README.md) | Bộ 90 mẫu (FLEURS + ViMedCSS): nguồn, trạng thái kiểm định, cách tạo lại |
| [datasets/datatest/README.md](datasets/datatest/README.md) | Bộ ghi âm mic do công ty cấp riêng, chỉ đo WER |

## Cài đặt

Python 3.11 hoặc 3.13 (Kaggle), CUDA 12. Bộ version đã pin (đã cài sạch và chạy đủ 7 model trên 3.13) nằm trong [requirements.txt](requirements.txt), kèm hai
`--extra-index-url` bắt buộc (torch `+cu124` và wheel CUDA của sherpa-onnx) và ghi chú vì sao
`chunkformer` / `pyctcdecode` phải cài `--no-deps`. `run.py` tự đặt `LD_LIBRARY_PATH` rồi exec lại
chính mình, không cần `export` tay.

```bash
pip install -r requirements.txt
pip install --no-deps chunkformer==1.2.2 pyctcdecode==0.5.0 pygtrie==2.6.2 hypothesis==6.170.15
pip install --no-deps nvidia-cuda-runtime-cu12==12.9.79   # sherpa-onnx (ORT 1.28) cần CUDA runtime ≥ 12.9
pip uninstall -y torchvision      # trên Kaggle/Colab: torchvision có sẵn lệch với torch vừa cài
```

Thứ tự các lệnh quan trọng: chạy lại `pip install -r requirements.txt` sẽ hạ CUDA runtime về 12.4,
nên phải cài lại dòng `nvidia-cuda-runtime-cu12` sau đó. Thiếu runtime 12.9, hai model zipformer in
`undefined symbol: cudaLibraryGetKernel … Fallback to cpu` và chạy CPU; report ghi chú việc này
("peak VRAM is 0 MB").

Dự án không dùng `torchvision`, nhưng `transformers` tự import nó nếu có. Trên Kaggle, bản có sẵn
được build cho torch của image; sau khi cài torch 2.6.0 đè lên, mọi import `transformers` (convert
PhoWhisper, adapter Qwen) gãy với `operator torchvision::nms does not exist`. Gỡ nó đi là đủ.

Script tải đi lần lượt từng model; một model lỗi không chặn các model sau, và script thoát mã 1
kèm danh sách model lỗi. Chạy lại thì file đã đủ kích thước được bỏ qua.

```bash
python scripts/download_models.py            # tải mọi model vào models/ (~11,5 GB)
python scripts/download_models.py --list     # danh sách model và commit đã pin
```

## Chạy

```bash
M=--manifest datasets/data/manifest.jsonl
python run.py $M                               # mọi model trong registry → report/
python run.py $M --model zipformer-30m         # chỉ một (hoặc vài) model
python run.py --list                           # liệt kê model (không cần manifest)
python run.py $M --hotword_mode no             # chỉ chạy không hotword
python run.py $M --output report-t4 --warmup false
python run.py --manifest datasets/datatest/manifest.jsonl --hotword_mode no   # bộ ghi âm mic, chỉ WER
```

`--manifest` là **bắt buộc** (trừ khi dùng `--list`), nên muốn nạp dataset nào cũng được, miễn đúng
format ở mục [Dữ liệu đầu vào](#dữ-liệu-đầu-vào).

| Cờ | Ý nghĩa | Mặc định |
|---|---|---|
| `--model NAME ...` | chỉ chạy các model này; gọi `--model` mà không có tên là lỗi | chạy tất cả |
| `--manifest` | **bắt buộc**: dataset đầu vào | |
| `--list` | liệt kê model rồi thoát | |
| `--check_data` | kiểm `--manifest` và `--hotwords` rồi thoát, không chạy model | |
| `--hotword_mode yes\|no\|both` | `no`: chỉ `off` · `yes`: chỉ `on` · `both`: `off` rồi `on` | `both` |
| `--warmup true\|false` | chạy `run.warmup_samples` mẫu đầu một lần trước khi đo | `true` |
| `--hotwords` | danh sách keyword (vừa nạp vào decoder, vừa để chấm) | `hotwords.yaml` cùng thư mục với manifest |
| `--output` | thư mục report | `report/` |
| `--registry` · `--threads` | registry khác · ghi đè `run.num_threads` | |

**Không có cờ nào cho tham số của model.** Mọi tham số nằm trong `config` của từng model trong
`registry.yaml`, được kiểm chặt lúc nạp ([harness/registry.py](harness/registry.py)).

Kiểm tra:

```bash
python -m unittest discover -s tests -t .      # hàm chấm, harness, registry, CLI
python run.py $M --check_data                  # chỉ kiểm dataset + hotwords (mỗi lần chạy đều tự kiểm trước)
```

## Dữ liệu đầu vào

Một dataset là một thư mục chứa `manifest.jsonl`, `hotwords.yaml` và các file audio. Mỗi lần chạy,
harness kiểm cả hai file **trước khi nạp model nào** ([harness/dataset.py](harness/dataset.py)); lỗi
thì dừng, đặc điểm riêng của từng bộ (số mẫu mỗi nhóm, mẫu có `ref` rỗng…) chỉ in thành ghi chú.

### `manifest.jsonl`

Mỗi dòng là một mẫu (một object JSON). **Năm cột bắt buộc đứng đầu, đúng thứ tự dưới đây**; sau đó
là các cột tuỳ chọn, harness không đọc và không kiểm. Cột ngoài danh sách là lỗi.

| Cột | Bắt buộc | Kiểu | Nội dung |
|---|---|---|---|
| `id` | ✅ | chuỗi | Mã mẫu, duy nhất trong manifest. |
| `data_class` | ✅ | chuỗi | Nhóm của mẫu; report có một dòng cho mỗi nhóm. Tuỳ ý, trừ rỗng và `all`. |
| `audio` | ✅ | chuỗi | WAV 16 kHz mono PCM 16-bit; đường dẫn tương đối với thư mục chứa manifest (hoặc tuyệt đối). |
| `ref` | ✅ | chuỗi | Nhãn **đã chuẩn hoá**: NFC, chữ thường, bỏ dấu câu, một dấu cách giữa các từ; giữ dấu thanh. Rỗng nếu không ai nói. Mẫu số của WER. |
| `spoken_form` | ✅ | danh sách chuỗi | Canonical của các keyword trong `ref`, **theo thứ tự xuất hiện, giữ lần lặp**, vd. `["NADH", "NADH"]`. Phải bằng đúng dãy token keyword đọc trong `ref`. Rỗng nếu không có. Nguồn của `L`. |
| `annotation_status` | | chuỗi | Trạng thái gán nhãn, vd. `reviewed` / `pending`. |
| `keywords` | | danh sách chuỗi | Thuật ngữ đáng chú ý của mẫu; chưa dùng khi chấm. |
| `tags` | | danh sách chuỗi | Nhãn tự do (nguồn, chủ đề). |
| `source` | | object | Provenance: dataset, revision, file gốc… |
| `audio_info` | | object | `duration_seconds`, `sample_rate_hz`, `channels`, `subtype`, `size_bytes`, `sha256`. |

```json
{"id": "vi-en-acro_010", "data_class": "vi-en-acro", "audio": "audio/vi-en-acro_010.wav", "ref": "nadh rồi nadh", "spoken_form": ["NADH", "NADH"]}
```

### `hotwords.yaml`

```yaml
entries:
  - {canonical: NADH, distractor: false}   # được nói trong dataset
  - {canonical: WHO, distractor: true}     # có trong danh sách nhưng không ai nói
```

Mỗi `canonical` vừa là hotword nạp vào decoder (lượt `on`), vừa là dạng duy nhất được chấm. Nó phải
chuẩn hoá ra đúng một token và không trùng nhau. `entries: []` là hợp lệ: bộ chỉ đo WER.

## Kết quả

Mỗi thư mục `--output` là một lần chạy tự chứa:

- `summary.md`: 5 bảng, bốn bảng độ chính xác cùng cột WER · Recall · Precision · FA/1k · TP · FA.
  1. Hotword `off`, toàn bộ dataset.
  2. Hotword `off`, theo từng nhóm dữ liệu.
  3. Hotword `on`, toàn bộ dataset.
  4. Hotword `on`, theo từng nhóm dữ liệu.
  5. Resource footprint.
- `accuracy.csv`, `resource.csv`: số thô và các tỉ lệ.
- `per_sample/`: output từng mẫu để audit.
- `fingerprint.json`: thông tin máy và lần chạy.

Định nghĩa và cách đọc từng cột: [METRIC.md](docs/METRIC.md).

## Cấu trúc

```
run.py            entry duy nhất
registry.yaml     khai báo model — nguồn duy nhất biết về model
harness/          điều phối: nạp → warm-up → off → on → resource → report
adapters/         1 file / runtime — nơi duy nhất biết về backend
scoring.py        hàm chấm
scripts/          tải model
datasets/         mỗi dataset một thư mục (manifest + hotwords.yaml + audio), không đưa lên git
tests/            test + adapter đối chứng (oracle, dummy, boostable)
docs/             METRIC · PIPELINE · CODEBASE
```
