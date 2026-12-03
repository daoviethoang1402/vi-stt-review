# Dữ liệu đầu vào

Một dataset là **một thư mục** gồm `manifest.jsonl` (danh sách mẫu), `hotwords.yaml` (danh sách
keyword) và các file audio. Truyền vào bằng `--manifest` (bắt buộc). Muốn nạp dataset nào cũng được,
miễn đúng format dưới đây. `--hotwords` mặc định là `hotwords.yaml` nằm cùng thư mục với manifest.

Mỗi lần chạy, harness kiểm cả hai file **trước khi nạp model nào**
([harness/dataset.py](../harness/dataset.py)). Có lỗi thì dừng. `--check_data` chỉ kiểm rồi thoát.

Hai bộ dữ liệu có sẵn (nguồn, trạng thái kiểm định, cách tạo lại):

- [datasets/data/README.md](../datasets/data/README.md): 90 mẫu FLEURS + ViMedCSS, có keyword;
- [datasets/datatest/README.md](../datasets/datatest/README.md): ghi âm mic công ty cấp, chỉ đo WER.

## Cột trong `manifest.jsonl`

Mỗi dòng là một mẫu (một object JSON). **Năm cột bắt buộc đứng đầu, đúng thứ tự dưới đây**. Sau đó là
các cột tuỳ chọn: harness không đọc và không kiểm chúng. Cột không có trong bảng là lỗi.

| Cột | Bắt buộc | Kiểu | Nội dung |
|---|---|---|---|
| `id` | ✅ | chuỗi | mã mẫu, không trùng trong manifest |
| `data_class` | ✅ | chuỗi | nhóm của mẫu; report có một dòng cho mỗi nhóm. Đặt tên tuỳ ý, trừ rỗng và `all` (tên dành cho dòng toàn bộ dataset) |
| `audio` | ✅ | chuỗi | file WAV **16 kHz, mono, PCM 16-bit**; đường dẫn tương đối với thư mục chứa manifest (hoặc tuyệt đối) |
| `ref` | ✅ | chuỗi | nhãn (câu đúng) **đã chuẩn hoá**: chữ thường, bỏ dấu câu, một dấu cách giữa các từ, giữ dấu thanh. Rỗng nếu trong audio không ai nói |
| `spoken_form` | ✅ | danh sách chuỗi | các keyword có trong `ref`, viết ở dạng chuẩn (canonical, vd. `NADH`), **theo thứ tự xuất hiện, giữ lần lặp**. Rỗng nếu không có |
| `annotation_status` | | chuỗi | trạng thái gán nhãn, vd. `reviewed` / `pending` |
| `keywords` | | danh sách chuỗi | thuật ngữ đáng chú ý của mẫu; chưa dùng khi chấm |
| `tags` | | danh sách chuỗi | nhãn tự do (nguồn, chủ đề) |
| `source` | | object | nguồn gốc: dataset, revision, file gốc… |
| `audio_info` | | object | `duration_seconds`, `sample_rate_hz`, `channels`, `subtype`, `size_bytes`, `sha256` |

```json
{"id": "vi-en-acro_010", "data_class": "vi-en-acro", "audio": "audio/vi-en-acro_010.wav", "ref": "nadh rồi nadh", "spoken_form": ["NADH", "NADH"]}
```

**Luật quan trọng nhất:** `spoken_form` phải bằng đúng dãy keyword đọc được trong `ref`, từ trái sang
phải. Ví dụ trên: `ref` có `nadh` hai lần, nên `spoken_form` là `["NADH", "NADH"]`. Một luật này bắt
được mọi kiểu sai: sót, thừa, sai thứ tự, thiếu lần lặp, và keyword trùng một từ thường (vd. `AI` với
chữ "ai" tiếng Việt).

## `hotwords.yaml`

```yaml
entries:
  - {canonical: NADH, distractor: false}   # có người nói trong dataset
  - {canonical: WHO, distractor: true}     # có trong danh sách nhưng không ai nói
```

- `canonical`: dạng chuẩn của keyword. Nó vừa là hotword nạp vào model (lượt `on`), vừa là dạng duy
  nhất được chấm ([METRIC.md](METRIC.md)). Sau khi chuẩn hoá phải ra **đúng một từ**, và không trùng
  nhau.
- `distractor`: keyword "mồi", có trong danh sách nhưng không ai nói. Model in ra nó là một lần bịa.
  Cờ này chỉ để người đọc biết, không dùng khi chấm.
- `entries: []` là hợp lệ: dataset chỉ đo WER.

## Ràng buộc

Chỉ những gì làm **crash giữa chừng** hoặc **làm sai số** mới bị chặn. Đặc điểm riêng của từng bộ chỉ
được in thành ghi chú.

| Chặn (lỗi) | Chỉ ghi chú |
|---|---|
| JSON hỏng; thiếu cột bắt buộc, sai thứ tự, cột lạ | số mẫu mỗi nhóm |
| `id` trùng; `data_class` rỗng hoặc bằng `all` | mẫu có `ref` rỗng: mọi từ model in ra ở đó đều tính là lỗi |
| audio thiếu, không đọc được (vd. file 0 byte), không phải 16 kHz mono PCM 16-bit | không mẫu nào có keyword: chỉ WER có nghĩa |
| `ref` chưa chuẩn hoá | cờ `distractor` lệch với dataset (keyword "mồi" mà có người nói, hoặc ngược lại) |
| `spoken_form` khác dãy keyword trong `ref`; keyword trong `spoken_form` không có trong `hotwords.yaml` | canonical không có dạng 2–6 ký tự A-Z/0-9 (không phải từ viết tắt) |
| `hotwords.yaml`: canonical rỗng, không ra đúng một từ, hoặc trùng nhau; `distractor` không phải true/false | |

## Thêm một dataset

1. Tạo một thư mục trong `datasets/` (thư mục này không lên git):
   - các file audio WAV 16 kHz mono PCM 16-bit;
   - `manifest.jsonl`: mỗi dòng một mẫu, cột theo bảng ở trên. `ref` chuẩn hoá bằng
     `scoring.normalize()` cho chắc;
   - `hotwords.yaml`: danh sách keyword, hoặc `entries: []` nếu chỉ đo WER.

   Không sửa harness.
2. Kiểm tra:
   ```bash
   python run.py --manifest datasets/<tên>/manifest.jsonl --check_data
   python run.py --manifest datasets/<tên>/manifest.jsonl --model zipformer-30m --output /tmp/smoke
   ```
3. Viết `datasets/<tên>/README.md`: nguồn, số mẫu, cách dựng manifest, điều cần lưu ý khi đọc kết quả.
