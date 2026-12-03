# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A model-agnostic harness that benchmarks Vietnamese speech-to-text models on one shared dataset (90 samples, 30 per group: `vi`, `vi-en`, `vi-en-acro`) for an on-device virtual receptionist. Each model is only an entry in `registry.yaml`; evaluating a new model should not require changing harness code.

**The user's requirements document (OVERVIEW.md) and the theory comparison (COMPARE.md) are private and kept outside the repo; do not recreate them.** `docs/METRIC.md` is the authoritative description of how the requirements are implemented. Docs stay in Vietnamese (handover). Code docstrings, CLI help and messages are in English.

Target machine: **Kaggle T4**. `qwen3-asr-1.7b` is served by a company API on a LAN IP (`http://192.168.0.47:3979/transcribe_qwen3_asr`). It is unreachable from Kaggle; the adapter pings it on load and the harness skips the model (`unavailable`) instead of failing.

## Commands

```bash
python -m unittest discover -s tests -t .              # full suite (no GPU, no models, no dataset needed)
python -m unittest tests.test_scoring.KeywordTest      # one class
python -m unittest tests.test_harness.ControlTest.test_oracle_is_perfect
python run.py --manifest datasets/data/manifest.jsonl --check_data   # dataset + hotwords check only (every run does it first)
python scripts/download_models.py [--model NAME ...]   # fetch models (pinned HF commits) into the paths registry.yaml uses
python run.py --list
python run.py --manifest datasets/data/manifest.jsonl --model zipformer-30m --output /tmp/x    # quick real smoke test (~1 min)
python run.py --manifest M [--hotword_mode yes|no|both] [--warmup true|false] [--hotwords H] [--output DIR]
```

`run.py` and `harness.cli` call `cuda_env.ensure_process_env` to set `LD_LIBRARY_PATH` and re-exec before any CUDA library loads. Skipping it makes sherpa-onnx and CTranslate2 fall back to CPU silently. Model parameters are never CLI flags; they live in each model's `config` in `registry.yaml`.

## Architecture

Layers, calls only go downward: `run.py` → `harness/` (process, knows no backend) → `adapters/` (one file per runtime) → leaves (`scoring.py`, which imports nothing from the project, and `cuda_env.py`). `--manifest` is required (except `--list`); `--hotwords` defaults to the `hotwords.yaml` next to the manifest. `datasets/data/` holds the 90-sample dataset plus standalone tooling (`prepare_dataset.py`); the harness never imports it. The manifest/hotwords schema and the dataset-check rules are documented in `docs/DATASET.md` (single source). `datasets/datatest/` is a second, WER-only dataset provided privately by the company (mic recordings; `build_manifest.py` builds its manifest; `hotwords.yaml` has `entries: []`). `datasets/data/acronym_review.csv` is an archive of the human listening pass (readings, pron class); no code reads it.

How a run works:
- `harness/cli.py` runs `harness/dataset.py` on `--manifest` + `--hotwords` (any dataset in the format; errors stop the run, dataset-specific properties are only notes), validates the registry, then spawns one subprocess per model: `python -m harness.cli --single NAME --out PICKLE` plus the same flags. VmHWM only grows, and VRAM must not be shared between models.
- The child runs `runner.run_model` in order: `VramSampler.start` → `adapter.load` → warm-up (first `run.warmup_samples`, not recorded) → `off` pass → `on` pass. Resources come from the `on` pass (from `off` when `on` is not run).
- Load failures become `ModelResult.status`: `unavailable` (raised as `ModelUnavailable`), `load_failed` or `run_failed`. The parent continues with the next model and exits 1 only if no model was measured.
- There are **no gates**: they were removed on purpose.
- `harness/report.py` writes `summary.md` (5 tables: accuracy `off` whole/per group, accuracy `on` whole/per group, resources), `accuracy.csv`, `resource.csv`, `per_sample/` and `fingerprint.json`.

Adapter interface (`adapters/base.py`): `load(config)`, `open_session(hotwords, boost_level)`, `session.transcribe(segment) -> str`, `close()`, `weights_mb()`. `adapters/__init__.py` holds `FACTORIES` and `CONTRACTS`. `harness/registry.py` rejects unknown or missing keys, a bad `provider` or `hotword_case`, `hotword_score <= 0`, and a missing prompt.

The control adapters `oracle`, `dummy` and `boostable` live in `tests/controls.py` and are registered into `adapters.FACTORIES` only by the tests (`controls.register()`).

## Scoring rules (decided with the user; do not drift)

- **Canonical only.** A keyword counts only when its canonical form appears as a whole token after normalization (NFC, lowercase, punctuation → space). Spelled or phonetic forms are never credited, and `hotwords.yaml` holds only `canonical` + `distractor` (the old `variants` lists and the `hotword_form` knob were removed).
- **Per-sample sets.** `A` = canonicals of `hotwords.yaml` (distractors included) present in the output. `L` = the record's `spoken_form` (a list of canonical strings in order of appearance, repeats kept; order and repeats do not affect the score).
- **Micro averages only**: WER = ΣE/ΣN, Recall = Σ|A∩L|/Σ|L|, Precision = Σ|A∩L|/Σ|A|, FA/1k = Σ|A\L|/ΣN×1000, plus the raw TP and FA counts as columns (Σ|L| is a dataset constant stated once under each whole-dataset table; Σ|A| = TP + FA, so neither is a column).
- **Not reported:** FIR (it equals 1 − Precision), macro averages, KER, ΔRecall, WER quantiles.
- **Cell markers:** `—` = undefined, needs a look (e.g. Precision when Σ|A| = 0; the model stays in the table with a note). `n/a` = not applicable (Recall/Precision for groups whose labels hold no keyword).
- **`off` and `on` report the same four metrics with the same columns** (whole dataset + per group each). A model that did not run `on` (`hotword_enabled: false`) keeps its rows in the `on` tables with every cell `n/a`. Resources are measured on `on` (on `off` when `on` is not run; the `Measured on` column says which): precision, p50/p95 per-utterance latency, throughput = Σaudio/Σtime, peak_rss = VmHWM, per-process peak_vram, model_size.
- **Hotwords fed to decoders are canonical for every model.** `hotword_case` adapts casing to each vocab: zipformer and parakeet upper, chunkformer lower. sherpa-onnx silently ignores hotwords whose casing is absent from its BPE vocab.
- **Same decoder in `off` and `on`.** The CTC adapters use pyctcdecode beam search in both conditions, so the difference is the hotwords alone.
- **No canonical may equal an ordinary word in any label.** `AI` was removed for this reason. `harness/dataset.py` enforces it through one rule: `spoken_form` must equal the sequence of keyword tokens in `ref`.

## Manifest schema

Required fields first, in this order: `id`, `data_class`, `audio`, `ref`, `spoken_form`. Optional fields after, never read or checked by the harness: `annotation_status`, `keywords` (ViMedCSS `cs_terms_list`, incomplete; a possible future label source for English terms), `tags`, `source`, `audio_info`. Unknown fields are rejected by the dataset check. `ref` may be empty (nothing said). `data_class` is free text (not `all`).

## Gotchas

- In `hynt/Zipformer-30M-RNNT-6000h` the sherpa token table is the file named `config.json`; the download script saves it as `tokens.txt`.
- PhoWhisper runs via CTranslate2 converted with `quantization=float32` (`models/phowhisper-medium-ct2-fp32`, produced by the download script from `models/phowhisper-medium`).
- On a small local GPU (the dev laptop has a 2 GB MX450), the fp32 zipformer-291m and PhoWhisper OOM and are skipped as `load_failed`. To exercise them, copy the registry with `provider: cpu` and pass a small `--manifest` (audio paths may be absolute).
- `qwen3-asr-0.6b` runs locally (`adapters/qwen3_asr.py`, `Qwen/Qwen3-ASR-0.6B-hf`). `convert_to_fp32: true|false` picks fp32 or native bf16 and `dtype` must match (registry `dtype_flag` rule). bf16 works on sm_75 (T4/MX450) through fallback kernels: accuracy is fine, latency is not representative.
- Install order matters: `pip install -r requirements.txt`, then the `--no-deps` chunkformer line, then `pip install --no-deps nvidia-cuda-runtime-cu12==12.9.79` (sherpa-onnx's ORT 1.28 needs `cudaLibraryGetKernel`; torch pins 12.4.127, so it cannot live in the file), then uninstall torchvision. `cuda_env.py` finds `nvidia/*/lib` through the `nvidia` package, so it works with conda `site-packages` and Debian/Kaggle `dist-packages`. A cuda model with peak VRAM < 50 MB gets a "likely fell back to CPU" note.
- On Kaggle, `pip uninstall -y torchvision` after installing requirements: the image's torchvision does not match torch 2.6.0 and breaks every `transformers` import (`operator torchvision::nms does not exist`). The project never uses torchvision.
- The Qwen API contract was checked against the server's `/openapi.json` (2026-11-30): multipart `file` only (plus a `language` query, default `vi`), response key `transcript`. It has no context/hotword field, so `qwen3-asr-1.7b` has `hotword_enabled: false` and runs `off` only.
