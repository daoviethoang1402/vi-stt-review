"""Harness tests on the control adapters (no real model, no GPU, no real dataset), plus the CLI.

They run on a small synthetic dataset built at import time (`FIXTURE`), so a fresh clone
without `datasets/` can run them.

    python -m unittest tests.test_harness -v
"""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from adapters.base import BOOST_OFF, BOOST_ON
from harness import cli, dataset, report
from harness.runner import (
    STATUS_OK,
    STATUS_UNAVAILABLE,
    ModelSpec,
    RunContext,
    load_canonicals,
    load_manifest,
    run_model,
)
from scoring import ALL, Aggregate, by_group
from tests import controls

controls.register()

#: synthetic dataset: (data_class, ref, spoken_form); three groups like the real one,
#: keywords only in `vi-en-acro`, one repeated keyword and one acronym sample without any
FIXTURE = [
    ("vi", "hôm nay trời đẹp", []),
    ("vi", "tôi muốn gặp lễ tân", []),
    ("vi-en", "cuộc họp online lúc chín giờ", []),
    ("vi-en", "gửi email cho phòng kế toán", []),
    ("vi-en-acro", "chỉ số hdl và ldl đều ổn", ["HDL", "LDL"]),
    ("vi-en-acro", "nadh rồi lại nadh", ["NADH", "NADH"]),
    ("vi-en-acro", "kết quả xét nghiệm bình thường", []),
]
#: `WHO` is a distractor: in the list, never spoken
HOTWORDS = [{"canonical": c, "distractor": c == "WHO"} for c in ("HDL", "LDL", "NADH", "WHO")]

_TMP = tempfile.TemporaryDirectory()
DATA_DIR = Path(_TMP.name)


def _write_fixture() -> None:
    tone = (0.1 * np.sin(np.arange(8000) / 5)).astype("float32")
    lines = []
    for index, (data_class, ref, spoken) in enumerate(FIXTURE, 1):
        sample_id = f"{data_class}_{index:03d}"
        sf.write(DATA_DIR / f"{sample_id}.wav", tone, 16000, subtype="PCM_16")
        lines.append(json.dumps({"id": sample_id, "data_class": data_class, "audio": f"{sample_id}.wav",
                                 "ref": ref, "spoken_form": spoken}, ensure_ascii=False))
    (DATA_DIR / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DATA_DIR / "hotwords.yaml").write_text(yaml.safe_dump({"entries": HOTWORDS}), encoding="utf-8")


_write_fixture()
RECORDS = load_manifest(DATA_DIR / "manifest.jsonl")
CANONICALS = load_canonicals(DATA_DIR / "hotwords.yaml")


def spec(adapter: str, hotword_enabled: bool = True, **config) -> ModelSpec:
    return ModelSpec(name=adapter, adapter=adapter, dtype="fp32",
                     config={"adapter": adapter, "hotword_enabled": hotword_enabled, **config})


def context(**overrides) -> RunContext:
    values = dict(records=RECORDS, data_dir=DATA_DIR, canonicals=CANONICALS, warmup_samples=1, num_threads=1)
    return RunContext(**{**values, **overrides})


class FixtureTest(unittest.TestCase):
    def test_fixture_passes_the_dataset_check(self) -> None:
        self.assertEqual(dataset.check(DATA_DIR / "manifest.jsonl", DATA_DIR / "hotwords.yaml").errors, [])


class ControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = {name: run_model(spec(name), context()) for name in controls.CONTROLS}

    def test_oracle_is_perfect(self) -> None:
        result = self.results["oracle"]
        self.assertEqual(result.status, STATUS_OK)
        agg = Aggregate.of(result.levels[BOOST_ON])
        self.assertEqual((agg.wer, agg.recall, agg.precision, agg.fa), (0.0, 1.0, 1.0, 0))
        self.assertEqual(Aggregate.of(result.levels[BOOST_OFF]).wer, 0.0)

    def test_dummy_prints_no_keyword(self) -> None:
        result = self.results["dummy"]
        agg = Aggregate.of(result.levels[BOOST_ON])
        self.assertEqual((agg.wer, agg.a, agg.recall), (1.0, 0, 0.0))
        self.assertIsNone(agg.precision)
        self.assertTrue(any("Σ|A| = 0" in note for note in result.notes))

    def test_boostable_needs_hotwords_and_spelled_forms_never_count(self) -> None:
        result = self.results["boostable"]
        off, on = Aggregate.of(result.levels[BOOST_OFF]), Aggregate.of(result.levels[BOOST_ON])
        self.assertEqual((off.recall, on.recall), (0.0, 1.0))
        self.assertGreater(off.wer, on.wer)

    def test_only_the_acronym_group_has_label_keywords(self) -> None:
        groups = by_group(self.results["oracle"].levels[BOOST_ON])
        self.assertEqual(set(groups), {ALL, "vi", "vi-en", "vi-en-acro"})
        self.assertEqual((groups["vi"].l, groups["vi-en"].l), (0, 0))
        self.assertEqual(groups[ALL].l, groups["vi-en-acro"].l)

    def test_resource_is_measured_on_the_on_pass(self) -> None:
        resource = self.results["oracle"].resource
        self.assertEqual(resource["condition"], BOOST_ON)
        for key in ("precision", "latency_p50_ms", "latency_p95_ms", "throughput", "peak_rss_mb"):
            self.assertIn(key, resource)


class ConditionTest(unittest.TestCase):
    def test_hotword_choices(self) -> None:
        for conditions in ((BOOST_OFF,), (BOOST_ON,), (BOOST_OFF, BOOST_ON)):
            with self.subTest(conditions=conditions):
                result = run_model(spec("oracle"), context(conditions=conditions))
                self.assertEqual(tuple(result.levels), conditions)
                self.assertEqual(result.resource["condition"], conditions[-1])

    def test_disabled_hotword_skips_on(self) -> None:
        result = run_model(spec("oracle", hotword_enabled=False), context())
        self.assertEqual(list(result.levels), [BOOST_OFF])

    def test_unreachable_api_is_skipped_not_raised(self) -> None:
        model = spec("qwen3-asr-api", provider="remote", url="http://127.0.0.1:9/transcribe",
                     timeout_s=2, ping_attempts=2, hotword_prompt="{words}")
        result = run_model(model, context())
        self.assertEqual(result.status, STATUS_UNAVAILABLE)
        self.assertIn("unreachable after 2 attempt(s)", result.error)
        self.assertEqual(result.levels, {})


class ReportTest(unittest.TestCase):
    HEADINGS = (
        "## 1. Accuracy with hotwords off (`off`) — whole dataset",
        "## 2. Accuracy with hotwords off (`off`) — per data group",
        "## 3. Accuracy with hotwords on (`on`) — whole dataset",
        "## 4. Accuracy with hotwords on (`on`) — per data group",
        "## 5. Resource footprint",
    )

    @classmethod
    def setUpClass(cls) -> None:
        results = [run_model(spec(name), context()) for name in ("oracle", "dummy")]
        # a model whose backend takes no hotwords (like the Qwen API): `off` only
        no_hotword = run_model(spec("oracle", hotword_enabled=False), context())
        no_hotword.spec = ModelSpec(name="no-hotword", adapter="oracle", dtype="fp32", config=no_hotword.spec.config)
        fingerprint = {"timestamp": "t", "platform": "p", "num_threads": 1, "gpu": None,
                       "samples": len(RECORDS), "hotword_mode": "both"}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cls.summary = report.write_all([*results, no_hotword], fingerprint, out).read_text(encoding="utf-8")
            with (out / "accuracy.csv").open(encoding="utf-8") as handle:
                cls.csv_rows = list(csv.DictReader(handle))
            cls.files = {path.relative_to(out).as_posix() for path in out.rglob("*")}

    def section(self, number: int) -> str:
        start = self.HEADINGS[number - 1]
        rest = self.summary.split(start)[1]
        return rest.split("\n## ")[0]

    @staticmethod
    def row(section: str, prefix: str) -> str:
        return next(line for line in section.splitlines() if line.startswith(prefix))

    def test_five_tables_in_order(self) -> None:
        positions = [self.summary.index(heading) for heading in self.HEADINGS]
        self.assertEqual(positions, sorted(positions))

    def test_whole_dataset_tables_share_columns_and_formulas(self) -> None:
        labelled = sum(len(set(record["spoken_form"])) for record in RECORDS)
        for number in (1, 3):
            with self.subTest(table=number):
                table = self.section(number)
                self.assertIn("| Model | WER | Recall | Precision | FA/1k | TP | FA |", table)
                self.assertIn(f"Σ|L| = {labelled} labelled keywords", table)
                self.assertNotIn("Σ\\|A\\|", table)
                self.assertTrue(self.row(table, "| `oracle`").endswith(f"| {labelled} | 0 |"))
                self.assertIn("—", self.row(table, "| `dummy`"))

    def test_per_group_tables(self) -> None:
        for number in (2, 4):
            with self.subTest(table=number):
                table = self.section(number)
                self.assertIn("| Model | Group | WER | Recall | Precision | FA/1k | TP | FA |", table)
                self.assertEqual(self.row(table, "| `oracle` | `vi` |").count("n/a"), 2)

    def test_model_without_hotwords_is_measured_off_and_na_on(self) -> None:
        off_row = self.row(self.section(1), "| `no-hotword`")
        self.assertNotIn("n/a", off_row)
        on_row = self.row(self.section(3), "| `no-hotword`")
        self.assertEqual(on_row.count("n/a"), 6)
        group_rows = [line for line in self.section(4).splitlines() if line.startswith("| `no-hotword`")]
        self.assertEqual(len(group_rows), 3)
        self.assertTrue(all(line.count("n/a") == 6 for line in group_rows))
        self.assertTrue(self.row(self.section(5), "| `no-hotword`").endswith("| `off` |"))
        self.assertTrue(self.row(self.section(5), "| `oracle`").endswith("| `on` |"))

    def test_hotword_no_drops_the_on_tables(self) -> None:
        result = run_model(spec("oracle"), context(conditions=(BOOST_OFF,)))
        fingerprint = {"timestamp": "t", "platform": "p", "num_threads": 1, "gpu": None}
        with tempfile.TemporaryDirectory() as tmp:
            summary = report.write_all([result], fingerprint, Path(tmp)).read_text(encoding="utf-8")
        self.assertIn(self.HEADINGS[0], summary)
        self.assertNotIn("hotwords on", summary)
        self.assertIn("## 3. Resource footprint", summary)

    def test_csv_and_files(self) -> None:
        acro = [row for row in self.csv_rows if row["group"] == "vi-en-acro"]
        self.assertEqual({row["condition"] for row in acro}, {BOOST_OFF, BOOST_ON})
        self.assertTrue(all(row["recall"] and row["fa_per_1k"] for row in acro))
        self.assertTrue(all(row["recall"] == "" for row in self.csv_rows if row["group"] == "vi"))
        self.assertEqual({row["group"] for row in self.csv_rows}, {"all", "vi", "vi-en", "vi-en-acro"})
        self.assertLessEqual({"resource.csv", "per_sample/oracle.jsonl"}, self.files)


class CliTest(unittest.TestCase):
    def test_flags(self) -> None:
        args = cli.build_parser().parse_args([])
        self.assertEqual((args.model, args.hotword_mode, args.warmup, args.manifest, args.hotwords),
                         (None, "both", True, None, None))
        args = cli.build_parser().parse_args(["--warmup", "false", "--hotword_mode", "no", "--model", "a", "b"])
        self.assertEqual((args.model, args.hotword_mode, args.warmup), (["a", "b"], "no", False))

    def test_model_flag_without_names_is_an_error(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            cli.main(["--model"])
        self.assertEqual(caught.exception.code, 2)

    def test_list(self) -> None:
        self.assertEqual(cli.main(["--list"]), 0)

    def test_manifest_is_required(self) -> None:
        for argv in ([], ["--model", "oracle"], ["--check_data"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as caught:
                cli.main(argv)
            self.assertEqual(caught.exception.code, 2)

    def test_hotwords_default_to_the_manifest_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            manifest = Path(tmp) / "manifest.jsonl"
            manifest.write_text("")
            self.assertEqual(cli.main(["--check_data", "--manifest", str(manifest)]), 1)
        self.assertIn(str(Path(tmp) / "hotwords.yaml"), out.getvalue())


if __name__ == "__main__":
    unittest.main()
