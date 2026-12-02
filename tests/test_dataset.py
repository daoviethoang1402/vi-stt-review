"""Dataset check (`harness/dataset.py`): schema, audio, the keyword-sequence rule, hotwords.

Built on synthetic records and audio, so it needs no real dataset. The shipped datasets
are also checked when they are present on disk.

    python -m unittest tests.test_dataset -v
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from harness import cli
from harness import dataset as ds

ROOT = Path(__file__).resolve().parent.parent
REAL = [ROOT / "datasets" / "data", ROOT / "datasets" / "datatest"]
VOCAB = {"hdl", "ldl", "nadh", "mti"}


def record(ref: str, spoken: list[str], **extra) -> dict:
    return {"id": "x", "data_class": "vi-en-acro", "audio": "ok.wav", "ref": ref, "spoken_form": spoken, **extra}


class DatasetCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        tone = (0.1 * np.sin(np.arange(1600) / 5)).astype("float32")
        sf.write(cls.dir / "ok.wav", tone, 16000, subtype="PCM_16")
        sf.write(cls.dir / "8k.wav", tone, 8000, subtype="PCM_16")
        sf.write(cls.dir / "stereo.wav", np.stack([tone, tone], axis=1), 16000, subtype="PCM_16")
        (cls.dir / "empty.wav").write_bytes(b"")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def errors(self, item: dict, vocab: set[str] = VOCAB) -> list[str]:
        return ds.check_record(item, vocab, self.dir)

    def write(self, records: list, entries: list[dict]) -> tuple[Path, Path]:
        manifest, hotwords = self.dir / "manifest.jsonl", self.dir / "hotwords.yaml"
        lines = [item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) for item in records]
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        hotwords.write_text(yaml.safe_dump({"entries": entries}), encoding="utf-8")
        return manifest, hotwords

    def test_valid_record(self) -> None:
        self.assertEqual(self.errors(record("hdl và ldl", ["HDL", "LDL"])), [])

    def test_keyword_sequence_must_match_ref(self) -> None:
        cases = {
            "ok": (record("hdl và ldl", ["HDL", "LDL"]), False),
            "repeat kept": (record("nadh rồi nadh", ["NADH", "NADH"]), False),
            "out of order": (record("hdl và ldl", ["LDL", "HDL"]), True),
            "missing repeat": (record("nadh rồi nadh", ["NADH"]), True),
            "extra": (record("hdl thôi", ["HDL", "LDL"]), True),
            "unannotated keyword token": (record("hdl và ldl", ["HDL"]), True),
        }
        for name, (item, broken) in cases.items():
            with self.subTest(case=name):
                errors = [e for e in self.errors(item) if "spoken_form" in e]
                self.assertEqual(bool(errors), broken, errors)

    def test_keyword_equal_to_an_ordinary_word_is_caught(self) -> None:
        errors = self.errors(record("ai đang nói", [], data_class="vi"), VOCAB | {"ai"})
        self.assertTrue(any("spoken_form" in e for e in errors))

    def test_schema(self) -> None:
        item = record("hdl", ["HDL"])
        self.assertTrue(any("must come first" in e for e in self.errors({"keywords": [], **item})))
        self.assertTrue(any("unknown field" in e for e in self.errors({**item, "ref_alt": []})))
        self.assertTrue(any("missing field" in e for e in self.errors({k: v for k, v in item.items() if k != "ref"})))
        self.assertTrue(any("reserved" in e for e in self.errors({**item, "data_class": "all"})))
        self.assertTrue(any("not normalized" in e for e in self.errors(record("HDL, rồi.", ["HDL"]))))

    def test_annotation_status_is_optional_and_unchecked(self) -> None:
        self.assertEqual(self.errors(record("hdl", ["HDL"])), [])
        self.assertEqual(self.errors(record("hdl", ["HDL"], annotation_status="anything")), [])

    def test_empty_ref_is_valid(self) -> None:
        self.assertEqual(self.errors(record("", [], data_class="vi")), [])

    def test_audio(self) -> None:
        for name, needle in {"missing.wav": "missing", "empty.wav": "unreadable",
                             "8k.wav": "8000 Hz", "stereo.wav": "2 ch"}.items():
            with self.subTest(audio=name):
                errors = self.errors(record("hdl", ["HDL"], audio=name))
                self.assertTrue(any(needle in e for e in errors), errors)

    def test_hotwords(self) -> None:
        doc = {"entries": [{"canonical": "MTI", "distractor": "yes"}, {"canonical": "a b"},
                           {"canonical": "mti"}, {"canonical": ""}]}
        errors = " ".join(ds.check_hotwords(doc)[0])
        for needle in ("`distractor` must be", "not a single token", "duplicated", "entry 4"):
            self.assertIn(needle, errors)
        self.assertTrue(ds.check_hotwords({"words": []})[0])

    def test_whole_check_errors_and_notes(self) -> None:
        good = record("hdl", ["HDL"], id="a")
        manifest, hotwords = self.write([good, {**good}, "{broken"], [{"canonical": "HDL"}])
        errors = " ".join(ds.check(manifest, hotwords).errors)
        self.assertIn("duplicate id", errors)
        self.assertIn("line 3: invalid JSON", errors)

        manifest, hotwords = self.write(
            [record("hdl", ["HDL"], id="a"), record("", [], id="b", data_class="vi")],
            [{"canonical": "HDL", "distractor": True}, {"canonical": "Setting"}])
        result = ds.check(manifest, hotwords)
        self.assertTrue(result.ok, result.errors)
        notes = " ".join(result.notes)
        for needle in ("vi 1, vi-en-acro 1", "1 sample(s) with an empty `ref`", "disagrees", "Setting"):
            self.assertIn(needle, notes)

    def test_cli_check_data_exit_code(self) -> None:
        manifest, hotwords = self.write([record("hdl", ["HDL"])], [{"canonical": "HDL"}])
        args = ["--check_data", "--manifest", str(manifest), "--hotwords", str(hotwords)]
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(args), 0)
        self.assertIn("passed", out.getvalue())
        manifest, hotwords = self.write([record("hdl", [])], [{"canonical": "HDL"}])
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(args), 1)
        self.assertIn("FAILED", out.getvalue())

    def test_shipped_datasets_pass(self) -> None:
        hotwords = ROOT / "datasets" / "data" / "hotwords.yaml"
        for folder in REAL:
            manifest = folder / "manifest.jsonl"
            if not (manifest.is_file() and hotwords.is_file()):
                continue  # datasets stay out of git
            with self.subTest(dataset=folder.name):
                result = ds.check(manifest, hotwords)
                self.assertEqual(result.errors, [])


if __name__ == "__main__":
    unittest.main()
