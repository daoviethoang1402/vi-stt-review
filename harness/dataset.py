"""Dataset check run before any model is loaded (`python run.py --manifest M --check_data` runs it alone).

It applies to any dataset in the harness format, not only the shipped one. Two levels:

- **errors** stop the run: anything that would crash a model mid-run or make a number wrong
  (schema, unreadable or wrongly formatted audio, an unnormalized `ref`, a `spoken_form`
  that disagrees with `ref`, a keyword that can never match).
- **notes** are printed and the run goes on: properties of one particular dataset
  (group sizes, empty references, `distractor` flags, non-acronym keywords).

Manifest record, one JSON object per line. The required fields come first, in this order;
the optional ones follow and are never read by the harness.

    required  id · data_class · audio · ref · spoken_form
    optional  annotation_status · keywords · tags · source · audio_info

`spoken_form` lists the keyword canonicals of the sample in order of appearance, repeats
kept. The central rule: it must equal the sequence of keyword tokens found in `ref`. That
single rule catches order, repeats, missing and extra keywords, and a keyword equal to an
ordinary word of the label (`AI` vs Vietnamese "ai").
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf
import yaml

from scoring import ALL, normalize

REQUIRED_FIELDS = ["id", "data_class", "audio", "ref", "spoken_form"]
OPTIONAL_FIELDS = ["annotation_status", "keywords", "tags", "source", "audio_info"]
#: sample rate, channels, subtype every audio file must have
AUDIO_FORMAT = (16000, 1, "PCM_16")
#: shape of the shipped keyword list (acronyms); another shape is only a note
ACRONYM_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{1,5}$")
#: at most this many errors are printed
MAX_PRINTED = 30


@dataclass
class DatasetCheck:
    records: list[dict] = field(default_factory=list)
    canonicals: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self, manifest: Path) -> str:
        if self.errors:
            lines = [f"Dataset check FAILED ({manifest}): {len(self.errors)} error(s)"]
            lines += [f"  - {error}" for error in self.errors[:MAX_PRINTED]]
            if len(self.errors) > MAX_PRINTED:
                lines.append(f"  ... and {len(self.errors) - MAX_PRINTED} more")
        else:
            spoken = sum(len(record["spoken_form"]) for record in self.records)
            lines = [f"Dataset check passed ({manifest}): {len(self.records)} samples, "
                     f"{spoken} labelled keyword occurrence(s), {len(self.canonicals)} keyword(s)"]
        lines += [f"  note: {note}" for note in self.notes]
        return "\n".join(lines)


def check_audio(path: Path) -> list[str]:
    if not path.is_file():
        return ["audio file missing"]
    try:
        info = sf.info(path)
    except (sf.LibsndfileError, RuntimeError) as error:
        return [f"audio unreadable ({path.stat().st_size} bytes): {error}"]
    found = (info.samplerate, info.channels, info.subtype)
    if found != AUDIO_FORMAT:
        return [f"audio is {found[0]} Hz / {found[1]} ch / {found[2]}, expected 16000 Hz mono PCM_16"]
    if not info.frames:
        return ["audio has no samples"]
    return []


def check_record(record: dict, vocab: set[str], data_dir: Path) -> list[str]:
    """Errors of one record. `vocab` = normalized canonicals."""
    if not isinstance(record, dict):
        return ["not a JSON object"]
    missing = [name for name in REQUIRED_FIELDS if name not in record]
    if missing:
        return [f"missing field(s) {missing}"]
    errors = []
    keys = list(record)
    unknown = [key for key in keys if key not in REQUIRED_FIELDS + OPTIONAL_FIELDS]
    if unknown:
        errors.append(f"unknown field(s) {unknown}")
    if keys[: len(REQUIRED_FIELDS)] != REQUIRED_FIELDS:
        errors.append(f"required fields must come first, in order {REQUIRED_FIELDS}")
    if not isinstance(record["id"], str) or not record["id"]:
        errors.append("`id` must be a non-empty string")
    data_class = record["data_class"]
    if not isinstance(data_class, str) or not data_class:
        errors.append("`data_class` must be a non-empty string")
    elif data_class == ALL:
        errors.append(f"`data_class` {ALL!r} is reserved for the whole-dataset row")
    if not isinstance(record["audio"], str) or not record["audio"]:
        errors.append("`audio` must be a path relative to the manifest folder")
    else:
        errors += check_audio(data_dir / record["audio"])

    ref = record["ref"]
    if not isinstance(ref, str):
        return errors + ["`ref` must be a string (empty when nothing is said)"]
    if normalize(ref) != ref:
        errors.append("`ref` is not normalized (NFC, lowercase, no punctuation, single spaces)")
    spoken = record["spoken_form"]
    if not isinstance(spoken, list) or not all(isinstance(item, str) for item in spoken):
        return errors + ["`spoken_form` must be a list of canonical strings"]
    unlisted = sorted({item for item in spoken if normalize(item) not in vocab})
    if unlisted:
        errors.append(f"`spoken_form` {unlisted} not in the keyword list (would never be scored)")
    in_ref = [token for token in ref.split() if token in vocab]
    if [normalize(item) for item in spoken] != in_ref:
        errors.append(
            f"`spoken_form` {spoken} != keyword tokens of `ref` in order {in_ref} "
            "(missing/extra/out-of-order keyword, or a keyword equal to an ordinary word)"
        )
    return errors


def check_hotwords(doc) -> tuple[list[str], list[str]]:
    """Errors of the keyword list, and its canonicals in file order."""
    entries = doc.get("entries") if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        return ["hotwords: expected a mapping with an `entries` list"], []
    errors, canonicals, seen = [], [], set()
    for index, entry in enumerate(entries, 1):
        canonical = entry.get("canonical") if isinstance(entry, dict) else None
        if not isinstance(canonical, str) or not canonical.strip():
            errors.append(f"hotwords entry {index}: `canonical` must be a non-empty string")
            continue
        surface = normalize(canonical)
        if len(surface.split()) != 1:
            errors.append(f"hotwords `{canonical}`: normalizes to {surface!r}, not a single token "
                          "(could never match)")
        elif surface in seen:
            errors.append(f"hotwords `{canonical}`: duplicated")
        seen.add(surface)
        if "distractor" in entry and not isinstance(entry["distractor"], bool):
            errors.append(f"hotwords `{canonical}`: `distractor` must be true or false")
        canonicals.append(canonical)
    return errors, canonicals


def _notes(records: list[dict], doc: dict, canonicals: list[str]) -> list[str]:
    notes = []
    groups = Counter(record["data_class"] for record in records)
    notes.append("samples per group: " + ", ".join(f"{name} {count}" for name, count in sorted(groups.items())))
    empty = sum(1 for record in records if not record["ref"])
    if empty:
        notes.append(f"{empty} sample(s) with an empty `ref`: every word a model prints there is an "
                     "insertion, and they add nothing to ΣN")
    if not any(record["spoken_form"] for record in records):
        notes.append("no sample labels a keyword: only WER and FA are meaningful (Recall is n/a)")
    else:
        spoken = {normalize(item) for record in records for item in record["spoken_form"]}
        flagged = [entry for entry in doc["entries"] if isinstance(entry.get("distractor"), bool)]
        wrong = sorted(entry["canonical"] for entry in flagged
                       if entry["distractor"] == (normalize(entry["canonical"]) in spoken))
        if wrong:
            notes.append(f"`distractor` flag disagrees with this dataset for {len(wrong)} keyword(s): "
                         + ", ".join(wrong))
    shaped = [canonical for canonical in canonicals if not ACRONYM_PATTERN.match(canonical)]
    if shaped:
        notes.append(f"{len(shaped)} keyword(s) are not 2–6 chars A-Z/0-9: " + ", ".join(shaped))
    return notes


def _load_records(manifest: Path, errors: list[str]) -> list:
    records = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            errors.append(f"manifest line {number}: invalid JSON ({error.msg})")
    return records


def check(manifest: Path, hotwords: Path) -> DatasetCheck:
    """Check a manifest (audio paths relative to its folder) and its keyword list."""
    result = DatasetCheck()
    for path in (manifest, hotwords):
        if not Path(path).is_file():
            result.errors.append(f"{path}: file not found")
    if result.errors:
        return result

    try:
        doc = yaml.safe_load(Path(hotwords).read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        doc = None
        result.errors.append(f"hotwords: invalid YAML ({error})")
    hotword_errors, result.canonicals = check_hotwords(doc)
    result.errors += hotword_errors
    vocab = {normalize(canonical) for canonical in result.canonicals}

    records = _load_records(Path(manifest), result.errors)
    if not records and not result.errors:
        result.errors.append("manifest holds no sample")
    data_dir = Path(manifest).resolve().parent
    ids = Counter(record.get("id") for record in records if isinstance(record, dict))
    result.errors += [f"{sample}: duplicate id ({count}×)" for sample, count in ids.items()
                      if count > 1 and isinstance(sample, str)]
    for index, record in enumerate(records, 1):
        label = record.get("id") if isinstance(record, dict) and record.get("id") else f"record {index}"
        result.errors += [f"{label}: {error}" for error in check_record(record, vocab, data_dir)]

    result.records = records
    if not result.errors:
        result.notes = _notes(records, doc, result.canonicals)
    return result
