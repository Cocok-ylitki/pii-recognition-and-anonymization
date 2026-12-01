"""Контрольные суммы входов воспроизводимого эксперимента."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".txt"}


def digest(paths):
    result = hashlib.sha256()
    for path in paths:
        result.update(path.name.encode("utf8"))
        if path.suffix in _TEXT_SUFFIXES:
            # Git может хранить те же текстовые файлы с LF или CRLF.
            result.update(path.read_bytes().replace(b"\r\n", b"\n"))
            continue
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(block)
    return result.hexdigest()


def fingerprints(data_dir, model_dir):
    return {
        "dataset_sha256": digest([data_dir / f"{source}.jsonl"
                                  for source in ("factrueval", "synthetic", "hand")]),
        "recognizer_sha256": digest(sorted(p for p in Path(model_dir).iterdir() if p.is_file())),
        "recognition_code_sha256": digest([ROOT / "pdrec" / name for name in
                                           ("recognizer.py", "rules.py", "validators.py", "tokenization.py")]),
    }
