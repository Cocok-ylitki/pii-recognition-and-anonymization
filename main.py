"""Распознаёт и синонимически обезличивает персональные данные."""

import argparse
import json
import sys
from pathlib import Path

from pdrec.anonymizer import Anonymizer, apply_replacements
from pdrec.recognizer import PDRecognizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("text", nargs="?", help="Текст в командной строке")
    inputs.add_argument("--file", type=Path, help="Текстовый файл в UTF-8")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recognize-only", action="store_true",
                        help="Вывести только список найденных атрибутов")
    mode.add_argument("--mask", action="store_true", help="Заменить найденные ПДн звёздочками")
    parser.add_argument("--output", type=Path, help="Сохранить JSON в файл UTF-8")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.file is not None:
        with args.file.open(encoding="utf-8-sig", newline="") as source:
            text = source.read()
    elif args.text is not None:
        text = args.text
    else:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", newline="")
        text = sys.stdin.read()
    spans = PDRecognizer(device=args.device).recognize(text)
    result = spans
    if not args.recognize_only:
        if args.mask:
            replacements = [(label, start, end, "*" * (end-start))
                            for label, start, end in spans]
        else:
            replacements = Anonymizer().replacements(text, spans)
        result = {
            "text": apply_replacements(text, replacements),
            "spans": [replacement[:3] for replacement in replacements],
        }
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf8")
    print(serialized)


if __name__ == "__main__":
    main()
