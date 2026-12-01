"""Считает метрики BIO и совпадения символьных границ."""

import argparse
import json
from collections import Counter
from pathlib import Path
import sys
import time

from pdrec.recognizer import ATTRIBUTES, MODEL_DIR, PDRecognizer
from pdrec.tokenization import spans_to_bio, tokenize
from pdrec.experiment import fingerprints, ROOT

DATA = Path(__file__).resolve().parent / "data"
SOURCES = ("factrueval", "synthetic", "hand")
BIO_LABELS = tuple(f"{prefix}-{label}" for label in ATTRIBUTES for prefix in ("B", "I"))


def load_data(data_dir):
    for source in SOURCES:
        with (data_dir / f"{source}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def scores(tp, fp, fn):
    return dict(
        tp=tp, fp=fp, fn=fn, support=tp + fn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


class Quality:
    def __init__(self, labels=ATTRIBUTES):
        self.labels = labels
        self.tp, self.fp, self.fn = Counter(), Counter(), Counter()

    def update(self, gold, pred):
        gold, pred = set(gold), set(pred)
        self.tp.update(item[0] for item in gold & pred)
        self.fp.update(item[0] for item in pred - gold)
        self.fn.update(item[0] for item in gold - pred)

    def report(self):
        per_attribute = {
            a: scores(self.tp[a], self.fp[a], self.fn[a]) for a in self.labels
        }
        micro = scores(sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values()))
        present = [row for row in per_attribute.values() if row["support"]]
        macro, weighted = {}, {}
        for metric in ("precision", "recall", "f1"):
            macro[metric] = sum(row[metric] for row in present) / len(present) if present else 0.0
            weighted[metric] = (sum(row["support"] * row[metric] for row in present)
                                / micro["support"] if present else 0.0)
        return dict(per_attribute=per_attribute, micro=micro, macro=macro, weighted=weighted)


def indexed_bio(tags):
    for i, tag in enumerate(tags):
        if tag != "O":
            yield tag[2:], i, tag[0]


class CorpusEvaluation:
    def __init__(self):
        self.bio = Quality()
        self.bio_labels = Quality(BIO_LABELS)
        self.spans = Quality()
        self.texts = self.tokens = 0
        self.texts_with_attribute = Counter()
        self.errors = []

    def update(self, row, prediction):
        tokens = tokenize(row["text"])
        gold = set(map(tuple, row["spans"]))
        pred = set(prediction)
        self.texts += 1
        self.tokens += len(tokens)
        self.texts_with_attribute.update({s[0] for s in gold})
        gold_tags, pred_tags = spans_to_bio(tokens, gold), spans_to_bio(tokens, pred)
        self.bio.update(indexed_bio(gold_tags), indexed_bio(pred_tags))
        self.bio_labels.update(((tag, i) for i, tag in enumerate(gold_tags) if tag != "O"),
                               ((tag, i) for i, tag in enumerate(pred_tags) if tag != "O"))
        self.spans.update(gold, pred)
        if gold != pred:
            self.errors.append(dict(
                id=row["id"], source=row["source"],
                missed=sorted(gold - pred, key=lambda item: item[1]),
                extra=sorted(pred - gold, key=lambda item: item[1]),
            ))

    def report(self):
        return dict(
            texts=self.texts, tokens=self.tokens, texts_with_errors=len(self.errors),
            texts_with_attribute={a: self.texts_with_attribute[a] for a in ATTRIBUTES},
            bio=self.bio.report(), bio_labels=self.bio_labels.report(), exact_spans=self.spans.report(),
        )


def evaluate(recognizer, rows, progress=False):
    groups = {source: CorpusEvaluation() for source in (*SOURCES, "all")}
    predictions = []
    for start in range(0, len(rows), 24):
        batch = rows[start:start + 24]
        for row, prediction in zip(batch, recognizer.recognize_many([r["text"] for r in batch])):
            groups[row["source"]].update(row, prediction)
            groups["all"].update(row, prediction)
            predictions.append(dict(row, prediction=prediction))
        if progress:
            print(f"Обработано {start + len(batch)} из {len(rows)}", file=sys.stderr, flush=True)
    return {k: group.report() for k, group in groups.items()}, groups["all"].errors, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "metrics.json", help="Подробный отчёт в JSON")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/recognition.jsonl")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="Локальная папка модели")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным")

    started = time.perf_counter()
    recognizer = PDRecognizer(args.device, args.threads, model_dir=args.model_dir)
    report, errors, predictions = evaluate(recognizer, list(load_data(args.data_dir)), args.progress)
    bio = report["all"]["bio"]
    spans = report["all"]["exact_spans"]
    print(f"{'Атрибут':<12} {'Токены':>7} {'Спаны':>7} {'P BIO':>8} {'R BIO':>8}"
          f" {'F1 BIO':>8} {'F1 спанов':>10}")
    for attr in ATTRIBUTES:
        b, s = bio["per_attribute"][attr], spans["per_attribute"][attr]
        print(f"{attr:<12} {b['support']:7} {s['support']:7} {b['precision']:8.4f} {b['recall']:8.4f}"
              f" {b['f1']:8.4f} {s['f1']:10.4f}")
    for key in ("micro", "macro", "weighted"):
        print(f"{key:<12} {bio[key]['f1']:49.4f} {spans[key]['f1']:10.4f}")
    if args.output is not None:
        metadata = dict(fingerprints(args.data_dir, args.model_dir), seconds=time.perf_counter()-started,
                        python=sys.version.split()[0], torch=recognizer.torch.__version__,
                        transformers=__import__("transformers").__version__, device=args.device)
        detailed = dict(groups=report, errors=errors, metadata=metadata)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(detailed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        args.predictions.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in predictions),encoding="utf8")
        args.predictions.with_suffix(".meta.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
        strict=report["all"]["bio_labels"]
        print(f"BIO-классы раздельно: macro F1={strict['macro']['f1']:.4f}, weighted F1={strict['weighted']['f1']:.4f}")


if __name__ == "__main__":
    main()
