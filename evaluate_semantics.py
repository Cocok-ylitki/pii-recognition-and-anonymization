"""BERTScore для синонимической замены и двух вариантов маскирования."""

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from evaluate import DATA, SOURCES, load_data
from pdrec.anonymizer import Anonymizer, apply_replacements
from pdrec.recognizer import PDRecognizer
from pdrec.experiment import ROOT, fingerprints, digest

ENCODER = ROOT / "models" / "semantic-rubert"
METHODS = ("synonym", "mask_entities", "mask_all")
FRAGMENT_SIZE = 220


def fragments(text, replacements):
    """Общие границы для всех вариантов; разбиение только между сущностями."""
    start = previous = index = 0
    for match in re.finditer(r"\S+\s*", text):
        end = match.end()
        while index < len(replacements) and replacements[index][2] <= end:
            index += 1
        if index < len(replacements) and replacements[index][1] < end:
            continue
        if end - start > FRAGMENT_SIZE and previous > start:
            yield start, previous
            start = previous
        previous = end
    if start < len(text):
        yield start, len(text)


def versions(text, replacements):
    index = 0
    for start, end in fragments(text, replacements):
        relative = []
        while index < len(replacements) and replacements[index][2] <= end:
            tag, left, right, value = replacements[index]
            relative.append((tag, left - start, right - start, value))
            index += 1
        original = text[start:end]
        masked = [(tag, left, right, "*" * (right - left)) for tag, left, right, _ in relative]
        yield original, apply_replacements(original, relative), apply_replacements(original, masked), "*" * len(original)


class BERTScore:
    """Сопоставление токенов по BERTScore без IDF и рескейлинга."""

    def __init__(self, encoder, device, batch_size):
        self.tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
        self.model = AutoModel.from_pretrained(encoder, dtype=torch.float32, local_files_only=True).to(device).eval()
        self.device = device
        self.batch_size = batch_size

    @torch.inference_mode()
    def embed(self, strings):
        unique = list(dict.fromkeys(strings))
        tokenized = self.tokenizer(unique, return_special_tokens_mask=True, truncation=False)
        order = sorted(range(len(unique)), key=lambda i: len(tokenized["input_ids"][i]))
        if len(tokenized["input_ids"][order[-1]]) > self.model.config.max_position_embeddings:
            raise ValueError("Фрагмент не помещается в окно энкодера BERTScore")
        output = {}
        for start in range(0, len(order), self.batch_size):
            batch = order[start:start + self.batch_size]
            features = [{key: values[i] for key, values in tokenized.items()} for i in batch]
            encoded = self.tokenizer.pad(features, padding=True, return_tensors="pt").to(self.device)
            special = encoded.pop("special_tokens_mask")
            keep = encoded["attention_mask"].bool() & ~special.bool()
            hidden = self.model(**encoded).last_hidden_state
            for i, vectors, mask in zip(batch, hidden, keep):
                output[unique[i]] = F.normalize(vectors[mask], dim=-1)
        return output

    @staticmethod
    def compare(reference, candidate):
        if not reference.numel() or not candidate.numel():
            return (0.0, 0.0, 0.0)
        similarity = candidate @ reference.T
        p = similarity.max(dim=1).values.mean().item()
        r = similarity.max(dim=0).values.mean().item()
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score_corpus(scorer, pairs, documents, progress):
    totals = torch.zeros(len(documents), len(METHODS), 3, dtype=torch.float64)
    weights = torch.zeros(len(documents), dtype=torch.float64)
    step = scorer.batch_size * 2
    for start in range(0, len(pairs), step):
        batch = pairs[start:start + step]
        embeddings = scorer.embed(text for _, variants in batch for text in variants)
        for doc_index, (original, *candidates) in batch:
            anchor = embeddings[original]
            weight = len(anchor)
            weights[doc_index] += weight
            for i, candidate in enumerate(candidates):
                totals[doc_index, i] += torch.tensor(
                    scorer.compare(anchor, embeddings[candidate]), dtype=torch.float64
                ) * weight
        if progress:
            print(f"BERTScore: {start + len(batch)}/{len(pairs)} фрагментов", file=sys.stderr, flush=True)
    if (weights == 0).any():
        raise ValueError("В корпусе есть документ без содержательных токенов")
    per_doc = totals / weights[:, None, None]
    groups = {
        "all": list(range(len(documents))),
        "with_entities": [i for i, (_, found) in enumerate(documents) if found],
        **{source: [i for i, (group, _) in enumerate(documents) if group == source] for source in SOURCES},
    }
    groups_result = {name: {
        "texts": len(indices),
        "methods": dict(zip(METHODS, [
            dict(zip(("precision", "recall", "f1"), scores))
            for scores in per_doc[indices].mean(dim=0).tolist()
        ])),
    } for name, indices in groups.items() if indices}
    return groups_result, per_doc.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default=ENCODER, help="Модель Hugging Face или локальная папка")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "semantic_metrics.json")
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/recognition.jsonl")
    parser.add_argument("--texts-output", type=Path, default=ROOT / "results/anonymized_corpus.jsonl")
    parser.add_argument("--seed", type=int, default=1303)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("--batch-size и --threads должны быть положительными")
    torch.set_num_threads(args.threads)
    started = time.perf_counter()

    rows = list(load_data(args.data_dir))
    if not rows:
        parser.error("Тестовая выборка пуста")
    from pdrec.recognizer import MODEL_DIR
    inputs = fingerprints(args.data_dir, MODEL_DIR)
    if not args.predictions.exists():
        parser.error("Сначала выполните python evaluate.py для сохранения предсказаний")
    previous = json.loads(args.predictions.with_suffix(".meta.json").read_text(encoding="utf8"))
    if any(previous.get(key) != value for key, value in inputs.items()):
        parser.error("Данные, код или веса изменились. Повторите python evaluate.py")
    cached = [json.loads(line) for line in args.predictions.read_text(encoding="utf8").splitlines()]
    if len(cached) != len(rows) or any(a["id"]!=b["id"] or a["text"]!=b["text"] for a,b in zip(rows,cached)):
        parser.error("Предсказания не соответствуют корпусу")
    anonymizer = Anonymizer(random.Random(args.seed))
    pairs, documents, examples, support, transformed = [], [], [], Counter(), []
    masked_fallbacks = Counter()
    skipped = 0
    for offset in range(0, len(rows), 24):
        batch = rows[offset:offset + 24]
        for row, cache_row in zip(batch, cached[offset:offset+len(batch)]):
            spans = cache_row["prediction"]
            original = row["text"]
            try:
                replacements = anonymizer.replacements(original, spans)
            except ValueError as error:
                raise ValueError(f"{row['id']}: {error}") from error
            doc_index = len(documents)
            pairs.extend((doc_index, values) for values in versions(original, replacements))
            documents.append((row["source"], bool(replacements)))
            skipped += len(spans) - len(replacements)
            support.update(item[0] for item in replacements)
            masked_fallbacks.update(tag for tag, a, b, value in replacements if value == "*" * (b - a))
            masked = [(tag,a,b,"*"*(b-a)) for tag,a,b,_ in replacements]
            transformed.append(dict(id=row["id"],source=row["source"],original=original,
                                    synonym=apply_replacements(original,replacements),
                                    mask_entities=apply_replacements(original,masked),mask_all="*"*len(original),
                                    spans=spans,replacements=replacements))
        if args.progress:
            print(f"Подготовлено {len(documents)}/{len(rows)} текстов", file=sys.stderr, flush=True)

    for original in ("Саша пришла домой.", "Женя подписал договор."):
        # Эти примеры фиксируют проверку механизма замены по известным границам имени
        end = original.index(" ")
        examples.append({"input": original,
                         "output": anonymizer.anonymize(original, [("NAME", 0, end)])})

    scorer = BERTScore(args.encoder, args.device, args.batch_size)
    scores, per_doc = score_corpus(scorer, pairs, documents, args.progress)
    encoder = Path(args.encoder)
    result = {
        "encoder": encoder.name if encoder.is_dir() else args.encoder,
        "encoder_layers": scorer.model.config.num_hidden_layers,
        "seed": args.seed,
        "device": args.device,
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
        "idf": False,
        "rescale_with_baseline": False,
        "fragment_size": FRAGMENT_SIZE,
        "fragments": len(pairs),
        "replacements": dict(sorted(support.items())),
        "masked_fallbacks": dict(sorted(masked_fallbacks.items())),
        "skipped_spans_without_letters": skipped,
        "groups": scores,
        "context_examples": examples,
        "metadata": dict(inputs, encoder_sha256=digest(sorted(p for p in encoder.iterdir() if p.is_file())),
                         anonymization_code_sha256=digest([ROOT/"pdrec/anonymizer.py", ROOT/"pdrec/names.py"]),
                         seconds=time.perf_counter()-started, python=sys.version.split()[0]),
        "aggregation": "reference-token-weighted mean of chunk P/R/F1 within document; macro mean over documents",
        "pdn_character_fraction": {source: sum(b-a for row in rows if row['source']==source for _,a,b in row['spans'])
                                   / sum(len(row['text']) for row in rows if row['source']==source) for source in SOURCES},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row, values in zip(transformed,per_doc):
        row["scores"]={method:dict(zip(("precision","recall","f1"),scores)) for method,scores in zip(METHODS,values)}
    args.texts_output.parent.mkdir(parents=True, exist_ok=True)
    args.texts_output.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in transformed),encoding="utf8")
    print(json.dumps(scores["all"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
