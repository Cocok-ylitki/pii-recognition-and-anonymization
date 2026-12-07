"""Проверяет корпус и все подстановки сохранённого эксперимента."""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import load_data
from pdrec.recognizer import ATTRIBUTES
from pdrec.validators import inn_ok,luhn_ok,snils_ok,passport_ok
from pdrec.anonymizer import apply_replacements
from pdrec.experiment import fingerprints,digest
from pdrec.tokenization import tokenize


def digits(value): return re.sub(r"[^0-9]","",value)


def main():
    rows=list(load_data(ROOT/"data")); counts=Counter(); sources={}; seen=set()
    for row in rows:
        assert row["id"] not in seen;seen.add(row["id"])
        last=0
        for label,a,b in sorted(row["spans"],key=lambda span:span[1]):
            assert label in ATTRIBUTES and type(a) is int and type(b) is int and last<=a<b<=len(row["text"])
            last=b;counts[label]+=1
        record=sources.setdefault(row["source"],dict(texts=0,tokens=0,entities=0))
        record["texts"]+=1;record["tokens"]+=len(tokenize(row["text"]));record["entities"]+=len(row["spans"])
    assert len(rows)>=100 and all(counts[label]>=50 for label in ATTRIBUTES)
    data=dict(texts=len(rows),entities=sum(counts.values()),by_attribute=dict(counts),sources=sources,
              training_sequences=sum(1 for _ in (ROOT/"data/train.jsonl").open(encoding="utf8")),
              validation_sequences=sum(1 for _ in (ROOT/"data/val.jsonl").open(encoding="utf8")))
    (ROOT/"results/dataset_manifest.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    transformed=[json.loads(line) for line in (ROOT/"results/anonymized_corpus.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(transformed)==len(rows)
    total = Counter()
    masked_fallbacks = Counter()
    unchanged = 0
    for source,row in zip(rows,transformed):
        assert row["id"]==source["id"] and row["original"]==source["text"]
        text=row["original"]; replacements=row["replacements"]
        assert apply_replacements(text,replacements)==row["synonym"]
        assert "*"*len(text)==row["mask_all"]
        assert apply_replacements(text,[(lab,a,b,"*"*(b-a)) for lab,a,b,_ in replacements])==row["mask_entities"]
        cache={};last=0
        for lab,a,b,value in replacements:
            assert last<=a<b<=len(text);last=b
            original=text[a:b];assert original!=value
            total[lab]+=1
            if value and set(value) == {"*"}:
                assert lab in {"NAME", "SURNAME"} and len(value) == b - a
                masked_fallbacks[lab] += 1
                continue
            d,n=digits(original),digits(value)
            if lab in {"INN","CARD","SNILS","PHONE","PASSPORT","MARRIAGE"}:
                assert re.sub(r"[0-9]","0",original)==re.sub(r"[0-9]","0",value)
                if lab=="INN": assert n[:4]==d[:4] and n[-(1 if len(d)==10 else 2):]==d[-(1 if len(d)==10 else 2):] and inn_ok(n)
                elif lab=="CARD": assert n[:6]==d[:6] and n[-4:]==d[-4:] and luhn_ok(n)
                elif lab=="SNILS": assert snils_ok(n)
                elif lab=="PHONE": assert n[:-7]==d[:-7]
                elif lab=="PASSPORT": assert n[:4]==d[:4] and passport_ok(n)
                elif lab=="MARRIAGE": assert n!="000000"
                series=original[:-6] if lab=="MARRIAGE" else ""
                key=(lab,series,d[-10:] if lab=="PHONE" else d)
                normalized=n[-10:] if lab=="PHONE" else n
                assert key not in cache or cache[key]==normalized
                cache[key]=normalized
            elif lab=="CADASTRAL":
                assert original.rsplit(":",1)[0]==value.rsplit(":",1)[0] and len(original)==len(value)
            elif lab=="URL":
                before=urlsplit(original if "://" in original else "//"+original)
                after=urlsplit(value if "://" in value else "//"+value)
                assert (before.scheme,before.hostname,before.port)==(after.scheme,after.hostname,after.port)
                assert not re.search(r"%(?![0-9a-fA-F]{2})",value)
        unchanged+=not bool(replacements)
    summary=json.loads((ROOT/"semantic_metrics.json").read_text(encoding="utf8"))
    assert dict(sorted(total.items()))==summary["replacements"]
    assert dict(sorted(masked_fallbacks.items())) == summary["masked_fallbacks"]
    expected=fingerprints(ROOT/"data",ROOT/"models/fio-rubert")
    assert all(summary["metadata"][key]==value for key,value in expected.items())
    assert summary["metadata"]["anonymization_code_sha256"]==digest([ROOT/"pdrec/anonymizer.py",ROOT/"pdrec/names.py"])
    report=dict(valid=True,texts=len(rows),unchanged_texts=unchanged,replacements=sum(total.values()),by_attribute=dict(total),
                masked_fallbacks=sum(masked_fallbacks.values()), masked_by_attribute=dict(masked_fallbacks),
                checks="changed values; morphology masks; structure; preserved parts; checksums; numeric repeats; output assembly; input hashes")
    (ROOT/"results/validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
