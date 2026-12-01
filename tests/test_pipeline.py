"""Регрессионные проверки распознавания и протокола оценки."""
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluate import CorpusEvaluation
from evaluate_semantics import BERTScore, versions
from pdrec.anonymizer import Anonymizer
from pdrec.experiment import digest
from pdrec.recognizer import normalize_name_spans
from pdrec.rules import find_structured, resolve_overlaps
from pdrec.tokenization import tokenize, spans_to_bio, bio_to_spans
from pdrec.validators import inn_ok, luhn_ok, snils_ok


class PipelineTests(unittest.TestCase):
    def test_unicode_roundtrip(self):
        text = "Ёлки: Анна-Мария."
        spans = [("NAME", 6, 16)]
        tokens = tokenize(text)
        self.assertEqual(bio_to_spans(tokens,spans_to_bio(tokens,spans)),spans)

    def test_hyphen_components_joined_without_joining_people(self):
        text = "Анна-Мария Иванова"
        found = [("NAME",0,4),("NAME",4,5),("NAME",5,10),("SURNAME",11,18)]
        self.assertEqual(normalize_name_spans(text,found),[("NAME",0,10),("SURNAME",11,18)])
        self.assertEqual(normalize_name_spans("Иванова-Петрова",[("SURNAME",0,8),("SURNAME",8,15)]),
                         [("SURNAME",0,15)])
        self.assertEqual(normalize_name_spans("Иван Анна",[("NAME",0,4),("NAME",5,9)]),
                         [("NAME",0,4),("NAME",5,9)])

    def test_url_wins_over_card(self):
        text = "https://portal.example/card/4111111111111111"
        self.assertEqual(resolve_overlaps(find_structured(text)),[("URL",0,len(text))])

    def test_checksum_errors_rejected(self):
        for value, validator in [("7707083893",inn_ok),("4111111111111111",luhn_ok),("11223344595",snils_ok)]:
            self.assertTrue(validator(value))
            self.assertFalse(validator(value[:-1]+str((int(value[-1])+1)%10)))

    def test_background_false_positive_is_penalized(self):
        q=CorpusEvaluation()
        q.update(dict(text="Иван пришёл",spans=[],id="a",source="hand"),[("NAME",0,4)])
        self.assertEqual(q.report()["bio"]["per_attribute"]["NAME"]["fp"],1)

    def test_bio_boundary_error_is_penalized(self):
        q=CorpusEvaluation()
        q.update(dict(text="Анна Мария",spans=[("NAME",0,10)],id="a",source="hand"),
                 [("NAME",0,4),("NAME",5,10)])
        labels=q.report()["bio_labels"]["per_attribute"]
        self.assertEqual(labels["B-NAME"]["fp"],1)
        self.assertEqual(labels["I-NAME"]["fn"],1)

    def test_semantic_compare_orientation_and_harmonic_mean(self):
        anchor=torch.tensor([[1.,0.],[0.,1.]])
        candidate=torch.tensor([[1.,0.]])
        p,r,f=BERTScore.compare(anchor,candidate)
        self.assertEqual((p,r),(1.,0.5))
        self.assertAlmostEqual(f,2/3)

    def test_text_fingerprint_matches_across_line_endings(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "recognizer.py"
            source.write_bytes(b"first\nsecond\n")
            expected = digest([source])
            source.write_bytes(b"first\r\nsecond\r\n")
            self.assertEqual(digest([source]), expected)
            source.write_bytes(b"first\r\nthird\r\n")
            self.assertNotEqual(digest([source]), expected)

    def test_fragment_whitespace_and_no_replacements(self):
        text="  начало "*70+"\nконец  "
        chunks=list(versions(text,[]))
        for i in range(3):
            self.assertEqual("".join(c[i] for c in chunks),text)
        self.assertEqual("".join(c[3] for c in chunks),"*"*len(text))

    def test_fresh_cache_per_call(self):
        anon=Anonymizer(random.Random(1303))
        text="7707083893"
        values={anon.anonymize(text,[("INN",0,10)]) for _ in range(25)}
        self.assertGreater(len(values),20)
        self.assertTrue(all(v[:4]==text[:4] and v[-1]==text[-1] and inn_ok(v) for v in values))

    def test_malformed_spans_have_clear_error(self):
        anon=Anonymizer(random.Random(1303))
        for spans in ([[]],[None],[("NAME",0)],[("NAME",True,4)],[("UNKNOWN",0,4)]):
            with self.assertRaises(ValueError):
                anon.anonymize("Иван",spans)
        with self.assertRaises(TypeError):
            anon.anonymize(None,[])


if __name__=="__main__": unittest.main()
