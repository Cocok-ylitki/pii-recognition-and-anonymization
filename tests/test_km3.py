"""Проверки обезличивания КМ3 без загрузки модели распознавания."""

import random
import re
import unittest

from evaluate_semantics import versions
from pdrec.anonymizer import Anonymizer
from pdrec.rules import find_structured, resolve_overlaps
from pdrec.validators import inn_ok, luhn_ok, passport_ok, snils_ok


def digits(text):
    return "".join(re.findall(r"[0-9]", text))


class AnonymizationTests(unittest.TestCase):
    def setUp(self):
        self.anonymizer = Anonymizer(random.Random(1303))

    def replace(self, label, text):
        result = self.anonymizer.anonymize(text, [(label, 0, len(text))])
        self.assertNotEqual(result, text)
        return result

    def test_structured_attributes(self):
        for tag, value, prefix, suffix, validator in (
            ("INN", "500100732259", 4, 2, inn_ok),
            ("CARD", "4276 5500 1234 5677", 6, 4, luhn_ok),
            ("SNILS", "112-233-445 95", 0, 0, snils_ok),
            ("PASSPORT", "45 17 № 000894", 4, 0, passport_ok),
            ("PHONE", "+7 (495) 000-32-19", 4, 0, None),
            ("MARRIAGE", "IV-МР № 001894", 0, 0, None),
        ):
            with self.subTest(tag=tag):
                changed = self.replace(tag, value)
                self.assertEqual(re.sub(r"[0-9]", "0", changed), re.sub(r"[0-9]", "0", value))
                self.assertEqual(digits(changed)[:prefix], digits(value)[:prefix])
                if suffix:
                    self.assertEqual(digits(changed)[-suffix:], digits(value)[-suffix:])
                if validator:
                    self.assertTrue(validator(digits(changed)))
        self.assertEqual(self.replace("CADASTRAL", "50:09:0070611:917").rsplit(":", 1)[0],
                         "50:09:0070611")
        url = self.replace("URL", "https://portal.example/client/%CE?id=123&pin=42")
        self.assertRegex(url, r"^https://portal\.example/[a-z]+/%[0-9A-F]{2}\?id=\d{3}&pin=\d{2}$")
        self.assertTrue(self.replace("URL", "portal.example").startswith("portal.example/"))

    def test_url_query_without_equals_is_replaced(self):
        text = "https://portal.example/?ivan.petrov&x=abc&%61&z="
        spans = resolve_overlaps(find_structured(text))
        self.assertEqual(spans, [("URL", 0, len(text))])
        changed = self.anonymizer.anonymize(text, spans)
        self.assertRegex(changed, r"^https://portal\.example/\?[a-z]{4}\.[a-z]{6}&x=[a-z]{3}&%[0-9A-F]{2}&z=$")
        self.assertNotIn("ivan.petrov", changed)
        self.assertNotIn("%61", changed)

    def test_url_query_replaces_unknown_keys_consistently(self):
        text = "https://portal.example/?ivan.petrov=1&q=word&ivan.petrov=2"
        spans = resolve_overlaps(find_structured(text))
        self.assertEqual(spans, [("URL", 0, len(text))])
        changed = self.anonymizer.anonymize(text, spans)
        first, search, last = changed.split("?", 1)[1].split("&")
        key, value = first.split("=", 1)
        self.assertRegex(key, r"^[a-z]{4}\.[a-z]{6}$")
        self.assertNotEqual(key, "ivan.petrov")
        self.assertEqual(last.split("=")[0], key)
        self.assertRegex(value, r"^[0-9]$")
        self.assertTrue(search.startswith("q="))

    def test_invalid_snils_does_not_fall_back_to_phone(self):
        text = "СНИЛС 89512345678; телефон 89512345678; СНИЛС 89512345633."
        spans = resolve_overlaps(find_structured(text))
        self.assertEqual([(tag, text[start:end]) for tag, start, end in spans],
                         [("PHONE", "89512345678"), ("SNILS", "89512345633")])

    def test_marriage_certificate_without_context(self):
        number = "IV-МР № 001894"
        for text in (number, f"Номер на бланке {number}, экземпляр 2."):
            with self.subTest(text=text):
                start = text.index(number)
                end = start + len(number)
                spans = resolve_overlaps(find_structured(text))
                self.assertEqual(spans, [("MARRIAGE", start, end)])
                changed = self.anonymizer.anonymize(text, spans)
                self.assertRegex(changed[start:end], r"^IV-МР № [0-9]{6}$")
                self.assertNotIn("001894", changed)
        for text in ("IV-МР № 000000", "IV-МР 001894"):
            self.assertEqual(resolve_overlaps(find_structured(text)), [])

    def test_repeated_number_with_different_separators(self):
        left, right = "+7 (495) 000-32-19", "+74950003219"
        text = f"{left} / {right}"
        spans = [("PHONE", 0, len(left)), ("PHONE", len(left) + 3, len(text))]
        changed = self.anonymizer.anonymize(text, spans)
        a, b = changed.split(" / ")
        self.assertEqual(digits(a), digits(b))
        self.assertNotEqual(digits(a), digits(left))

    def test_repeated_phone_with_different_dialing_prefixes(self):
        numbers = ("(495) 000-32-19", "8 (495) 000-32-19", "+7 (495) 000-32-19")
        text = "Телефон " + ", ".join(numbers) + "."
        spans = resolve_overlaps(find_structured(text))
        self.assertEqual([(tag, text[start:end]) for tag, start, end in spans],
                         [("PHONE", number) for number in numbers])

        replacements = self.anonymizer.replacements(text, spans)
        local_number = digits(replacements[0][3])
        self.assertNotEqual(local_number, digits(numbers[0]))
        self.assertEqual(local_number[:3], "495")
        for original, (_, _, _, replacement) in zip(numbers, replacements, strict=True):
            with self.subTest(original=original):
                self.assertEqual(digits(replacement), digits(original)[:-10] + local_number)
                self.assertEqual(re.sub(r"[0-9]", "0", replacement), re.sub(r"[0-9]", "0", original))

    def test_gender_agreement_and_case_across_mentions(self):
        female = "Саша пришла домой. Саше выдали письмо."
        spans = [("NAME", 0, 4), ("NAME", female.index("Саше"), female.index("Саше") + 4)]
        result = self.anonymizer.replacements(female, spans)
        morph = self.anonymizer.names.morph
        first = {parse.normal_form for parse in morph.parse(result[0][3].lower())
                 if {"femn", "nomn", "Name"}.issubset(parse.tag.grammemes)}
        second = {parse.normal_form for parse in morph.parse(result[1][3].lower())
                  if {"femn", "datv", "Name"}.issubset(parse.tag.grammemes)}
        self.assertTrue(first & second)
        male = self.anonymizer.anonymize("Женя подписал договор.", [("NAME", 0, 4)]).split()[0]
        self.assertTrue(any({"masc", "nomn", "Name"}.issubset(p.tag.grammemes)
                            for p in morph.parse(male.lower())))

    def test_preposition_disambiguates_case_across_mentions(self):
        text = "Саша подписал договор. Саше выдали письмо. Мы говорили о Саше. Он споткнулся о Сашу."
        spans = [("NAME", m.start(), m.end()) for m in re.finditer(r"\bСаш[аеу]\b", text)]
        anonymizer = Anonymizer(random.Random(1303))
        self.assertEqual(anonymizer.anonymize(text, spans),
                         "Наркис подписал договор. Наркису выдали письмо. Мы говорили о Наркисе. "
                         "Он споткнулся о Наркиса.")

    def test_oblique_name_does_not_agree_with_another_subject(self):
        text = "У Саши была собака. Потом он ушёл."
        self.assertEqual(self.anonymizer.names.contextual_genders(text, [("NAME", 2, 6)]), {})
        result = self.anonymizer.replacements(text, [("NAME", 2, 6)])[0][3]
        morph = self.anonymizer.names.morph
        self.assertTrue(any({"Name", "ms-f", "gent"}.issubset(p.tag.grammemes)
                            for p in morph.parse(result.lower())))
        text = "Саша пришёл. У Саши была собака."
        start = text.index("Саши")
        spans = [("NAME", 0, 4), ("NAME", start, start + 4)]
        self.assertEqual(self.anonymizer.names.contextual_genders(text, spans), {0: "masc", start: "masc"})

    def test_fragment_boundaries_and_masks(self):
        text = "слово " * 35 + "Иванову Петрову " + "продолжение " * 30
        start = text.index("Иванову")
        end = start + len("Иванову Петрову")
        parts = list(versions(text, [("SURNAME", start, end, "Орлову")]))
        self.assertEqual("".join(p[0] for p in parts), text)
        self.assertEqual("".join(p[1] for p in parts), text[:start] + "Орлову" + text[end:])
        self.assertEqual("".join(p[2] for p in parts), text[:start] + "*" * (end - start) + text[end:])
        self.assertEqual("".join(p[3] for p in parts), "*" * len(text))

    def test_invalid_or_overlapping_spans(self):
        for spans in ([("NAME", 0, 100)], [("NAME", 0, 4), ("NAME", 1, 4)], [("NAME", 0.0, 4)]):
            with self.assertRaises(ValueError):
                self.anonymizer.anonymize("Иван", spans)

    def test_hyphen_marked_as_name_is_preserved(self):
        self.assertEqual(self.anonymizer.anonymize("Анна-Мария", [("NAME", 4, 5)]),
                         "Анна-Мария")

    def test_surname_uses_same_replacement_in_two_cases(self):
        text = "Иванов подписал заявление. Иванову выдали копию."
        spans = [("SURNAME", match.start(), match.end()) for match in re.finditer(r"\bИванову?\b", text)]
        anonymizer = Anonymizer(random.Random(1303))
        self.assertEqual(anonymizer.anonymize(text, spans),
                         "Капустин подписал заявление. Капустину выдали копию.")

    def test_name_without_case_is_masked_in_synonym_mode(self):
        text = "Хайди подписала договор."
        self.assertEqual(self.anonymizer.replacements(text, [("NAME", 0, 5)]),
                         [("NAME", 0, 5, "*****")])

    def test_hyphenated_surname_preserves_components_and_case(self):
        first, second = "Иванова-Петрова", "Ивановой-Петровой"
        text = f"{first} подписала договор. {second} выдали копию."
        start = text.index(second)
        spans = [("SURNAME", 0, len(first)), ("SURNAME", start, start + len(second))]
        a, b = [value.split("-") for _, _, _, value in self.anonymizer.replacements(text, spans)]
        self.assertEqual(len(a), 2)
        self.assertEqual(len(b), 2)
        self.assertNotEqual(a, first.split("-"))
        self.assertNotEqual(b, second.split("-"))
        morph = self.anonymizer.names.morph
        for nominative, dative in zip(a, b, strict=True):
            first_lemmas = {p.normal_form for p in morph.parse(nominative.lower())
                            if {"Surn", "femn", "nomn"}.issubset(p.tag.grammemes)}
            second_lemmas = {p.normal_form for p in morph.parse(dative.lower())
                             if {"Surn", "femn", "datv"}.issubset(p.tag.grammemes)}
            self.assertTrue(first_lemmas & second_lemmas)


if __name__ == "__main__":
    unittest.main()
