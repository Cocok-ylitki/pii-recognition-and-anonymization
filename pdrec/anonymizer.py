"""Подстановка ПДн по непересекающимся границам исходного текста."""

import random
import re
from string import ascii_lowercase, ascii_uppercase, digits

from .names import NameAnonymizer
from .validators import inn_ok, luhn_ok, snils_check


_DIGIT = re.compile(r"[0-9]")
_NAME_LETTER = re.compile(r"[A-Za-zА-Яа-яЁё]")
_URL = re.compile(r"((?:(?:https?|ftp)://)?[^/?#]+)(.*)", re.IGNORECASE)
_URL_CHAR = re.compile(r"%[0-9a-fA-F]{2}|[^\W_]", re.UNICODE)
_URL_QUERY_KEYS = {"id", "pin", "q", "x", "z"}
_MARRIAGE_SERIES = re.compile(r"([IVXLCDM]+)[ \t\u00a0\u202f]*[-–—][ \t\u00a0\u202f]*([А-ЯЁ]{2})")
_NUMERIC = {"INN", "CARD", "PHONE", "PASSPORT", "SNILS", "MARRIAGE", "CADASTRAL"}


def _digits(rng, width):
    return f"{rng.randrange(10 ** width):0{width}d}"


def _new_number(label, original, rng):
    for _ in range(10_000):
        if label == "INN":
            check_width = 1 if len(original) == 10 else 2
            result = original[:4] + _digits(rng, len(original) - 4 - check_width) + original[-check_width:]
            if not inn_ok(result) or len(set(result)) == 1:
                continue
        elif label == "CARD":
            middle = _digits(rng, len(original) - 11)
            result = next(original[:6] + middle + digit + original[-4:]
                          for digit in "0123456789"
                          if luhn_ok(original[:6] + middle + digit + original[-4:]))
            if len(set(result)) == 1:
                continue
        elif label == "SNILS":
            number = f"{rng.randrange(1_001_999, 1_000_000_000):09d}"
            result = number + f"{snils_check(number):02d}"
        elif label in {"PASSPORT", "MARRIAGE"}:
            prefix = original[:4] if label == "PASSPORT" else ""
            result = prefix + f"{rng.randrange(1, 1_000_000):06d}"
        else:  # PHONE
            result = original[:3] + _digits(rng, 7)
        if result != original:
            return result
    raise ValueError(f"Не удалось подобрать замену для {label}")


def _anonymize_url(value, rng):
    origin, tail = _URL.fullmatch(value).groups()
    path_query, hash_mark, fragment = tail.partition("#")
    path, question, query = path_query.partition("?")

    def choose(match, different=False):
        char = match.group()
        encoded = char.startswith("%")
        if encoded:
            char = chr(int(char[1:], 16))
            alphabet = ascii_lowercase
        elif char.isdecimal():
            alphabet = digits
        else:
            alphabet = ascii_uppercase if char.isupper() else ascii_lowercase
        if different:
            alphabet = alphabet.replace(char, "")
        replacement = rng.choice(alphabet)
        return f"%{ord(replacement):02X}" if encoded else replacement

    new_path = _URL_CHAR.sub(choose, path)
    items = []
    replaced_keys = {}
    for item in query.split("&"):
        key, equal, val = item.partition("=")
        if not equal or key.lower() not in _URL_QUERY_KEYS:
            if key not in replaced_keys:
                replaced_keys[key] = _URL_CHAR.sub(lambda match: choose(match, different=True), key)
            key = replaced_keys[key]
        items.append(key + equal + _URL_CHAR.sub(choose, val))
    suffix = question + "&".join(items) + hash_mark + _URL_CHAR.sub(choose, fragment)
    if new_path + suffix == tail:
        new_path = new_path.rstrip("/") + "/" + _digits(rng, 8)
    return origin + new_path + suffix


def apply_replacements(text, replacements):
    """Собирает результат из исходных диапазонов и новых значений."""
    parts = []
    cursor = 0
    for _, start, end, new_value in replacements:
        parts.extend((text[cursor:start], new_value))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


class Anonymizer:
    """Генерирует согласованные замены в пределах одного входного текста."""

    def __init__(self, rng=None):
        self.rng = random.SystemRandom() if rng is None else rng
        self.names = NameAnonymizer()

    def replacements(self, text, spans):
        """Возвращает (тип, начало, конец, новое значение) для каждого спана."""
        if not isinstance(text, str):
            raise TypeError("Исходный текст должен быть строкой")
        spans = list(spans)
        for span in spans:
            if not isinstance(span, (tuple, list)) or len(span) != 3:
                raise ValueError("Атрибут задаётся тройкой [тип, начало, конец]")
            label, start, end = span
            if not isinstance(label, str) or type(start) is not int or type(end) is not int:
                raise ValueError("Тип атрибута должен быть строкой, границы — целыми числами")
        spans = sorted(spans, key=lambda span: span[1])
        last_end = 0
        for label, start, end in spans:
            if type(start) is not int or type(end) is not int or not 0 <= last_end <= start < end <= len(text):
                raise ValueError(f"Некорректный или пересекающийся диапазон [{start}, {end})")
            if label not in _NUMERIC and label not in {"NAME", "SURNAME", "URL"}:
                raise ValueError(f"Неизвестный тип атрибута: {label}")
            last_end = end

        gender = self.names.contextual_genders(text, spans)
        cache = {}
        result = []
        for label, start, end in spans:
            original = text[start:end]
            if label in {"NAME", "SURNAME"}:
                # Модель может выделить дефис отдельным токеном имени.
                if not _NAME_LETTER.search(original):
                    continue
                new = self.names.anonymize(original, label, self.rng, cache, gender.get(start),
                                           left_context=text[max(0, start - 80):start])
                if new is None or new == original:
                    new = "*" * (end - start)
            else:
                new = self._structured(label, original, cache)
            if original == new:
                raise ValueError(f"Замена не изменила атрибут {label} в диапазоне [{start}, {end})")
            result.append((label, start, end, new))
        return result

    def anonymize(self, text, spans):
        return apply_replacements(text, self.replacements(text, spans))

    def _structured(self, label, value, cache):
        if label == "URL":
            key = (label, value)
            if key not in cache:
                cache[key] = _anonymize_url(value, self.rng)
            return cache[key]
        if label == "CADASTRAL":
            prefix, number = value.rsplit(":", 1)
            key = (label, value)
            if key not in cache:
                # Все числа той же длины, кроме исходного.
                other = (int(number) + self.rng.randrange(1, 10 ** len(number))) % (10 ** len(number))
                cache[key] = f"{prefix}:{other:0{len(number)}d}"
            return cache[key]

        digits = "".join(_DIGIT.findall(value))
        prefix = ""
        if label == "PHONE":
            # Префикс набора относится к записи, а не к ключу номера.
            prefix, digits = digits[:-10], digits[-10:]
        series = _MARRIAGE_SERIES.match(value).groups() if label == "MARRIAGE" else ()
        key = (label, series, digits)
        if key not in cache:
            cache[key] = _new_number(label, digits, self.rng)
        new_digits = iter(prefix + cache[key])
        return _DIGIT.sub(lambda _: next(new_digits), value)
