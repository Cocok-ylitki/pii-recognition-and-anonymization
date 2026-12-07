# Замена имён и фамилий.
#
# Главная идея:
#   1) pymorphy3 смотрит слово: род, число, падеж
#   2) берём случайное другое имя/фамилию того же рода из списка
#   3) ставим эту замену в тот же падеж и число
#      «Ивану» → «Петру», а не «Пётр»
#
# Внутри одного вызова anon() одно и то же имя всегда заменяется одинаково
# (Иван / Ивану / Ивана → все формы одного нового имени).

import re

import pymorphy3
from faker.providers.person.en_US import Provider as EnPerson  # английские имена из Faker
from faker.providers.person.ru_RU import Provider as RuPerson  # русские имена из Faker

# Дополнительные списки имён/фамилий (поверх тех, что даёт Faker)
_EXTRA_MALE = ("Александр Алексей Андрей Антон Артём Борис Вадим Валентин Валерий Василий Виктор Виталий Владимир "
               "Владислав Всеволод Вячеслав Геннадий Георгий Глеб Григорий Даниил Денис Дмитрий Евгений Егор Иван "
               "Игорь Илья Кирилл Константин Леонид Максим Матвей Михаил Никита Николай Олег Павел Пётр Роман Руслан "
               "Сергей Станислав Степан Тимофей Фёдор Юрий Ярослав Анатолий Аркадий Лев Марат Рустам Ринат Тимур "
               "Эдуард Ильдар Азат Булат Артур Давид Семён Захар Назар Богдан Платон").split()
_EXTRA_FEMALE = ("Александра Алёна Алина Алла Анастасия Анна Антонина Валентина Валерия Варвара Вера Вероника Виктория "
                 "Галина Дарья Диана Евгения Екатерина Елена Елизавета Инна Ирина Кристина Ксения Лариса Лидия Любовь "
                 "Людмила Маргарита Марина Мария Милана Надежда Наталья Нина Оксана Олеся Ольга Полина Раиса Светлана "
                 "София Татьяна Тамара Ульяна Юлия Яна Эльвира Гульнара Рената Айгуль Зоя Лилия Регина").split()
_EXTRA_UNISEX = "Саша Женя Валя Шура Слава Паша".split()  # имена, которые бывают и мужскими, и женскими
_EXTRA_SURNAMES = ("Абрамов Агеев Александров Алексеев Андреев Антонов Артемьев Баранов Белов Беляев Богданов Борисов "
                   "Булгаков Васильев Виноградов Власов Волков Воробьёв Гаврилов Герасимов Голубев Горбунов Гусев "
                   "Давыдов Денисов Дорофеев Ермаков Жуков Зайцев Захаров Ильин Исаев Калинин Карпов Киселёв Климов "
                   "Ковалёв Комаров Крылов Лазарев Ларионов Логинов Лукин Макаров Маслов Мельников Миронов Мухин "
                   "Назаров Никитин Новиков Орлов Осипов Павлов Панов Пономарёв Рыбаков Савельев Селезнёв Сидоров "
                   "Скворцов Соболев Тарасов Тихонов Устинов Фомин Хохлов Цветков Чернов Шестаков Щербаков Юдин "
                   "Яковлев Ахметов Каримов Мартынов Зубков Бочаров Колесников Достоевский Толстой Чайковский "
                   "Ковальчук Кравчук Мельник Ткачук Левицкий Нечаев").split()
# Фамилии, которые НЕ склоняются: Шевченко, Черных, ...
_EXTRA_FIXED = ("Шевченко Коваленко Бондаренко Ткаченко Кравченко Петренко Мельниченко Савченко Гончаренко Лысенко "
                "Черных Седых Долгих Рыжих Белых Крепких Живаго Дурново").split()

# Окончания склоняемых фамилий во мн.ч. («Ивановых») — их нельзя путать с несклоняемыми «Черных»
_DECLINABLE_PLUR = ("овых", "евых", "ёвых", "иных", "ыных", "ских", "цких")

# Падежи pymorphy3: именительный, родительный, дательный, винительный, творительный, предложный
_CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")
# Редкие падежи сводим к обычным
_CASE_ALIAS = {"gen2": "gent", "acc2": "accs", "loc2": "loct", "voct": "nomn"}

_WORD = re.compile(r"[^\W\d_]+")   # вытаскивает слово из букв (без цифр)
_CYR = re.compile("[А-Яа-яЁё]")    # есть ли русские буквы
_LAT = re.compile("[A-Za-z]")      # есть ли латинские буквы
_TRIES = 300  # сколько попыток подобрать подходящую замену
_CLAUSE_BREAK = re.compile(r"[,;:.!?\n…]")
_AGREEMENT_PARTS = {"VERB", "ADJF", "ADJS", "PRTF", "PRTS"}
_PREPOSITION_CASE = {"о": "loct", "об": "loct", "обо": "loct", "к": "datv", "ко": "datv"}
_PRECEDING_PREPOSITION = re.compile(r"\b(о|об|обо|к|ко)[^\S\r\n]+\Z", re.IGNORECASE)


def _apply_case(src, new):
    # Копируем «стиль написания» с исходного слова на новое
    if len(src) > 1 and src.isupper():
        return new.upper()          # ИВАН → ПЁТР
    if src.islower():
        return new.lower()          # иван → пётр
    return new[:1].upper() + new[1:]  # Иван → Пётр


def _nomn_sing(morph, word, grammeme, gender):
    # Ищем разбор слова в виде «именительный падеж, единственное число».
    # Нужно, чтобы в пул попадали только нормальные словарные формы.
    low = word.lower()
    for p in morph.parse(low):
        t = p.tag
        if (grammeme in t and "sing" in t and "nomn" in t
                and gender in t and p.normal_form == low):
            return p
    return None  # слово в пул не берём


class _Pools:
    # Большие списки готовых имён/фамилий (уже разобранных pymorphy3).
    # Строятся один раз — это долго, поэтому лениво.

    def __init__(self, morph):
        def uniq(*seqs):
            return sorted({w for seq in seqs for w in seq if w.isalpha()})

        # Мужские / женские / унисекс имена
        self.male = [p for w in uniq(_EXTRA_MALE, RuPerson.first_names_male)
                     if (p := _nomn_sing(morph, w, "Name", "masc"))]
        self.female = [p for w in uniq(_EXTRA_FEMALE, RuPerson.first_names_female)
                       if (p := _nomn_sing(morph, w, "Name", "femn"))]
        self.unisex = [p for w in uniq(_EXTRA_UNISEX)
                       if (p := _nomn_sing(morph, w, "Name", "ms-f"))]

        # Склоняемые фамилии: отдельно мужской и женский пулы
        self.surn_masc, self.surn_femn = [], []
        for w in uniq(_EXTRA_SURNAMES, RuPerson.last_names_male):
            p = _nomn_sing(morph, w, "Surn", "masc")
            if p is None or "Fixd" in p.tag:
                continue
            self.surn_masc.append(p)
            f = p.inflect({"femn", "sing", "nomn"})
            if f is not None and "femn" in f.tag and f.word != p.word:
                self.surn_femn.append(p)

        # Несклоняемые фамилии
        self.surn_fixed = []
        for w in uniq(_EXTRA_FIXED):
            for p in morph.parse(w.lower()):
                if "Surn" in p.tag and ("Fixd" in p.tag or w.lower().endswith(("ых", "их"))):
                    self.surn_fixed.append(p)
                    break

        # Буквы для замены инициалов («И.» → «П.»)
        self.initials_ru = sorted({p.word[0].upper() for p in self.male + self.female})
        self.en_first = sorted(set(EnPerson.first_names_male) | set(EnPerson.first_names_female))
        self.en_last = sorted(set(EnPerson.last_names))


class NameAnonymizer:
    def __init__(self):
        self.morph = pymorphy3.MorphAnalyzer()
        self._pools = None

    @property
    def pools(self):
        if self._pools is None:
            self._pools = _Pools(self.morph)
        return self._pools

    def anonymize(self, value, label, rng, cache, gender_hint=None, *, left_context=""):
        preposition = _PRECEDING_PREPOSITION.search(left_context)
        case_hint = _PREPOSITION_CASE[preposition[1].lower()] if preposition else None
        parts = []
        cursor = 0
        for match in _WORD.finditer(value):
            word = self._word(match.group(), label, rng, cache, gender_hint, case_hint)
            if word is None:
                return None
            parts.extend((value[cursor:match.start()], word))
            cursor = match.end()
        parts.append(value[cursor:])
        return "".join(parts)

    def _word(self, w, label, rng, cache, gender_hint, case_hint):
        if len(w) == 1:
            return self._initial(w, label, rng, cache)
        if _CYR.search(w):
            new = self._ru(w, label, rng, cache, gender_hint, case_hint)
            return _apply_case(w, new) if new is not None else None
        if _LAT.search(w):
            return _apply_case(w, self._en(w, label, rng, cache))
        return None

    def _initial(self, w, label, rng, cache):
        if _CYR.search(w):
            letters = self.pools.initials_ru
        elif _LAT.search(w):
            letters = [chr(c) for c in range(65, 91)]  # A..Z
        else:
            return None
        key = (label, "initial", w.lower())
        if key not in cache:
            cache[key] = rng.choice([c for c in letters if c.lower() != w.lower()])
        new = cache[key]
        return new.lower() if w.islower() else new

    def contextual_genders(self, text, spans):
        """Уточняет род имени общего рода по явному согласованию в той же фразе."""
        names = {}
        evidence = {}
        for label, start, end in spans:
            word = text[start:end]
            if label != "NAME" or not _WORD.fullmatch(word) or not _CYR.search(word):
                continue
            name = next((p for p in self.morph.parse(word.lower())
                         if "Name" in p.tag and "ms-f" in p.tag), None)
            if name is None:
                continue
            lemma = name.normal_form
            names[start] = lemma
            if name.tag.case != "nomn" or name.tag.number != "sing":
                continue
            right = _WORD.findall(_CLAUSE_BREAK.split(text[end:end + 80], maxsplit=1)[0])
            left = _WORD.findall(_CLAUSE_BREAK.split(text[max(0, start - 80):start])[-1])
            for neighbor in right[:3] + list(reversed(left[-2:])):
                parsed = self.morph.parse(neighbor.lower())[0].tag
                if "Name" in parsed or "Surn" in parsed:
                    break
                if parsed.POS in _AGREEMENT_PARTS and parsed.gender in {"masc", "femn"}:
                    evidence.setdefault(lemma, set()).add(parsed.gender)
                    break
        return {start: next(iter(evidence[lemma])) for start, lemma in names.items()
                if len(evidence.get(lemma, ())) == 1}

    def _en(self, w, label, rng, cache):
        pool = self.pools.en_last if label == "SURNAME" else self.pools.en_first
        key = (label, "en", w.lower())
        if key not in cache:
            cache[key] = rng.choice([x for x in pool if x.lower() != w.lower()])
        return cache[key]

    @staticmethod
    def _reading(tag, low, label, fixed, gender_hint):
        case = _CASE_ALIAS.get(tag.case, tag.case) if tag.case else "nomn"
        if case not in _CASES:
            case = "nomn"
        number = "plur" if "plur" in tag else "sing"
        gender = next((g for g in ("femn", "masc", "ms-f") if g in tag), None)
        if gender is None:
            gender = "femn" if low.endswith(("а", "я")) else "masc"
        if label == "NAME" and gender == "ms-f" and gender_hint:
            gender = gender_hint
        if label == "SURNAME" and not fixed and (gender == "ms-f" or number == "plur"):
            gender = "masc"
        return gender, number, case

    def _ru(self, w, label, rng, cache, gender_hint, case_hint):
        low = w.lower()
        parses = self.morph.parse(low)

        target = "Name" if label == "NAME" else "Surn"
        cands = [p for p in parses if target in p.tag]
        if not cands:
            cands = [p for p in parses if "NOUN" in p.tag]

        sel = next((p for p in cands if "Fixd" not in p.tag),
                   cands[0] if cands else None)
        if case_hint and sel is not None and sel.tag.case != case_hint:
            # Предлог уточняет только доступную форму той же леммы и числа.
            matching = [p for p in cands if p.tag.case == case_hint
                        and p.normal_form == sel.normal_form and p.tag.number == sel.tag.number]
            if matching:
                cands = matching
                sel = cands[0]
        known = sel is not None and target in sel.tag
        if sel is None:
            sel = parses[0]
        tag = sel.tag
        if not tag.case or tag.number not in {"sing", "plur"}:
            return None

        fixed = label == "SURNAME" and (
            "Fixd" in tag
            or (low.endswith(("ых", "их")) and not low.endswith(_DECLINABLE_PLUR))
            or (known and "ms-f" in tag and "plur" not in tag)
        )
        top = self._reading(tag, low, label, fixed, gender_hint)

        readings = [top]
        for p in cands:
            if p is sel or p.score < 0.05 or ("Fixd" in p.tag) != ("Fixd" in tag):
                continue
            r = self._reading(p.tag, low, label, fixed, gender_hint)
            if r not in readings and r[1] == top[1] and (label == "SURNAME" or r[0] == top[0]):
                readings.append(r)

        canon = sel.normal_form
        if label == "SURNAME" and not fixed:
            m = sel.inflect({"masc", "sing", "nomn"})
            canon = m.word if m else canon
        key = (label, canon, "fixed" if fixed else top[0] if label == "NAME" else "std")

        entry = cache.get(key)
        if entry is None:
            entry = self._choose(label, readings, fixed, rng, low)
            if entry is None:
                return None
            cache[key] = entry

        return self._form(entry, label, *top, fixed)

    def _choose(self, label, readings, fixed, rng, original):
        P = self.pools
        top = readings[0]

        if label == "NAME":
            pool = {"masc": P.male, "femn": P.female, "ms-f": P.unisex}[top[0]]
        elif fixed:
            pool = P.surn_fixed
        elif any(r[0] == "femn" for r in readings):
            pool = P.surn_femn
        else:
            pool = P.surn_masc

        if not pool:
            return None
        for _ in range(_TRIES):
            entry = rng.choice(pool)
            forms = {self._form(entry, label, *r, fixed) for r in readings}
            if len(forms) == 1 and None not in forms and original not in forms:
                return entry

        for _ in range(_TRIES):
            entry = rng.choice(pool)
            form = self._form(entry, label, *top, fixed)
            if form is not None and form != original:
                return entry
        return None

    @staticmethod
    def _form(entry, label, gender, number, case, fixed):
        if fixed:
            return entry.word
        grams = {number, case}
        if label == "SURNAME" and number == "sing":
            grams.add(gender)
        form = entry.inflect(grams)
        return form.word if form is not None and grams <= form.tag.grammemes else None
