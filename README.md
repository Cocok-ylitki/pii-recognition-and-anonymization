# Распознавание и обезличивание ПДн

Курсовая работа, вариант 13. Программа находит и заменяет десять видов персональных данных в русскоязычном тексте.

## Запуск

Выполните из корня проекта в Git Bash на Windows. Для распознавания нужны локальные веса в папке `models/fio-rubert`. Если веса размещены через Git LFS, после клонирования выполните `git lfs pull`.

```bash
python -m venv venv
source ./venv/Scripts/activate
python -m pip install -r requirements.txt
python main.py --file demo.txt
```

Программа выводит JSON с обезличенным текстом и диапазонами `[TAG, START, END]` в исходной строке. Флаг `--recognize-only` выводит только найденные диапазоны, а `--mask` маскирует найденные ПДн звёздочками.

Хост URL сохраняется целиком. Имя или другой прямой идентификатор в хосте остаётся видимым в результате.

## Оценка качества

Для повторения эксперимента нужны корпус в `data` и веса для BERTScore в `models/semantic-rubert`. Запустите команды по порядку.

```bash
python evaluate.py --progress
python evaluate_semantics.py --progress
```

Метрики сохраняются в `metrics.json` и `semantic_metrics.json`. Скрипты сами создают папку `results` с построчными результатами.

Тесты запускаются командой `python -m unittest discover -s tests -q`. После расчёта метрик запустите `python tools/audit_results.py` для получения `results/validation.json`.
