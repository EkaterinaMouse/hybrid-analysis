# Hybrid ML Studio

Desktop-приложение для гибридной модели классификации текста.

## Что умеет приложение

- загружает CSV/TSV-датасеты с колонками `label` и `text`;
- автоматически выбирает модель по размеру датасета:
  - `< threshold` → `Multinomial Naive Bayes`
  - `>= threshold` → `Logistic Regression`
- обучает модель без блокировки интерфейса;
- умеет генерировать большой демонстрационный датасет для переключения на Logistic Regression;
- показывает classification report, confusion matrix и top-features;
- выполняет одиночный и пакетный прогноз;
- экспортирует обученную модель в `.pkl`;
- содержит отдельную страницу с архитектурой приложения;
- основные рабочие панели интерфейса можно изменять по размеру.

## Структура проекта

```text
hybrid_ml_studio/
├── app.py
├── core/
│   ├── __init__.py
│   └── classifier.py
├── sample_data/
│   └── demo_small.tsv
├── assets/
├── ARCHITECTURE.md
├── requirements.txt
└── run.bat
```

## Быстрый запуск

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

или двойной клик по `run.bat`.

### Сборка исполняемого файла (.exe)

```bash
python -m pip install pyinstaller
python -m PyInstaller --noconfirm --onefile --windowed --name "Hybrid ML Studio" --add-data "assets;assets" --add-data "sample_data;sample_data" app.py
```

Готовый файл появится в папке `dist`.

## Формат данных

Минимум два столбца:

- `label` — бинарная метка (`0/1`, `ham/spam`, `спам/не спам` и т. п.)
- `text` — текст сообщения

Пример:

```text
label\ttext
0\tPlease confirm the meeting agenda.
1\tClick here to claim your free prize now!
```

## Как демонстрировать проект

1. Запустите приложение.
2. Нажмите **«Открыть демо»** для малого датасета или **«Большое демо»** для крупного.
3. При необходимости настройте порог и test size.
4. Затем нажмите **«Обучить модель»**.
5. Перейдите на вкладки **«Метрики»** и **«Предсказание»**.
6. На вкладке **«Архитектура»** доступна схема модулей приложения.

## Упаковка в .exe

При необходимости проект можно собрать в standalone-приложение:

```bash
pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed app.py
```

## Основа проекта

Приложение построено поверх исходной гибридной логики выбора модели и доработано для практической работы с датасетами и результатами.
