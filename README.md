# ChemLit RAG

Вопросы к химическим статьям: система ищет фрагменты и отвечает со ссылкой на документ `[n]`. Если ответа
в найденных документах нет, она отвечает ровно «The answer is not in the documents.»

Модель Qwen3.5-4B дообучена QLoRA в формате RAFT. LoRA здесь учит не химии, а **поведению**: найти нужный
документ среди отвлекающих, коротко ответить со ссылкой или отказаться. Знания модель получает из RAG.

- **Данные:** ChemLit-QA (LIAC EPFL, MIT) и PDF-статьи пользователя.
- **Хранилище:** PostgreSQL 17 + pgvector со слоями raw → cleaned → features → enriched и журналом serving.
- **Поиск:** BM25 + Qwen3-Embedding-0.6B (RRF), затем переранжирование bge-reranker-v2-m3.
- **Сервис:** FastAPI + Vue, всё в Docker на одной GPU с 8 ГБ памяти.

Полный отчёт: [docs/report.pdf](docs/report.pdf); ноутбук, из которого он собран: [notebooks/report.ipynb](notebooks/report.ipynb).

![Архитектура](docs/architecture.png)

## Результаты

Тестовая выборка ChemLit-QA, 197 вопросов. Режим oracle: золотой фрагмент и 3 отвлекающих, в 35 вопросах
золотого фрагмента нет. P-value - точный тест Макнемара.

| | Qwen3.5-4B | 4B + LoRA | Qwen3.5-9B | 9B + LoRA |
|---|---|---|---|---|
| Верный отказ, когда ответа нет | 0,57 | **0,86** (p = 0,002) | 0,37 | **0,91** (p < 0,001) |
| Ответ в требуемом формате | 0,82 | **1,00** | 0,93 | **1,00** |
| Ссылка на золотой документ | 0,90 | **0,98** (p = 0,008) | 0,91 | **0,97** (p = 0,035) |
| Верно по оценке судьи (DeepSeek) | 0,80 | 0,78 (p = 0,74) | 0,84 | 0,82 (p = 0,71) |
| Слов в ответе (эталон ≈ 21) | 37 | 19 | 33 | 20 |
| Секунд на ответ | 4,6 | 4,4 | 8,7 | 15,6 |

Поиск: recall@1 = 0,914 и recall@3 = 0,990 у гибрида с переранжированием, у BM25 — 0,838 и 0,959.

**Вывод.** LoRA значимо улучшает отказы, формат и цитирование, а верность ответов не меняет: знаний
дообучение не добавляет. 4B + LoRA значимо не уступает 9B + LoRA и работает в 3,6 раза быстрее, поэтому
в сервисе используется 4B.

## Запуск

Нужны Docker с поддержкой GPU (NVIDIA, на Windows — Docker Desktop с WSL2) и около 15 ГБ места под модели
в `models/`. Всё запускается в контейнерах:
- `db` — PostgreSQL + pgvector;
- `api` — FastAPI и интерфейс;
- `train` — образ с командами пайплайна. Код, данные, модели и `artifacts/` подключаются в него из папки проекта.

### Первый запуск

```bash
cp .env.example .env                                         # JUDGE_* нужны только для офлайн-оценки судьёй
docker compose build                                         # образ chemlit-rag: Python 3.14 + собранный Vue
docker compose up -d db                                      # база; схема создаётся из sql/schema.sql

docker compose run --rm --entrypoint download train          # ChemLit-QA → data/raw
docker compose run --rm -e EMBED_DEVICE=cuda --entrypoint etl train   # raw → cleaned → features (эмбеддинги)
```

Адаптер LoRA в git не хранится (~80 МБ). Положите готовую папку в `artifacts/adapters/Qwen3.5-4B-r16`
или обучите его (~1 ч на RTX 4060):

```bash
docker compose run --rm --entrypoint build-sft train         # примеры RAFT → data/processed/sft_*.jsonl
docker compose run --rm train --model Qwen/Qwen3.5-4B        # QLoRA → artifacts/adapters/Qwen3.5-4B-r16
```

Затем поднимите сервис командой `docker compose up -d api` и откройте http://localhost:8000.
- Swagger: http://localhost:8000/docs.
- Метрики Prometheus: `/metrics`.

При первом старте API скачивает модели (~13 ГБ) и прогревает их; после этого ответ занимает несколько секунд.
Без адаптера API работает с базовой моделью (`ADAPTER=` в окружении), а с пустым `MODEL_ID` — только поиск.

### Повторные запуски

Данные лежат в томе `pgdata`, модели — в `models/`, адаптер — в `artifacts/`. Поэтому скачивание,
ETL и обучение повторять не нужно:

```bash
docker compose up -d                       # db + api
docker compose up -d --build api           # после изменений в коде или интерфейсе
docker compose stop                        # остановить; docker compose down -v удалит и базу
```

### Эксперименты из отчёта (по желанию)

Эти команды пересчитывают файлы в `artifacts/`. Им нужна свободная GPU, поэтому сначала остановите API:
`docker compose stop api`. Команды можно запускать и локально: `uv sync`, затем `uv run <команда>`.

```bash
docker compose run --rm -e EMBED_DEVICE=cuda -e RERANK_DEVICE=cuda --entrypoint retrieval-eval train  # 4 метода поиска
docker compose run --rm --entrypoint retrieval-cv train      # подбор гиперпараметров поиска, 5-fold CV
docker compose run --rm --entrypoint evaluate train --model Qwen/Qwen3.5-4B --adapter Qwen3.5-4B-r16
uv run judge                                                 # LLM-судья (.env: JUDGE_API, JUDGE_MODEL, JUDGE_API_KEY)
uv run evaluate --report                                     # summary.csv и mcnemar.csv
uv run reindex                                               # перенарезать загруженные PDF после изменения очистки
```

## Структура

```
sql/schema.sql            слои raw / cleaned / features / enriched / serving, функции очистки
src/chemlit/
  data.py, etl.py         загрузка ChemLit-QA и ETL в PostgreSQL
  documents.py            разбор PDF (LiteParse + OCR), очистка, нарезка, reindex
  retrieval.py            BM25, векторный, гибридный поиск, переранжирование, оценка поиска
  raft.py, train.py       примеры RAFT и обучение QLoRA (TRL SFTTrainer)
  models.py, generate.py  4-битная загрузка, генерация, включение/выключение адаптера
  evaluate.py, judge.py   метрики, LLM-судья, тест Макнемара
  tuning.py               подбор гиперпараметров поиска с кросс-валидацией
  api.py                  FastAPI: /ask /search /documents (загрузка, удаление) /health /metrics, A/B, журнал
web/                      интерфейс Vue 3 + Vite (собирается в src/chemlit/static)
notebooks/report.ipynb    отчёт: требования, EDA, методология, результаты
docs/                     architecture.png, report.pdf, export_report.py
artifacts/                retrieval.json, eval/*.jsonl и сводки, demo/; адаптеры и чекпоинты не в git
tests/                    pytest
```

## Тесты

```bash
uv run pytest --cov=chemlit      # 67 тестов, покрытие 66 %
```

Тесты не требуют GPU и базы данных: модели, соединение и HTTP заменены заглушками.

## Лицензии и данные

ChemLit-QA распространяется под MIT, но исходные фрагменты препринтов в основном под CC BY-NC-ND.
Поэтому CSV датасета, кеш документов `artifacts/eval/cases__*.json`, веса моделей и `.env` в репозиторий
не попадают (см. `.gitignore`).
