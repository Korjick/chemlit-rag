-- Слои данных: raw (как в источнике) -> cleaned (очищено и без дублей) -> features (векторы для поиска)
-- -> enriched (представление для анализа). Выполняется при первом запуске контейнера PostgreSQL.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;

-- RAW: строки CSV ChemLit-QA без изменений
CREATE TABLE IF NOT EXISTS raw.chemlit_qa (
    id               text NOT NULL,
    split            text NOT NULL CHECK (split IN ('train', 'test')),
    chunk            text,
    reasoning_type   text,
    question         text,
    answer           text,
    difficulty       text,
    context          text,
    a_start_end      text,
    similar_chunks   text,  -- список Python в виде строки, как в источнике
    cluster_labels   text,
    keywords         text,
    chemistry_relevance text,
    answer_relevancy double precision,
    faithfulness     double precision,
    hallucination    double precision,
    question_faithfulness double precision,
    se_penalized     double precision,
    loaded_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (id, split)
);

-- RAW: похожие фрагменты, разобранные из similar_chunks (порядок как в источнике)
CREATE TABLE IF NOT EXISTS raw.similar_chunks (
    id       text NOT NULL,
    split    text NOT NULL,
    position int  NOT NULL,
    chunk    text NOT NULL,
    PRIMARY KEY (id, split, position)
);

-- RAW: PDF, загруженные пользователями через API, в виде Markdown после разбора LiteParse (OCRia-nano)
CREATE TABLE IF NOT EXISTS raw.documents (
    document_id text PRIMARY KEY,  -- md5 содержимого PDF
    filename    text NOT NULL,
    pages       int  NOT NULL,
    markdown    text NOT NULL,
    parse_seconds double precision,
    uploaded_at timestamptz NOT NULL DEFAULT now()
);

-- CLEANED: уникальные фрагменты текста; ключ — md5 нормализованного текста
CREATE TABLE IF NOT EXISTS cleaned.chunks (
    chunk_id text PRIMARY KEY,
    text     text NOT NULL,
    n_chars  int  NOT NULL,
    is_short boolean NOT NULL  -- меньше 200 символов: обрывки, в поиске участвуют, в EDA отмечаются
);
-- NULL — фрагмент из ChemLit-QA, иначе — из загруженного документа
ALTER TABLE cleaned.chunks ADD COLUMN IF NOT EXISTS
    document_id text REFERENCES raw.documents ON DELETE CASCADE;

-- CLEANED: вопросы с золотым фрагментом и отвлекающими фрагментами
CREATE TABLE IF NOT EXISTS cleaned.questions (
    question_id    text PRIMARY KEY,
    split          text NOT NULL,
    question       text NOT NULL,
    answer         text NOT NULL,
    context        text,
    reasoning_type text NOT NULL,
    difficulty     text NOT NULL CHECK (difficulty IN ('Easy', 'Medium', 'Hard')),
    gold_chunk_id  text NOT NULL REFERENCES cleaned.chunks,
    distractor_ids text[] NOT NULL
);

-- FEATURES: эмбеддинги фрагментов для векторного поиска
CREATE TABLE IF NOT EXISTS features.chunk_embeddings (
    chunk_id  text PRIMARY KEY REFERENCES cleaned.chunks ON DELETE CASCADE,
    model     text NOT NULL,
    embedding vector(1024) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chunk_embeddings_hnsw
    ON features.chunk_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE OR REPLACE FUNCTION cleaned.normalize(value text) RETURNS text
LANGUAGE sql IMMUTABLE AS $$ SELECT btrim(regexp_replace(value, '\s+', ' ', 'g')) $$;

-- context в источнике — строка со списком Python: ['цитата 1', 'цитата 2']. Склеиваем цитаты через пробел
CREATE OR REPLACE FUNCTION cleaned.unlist(value text) RETURNS text
LANGUAGE sql IMMUTABLE AS $$
    SELECT cleaned.normalize(regexp_replace(regexp_replace(value, '^\s*\[\s*[''"]|[''"]\s*\]\s*$', '', 'g'),
                                            '[''"]\s*,\s*[''"]', ' ', 'g'))
$$;

-- Пересобирает cleaned из raw: нормализует пробелы, убирает дубли фрагментов и вопросов, пустые значения
CREATE OR REPLACE FUNCTION cleaned.refresh() RETURNS TABLE (chunks bigint, questions bigint)
LANGUAGE plpgsql AS $$
BEGIN
    -- Фрагменты: ключ md5 текста, поэтому эмбеддинги не меняющихся фрагментов сохраняются
    TRUNCATE cleaned.questions;
    CREATE TEMP TABLE fresh ON COMMIT DROP AS
    SELECT DISTINCT ON (md5(t)) md5(t) AS chunk_id, t AS text
    FROM (SELECT cleaned.normalize(chunk) AS t FROM raw.chemlit_qa
          UNION ALL
          SELECT cleaned.normalize(chunk) FROM raw.similar_chunks) s
    WHERE t <> '';
    DELETE FROM cleaned.chunks c
    WHERE c.document_id IS NULL AND NOT EXISTS (SELECT 1 FROM fresh f WHERE f.chunk_id = c.chunk_id);
    INSERT INTO cleaned.chunks (chunk_id, text, n_chars, is_short)
    SELECT chunk_id, text, length(text), length(text) < 200 FROM fresh
    ON CONFLICT (chunk_id) DO NOTHING;

    INSERT INTO cleaned.questions
    SELECT DISTINCT ON (q.id)
           q.id, q.split, cleaned.normalize(q.question), cleaned.normalize(q.answer), cleaned.unlist(q.context),
           coalesce(nullif(q.reasoning_type, ''), 'Unknown'), q.difficulty,
           md5(cleaned.normalize(q.chunk)),
           coalesce((SELECT array_agg(DISTINCT md5(cleaned.normalize(s.chunk)))
                     FROM raw.similar_chunks s
                     WHERE s.id = q.id AND s.split = q.split
                       AND md5(cleaned.normalize(s.chunk)) <> md5(cleaned.normalize(q.chunk))), '{}')
    FROM raw.chemlit_qa q
    WHERE nullif(q.question, '') IS NOT NULL AND nullif(q.answer, '') IS NOT NULL
    ORDER BY q.id, q.split;

    RETURN QUERY SELECT (SELECT count(*) FROM cleaned.chunks), (SELECT count(*) FROM cleaned.questions);
END $$;

-- ENRICHED: вопросы с вычисляемыми признаками для анализа
CREATE OR REPLACE VIEW enriched.questions AS
SELECT q.*,
       c.text                          AS gold_chunk,
       length(q.question)              AS question_chars,
       length(q.answer)                AS answer_chars,
       cardinality(q.distractor_ids)   AS n_distractors,
       position(lower(left(q.context, 60)) IN lower(c.text)) > 0 AS context_in_chunk
FROM cleaned.questions q
JOIN cleaned.chunks c ON c.chunk_id = q.gold_chunk_id;

-- SERVING: журнал запросов к /ask — мониторинг (задержка, отказы, ссылки) и данные для A/B-теста base и LoRA
CREATE SCHEMA IF NOT EXISTS serving;
CREATE TABLE IF NOT EXISTS serving.requests (
    request_id   bigserial PRIMARY KEY,
    created_at   timestamptz NOT NULL DEFAULT now(),
    session_id   text,
    variant      text NOT NULL,  -- base или lora
    model        text NOT NULL,
    adapter      text,
    method       text NOT NULL,
    question     text NOT NULL,
    answer       text NOT NULL,
    chunk_ids    text[] NOT NULL,
    citations    int[] NOT NULL,
    refused      boolean NOT NULL,
    search_ms    double precision NOT NULL,
    generate_ms  double precision NOT NULL,
    feedback     smallint  -- оценка пользователя: 1 полезно, -1 нет
);
CREATE INDEX IF NOT EXISTS requests_created_at ON serving.requests (created_at);
