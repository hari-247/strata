CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS strata_edition (
    singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),
    sha256 text NOT NULL CHECK(length(sha256) = 64),
    pages integer NOT NULL CHECK(pages > 0),
    text_model text,
    figure_embedding_digest text,
    coverage jsonb NOT NULL,
    indexed_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS strata_passage (
    id text PRIMARY KEY CHECK(id ~ '^P[0-9]+$'),
    page integer NOT NULL CHECK(page > 0),
    chapter integer CHECK(chapter BETWEEN 1 AND 10),
    kind text NOT NULL CHECK(kind IN ('text', 'caption')),
    excerpt text NOT NULL,
    embedding vector(1024),
    search tsvector GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, excerpt)) STORED
);

CREATE TABLE IF NOT EXISTS strata_frontmatter (
    id text PRIMARY KEY,
    page integer NOT NULL UNIQUE CHECK(page IN (2, 3, 38)),
    excerpt text NOT NULL
);

CREATE TABLE IF NOT EXISTS strata_figure (
    id text PRIMARY KEY CHECK(id ~ '^V[0-9]+-[0-9]+$'),
    page integer NOT NULL CHECK(page > 0),
    caption text NOT NULL,
    label text NOT NULL,
    ocr text NOT NULL,
    box double precision[] NOT NULL CHECK(cardinality(box) = 4),
    embedding vector(384),
    search tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('simple'::regconfig, caption), 'A') ||
        setweight(to_tsvector('simple'::regconfig, ocr), 'D')
    ) STORED
);

CREATE INDEX IF NOT EXISTS strata_passage_search ON strata_passage USING gin(search) WHERE kind = 'text';
CREATE INDEX IF NOT EXISTS strata_passage_chapter ON strata_passage(chapter, page);
CREATE INDEX IF NOT EXISTS strata_figure_search ON strata_figure USING gin(search);
CREATE INDEX IF NOT EXISTS strata_figure_label ON strata_figure(label) WHERE label <> '';

CREATE TABLE IF NOT EXISTS strata_lexical_stats (
    term text PRIMARY KEY,
    documents integer NOT NULL CHECK(documents > 0)
);
ALTER TABLE strata_passage ADD COLUMN IF NOT EXISTS token_count integer
    GENERATED ALWAYS AS (regexp_count(excerpt, '[[:alnum:]]+')) STORED;
