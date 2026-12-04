-- Sync jobs and the documents they find. Deleting a data source deletes both
-- (its chunks are the vector store's business).
CREATE TABLE ingestion_jobs (
    id                uuid PRIMARY KEY,
    knowledge_base_id uuid NOT NULL,
    data_source_id    uuid NOT NULL REFERENCES data_sources (id) ON DELETE CASCADE,
    status            text NOT NULL CHECK (status IN
        ('STARTING', 'IN_PROGRESS', 'COMPLETE', 'FAILED', 'STOPPING', 'STOPPED')),
    -- Bedrock's IngestionJobStatistics, as the API returns it.
    statistics        jsonb NOT NULL,
    failure_reasons   jsonb NOT NULL,
    started_at        timestamptz NOT NULL,
    updated_at        timestamptz NOT NULL
);

CREATE INDEX ingestion_jobs_by_data_source ON ingestion_jobs (data_source_id, started_at DESC);

-- One job at a time per data source.
CREATE UNIQUE INDEX ingestion_jobs_one_running ON ingestion_jobs (data_source_id)
    WHERE status IN ('STARTING', 'IN_PROGRESS', 'STOPPING');

CREATE TABLE documents (
    id                uuid PRIMARY KEY,
    knowledge_base_id uuid NOT NULL,
    data_source_id    uuid NOT NULL REFERENCES data_sources (id) ON DELETE CASCADE,
    uri               text NOT NULL,
    -- What the vector store holds: the source's version (S3 ETag) and the
    -- parsing and chunking configuration it was indexed with. Both NULL until
    -- the document is first indexed.
    source_version    text,
    config_hash       text,
    status            text NOT NULL CHECK (status IN
        ('STARTING', 'IN_PROGRESS', 'INDEXED', 'FAILED', 'DELETING', 'NOT_FOUND')),
    status_reason     text,
    -- The last job that found the document in the source, and what that job
    -- did with it (NULL while it works on it). A sync deletes the documents
    -- it did not find; job statistics are counted from these.
    last_job_id       uuid,
    last_outcome      text CHECK (last_outcome IN ('NEW', 'MODIFIED', 'UNCHANGED', 'FAILED')),
    updated_at        timestamptz NOT NULL,
    CONSTRAINT documents_uri_key UNIQUE (data_source_id, uri)
);

CREATE INDEX documents_by_last_job ON documents (last_job_id, last_outcome);
