-- Data sources: where a knowledge base's documents come from and how they are
-- parsed and chunked. Their configuration may change; it takes effect on the
-- next sync.
CREATE TABLE data_sources (
    id                             uuid PRIMARY KEY,
    knowledge_base_id              uuid NOT NULL REFERENCES knowledge_bases (id),
    name                           text NOT NULL,
    description                    text,
    status                         text NOT NULL
        CHECK (status IN ('AVAILABLE', 'DELETING', 'DELETE_UNSUCCESSFUL')),
    -- The API's JSON shapes (Bedrock's), validated by the application.
    data_source_configuration      jsonb NOT NULL,
    vector_ingestion_configuration jsonb NOT NULL,
    data_deletion_policy           text NOT NULL CHECK (data_deletion_policy IN ('DELETE', 'RETAIN')),
    created_at                     timestamptz NOT NULL,
    updated_at                     timestamptz NOT NULL,
    CONSTRAINT data_sources_name_key UNIQUE (knowledge_base_id, name)
);
