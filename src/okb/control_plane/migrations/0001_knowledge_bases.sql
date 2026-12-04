-- Knowledge bases. Chunks never live here: only configuration and state.
CREATE TABLE knowledge_bases (
    id                   uuid PRIMARY KEY,
    name                 text NOT NULL UNIQUE,
    description          text,
    -- Snapshot of the catalog entry at creation. Compared with the config at
    -- startup; immutable afterwards.
    embedding_model_id   text NOT NULL,
    embedding_model      text NOT NULL,
    embedding_dimensions integer NOT NULL CHECK (embedding_dimensions > 0),
    -- The user's table in the vector store and how its columns map.
    vector_store_id      text NOT NULL,
    index_name           text NOT NULL,
    primary_key_field    text NOT NULL,
    vector_field         text NOT NULL,
    text_field           text NOT NULL,
    metadata_field       text NOT NULL,
    default_search_type  text NOT NULL CHECK (default_search_type IN ('SEMANTIC', 'HYBRID')),
    status               text NOT NULL CHECK (status IN ('CREATING', 'ACTIVE', 'DELETING', 'FAILED')),
    created_at           timestamptz NOT NULL,
    updated_at           timestamptz NOT NULL,
    CONSTRAINT knowledge_bases_table_key UNIQUE (vector_store_id, index_name)
);

-- The embedding model and storage decide what the stored vectors mean, so
-- they can never change. Enforced here as well as in code.
CREATE FUNCTION knowledge_bases_keep_immutable() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF (NEW.embedding_model_id, NEW.embedding_model, NEW.embedding_dimensions,
        NEW.vector_store_id, NEW.index_name, NEW.primary_key_field, NEW.vector_field,
        NEW.text_field, NEW.metadata_field)
       IS DISTINCT FROM
       (OLD.embedding_model_id, OLD.embedding_model, OLD.embedding_dimensions,
        OLD.vector_store_id, OLD.index_name, OLD.primary_key_field, OLD.vector_field,
        OLD.text_field, OLD.metadata_field)
    THEN
        RAISE EXCEPTION 'the embedding model and storage of knowledge base % cannot change', OLD.id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END
$$;

CREATE TRIGGER knowledge_bases_keep_immutable
    BEFORE UPDATE ON knowledge_bases
    FOR EACH ROW EXECUTE FUNCTION knowledge_bases_keep_immutable();
