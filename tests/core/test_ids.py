from okb.core.ids import derive_chunk_id, new_document_id, new_knowledge_base_id


def test_chunk_id_is_deterministic() -> None:
    kb, doc = new_knowledge_base_id(), new_document_id()
    assert derive_chunk_id(kb, doc, "etag-1", "cfg", 3) == derive_chunk_id(
        kb, doc, "etag-1", "cfg", 3
    )
    assert len(derive_chunk_id(kb, doc, "etag-1", "cfg", 3)) == 32


def test_chunk_id_changes_with_each_input() -> None:
    kb, doc = new_knowledge_base_id(), new_document_id()
    base = derive_chunk_id(kb, doc, "v1", "cfg", 0)
    assert base != derive_chunk_id(kb, doc, "v2", "cfg", 0)
    assert base != derive_chunk_id(kb, doc, "v1", "cfg2", 0)
    assert base != derive_chunk_id(kb, doc, "v1", "cfg", 1)
    assert base != derive_chunk_id(kb, new_document_id(), "v1", "cfg", 0)


def test_chunk_id_fields_do_not_run_together() -> None:
    kb, doc = new_knowledge_base_id(), new_document_id()
    assert derive_chunk_id(kb, doc, "ab", "c", 0) != derive_chunk_id(kb, doc, "a", "bc", 0)


def test_entity_ids_are_uuid_v7() -> None:
    assert new_knowledge_base_id().version == 7
