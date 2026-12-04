"""The control plane: knowledge bases, data sources, ingestion jobs, catalog.

One sub-package per feature, each layered the same way:

- `service.py`: the use cases. Depends only on `okb.core` and `okb.config`,
  never on FastAPI or on an adapter; what it needs from outside is injected.
- `http.py`: the FastAPI router and the request/response schemas. Translates
  HTTP to service calls and nothing else.
- `postgres.py` (when the feature has state): the app-database repository.
"""
