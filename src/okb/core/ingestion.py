"""How the control plane hands background work to the ingestion pipeline:
sync jobs, and deleting a data source."""

from typing import Protocol

from okb.core.model import DataSource, IngestionJob


class IngestionRunner(Protocol):
    async def start(self, job: IngestionJob) -> None:
        """Queues a job already stored as `STARTING` to run in the background,
        and returns at once. Queuing the same job twice runs it once."""
        ...

    async def stop(self, job: IngestionJob) -> None:
        """Stops a job already stored as `STOPPING`: it starts no new work,
        finishes the documents in progress, then ends as `STOPPED`."""
        ...

    async def delete_data_source(self, ds: DataSource) -> None:
        """Deletes a data source already stored as `DELETING`, in the
        background: its chunks (unless its policy retains them), then its
        record with its documents and jobs. On failure it is left
        `DELETE_UNSUCCESSFUL`."""
        ...
