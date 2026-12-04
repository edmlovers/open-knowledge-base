"""How the control plane hands a sync job to the ingestion pipeline."""

from typing import Protocol

from okb.core.model import IngestionJob


class IngestionRunner(Protocol):
    async def start(self, job: IngestionJob) -> None:
        """Queues a job already stored as `STARTING` to run in the background,
        and returns at once. Queuing the same job twice runs it once."""
        ...

    async def stop(self, job: IngestionJob) -> None:
        """Stops a job already stored as `STOPPING`: it starts no new work,
        finishes the documents in progress, then ends as `STOPPED`."""
        ...
