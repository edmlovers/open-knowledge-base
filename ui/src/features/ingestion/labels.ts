import type { Document, IngestionJob } from './api'

type TagType = 'default' | 'success' | 'warning' | 'error' | 'info'

export const jobStatus: Record<IngestionJob['status'], { label: string; type: TagType }> = {
  STARTING: { label: 'Starting', type: 'info' },
  IN_PROGRESS: { label: 'In progress', type: 'info' },
  COMPLETE: { label: 'Complete', type: 'success' },
  FAILED: { label: 'Failed', type: 'error' },
  STOPPING: { label: 'Stopping', type: 'warning' },
  STOPPED: { label: 'Stopped', type: 'default' },
}

export const documentStatus: Record<Document['status'], { label: string; type: TagType }> = {
  STARTING: { label: 'Starting', type: 'info' },
  IN_PROGRESS: { label: 'In progress', type: 'info' },
  INDEXED: { label: 'Indexed', type: 'success' },
  FAILED: { label: 'Failed', type: 'error' },
  DELETING: { label: 'Deleting', type: 'warning' },
  NOT_FOUND: { label: 'Not found', type: 'default' },
}
