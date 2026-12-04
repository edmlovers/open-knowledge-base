import { computed, type MaybeRefOrGetter, toValue } from 'vue'
import { useMutation, useQuery, useQueryClient } from '@tanstack/vue-query'
import { api, errorMessage, type Schemas } from '@/shared/api/client'

export type IngestionJob = Schemas['IngestionJob']
export type Document = Schemas['Document']

/** How often to refresh while a job runs. */
const POLL_MS = 2500

const RUNNING: ReadonlySet<IngestionJob['status']> = new Set(['STARTING', 'IN_PROGRESS', 'STOPPING'])

export function isRunning(job: IngestionJob): boolean {
  return RUNNING.has(job.status)
}

const keys = {
  jobs: (kbId: string, dsId: string) =>
    ['knowledge-bases', kbId, 'data-sources', dsId, 'ingestion-jobs'] as const,
  documents: (kbId: string, dsId: string) =>
    ['knowledge-bases', kbId, 'data-sources', dsId, 'documents'] as const,
}

const params = (kbId: string, dsId: string) => ({
  path: { knowledgeBaseId: kbId, dataSourceId: dsId },
})

/** The data source's jobs, newest first, refreshed while one runs. */
export function useIngestionJobs(kbId: MaybeRefOrGetter<string>, dsId: MaybeRefOrGetter<string>) {
  return useQuery({
    queryKey: computed(() => keys.jobs(toValue(kbId), toValue(dsId))),
    queryFn: async () => {
      const { data, error } = await api.GET(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}/ingestion-jobs',
        { params: params(toValue(kbId), toValue(dsId)) },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load sync jobs'))
      return data.items
    },
    refetchInterval: (query) => (query.state.data?.some(isRunning) ? POLL_MS : false),
  })
}

export function useStartIngestionJob(
  kbId: MaybeRefOrGetter<string>,
  dsId: MaybeRefOrGetter<string>,
) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async (): Promise<IngestionJob> => {
      const { data, error } = await api.POST(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}/ingestion-jobs',
        { params: params(toValue(kbId), toValue(dsId)) },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot start the sync'))
      return data
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: keys.jobs(toValue(kbId), toValue(dsId)) })
    },
  })
}

/** The data source's documents, refreshed while `running`. */
export function useDocuments(
  kbId: MaybeRefOrGetter<string>,
  dsId: MaybeRefOrGetter<string>,
  running: MaybeRefOrGetter<boolean>,
) {
  return useQuery({
    queryKey: computed(() => keys.documents(toValue(kbId), toValue(dsId))),
    queryFn: async () => {
      const { data, error } = await api.GET(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}/documents',
        { params: { ...params(toValue(kbId), toValue(dsId)), query: { maxResults: 1000 } } },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load documents'))
      return data
    },
    refetchInterval: () => (toValue(running) ? POLL_MS : false),
  })
}

/** Asks a running job to stop: it finishes the documents in progress, then ends as stopped. */
export function useStopIngestionJob(
  kbId: MaybeRefOrGetter<string>,
  dsId: MaybeRefOrGetter<string>,
) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async (jobId: string): Promise<IngestionJob> => {
      const { data, error } = await api.POST(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}/ingestion-jobs/{ingestionJobId}/stop',
        { params: { path: { ...params(toValue(kbId), toValue(dsId)).path, ingestionJobId: jobId } } },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot stop the sync'))
      return data
    },
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: keys.jobs(toValue(kbId), toValue(dsId)) })
    },
  })
}
