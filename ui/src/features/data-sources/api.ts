import { computed, type MaybeRefOrGetter, toValue } from 'vue'
import { useMutation, useQuery, useQueryClient } from '@tanstack/vue-query'
import { api, errorMessage, type Schemas } from '@/shared/api/client'

export type DataSource = Schemas['DataSource']
export type DataSourceRequest = Schemas['DataSourceRequest']

const keys = {
  list: (kbId: string) => ['knowledge-bases', kbId, 'data-sources'] as const,
  one: (kbId: string, id: string) => ['knowledge-bases', kbId, 'data-sources', id] as const,
}

const path = (kbId: string) => ({ path: { knowledgeBaseId: kbId } })
const onePath = (kbId: string, id: string) => ({
  path: { knowledgeBaseId: kbId, dataSourceId: id },
})

export function useDataSources(kbId: MaybeRefOrGetter<string>) {
  return useQuery({
    queryKey: computed(() => keys.list(toValue(kbId))),
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/knowledge-bases/{knowledgeBaseId}/data-sources', {
        params: path(toValue(kbId)),
      })
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load data sources'))
      return data.items
    },
    // A deletion runs in the background: watch it until the data source is gone.
    refetchInterval: (query) =>
      query.state.data?.some((ds) => ds.status === 'DELETING') ? 1000 : false,
  })
}

export function useDataSource(kbId: MaybeRefOrGetter<string>, id: MaybeRefOrGetter<string>) {
  return useQuery({
    queryKey: computed(() => keys.one(toValue(kbId), toValue(id))),
    queryFn: async () => {
      const { data, error, response } = await api.GET(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}',
        { params: onePath(toValue(kbId), toValue(id)) },
      )
      if (response.status === 404) return null
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load the data source'))
      return data
    },
  })
}

function useStore() {
  const client = useQueryClient()
  return (ds: DataSource) => {
    client.setQueryData(keys.one(ds.knowledgeBaseId, ds.dataSourceId), ds)
    void client.invalidateQueries({ queryKey: keys.list(ds.knowledgeBaseId), exact: true })
  }
}

export function useCreateDataSource(kbId: MaybeRefOrGetter<string>) {
  const store = useStore()
  return useMutation({
    mutationFn: async (body: DataSourceRequest): Promise<DataSource> => {
      const { data, error } = await api.POST(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources',
        { params: path(toValue(kbId)), body },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot add the data source'))
      return data
    },
    onSuccess: store,
  })
}

export function useUpdateDataSource(
  kbId: MaybeRefOrGetter<string>,
  id: MaybeRefOrGetter<string>,
) {
  const store = useStore()
  return useMutation({
    mutationFn: async (body: DataSourceRequest): Promise<DataSource> => {
      const { data, error } = await api.PUT(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}',
        { params: onePath(toValue(kbId), toValue(id)), body },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot save the data source'))
      return data
    },
    onSuccess: store,
  })
}

export function useDeleteDataSource(kbId: MaybeRefOrGetter<string>) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async (id: string): Promise<DataSource> => {
      const { data, error } = await api.DELETE(
        '/v1/knowledge-bases/{knowledgeBaseId}/data-sources/{dataSourceId}',
        { params: onePath(toValue(kbId), id) },
      )
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot delete the data source'))
      return data
    },
    onSuccess: (ds) => {
      client.setQueryData(keys.one(ds.knowledgeBaseId, ds.dataSourceId), ds)
      void client.invalidateQueries({ queryKey: keys.list(toValue(kbId)), exact: true })
    },
  })
}
