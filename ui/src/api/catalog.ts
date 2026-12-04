import { useQuery } from '@tanstack/vue-query'
import { api } from './client'

// The catalog only changes when the admin edits the config file and restarts
// the server, so it never goes stale during a session.
const options = { staleTime: Infinity } as const

export function useEmbeddingModels() {
  return useQuery({
    ...options,
    queryKey: ['catalog', 'embedding-models'],
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/embedding-models')
      if (error !== undefined || data === undefined) throw new Error('Cannot load embedding models')
      return data.items
    },
  })
}

export function useRerankModels() {
  return useQuery({
    ...options,
    queryKey: ['catalog', 'rerank-models'],
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/rerank-models')
      if (error !== undefined || data === undefined) throw new Error('Cannot load rerank models')
      return data.items
    },
  })
}

export function useVectorStores() {
  return useQuery({
    ...options,
    queryKey: ['catalog', 'vector-stores'],
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/vector-stores')
      if (error !== undefined || data === undefined) throw new Error('Cannot load vector stores')
      return data.items
    },
  })
}
