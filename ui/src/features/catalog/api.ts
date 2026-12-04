import { useQuery } from '@tanstack/vue-query'
import { api, errorMessage, type Schemas } from '@/shared/api/client'

export type EmbeddingModel = Schemas['EmbeddingModel']
export type RerankModel = Schemas['RerankModel']
export type VectorStore = Schemas['VectorStore']

// The catalog only changes when the admin edits the config file and restarts
// the server, so it never goes stale during a session.
const options = { staleTime: Infinity } as const

export function useEmbeddingModels() {
  return useQuery({
    ...options,
    queryKey: ['catalog', 'embedding-models'],
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/embedding-models')
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load embedding models'))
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
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load rerank models'))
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
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load vector stores'))
      return data.items
    },
  })
}

export type S3Connection = Schemas['S3Connection']

export function useS3Connections() {
  return useQuery({
    ...options,
    queryKey: ['catalog', 's3-connections'],
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/s3-connections')
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load S3 connections'))
      return data.items
    },
  })
}
