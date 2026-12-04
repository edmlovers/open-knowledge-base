import { computed, type MaybeRefOrGetter, toValue } from 'vue'
import { useMutation, useQuery, useQueryClient } from '@tanstack/vue-query'
import { api, errorMessage, type Schemas } from '@/shared/api/client'

export type KnowledgeBase = Schemas['KnowledgeBase']
export type CreateKnowledgeBaseRequest = Schemas['CreateKnowledgeBaseRequest']
export type SearchType = Schemas['SearchType']

const keys = {
  all: ['knowledge-bases'] as const,
  one: (id: string) => ['knowledge-bases', id] as const,
}

export function useKnowledgeBases() {
  return useQuery({
    queryKey: keys.all,
    queryFn: async () => {
      const { data, error } = await api.GET('/v1/knowledge-bases')
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load knowledge bases'))
      return data.items
    },
  })
}

export function useKnowledgeBase(id: MaybeRefOrGetter<string>) {
  return useQuery({
    queryKey: computed(() => keys.one(toValue(id))),
    queryFn: async () => {
      const { data, error, response } = await api.GET('/v1/knowledge-bases/{knowledgeBaseId}', {
        params: { path: { knowledgeBaseId: toValue(id) } },
      })
      if (response.status === 404) return null
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot load the knowledge base'))
      return data
    },
  })
}

export function useCreateKnowledgeBase() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: async (body: CreateKnowledgeBaseRequest): Promise<KnowledgeBase> => {
      const { data, error } = await api.POST('/v1/knowledge-bases', { body })
      if (data === undefined) throw new Error(errorMessage(error, 'Cannot create the knowledge base'))
      return data
    },
    onSuccess: (kb) => {
      client.setQueryData(keys.one(kb.knowledgeBaseId), kb)
      void client.invalidateQueries({ queryKey: keys.all, exact: true })
    },
  })
}
