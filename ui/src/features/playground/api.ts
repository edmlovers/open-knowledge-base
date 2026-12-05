import { useMutation } from '@tanstack/vue-query'
import { api, errorMessage, type Schemas } from '@/shared/api/client'

export type RetrievalResult = Schemas['RetrievalResult']
export type RetrievalFilter = Schemas['RetrievalFilter']
export type SearchType = Schemas['SearchType']

export interface RetrieveInput {
  knowledgeBaseId: string
  text: string
  numberOfResults: number
  filter?: RetrievalFilter
  // Unset: the knowledge base's default search type.
  searchType?: SearchType
}

// Bedrock's `Retrieve`, the same call the AWS SDK makes.
export function useRetrieve() {
  return useMutation({
    mutationFn: async (input: RetrieveInput): Promise<RetrievalResult[]> => {
      const { data, error } = await api.POST('/knowledgebases/{knowledgeBaseId}/retrieve', {
        params: { path: { knowledgeBaseId: input.knowledgeBaseId } },
        body: {
          retrievalQuery: { text: input.text, type: 'TEXT' },
          retrievalConfiguration: {
            vectorSearchConfiguration: {
              numberOfResults: input.numberOfResults,
              filter: input.filter,
              overrideSearchType: input.searchType,
            },
          },
        },
      })
      if (data === undefined) throw new Error(errorMessage(error, 'Retrieve failed'))
      return data.retrievalResults
    },
  })
}
