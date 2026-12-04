import createClient from 'openapi-fetch'
import type { components, paths } from './schema'

/** Control-plane client, typed from the OpenAPI document the server generates. */
export const api = createClient<paths>({ baseUrl: '' })

export type Schemas = components['schemas']
export type EmbeddingModel = Schemas['EmbeddingModel']
export type RerankModel = Schemas['RerankModel']
export type VectorStore = Schemas['VectorStore']
export type KnowledgeBase = Schemas['KnowledgeBase']
export type CreateKnowledgeBaseRequest = Schemas['CreateKnowledgeBaseRequest']
export type SearchType = Schemas['SearchType']

/** The message of a control-plane error body, or a fallback. */
export function errorMessage(error: unknown, fallback: string): string {
  if (typeof error === 'object' && error !== null && 'message' in error) {
    const { message } = error as { message: unknown }
    if (typeof message === 'string' && message.length > 0) return message
  }
  return fallback
}
