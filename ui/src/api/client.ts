import createClient from 'openapi-fetch'
import type { components, paths } from './schema'

/** Control-plane client, typed from the OpenAPI document the server generates. */
export const api = createClient<paths>({ baseUrl: '' })

export type Schemas = components['schemas']
export type EmbeddingModel = Schemas['EmbeddingModel']
export type RerankModel = Schemas['RerankModel']
export type VectorStore = Schemas['VectorStore']
