import createClient from 'openapi-fetch'
import type { components, paths } from './schema'

/** Control-plane client, typed from the OpenAPI document the server generates. */
export const api = createClient<paths>({ baseUrl: '' })

/** Request and response shapes, by OpenAPI schema name. */
export type Schemas = components['schemas']

/** The message of a control-plane error body, or a fallback. */
export function errorMessage(error: unknown, fallback: string): string {
  if (typeof error === 'object' && error !== null && 'message' in error) {
    const { message } = error as { message: unknown }
    if (typeof message === 'string' && message.length > 0) return message
  }
  return fallback
}
