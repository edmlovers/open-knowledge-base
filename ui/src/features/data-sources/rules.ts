// Same rules as the server (okb.core.model), so most mistakes show up before
// the request is sent.
export { DESCRIPTION_MAX, nameError } from '@/features/knowledge-bases/rules'

const BUCKET_PATTERN = /^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$/
const REGION_PATTERN = /^[a-z0-9-]{1,32}$/

export const MAX_PREFIXES = 10

export function bucketError(bucket: string): string | undefined {
  if (bucket.length === 0) return 'Enter the bucket name'
  if (!BUCKET_PATTERN.test(bucket)) return 'Use 3 to 63 lowercase letters, digits, . and -'
  return undefined
}

export function prefixesError(prefixes: string[]): string | undefined {
  if (prefixes.some((p) => p.length === 0)) return 'Remove empty prefixes'
  if (prefixes.some((p) => p.length > 1024)) return 'A prefix has at most 1024 characters'
  if (new Set(prefixes).size !== prefixes.length) return 'Each prefix may appear once'
  if (prefixes.length > MAX_PREFIXES) return `Use at most ${MAX_PREFIXES} prefixes`
  return undefined
}

export function endpointError(endpoint: string): string | undefined {
  if (endpoint.trim().length === 0) return undefined
  let url: URL
  try {
    url = new URL(endpoint.trim())
  } catch {
    return 'Enter a URL such as http://minio:9000'
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return 'Use http:// or https://'
  if (url.username || url.password || url.search || url.hash) {
    return 'Leave out credentials, query and fragment'
  }
  return undefined
}

export function regionError(region: string): string | undefined {
  if (region.trim().length === 0) return undefined
  if (!REGION_PATTERN.test(region.trim())) return 'Use lowercase letters, digits and -'
  return undefined
}

export const MAX_TOKENS_LIMIT = 8192
export const DEFAULT_MAX_TOKENS = 300
export const DEFAULT_OVERLAP = 20
