import type { KnowledgeBase, SearchType } from './api/client'

type TagType = 'default' | 'success' | 'warning' | 'error' | 'info'

export const statusLabel: Record<KnowledgeBase['status'], { label: string; type: TagType }> = {
  CREATING: { label: 'Creating', type: 'info' },
  ACTIVE: { label: 'Available', type: 'success' },
  DELETING: { label: 'Deleting', type: 'warning' },
  FAILED: { label: 'Failed', type: 'error' },
}

export const searchTypeLabel: Record<SearchType, string> = {
  SEMANTIC: 'Semantic',
  HYBRID: 'Hybrid',
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleString()
}
