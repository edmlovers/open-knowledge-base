<script setup lang="ts">
import { computed, h } from 'vue'
import { RouterLink } from 'vue-router'
import {
  NAlert,
  NButton,
  NDataTable,
  NEmpty,
  NH2,
  NSpace,
  NTag,
  type DataTableColumns,
  useThemeVars,
} from 'naive-ui'
import { useEmbeddingModels } from '../api/catalog'
import type { KnowledgeBase } from '../api/client'
import { useKnowledgeBases } from '../api/knowledgeBases'
import { formatDate, statusLabel } from '../knowledgeBaseLabels'

const theme = useThemeVars()
const knowledgeBases = useKnowledgeBases()
const embeddingModels = useEmbeddingModels()

// Show the catalog's display name; fall back to the id for a model the
// admin has since renamed or that failed to load.
const modelName = computed(() => {
  const names = new Map((embeddingModels.data.value ?? []).map((m) => [m.id, m.displayName]))
  return (id: string) => names.get(id) ?? id
})

const columns = computed<DataTableColumns<KnowledgeBase>>(() => [
  {
    title: 'Name',
    key: 'name',
    render: (kb) =>
      h(
        RouterLink,
        {
          to: { name: 'knowledge-base', params: { id: kb.knowledgeBaseId } },
          style: { color: theme.value.primaryColor, textDecoration: 'none', fontWeight: 500 },
        },
        { default: () => kb.name },
      ),
  },
  {
    title: 'Status',
    key: 'status',
    render: (kb) => {
      const s = statusLabel[kb.status]
      return h(NTag, { type: s.type, size: 'small', bordered: false }, { default: () => s.label })
    },
  },
  {
    title: 'Embeddings model',
    key: 'model',
    render: (kb) =>
      modelName.value(kb.knowledgeBaseConfiguration.vectorKnowledgeBaseConfiguration.embeddingModelId),
  },
  { title: 'Description', key: 'description', ellipsis: { tooltip: true } },
  { title: 'Created', key: 'createdAt', render: (kb) => formatDate(kb.createdAt) },
])
</script>

<template>
  <NSpace justify="space-between" align="center">
    <NH2>Knowledge bases</NH2>
    <RouterLink :to="{ name: 'create-knowledge-base' }" custom v-slot="{ navigate }">
      <NButton type="primary" @click="navigate">Create knowledge base</NButton>
    </RouterLink>
  </NSpace>

  <NAlert v-if="knowledgeBases.isError.value" type="error" title="Cannot load knowledge bases">
    {{ knowledgeBases.error.value?.message }}
    <NButton text type="primary" @click="knowledgeBases.refetch()">Try again</NButton>
  </NAlert>
  <NDataTable
    v-else-if="knowledgeBases.isPending.value || (knowledgeBases.data.value?.length ?? 0) > 0"
    :columns="columns"
    :data="knowledgeBases.data.value ?? []"
    :loading="knowledgeBases.isPending.value"
    :row-key="(kb: KnowledgeBase) => kb.knowledgeBaseId"
  />
  <NEmpty v-else description="No knowledge bases yet" />
</template>

