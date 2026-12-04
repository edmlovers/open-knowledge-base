<script setup lang="ts">
// The documents syncs found in a data source, with why any failed.
import { computed, h, watch } from 'vue'
import { type DataTableColumns, NAlert, NButton, NCard, NDataTable, NTag, NText } from 'naive-ui'
import { formatDate } from '@/features/knowledge-bases/labels'
import { type Document, useDocuments } from '../api'
import { documentStatus } from '../labels'

const props = defineProps<{ knowledgeBaseId: string; dataSourceId: string; running: boolean }>()

const query = useDocuments(
  () => props.knowledgeBaseId,
  () => props.dataSourceId,
  () => props.running,
)

// One last refresh when a job ends, for the documents it finished.
watch(
  () => props.running,
  (now, before) => {
    if (before && !now) void query.refetch()
  },
)

const items = computed(() => query.data.value?.items ?? [])
const more = computed(() => query.data.value?.nextToken != null)

const columns: DataTableColumns<Document> = [
  { title: 'Document', key: 'uri', render: (d) => h(NText, { code: true }, () => d.uri) },
  {
    title: 'Status',
    key: 'status',
    render: (d) => {
      const tag = documentStatus[d.status]
      return h(NTag, { type: tag.type, size: 'small', bordered: false }, () => tag.label)
    },
  },
  { title: 'Why it failed', key: 'statusReason', render: (d) => d.statusReason ?? '' },
  { title: 'Last updated', key: 'updatedAt', render: (d) => formatDate(d.updatedAt) },
]
</script>

<template>
  <NCard title="Documents" class="section">
    <NAlert v-if="query.isError.value" type="error" title="Cannot load documents">
      {{ query.error.value?.message }}
      <NButton text type="primary" @click="query.refetch()">Try again</NButton>
    </NAlert>
    <template v-else>
      <NDataTable
        :columns="columns"
        :data="items"
        :loading="query.isPending.value"
        :row-key="(d: Document) => d.documentId"
        :pagination="{ pageSize: 50 }"
        size="small"
      >
        <template #empty>
          <NText depth="3">No documents yet. A sync lists them here.</NText>
        </template>
      </NDataTable>
      <NText v-if="more" depth="3">Showing the first {{ items.length }} documents.</NText>
    </template>
  </NCard>
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}
</style>
