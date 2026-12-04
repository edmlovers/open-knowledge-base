<script setup lang="ts">
// The data sources section of a knowledge base's page.
import { computed, h } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import {
  type DataTableColumns,
  NAlert,
  NButton,
  NCard,
  NDataTable,
  NPopconfirm,
  NSpace,
  NTag,
  NText,
  useMessage,
} from 'naive-ui'
import { useS3Connections } from '@/features/catalog/api'
import { formatDate } from '@/features/knowledge-bases/labels'
import { type DataSource, useDataSources, useDeleteDataSource } from '../api'
import { DEFAULT_MAX_TOKENS, DEFAULT_OVERLAP } from '../rules'

const props = defineProps<{ knowledgeBaseId: string; editable: boolean }>()

const router = useRouter()
const message = useMessage()
const kbId = computed(() => props.knowledgeBaseId)
const query = useDataSources(kbId)
const remove = useDeleteDataSource(kbId)
const connections = useS3Connections()

function connectionName(id: string): string {
  return connections.data.value?.find((c) => c.id === id)?.displayName ?? id
}

const statusTag: Record<DataSource['status'], { label: string; type: 'success' | 'warning' | 'error' }> = {
  AVAILABLE: { label: 'Available', type: 'success' },
  DELETING: { label: 'Deleting', type: 'warning' },
  DELETE_UNSUCCESSFUL: { label: 'Delete failed', type: 'error' },
}

function location(ds: DataSource): string {
  const s3 = ds.dataSourceConfiguration.s3Configuration
  const prefix = s3.inclusionPrefixes?.[0] ?? ''
  return `s3://${s3.bucketName}/${prefix} (${connectionName(s3.connectionId)})`
}

function chunking(ds: DataSource): string {
  const c = ds.vectorIngestionConfiguration.chunkingConfiguration
  if (c?.chunkingStrategy === 'NONE') return 'No chunking'
  const fixed = c?.fixedSizeChunkingConfiguration
  return `Fixed size, ${fixed?.maxTokens ?? DEFAULT_MAX_TOKENS} tokens, ${fixed?.overlapPercentage ?? DEFAULT_OVERLAP}% overlap`
}

function confirmDelete(ds: DataSource) {
  remove.mutate(ds.dataSourceId, {
    onSuccess: () => message.success(`Deleting ${ds.name}`),
    onError: (e) => message.error(e.message),
  })
}

const columns = computed<DataTableColumns<DataSource>>(() => [
  {
    title: 'Name',
    key: 'name',
    render: (ds) =>
      h(
        RouterLink,
        { to: { name: 'data-source', params: { id: props.knowledgeBaseId, dataSourceId: ds.dataSourceId } } },
        () => ds.name,
      ),
  },
  {
    title: 'Status',
    key: 'status',
    render: (ds) => {
      const tag = statusTag[ds.status]
      return h(NTag, { type: tag.type, size: 'small', bordered: false }, () => tag.label)
    },
  },
  { title: 'Source', key: 'source', render: (ds) => h(NText, { code: true }, () => location(ds)) },
  { title: 'Chunking', key: 'chunking', render: chunking },
  {
    title: 'Deletion policy',
    key: 'dataDeletionPolicy',
    render: (ds) => (ds.dataDeletionPolicy === 'DELETE' ? 'Delete' : 'Retain'),
  },
  { title: 'Last updated', key: 'updatedAt', render: (ds) => formatDate(ds.updatedAt) },
  {
    title: '',
    key: 'actions',
    render: (ds) =>
      h(NSpace, { justify: 'end', wrap: false }, () => [
        h(
          NButton,
          {
            size: 'small',
            disabled: !props.editable || ds.status !== 'AVAILABLE',
            onClick: () =>
              void router.push({
                name: 'edit-data-source',
                params: { id: props.knowledgeBaseId, dataSourceId: ds.dataSourceId },
              }),
          },
          () => 'Edit',
        ),
        h(
          NPopconfirm,
          { onPositiveClick: () => confirmDelete(ds), positiveText: 'Delete' },
          {
            trigger: () =>
              h(
                NButton,
                {
                  size: 'small',
                  type: 'error',
                  ghost: true,
                  disabled: ds.status === 'DELETING',
                  loading: remove.isPending.value && remove.variables.value === ds.dataSourceId,
                },
                () => 'Delete',
              ),
            default: () =>
              ds.dataDeletionPolicy === 'RETAIN'
                ? `Delete ${ds.name}? Its sync jobs and document list go too; its chunks stay in the vector store (Retain policy).`
                : `Delete ${ds.name}? Its chunks are removed from the vector store, with its sync jobs and document list.`,
          },
        ),
      ]),
  },
])
</script>

<template>
  <NCard title="Data sources" class="section">
    <template #header-extra>
      <RouterLink
        :to="{ name: 'create-data-source', params: { id: knowledgeBaseId } }"
        custom
        v-slot="{ navigate }"
      >
        <NButton type="primary" size="small" :disabled="!editable" @click="navigate">
          Add data source
        </NButton>
      </RouterLink>
    </template>
    <NAlert v-if="query.isError.value" type="error" title="Cannot load data sources">
      {{ query.error.value?.message }}
      <NButton text type="primary" @click="query.refetch()">Try again</NButton>
    </NAlert>
    <NDataTable
      v-else
      :columns="columns"
      :data="query.data.value ?? []"
      :loading="query.isPending.value"
      :row-key="(ds: DataSource) => ds.dataSourceId"
      size="small"
    >
      <template #empty>
        <NText depth="3">No data sources yet. Add one to start ingesting documents.</NText>
      </template>
    </NDataTable>
  </NCard>
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}
</style>
