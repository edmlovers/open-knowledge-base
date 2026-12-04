<script setup lang="ts">
// A data source's sync jobs, with the buttons that start one and stop the one
// running. Refreshes on its own while a job runs.
import { computed, h } from 'vue'
import {
  type DataTableColumns,
  NAlert,
  NButton,
  NCard,
  NDataTable,
  NTag,
  NText,
  useMessage,
} from 'naive-ui'
import { formatDate } from '@/features/knowledge-bases/labels'
import {
  type IngestionJob,
  isRunning,
  useIngestionJobs,
  useStartIngestionJob,
  useStopIngestionJob,
} from '../api'
import { jobStatus } from '../labels'

const props = defineProps<{ knowledgeBaseId: string; dataSourceId: string; syncable: boolean }>()

const message = useMessage()
const kbId = computed(() => props.knowledgeBaseId)
const dsId = computed(() => props.dataSourceId)
const jobs = useIngestionJobs(kbId, dsId)
const start = useStartIngestionJob(kbId, dsId)
const stop = useStopIngestionJob(kbId, dsId)
const current = computed(() => jobs.data.value?.find(isRunning))
const running = computed(() => current.value !== undefined)
const stoppable = computed(
  () => current.value?.status === 'STARTING' || current.value?.status === 'IN_PROGRESS',
)

function sync() {
  start.mutate(undefined, {
    onSuccess: () => message.success('Sync started'),
    onError: (e) => message.error(e.message),
  })
}

function stopSync() {
  if (current.value === undefined) return
  stop.mutate(current.value.ingestionJobId, {
    onSuccess: () => message.info('Stopping: documents in progress are finished first'),
    onError: (e) => message.error(e.message),
  })
}

const columns: DataTableColumns<IngestionJob> = [
  { title: 'Started', key: 'startedAt', render: (j) => formatDate(j.startedAt) },
  {
    title: 'Status',
    key: 'status',
    render: (j) => {
      const tag = jobStatus[j.status]
      return h(NTag, { type: tag.type, size: 'small', bordered: false }, () => tag.label)
    },
  },
  { title: 'Scanned', key: 'scanned', render: (j) => j.statistics.numberOfDocumentsScanned },
  { title: 'New', key: 'new', render: (j) => j.statistics.numberOfNewDocumentsIndexed },
  { title: 'Modified', key: 'modified', render: (j) => j.statistics.numberOfModifiedDocumentsIndexed },
  { title: 'Deleted', key: 'deleted', render: (j) => j.statistics.numberOfDocumentsDeleted },
  {
    title: 'Failed',
    key: 'failed',
    render: (j) => {
      const failed = j.statistics.numberOfDocumentsFailed
      return failed > 0 ? h(NText, { type: 'error' }, () => failed) : failed
    },
  },
  { title: 'Last updated', key: 'updatedAt', render: (j) => formatDate(j.updatedAt) },
  {
    title: 'Why it failed',
    key: 'failureReasons',
    render: (j) => j.failureReasons.join('; '),
  },
]

defineExpose({ running })
</script>

<template>
  <NCard title="Sync jobs" class="section">
    <template #header-extra>
      <NButton
        v-if="running"
        size="small"
        class="stop"
        :disabled="!stoppable"
        :loading="stop.isPending.value"
        @click="stopSync"
      >
        Stop
      </NButton>
      <NButton
        type="primary"
        size="small"
        :disabled="!syncable || running"
        :loading="start.isPending.value"
        @click="sync"
      >
        Sync
      </NButton>
    </template>
    <NAlert v-if="jobs.isError.value" type="error" title="Cannot load sync jobs">
      {{ jobs.error.value?.message }}
      <NButton text type="primary" @click="jobs.refetch()">Try again</NButton>
    </NAlert>
    <NDataTable
      v-else
      :columns="columns"
      :data="jobs.data.value ?? []"
      :loading="jobs.isPending.value"
      :row-key="(j: IngestionJob) => j.ingestionJobId"
      size="small"
    >
      <template #empty>
        <NText depth="3">Not synced yet. Sync to index the documents in this data source.</NText>
      </template>
    </NDataTable>
  </NCard>
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}

.stop {
  margin-right: 8px;
}
</style>
