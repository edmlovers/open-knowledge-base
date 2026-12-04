<script setup lang="ts">
// One data source: sync it, follow its jobs, see its documents.
import { computed, ref } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { NAlert, NBreadcrumb, NBreadcrumbItem, NButton, NEmpty, NH2, NSkeleton, NSpace, NText } from 'naive-ui'
import { useKnowledgeBase } from '@/features/knowledge-bases/api'
import DocumentsCard from '@/features/ingestion/components/DocumentsCard.vue'
import IngestionJobsCard from '@/features/ingestion/components/IngestionJobsCard.vue'
import { useDataSource } from '../api'

const route = useRoute()
const router = useRouter()
const kbId = computed(() => String(route.params.id))
const id = computed(() => String(route.params.dataSourceId))
const kb = useKnowledgeBase(kbId)
const query = useDataSource(kbId, id)
const jobsCard = ref<InstanceType<typeof IngestionJobsCard> | null>(null)
const running = computed(() => jobsCard.value?.running ?? false)

const syncable = computed(
  () => kb.data.value?.status === 'ACTIVE' && query.data.value?.status === 'AVAILABLE',
)

function back() {
  void router.push({ name: 'knowledge-base', params: { id: kbId.value } })
}
</script>

<template>
  <NBreadcrumb class="section">
    <NBreadcrumbItem>
      <RouterLink :to="{ name: 'knowledge-bases' }">Knowledge bases</RouterLink>
    </NBreadcrumbItem>
    <NBreadcrumbItem>
      <RouterLink :to="{ name: 'knowledge-base', params: { id: kbId } }">
        {{ kb.data.value?.name ?? kbId }}
      </RouterLink>
    </NBreadcrumbItem>
    <NBreadcrumbItem>{{ query.data.value?.name ?? 'Data source' }}</NBreadcrumbItem>
  </NBreadcrumb>

  <NSkeleton v-if="query.isPending.value" text :repeat="6" />
  <NAlert v-else-if="query.isError.value" type="error" title="Cannot load the data source">
    {{ query.error.value?.message }}
    <NButton text type="primary" @click="query.refetch()">Try again</NButton>
  </NAlert>
  <NEmpty v-else-if="!query.data.value" description="This data source does not exist">
    <template #extra>
      <NButton @click="back">Back to the knowledge base</NButton>
    </template>
  </NEmpty>
  <template v-else>
    <NSpace justify="space-between" align="center">
      <NH2>{{ query.data.value.name }}</NH2>
      <RouterLink
        :to="{ name: 'edit-data-source', params: { id: kbId, dataSourceId: id } }"
        custom
        v-slot="{ navigate }"
      >
        <NButton size="small" :disabled="!syncable" @click="navigate">Edit</NButton>
      </RouterLink>
    </NSpace>
    <NText v-if="query.data.value.description" depth="3" tag="p" class="section">
      {{ query.data.value.description }}
    </NText>
    <IngestionJobsCard
      ref="jobsCard"
      :knowledge-base-id="kbId"
      :data-source-id="id"
      :syncable="syncable"
    />
    <DocumentsCard :knowledge-base-id="kbId" :data-source-id="id" :running="running" />
  </template>
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}
</style>
