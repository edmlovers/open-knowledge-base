<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { NAlert, NBreadcrumb, NBreadcrumbItem, NButton, NEmpty, NH2, NSkeleton } from 'naive-ui'
import { useKnowledgeBase } from '@/features/knowledge-bases/api'
import { type DataSourceRequest, useDataSource, useUpdateDataSource } from '../api'
import DataSourceForm from '../components/DataSourceForm.vue'

const route = useRoute()
const router = useRouter()
const kbId = computed(() => String(route.params.id))
const id = computed(() => String(route.params.dataSourceId))
const kb = useKnowledgeBase(kbId)
const query = useDataSource(kbId, id)
const update = useUpdateDataSource(kbId, id)

function back() {
  void router.push({ name: 'knowledge-base', params: { id: kbId.value } })
}

function submit(request: DataSourceRequest) {
  update.mutate(request, { onSuccess: back })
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
    <NBreadcrumbItem>Edit {{ query.data.value?.name ?? 'data source' }}</NBreadcrumbItem>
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
    <NH2>Edit {{ query.data.value.name }}</NH2>
    <DataSourceForm
      :initial="query.data.value"
      submit-label="Save changes"
      :pending="update.isPending.value"
      :error="update.error.value?.message"
      @submit="submit"
      @cancel="back"
    />
  </template>
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}
</style>
