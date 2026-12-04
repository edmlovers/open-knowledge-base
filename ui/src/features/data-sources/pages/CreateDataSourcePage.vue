<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { NBreadcrumb, NBreadcrumbItem, NH2 } from 'naive-ui'
import { useKnowledgeBase } from '@/features/knowledge-bases/api'
import { type DataSourceRequest, useCreateDataSource } from '../api'
import DataSourceForm from '../components/DataSourceForm.vue'

const route = useRoute()
const router = useRouter()
const kbId = computed(() => String(route.params.id))
const kb = useKnowledgeBase(kbId)
const create = useCreateDataSource(kbId)

function back() {
  void router.push({ name: 'knowledge-base', params: { id: kbId.value } })
}

function submit(request: DataSourceRequest) {
  create.mutate(request, { onSuccess: back })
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
    <NBreadcrumbItem>Add data source</NBreadcrumbItem>
  </NBreadcrumb>
  <NH2>Add data source</NH2>
  <DataSourceForm
    submit-label="Add data source"
    :pending="create.isPending.value"
    :error="create.error.value?.message"
    @submit="submit"
    @cancel="back"
  />
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}
</style>
