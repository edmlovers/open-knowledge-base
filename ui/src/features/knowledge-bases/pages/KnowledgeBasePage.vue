<script setup lang="ts">
// The knowledge base itself is read-only: its embedding model and storage are
// fixed at creation. Its data sources can be added, edited and deleted here.
import { computed } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import {
  NAlert,
  NBreadcrumb,
  NBreadcrumbItem,
  NButton,
  NCard,
  NDescriptions,
  NDescriptionsItem,
  NEmpty,
  NH2,
  NSkeleton,
  NTag,
  NText,
} from 'naive-ui'
import { useEmbeddingModels, useVectorStores } from '@/features/catalog/api'
import DataSourcesCard from '@/features/data-sources/components/DataSourcesCard.vue'
import { useKnowledgeBase } from '../api'
import { formatDate, searchTypeLabel, statusLabel } from '../labels'

const route = useRoute()
const id = computed(() => String(route.params.id))

const query = useKnowledgeBase(id)
const kb = computed(() => query.data.value ?? undefined)
const embeddingModels = useEmbeddingModels()
const vectorStores = useVectorStores()

const vector = computed(() => kb.value?.knowledgeBaseConfiguration.vectorKnowledgeBaseConfiguration)
const storage = computed(() => kb.value?.storageConfiguration)
const status = computed(() => (kb.value ? statusLabel[kb.value.status] : undefined))

const modelName = computed(() => {
  const modelId = vector.value?.embeddingModelId
  return embeddingModels.data.value?.find((m) => m.id === modelId)?.displayName ?? modelId
})
const storeName = computed(() => {
  const storeId = storage.value?.vectorStoreId
  return vectorStores.data.value?.find((s) => s.id === storeId)?.displayName ?? storeId
})
</script>

<template>
  <NBreadcrumb class="section">
    <NBreadcrumbItem>
      <RouterLink :to="{ name: 'knowledge-bases' }">Knowledge bases</RouterLink>
    </NBreadcrumbItem>
    <NBreadcrumbItem>{{ kb?.name ?? id }}</NBreadcrumbItem>
  </NBreadcrumb>

  <NSkeleton v-if="query.isPending.value" text :repeat="6" />

  <NAlert v-else-if="query.isError.value" type="error" title="Cannot load the knowledge base">
    {{ query.error.value?.message }}
    <NButton text type="primary" @click="query.refetch()">Try again</NButton>
  </NAlert>

  <NEmpty v-else-if="kb === undefined" description="This knowledge base does not exist">
    <template #extra>
      <RouterLink :to="{ name: 'knowledge-bases' }" custom v-slot="{ navigate }">
        <NButton @click="navigate">Back to knowledge bases</NButton>
      </RouterLink>
    </template>
  </NEmpty>

  <div v-else class="page">
    <NH2>
      {{ kb.name }}
      <NTag v-if="status" :type="status.type" size="small" :bordered="false">
        {{ status.label }}
      </NTag>
    </NH2>

    <NCard title="Knowledge base overview" class="section">
      <template #header-extra>
        <RouterLink
          :to="{ name: 'playground', query: { knowledgeBaseId: kb.knowledgeBaseId } }"
          custom
          v-slot="{ navigate }"
        >
          <NButton @click="navigate">Test in playground</NButton>
        </RouterLink>
      </template>
      <NDescriptions label-placement="top" :column="2">
        <NDescriptionsItem label="Knowledge base name">{{ kb.name }}</NDescriptionsItem>
        <NDescriptionsItem label="Knowledge base ID">
          <NText code>{{ kb.knowledgeBaseId }}</NText>
        </NDescriptionsItem>
        <NDescriptionsItem label="Description">
          {{ kb.description ?? '—' }}
        </NDescriptionsItem>
        <NDescriptionsItem label="Status">{{ status?.label }}</NDescriptionsItem>
        <NDescriptionsItem label="Created">{{ formatDate(kb.createdAt) }}</NDescriptionsItem>
        <NDescriptionsItem label="Last updated">{{ formatDate(kb.updatedAt) }}</NDescriptionsItem>
      </NDescriptions>
    </NCard>

    <DataSourcesCard :knowledge-base-id="kb.knowledgeBaseId" :editable="kb.status === 'ACTIVE'" />

    <NCard title="Embeddings model" class="section">
      <NText depth="3" class="hint">Fixed when the knowledge base was created.</NText>
      <NDescriptions label-placement="top" :column="2">
        <NDescriptionsItem label="Embeddings model">{{ modelName }}</NDescriptionsItem>
        <NDescriptionsItem label="Vector dimensions">{{ vector?.dimensions }}</NDescriptionsItem>
      </NDescriptions>
    </NCard>

    <NCard title="Vector database" class="section">
      <NText depth="3" class="hint">Fixed when the knowledge base was created.</NText>
      <NDescriptions label-placement="top" :column="2">
        <NDescriptionsItem label="Vector store">{{ storeName }}</NDescriptionsItem>
        <NDescriptionsItem label="Table">
          <NText code>{{ storage?.tableName }}</NText>
        </NDescriptionsItem>
        <NDescriptionsItem label="Primary key">
          <NText code>{{ storage?.fieldMapping.primaryKeyField }}</NText>
        </NDescriptionsItem>
        <NDescriptionsItem label="Vector field">
          <NText code>{{ storage?.fieldMapping.vectorField }}</NText>
        </NDescriptionsItem>
        <NDescriptionsItem label="Text field">
          <NText code>{{ storage?.fieldMapping.textField }}</NText>
        </NDescriptionsItem>
        <NDescriptionsItem label="Metadata field">
          <NText code>{{ storage?.fieldMapping.metadataField }}</NText>
        </NDescriptionsItem>
      </NDescriptions>
    </NCard>

    <NCard title="Retrieval" class="section">
      <NDescriptions label-placement="top" :column="2">
        <NDescriptionsItem label="Default search type">
          {{ searchTypeLabel[kb.defaultSearchType] }}
        </NDescriptionsItem>
      </NDescriptions>
    </NCard>
  </div>
</template>

<style scoped>
.page {
  max-width: 960px;
}
.section {
  margin-bottom: 16px;
}
.hint {
  display: block;
  margin-bottom: 12px;
}
</style>
