<script setup lang="ts">
// Runs Retrieve on a knowledge base, as a client using the AWS SDK would.
import { computed, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  NAlert,
  NButton,
  NCard,
  NEmpty,
  NForm,
  NFormItem,
  NH2,
  NInput,
  NInputNumber,
  NSelect,
  NSpace,
  NTag,
  NText,
} from 'naive-ui'
import { useKnowledgeBases } from '@/features/knowledge-bases/api'
import { type RetrievalResult, useRetrieve } from './api'

const SYSTEM_KEY_PREFIX = 'x-amz-bedrock-kb-'

const route = useRoute()
const router = useRouter()
const knowledgeBases = useKnowledgeBases()
const retrieve = useRetrieve()

// The knowledge base is kept in the URL, so a link opens the playground on it.
const knowledgeBaseId = ref<string | null>(
  typeof route.query.knowledgeBaseId === 'string' ? route.query.knowledgeBaseId : null,
)
watch(knowledgeBaseId, (id) => {
  void router.replace({ query: id === null ? {} : { knowledgeBaseId: id } })
  retrieve.reset()
})
const text = ref('')
const numberOfResults = ref<number | null>(5)

const options = computed(() =>
  (knowledgeBases.data.value ?? []).map((kb) => ({ label: kb.name, value: kb.knowledgeBaseId })),
)
const canRun = computed(
  () =>
    knowledgeBaseId.value !== null && text.value.trim() !== '' && numberOfResults.value !== null,
)

function run() {
  if (!canRun.value || knowledgeBaseId.value === null || numberOfResults.value === null) return
  retrieve.mutate({
    knowledgeBaseId: knowledgeBaseId.value,
    text: text.value,
    numberOfResults: numberOfResults.value,
  })
}

// User metadata first; the keys Bedrock adds to every result are shown apart.
function metadata(result: RetrievalResult): [string, string][] {
  return Object.entries(result.metadata)
    .filter(([key]) => !key.startsWith(SYSTEM_KEY_PREFIX) || key.endsWith('-page-number'))
    .map(([key, value]) => [key, JSON.stringify(value)])
}

function system(result: RetrievalResult, name: string): string {
  const value = result.metadata[SYSTEM_KEY_PREFIX + name]
  return typeof value === 'string' ? value : ''
}
</script>

<template>
  <NH2>Retrieve playground</NH2>
  <NCard class="section">
    <NAlert v-if="knowledgeBases.isError.value" type="error" title="Cannot load knowledge bases">
      {{ knowledgeBases.error.value?.message }}
    </NAlert>
    <NForm v-else label-placement="top" @submit.prevent="run">
      <NFormItem label="Knowledge base">
        <NSelect
          v-model:value="knowledgeBaseId"
          :options="options"
          :loading="knowledgeBases.isPending.value"
          placeholder="Choose a knowledge base"
          filterable
        />
      </NFormItem>
      <NFormItem label="Query">
        <NInput
          v-model:value="text"
          type="textarea"
          :autosize="{ minRows: 2, maxRows: 8 }"
          :maxlength="20000"
          placeholder="What do you want to find?"
          @keydown.enter.exact.prevent="run"
        />
      </NFormItem>
      <NFormItem label="Number of results">
        <NInputNumber v-model:value="numberOfResults" :min="1" :max="100" :precision="0" />
      </NFormItem>
      <NButton
        type="primary"
        attr-type="submit"
        :disabled="!canRun"
        :loading="retrieve.isPending.value"
      >
        Retrieve
      </NButton>
    </NForm>
  </NCard>

  <NAlert v-if="retrieve.isError.value" type="error" title="Retrieve failed" class="section">
    {{ retrieve.error.value?.message }}
  </NAlert>
  <template v-else-if="retrieve.data.value">
    <NEmpty
      v-if="retrieve.data.value.length === 0"
      description="Nothing found. Has a data source of this knowledge base been synced?"
    />
    <NCard
      v-for="(result, i) in retrieve.data.value"
      :key="system(result, 'chunk-id') || i"
      size="small"
      class="section"
    >
      <template #header>
        <NText code>{{ result.location.s3Location.uri }}</NText>
      </template>
      <template #header-extra>
        <NTag size="small" :bordered="false" type="info">
          score {{ result.score.toFixed(4) }}
        </NTag>
      </template>
      <p class="chunk">{{ result.content.text }}</p>
      <NSpace size="small">
        <NTag v-for="[key, value] in metadata(result)" :key="key" size="small" :bordered="false">
          {{ key }}: {{ value }}
        </NTag>
      </NSpace>
      <template #footer>
        <NText depth="3" class="ids">
          chunk {{ system(result, 'chunk-id') }} · data source
          {{ system(result, 'data-source-id') }}
        </NText>
      </template>
    </NCard>
  </template>
</template>

<style scoped>
.section {
  margin-bottom: 16px;
}
.chunk {
  white-space: pre-wrap;
  margin: 0 0 8px;
}
.ids {
  font-size: 12px;
}
</style>
