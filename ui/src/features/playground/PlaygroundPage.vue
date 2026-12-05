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
  NRadioButton,
  NRadioGroup,
  NSelect,
  NSpace,
  NTag,
  NText,
} from 'naive-ui'
import { useVectorStores } from '@/features/catalog/api'
import { useKnowledgeBases } from '@/features/knowledge-bases/api'
import { searchTypeLabel } from '@/features/knowledge-bases/labels'
import { type RetrievalFilter, type RetrievalResult, type SearchType, useRetrieve } from './api'

const SYSTEM_KEY_PREFIX = 'x-amz-bedrock-kb-'

const route = useRoute()
const router = useRouter()
const knowledgeBases = useKnowledgeBases()
const vectorStores = useVectorStores()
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
const filterText = ref('')
// 'DEFAULT' leaves `overrideSearchType` out of the request.
const searchType = ref<SearchType | 'DEFAULT'>('DEFAULT')

const knowledgeBase = computed(() =>
  knowledgeBases.data.value?.find((kb) => kb.knowledgeBaseId === knowledgeBaseId.value),
)
// Unknown until the catalog loads: then the server is left to say.
const hybridSupported = computed(() => {
  const storeId = knowledgeBase.value?.storageConfiguration.vectorStoreId
  const store = vectorStores.data.value?.find((s) => s.id === storeId)
  return store?.capabilities.hybridSearch ?? true
})
watch(hybridSupported, (supported) => {
  if (!supported && searchType.value === 'HYBRID') searchType.value = 'DEFAULT'
})
const defaultLabel = computed(() =>
  knowledgeBase.value
    ? `Default (${searchTypeLabel[knowledgeBase.value.defaultSearchType]})`
    : 'Default',
)

const FILTER_EXAMPLE = '{ "equals": { "key": "team", "value": "search" } }'

// The filter box holds Bedrock's `RetrievalFilter` JSON. Only its syntax is
// checked here; the server says what else is wrong with it.
const filter = computed<{ value?: RetrievalFilter; error?: string }>(() => {
  const text = filterText.value.trim()
  if (text === '') return {}
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch (e) {
    return { error: `Not valid JSON: ${e instanceof Error ? e.message : String(e)}` }
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return { error: 'A filter is a JSON object, such as ' + FILTER_EXAMPLE }
  }
  return { value: value as RetrievalFilter }
})

const options = computed(() =>
  (knowledgeBases.data.value ?? []).map((kb) => ({ label: kb.name, value: kb.knowledgeBaseId })),
)
const canRun = computed(
  () =>
    knowledgeBaseId.value !== null &&
    text.value.trim() !== '' &&
    numberOfResults.value !== null &&
    filter.value.error === undefined,
)

function run() {
  if (!canRun.value || knowledgeBaseId.value === null || numberOfResults.value === null) return
  retrieve.mutate({
    knowledgeBaseId: knowledgeBaseId.value,
    text: text.value,
    numberOfResults: numberOfResults.value,
    filter: filter.value.value,
    searchType: searchType.value === 'DEFAULT' ? undefined : searchType.value,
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
      <NFormItem label="Search type">
        <NRadioGroup v-model:value="searchType">
          <NRadioButton value="DEFAULT">{{ defaultLabel }}</NRadioButton>
          <NRadioButton value="SEMANTIC">Semantic</NRadioButton>
          <NRadioButton value="HYBRID" :disabled="!hybridSupported">Hybrid</NRadioButton>
        </NRadioGroup>
      </NFormItem>
      <NFormItem
        label="Metadata filter (optional)"
        :validation-status="filter.error ? 'error' : undefined"
        :feedback="filter.error"
      >
        <NInput
          v-model:value="filterText"
          type="textarea"
          class="filter"
          :autosize="{ minRows: 2, maxRows: 12 }"
          :placeholder="FILTER_EXAMPLE"
        />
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
.filter :deep(textarea) {
  font-family: monospace;
}
.ids {
  font-size: 12px;
}
</style>
