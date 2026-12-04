<script setup lang="ts">
// Laid out like Bedrock's "Create knowledge base with vector store" page:
// details, embeddings model, vector database. Retrieval settings are an okb
// addition: Bedrock only takes a search type per Retrieve request.
import { computed, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import {
  NAlert,
  NButton,
  NCard,
  NDescriptions,
  NDescriptionsItem,
  NForm,
  NFormItem,
  NH2,
  NInput,
  NRadio,
  NRadioGroup,
  NSelect,
  NSpace,
  NTag,
  NText,
  type SelectOption,
} from 'naive-ui'
import { useEmbeddingModels, useVectorStores } from '../api/catalog'
import { DESCRIPTION_MAX, nameError, suggestedName } from '../knowledgeBaseRules'

type SearchType = 'SEMANTIC' | 'HYBRID'

const router = useRouter()

const name = ref(suggestedName())
const description = ref('')
const embeddingModelId = ref<string | null>(null)
const vectorStoreId = ref<string | null>(null)
const defaultSearchType = ref<SearchType>('SEMANTIC')

const nameTouched = ref(false)
const nameMessage = computed(() => (nameTouched.value ? nameError(name.value) : undefined))

const embeddingModels = useEmbeddingModels()
const vectorStores = useVectorStores()

const embeddingModelOptions = computed<SelectOption[]>(() =>
  (embeddingModels.data.value ?? []).map((m) => ({ value: m.id, label: m.displayName })),
)
const vectorStoreOptions = computed<SelectOption[]>(() =>
  (vectorStores.data.value ?? []).map((s) => ({ value: s.id, label: s.displayName })),
)

const selectedModel = computed(() =>
  embeddingModels.data.value?.find((m) => m.id === embeddingModelId.value),
)
const selectedStore = computed(() =>
  vectorStores.data.value?.find((s) => s.id === vectorStoreId.value),
)
const hybridSupported = computed(() => selectedStore.value?.capabilities.hybridSearch ?? false)

// A store without hybrid search cannot default to it.
watch(hybridSupported, (supported) => {
  if (!supported) defaultSearchType.value = 'SEMANTIC'
})

const catalogFailed = computed(() => embeddingModels.isError.value || vectorStores.isError.value)

function retry() {
  if (embeddingModels.isError.value) void embeddingModels.refetch()
  if (vectorStores.isError.value) void vectorStores.refetch()
}

function cancel() {
  void router.push({ name: 'knowledge-bases' })
}
</script>

<template>
  <NH2>Create knowledge base</NH2>

  <NAlert v-if="catalogFailed" type="error" title="Cannot load the catalog" class="section">
    The server did not return the available models and stores.
    <NButton text type="primary" @click="retry">Try again</NButton>
  </NAlert>

  <NForm label-placement="top" class="form">
    <NCard title="Knowledge base details" class="section">
      <NFormItem
        label="Knowledge base name"
        :validation-status="nameMessage ? 'error' : undefined"
        :feedback="nameMessage"
      >
        <NInput v-model:value="name" @blur="nameTouched = true" />
      </NFormItem>
      <NFormItem label="Description - optional">
        <NInput
          v-model:value="description"
          type="textarea"
          placeholder="What this knowledge base contains"
          :maxlength="DESCRIPTION_MAX"
          show-count
          :autosize="{ minRows: 2 }"
        />
      </NFormItem>
    </NCard>

    <NCard title="Embeddings model" class="section">
      <NText depth="3" class="hint">
        The model turns your documents into vectors. It cannot be changed after the knowledge base
        is created.
      </NText>
      <NFormItem label="Embeddings model">
        <NSelect
          v-model:value="embeddingModelId"
          :options="embeddingModelOptions"
          :loading="embeddingModels.isPending.value"
          :disabled="embeddingModels.isError.value"
          placeholder="Select a model"
        />
      </NFormItem>
      <NDescriptions v-if="selectedModel" label-placement="left" :column="1" size="small">
        <NDescriptionsItem label="Vector dimensions">{{ selectedModel.dimensions }}</NDescriptionsItem>
        <NDescriptionsItem label="Embeddings type">Floating-point vector (float32)</NDescriptionsItem>
      </NDescriptions>
    </NCard>

    <NCard title="Vector database" class="section">
      <NText depth="3" class="hint">
        okb creates a dedicated table for this knowledge base in the store you choose. It cannot be
        changed after the knowledge base is created.
      </NText>
      <NFormItem label="Vector store">
        <NSelect
          v-model:value="vectorStoreId"
          :options="vectorStoreOptions"
          :loading="vectorStores.isPending.value"
          :disabled="vectorStores.isError.value"
          placeholder="Select a vector store"
        />
      </NFormItem>
      <NDescriptions v-if="selectedStore" label-placement="left" :column="1" size="small">
        <NDescriptionsItem label="Type">{{ selectedStore.kind }}</NDescriptionsItem>
        <NDescriptionsItem label="Hybrid search">
          <NTag :type="hybridSupported ? 'success' : 'default'" size="small" :bordered="false">
            {{ hybridSupported ? 'Supported' : 'Not supported' }}
          </NTag>
        </NDescriptionsItem>
      </NDescriptions>
    </NCard>

    <NCard title="Retrieval" class="section">
      <NFormItem label="Default search type">
        <NRadioGroup v-model:value="defaultSearchType">
          <NSpace vertical>
            <NRadio value="SEMANTIC">Semantic: vector similarity only</NRadio>
            <NRadio value="HYBRID" :disabled="!hybridSupported">
              Hybrid: vector similarity combined with keyword search
            </NRadio>
          </NSpace>
        </NRadioGroup>
      </NFormItem>
      <NText depth="3" class="hint">
        Used when a Retrieve request does not set <code>overrideSearchType</code>. Hybrid needs a
        vector store that supports it.
      </NText>
    </NCard>

    <NSpace justify="end">
      <NButton @click="cancel">Cancel</NButton>
      <!-- Submitting comes with the knowledge base endpoints. -->
      <NButton type="primary" disabled>Create knowledge base</NButton>
    </NSpace>
  </NForm>
</template>

<style scoped>
.form {
  max-width: 720px;
}
.section {
  margin-bottom: 16px;
}
.hint {
  display: block;
  margin-bottom: 12px;
}
</style>
