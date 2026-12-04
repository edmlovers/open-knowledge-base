<script setup lang="ts">
// Laid out like Bedrock's "Create knowledge base with vector store" page:
// details, embeddings model, vector database. Retrieval settings are an okb
// addition: Bedrock only takes a search type per Retrieve request.
import { computed, reactive, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import {
  NAlert,
  NButton,
  NCard,
  NCode,
  NCollapse,
  NCollapseItem,
  NDescriptions,
  NDescriptionsItem,
  NForm,
  NFormItem,
  NGrid,
  NFormItemGi,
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
import type { SearchType } from '../api/client'
import { useCreateKnowledgeBase } from '../api/knowledgeBases'
import {
  DEFAULT_FIELD_MAPPING,
  DESCRIPTION_MAX,
  columnError,
  nameError,
  suggestedName,
  tableNameError,
} from '../knowledgeBaseRules'

const router = useRouter()

const name = ref(suggestedName())
const description = ref('')
const embeddingModelId = ref<string | null>(null)
const vectorStoreId = ref<string | null>(null)
const defaultSearchType = ref<SearchType>('SEMANTIC')
const tableName = ref('')
const fieldMapping = reactive({ ...DEFAULT_FIELD_MAPPING })

type Field = keyof typeof DEFAULT_FIELD_MAPPING
const fields: { key: Field; label: string; type: string }[] = [
  { key: 'primaryKeyField', label: 'Primary key', type: 'text or uuid' },
  { key: 'vectorField', label: 'Vector field', type: 'vector(n)' },
  { key: 'textField', label: 'Text field', type: 'text' },
  { key: 'metadataField', label: 'Metadata field', type: 'jsonb' },
]

const nameTouched = ref(false)
const nameMessage = computed(() => (nameTouched.value ? nameError(name.value) : undefined))
const tableTouched = ref(false)
const tableMessage = computed(() =>
  tableTouched.value ? tableNameError(tableName.value) : undefined,
)
const fieldsValid = computed(() => fields.every((f) => columnError(fieldMapping[f.key]) === undefined))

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

// The command that creates a matching table, for the user to run first.
const createTableCommand = computed(() => {
  const args = ['okb vector-table sql']
  if (vectorStoreId.value) args.push(`--store ${vectorStoreId.value}`)
  args.push(`--table ${tableName.value || '<table>'}`)
  args.push(`--embedding-model ${embeddingModelId.value ?? '<model>'}`)
  const flags: Record<Field, string> = {
    primaryKeyField: '--primary-key-field',
    vectorField: '--vector-field',
    textField: '--text-field',
    metadataField: '--metadata-field',
  }
  for (const f of fields) {
    if (fieldMapping[f.key] !== DEFAULT_FIELD_MAPPING[f.key]) {
      args.push(`${flags[f.key]} ${fieldMapping[f.key]}`)
    }
  }
  return `${args.join(' \\\n    ')} \\\n    --apply`
})

const catalogFailed = computed(() => embeddingModels.isError.value || vectorStores.isError.value)

function retry() {
  if (embeddingModels.isError.value) void embeddingModels.refetch()
  if (vectorStores.isError.value) void vectorStores.refetch()
}

function cancel() {
  void router.push({ name: 'knowledge-bases' })
}

const create = useCreateKnowledgeBase()

const canSubmit = computed(
  () =>
    nameError(name.value) === undefined &&
    tableNameError(tableName.value) === undefined &&
    fieldsValid.value &&
    embeddingModelId.value !== null &&
    vectorStoreId.value !== null &&
    !create.isPending.value,
)

function submit() {
  nameTouched.value = true
  tableTouched.value = true
  if (!canSubmit.value || embeddingModelId.value === null || vectorStoreId.value === null) return
  const trimmed = description.value.trim()
  create.mutate(
    {
      name: name.value,
      description: trimmed.length > 0 ? trimmed : null,
      knowledgeBaseConfiguration: {
        vectorKnowledgeBaseConfiguration: { embeddingModelId: embeddingModelId.value },
      },
      storageConfiguration: {
        vectorStoreId: vectorStoreId.value,
        tableName: tableName.value,
        fieldMapping: { ...fieldMapping },
      },
      defaultSearchType: defaultSearchType.value,
    },
    {
      onSuccess: (kb) =>
        void router.push({ name: 'knowledge-base', params: { id: kb.knowledgeBaseId } }),
    },
  )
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
        The knowledge base stores its chunks in a table you create beforehand, one table per
        knowledge base. It cannot be changed after the knowledge base is created.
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

      <NFormItem
        label="Table name"
        class="table-name"
        :validation-status="tableMessage ? 'error' : undefined"
        :feedback="tableMessage"
      >
        <NInput
          v-model:value="tableName"
          placeholder="docs or schema.docs"
          @blur="tableTouched = true"
        />
      </NFormItem>

      <NCollapse>
        <NCollapseItem title="Field mapping" name="fields">
          <NText depth="3" class="hint">
            The table's columns for each field. Keep the defaults for a table made by the command
            below.
          </NText>
          <NGrid :cols="2" :x-gap="16">
            <NFormItemGi
              v-for="f in fields"
              :key="f.key"
              :label="`${f.label} (${f.type})`"
              :validation-status="columnError(fieldMapping[f.key]) ? 'error' : undefined"
              :feedback="columnError(fieldMapping[f.key])"
            >
              <NInput v-model:value="fieldMapping[f.key]" />
            </NFormItemGi>
          </NGrid>
        </NCollapseItem>
        <NCollapseItem title="How to create the table" name="command">
          <NText depth="3" class="hint">
            Run this where okb's config file is. Leave out <code>--apply</code> to print the SQL
            for review instead.
          </NText>
          <NCode :code="createTableCommand" language="bash" word-wrap class="command" />
        </NCollapseItem>
      </NCollapse>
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

    <NAlert
      v-if="create.isError.value"
      type="error"
      title="The knowledge base was not created"
      class="section"
    >
      {{ create.error.value?.message }}
    </NAlert>

    <NSpace justify="end">
      <NButton :disabled="create.isPending.value" @click="cancel">Cancel</NButton>
      <NButton
        type="primary"
        :disabled="!canSubmit"
        :loading="create.isPending.value"
        @click="submit"
      >
        Create knowledge base
      </NButton>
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
.table-name {
  margin-top: 16px;
}
.command {
  display: block;
  padding: 12px;
  border-radius: 4px;
  background: rgba(0, 0, 0, 0.04);
}
</style>
