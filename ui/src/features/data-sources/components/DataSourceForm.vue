<script setup lang="ts">
// Laid out like Bedrock's data source page: details, S3 location, parsing
// and chunking, deletion policy. Every field stays editable: a change applies
// from the next sync.
import { computed, reactive, toRefs } from 'vue'
import {
  NAlert,
  NButton,
  NCard,
  NForm,
  NFormItem,
  NGrid,
  NGi,
  NInput,
  NInputNumber,
  NRadio,
  NRadioGroup,
  NSelect,
  NSpace,
  NText,
} from 'naive-ui'
import { useS3Connections } from '@/features/catalog/api'
import type { DataSource, DataSourceRequest } from '../api'
import {
  DEFAULT_MAX_TOKENS,
  DEFAULT_OVERLAP,
  DESCRIPTION_MAX,
  MAX_OVERLAP,
  MAX_TOKENS_LIMIT,
  bucketError,
  nameError,
  prefixError,
} from '../rules'

const props = defineProps<{
  /** The data source being edited; absent when creating one. */
  initial?: DataSource
  submitLabel: string
  pending: boolean
  error?: string
}>()

const emit = defineEmits<{ submit: [request: DataSourceRequest]; cancel: [] }>()

type Chunking = 'FIXED_SIZE' | 'NONE'

function initialState() {
  const ds = props.initial
  const s3 = ds?.dataSourceConfiguration.s3Configuration
  const chunking = ds?.vectorIngestionConfiguration.chunkingConfiguration
  const fixed = chunking?.chunkingStrategy === 'FIXED_SIZE' ? chunking : undefined
  return {
    name: ds?.name ?? `data-source-${Math.random().toString(36).slice(2, 7)}`,
    description: ds?.description ?? '',
    bucketName: s3?.bucketName ?? '',
    inclusionPrefix: s3?.inclusionPrefixes?.[0] ?? '',
    connectionId: (s3?.connectionId ?? null) as string | null,
    parsingStrategy: ds?.vectorIngestionConfiguration.parsingConfiguration?.parsingStrategy ?? 'NATIVE',
    chunkingStrategy: (chunking?.chunkingStrategy ?? 'FIXED_SIZE') as Chunking,
    maxTokens: fixed?.fixedSizeChunkingConfiguration?.maxTokens ?? DEFAULT_MAX_TOKENS,
    overlapPercentage:
      fixed?.fixedSizeChunkingConfiguration?.overlapPercentage ?? DEFAULT_OVERLAP,
    dataDeletionPolicy: ds?.dataDeletionPolicy ?? 'DELETE',
  }
}

const {
  name,
  description,
  bucketName,
  inclusionPrefix,
  connectionId,
  parsingStrategy,
  chunkingStrategy,
  maxTokens,
  overlapPercentage,
  dataDeletionPolicy,
} = toRefs(reactive(initialState()))
const touched = reactive({ name: false, bucket: false })
/** Parsing and chunking are fixed once the data source exists. */
const editing = props.initial !== undefined

const errors = computed(() => ({
  name: touched.name ? nameError(name.value) : undefined,
  bucket: touched.bucket ? bucketError(bucketName.value) : undefined,
  prefix: prefixError(inclusionPrefix.value),
}))

const valid = computed(
  () =>
    nameError(name.value) === undefined &&
    bucketError(bucketName.value) === undefined &&
    errors.value.prefix === undefined &&
    connectionId.value !== null &&
    (chunkingStrategy.value === 'NONE' ||
      (maxTokens.value !== null && overlapPercentage.value !== null)),
)

const connections = useS3Connections()
const connectionOptions = computed(() =>
  (connections.data.value ?? []).map((c) => ({ value: c.id, label: c.displayName })),
)

const parsingOptions = [{ value: 'NATIVE', label: 'Built-in parsers (txt, md, html, csv, docx, pdf)' }]

function optional(value: string): string | null {
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : null
}

function submit() {
  touched.name = true
  touched.bucket = true
  if (!valid.value || props.pending || connectionId.value === null) return
  emit('submit', {
    name: name.value,
    description: optional(description.value),
    dataSourceConfiguration: {
      type: 'S3',
      s3Configuration: {
        connectionId: connectionId.value,
        bucketName: bucketName.value,
        inclusionPrefixes: inclusionPrefix.value ? [inclusionPrefix.value] : [],
      },
    },
    vectorIngestionConfiguration: editing ? undefined : {
      parsingConfiguration: { parsingStrategy: parsingStrategy.value },
      chunkingConfiguration:
        chunkingStrategy.value === 'NONE'
          ? { chunkingStrategy: 'NONE' }
          : {
              chunkingStrategy: 'FIXED_SIZE',
              fixedSizeChunkingConfiguration: {
                maxTokens: maxTokens.value,
                overlapPercentage: overlapPercentage.value,
              },
            },
    },
    dataDeletionPolicy: dataDeletionPolicy.value,
  })
}
</script>

<template>
  <NForm label-placement="top" class="form">
    <NCard title="Data source details" class="section">
      <NFormItem
        label="Data source name"
        :validation-status="errors.name ? 'error' : undefined"
        :feedback="errors.name"
      >
        <NInput v-model:value="name" @blur="touched.name = true" />
      </NFormItem>
      <NFormItem label="Description - optional">
        <NInput
          v-model:value="description"
          type="textarea"
          :maxlength="DESCRIPTION_MAX"
          show-count
          :autosize="{ minRows: 2 }"
        />
      </NFormItem>
    </NCard>

    <NCard title="S3 location" class="section">
      <NText depth="3" class="hint">
        The bucket is read through an S3 connection the admin declared in the config file. Saving
        checks that the bucket can be listed through it.
      </NText>
      <NFormItem label="S3 connection">
        <NSelect
          v-model:value="connectionId"
          :options="connectionOptions"
          :loading="connections.isPending.value"
          placeholder="Select a connection"
        />
      </NFormItem>
      <NAlert v-if="connections.isError.value" type="error" class="section">
        Cannot load the S3 connections.
        <NButton text type="primary" @click="connections.refetch()">Try again</NButton>
      </NAlert>
      <NAlert
        v-else-if="connections.data.value?.length === 0"
        type="warning"
        class="section"
      >
        No S3 connection is configured. Ask the admin to add one under
        <code>[s3_connections]</code> in the config file.
      </NAlert>
      <NFormItem
        label="Bucket name"
        :validation-status="errors.bucket ? 'error' : undefined"
        :feedback="errors.bucket"
      >
        <NInput v-model:value="bucketName" placeholder="my-docs" @blur="touched.bucket = true" />
      </NFormItem>
      <NFormItem
        label="Inclusion prefix - optional"
        :validation-status="errors.prefix ? 'error' : undefined"
        :feedback="errors.prefix ?? 'Only objects under this prefix are ingested. Empty: the whole bucket.'"
      >
        <NInput v-model:value="inclusionPrefix" placeholder="docs/" />
      </NFormItem>
    </NCard>

    <NCard title="Parsing and chunking" class="section">
      <NText depth="3" class="hint">
        <template v-if="editing">
          These cannot change. To parse or chunk differently, create a new data source with the
          new settings, then delete this one.
        </template>
        <template v-else>These cannot change once the data source is created.</template>
      </NText>
      <NFormItem label="Parsing strategy">
        <NSelect v-model:value="parsingStrategy" :options="parsingOptions" :disabled="editing" />
      </NFormItem>
      <NFormItem label="Chunking strategy">
        <NRadioGroup v-model:value="chunkingStrategy" :disabled="editing">
          <NSpace vertical>
            <NRadio value="FIXED_SIZE">Fixed-size chunking</NRadio>
            <NRadio value="NONE">No chunking: each document is one chunk</NRadio>
          </NSpace>
        </NRadioGroup>
      </NFormItem>
      <NGrid v-if="chunkingStrategy === 'FIXED_SIZE'" :cols="2" :x-gap="16">
        <NGi><NFormItem label="Max tokens per chunk">
          <NInputNumber
            v-model:value="maxTokens"
            :min="1"
            :max="MAX_TOKENS_LIMIT"
            :disabled="editing"
          />
        </NFormItem></NGi>
        <NGi><NFormItem label="Overlap between chunks (%)">
          <NInputNumber
            v-model:value="overlapPercentage"
            :min="0"
            :max="MAX_OVERLAP"
            :disabled="editing"
          />
        </NFormItem></NGi>
      </NGrid>
    </NCard>

    <NCard title="Data deletion policy" class="section">
      <NRadioGroup v-model:value="dataDeletionPolicy">
        <NSpace vertical>
          <NRadio value="DELETE">Delete: remove its chunks from the vector store with it (from a later release)</NRadio>
          <NRadio value="RETAIN">Retain: keep its chunks in the vector store</NRadio>
        </NSpace>
      </NRadioGroup>
    </NCard>

    <NAlert v-if="error" type="error" title="The data source was not saved" class="section">
      {{ error }}
    </NAlert>

    <NSpace justify="end">
      <NButton :disabled="pending" @click="emit('cancel')">Cancel</NButton>
      <NButton type="primary" :disabled="!valid" :loading="pending" @click="submit">
        {{ submitLabel }}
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
</style>
