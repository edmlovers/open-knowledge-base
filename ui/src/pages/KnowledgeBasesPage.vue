<script setup lang="ts">
import { RouterLink } from 'vue-router'
import { NButton, NEmpty, NH2, NSpace } from 'naive-ui'
</script>

<template>
  <NSpace justify="space-between" align="center">
    <NH2>Knowledge bases</NH2>
    <RouterLink :to="{ name: 'create-knowledge-base' }" custom v-slot="{ navigate }">
      <NButton type="primary" @click="navigate">Create knowledge base</NButton>
    </RouterLink>
  </NSpace>
  <NEmpty description="No knowledge bases yet" />
</template>
