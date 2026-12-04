<script setup lang="ts">
import { computed, h } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'
import {
  NConfigProvider,
  NLayout,
  NLayoutContent,
  NLayoutSider,
  NMenu,
  NMessageProvider,
  type MenuOption,
} from 'naive-ui'

const route = useRoute()

const link = (to: string, label: string) => () => h(RouterLink, { to }, { default: () => label })

const menu: MenuOption[] = [
  { key: 'knowledge-bases', label: link('/knowledge-bases', 'Knowledge bases') },
  { key: 'playground', label: link('/playground', 'Retrieve playground') },
]

// Sub-pages keep their section highlighted in the menu.
const active = computed(() =>
  route.path.startsWith('/knowledge-bases') ? 'knowledge-bases' : String(route.name ?? ''),
)
</script>

<template>
  <NConfigProvider>
    <NMessageProvider>
      <NLayout has-sider style="height: 100vh">
        <NLayoutSider bordered :width="220">
          <div class="brand">okb</div>
          <NMenu :options="menu" :value="active" />
        </NLayoutSider>
        <NLayoutContent content-style="padding: 24px">
          <RouterView />
        </NLayoutContent>
      </NLayout>
    </NMessageProvider>
  </NConfigProvider>
</template>

<style scoped>
.brand {
  padding: 16px 24px;
  font-weight: 600;
  font-size: 18px;
}
</style>
