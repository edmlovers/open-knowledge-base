import type { RouteRecordRaw } from 'vue-router'

export const dataSourceRoutes: RouteRecordRaw[] = [
  {
    path: '/knowledge-bases/:id/data-sources/new',
    name: 'create-data-source',
    component: () => import('./pages/CreateDataSourcePage.vue'),
  },
  {
    path: '/knowledge-bases/:id/data-sources/:dataSourceId',
    name: 'data-source',
    component: () => import('./pages/DataSourcePage.vue'),
  },
  {
    path: '/knowledge-bases/:id/data-sources/:dataSourceId/edit',
    name: 'edit-data-source',
    component: () => import('./pages/EditDataSourcePage.vue'),
  },
]
