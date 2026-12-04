import type { RouteRecordRaw } from 'vue-router'

export const knowledgeBaseRoutes: RouteRecordRaw[] = [
  {
    path: '/knowledge-bases',
    name: 'knowledge-bases',
    component: () => import('./pages/KnowledgeBasesPage.vue'),
  },
  {
    path: '/knowledge-bases/new',
    name: 'create-knowledge-base',
    component: () => import('./pages/CreateKnowledgeBasePage.vue'),
  },
  {
    path: '/knowledge-bases/:id',
    name: 'knowledge-base',
    component: () => import('./pages/KnowledgeBasePage.vue'),
  },
]
