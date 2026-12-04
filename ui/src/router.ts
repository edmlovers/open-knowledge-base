import { createRouter, createWebHistory } from 'vue-router'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/knowledge-bases' },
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
    {
      path: '/playground',
      name: 'playground',
      component: () => import('./pages/PlaygroundPage.vue'),
    },
  ],
})
