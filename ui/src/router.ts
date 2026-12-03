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
      path: '/playground',
      name: 'playground',
      component: () => import('./pages/PlaygroundPage.vue'),
    },
  ],
})
