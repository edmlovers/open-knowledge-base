import { createRouter, createWebHistory } from 'vue-router'
import { knowledgeBaseRoutes } from '@/features/knowledge-bases/routes'
import { playgroundRoutes } from '@/features/playground/routes'

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/knowledge-bases' },
    ...knowledgeBaseRoutes,
    ...playgroundRoutes,
  ],
})
