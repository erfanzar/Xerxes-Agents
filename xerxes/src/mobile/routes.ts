// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type Route =
  | { readonly name: 'inbox' | 'xerxes' | 'usage' | 'pair' }
  | { readonly name: 'task'; readonly workspaceId?: string; readonly sessionId?: string }

export const TAB_ROUTES = ['inbox', 'task', 'xerxes', 'usage'] as const
export type TabName = (typeof TAB_ROUTES)[number]

const SIMPLE_ROUTES: ReadonlySet<string> = new Set(['task', 'xerxes', 'usage', 'pair'])

export function parseRoute(pathname: string): Route {
  const parts = pathname.split('/').filter(Boolean)
  const head = parts[0]
  if (head === undefined) return { name: 'inbox' }
  if (parts.length === 1) return SIMPLE_ROUTES.has(head) ? { name: head as Route['name'] } : { name: 'inbox' }
  if (head === 'w' && parts.length === 4 && parts[2] === 's') {
    try {
      const workspaceId = decodeURIComponent(parts[1] ?? '')
      const sessionId = decodeURIComponent(parts[3] ?? '')
      if (workspaceId && sessionId) return { name: 'task', workspaceId, sessionId }
    } catch { return { name: 'inbox' } }
  }
  return { name: 'inbox' }
}

export function routeHref(route: Route): string {
  if (route.name === 'inbox') return '/'
  if (route.name === 'task') {
    return route.workspaceId !== undefined && route.sessionId !== undefined
      ? `/w/${encodeURIComponent(route.workspaceId)}/s/${encodeURIComponent(route.sessionId)}`
      : '/task'
  }
  return `/${route.name}`
}

export const taskRoute = (workspaceId: string, sessionId: string): Route => ({ name: 'task', workspaceId, sessionId })

export interface Router {
  path(): string
  subscribe(listener: () => void): () => void
  navigate(route: Route, options?: { readonly replace?: boolean }): void
}

export function createMemoryRouter(initial = '/'): Router {
  let current = initial
  const listeners = new Set<() => void>()
  return {
    path: () => current,
    subscribe: l => { listeners.add(l); return () => { listeners.delete(l) } },
    navigate(route) {
      const next = routeHref(route)
      if (next === current) return
      current = next
      for (const l of [...listeners]) l()
    },
  }
}

export function createBrowserRouter(win: Window): Router {
  const listeners = new Set<() => void>()
  const notify = (): void => { for (const l of [...listeners]) l() }
  let attached = false
  return {
    path: () => win.location.pathname,
    subscribe(listener) {
      listeners.add(listener)
      if (!attached) { attached = true; win.addEventListener('popstate', notify) }
      return () => {
        listeners.delete(listener)
        if (listeners.size === 0 && attached) { attached = false; win.removeEventListener('popstate', notify) }
      }
    },
    navigate(route, options = {}) {
      const next = routeHref(route)
      if (next === win.location.pathname) return
      if (options.replace === true) win.history.replaceState(null, '', next)
      else win.history.pushState(null, '', next)
      notify()
    },
  }
}
