// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Screens with an address of their own. `inbox` is the home screen ("For you"). */
const SIMPLE_ROUTES = ['tasks', 'you', 'xerxes', 'usage', 'devices', 'model', 'autopilot', 'watch', 'safety', 'pair'] as const
type SimpleRouteName = (typeof SIMPLE_ROUTES)[number]

export type Route =
  | { [N in 'inbox' | SimpleRouteName]: { readonly name: N } }['inbox' | SimpleRouteName]
  | { readonly name: 'task'; readonly workspaceId: string; readonly sessionId: string }

export const TAB_ROUTES = ['inbox', 'tasks', 'you'] as const
export type TabName = (typeof TAB_ROUTES)[number]

export const isTabRoute = (route: Route): boolean => (TAB_ROUTES as readonly string[]).includes(route.name)

/** The tab a screen belongs to. The Xerxes chat belongs to none: it is one tap away from all of them. */
export function tabOf(route: Route): TabName | undefined {
  switch (route.name) {
    case 'inbox': case 'tasks': case 'you': return route.name
    case 'task': return 'tasks'
    case 'usage': case 'devices': case 'model': case 'autopilot': case 'watch': case 'safety': return 'you'
    case 'xerxes': case 'pair': return undefined
  }
}

export function parseRoute(pathname: string): Route {
  const parts = pathname.split('/').filter(Boolean)
  const head = parts[0]
  if (parts.length === 1) {
    // `/task` was the address of the old Task tab before a task was picked.
    const name = head === 'task' ? 'tasks' : SIMPLE_ROUTES.find(r => r === head)
    return { name: name ?? 'inbox' }
  }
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
  if (route.name === 'task') return `/w/${encodeURIComponent(route.workspaceId)}/s/${encodeURIComponent(route.sessionId)}`
  return `/${route.name}`
}

export const taskRoute = (workspaceId: string, sessionId: string): Route => ({ name: 'task', workspaceId, sessionId })

export interface Router {
  path(): string
  subscribe(listener: () => void): () => void
  navigate(route: Route, options?: { readonly replace?: boolean }): void
  /** Return to the previous screen, or to `fallback` when this one was opened directly (a notification, a link). */
  back(fallback: Route): void
}

export function createMemoryRouter(initial = '/'): Router {
  const stack = [initial]
  const listeners = new Set<() => void>()
  const notify = (): void => { for (const l of [...listeners]) l() }
  const navigate: Router['navigate'] = (route, options = {}) => {
    const next = routeHref(route)
    if (next === stack.at(-1)) return
    if (options.replace === true) stack.pop()
    stack.push(next)
    notify()
  }
  return {
    path: () => stack.at(-1) ?? '/',
    subscribe: l => { listeners.add(l); return () => { listeners.delete(l) } },
    navigate,
    back(fallback) {
      if (stack.length > 1) { stack.pop(); notify() } else navigate(fallback, { replace: true })
    },
  }
}

export function createBrowserRouter(win: Window): Router {
  const listeners = new Set<() => void>()
  const notify = (): void => { for (const l of [...listeners]) l() }
  let attached = false
  /** How many screens of this app are behind the current one. Kept in the history entry so a reload keeps it. */
  const depth = (): number => {
    const state: unknown = win.history.state
    return typeof state === 'object' && state !== null && 'depth' in state && typeof state.depth === 'number' ? state.depth : 0
  }
  const navigate: Router['navigate'] = (route, options = {}) => {
    const next = routeHref(route)
    if (next === win.location.pathname) return
    if (options.replace === true) win.history.replaceState({ depth: depth() }, '', next)
    else win.history.pushState({ depth: depth() + 1 }, '', next)
    notify()
  }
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
    navigate,
    back(fallback) {
      if (depth() > 0) win.history.back()
      else navigate(fallback, { replace: true })
    },
  }
}
