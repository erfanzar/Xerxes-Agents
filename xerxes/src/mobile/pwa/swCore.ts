// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { clip, rec, trimStr } from '../../client/wireSchema.js'

export interface ExtendableLike { waitUntil(promise: Promise<unknown>): void }
export interface FetchEventLike { readonly request: Request; respondWith(response: Promise<Response> | Response): void }
export interface PushEventLike extends ExtendableLike { readonly data: { json(): unknown; text(): string } | null }
export interface NotificationClickLike extends ExtendableLike { readonly notification: { close(): void; readonly data: unknown } }
export interface PushSubscriptionChangeLike extends ExtendableLike {
  readonly oldSubscription?: { readonly options?: { readonly applicationServerKey?: BufferSource | null } } | null; readonly newSubscription?: unknown
}
interface SwEventMap { install: ExtendableLike; activate: ExtendableLike; fetch: FetchEventLike; push: PushEventLike; notificationclick: NotificationClickLike; pushsubscriptionchange: PushSubscriptionChangeLike }
export interface CacheLike { addAll(urls: readonly string[]): Promise<void>; match(request: Request | string): Promise<Response | undefined>; put(request: Request | string, response: Response): Promise<void> }
export interface CacheStorageLike { open(name: string): Promise<CacheLike>; keys(): Promise<string[]>; delete(name: string): Promise<boolean> }
export interface SwClient { readonly url: string; focus(): Promise<unknown>; navigate?(url: string): Promise<unknown>; postMessage?(message: unknown): void }
export interface SwPushManager { getSubscription(): Promise<unknown>; subscribe(options: { readonly userVisibleOnly: boolean; readonly applicationServerKey: BufferSource }): Promise<unknown> }
export interface SwScope {
  readonly location: { readonly origin: string }; readonly caches: CacheStorageLike
  readonly registration: { showNotification(title: string, options: NotificationOptions): Promise<void>; readonly pushManager?: SwPushManager | undefined }
  readonly clients: { claim(): Promise<void>; matchAll(options: { readonly type: 'window'; readonly includeUncontrolled: boolean }): Promise<readonly SwClient[]>; openWindow(url: string): Promise<unknown> }
  readonly fetch?: ((request: Request, init?: RequestInit) => Promise<Response>) | undefined
  skipWaiting(): Promise<void>; addEventListener<K extends keyof SwEventMap>(type: K, listener: (event: SwEventMap[K]) => void): void
}
export interface SwConfig { readonly version: string; readonly shell: readonly string[]; readonly navigationTimeoutMs?: number }
export interface PushDisplay { readonly title: string; readonly options: NotificationOptions }
export type FetchDecision = 'shell' | 'navigation' | 'network'

export const PUSH_CHANGED_MESSAGE = 'xerxes.push.subscription_changed', CACHE_PREFIX = 'xerxes-shell-'
export const cacheName = (version: string): string => `${CACHE_PREFIX}${version}`
const TASK_PATH = /^\/w\/[^/]+\/s\/[^/]+$/

export function fetchDecision(input: { readonly method: string; readonly url: string; readonly origin: string; readonly mode: string; readonly shell: ReadonlySet<string> }): FetchDecision {
  if (input.method !== 'GET') return 'network'
  let url: URL
  try { url = new URL(input.url) } catch { return 'network' }
  if (url.origin !== input.origin || url.pathname.startsWith('/api/') || url.pathname.startsWith('/relay/') || url.pathname.startsWith('/voice-models/')) return 'network'
  return input.mode === 'navigate' ? 'navigation' : input.shell.has(url.pathname) ? 'shell' : 'network'
}

export function safeTaskPath(value: unknown, origin: string): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > 600) return '/'
  let url: URL
  try { url = new URL(value, origin) } catch { return '/' }
  return url.origin !== origin ? '/' : url.pathname === '/xerxes' ? '/xerxes' : TASK_PATH.test(url.pathname) ? url.pathname : '/'
}

export function pushDisplay(data: unknown, origin: string): PushDisplay {
  const r = rec(data), tag = typeof r.tag === 'string' && r.tag.length <= 100 ? r.tag : undefined
  return {
    title: clip(trimStr(r.title) ?? 'Xerxes', 60),
    options: { body: clip(trimStr(r.body) ?? 'Open Xerxes to see what needs you.', 120), ...(tag === undefined ? {} : { tag }), data: { url: safeTaskPath(r.url, origin) } },
  }
}

export function installServiceWorker(scope: SwScope, config: SwConfig): void {
  const name = cacheName(config.version), shell: ReadonlySet<string> = new Set(config.shell), { origin } = scope.location
  const fetchFn = (req: Request, init?: RequestInit): Promise<Response> => (scope.fetch ? scope.fetch(req, init) : fetch(req, init))
  const navigationTimeoutMs = config.navigationTimeoutMs ?? 3_500

  scope.addEventListener('install', event => { event.waitUntil(scope.caches.open(name).then(c => c.addAll(config.shell)).then(() => scope.skipWaiting())) })
  scope.addEventListener('activate', event => {
    event.waitUntil((async () => {
      for (const key of await scope.caches.keys()) if (key.startsWith(CACHE_PREFIX) && key !== name) await scope.caches.delete(key)
      await scope.clients.claim()
    })())
  })
  scope.addEventListener('fetch', event => {
    const decision = fetchDecision({ method: event.request.method, url: event.request.url, origin, mode: event.request.mode, shell })
    if (decision === 'network') return
    if (decision === 'shell') {
      event.respondWith((async () => {
        const cache = await scope.caches.open(name), hit = await cache.match(event.request)
        if (hit) return hit
        const response = await fetchFn(event.request)
        if (response.ok && response.type === 'basic') await cache.put(event.request, response.clone())
        return response
      })())
      return
    }
    event.respondWith((async () => {
      const network = fetchFn(event.request); network.catch(() => undefined)
      const cachedShell = async (): Promise<Response | undefined> => (await scope.caches.open(name)).match('/index.html')
      let timer: ReturnType<typeof setTimeout> | undefined
      const timedOut = new Promise<'timeout'>(r => { timer = setTimeout(() => r('timeout'), navigationTimeoutMs) })
      try {
        const first = await Promise.race([network, timedOut])
        return first !== 'timeout' ? first : (await cachedShell()) ?? await network
      } catch (error) {
        const fallback = await cachedShell()
        if (fallback) return fallback
        throw error
      } finally { if (timer !== undefined) clearTimeout(timer) }
    })())
  })
  scope.addEventListener('push', event => {
    let payload: unknown
    try { payload = event.data ? event.data.json() : undefined } catch { payload = undefined }
    const display = pushDisplay(payload, origin)
    event.waitUntil(scope.registration.showNotification(display.title, display.options))
  })
  scope.addEventListener('pushsubscriptionchange', event => {
    event.waitUntil((async () => {
      const manager = scope.registration.pushManager, key = event.oldSubscription?.options?.applicationServerKey
      if (manager !== undefined && event.newSubscription == null && key) {
        try { if (await manager.getSubscription() === null) await manager.subscribe({ userVisibleOnly: true, applicationServerKey: key }) } catch { /* refused */ }
      }
      for (const client of await scope.clients.matchAll({ type: 'window', includeUncontrolled: true }))
        if (client.url.startsWith(origin)) client.postMessage?.({ type: PUSH_CHANGED_MESSAGE })
    })())
  })
  scope.addEventListener('notificationclick', event => {
    event.notification.close()
    const target = safeTaskPath(rec(event.notification.data).url, origin)
    event.waitUntil((async () => {
      const mine = (await scope.clients.matchAll({ type: 'window', includeUncontrolled: true })).find(c => c.url.startsWith(origin))
      if (mine) {
        await mine.focus()
        if (mine.navigate) { try { await mine.navigate(target); return } catch { /* open new window */ } }
      }
      await scope.clients.openWindow(target)
    })())
  })
}
