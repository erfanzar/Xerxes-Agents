// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { rec, str } from '../../client/wireSchema.js'
import { HUB_HTTP, type HubHttp } from '../api.js'

export type PushState = 'unsupported' | 'blocked' | 'available' | 'enabled'
export type PushOutcome = { readonly ok: true } | { readonly ok: false; readonly message: string }
export interface PushService { state(): Promise<PushState>; enable(): Promise<PushOutcome>; disable(): Promise<PushOutcome>; resync(): Promise<PushOutcome | { readonly ok: 'skipped' }> }
export interface PushSubscriptionLike { toJSON(): unknown; unsubscribe?(): Promise<boolean> }
export interface PushRegistrationLike {
  readonly pushManager: {
    getSubscription(): Promise<PushSubscriptionLike | null>
    subscribe(options: { readonly userVisibleOnly: boolean; readonly applicationServerKey: BufferSource }): Promise<PushSubscriptionLike>
  }
}
export interface PushEnv {
  readonly http: Pick<HubHttp, 'json' | 'csrf' | 'refresh'> & Partial<Pick<HubHttp, 'ensureFresh'>>
  readonly ready?: (() => Promise<PushRegistrationLike>) | undefined
  readonly permission: () => NotificationPermission | 'unsupported'; readonly requestPermission: () => Promise<NotificationPermission>
}

export function urlBase64ToBytes(value: string): Uint8Array<ArrayBuffer> {
  const binary = atob(value.replace(/-/g, '+').replace(/_/g, '/').padEnd(Math.ceil(value.length / 4) * 4, '='))
  const bytes = new Uint8Array(new ArrayBuffer(binary.length))
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i)
  return bytes
}

const fail = (message: string): PushOutcome => ({ ok: false, message })
const EXPIRED = 'Your session with the Hub expired. Try again in a moment.'

export function createPushService(env: PushEnv): PushService {
  const freshSession = async (): Promise<boolean> =>
    (env.http.ensureFresh ? await env.http.ensureFresh() : (env.http.csrf() === undefined ? await env.http.refresh() : { status: 'ok' as const })).status === 'ok'

  async function save(subscription: PushSubscriptionLike): Promise<PushOutcome> {
    try {
      const saved = await env.http.json('POST', HUB_HTTP.pushSubscribe, rec(subscription.toJSON()))
      if (saved.status === 401) return fail(EXPIRED)
      if (saved.status < 200 || saved.status >= 300) return fail(str(rec(saved.body.error).message) ?? `The Hub did not save the subscription (${saved.status}).`)
    } catch (error) { return fail(error instanceof Error ? error.message : 'Could not reach the Hub.') }
    return { ok: true }
  }

  return {
    async resync() {
      if (env.ready === undefined || env.permission() !== 'granted') return { ok: 'skipped' }
      let sub: PushSubscriptionLike | null
      try { sub = await (await env.ready()).pushManager.getSubscription() } catch { return { ok: 'skipped' } }
      return sub === null ? { ok: 'skipped' } : (await freshSession()) ? save(sub) : fail(EXPIRED)
    },
    async state() {
      if (env.ready === undefined || env.permission() === 'unsupported') return 'unsupported'
      if (env.permission() === 'denied') return 'blocked'
      if (env.permission() === 'granted') {
        try { return (await (await env.ready()).pushManager.getSubscription()) ? 'enabled' : 'available' } catch { return 'available' }
      }
      return 'available'
    },
    /** Drops this phone's subscription, so the Hub's next notification has nowhere to go. */
    async disable() {
      if (env.ready === undefined) return { ok: true }
      try {
        const sub = await (await env.ready()).pushManager.getSubscription()
        if (sub === null || await sub.unsubscribe?.() === true) return { ok: true }
      } catch { /* reported below */ }
      return fail('Could not turn notifications off. Try again, or turn them off in your phone’s settings.')
    },
    async enable() {
      if (env.ready === undefined || env.permission() === 'unsupported')
        return fail('This browser cannot receive notifications. On iPhone, add Xerxes to the Home Screen first (iOS 16.4 or later).')
      const permission = await env.requestPermission()
      if (permission !== 'granted') return fail(permission === 'denied' ? 'Notifications are blocked for Xerxes. Allow them in your browser or system settings.' : 'Notifications were not enabled.')
      let key: string | undefined
      try {
        if (!await freshSession()) return fail(EXPIRED)
        const vapid = await env.http.json('GET', HUB_HTTP.pushVapid)
        if (vapid.status === 401) return fail(EXPIRED)
        const b = vapid.body
        key = str(b.public_key ?? b.key ?? b.vapid_public_key)
        if (vapid.status < 200 || vapid.status >= 300 || key === undefined) return fail('This Hub is not set up for push notifications.')
      } catch (error) { return fail(error instanceof Error ? error.message : 'Could not reach the Hub.') }
      let sub: PushSubscriptionLike
      try {
        const reg = await env.ready()
        sub = (await reg.pushManager.getSubscription()) ?? await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: urlBase64ToBytes(key) })
      } catch (error) { return fail(error instanceof Error ? error.message : 'The browser refused the push subscription.') }
      if (env.http.csrf() === undefined) await env.http.refresh()
      return save(sub)
    },
  }
}
