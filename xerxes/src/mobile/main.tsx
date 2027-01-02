// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createRoot } from 'react-dom/client'

import { createDraftStore, type DraftStore } from '../client/drafts.js'
import { HubConnection, hubWebSocketUrl } from '../client/hubConnection.js'
import { createHubController } from '../client/hubController.js'
import { createHubStore } from '../client/hubStore.js'
import { RelayClient, browserRelayStorage, clearRelayConfig, loadRelayConfig, saveRelayConfig } from '../client/relayClient.js'
import { createHubHttp } from './api.js'
import { createScrollMemory, type AppServices } from './context.js'
import { MobileApp } from './MobileApp.js'
import { browserPairStorage, deviceLabelFromUserAgent, readPairRoute } from './pairing.js'
import { createPushService } from './pwa/push.js'
import { createResumeGate } from './pwa/resumeGate.js'
import { PUSH_CHANGED_MESSAGE } from './pwa/swCore.js'
import { createBrowserRouter, parseRoute } from './routes.js'
import { createHubTranscriber } from './voice/hubTranscriber.js'
import { createVoiceControl } from './voice/index.js'
import { browserPhoneDictation } from './voice/phoneDictation.js'

const HEARTBEAT_MS = 25_000, UPDATE_CHECK_MS = 30 * 60_000
const isVisible = (): boolean => document.visibilityState !== 'hidden'

function countingDrafts(inner: DraftStore): DraftStore & { pending(): number } {
  const filled = new Set<string>()
  return {
    get: key => inner.get(key),
    set(key, text) { inner.set(key, text); if (text === '') filled.delete(key); else filled.add(key) },
    clear(key) { inner.clear(key); filled.delete(key) },
    pending: () => filled.size,
  }
}

function boot(): void {
  const container = document.getElementById('root')
  if (container === null) throw new Error('index.html has no #root element')

  const onPairRoute = parseRoute(window.location.pathname).name === 'pair'
  const read = onPairRoute ? readPairRoute(window, browserPairStorage(), Date.now()) : ({ kind: 'missing' } as const)
  const relayStorage = browserRelayStorage()
  let relayConfig = loadRelayConfig(relayStorage, window.location.origin)
  if (read.kind === 'found') {
    if (read.fragment.relay !== undefined) saveRelayConfig(relayStorage, relayConfig = { origin: window.location.origin, ...read.fragment.relay })
    else if (relayConfig !== undefined) { relayConfig = undefined; clearRelayConfig(relayStorage) }
  }
  const relay = relayConfig === undefined ? undefined : new RelayClient({ config: relayConfig, storage: relayStorage })

  const http = createHubHttp(relay === undefined ? (input, init) => fetch(input, init) : relay.fetch)
  const store = createHubStore(undefined, { coalesceMs: 50 })
  const connection = new HubConnection({
    url: hubWebSocketUrl(window.location), heartbeatMs: HEARTBEAT_MS,
    ...(relay === undefined ? {} : { socketFactory: relay.socketFactory }),
    ensureSession: async () => { const o = await http.refresh(); return o.status === 'ok' ? 'ok' : o.status === 'denied' ? 'denied' : 'unavailable' },
  })
  relay?.setVisible(isVisible()); connection.setVisible(isVisible())
  const controller = createHubController({ connection, store, imagesSupported: true })
  const router = createBrowserRouter(window), drafts = countingDrafts(createDraftStore())
  const push = createPushService({
    http, ready: 'serviceWorker' in navigator && 'PushManager' in window ? () => navigator.serviceWorker.ready : undefined,
    permission: () => (typeof Notification === 'undefined' ? 'unsupported' : Notification.permission),
    requestPermission: () => Notification.requestPermission(),
  })

  const root = createRoot(container)
  let services: AppServices, voiceProbeStarted = false, registration: ServiceWorkerRegistration | undefined, reloadWanted = false
  const render = (): void => { root.render(<MobileApp services={services} />) }
  const onceLive = (fn: () => void): void => {
    let fired = false
    const run = (): void => { if (!fired && store.getSnapshot().connection.state === 'live') { fired = true; off(); fn() } }
    const off = store.subscribe(run); run()
  }
  const startVoiceProbe = (): void => {
    if (voiceProbeStarted || relay !== undefined) return
    voiceProbeStarted = true
    onceLive(() => {
      void createVoiceControl({ location: window.location, conversationId: () => store.getSnapshot().supervisor.threadId })
        .then(voice => { if (voice !== undefined) { services = { ...services, voice }; render() } }).catch(() => undefined)
    })
  }
  // The Hub's Mac recognizes speech. The relay never carries audio, so voice needs a direct connection.
  // A Hub voice service the owner configured replaces this for the task microphone.
  const speech = relay === undefined ? createHubTranscriber(http, (input, init) => fetch(input, init)) : undefined
  const dictation = speech === undefined ? undefined : browserPhoneDictation(speech)
  const syncPushWhenLive = (): void => onceLive(() => { void push.resync().catch(() => undefined) })

  services = {
    store, controller, router, drafts, scroll: createScrollMemory(), now: () => Date.now(), push,
    ...(speech === undefined ? {} : { speech }), ...(dictation === undefined ? {} : { voice: dictation }),
    pair: {
      read, http, deviceLabel: deviceLabelFromUserAgent(navigator.userAgent),
      onPaired: () => { router.navigate({ name: 'inbox' }, { replace: true }); controller.start(); startVoiceProbe(); syncPushWhenLive() },
    },
  }
  if (!onPairRoute) controller.start()
  render()
  if (!onPairRoute) { startVoiceProbe(); syncPushWhenLive() }
  http.keepAlive(isVisible)

  const idle = (): boolean => {
    if (drafts.pending() > 0 || document.querySelector('.voice-screen') !== null) return false
    const a = document.activeElement
    return !(a instanceof HTMLInputElement || a instanceof HTMLTextAreaElement || (a instanceof HTMLElement && a.isContentEditable))
  }
  const reloadIfIdle = (): void => { if (reloadWanted && idle()) window.location.reload() }
  const checkForUpdate = (): void => { if (registration !== undefined) void registration.update().catch(() => undefined) }

  if ('serviceWorker' in navigator) {
    let hadController = navigator.serviceWorker.controller !== null, wasConnected = false
    navigator.serviceWorker.addEventListener('controllerchange', () => { if (!hadController) hadController = true; else { reloadWanted = true; reloadIfIdle() } })
    window.addEventListener('load', () => { void navigator.serviceWorker.register('/sw.js', { scope: '/', updateViaCache: 'none' }).then(r => { registration = r }).catch(() => undefined) })
    document.addEventListener('focusout', () => { if (reloadWanted) window.setTimeout(reloadIfIdle, 250) })
    store.subscribe(() => { const liveNow = store.getSnapshot().connection.state === 'live'; if (liveNow && !wasConnected) checkForUpdate(); wasConnected = liveNow })
    window.setInterval(() => { if (isVisible()) checkForUpdate() }, UPDATE_CHECK_MS)
    navigator.serviceWorker.addEventListener('message', event => {
      const data: unknown = event.data
      if (typeof data === 'object' && data !== null && (data as { type?: unknown }).type === PUSH_CHANGED_MESSAGE) void push.resync().catch(() => undefined)
    })
  }

  const resume = createResumeGate(Date.now, (): void => {
    relay?.setVisible(true); void relay?.verifyLink().catch(() => undefined)
    connection.resume(); void http.ensureFresh().catch(() => undefined); checkForUpdate(); reloadIfIdle()
  })
  const onForeground = (): void => { if (isVisible()) resume.trigger() }
  document.addEventListener('visibilitychange', () => { const v = isVisible(); relay?.setVisible(v); connection.setVisible(v); onForeground() })
  window.addEventListener('pageshow', onForeground)
  window.addEventListener('online', () => { if (isVisible()) resume.force() })
}

boot()
