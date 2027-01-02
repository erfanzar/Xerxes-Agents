// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createContext, useContext, useEffect, useMemo, useState, useSyncExternalStore, type ReactElement, type ReactNode } from 'react'

import type { DraftStore } from '../client/drafts.js'
import type { HubController } from '../client/hubController.js'
import type { HubState, HubStore } from '../client/hubStore.js'
import type { ImageEngine } from '../client/imagePrep.js'
import type { NeedsView } from '../client/needs.js'
import type { VoiceControl } from '../client/voiceControl.js'
import type { HubHttp } from './api.js'
import type { InstallEnvironment } from './components/InstallHint.js'
import type { PairingRead } from './pairing.js'
import type { PushService } from './pwa/push.js'
import { parseRoute, type Route, type Router } from './routes.js'
import type { VoiceCallService } from './voice/call/service.js'
import type { HubTranscriber } from './voice/hubTranscriber.js'

export interface PairEnv {
  readonly read: PairingRead; readonly http: Pick<HubHttp, 'consumePairing' | 'refresh'>
  readonly deviceLabel: string; readonly onPaired: () => void; readonly pollMs?: number; readonly maxWaitMs?: number
}

export interface ScrollMemory { get(key: string): number | undefined; set(key: string, top: number): void }

export function createScrollMemory(): ScrollMemory {
  const positions = new Map<string, number>()
  return { get: key => positions.get(key), set: (key, top) => { positions.set(key, top) } }
}

export interface AppServices {
  readonly store: HubStore; readonly controller: HubController; readonly router: Router
  readonly drafts: DraftStore; readonly scroll: ScrollMemory; readonly now: () => number
  readonly voice?: VoiceControl | undefined; readonly call?: VoiceCallService
  /** Missing when this connection cannot carry speech to the Hub. */
  readonly speech?: HubTranscriber
  readonly push?: PushService | undefined; readonly pair?: PairEnv | undefined
  readonly imageEngine?: ImageEngine | undefined; readonly install?: InstallEnvironment | undefined
}

const ServicesContext = createContext<AppServices | null>(null)

export function ServicesProvider({ services, children }: { services: AppServices; children: ReactNode }): ReactElement {
  return <ServicesContext.Provider value={services}>{children}</ServicesContext.Provider>
}

export function useServices(): AppServices {
  const services = useContext(ServicesContext)
  if (services === null) throw new Error('useServices must be used inside ServicesProvider')
  return services
}

export function useCallService(): VoiceCallService {
  const { call } = useServices()
  if (!call) throw new Error('Voice UI requires the app-scoped call service.')
  return call
}

export function useHubState(): HubState {
  const { store } = useServices()
  return useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot)
}

/** What needs the Hub owner. Stays empty for anyone else. */
export function useNeeds(): NeedsView {
  const { needs } = useServices().controller
  return useSyncExternalStore(needs.subscribe, needs.getSnapshot, needs.getSnapshot)
}

export function useRoute(): Route {
  const { router } = useServices()
  const path = useSyncExternalStore(router.subscribe, router.path, router.path)
  return useMemo(() => parseRoute(path), [path])
}

export function useNow(intervalMs = 30_000): number {
  const { now } = useServices()
  const [value, setValue] = useState(() => now())
  useEffect(() => { const id = setInterval(() => setValue(now()), intervalMs); return () => clearInterval(id) }, [now, intervalMs])
  return value
}
