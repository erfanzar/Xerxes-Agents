// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceModelTier } from '../../../client/voiceModelManifest.js'
import type { CallEngine, CallSnapshot } from './engine.js'
import { chooseCallTier, type CallModelsStatus } from './logic.js'

export type CallEngineControl = Pick<CallEngine, 'start' | 'hangup' | 'mute' | 'interrupt' | 'visibility' | 'setDebugCaptureEnabled' | 'getSnapshot' | 'subscribe'> & Partial<Pick<CallEngine, 'setConnected'>>

export interface VoiceCallSnapshot {
  readonly view: 'closed' | 'voice' | 'chat'; readonly call: CallSnapshot; readonly tier: VoiceModelTier
  readonly connected: boolean; readonly checking: boolean; readonly models?: CallModelsStatus; readonly error?: string
  readonly downloadNoticeSeen: boolean; readonly debugCaptureEnabled: boolean
  readonly phoneCache?: { readonly cachedBytes: number; readonly totalBytes: number }
  readonly storagePersisted?: 'granted' | 'denied' | 'unsupported'
}

export interface VoiceCallServiceDeps {
  readonly engine: () => CallEngineControl; readonly modelsStatus: (signal: AbortSignal) => Promise<CallModelsStatus>; readonly canStart: () => boolean
  readonly beforeStart?: () => void; readonly deviceMemory?: number; readonly noticeSeen?: () => boolean; readonly rememberNotice?: () => void
  readonly debugEnabled?: () => boolean; readonly rememberDebugEnabled?: (enabled: boolean) => void
  readonly phoneCache?: (tier: VoiceModelTier) => Promise<{ readonly cachedBytes: number; readonly totalBytes: number }>
  readonly persistStorage?: () => Promise<boolean>
}

export const isCallActive = (call: CallSnapshot): boolean => call.phase !== 'idle' && call.phase !== 'error'

export class VoiceCallService {
  private engine: CallEngineControl | undefined; private stopObserving: (() => void) | undefined; private check: AbortController | undefined
  private snapshot: VoiceCallSnapshot; private readonly observers = new Set<() => void>(); private persistRequested = false; private cacheProbe = 0

  constructor(private readonly deps: VoiceCallServiceDeps) {
    const tier = chooseCallTier(deps.deviceMemory)
    this.snapshot = {
      view: 'closed', tier, connected: true, checking: false,
      downloadNoticeSeen: deps.noticeSeen?.() ?? false, debugCaptureEnabled: deps.debugEnabled?.() ?? false,
      call: { phase: 'idle', tier, muted: false, heard: '', reply: '' },
    }
  }
  readonly getSnapshot = (): VoiceCallSnapshot => this.snapshot
  readonly subscribe = (observer: () => void): (() => void) => { this.observers.add(observer); return () => { this.observers.delete(observer) } }
  private update(patch: Partial<VoiceCallSnapshot>): void { this.snapshot = { ...this.snapshot, ...patch }; for (const obs of this.observers) obs() }
  private clearError(): void { const { error: _, ...prev } = this.snapshot; this.snapshot = prev }
  open(): void { this.update({ view: 'voice' }); if (!this.snapshot.models && !this.snapshot.checking) void this.loadStatus() }
  minimize(): void { this.update({ view: isCallActive(this.snapshot.call) ? 'chat' : 'closed' }) }
  setConnected(connected: boolean): void { this.engine?.setConnected?.(connected); if (connected !== this.snapshot.connected) this.update({ connected }) }
  setTier(tier: VoiceModelTier): void {
    if (isCallActive(this.snapshot.call)) return
    const { phoneCache: _, ...prev } = this.snapshot
    this.snapshot = prev; this.update({ tier }); void this.refreshPhoneCache()
  }
  private async refreshPhoneCache(): Promise<void> {
    const probe = this.deps.phoneCache
    if (!probe) return
    const tier = this.snapshot.tier, id = ++this.cacheProbe
    try { const phoneCache = await probe(tier); if (id === this.cacheProbe && tier === this.snapshot.tier) this.update({ phoneCache }) }
    catch { /* display-only */ }
  }
  private requestPersistentStorage(): void {
    if (this.persistRequested) return
    this.persistRequested = true
    if (!this.deps.persistStorage) { this.update({ storagePersisted: 'unsupported' }); return }
    void this.deps.persistStorage().then(granted => this.update({ storagePersisted: granted ? 'granted' : 'denied' }), () => this.update({ storagePersisted: 'unsupported' }))
  }
  setDebugCaptureEnabled(enabled: boolean): void { this.deps.rememberDebugEnabled?.(enabled); this.engine?.setDebugCaptureEnabled(enabled); this.update({ debugCaptureEnabled: enabled }) }
  async loadStatus(): Promise<void> {
    this.check?.abort(); const check = new AbortController(); this.check = check
    this.clearError(); this.update({ checking: true })
    try {
      const [models] = await Promise.all([this.deps.modelsStatus(check.signal), this.refreshPhoneCache()])
      if (!check.signal.aborted) this.update({ models, checking: false })
    } catch (error) {
      if (!check.signal.aborted) this.update({ checking: false, error: error instanceof Error ? error.message : 'Voice models are unavailable.' })
    }
  }
  async start(): Promise<void> {
    if (!this.snapshot.models || !this.deps.canStart() || isCallActive(this.snapshot.call)) return
    this.clearError(); this.requestPersistentStorage()
    try {
      this.deps.beforeStart?.()
      if (!this.engine) {
        const engine = this.deps.engine(); this.engine = engine
        this.stopObserving = engine.subscribe(() => {
          const call = engine.getSnapshot(), wasActive = isCallActive(this.snapshot.call)
          const ended = wasActive && call.phase === 'idle', explained = call.phase === 'error' || (ended && call.endReason !== undefined)
          this.update({ call, ...(explained ? { view: 'voice' as const } : ended ? { view: 'closed' as const } : {}) })
          if (wasActive && !isCallActive(call)) void this.refreshPhoneCache()
        })
        engine.setConnected?.(this.snapshot.connected)
      }
      this.engine.setDebugCaptureEnabled(this.snapshot.debugCaptureEnabled); this.deps.rememberNotice?.()
      this.update({ view: 'voice', downloadNoticeSeen: true })
      await this.engine.start(this.snapshot.tier)
    } catch (error) {
      this.engine?.hangup()
      this.update({ view: 'voice', error: error instanceof Error ? error.message : 'Voice mode could not start.' })
    }
  }
  mute(): void { this.engine?.mute(!this.snapshot.call.muted) }
  interrupt(): void { this.engine?.interrupt() }
  visibility(hidden: boolean): void { this.engine?.visibility(hidden) }
  end(): void { this.engine?.hangup(); this.update({ view: 'closed' }) }
  dispose(): void { this.check?.abort(); this.stopObserving?.(); this.stopObserving = undefined; this.engine?.hangup(); this.engine = undefined }
}
