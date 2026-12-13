// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it, vi } from 'vitest'

import { tierDownloadBytes, VOICE_MODEL_TIERS, VOICE_MODELS, voiceModelFileUrlPath, type VoiceModelTier } from '../../client/voiceModelManifest.js'
import { cachedTierBytes, KOKORO_VOICES_CACHE_NAME, TRANSFORMERS_CACHE_NAME, type PhoneCacheStorage } from '../voice/call/phoneCache.js'
import { voiceStateLine } from '../voice/call/presentation.js'
import { VoiceCallService, type VoiceCallSnapshot } from '../voice/call/service.js'
import { drainMicrotasks } from './support/mobileHarness.js'
import { voiceServiceFixture } from './voiceCallServiceFakes.js'

const ORIGIN = 'https://hub.example'
const KOKORO_VOICE = 'https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/'
const tierKeys = (tier: VoiceModelTier) => VOICE_MODEL_TIERS[tier].flatMap(id => VOICE_MODELS[id].files.map(file => ({
  key: file.path.startsWith('voices/') ? `${KOKORO_VOICES_CACHE_NAME}|${KOKORO_VOICE}${file.path}` : `${TRANSFORMERS_CACHE_NAME}|${ORIGIN}${voiceModelFileUrlPath(VOICE_MODELS[id], file.path)}`,
  size: file.size,
})))
const fakeCaches = (keys: readonly string[]): PhoneCacheStorage => {
  const stored = new Set(keys)
  return { match: vi.fn(async (req: RequestInfo | URL, opts?: MultiCacheQueryOptions) => stored.has(`${opts?.cacheName}|${String(req)}`) ? new Response('x') : undefined) }
}

describe('cachedTierBytes', () => {
  it('reports every byte cached when all tier files are in the browser caches', async () => {
    expect(await cachedTierBytes('standard', ORIGIN, fakeCaches(tierKeys('standard').map(e => e.key)))).toEqual({ cachedBytes: tierDownloadBytes('standard'), totalBytes: tierDownloadBytes('standard') })
  })
  it('sums only the cached files when some are missing', async () => {
    const some = tierKeys('light').slice(0, 2), expected = some.reduce((sum, e) => sum + e.size, 0)
    expect(await cachedTierBytes('light', `${ORIGIN}/`, fakeCaches(some.map(e => e.key)))).toEqual({ cachedBytes: expected, totalBytes: tierDownloadBytes('light') })
  })
  it('reports nothing cached for an empty cache, a missing CacheStorage or a failing lookup', async () => {
    expect(await cachedTierBytes('standard', ORIGIN, fakeCaches([]))).toEqual({ cachedBytes: 0, totalBytes: tierDownloadBytes('standard') })
    expect(await cachedTierBytes('standard', ORIGIN, undefined)).toEqual({ cachedBytes: 0, totalBytes: tierDownloadBytes('standard') })
    expect(await cachedTierBytes('light', ORIGIN, { match: async () => { throw new Error('SecurityError') } })).toEqual({ cachedBytes: 0, totalBytes: tierDownloadBytes('light') })
  })
})

const loadingState = (phoneCache: VoiceCallSnapshot['phoneCache'], loaded: number): VoiceCallSnapshot => ({
  view: 'voice', tier: 'standard', connected: true, checking: false, downloadNoticeSeen: true, debugCaptureEnabled: false,
  call: { phase: 'loading', tier: 'standard', muted: false, heard: '', reply: '', progress: { loaded, total: 200_000_000 } }, ...(phoneCache ? { phoneCache } : {}),
})

describe('loading state line', () => {
  it('says Starting voice when the whole tier is cached', () => { expect(voiceStateLine(loadingState({ cachedBytes: 200_000_000, totalBytes: 200_000_000 }, 150_000_000))).toBe('Starting voice') })
  it('counts only the uncached remainder for a partial cache', () => {
    const pc = { cachedBytes: 150_000_000, totalBytes: 200_000_000 }
    expect([voiceStateLine(loadingState(pc, 100_000_000)), voiceStateLine(loadingState(pc, 170_000_000)), voiceStateLine(loadingState(pc, 400_000_000))])
      .toEqual(['Downloading voice (0 MB of 50 MB)', 'Downloading voice (20 MB of 50 MB)', 'Downloading voice (50 MB of 50 MB)'])
  })
  it('shows the full download for an empty or unknown cache', () => {
    expect([voiceStateLine(loadingState({ cachedBytes: 0, totalBytes: 200_000_000 }, 80_000_000)), voiceStateLine(loadingState(undefined, 80_000_000))])
      .toEqual(['Downloading voice (80 MB of 200 MB)', 'Downloading voice (80 MB of 200 MB)'])
  })
})

describe('service phone cache and persistent storage', () => {
  const service = (extra: Partial<ConstructorParameters<typeof VoiceCallService>[0]>) => {
    const f = voiceServiceFixture()
    return { f, s: new VoiceCallService({ engine: f.createEngine, modelsStatus: f.modelsStatus, canStart: () => true, ...extra }) }
  }
  it('fills phoneCache on loadStatus, refreshes it on setTier and after a call ends', async () => {
    const phoneCache = vi.fn(async (tier: VoiceModelTier) => ({ cachedBytes: tier === 'light' ? 5 : 7, totalBytes: tierDownloadBytes(tier) }))
    const { f, s } = service({ phoneCache }); await s.loadStatus()
    expect(s.getSnapshot().phoneCache).toEqual({ cachedBytes: 7, totalBytes: tierDownloadBytes('standard') })
    s.setTier('light'); await drainMicrotasks(6)
    expect(s.getSnapshot().phoneCache).toEqual({ cachedBytes: 5, totalBytes: tierDownloadBytes('light') })
    await s.start(); const calls = phoneCache.mock.calls.length; f.engine.hangup(); await drainMicrotasks(6)
    expect(phoneCache.mock.calls.length).toBe(calls + 1); s.dispose()
  })
  it('requests persistent storage once per lifetime without delaying the call', async () => {
    let grant: (v: boolean) => void = () => undefined
    const persistStorage = vi.fn(() => new Promise<boolean>(r => { grant = r })), { f, s } = service({ persistStorage })
    await s.loadStatus(); await s.start()
    expect(f.engine.start).toHaveBeenCalledOnce(); expect(s.getSnapshot().storagePersisted).toBeUndefined()
    grant(true); await drainMicrotasks(6); expect(s.getSnapshot().storagePersisted).toBe('granted')
    f.engine.hangup(); await s.start(); expect(persistStorage).toHaveBeenCalledOnce(); s.dispose()
  })
  it('reports unsupported when persist is missing or rejects, and still starts the call', async () => {
    const missing = service({}); await missing.s.loadStatus(); await missing.s.start()
    expect(missing.s.getSnapshot()).toMatchObject({ storagePersisted: 'unsupported', call: { phase: 'listening' } }); missing.s.dispose()
    const rejecting = service({ persistStorage: vi.fn(async () => { throw new Error('denied by policy') }) })
    await rejecting.s.loadStatus(); await rejecting.s.start()
    expect([rejecting.s.getSnapshot().call.phase, rejecting.s.getSnapshot().error]).toEqual(['listening', undefined])
    await drainMicrotasks(6); expect(rejecting.s.getSnapshot().storagePersisted).toBe('unsupported'); rejecting.s.dispose()
  })
})
