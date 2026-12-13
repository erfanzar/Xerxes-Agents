// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { mkdir, rename, rm } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { isRecord, positiveInteger } from './webhookRelay.js'

const MAX_LIVE_STATES = 64

export interface StickerRecord {
  readonly fetchedAt: number
  readonly localPath: string
  readonly platform: string
  readonly stickerId: string
}

export interface StickerCacheOptions {
  readonly clock?: () => number
  readonly flushDelayMs?: number
  readonly lruSize?: number
}

interface SharedState {
  readonly baseDirectory: string
  dirty: boolean
  entries: Map<string, StickerRecord>
  gen: number
  hydrated: boolean
  hydratePromise: Promise<void> | undefined
  readonly indexPath: string
  persisted: boolean
  timer: ReturnType<typeof setTimeout> | undefined
  writeChain: Promise<void>
}

const liveStates = new Map<string, SharedState>()

/** Bounded persistent LRU index for downloaded platform stickers with debounced async write-behind. */
export class StickerCache {
  readonly baseDirectory: string
  readonly indexPath: string

  private readonly clock: () => number
  private entries = new Map<string, StickerRecord>()
  private readonly flushDelayMs: number
  private readonly lruSize: number
  private readonly state: SharedState

  constructor(baseDirectory: string, options: StickerCacheOptions = {}) {
    this.baseDirectory = resolve(reqBlank(baseDirectory, 'baseDirectory'))
    this.indexPath = join(this.baseDirectory, '_index.json')
    this.clock = options.clock ?? (() => Date.now() / 1_000)
    this.lruSize = positiveInteger(options.lruSize ?? 256, 'lruSize')
    this.flushDelayMs = options.flushDelayMs ?? 25
    this.state = acquireState(this.baseDirectory, this.indexPath)
    for (const [k, v] of this.state.entries) this.entries.set(k, v)
    trimLru(this.entries, this.lruSize)
    if (!this.state.hydrated && !this.state.hydratePromise) {
      this.state.hydratePromise = hydrateFromDisk(this.state, this.entries, this.lruSize)
    }
  }

  clear(): void {
    this.entries = new Map()
    this.state.entries = new Map()
    this.state.gen += 1
    if (this.state.timer !== undefined) { clearTimeout(this.state.timer); this.state.timer = undefined }
    if (this.state.persisted) { this.state.dirty = true; this.scheduleFlush() } else this.state.dirty = false
  }

  get(platform: string, stickerId: string): StickerRecord | undefined {
    const key = stickerKey(platform, stickerId)
    const rec = this.entries.get(key)
    if (!rec) return undefined
    this.entries.delete(key); this.entries.set(key, rec)
    if (this.state.entries.has(key)) { this.state.entries.delete(key); this.state.entries.set(key, rec) }
    return { ...rec }
  }

  put(platform: string, stickerId: string, localPath: string): StickerRecord {
    const fetchedAt = this.clock()
    if (!Number.isFinite(fetchedAt)) throw new TypeError('clock must return a finite Unix timestamp')
    const rec: StickerRecord = {
      platform: reqBlank(platform, 'platform'),
      stickerId: reqBlank(stickerId, 'stickerId'),
      localPath: reqBlank(localPath, 'localPath'),
      fetchedAt,
    }
    const key = stickerKey(rec.platform, rec.stickerId)
    this.entries.delete(key); this.entries.set(key, rec); trimLru(this.entries, this.lruSize)
    this.state.entries = new Map(this.entries)
    this.state.gen += 1
    this.state.dirty = true
    this.scheduleFlush()
    return { ...rec }
  }

  size(): number { return this.entries.size }

  async flush(): Promise<void> {
    if (this.state.timer !== undefined) { clearTimeout(this.state.timer); this.state.timer = undefined }
    if (this.state.hydratePromise) await this.state.hydratePromise
    if (!this.state.dirty) { await this.state.writeChain; return }
    await enqueuePersist(this.state, true)
  }

  async close(): Promise<void> { await this.flush() }

  private scheduleFlush(): void {
    if (this.state.timer !== undefined) return
    const timer = setTimeout(() => {
      this.state.timer = undefined
      if (this.state.dirty) void enqueuePersist(this.state, false)
    }, this.flushDelayMs)
    timer.unref?.()
    this.state.timer = timer
  }
}

function acquireState(baseDirectory: string, indexPath: string): SharedState {
  const existing = liveStates.get(indexPath)
  if (existing) { liveStates.delete(indexPath); liveStates.set(indexPath, existing); return existing }
  const state: SharedState = {
    baseDirectory, indexPath, entries: new Map(), dirty: false, persisted: false,
    gen: 0, hydrated: false, hydratePromise: undefined, timer: undefined, writeChain: Promise.resolve(),
  }
  liveStates.set(indexPath, state)
  if (liveStates.size > MAX_LIVE_STATES) {
    for (const [k, s] of liveStates) {
      if (k !== indexPath && !s.dirty && s.timer === undefined) { liveStates.delete(k); if (liveStates.size <= MAX_LIVE_STATES) break }
    }
  }
  return state
}

async function hydrateFromDisk(state: SharedState, target: Map<string, StickerRecord>, lruSize: number): Promise<void> {
  const startGen = state.gen
  try {
    const file = Bun.file(state.indexPath)
    if (!(await file.exists())) return
    const parsed: unknown = JSON.parse(await file.text())
    state.persisted = true
    if (!Array.isArray(parsed) || state.gen !== startGen) return
    for (const v of parsed) {
      if (!isRecord(v)) continue
      const fetchedAt = v.fetched_at ?? v.fetchedAt, localPath = v.local_path ?? v.localPath
      const stickerId = typeof v.sticker_id === 'string' ? v.sticker_id : v.stickerId
      if (typeof v.platform !== 'string' || typeof stickerId !== 'string' || typeof localPath !== 'string' || typeof fetchedAt !== 'number' || !Number.isFinite(fetchedAt)) continue
      const rec: StickerRecord = { platform: v.platform, stickerId, localPath, fetchedAt }
      const key = stickerKey(rec.platform, rec.stickerId)
      state.entries.delete(key); state.entries.set(key, rec); trimLru(state.entries, lruSize)
      target.delete(key); target.set(key, rec); trimLru(target, lruSize)
    }
  } catch { /* corrupt disk index falls back to empty cache */ } finally {
    state.hydrated = true; state.hydratePromise = undefined
  }
}

function enqueuePersist(state: SharedState, propagate: boolean): Promise<void> {
  const snapshot = [...state.entries.values()], snapGen = state.gen
  const write = state.writeChain.then(async () => {
    const tmp = `${state.indexPath}.${randomUUID()}.tmp`
    try {
      await mkdir(state.baseDirectory, { recursive: true })
      await Bun.write(tmp, JSON.stringify(snapshot, null, 2) + '\n')
      await rename(tmp, state.indexPath)
      state.persisted = true
      if (state.gen === snapGen) state.dirty = false
    } catch (error) {
      await rm(tmp, { force: true }).catch(() => undefined)
      if (propagate) throw error
    }
  })
  state.writeChain = write.catch(() => undefined)
  return write
}

function trimLru(map: Map<string, StickerRecord>, limit: number): void {
  while (map.size > limit) { const oldest = map.keys().next().value; if (oldest === undefined) break; map.delete(oldest) }
}

function reqBlank(value: string, name: string): string {
  const n = value.trim()
  if (!n) throw new TypeError(`${name} must not be blank`)
  return n
}

const stickerKey = (p: string, id: string): string => `${reqBlank(p, 'platform')}\u0000${reqBlank(id, 'stickerId')}`
