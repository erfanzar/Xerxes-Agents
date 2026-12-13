// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { mkdir, rename, rm } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

import { isRecord } from './webhookRelay.js'

export interface ChannelSessionIndex {
  get(sessionKey: string): Promise<string | undefined>
  set(sessionKey: string, sessionId: string): Promise<void>
}

export class ChannelSessionIndexError extends Error {
  constructor(path: string, reason: string, options?: ErrorOptions) {
    super(`channel session index '${path}' ${reason}; fix or remove it`, options); this.name = new.target.name
  }
}

/** JSON-file {@link ChannelSessionIndex} with cached reads and atomic serialized writes. */
export class JsonChannelSessionIndex implements ChannelSessionIndex {
  readonly path: string
  private entries: Promise<Map<string, string>> | undefined
  private writes: Promise<void> = Promise.resolve()

  constructor(path: string) {
    if (!path.trim()) throw new TypeError('channel session index path must not be empty')
    this.path = resolve(path)
  }

  async get(sessionKey: string): Promise<string | undefined> { return (await this.load()).get(sessionKey) }

  set(sessionKey: string, sessionId: string): Promise<void> {
    if (!sessionKey.trim()) throw new TypeError('channel session key must not be empty')
    if (!sessionId.trim()) throw new TypeError('channel session id must not be empty')
    const write = this.writes.then(async () => {
      const entries = await this.load()
      if (entries.get(sessionKey) === sessionId) return
      const next = new Map(entries)
      next.set(sessionKey, sessionId)
      await this.persist(next)
      entries.set(sessionKey, sessionId)
    })
    this.writes = write.catch(() => undefined)
    return write
  }

  private load(): Promise<Map<string, string>> {
    if (this.entries) return this.entries
    const loading = readIndex(this.path)
    this.entries = loading
    loading.catch(() => { if (this.entries === loading) this.entries = undefined })
    return loading
  }

  private async persist(entries: ReadonlyMap<string, string>): Promise<void> {
    await mkdir(dirname(this.path), { recursive: true })
    const tmp = `${this.path}.${randomUUID()}.tmp`
    const sessions = Object.create(null) as Record<string, string>
    for (const [k, v] of entries) sessions[k] = v
    try { await Bun.write(tmp, JSON.stringify({ sessions }, null, 2) + '\n'); await rename(tmp, this.path) } catch (error) {
      await rm(tmp, { force: true })
      throw error
    }
  }
}

async function readIndex(path: string): Promise<Map<string, string>> {
  const file = Bun.file(path)
  if (!(await file.exists())) return new Map()
  let parsed: unknown
  try { parsed = JSON.parse(await file.text()) } catch (error) {
    throw new ChannelSessionIndexError(path, 'is not valid JSON', { cause: error })
  }
  const sessions = isRecord(parsed) ? parsed.sessions : undefined
  if (!isRecord(sessions)) throw new ChannelSessionIndexError(path, 'has no sessions object')
  const entries = new Map<string, string>()
  for (const [k, v] of Object.entries(sessions)) {
    if (typeof v !== 'string' || !v) throw new ChannelSessionIndexError(path, `maps '${k}' to a value that is not a session id`)
    entries.set(k, v)
  }
  return entries
}
