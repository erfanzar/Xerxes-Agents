// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { constants } from 'node:fs'
import { open, readFile } from 'node:fs/promises'
import { atomicWriteFile, isMissing, isRecord, withKeyLock } from './shared.js'
import { REPO_KEY_PATTERN } from './sharedLessonWire.js'

const MAX_LESSON_FILE_BYTES = 256 * 1024
const settingsQueues = new Map<string, Promise<void>>()

/** Atomic replacement that never follows the destination symlink or exposes partial JSON. */
export async function atomicLessonWrite(path: string, text: string, mode = 0o600): Promise<void> {
  await atomicWriteFile(path, text, { ensureDir: false, mode, sync: true, prefix: '.lesson-sharing-' })
}

/** Bound bytes and reject symlinks with the opened descriptor. */
export async function readLessonFile(path: string): Promise<string> {
  const handle = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
  try {
    const info = await handle.stat()
    if (!info.isFile() || info.size > MAX_LESSON_FILE_BYTES) throw new Error('not a regular file or exceeds 256 KiB')
    const buf = Buffer.alloc(MAX_LESSON_FILE_BYTES + 1)
    const { bytesRead } = await handle.read(buf, 0, buf.length, 0)
    if (bytesRead > MAX_LESSON_FILE_BYTES) throw new Error('exceeds 256 KiB')
    return buf.subarray(0, bytesRead).toString('utf8')
  } finally { await handle.close() }
}

export class LessonSharingSettings {
  constructor(readonly path: string) {}

  private async load(): Promise<{ repos: Record<string, { enabled_at: string }> }> {
    let text: string
    try { text = await readFile(this.path, 'utf8') } catch (error) { if (isMissing(error)) return { repos: {} }; throw error }
    const value: unknown = JSON.parse(text)
    if (!isRecord(value) || !isRecord(value.repos) || Object.keys(value).some(k => k !== 'repos')) {
      throw new Error('Invalid local lesson-sharing settings; refusing repository sharing.')
    }
    const repos: Record<string, { enabled_at: string }> = {}
    for (const [k, row] of Object.entries(value.repos)) {
      if (!REPO_KEY_PATTERN.test(k) || !isRecord(row) || Object.keys(row).some(f => f !== 'enabled_at') || typeof row.enabled_at !== 'string' || !Number.isFinite(Date.parse(row.enabled_at))) {
        throw new Error('Invalid local lesson-sharing repository opt-in.')
      }
      repos[k] = { enabled_at: row.enabled_at }
    }
    return { repos }
  }

  async enabled(repo: string): Promise<boolean> { return Object.hasOwn((await this.load()).repos, repo) }

  async enable(repo: string): Promise<void> {
    if (!REPO_KEY_PATTERN.test(repo)) throw new Error('Cannot opt in an invalid repository identity.')
    await withKeyLock(settingsQueues, this.path, async () => {
      const settings = await this.load()
      if (Object.hasOwn(settings.repos, repo)) return
      settings.repos[repo] = { enabled_at: new Date().toISOString() }
      await atomicWriteFile(this.path, `${JSON.stringify(settings, null, 2)}\n`, { mkdirMode: 0o700, mode: 0o600, sync: true, prefix: '.lesson-sharing-' })
    })
  }
}

export const isMissingLessonFile = isMissing
