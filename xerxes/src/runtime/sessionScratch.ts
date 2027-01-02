// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmodSync, existsSync, lstatSync, mkdirSync, realpathSync, writeFileSync } from 'node:fs'
import { lstat, readdir, rm } from 'node:fs/promises'
import { join } from 'node:path'

import { isScreenshotToolResult, savedImagePaths, screenshotParts } from '../context/screenshotSuperseder.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { getActiveSession } from './sessionContext.js'

const SCRATCH_DIRECTORY = 'scratch'
const SESSION_ID = /^[A-Za-z0-9_-]{8,64}$/
export const SCRATCH_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000

/** The session's private folder for temporary files, created on demand. Undefined when it cannot be made private. */
export function sessionScratch(home: string, sessionId: string): string | undefined {
  if (!SESSION_ID.test(sessionId)) return undefined
  const root = join(home, SCRATCH_DIRECTORY), folder = join(root, sessionId)
  try {
    mkdirSync(folder, { recursive: true, mode: 0o700 })
    for (const path of [root, folder]) {
      const info = lstatSync(path)
      if (!info.isDirectory()) throw new Error(`${path} is not a real folder`)
      if (process.platform !== 'win32' && (info.mode & 0o077) !== 0) chmodSync(path, 0o700)
    }
    return realpathSync(folder)
  } catch (error) {
    console.error(`Scratch folder is unavailable: ${errorMessage(error)}`)
    return undefined
  }
}

/** Scratch folder of the session whose turn is running. Helper agents share the folder of the chat that started them. */
export const activeScratch = (home: string) => (): string | undefined => {
  // ACP sessions carry their ID as sessionId.
  const session = getActiveSession<{ readonly id?: string; readonly sessionId?: string; readonly scratchSessionId?: string }>()
  const id = session?.scratchSessionId ?? session?.id ?? session?.sessionId
  return id ? sessionScratch(home, id) : undefined
}

/** Keep an image as a private file named after its content, so the same image is stored once. */
export function saveScratchImage(folder: string, bytes: Uint8Array, mediaType: string): string {
  const hash = new Bun.CryptoHasher('sha256').update(bytes).digest('hex').slice(0, 16)
  const path = join(folder, `image-${hash}.${mediaType.replace(/^image\//, '').replace(/[^a-z0-9]/g, '') || 'img'}`)
  // `wx` never follows or replaces something already at that name.
  if (!existsSync(path)) writeFileSync(path, bytes, { flag: 'wx', mode: 0o600 })
  return path
}

/** Save the images of a tool result and record where, so they can be viewed again after leaving the conversation. */
export function withSavedImages(content: string, folder: string | undefined): string {
  if (!folder || !isScreenshotToolResult(content) || savedImagePaths(content).length) return content
  const shot = screenshotParts(content)
  if (!shot) return content
  try {
    const parsed: unknown = JSON.parse(content)
    if (!isRecord(parsed)) return content
    return JSON.stringify({ ...parsed, image_paths: shot.images.map(i => saveScratchImage(folder, Buffer.from(i.data, 'base64'), i.mediaType)) })
  } catch (error) {
    console.error(`Could not keep an image for later viewing: ${errorMessage(error)}`)
    return content
  }
}

/** Delete one session's scratch folder, for runs that must leave nothing behind. */
export async function removeScratch(home: string, sessionId: string): Promise<void> {
  if (SESSION_ID.test(sessionId)) await rm(join(home, SCRATCH_DIRECTORY, sessionId), { recursive: true, force: true })
}

/** Delete scratch folders nobody touched for a week, except those of open sessions. Returns how many were removed. */
export async function pruneScratch(home: string, openSessionIds: Iterable<string>, nowMs = Date.now()): Promise<number> {
  const root = join(home, SCRATCH_DIRECTORY), open = new Set(openSessionIds)
  let removed = 0
  for (const entry of await readdir(root, { withFileTypes: true }).catch(() => [])) {
    if (!entry.isDirectory() || !SESSION_ID.test(entry.name) || open.has(entry.name)) continue
    const folder = join(root, entry.name)
    if (nowMs - await lastTouched(folder) < SCRATCH_MAX_AGE_MS) continue
    await rm(folder, { recursive: true, force: true })
    removed += 1
  }
  return removed
}

/** Writing inside a subfolder does not change the parent's own time, so look at every entry. */
async function lastTouched(folder: string): Promise<number> {
  let latest = await lstat(folder).then(info => info.mtimeMs, () => 0)
  for (const entry of await readdir(folder, { withFileTypes: true }).catch(() => [])) {
    const path = join(folder, entry.name)
    latest = Math.max(latest, entry.isDirectory() ? await lastTouched(path) : await lstat(path).then(info => info.mtimeMs, () => 0))
  }
  return latest
}
