// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { lstatSync, readFileSync, type Stats } from 'node:fs'
import { mkdir, open, rename, unlink } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { record } from './wire.js'

const FILE = 'slack-app.json', MAX_BYTES = 4096, MAX_CACHE = 32
const cache = new Map<string, { readonly stamp: string; readonly app: SavedSlackApp }>()
export interface SavedSlackApp { readonly clientId: string; readonly clientSecret: string }
export const slackClientValue = (value: unknown): value is string => typeof value === 'string' && /^[A-Za-z0-9._-]{1,256}$/u.test(value)
export const isMissing = (error: unknown): boolean => record(error)?.code === 'ENOENT'
export const isOwned = (info: Stats): boolean => process.geteuid !== undefined && info.uid === process.geteuid()
export const isPrivateFile = (info: Stats): boolean => info.isFile() && isOwned(info) && (info.mode & 0o777) === 0o600 && info.nlink === 1
const pathOf = (stateDir: string): string => join(resolve(stateDir), FILE)

export async function writePrivateJson(dir: string, target: string, payload: unknown, prefix: string, signal?: AbortSignal): Promise<boolean> {
  let tmp: string | undefined
  try {
    const file = await open((tmp = join(dir, `.${prefix}${randomUUID()}.tmp`)), 'wx', 0o600)
    try { await file.chmod(0o600); await file.writeFile(`${JSON.stringify(payload)}\n`); await file.sync() } finally { await file.close() }
    if (signal?.aborted) return false
    await rename(tmp, target); tmp = undefined; return true
  } finally { if (tmp) try { await unlink(tmp) } catch (err) { if (!isMissing(err)) throw err } }
}

export function loadSlackApp(stateDir: string): SavedSlackApp | undefined {
  const path = pathOf(stateDir); let info: Stats
  try { info = lstatSync(path) } catch (err) { cache.delete(path); if (isMissing(err)) return undefined; throw new Error('The saved Slack app settings could not be read.') }
  if (!isPrivateFile(info) || info.size > MAX_BYTES) { cache.delete(path); throw new Error('The saved Slack app settings file is not private to the Hub user.') }
  const stamp = `${info.ino}:${info.size}:${info.mtimeMs}:${info.ctimeMs}`, hit = cache.get(path)
  if (hit?.stamp === stamp) return { ...hit.app }
  let data: Record<string, unknown> | undefined; try { data = record(JSON.parse(readFileSync(path, 'utf8'))) } catch { data = undefined }
  if (data?.version !== 1 || !slackClientValue(data.client_id) || !slackClientValue(data.client_secret)) { cache.delete(path); throw new Error('The saved Slack app settings are malformed.') }
  const app: SavedSlackApp = { clientId: data.client_id, clientSecret: data.client_secret }
  if (cache.size >= MAX_CACHE) cache.delete(cache.keys().next().value!)
  cache.set(path, { stamp, app }); return { ...app }
}

export async function saveSlackApp(stateDir: string, app: SavedSlackApp): Promise<void> {
  if (!slackClientValue(app.clientId) || !slackClientValue(app.clientSecret)) throw new Error('Invalid Slack app credentials.')
  const dir = resolve(stateDir), target = pathOf(dir)
  await mkdir(dir, { recursive: true, mode: 0o700 })
  await writePrivateJson(dir, target, { version: 1, client_id: app.clientId, client_secret: app.clientSecret }, 'slack-app.')
  cache.delete(target)
}

export async function removeSlackApp(stateDir: string): Promise<void> {
  const target = pathOf(stateDir); cache.delete(target)
  try { await unlink(target) } catch (err) { if (!isMissing(err)) throw err }
}
