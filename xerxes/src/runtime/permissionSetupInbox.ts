// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { existsSync, lstatSync, mkdirSync, readdirSync, renameSync, rmdirSync, watch } from 'node:fs'
import { unlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { DEFAULT_CUA_DRIVER } from './cuaDriverConfig.js'

/** A unique request per caller. No executable paths or file contents are accepted from the runtime. */
export type SetupReason = 'startup' | 'use'
const REQUEST = /^request-(startup|use)-[a-f0-9-]{36}$/
const TAKE_TIMEOUT_MS = 5_000, SHOW_TIMEOUT_MS = 30_000, POLL_MS = 50
/** A Desktop started with a different override must not offer grants for the wrong executable. */
export const permissionSetupInbox = (home: string, driver: string = DEFAULT_CUA_DRIVER): string =>
  join(home, `desktop-permission-setup-${createHash('sha256').update(driver).digest('hex').slice(0, 16)}`)
const hasCode = (error: unknown, code: string): boolean => error instanceof Error && 'code' in error && error.code === code
async function withdraw(file: string): Promise<void> {
  try { await unlink(file) } catch (error) { if (!hasCode(error, 'ENOENT')) throw error }
}

/** Only an explicit acknowledgement counts. A crashed Desktop, timeout or failed load hands setup back to the caller. */
export async function askDesktopForSetup(inbox: string, reason: SetupReason, timeoutMs = TAKE_TIMEOUT_MS, signal?: AbortSignal, checkConsent?: () => void): Promise<boolean> {
  signal?.throwIfAborted()
  checkConsent?.()
  const file = join(inbox, `request-${reason}-${randomUUID()}`), pending = `${file}.pending`, done = `${file}.done`
  try {
    if (!lstatSync(inbox).isDirectory()) return false
    await writeFile(file, '', { flag: 'wx', mode: 0o600 })
  } catch { return false } // Desktop is not running or quit before the request was posted.
  const start = Date.now()
  try {
    for (;;) {
      signal?.throwIfAborted()
      checkConsent?.()
      const posted = existsSync(file), claimed = existsSync(pending)
      if (!posted && !claimed) return existsSync(done)
      if (Date.now() - start >= (claimed ? SHOW_TIMEOUT_MS : timeoutMs)) return false
      await new Promise(resolve => setTimeout(resolve, POLL_MS))
    }
  } finally { await withdraw(file); await withdraw(pending); await withdraw(done) }
}

/** Claim by rename so startup, explicit use and concurrent processes cannot consume one another's requests. */
export function openPermissionSetupInbox(inbox: string, onRequest: (reason: SetupReason, current: () => boolean) => void | Promise<void>): () => void {
  mkdirSync(inbox, { recursive: true, mode: 0o700 })
  if (!lstatSync(inbox).isDirectory()) throw new Error('Screen-control setup inbox must be a directory')
  let closed = false
  const answer = async (file: string, reason: SetupReason): Promise<void> => {
    const pending = `${file}.pending`
    try { renameSync(file, pending) } catch (error) {
      if (!hasCode(error, 'ENOENT')) console.error('Could not claim setup request:', error)
      return
    }
    try {
      await onRequest(reason, () => !closed && existsSync(pending))
      if (!closed) renameSync(pending, `${file}.done`)
      else await withdraw(pending)
    } catch (error) {
      if (!hasCode(error, 'ENOENT')) console.error('Could not present screen-control setup:', error)
      await withdraw(pending)
    }
  }
  const take = (): void => {
    if (closed) return
    try {
      for (const name of readdirSync(inbox)) {
        const reason = REQUEST.exec(name)?.[1]
        if (reason === 'use' || reason === 'startup') void answer(join(inbox, name), reason).catch(error => console.error('Could not retire setup request:', error))
      }
    } catch (error) { if (!hasCode(error, 'ENOENT')) console.error('Could not read setup requests:', error) }
  }
  const watcher = watch(inbox, take)
  // File notifications can be coalesced or missed just after macOS starts watching.
  // Reconcile before the sender times out and opens a second, native guide.
  const sweep = setInterval(take, 2_000)
  sweep.unref?.()
  const close = (): void => {
    if (closed) return
    closed = true; clearInterval(sweep); watcher.close()
    // Never recursively delete a pre-existing directory or another process's requests.
    try { rmdirSync(inbox) } catch (error) {
      if (!hasCode(error, 'ENOENT') && !hasCode(error, 'ENOTEMPTY')) console.error('Could not close the setup inbox:', error)
    }
  }
  watcher.on('error', error => { console.error('Screen-control setup requests stopped:', error); close() })
  take()
  return close
}
