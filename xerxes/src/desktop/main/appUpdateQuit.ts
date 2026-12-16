// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { desktopHealthPath, fileJournalStore, parseJournal, updateJournalPath } from '../../update/updateStore.js'

const BUILD_ID_RE = /^[a-f0-9]{16,64}$/

/**
 * A quit request is honoured only when the owner-confirmed journal on disk names
 * exactly this transaction and it is still waiting for the app to quit. An event
 * alone never closes the app.
 */
export async function shouldQuitForUpdate(home: string, transaction: unknown, read?: (path: string) => Promise<string>): Promise<boolean> {
  if (typeof transaction !== 'string' || !/^[A-Za-z0-9-]{8,64}$/.test(transaction)) return false
  try {
    const j = read ? parseJournal(JSON.parse(await read(updateJournalPath(home)))) : await fileJournalStore(updateJournalPath(home)).read()
    return j?.id === transaction && (j.phase === 'prepared' || j.phase === 'waiting_quit')
  } catch { return false }
}

/** The packaged runtime's build id (Desktop and runtime ship in one bundle). Undefined outside a packaged app. */
export async function packagedBuildId(resourcesPath: string | undefined, packaged: boolean, read: (path: string) => Promise<string> = p => readFile(p, 'utf8')): Promise<string | undefined> {
  if (!packaged || !resourcesPath) return undefined
  try { const id = (await read(join(resourcesPath, 'runtime', 'build-id'))).trim(); return BUILD_ID_RE.test(id) ? id : undefined } catch { return undefined }
}

/** Desktop half of the post-update health check: this exact process loaded a window on this build. */
export async function writeDesktopHealth(home: string, buildId: string, pid: number, now: number): Promise<void> {
  const path = desktopHealthPath(home), tmp = `${path}.${pid}.tmp`
  await mkdir(dirname(path), { recursive: true, mode: 0o700 })
  await writeFile(tmp, `${JSON.stringify({ build_id: buildId, pid, at: now })}\n`, { mode: 0o600 })
  await rename(tmp, path)
}
