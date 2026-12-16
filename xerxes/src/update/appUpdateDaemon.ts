// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { constants, readFileSync } from 'node:fs'
import { copyFile, lstat, mkdir, mkdtemp, readFile, realpath, unlink, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { UPDATE_HELPER_RELATIVE, approvedInstallPaths, bundleOfExecutable } from './appUpdate.js'
import type { AppUpdatePorts } from './appUpdateTarget.js'
import { createMacBundleProbe } from './macProbe.js'
import { authorizeLayout } from './updateAuthority.js'
import type { SwapJournal } from './swapTransaction.js'
import { TERMINAL_PHASES } from './swapTransaction.js'
import { fileJournalStore, updateDirectory, updateHelperDirectory, updateJournalPath, updateStagingRoot } from './updateStore.js'

export interface AppUpdateDaemonHooks {
  readonly home: string
  busy(): Promise<readonly string[]>
  flush(): Promise<void>
  requestQuit(transactionId: string): void
  readonly execPath?: string; readonly platform?: string
}

export function helperPid(home: string): number | undefined {
  try {
    const pid = Number(readFileSync(join(updateDirectory(home), 'helper.pid'), 'utf8').trim())
    if (!Number.isInteger(pid) || pid <= 1) return undefined
    process.kill(pid, 0); return pid
  } catch { return undefined }
}

/** Copy the helper out of the verified installed bundle, check its digest, start it detached and wait for its pid file. */
export async function startHelper(home: string, journal: SwapJournal, helperSha256: string, mode: 'run' | 'recover', bun = process.execPath): Promise<void> {
  const store = fileJournalStore(updateJournalPath(home)), j = await store.read(), probe = createMacBundleProbe()
  if (process.platform !== 'darwin' || !j || j.id !== journal.id || j.revision !== journal.revision || j.helperSha256 !== helperSha256 ||
      TERMINAL_PHASES.has(j.phase) || (mode === 'run' && j.phase !== 'prepared') || bun !== join(j.installedPath, 'Contents/Resources/bun')) throw new Error('Unconfirmed helper request')
  const { source } = await authorizeLayout(home, j, probe)
  if (mode === 'recover') {
    // At most one orphan handoff, even if the second helper crashes. Never
    // overwrite a live, malformed or redirected PID marker.
    const marker = join(updateDirectory(home), 'helper.pid')
    const s = await lstat(marker).catch(e => { if (e.code !== 'ENOENT') throw e })
    if (s) {
      if (!s.isFile() || s.nlink !== 1 || s.uid !== process.getuid?.() || s.size > 24) throw new Error('Unsafe helper marker')
      const pid = Number((await readFile(marker, 'utf8')).trim())
      if (!Number.isSafeInteger(pid) || pid <= 1) throw new Error('Invalid helper PID')
      try { process.kill(pid, 0); throw new Error('Helper still running') }
      catch (e) { if (!(e instanceof Error && 'code' in e && e.code === 'ESRCH')) throw e }
    }
    await writeFile(join(updateDirectory(home), `recovery-${j.id}`), j.revision, { flag: 'wx', mode: 0o600 })
    if (s) {
      const live = await lstat(marker)
      if (s.dev !== live.dev || s.ino !== live.ino) throw new Error('Helper marker changed')
      await unlink(marker)
    }
  }
  const root = updateHelperDirectory(home, '')
  await mkdir(root, { recursive: true, mode: 0o700 })
  if (await realpath(root) !== root) throw new Error('Unsafe helper directory')
  const dir = await mkdtemp(join(root, `${j.id}-`)), copy = join(dir, 'update-helper.js')
  await copyFile(join(source, UPDATE_HELPER_RELATIVE), copy, constants.COPYFILE_EXCL)
  if (await probe.sha256(copy, 16 * 1024 * 1024) !== j.helperSha256 || JSON.stringify(await store.read()) !== JSON.stringify(j)) throw new Error('Update helper or transaction changed')
  const child = spawn(bun, ['--no-env-file', copy, '--home', home, '--transaction', j.id, ...(mode === 'recover' ? ['--recover'] : [])], {
    detached: true, stdio: 'ignore', cwd: dir, env: { PATH: '/usr/bin:/bin:/usr/sbin:/sbin', HOME: homedir(), LANG: process.env.LANG ?? 'en_US.UTF-8' },
  })
  await new Promise<void>((resolve, reject) => { child.once('spawn', () => resolve()); child.once('error', reject) })
  child.unref()
  for (let i = 0; i < 300; i++) {
    if (child.exitCode !== null || child.signalCode !== null) break
    if (child.pid && helperPid(home) === child.pid) return
    await Bun.sleep(100)
  }
  throw new Error('The update helper did not start')
}

export function createAppUpdatePorts(hooks: AppUpdateDaemonHooks): AppUpdatePorts {
  const home = hooks.home, journal = fileJournalStore(updateJournalPath(home))
  return {
    locations: () => ({
      platform: hooks.platform ?? process.platform, runningApp: bundleOfExecutable(hooks.execPath ?? process.execPath),
      approvedInstalls: approvedInstallPaths(homedir()), stagingRoot: updateStagingRoot(home),
    }),
    probe: createMacBundleProbe(), journal,
    busy: () => hooks.busy(), flush: () => hooks.flush(),
    helperAlive: async () => helperPid(home) !== undefined,
    launchHelper: (j, sha) => startHelper(home, j, sha, 'run', hooks.execPath ?? process.execPath),
    requestQuit: id => hooks.requestQuit(id),
    now: () => Date.now(), newId: () => randomUUID(),
  }
}

/** At runtime start: resume an orphaned transaction (helper died) with a fresh helper in recovery mode. */
export async function recoverOrphanedUpdate(home: string, now = Date.now()): Promise<boolean> {
  const j = await fileJournalStore(updateJournalPath(home)).read()
  if (!j || TERMINAL_PHASES.has(j.phase) || helperPid(home) !== undefined || now - j.updatedAt < 180_000) return false
  await startHelper(home, j, j.helperSha256, 'recover')
  return true
}
