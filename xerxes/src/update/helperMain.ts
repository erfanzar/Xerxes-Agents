// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { closeSync, constants, fstatSync, openSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, isAbsolute, join } from 'node:path'
import { createHelperPorts } from './helperPorts.js'
import { recoverSwap, runSwap } from './swapTransaction.js'
import { fileJournalStore, updateJournalPath, updateLogPath } from './updateStore.js'
import { createMacBundleProbe } from './macProbe.js'
import { authorizeLayout } from './updateAuthority.js'
import { TERMINAL_PHASES } from './swapTransaction.js'

/**
 * Independent update helper (bundled as runtime/update-helper.js). The runtime
 * copies it out of the verified installed bundle and starts it detached, so it
 * survives the Desktop app and runtime quitting. It acts only on the journal
 * the owner-confirmed transaction wrote; it accepts no paths of its own.
 *
 *   bun update-helper.js --home <XERXES_HOME> [--recover]
 */
export async function helperMain(argv: readonly string[]): Promise<number> {
  const i = argv.indexOf('--home'), home = i >= 0 ? argv[i + 1] : undefined
  if (!home || !isAbsolute(home)) { console.error('update-helper: --home <absolute XERXES_HOME> is required'); return 2 }
  const journalPath = updateJournalPath(home), log = updateLogPath(home)
  const note = (m: string) => {
    if (!owned) { console.error(m); return }
    try {
      const fd = openSync(log, constants.O_NOFOLLOW | constants.O_NONBLOCK | constants.O_APPEND | constants.O_CREAT | constants.O_WRONLY, 0o600)
      try {
        const info = fstatSync(fd)
        if (info.isFile() && info.nlink === 1 && info.uid === process.getuid?.()) writeFileSync(fd, `${new Date().toISOString()} ${m}\n`)
      } finally { closeSync(fd) }
    } catch { console.error(m) }
  }
  const pidFile = join(dirname(journalPath), 'helper.pid')
  const store = fileJournalStore(journalPath)
  let owned = false
  try {
    const journal = await store.read()
    if (!journal || TERMINAL_PHASES.has(journal.phase)) return 0
    const probe = createMacBundleProbe()
    if (process.platform !== 'darwin' || !argv.includes('--transaction') || argv[argv.indexOf('--transaction') + 1] !== journal.id ||
        await probe.sha256(import.meta.path, 16 * 1024 * 1024) !== journal.helperSha256) throw new Error('Helper authorization mismatch')
    await authorizeLayout(home, journal, probe)
    const ports = createHelperPorts(home, journal)
    await ports.readJournal()
    writeFileSync(pidFile, `${process.pid}\n`, { mode: 0o600, flag: 'wx' })
    owned = true
    const result = journal.phase === 'prepared' && !argv.includes('--recover') ? await runSwap(ports, journal) : await recoverSwap(ports)
    note(result ? `tx=${result.journal.id} phase=${result.phase} outcome=${result.outcome}${result.journal.error ? ` error=${result.journal.error}` : ''}` : `tx=${journal.id} already ${journal.phase}`)
    return 0
  } catch (e) {
    note(`helper error: ${e instanceof Error ? e.message : String(e)}`)
    if (owned) {
      const j = await store.read()
      if (j && !TERMINAL_PHASES.has(j.phase) && j.id === argv[argv.indexOf('--transaction') + 1]) await store.write({ ...j, phase: 'failed', updatedAt: Date.now(), outcome: 'manual_review_required' })
    }
    return 1
  } finally { if (owned) rmSync(pidFile, { force: true }) }
}

if (import.meta.main) process.exit(await helperMain(process.argv.slice(2)))
