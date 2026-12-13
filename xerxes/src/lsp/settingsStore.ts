// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { closeSync, constants, fstatSync, fsyncSync, linkSync, openSync, readSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { parseLspConfig, type LspServerConfig } from './config.js'

const digest = (s: Uint8Array | string) => new Bun.CryptoHasher('sha256').update(s).digest('hex')
const MISSING = digest('xerxes:lsp:missing'), utf8 = new TextDecoder('utf-8', { fatal: true })
export interface LspSettingsSnapshot { readonly revision: string; readonly servers: readonly LspServerConfig[]; readonly warnings?: readonly string[] }

/** Host-only snapshots contain executable settings. Never serialize them to transcript output. */
export class LspSettingsStore {
  constructor(readonly path: string) {}
  read(): LspSettingsSnapshot {
    let fd: number
    try { fd = openSync(this.path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK) } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return { revision: MISSING, servers: [] }
      throw new Error('Cannot open user lsp.json; use a readable regular file')
    }
    try {
      const st = fstatSync(fd); if (!st.isFile() || st.nlink !== 1) throw new Error('LSP settings require a regular file with one hard link')
      const buf = Buffer.alloc(1_048_577); let size = 0
      while (size < buf.length) { const n = readSync(fd, buf, size, buf.length - size, null); if (!n) break; size += n }
      if (size === buf.length) throw new Error('LSP settings exceed 1 MiB')
      const bytes = buf.subarray(0, size)
      let value: unknown; try { value = JSON.parse(utf8.decode(bytes)) } catch { throw new Error('User lsp.json must contain valid UTF-8 JSON') }
      return { revision: digest(bytes), servers: parseLspConfig(value) }
    } finally { closeSync(fd) }
  }
  save(value: unknown, revision: string): LspSettingsSnapshot {
    const servers = parseLspConfig(value)
    if (!/^[a-f0-9]{64}$/.test(revision)) throw new Error('Invalid LSP settings revision')
    const source = `${JSON.stringify({ servers }, null, 2)}\n`
    if (Buffer.byteLength(source) > 1_048_576) throw new Error('LSP settings exceed 1 MiB')
    const lockPath = `${this.path}.settings-lock`, temp = join(dirname(this.path), `.lsp-settings-${crypto.randomUUID()}.tmp`)
    const checkRev = () => { if (this.read().revision !== revision) throw new Error('LSP settings changed; reload before saving') }
    let lock: number, exists = false, committed: { revision: string; servers: readonly LspServerConfig[]; warnings: string[] } | undefined
    try { lock = openSync(lockPath, 'wx', 0o600) } catch { throw new Error('Cannot acquire LSP settings lock; inspect file permissions or an interrupted writer before retrying') }
    try {
      writeFileSync(lock, JSON.stringify({ pid: process.pid, createdAt: Date.now() })); fsyncSync(lock); checkRev()
      const fd = openSync(temp, 'wx', 0o600); exists = true
      try { writeFileSync(fd, source); fsyncSync(fd) } finally { closeSync(fd) }
      checkRev()
      if (revision === MISSING) linkSync(temp, this.path); else { renameSync(temp, this.path); exists = false }
      committed = { revision: digest(source), servers, warnings: [] }
      let dirFd: number | undefined
      try { dirFd = openSync(dirname(this.path), constants.O_RDONLY); fsyncSync(dirFd) }
      catch { committed.warnings.push('Settings saved; directory synchronization failed and crash durability is uncertain') }
      finally { if (dirFd !== undefined) try { closeSync(dirFd) } catch { committed.warnings.push('Settings saved; directory handle cleanup failed') } }
      return committed
    } finally {
      const fails: string[] = [], clean = (l: string, fn: () => void) => { try { fn() } catch { fails.push(l) } }
      clean('lock handle', () => closeSync(lock)); if (exists) clean('temporary file', () => unlinkSync(temp)); clean('settings lock', () => unlinkSync(lockPath))
      if (fails.length) { const w = `LSP settings cleanup failed: ${fails.join(', ')}`; if (committed) committed.warnings.push(w); else throw new Error(w) }
    }
  }
}
