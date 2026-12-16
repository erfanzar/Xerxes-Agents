// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { mkdir, readFile, rm } from 'node:fs/promises'
import { connect } from 'node:net'
import { dirname } from 'node:path'
import { daemonPaths } from '../daemon/paths.js'
import { UPDATE_SPACE_MARGIN_BYTES, type BundleProbe } from './appUpdate.js'
import { authorizeLayout, trustedBundle } from './updateAuthority.js'
import { createMacBundleProbe } from './macProbe.js'
import type { HealthReport, SwapJournal, SwapPorts } from './swapTransaction.js'
import { desktopHealthPath, fileJournalStore, updateJournalPath, type JournalStore } from './updateStore.js'

// POSIX rename can replace an unrelated empty directory. Darwin's RENAME_EXCL
// makes non-replacement a property of the actual filesystem operation.
async function renameExclusive(from: string, to: string) {
  if (process.platform !== 'darwin') throw new Error('macOS required')
  const { dlopen } = await import('bun:ffi')
  const lib = dlopen('/usr/lib/libSystem.B.dylib', { renamex_np: { args: ['ptr', 'ptr', 'u32'], returns: 'int' } })
  try {
    if (lib.symbols.renamex_np(Buffer.from(from + '\0'), Buffer.from(to + '\0'), 4) !== 0) throw new Error('Exclusive rename failed')
  } finally { lib.close() }
}

async function run(argv: readonly string[], timeoutMs = 120_000): Promise<{ code: number; out: string }> {
  const child = Bun.spawn([...argv], { stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', env: { PATH: '/usr/bin:/bin:/usr/sbin:/sbin', LC_ALL: 'C' } })
  const timer = setTimeout(() => { try { child.kill('SIGKILL') } catch { /* gone */ } }, timeoutMs)
  try {
    const [out, err, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
    return { code, out: `${out}\n${err}` }
  } finally { clearTimeout(timer) }
}

/** PIDs whose executable lives inside `app` (GUI, helpers and the bundled runtime), excluding this helper. */
export async function processTable(command: typeof run) {
  const r = await command(['/bin/ps', '-axww', '-o', 'pid=,comm='], 2000)
  if (r.code !== 0) throw new Error('Process enumeration failed')
  const table = new Map<number, string>()
  for (const line of r.out.split('\n')) {
    if (!line.trim()) continue
    const m = /^\s*(\d+)\s+(.+)$/.exec(line)
    if (!m) throw new Error('Unreadable process listing')
    const pid = Number(m[1]), comm = m[2]!.trim()
    if (table.has(pid) || !comm) throw new Error('Ambiguous process listing')
    table.set(pid, comm)
  }
  if (!table.has(process.pid) || !table.has(1)) throw new Error('Incomplete process listing')
  table.delete(process.pid)
  return table
}

/** One NDJSON JSON-RPC call to the local daemon socket, bounded by `signal`. */
export function daemonCall(socketPath: string, method: string, params: Record<string, unknown>, signal: AbortSignal): Promise<Record<string, unknown> | undefined> {
  return new Promise(resolve => {
    if (signal.aborted || !existsSync(socketPath)) { resolve(undefined); return }
    const sock = connect(socketPath)
    let buf = '', done = false
    const finish = (v: Record<string, unknown> | undefined) => { if (done) return; done = true; sock.destroy(); signal.removeEventListener('abort', onAbort); resolve(v) }
    const onAbort = () => finish(undefined)
    signal.addEventListener('abort', onAbort, { once: true })
    sock.on('error', () => finish(undefined))
    sock.on('close', () => finish(undefined))
    sock.on('connect', () => sock.write(`${JSON.stringify({ jsonrpc: '2.0', id: 1, method, params })}\n`))
    sock.on('data', chunk => {
      buf += chunk.toString('utf8')
      if (buf.length > 4 * 1024 * 1024) { finish(undefined); return }
      for (let i = buf.indexOf('\n'); i >= 0; i = buf.indexOf('\n')) {
        const line = buf.slice(0, i); buf = buf.slice(i + 1)
        try {
          const msg = JSON.parse(line) as Record<string, unknown>
          if (msg.id === 1) finish(msg.jsonrpc === '2.0' && !msg.error && typeof msg.result === 'object' && msg.result !== null ? msg.result as Record<string, unknown> : undefined)
        } catch { /* ignore non-JSON */ }
      }
    })
  })
}

export interface HelperHost {
  probe: BundleProbe; store: JournalStore; command: typeof run; rpc: typeof daemonCall
  sleep(ms: number): Promise<void>; now(): number; signal(pid: number): void
  move(from: string, to: string): Promise<void>; reserve(path: string): Promise<void>; remove(path: string): Promise<void>
  desktop(): Promise<Record<string, unknown>>; socketExists(path: string): Promise<boolean>
}

export function createHelperPorts(home: string, initial: SwapJournal, host: HelperHost = {
  probe: createMacBundleProbe(), store: fileJournalStore(updateJournalPath(home)), command: run, rpc: daemonCall,
  sleep: ms => Bun.sleep(ms), now: Date.now, signal: pid => process.kill(pid, 'SIGTERM'), move: renameExclusive,
  reserve: async path => { await mkdir(path, { mode: 0o700 }) }, remove: path => rm(path, { recursive: true }),
  desktop: async () => JSON.parse(await readFile(desktopHealthPath(home), 'utf8')),
  socketExists: async path => (await createMacBundleProbe().kind(path)) !== undefined,
}): SwapPorts {
  const { probe, store, command } = host
  const socket = daemonPaths(undefined, { XERXES_HOME: home }).socketPath
  const app = initial.installedPath, root = `${app}/Contents/`
  const gui = (path: string) => path.startsWith(root + 'MacOS/') || path.startsWith(root + 'Frameworks/')
  const runtime = (path: string | undefined) => path === root + 'Resources/bun'
  const table = () => processTable(command)
  const running = async () => [...(await table()).values()].some(gui)
  let current = initial, launchedAt = initial.updatedAt, idle = false
  const pinned = async () => {
    const j = await store.read()
    if (!j || JSON.stringify(j) !== JSON.stringify(current)) throw new Error('Transaction checkpoint drift')
    return j
  }
  const guard = async () => {
    const layout = await authorizeLayout(home, await pinned(), probe)
    await pinned()
    return layout
  }
  const quiet = async (paths: string[], checkSocket: boolean) => {
    if ((checkSocket && await host.socketExists(socket)) || [...(await table()).values()].some(exe => paths.some(path => exe.startsWith(`${path}/Contents/`)))) throw new Error('Bundle or runtime still in use')
  }
  return {
    readJournal: pinned,
    async writeJournal(j) {
      await pinned(); await store.write(j)
      const next = await store.read()
      if (!next || next.id !== j.id || next.phase !== j.phase || next.revision !== j.revision) throw new Error('Transaction changed during write')
      current = next
    },
    exists: async path => await probe.kind(path) !== undefined,
    node: path => probe.node(path),
    digest: async path => (await trustedBundle(path, probe)).digest,
    appRunning: async path => { if (path !== app) throw new Error('Unexpected app'); return running() },
    async copyBundle(from, to) {
      const l = await guard()
      if (!idle || current.phase !== 'waiting_quit' || from !== l.candidate.path || to !== l.copy || await probe.kind(to) ||
          !(await probe.freeBytes(dirname(app)) >= await probe.bundleBytes(from) + UPDATE_SPACE_MARGIN_BYTES)) throw new Error('Unsafe staging request')
      await host.reserve(to)
      const node = await probe.node(to)
      const r = await command(['/usr/bin/ditto', from, to], 600_000)
      if (r.code !== 0 || await probe.node(to) !== node) throw new Error('Unverified copy')
    },
    async rename(from, to) {
      const l = await guard()
      const allowed = (idle && current.phase === 'moved_old' && from === app && to === l.old) ||
        (idle && current.phase === 'installed_new' && from === l.copy && to === app) ||
        (current.phase === 'restoring' && ((l.source === l.old && from === app && to === l.failed) || (from === l.old && to === app)))
      if (!allowed || await probe.kind(to)) throw new Error('Refused move')
      await quiet([app, l.old, l.copy, l.failed], true)
      await host.move(from, to)
    },
    async remove(path) {
      const l = await guard()
      const prior = path === l.prior && current.phase === 'committing'
      if (!prior && !(path === l.copy && current.incomingNode) && !(path === l.failed && current.phase === 'restoring')) throw new Error('Refused cleanup')
      await quiet([path], false)
      if (await probe.node(path) !== (prior ? current.previous?.node : current.incomingNode)) throw new Error('Cleanup target replaced')
      await host.remove(path)
    },
    async launch(path) {
      const l = await guard()
      if (path !== app || (current.phase === 'launched' ? l.source !== l.old : l.source !== app) || await running()) throw new Error('Unconfirmed launch')
      launchedAt = host.now()
      if ((await command(['/usr/bin/open', '-n', app], 60_000)).code !== 0) throw new Error('Launch failed')
      idle = false
    },
    async terminate(path) {
      await guard()
      if (!idle || path !== app || current.phase !== 'rolling_back' || await host.socketExists(socket)) throw new Error('No confirmed candidate stop')
      const main = [...await table()].filter(([, exe]) => exe.startsWith(root + 'MacOS/'))
      if (main.length !== 1) throw new Error('Ambiguous Desktop process')
      const [pid, exe] = main[0]!
      if ((await table()).get(pid) !== exe) throw new Error('Desktop changed')
      host.signal(pid)
      for (let i = 0; i < 40; i++) { if (!await running()) return; await host.sleep(250) }
      throw new Error('Desktop termination timed out')
    },
    async stopRuntime(build) {
      await guard(); idle = false
      const rollback = current.phase === 'rolling_back'
      if ((!rollback && current.phase !== 'waiting_quit') || build !== (rollback ? current.candidateBuildId : current.installedBuildId)) return false
      const signal = AbortSignal.timeout(15_000)
      const status = await host.rpc(socket, 'runtime.status', {}, signal)
      if (status?.ok !== true || status.runtime_ready !== true || status.daemon_build_id !== build || typeof status.pid !== 'number' || !runtime((await table()).get(status.pid))) return false
      const response = await host.rpc(socket, 'runtime.restart_if_idle', { requested_by: 'Xerxes app update (owner confirmed)', app_update_pid: status.pid }, signal)
      if (signal.aborted || response?.ok !== true || response.busy || response.error) return false
      const deadline = host.now() + 30_000
      do {
        const processes = await table()
        if (!processes.has(status.pid) && !await host.socketExists(socket) && ![...processes.values()].some(exe => exe.startsWith(root) && !(rollback && gui(exe)))) {
          idle = true; return true
        }
        await host.sleep(250)
      } while (host.now() < deadline)
      return false
    },
    async health(signal): Promise<HealthReport> {
      const status = await host.rpc(socket, 'runtime.status', {}, signal), desktop = await host.desktop(), processes = await table()
      if (signal.aborted || status?.ok !== true || status.runtime_ready !== true || typeof status.pid !== 'number' || !runtime(processes.get(status.pid)) ||
          typeof desktop.at !== 'number' || desktop.at < launchedAt || desktop.at > host.now() || typeof desktop.pid !== 'number' ||
          !processes.get(desktop.pid)?.startsWith(root + 'MacOS/') || typeof desktop.build_id !== 'string' || typeof status.daemon_build_id !== 'string') return { ok: false }
      return { ok: true, desktopBuildId: desktop.build_id, runtimeBuildId: status.daemon_build_id }
    },
    sleep: host.sleep, now: host.now,
  }
}
