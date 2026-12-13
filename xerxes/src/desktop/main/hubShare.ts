// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { execFile, spawn } from 'node:child_process'
import { join } from 'node:path'

import { errorMessage } from '../../core/parse.js'
import { parseCliJson, type CliRunner } from './hubCli.js'
import { HUB_SETTINGS_FILE, readStoredHubCached } from './hubStorage.js'

export interface ShareProcess { readonly exited: Promise<number | null>; kill(): void }
export interface ShareInput { readonly label: string; readonly localSocket: string }
export interface HubShareDeps {
  readonly mode?: () => 'local' | 'remote' | undefined
  readonly target: () => string | undefined
  readonly ssh: (args: readonly string[], timeoutMs: number) => Promise<{ readonly code: number | null; readonly stdout: string; readonly stderr: string }>
  readonly spawnSsh: (args: readonly string[]) => ShareProcess
  readonly cli: CliRunner; readonly log: (message: string) => void; readonly sleep?: (ms: number) => Promise<void>
}
export interface HubShareHandle { close(): Promise<void>; readonly ready: Promise<HubShareOutcome> }
export type HubShareOutcome =
  | { readonly state: 'shared'; readonly machineId: string; readonly attached: 'route' | 'machine'; readonly trusted: boolean }
  | { readonly state: 'skipped'; readonly reason: string }
  | { readonly state: 'failed'; readonly reason: string }

const BASE = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ControlMaster=no', '-o', 'ControlPath=none', '-o', 'ForwardAgent=no', '-o', 'ForwardX11=no']
export const shareSlug = (v: string): string => v.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'remote'
const quote = (v: string): string => `'${v.replaceAll("'", `'\\''`)}'`
const clean = (t: string): string => t.split('\n').map(l => l.trim()).find(Boolean)?.slice(0, 200) ?? 'no output'
const checkSocket = (p: string): boolean => p.startsWith('/') && !/[\s:\0]/.test(p)
export const shareTunnelArgs = (target: string, remoteSocket: string, localSocket: string): string[] =>
  ['-N', ...BASE, '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3', '-R', `${remoteSocket}:${localSocket}`, '--', target]

export function createNodeShareDeps(options: { readonly home: string; readonly cli: CliRunner; readonly env?: Readonly<Record<string, string | undefined>>; readonly log?: (message: string) => void }): HubShareDeps {
  const env = options.env ?? process.env, ssh = env.XERXES_SSH?.trim() || '/usr/bin/ssh', settingsPath = join(options.home, HUB_SETTINGS_FILE)
  const readHub = () => (env.XERXES_HUB_SHARE?.trim().toLowerCase() === 'off' ? undefined : readStoredHubCached(settingsPath))
  return {
    mode: () => { const hub = readHub(); return hub === undefined ? undefined : hub.mode === 'local' ? 'local' : hub.target ? 'remote' : undefined },
    target: () => readHub()?.target ?? undefined,
    ssh: (args, timeoutMs) => new Promise(resolve => {
      execFile(ssh, [...args], { timeout: timeoutMs, maxBuffer: 1024 * 1024, encoding: 'utf8' }, (error, stdout, stderr) => {
        resolve({ code: error === null ? 0 : typeof (error as { code?: unknown }).code === 'number' ? (error as { code: number }).code : null, stdout, stderr })
      })
    }),
    spawnSsh: args => {
      const child = spawn(ssh, [...args], { stdio: ['ignore', 'ignore', 'ignore'] })
      return { exited: new Promise(r => { child.once('exit', code => r(code)); child.once('error', () => r(null)) }), kill: () => { child.kill('SIGTERM') } }
    },
    cli: options.cli, log: options.log ?? (m => console.warn(m)),
  }
}

/** Serialize relay ownership per Hub socket slug across all open windows and views. */
export function createShareRegistry(start: (input: ShareInput) => HubShareHandle): (input: ShareInput) => HubShareHandle {
  interface Entry { readonly input: ShareInput; handle: HubShareHandle | undefined; closed: boolean }
  const queues = new Map<string, Entry[]>(), handoffs = new Map<string, Promise<void>>()
  const promote = (slug: string): void => { const next = queues.get(slug)?.find(e => !e.closed); if (next && next.handle === undefined) next.handle = start(next.input) }
  return input => {
    const slug = shareSlug(input.label), queue = queues.get(slug) ?? []
    queues.set(slug, queue)
    const entry: Entry = { input, handle: undefined, closed: false }, owner = queue.find(r => !r.closed)
    queue.push(entry)
    if (owner === undefined && !handoffs.has(slug)) entry.handle = start(input)
    return {
      ready: entry.handle?.ready ?? Promise.resolve({ state: 'skipped', reason: `${input.label} is already relayed to the Hub by another window` }),
      async close() {
        if (entry.closed) return
        entry.closed = true; queue.splice(queue.indexOf(entry), 1)
        if (queue.length === 0) queues.delete(slug)
        if (entry.handle === undefined) return
        const handoff = (handoffs.get(slug) ?? Promise.resolve()).then(() => entry.handle!.close()).finally(() => {
          if (handoffs.get(slug) === handoff) handoffs.delete(slug)
          promote(slug)
        })
        handoffs.set(slug, handoff); await handoff
      },
    }
  }
}

export function shareRemoteWorkspace(deps: HubShareDeps, input: ShareInput): HubShareHandle {
  const sleep = deps.sleep ?? (ms => new Promise<void>(r => { const t = setTimeout(r, ms); t.unref?.() }))
  let closed = false, child: ShareProcess | undefined, remoteSocket: string | undefined
  const mode = deps.mode?.(), target = deps.target()?.trim()

  const attachAndTrust = async (attachArgs: readonly string[], trustArgs: readonly string[], hubDesc: string, untrustedDesc: string): Promise<HubShareOutcome> => {
    const attached = await deps.cli.run(attachArgs, { timeoutMs: 60_000 })
    const json = attached.exitCode === 0 ? parseCliJson(attached.stdout) : undefined
    const machineId = typeof json?.machine_id === 'string' ? json.machine_id : undefined
    if (machineId === undefined || (json?.attached !== 'route' && json?.attached !== 'machine')) {
      return { state: 'failed', reason: `${hubDesc} did not attach it: ${clean(attached.stderr || attached.stdout || attached.spawnError || '')}` }
    }
    const trust = await deps.cli.run(trustArgs, { timeoutMs: 60_000 })
    const trusted = trust.exitCode === 0 && parseCliJson(trust.stdout)?.enrolled === true
    if (!trusted) deps.log(`Hub share: ${input.label} ${untrustedDesc} (${clean(trust.stderr || trust.stdout || trust.spawnError || '')}); the Hub can only read it.`)
    return { state: 'shared', machineId, attached: json.attached, trusted }
  }

  const run = async (): Promise<HubShareOutcome> => {
    if (!checkSocket(input.localSocket)) return { state: 'failed', reason: 'the local forward socket path is not usable' }
    if (mode === 'local') {
      return attachAndTrust(['machines', 'attach', '--socket', input.localSocket, '--label', input.label, '--json'], ['trust', '--local', '--socket', input.localSocket, '--json'], 'the local Hub', 'is shared with the local Hub but its daemon does not trust the Hub key yet')
    }
    if (!target) return { state: 'skipped', reason: 'no Hub is set up in this app' }
    if (!/^[A-Za-z0-9_.@][A-Za-z0-9_.@:[\]-]{0,252}$/.test(target)) return { state: 'skipped', reason: 'the saved Hub address is not a plain SSH target' }
    const prepared = await deps.ssh([...BASE, '--', target, 'mkdir -p "$HOME/.xerxes/tunnels" && chmod 700 "$HOME/.xerxes/tunnels" && printf "%s\\n" "$HOME"'], 30_000)
    if (prepared.code !== 0) return { state: 'failed', reason: `could not reach the Hub host: ${clean(prepared.stderr || prepared.stdout)}` }
    const home = prepared.stdout.trim().split('\n').at(-1)?.trim() ?? ''
    if (!home.startsWith('/')) return { state: 'failed', reason: 'the Hub host reported no home directory' }
    remoteSocket = `${home}/.xerxes/tunnels/mac-relay-${shareSlug(input.label)}.sock`
    if (!checkSocket(remoteSocket)) return { state: 'failed', reason: 'the Hub home directory makes an unusable socket path' }
    const socket = remoteSocket
    void (async () => {
      for (let delay = 1000; !closed;) {
        await deps.ssh([...BASE, '--', target, `rm -f ${quote(socket)}`], 20_000).catch(() => undefined)
        if (closed) break
        const started = Date.now()
        child = deps.spawnSsh(shareTunnelArgs(target, socket, input.localSocket))
        await child.exited.catch(() => null); child = undefined
        if (closed) break
        delay = Date.now() - started > 60_000 ? 1000 : Math.min(delay * 2, 60_000); await sleep(delay)
      }
    })()
    let up = false
    for (let i = 0; i < 40 && !closed; i++) {
      if ((await deps.ssh([...BASE, '--', target, `test -S ${quote(socket)}`], 15_000)).code === 0) { up = true; break }
      await sleep(500)
    }
    if (!up) return { state: 'failed', reason: 'the relayed socket never appeared on the Hub host' }
    return attachAndTrust(['remote', target, 'machines', 'attach', '--socket', socket, '--label', input.label, '--json'], ['trust', target, '--socket', input.localSocket, '--json'], 'the Hub', 'is shared but its daemon does not trust the Hub key yet')
  }

  const ready = run().catch((error: unknown): HubShareOutcome => ({ state: 'failed', reason: errorMessage(error) }))
    .then(o => { if (o.state === 'failed') deps.log(`Hub share for ${input.label} failed: ${o.reason}`); return o })
  return {
    ready,
    async close() {
      if (closed) return
      closed = true; child?.kill()
      if (target && remoteSocket) await deps.ssh([...BASE, '--', target, `rm -f ${quote(remoteSocket)}`], 20_000).catch(() => undefined)
    },
  }
}
