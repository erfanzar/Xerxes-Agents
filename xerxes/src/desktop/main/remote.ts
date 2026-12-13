// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn, type ChildProcess } from 'node:child_process'
import { rm, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { remoteBootstrapScript } from '../../ui/lib/remoteBootstrap.js'
import { XERXES_VERSION } from '../../core/version.js'
import { remoteResumeProgram } from './remoteResume.js'
import { remoteAttachAddress, remoteAttachProgram } from './remoteAttach.js'
import { isSshTarget, sshDestination } from '../../daemon/sshTarget.js'
import { ensureRemoteProviderClis } from './remoteProviderSetup.js'
import { freshSshOptions, verifyRemoteHost, type ConfirmRemoteHostKey } from './remoteHostTrust.js'
import { mkdtempSafe } from './safeTmp.js'

export interface RemoteTarget { alias: string; target: string; workspacePath: string }

export function remoteTarget(value: unknown): RemoteTarget {
  if (!value || typeof value !== 'object') throw new Error('Invalid remote workspace')
  const r = value as Record<string, unknown>
  if (typeof r.alias !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(r.alias) || !isSshTarget(r.target)
    || typeof r.workspacePath !== 'string' || !r.workspacePath.startsWith('/') || r.workspacePath.length > 4096 || /[\x00-\x1f\x7f]/.test(r.workspacePath)) {
    throw new Error('Invalid SSH alias, target, or absolute project folder')
  }
  return { alias: r.alias, target: r.target, workspacePath: r.workspacePath }
}

export function remoteAddress(output: string): {
  socketPath: string; projectDir: string; expectedBuildId?: string; busy?: boolean
  blockers?: string[]; waitingForGoalRound?: boolean; newerRuntime?: boolean
} {
  const line = output.split('\n').find(v => v.startsWith('XERXES_REMOTE_READY '))
  if (!line) throw new Error('Remote setup did not return a daemon address')
  const value: unknown = JSON.parse(line.slice('XERXES_REMOTE_READY '.length))
  if (!value || typeof value !== 'object') throw new Error('Invalid remote daemon address')
  const r = value as Record<string, unknown>
  if (typeof r.socketPath !== 'string' || !r.socketPath.startsWith('/') || /[:\x00-\x1f\x7f]/.test(r.socketPath)
    || typeof r.projectDir !== 'string' || !r.projectDir.startsWith('/') || /[\x00-\x1f\x7f]/.test(r.projectDir)) {
    throw new Error('Invalid remote daemon address')
  }
  if (r.expectedBuildId !== undefined && (typeof r.expectedBuildId !== 'string' || !/^[a-f0-9]{16,64}$/.test(r.expectedBuildId))) {
    throw new Error('Invalid remote build identity')
  }
  const blockers = Array.isArray(r.blockers)
    ? r.blockers.filter((i): i is string => typeof i === 'string' && i.length <= 200 && !/[\x00-\x1f\x7f]/.test(i)).slice(0, 12) : []
  return {
    socketPath: r.socketPath, projectDir: r.projectDir,
    ...(typeof r.expectedBuildId === 'string' ? { expectedBuildId: r.expectedBuildId } : {}),
    ...(r.busy === true ? { busy: true } : {}),
    ...(r.busy === true && blockers.length ? { blockers } : {}),
    ...(r.busy === true && r.waitingForGoalRound === true ? { waitingForGoalRound: true } : {}),
    ...(r.newerRuntime === true ? { newerRuntime: true } : {}),
  }
}

export function runCaptured(binary: string, args: string[], signal: AbortSignal, timeout: number, env?: NodeJS.ProcessEnv): Promise<string> {
  return new Promise((accept, reject) => {
    signal.throwIfAborted()
    const child = spawn(binary, args, { stdio: ['ignore', 'pipe', 'pipe'], ...(env ? { env } : {}) })
    let output = '', errors = '', settled = false
    const finish = (error?: Error) => {
      if (settled) return
      settled = true; clearTimeout(timer); signal.removeEventListener('abort', abort)
      if (error) { child.kill('SIGKILL'); reject(error) } else accept(output)
    }
    const abort = () => finish(new Error('Remote connection cancelled'))
    const timer = setTimeout(() => finish(new Error('Remote setup timed out. Check ~/.xerxes/remote-runtime/setup.log and retry.')), timeout)
    signal.addEventListener('abort', abort, { once: true })
    child.stdout?.on('data', c => { output = (output + String(c)).slice(-1024 * 1024) })
    child.stderr?.on('data', c => { errors = (errors + String(c)).slice(-8192) })
    child.once('error', finish)
    child.once('close', code => finish(code === 0 ? undefined : new Error(`Remote operation failed (${code}): ${errors || output}`)))
    if (signal.aborted) abort()
  })
}

export interface RemoteConnection {
  socketPath: string
  projectDir: string
  expectedBuildId?: string | undefined
  update(force?: boolean): Promise<Record<string, unknown>>
  reconnect(signal: AbortSignal, onFailure: (error: Error) => void): Promise<RemoteConnection>
  close(): Promise<void>
}

export const sshOptions = [
  ...freshSshOptions,
  '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=15',
  '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
  '-o', 'ForwardAgent=no', '-o', 'ForwardX11=no',
]
export const quote = (value: string) => "'" + value.replaceAll("'", "'\\''") + "'"
export type RemoteRunner = typeof runCaptured

/** Read-only host probe shell; emits XERXES_REMOTE_MISSING when Bun is absent. */
export function remoteProbeCommand(program: string): string {
  return 'exec sh -c ' + quote('PATH="$HOME/.bun/bin:$HOME/.local/bin:$PATH"; export PATH; '
    + 'if command -v bun >/dev/null 2>&1; then exec bun -e ' + quote(program) + '; else echo XERXES_REMOTE_MISSING; fi')
}

export function probeRemote(machine: RemoteTarget, program: string, signal: AbortSignal, run: RemoteRunner = runCaptured): Promise<string> {
  return run('ssh', [...sshOptions, '-T', '--', sshDestination(machine.target), remoteProbeCommand(program)], signal, 20000)
}

export interface RemoteOpenPorts {
  run?: RemoteRunner
  spawnTunnel?: (args: string[]) => ChildProcess
  confirmHostKey?: ConfirmRemoteHostKey
  providerSetup?: boolean
  onProviderSetupError?: (error: Error) => void
}

/** Own only the forwarding process; the remote daemon and its durable sessions survive disconnect. */
export async function openRemote(
  value: unknown, signal: AbortSignal, onFailure: (error: Error) => void,
  previousAddress?: ReturnType<typeof remoteAddress>, ports: RemoteOpenPorts = {},
): Promise<RemoteConnection> {
  const machine = remoteTarget(value), destination = sshDestination(machine.target), ssh = sshOptions, run = ports.run ?? runCaptured
  if (ports.confirmHostKey) await verifyRemoteHost(destination, signal, ports.confirmHostKey, run, ssh)
  const bootstrap = (sig: AbortSignal, force?: boolean) => run('ssh', [...ssh, '-T', '--', destination,
    'exec sh -c ' + quote(remoteBootstrapScript(machine.workspacePath, 'daemon', { ...(force === undefined ? {} : { force }), version: XERXES_VERSION }))], sig, 300000)
  const setupProviders = async (sig: AbortSignal) => {
    if (ports.providerSetup === false) return
    // Only automatic companions (claude/codex); Antigravity (agy) is strictly opt-in.
    try { await ensureRemoteProviderClis(machine, sig, run, { includeAgy: false }) }
    catch (error) { (ports.onProviderSetupError ?? (f => console.warn(`Provider CLI setup failed: ${f.message}`)))(error instanceof Error ? error : new Error(String(error))) }
  }
  let address: ReturnType<typeof remoteAddress> | undefined
  if (previousAddress) {
    const probe = (await probeRemote(machine, remoteResumeProgram(previousAddress.socketPath), signal, run)).split('\n')
    if (probe.includes('XERXES_REMOTE_ALIVE')) address = previousAddress
    else if (!probe.includes('XERXES_REMOTE_MISSING')) throw new Error('Remote runtime probe did not return a valid status.')
  }
  if (!address) address = remoteAttachAddress(await probeRemote(machine, remoteAttachProgram(machine.workspacePath), signal, run)) ?? undefined
  if (!address) address = remoteAddress(await bootstrap(signal))
  await setupProviders(signal)
  signal.throwIfAborted()
  const directory = await mkdtempSafe('xd-'), socketPath = join(directory, 'rpc.sock'), updateController = new AbortController()
  let tunnel: ChildProcess | undefined, closing = false, failure: Error | undefined, errors = ''
  const close = async () => {
    if (closing) return
    closing = true; updateController.abort(); signal.removeEventListener('abort', abort)
    tunnel?.kill('SIGKILL'); await rm(directory, { recursive: true, force: true })
  }
  const abort = () => { failure = new Error('Remote connection cancelled'); void close() }
  try {
    signal.addEventListener('abort', abort, { once: true }); signal.throwIfAborted()
    tunnel = (ports.spawnTunnel ?? (args => spawn('ssh', args, { stdio: ['ignore', 'ignore', 'pipe'] })))([
      ...ssh, '-N', '-T', '-o', 'Compression=yes', '-o', 'ExitOnForwardFailure=yes', '-L', `${socketPath}:${address.socketPath}`, '--', destination,
    ])
    const failed = (error: Error) => { if (!closing) { failure = error; onFailure(error) } }
    tunnel.stderr?.on('data', c => { errors = (errors + String(c)).slice(-8192) })
    tunnel.once('error', failed)
    tunnel.once('close', code => failed(new Error(`SSH tunnel closed (${code}). ${errors}`)))
    for (const deadline = Date.now() + 15000; ;) {
      signal.throwIfAborted()
      if (failure) throw failure
      const sock = await stat(socketPath).catch(e => { if (e.code === 'ENOENT') return null; throw e })
      if (sock?.isSocket()) break
      if (Date.now() > deadline) throw new Error('SSH tunnel startup timed out')
      await delay(25, undefined, { signal })
    }
    let reconnectAddress = address
    const { confirmHostKey: _skip, ...reconnectPorts } = ports; void _skip
    const connection: RemoteConnection = {
      socketPath, projectDir: address.projectDir, expectedBuildId: address.expectedBuildId, close,
      reconnect: (s, f) => openRemote(machine, s, f, reconnectAddress, { ...reconnectPorts, providerSetup: false }),
      async update(force = false) {
        const updated = remoteAddress(await bootstrap(updateController.signal, force))
        if (updated.socketPath !== address.socketPath || updated.projectDir !== address.projectDir) throw new Error('Remote daemon address changed; reconnect this workspace.')
        reconnectAddress = updated; connection.expectedBuildId = updated.expectedBuildId
        await setupProviders(updateController.signal)
        return updated.busy
          ? { ok: false, busy: true, blockers: updated.blockers ?? [], ...(updated.waitingForGoalRound ? { waiting_for_goal_round: true } : {}) }
          : { ok: true }
      },
    }
    return connection
  } catch (error) { await close(); throw error }
}
