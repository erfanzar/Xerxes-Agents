// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { spawn } from 'node:child_process'
import { existsSync, rmSync, writeFileSync } from 'node:fs'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { XERXES_VERSION } from '../../core/version.js'
import { writeSshConnectionConfig } from '../../security/sshConnectionConfig.js'
import { sshFailure } from '../../security/sshDiagnostics.js'
import { remoteBootstrapScript } from './remoteBootstrap.js'
import { startSshSocketTunnel } from './sshSocketTunnel.js'
import { withTerminalSuspended } from './terminalRuntime.opentui.js'

export interface RemoteWorkspacePreparation {
  readonly machine: RemoteMachine; readonly socketPath: string; readonly projectDir: string
  readonly resumeSessionId?: string; readonly signal: AbortSignal
}
export interface PreparedRemoteWorkspace { readonly sessionId: string; readonly sessionKey?: string; close(): Promise<void> }
export interface RemoteMachine { alias: string; target: string; workspacePath: string }

export const sshDestination = (target: string): string => (/:[0-9]+$/.test(target) ? `ssh://${target}` : target)

export function parseRemoteMachine(value: unknown): RemoteMachine {
  if (!value || typeof value !== 'object') throw new Error('Invalid remote machine response')
  const r = value as Record<string, unknown>
  if (typeof r.alias !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(r.alias) ||
      typeof r.target !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9_.@:-]*$/.test(r.target) ||
      typeof r.workspacePath !== 'string' || !r.workspacePath.startsWith('/') || /[\0\r\n]/.test(r.workspacePath)) {
    throw new Error('Invalid remote machine response')
  }
  return { alias: r.alias, target: r.target, workspacePath: r.workspacePath }
}

const quoteShell = (v: string): string => `'${v.replaceAll("'", "'\\''")}'`
const TUNNEL_RETRY_WAITS_MS = [250, 1000, 2000, 5000] as const
const TUNNEL_RECOVERY_WINDOW_MS = 30_000
class RemoteSessionEndedError extends Error {}

function remoteFailureHint(error: Error): string {
  if (/host key|host identification/i.test(error.message)) return 'SSH host verification failed. Verify the destination in a terminal before reconnecting.'
  if (/permission denied|authentication/i.test(error.message)) return 'SSH authentication failed. Restore access to this destination before reconnecting.'
  return 'SSH reconnection failed. Your draft is still here; copy it before exiting and reconnecting with /machine.'
}

export const remoteMachineCommand = (machine: RemoteMachine): string =>
  `exec sh -c ${quoteShell(remoteBootstrapScript(parseRemoteMachine(machine).workspacePath, 'daemon', { version: XERXES_VERSION }))}`

export async function connectRemoteMachine(
  machine: RemoteMachine,
  options: {
    signal?: AbortSignal; spawnProcess?: typeof spawn; suspend?: (run: () => Promise<void>) => Promise<void>
    tuiEntry?: string; resumeSessionId?: string; prepare?: (remote: RemoteWorkspacePreparation) => Promise<PreparedRemoteWorkspace>
    onSessionId?: (id: string) => void; onProgress?: (message: string) => void
  } = {},
): Promise<void> {
  const command = remoteMachineCommand(machine)
  if (options.signal?.aborted) throw new Error('Remote connection cancelled')
  const launch = options.spawnProcess ?? spawn
  const ssh = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no', '-o', 'ForwardX11=no', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3']
  const directory = await mkdtemp(join(tmpdir(), 'xr-'))
  const socket = join(directory, 'rpc.sock'), sessionFile = join(directory, 'active-session'), statusFile = join(directory, 'transport-status')
  try {
    ssh.unshift('-F', await writeSshConnectionConfig(directory))
    options.onProgress?.('Checking remote runtime…')
    const output = await new Promise<string>((resolve, reject) => {
      const child = launch('ssh', [...ssh, '-T', '--', sshDestination(machine.target), command], { stdio: ['ignore', 'pipe', 'pipe'] })
      let stdout = '', stderr = '', killTimer: ReturnType<typeof setTimeout> | undefined
      const cleanup = () => { clearTimeout(timer); options.signal?.removeEventListener('abort', abort) }
      const stop = (err: Error) => {
        cleanup(); child.kill('SIGTERM'); killTimer = setTimeout(() => child.kill('SIGKILL'), 1000); killTimer.unref?.(); reject(err)
      }
      const abort = () => stop(new Error('Remote connection cancelled'))
      const timer = setTimeout(() => stop(new Error('Remote setup timed out; inspect ~/.xerxes/remote-runtime/setup.log.')), 300_000)
      options.signal?.addEventListener('abort', abort, { once: true })
      if (options.signal?.aborted) abort()
      child.stdout?.on('data', c => { stdout = (stdout + String(c)).slice(-65536) })
      child.stderr?.on('data', c => { stderr = (stderr + String(c)).slice(-8192) })
      child.once('error', () => { cleanup(); clearTimeout(killTimer); reject(new Error('Could not start SSH. Check that the SSH client is installed and executable.')) })
      child.once('close', code => {
        cleanup(); clearTimeout(killTimer)
        if (options.signal?.aborted) reject(new Error('Remote connection cancelled'))
        else if (code !== 0) reject(sshFailure('setup', stderr || stdout))
        else resolve(stdout)
      })
    })
    const ready = output.split('\n').find(l => l.startsWith('XERXES_REMOTE_READY '))
    if (!ready) throw new Error('Remote setup did not return a daemon address.')
    let remote: unknown
    try { remote = JSON.parse(ready.slice('XERXES_REMOTE_READY '.length)) }
    catch { throw new Error('Remote setup returned an invalid daemon address. Check the installed remote runtime.') }
    if (!remote || typeof remote !== 'object' || !('socketPath' in remote) || !('projectDir' in remote) ||
        typeof remote.socketPath !== 'string' || !remote.socketPath.startsWith('/') || /[:\r\n\0]/u.test(remote.socketPath) ||
        typeof remote.projectDir !== 'string' || !remote.projectDir.startsWith('/') || /[\r\n\0]/u.test(remote.projectDir)) {
      throw new Error('Invalid remote daemon address.')
    }
    options.onProgress?.('Opening SSH tunnel…')
    let tunnel: ReturnType<typeof startSshSocketTunnel> | undefined, failure: Error | undefined, local: ReturnType<typeof spawn> | undefined
    let closing = false, prepared: PreparedRemoteWorkspace | undefined, retryTimer: ReturnType<typeof setTimeout> | undefined
    let retries = 0, outageStarted: number | undefined
    const preparationAbort = new AbortController()
    const status = (state: 'reconnecting' | 'failed', message: string) => writeFileSync(statusFile, JSON.stringify({ state, message }), { mode: 0o600 })
    const startTunnel = () => {
      if (closing || options.signal?.aborted) return
      failure = undefined
      let settled = false
      const failed = (err: Error) => {
        if (settled || closing) return
        settled = true; failure = err
        if (!local) preparationAbort.abort()
        rmSync(socket, { force: true })
        if (!local || options.signal?.aborted) return
        outageStarted ??= Date.now()
        if (retryableRemoteFailure(err) && Date.now() - outageStarted < TUNNEL_RECOVERY_WINDOW_MS) {
          status('reconnecting', 'SSH disconnected; reconnecting to the same workspace…')
          retryTimer = setTimeout(startTunnel, TUNNEL_RETRY_WAITS_MS[Math.min(retries++, TUNNEL_RETRY_WAITS_MS.length - 1)]!)
          retryTimer.unref?.()
        } else { status('failed', remoteFailureHint(err)) }
      }
      tunnel = startSshSocketTunnel({
        ssh, target: sshDestination(machine.target), controlPath: join(directory, 'control.sock'),
        localSocket: socket, remoteSocket: remote.socketPath as string, onFailure: failed, spawnProcess: launch,
        onReady: () => { if (!settled) { retries = 0; outageStarted = undefined } },
      })
    }
    const abort = () => { failure = new Error('Remote connection cancelled'); clearTimeout(retryTimer); tunnel?.close(); local?.kill('SIGTERM') }
    startTunnel()
    options.signal?.addEventListener('abort', abort, { once: true })
    try {
      const deadline = Date.now() + 15000
      while (!existsSync(socket)) {
        if (options.signal?.aborted) abort()
        if (failure) throw failure
        if (Date.now() >= deadline) throw new Error('SSH tunnel startup timed out.')
        await delay(25)
      }
      if (failure) throw failure
      if (options.prepare) {
        options.onProgress?.('Review remote task setup…')
        prepared = await options.prepare({
          machine, socketPath: socket, projectDir: remote.projectDir as string,
          ...(options.resumeSessionId ? { resumeSessionId: options.resumeSessionId } : {}),
          signal: options.signal ? AbortSignal.any([options.signal, preparationAbort.signal]) : preparationAbort.signal,
        })
        if (failure) throw failure
        if (options.signal?.aborted || preparationAbort.signal.aborted) throw new Error('Remote connection cancelled')
        options.onSessionId?.(prepared.sessionId)
      }
      options.onProgress?.('Opening remote workspace…')
      await (options.suspend ?? withTerminalSuspended)(() => new Promise<void>((resolve, reject) => {
        if (failure) { reject(failure); return }
        if (options.signal?.aborted) { reject(new Error('Remote connection cancelled')); return }
        local = launch(process.execPath, [options.tuiEntry ?? process.argv[1]!], {
          stdio: 'inherit',
          env: {
            ...process.env, XERXES_REMOTE_SOCKET: socket, XERXES_PROJECT_DIR: remote.projectDir as string,
            XERXES_REMOTE_LABEL: machine.alias, XERXES_REMOTE_STATUS_FILE: statusFile,
            XERXES_CWD: remote.projectDir as string, XERXES_TUI_RESUME: prepared?.sessionId ?? options.resumeSessionId ?? '',
            XERXES_TUI_PREPARED_SESSION_KEY: prepared?.sessionKey ?? '', XERXES_TUI_QUERY: '', XERXES_TUI_ACTIVE_SESSION_FILE: sessionFile,
          },
        })
        local.once('error', reject)
        local.once('close', code => failure ? reject(new RemoteSessionEndedError(remoteFailureHint(failure))) : code === 0 ? resolve() : reject(new RemoteSessionEndedError(`Local remote-workspace TUI exited (${code}).`)))
        if (options.signal?.aborted) abort()
      }))
    } finally {
      closing = true; clearTimeout(retryTimer); options.signal?.removeEventListener('abort', abort); preparationAbort.abort()
      try { await prepared?.close() } finally { tunnel?.close() }
    }
  } finally {
    try {
      const saved: unknown = JSON.parse(await readFile(sessionFile, 'utf8'))
      if (saved && typeof saved === 'object' && 'session_id' in saved && typeof saved.session_id === 'string' && /^[a-zA-Z0-9_-]{1,128}$/.test(saved.session_id)) options.onSessionId?.(saved.session_id)
    } catch (err) {
      if (!(err && typeof err === 'object' && 'code' in err && err.code === 'ENOENT')) options.onProgress?.('Could not recover the session ID; use the remote session picker.')
    }
    await rm(directory, { recursive: true, force: true })
  }
}

export function retryableRemoteFailure(error: unknown): boolean {
  if (error instanceof RemoteSessionEndedError) return false
  const msg = error instanceof Error ? error.message : String(error)
  if (/permission denied|authentication|host key|host identification|cancelled|canceled/i.test(msg)) return false
  return /SSH tunnel closed|connection (?:reset|refused|closed)|timed out|network is unreachable|no route to host|broken pipe/i.test(msg)
}

export async function reconnectRemoteMachine(
  machine: RemoteMachine,
  options: NonNullable<Parameters<typeof connectRemoteMachine>[1]> = {},
  connect = connectRemoteMachine,
  wait: (ms: number, signal?: AbortSignal) => Promise<void> = async (ms, signal) => { await delay(ms, undefined, { signal }) },
): Promise<void> {
  let resumeSessionId = options.resumeSessionId
  for (let attempt = 0; ; attempt++) {
    options.signal?.throwIfAborted()
    try {
      await connect(machine, { ...options, ...(resumeSessionId === undefined ? {} : { resumeSessionId }), onSessionId: id => { resumeSessionId = id; options.onSessionId?.(id) } })
      return
    } catch (error) {
      if (options.signal?.aborted || attempt >= 3 || !retryableRemoteFailure(error)) throw error
      const seconds = [2, 5, 10][attempt]!
      options.onProgress?.(`Connection interrupted. Retry ${attempt + 1}/3 in ${seconds}s · Esc cancel`)
      await wait(seconds * 1000, options.signal)
    }
  }
}
