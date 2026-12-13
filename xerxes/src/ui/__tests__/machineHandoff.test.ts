// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { EventEmitter } from 'node:events'
import { writeFileSync, existsSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { execFileSync } from 'node:child_process'
import type { spawn } from 'node:child_process'
import { describe, expect, it, vi } from 'vitest'
import { connectRemoteMachine, parseRemoteMachine, reconnectRemoteMachine, remoteMachineCommand } from '../lib/machineHandoff.js'

const machine = { alias: 'gpu', target: 'me@server', workspacePath: "/work/it's a project; $(touch nope)" }
const READY_LINE = 'XERXES_REMOTE_READY {"socketPath":"/remote/rpc.sock","projectDir":"/remote/project"}\n'

const child = () => {
  const event = Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter(), kill: vi.fn() })
  event.kill.mockImplementation(() => { queueMicrotask(() => event.emit('close', null)); return true })
  return event
}

function tunnelAddress(args: string[]): string {
  const control = args[args.indexOf('-S') + 1]!
  writeFileSync(control, '')
  return join(dirname(control), 'rpc.sock') + ':/remote/rpc.sock'
}

function forwardReply() {
  const reply = child()
  queueMicrotask(() => reply.emit('close', 0))
  return reply
}

function makeStandardLaunch(opts: {
  readonly onTunnel?: (args: string[], socket: string) => ReturnType<typeof child>
  readonly onLocal?: (options: { env?: NodeJS.ProcessEnv } | undefined, local: ReturnType<typeof child>) => void
  readonly readyLine?: string
} = {}) {
  const setup = child(), tunnel = child(), local = child()
  let socket = ''
  const launch = vi.fn((binary: string, args: string[], options?: { env?: NodeJS.ProcessEnv }) => {
    if (args.includes('-O')) return forwardReply()
    if (args.includes('-M')) {
      socket = tunnelAddress(args).split(':')[0]!
      if (opts.onTunnel) return opts.onTunnel(args, socket)
      writeFileSync(socket, '')
      return tunnel
    }
    if (binary === 'ssh') {
      queueMicrotask(() => { setup.stdout.emit('data', opts.readyLine ?? READY_LINE); setup.emit('close', 0) })
      return setup
    }
    if (opts.onLocal) opts.onLocal(options, local)
    else queueMicrotask(() => local.emit('close', 0))
    return local
  })
  return { setup, tunnel, local, launch, getSocket: () => socket }
}

describe('local TUI over SSH', () => {
  it('forwards a private socket and launches the renderer locally, then cleans up', async () => {
    const onSessionId = vi.fn()
    const { tunnel, launch, getSocket } = makeStandardLaunch({
      onLocal: (options, local) => {
        writeFileSync(options!.env!.XERXES_TUI_ACTIVE_SESSION_FILE!, JSON.stringify({ session_id: 'remote-session-1' }))
        queueMicrotask(() => local.emit('close', 0))
      },
    })
    const suspend = vi.fn(async (action: () => Promise<void>) => action())
    await connectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn, suspend, tuiEntry: '/local/entry.js', onSessionId })
    expect(onSessionId).toHaveBeenCalledWith('remote-session-1')
    expect(launch.mock.calls[0]?.[1]).not.toContain('-t')
    expect(launch.mock.calls[1]?.[1]).toContain('-N')
    for (const call of launch.mock.calls.slice(0, 2)) {
      expect(call[1]).toEqual(expect.arrayContaining(['StrictHostKeyChecking=yes', 'ForwardAgent=no', 'ForwardX11=no']))
      const args = call[1]!
      const effective = execFileSync('ssh', ['-G', ...args.slice(0, args.indexOf('--')),
        '-o', 'StrictHostKeyChecking=no', '-o', 'ForwardAgent=yes', '-o', 'ForwardX11=yes',
        '-F', '/dev/null', 'example.invalid'], { encoding: 'utf8' })
      expect(effective).toMatch(/^stricthostkeychecking true$/m)
      expect(effective).toMatch(/^forwardagent no$/m)
      expect(effective).toMatch(/^forwardx11 no$/m)
    }
    expect(launch).toHaveBeenLastCalledWith(process.execPath, ['/local/entry.js'], expect.objectContaining({
      stdio: 'inherit',
      env: expect.objectContaining({ XERXES_REMOTE_SOCKET: getSocket(), XERXES_PROJECT_DIR: '/remote/project', XERXES_TUI_RESUME: '' }),
    }))
    expect(suspend).toHaveBeenCalledOnce()
    expect(tunnel.kill).toHaveBeenCalledWith('SIGTERM')
    expect(existsSync(getSocket())).toBe(false)
    expect(remoteMachineCommand(machine)).toContain('XERXES_REMOTE_READY')
  })

  it('rejects malformed machine responses before spawning', () => {
    for (const target of ['-oProxyCommand=bad', 'server;bad', 'server\nother']) {
      expect(() => parseRemoteMachine({ ...machine, target })).toThrow('Invalid remote')
    }
    expect(() => parseRemoteMachine({ ...machine, workspacePath: 'relative' })).toThrow()
  })

  it('never exposes arbitrary setup diagnostics or malformed handshake contents', async () => {
    for (const [output, code, expected] of [
      ['private-sentinel-credential', 1, 'Remote setup failed'],
      ['Permission denied private-sentinel-credential', 255, 'SSH authentication failed'],
      ['XERXES_REMOTE_READY {private-sentinel-credential}', 0, 'invalid daemon address'],
    ] as const) {
      const setup = child()
      const launch = vi.fn(() => {
        queueMicrotask(() => { setup.stdout.emit('data', output); setup.stderr.emit('data', output); setup.emit('close', code) })
        return setup
      })
      const error = await connectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn }).catch(e => e as Error)
      expect(error).toBeInstanceOf(Error)
      expect((error as Error).message).toContain(expected)
      expect(String(error)).not.toContain('private-sentinel-credential')
      expect(launch).toHaveBeenCalledOnce()
    }
  })

  it('replaces a dropped tunnel without restarting setup or the live renderer', async () => {
    const replacement = child()
    let restored = false, tunnels = 0
    const addresses: string[] = []
    const { tunnel, local, launch } = makeStandardLaunch({
      onTunnel: (args, sock) => {
        addresses.push(tunnelAddress(args))
        writeFileSync(sock, '')
        if (++tunnels === 2) {
          expect(local.kill).not.toHaveBeenCalled()
          queueMicrotask(() => local.emit('close', 0))
          return replacement
        }
        return tunnel
      },
      onLocal: () => queueMicrotask(() => tunnel.emit('close', 255)),
    })
    await connectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn, suspend: async action => { try { await action() } finally { restored = true } } })
    expect(addresses[0]).toBe(addresses[1])
    expect(launch.mock.calls.filter(c => c[0] !== 'ssh')).toHaveLength(1)
    expect(launch.mock.calls.filter(c => c[0] === 'ssh' && !c[1].includes('-M') && !c[1].includes('-O'))).toHaveLength(1)
    expect(local.kill).not.toHaveBeenCalled()
    expect(replacement.kill).toHaveBeenCalledWith('SIGTERM')
    expect(restored).toBe(true)
  })

  it('reports setup errors without suspending the local renderer', async () => {
    const suspend = vi.fn()
    const launch = () => { const proc = child(); queueMicrotask(() => proc.emit('error', new Error('missing ssh'))); return proc }
    await expect(connectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn, suspend })).rejects.toThrow('Could not start SSH')
    expect(suspend).not.toHaveBeenCalled()
  })

  it('leaves the renderer available after authentication failure and never restarts it on exit', async () => {
    const { tunnel, local, launch } = makeStandardLaunch({
      onLocal: options => {
        queueMicrotask(() => {
          tunnel.stderr.emit('data', 'Permission denied. sensitive-remote-diagnostic')
          tunnel.emit('close', 255)
          expect(local.kill).not.toHaveBeenCalled()
          const status = readFileSync(options!.env!.XERXES_REMOTE_STATUS_FILE!, 'utf8')
          expect(status).toContain('authentication failed')
          expect(status).not.toContain('sensitive-remote-diagnostic')
          local.emit('close', 0)
        })
      },
    })
    await expect(reconnectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn, suspend: action => action() })).rejects.toThrow('authentication failed')
    expect(launch).toHaveBeenCalledTimes(4)
    expect(local.kill).not.toHaveBeenCalled()
  })

  it('cancels a pending tunnel retry when the remote renderer exits', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    try {
      const { tunnel, local, launch } = makeStandardLaunch({
        onLocal: () => queueMicrotask(() => { tunnel.emit('close', 255); local.emit('close', 0) }),
      })
      await expect(connectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn, suspend: action => action() })).rejects.toThrow('reconnection failed')
      await vi.advanceTimersByTimeAsync(500)
      expect(launch).toHaveBeenCalledTimes(4)
    } finally { vi.useRealTimers() }
  })

  it('cancels before setup without starting any process', async () => {
    const controller = new AbortController(); controller.abort()
    const launch = vi.fn()
    await expect(connectRemoteMachine(machine, { signal: controller.signal, spawnProcess: launch as unknown as typeof spawn })).rejects.toThrow('cancelled')
    expect(launch).not.toHaveBeenCalled()
  })
})

it('retries transient drops and resumes the last remote session', async () => {
  let calls = 0
  const connect = vi.fn(async (_m, options) => {
    if (++calls === 1) { options?.onSessionId?.('session-123'); throw new Error('SSH tunnel closed (255). Connection reset') }
  }) as unknown as typeof connectRemoteMachine
  const wait = vi.fn(async () => {})
  const progress = vi.fn()
  await reconnectRemoteMachine(machine, { onProgress: progress }, connect, wait)
  expect(connect).toHaveBeenLastCalledWith(machine, expect.objectContaining({ resumeSessionId: 'session-123' }))
  expect(wait).toHaveBeenCalledWith(2000, undefined)
  expect(progress).toHaveBeenCalledWith(expect.stringContaining('Retry 1/3'))
})

it('bounds retries and does not retry authentication failures or cancellation', async () => {
  const connect = vi.fn(async () => { throw new Error('SSH tunnel closed (255)') })
  const wait = vi.fn(async () => {})
  await expect(reconnectRemoteMachine(machine, {}, connect, wait)).rejects.toThrow('SSH tunnel closed')
  expect(connect).toHaveBeenCalledTimes(4)
  const denied = vi.fn(async () => { throw new Error('SSH tunnel closed (255). Permission denied') })
  await expect(reconnectRemoteMachine(machine, {}, denied, wait)).rejects.toThrow('Permission denied')
  expect(denied).toHaveBeenCalledOnce()
  const controller = new AbortController()
  const cancelWait = async () => { controller.abort(); controller.signal.throwIfAborted() }
  connect.mockClear()
  await expect(reconnectRemoteMachine(machine, { signal: controller.signal }, connect, cancelWait)).rejects.toThrow()
  expect(connect).toHaveBeenCalledOnce()
})

it('does not launch a local TUI if the tunnel drops while suspending the parent renderer', async () => {
  const { tunnel, launch } = makeStandardLaunch()
  await expect(connectRemoteMachine(machine, {
    spawnProcess: launch as unknown as typeof spawn,
    suspend: async action => { tunnel.emit('close', 255); await action() },
  })).rejects.toThrow('SSH tunnel closed')
  expect(launch).toHaveBeenCalledTimes(3)
})

it('cancels remote setup promptly even if SSH ignores termination', async () => {
  const setup = child()
  setup.kill.mockImplementation(() => true)
  const controller = new AbortController()
  const work = connectRemoteMachine(machine, {
    signal: controller.signal,
    spawnProcess: (() => { queueMicrotask(() => controller.abort()); return setup }) as unknown as typeof spawn,
  }).then(() => 'success', () => 'cancelled')
  try {
    const result = await Promise.race([work, new Promise<string>(resolve => setTimeout(() => resolve('hung'), 500))])
    expect(result).toBe('cancelled')
  } finally { setup.emit('close', null); await work }
})

it.each(['open', 'cancel', 'disconnect', 'failure'] as const)('prepares before terminal suspension and cleans up after %s', async outcome => {
  const controller = new AbortController(), close = vi.fn(async () => {}), order: string[] = []
  const { tunnel, launch } = makeStandardLaunch({
    onLocal: (options, local) => {
      order.push('renderer')
      expect(options?.env?.XERXES_TUI_RESUME).toBe('prepared-id')
      expect(options?.env?.XERXES_TUI_PREPARED_SESSION_KEY).toBe('tui:prepared-key')
      queueMicrotask(() => local.emit('close', 0))
    },
  })
  const run = connectRemoteMachine(machine, {
    spawnProcess: launch as unknown as typeof spawn,
    signal: controller.signal,
    suspend: async action => { order.push('suspend'); await action() },
    prepare: async remote => {
      order.push('review')
      expect(remote.projectDir).toBe('/remote/project')
      expect(existsSync(remote.socketPath)).toBe(true)
      if (outcome === 'failure') throw new Error('Review setup failed')
      if (outcome === 'cancel') controller.abort()
      if (outcome === 'disconnect') { tunnel.emit('close', 255); expect(remote.signal.aborted).toBe(true) }
      return { sessionId: 'prepared-id', sessionKey: 'tui:prepared-key', close }
    },
  })
  if (outcome === 'open') await run
  else await expect(run).rejects.toThrow()
  expect(order).toEqual(outcome === 'open' ? ['review', 'suspend', 'renderer'] : ['review'])
  expect(close).toHaveBeenCalledTimes(outcome === 'failure' ? 0 : 1)
  expect(tunnel.kill).toHaveBeenCalled()
})

async function droppedTunnelSession(
  tunnelsWanted: number,
  drop: (tunnel: ReturnType<typeof child>, index: number) => void,
  { forwards = () => true, maxSteps = 80 }: { forwards?: (index: number) => boolean; maxSteps?: number } = {},
) {
  const realSetTimeout = globalThis.setTimeout
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  try {
    const setup = child(), local = child()
    const tunnels: ReturnType<typeof child>[] = [], statuses: string[] = []
    let statusFile = ''
    const launch = vi.fn((binary: string, args: string[], options?: { env?: NodeJS.ProcessEnv }) => {
      if (args.includes('-O')) return forwardReply()
      if (args.includes('-M')) {
        const socket = tunnelAddress(args).split(':')[0]!
        if (forwards(tunnels.length)) writeFileSync(socket, '')
        const tunnel = child()
        tunnels.push(tunnel)
        if (tunnels.length > 1) drop(tunnel, tunnels.length - 1)
        return tunnel
      }
      if (binary === 'ssh') {
        queueMicrotask(() => { setup.stdout.emit('data', READY_LINE); setup.emit('close', 0) })
        return setup
      }
      statusFile = options!.env!.XERXES_REMOTE_STATUS_FILE!
      drop(tunnels[0]!, 0)
      return local
    })
    const run = connectRemoteMachine(machine, { spawnProcess: launch as unknown as typeof spawn, suspend: action => action() })
    // Let real async FS/setup (`mkdtemp`, initial socket poll) start `local` before advancing fake timers.
    for (let wait = 0; wait < 200 && !statusFile; wait += 1) {
      await new Promise<void>(resolve => realSetTimeout(resolve, 5))
    }
    for (let step = 0; step < maxSteps && tunnels.length < tunnelsWanted; step += 1) {
      await vi.advanceTimersByTimeAsync(250)
      if (existsSync(statusFile)) {
        const status = readFileSync(statusFile, 'utf8')
        if (statuses.at(-1) !== status) statuses.push(status)
        if (status.includes('"failed"')) break
      }
    }
    const started = tunnels.length
    local.emit('close', 0)
    await vi.advanceTimersByTimeAsync(250)
    await run.catch(() => {})
    return { started, statuses }
  } finally { vi.useRealTimers() }
}

it('a tunnel that came back starts a fresh retry budget: the fourth drop of a session still reconnects', async () => {
  const { started, statuses } = await droppedTunnelSession(5, (tunnel, index) => {
    if (index < 4) setTimeout(() => tunnel.emit('close', 255), 120)
  })
  expect(statuses.join('\n')).not.toContain('"failed"')
  expect(started).toBe(5)
})

it('one outage keeps retrying while ssh fails at once, past the old three attempts', async () => {
  const { started, statuses } = await droppedTunnelSession(5, (tunnel, index) => {
    if (index === 0) setTimeout(() => tunnel.emit('close', 255), 120)
    else if (index < 4) queueMicrotask(() => tunnel.emit('close', 255))
  }, { forwards: index => index === 0 || index >= 4 })
  expect(statuses.join('\n')).not.toContain('"failed"')
  expect(started).toBe(5)
})

it('an outage that outlasts its recovery window stops reconnecting and says so', async () => {
  const { started, statuses } = await droppedTunnelSession(3, (tunnel, index) => {
    if (index === 0) setTimeout(() => tunnel.emit('close', 255), 120)
    else {
      vi.setSystemTime(Date.now() + 31_000)
      queueMicrotask(() => tunnel.emit('close', 255))
    }
  }, { forwards: index => index === 0 })
  expect(statuses.at(-1)).toContain('"failed"')
  expect(started).toBe(2)
})
