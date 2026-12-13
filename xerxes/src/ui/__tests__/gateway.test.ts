// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  buildScopedDaemonPaths,
  bunDaemonEnvironment,
  bunDaemonLaunch,
  DAEMON_CONNECT_RETRY_MS,
  daemonBuildDecision,
  daemonCommandMatches,
  daemonPaths,
  formatBunDaemonStartupFailure,
  GatewayClient,
  NativeDaemonUnsupportedError,
  parseDaemonCommandEntry,
  resolveBunDaemonEntry,
  resolveProjectDir,
  shellResultFromSlashResponse,
  shouldFallbackToBuildScopedDaemon,
} from '../gatewayClient.js'
import { isResponseFrame, normalizeEventType } from '../gatewayTypes.js'

const PROJ = '/fixture/gateway-project'

interface StartPriv {
  detachSocketSilently: () => Promise<void>
  ensureConnectedDaemonCurrent: (socketPath: string, pidPath: string) => Promise<boolean>
  probeDaemonIdentity: () => Promise<Record<string, unknown>>
  rawRequest: (method: string) => Promise<Record<string, unknown>>
  spawnBunDaemon: (socketPath: string, pidPath: string) => void
  tryConnect: (socketPath: string) => Promise<boolean>
}

const withTempDir = <T>(prefix: string, fn: (dir: string) => T): T => {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  try { return fn(dir) } finally { rmSync(dir, { force: true, recursive: true }) }
}

async function withDaemonHome<T>(prefix: string, socketOverride: string | undefined, fn: (home: string) => Promise<T>): Promise<T> {
  const prevHome = process.env.XERXES_HOME, prevSock = process.env.XERXES_DAEMON_SOCKET
  const home = mkdtempSync(join(tmpdir(), prefix))
  try {
    process.env.XERXES_HOME = home
    if (socketOverride === undefined) delete process.env.XERXES_DAEMON_SOCKET
    else process.env.XERXES_DAEMON_SOCKET = socketOverride.replace('$HOME', home)
    return await fn(home)
  } finally {
    if (prevHome === undefined) delete process.env.XERXES_HOME; else process.env.XERXES_HOME = prevHome
    if (prevSock === undefined) delete process.env.XERXES_DAEMON_SOCKET; else process.env.XERXES_DAEMON_SOCKET = prevSock
    rmSync(home, { force: true, recursive: true })
  }
}

const makeIdentity = (buildId: string, pid: number) => ({
  active_subagents: 0, daemon_build_id: buildId, daemon_protocol: 35, pid, runtime: 'bun-typescript',
})

describe('daemonPaths', () => {
  const prevHome = process.env.XERXES_HOME, prevSock = process.env.XERXES_DAEMON_SOCKET
  afterEach(() => {
    if (prevHome === undefined) delete process.env.XERXES_HOME; else process.env.XERXES_HOME = prevHome
    if (prevSock === undefined) delete process.env.XERXES_DAEMON_SOCKET; else process.env.XERXES_DAEMON_SOCKET = prevSock
  })

  it('derives the per-user digest socket under $XERXES_HOME/daemon', () => {
    delete process.env.XERXES_DAEMON_SOCKET; process.env.XERXES_HOME = '/tmp/xh'
    const digest = 'global-' + createHash('sha256').update('/tmp/xh', 'utf8').digest('hex').slice(0, 16)
    expect(daemonPaths('/workspace/proj')).toEqual({ socketPath: `/tmp/xh/daemon/${digest}.sock`, pidPath: `/tmp/xh/daemon/${digest}.pid` })
  })

  it('defaults $XERXES_HOME to ~/.xerxes', () => {
    delete process.env.XERXES_HOME; delete process.env.XERXES_DAEMON_SOCKET
    const { socketPath } = daemonPaths('/x')
    expect(socketPath.startsWith(join(homedir(), '.xerxes', 'daemon'))).toBe(true)
    expect(socketPath.endsWith('.sock')).toBe(true)
  })

  it('honors XERXES_DAEMON_SOCKET override for the socket, keeps digest pid', () => {
    process.env.XERXES_HOME = '/tmp/xh'; process.env.XERXES_DAEMON_SOCKET = '/run/custom.sock'
    const { socketPath, pidPath } = daemonPaths('/x')
    expect(socketPath).toBe('/run/custom.sock'); expect(pidPath).toContain('/tmp/xh/daemon/')
  })

  it('produces a 16-hex-char digest', () => {
    delete process.env.XERXES_DAEMON_SOCKET; process.env.XERXES_HOME = '/tmp/xh'
    expect(daemonPaths('/any/where').socketPath.split('/').pop() ?? '').toMatch(/^global-[0-9a-f]{16}\.sock$/)
  })

  it('canonicalizes subdirectories to the git repository root', () => {
    withTempDir('xerxes-gateway-', root => {
      execFileSync('git', ['init'], { cwd: root, stdio: 'ignore' })
      const child = join(root, 'xerxes', 'src', 'ui')
      mkdirSync(child, { recursive: true })
      expect(resolveProjectDir(child)).toBe(realpathSync(root))
    })
  })
})

describe('Bun daemon launcher', () => {
  it('passes the expected build identity to a spawned daemon without dropping host variables', () => {
    expect(bunDaemonEnvironment('build-123', { HOME: '/var/tmp/test-home', XERXES_DAEMON_BUILD_ID: 'old' }))
      .toEqual({ HOME: '/var/tmp/test-home', XERXES_DAEMON_BUILD_ID: 'build-123' })
  })

  it('honors configured Bun binary and entry paths while preserving v35 daemon arguments', () => {
    withTempDir('xerxes-bun-launch-', root => {
      const entryPath = join(root, 'runtime', 'cli.ts')
      mkdirSync(join(root, 'runtime'), { recursive: true }); writeFileSync(entryPath, 'console.log("daemon")\n')
      expect(bunDaemonLaunch('/work/project', '/run/xerxes.sock', '/run/xerxes.pid', { XERXES_TUI_BUN: '/opt/bun/bin/bun', XERXES_TUI_BUN_DAEMON: entryPath }))
        .toEqual({ binary: '/opt/bun/bin/bun', entryPath, args: [entryPath, 'daemon', '--project-dir', '/work/project', '--socket', '/run/xerxes.sock', '--pid-file', '/run/xerxes.pid'] })
    })
  })

  it('resolves a relative configured entry from the selected project root', () => {
    withTempDir('xerxes-bun-entry-', root => {
      const entryPath = join(root, 'runtime', 'cli.ts')
      mkdirSync(join(root, 'runtime'), { recursive: true }); writeFileSync(entryPath, 'console.log("daemon")\n')
      expect(resolveBunDaemonEntry(root, { XERXES_BUN_DAEMON: 'runtime/cli.ts' })).toBe(entryPath)
    })
  })

  it('finds the colocated TypeScript runtime without configuration', () => {
    expect(resolveBunDaemonEntry('/tmp/independent-xerxes-project', {}).endsWith(join('xerxes', 'src', 'cli.ts'))).toBe(true)
  })

  it('fails early for an explicitly configured missing entry instead of timing out a launch', () => {
    expect(() => resolveBunDaemonEntry('/work/project', { XERXES_TUI_BUN_DAEMON: 'missing/cli.ts' })).toThrow('Configured Bun daemon entry does not exist')
  })

  it('renders a Bun daemon startup failure for the TUI without retired Python wording', () => {
    const message = formatBunDaemonStartupFailure(new Error('Configured Bun daemon entry does not exist: /tmp/missing.ts'))
    expect(message).toBe('Bun daemon startup failed: Configured Bun daemon entry does not exist: /tmp/missing.ts')
    expect(message).not.toContain('Python')
  })

  it('retries a cold daemon at a short cadence without busy-spinning', async () => {
    vi.useFakeTimers()
    try {
      const client = new GatewayClient({ projectDir: PROJ })
      const priv = client as unknown as StartPriv
      let attempts = 0, spawns = 0
      priv.tryConnect = async () => ++attempts === 3
      priv.spawnBunDaemon = () => { spawns += 1 }
      priv.ensureConnectedDaemonCurrent = async () => true

      const starting = client.start()
      await Promise.resolve(); await Promise.resolve()
      expect(DAEMON_CONNECT_RETRY_MS).toBe(25); expect(attempts).toBe(2); expect(spawns).toBe(1)

      vi.advanceTimersByTime(DAEMON_CONNECT_RETRY_MS - 1); await Promise.resolve()
      expect(attempts).toBe(2)

      vi.advanceTimersByTime(1); await Promise.resolve(); await starting
      expect(attempts).toBe(3)
    } finally { vi.useRealTimers() }
  })

  it('shares one cold-daemon startup across concurrent callers', async () => {
    const client = new GatewayClient({ projectDir: PROJ })
    const priv = client as unknown as StartPriv
    let attempts = 0
    const spawn = vi.fn()
    priv.tryConnect = async () => ++attempts >= 2
    priv.ensureConnectedDaemonCurrent = async () => true
    priv.spawnBunDaemon = spawn

    const first = client.start(), second = client.start()
    expect(second).toBe(first)
    await Promise.all([first, second])
    expect(spawn).toHaveBeenCalledTimes(1); expect(attempts).toBe(2)
  })

  it('replaces a verified stale local daemon before reporting gateway.ready', async () => {
    const client = new GatewayClient({ expectedDaemonBuildId: 'expected-build', projectDir: PROJ })
    const priv = client as unknown as StartPriv
    let checks = 0, spawns = 0
    priv.tryConnect = async () => true
    priv.ensureConnectedDaemonCurrent = async () => ++checks > 1
    priv.spawnBunDaemon = () => { spawns += 1 }

    const ready = vi.fn(); client.on('gateway.ready', ready)
    await client.start()
    expect(checks).toBe(2); expect(spawns).toBe(1)
    expect(ready).toHaveBeenCalledWith(expect.objectContaining({ payload: expect.objectContaining({ spawned: true }) }))
  })
})

describe('source daemon build compatibility', () => {
  const launch = {
    binary: 'bun', entryPath: '/checkout/src/cli.ts',
    args: ['/checkout/src/cli.ts', 'daemon', '--project-dir', '/work/project', '--socket', '/run/xerxes.sock', '--pid-file', '/run/xerxes.pid'],
  } as const

  it('matches only daemons belonging to the same Xerxes install on the same control channel', () => {
    const cases: Array<[string, boolean]> = [
      ['bun /checkout/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid', true],
      ['/opt/homebrew/bin/bun /checkout/dist/cli.js daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid', true],
      ['bun /checkout/bin/xerxes.js daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid', true],
      ['bun /checkout/src/cli.ts daemon --project-dir /work/Another Repo --socket /run/xerxes.sock --pid-file /run/xerxes.pid', true],
      ['bun /other/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid', false],
      ['bun /other/dist/cli.js daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid', false],
      ['grep /checkout/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid', false],
      ['bun /checkout/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid.extra', false],
    ]
    for (const [cmd, expected] of cases) expect(daemonCommandMatches(cmd, launch)).toBe(expected)
  })

  it('distinguishes Desktop-bundled daemons with spaces from source checkouts while matching their own install', () => {
    const sock = '/var/tmp/xerxes-home/.xerxes/daemon/global-2cdb10cdaa6c2c03.sock'
    const pid = '/var/tmp/xerxes-home/.xerxes/daemon/global-2cdb10cdaa6c2c03.pid'
    const desktopEntry = '/Applications/Xerxes Agents.app/Contents/Resources/runtime/cli.js'
    const desktopCommand = `/Applications/Xerxes Agents.app/Contents/Resources/bun ${desktopEntry} daemon --project-dir /work/Xerxes-Agents --socket ${sock} --pid-file ${pid}`
    const repoLaunch = { binary: 'bun', entryPath: '/work/Xerxes-Agents/xerxes/src/cli.ts', args: ['/work/Xerxes-Agents/xerxes/src/cli.ts', 'daemon', '--project-dir', '/work/Xerxes-Agents', '--socket', sock, '--pid-file', pid] } as const
    const desktopLaunch = { binary: '/Applications/Xerxes Agents.app/Contents/Resources/bun', entryPath: desktopEntry, args: [desktopEntry, 'daemon', '--project-dir', '/work/Other', '--socket', sock, '--pid-file', pid] } as const

    expect(daemonCommandMatches(desktopCommand, repoLaunch, 'darwin')).toBe(false)
    expect(parseDaemonCommandEntry(desktopCommand, repoLaunch, 'darwin')).toBe(desktopEntry)
    expect(daemonCommandMatches(desktopCommand, desktopLaunch, 'darwin')).toBe(true)
  })

  it('matches symlinks and Windows quoted sibling entries within the same install', () => {
    withTempDir('xerxes-daemon-match-', root => {
      const srcDir = join(root, 'pkg', 'src'), distDir = join(root, 'pkg', 'dist')
      mkdirSync(srcDir, { recursive: true }); mkdirSync(distDir, { recursive: true })
      const srcEntry = join(srcDir, 'cli.ts'), distEntry = join(distDir, 'cli.js'), linkEntry = join(root, 'xerxes-bin')
      writeFileSync(srcEntry, ''); writeFileSync(distEntry, ''); symlinkSync(distEntry, linkEntry)
      const symlinkLaunch = { binary: 'bun', entryPath: srcEntry, args: [srcEntry, 'daemon', '--project-dir', root, '--socket', '/run/xerxes.sock', '--pid-file', '/run/xerxes.pid'] } as const
      expect(daemonCommandMatches(`bun ${linkEntry} daemon --project-dir ${root} --socket /run/xerxes.sock --pid-file /run/xerxes.pid`, symlinkLaunch)).toBe(true)
    })

    const winLaunch = {
      binary: 'bun', entryPath: 'C:\\Users\\John Doe\\xerxes\\src\\cli.ts',
      args: ['C:\\Users\\John Doe\\xerxes\\src\\cli.ts', 'daemon', '--project-dir', 'C:\\Users\\John Doe\\My Repo', '--socket', '\\\\.\\pipe\\xerxes-global-1234', '--pid-file', 'C:\\Users\\John Doe\\.xerxes\\daemon\\global-1234.pid'],
    } as const
    expect(daemonCommandMatches('"C:\\Program Files\\bun\\bun.exe" "C:\\Users\\John Doe\\xerxes\\dist\\cli.js" daemon --project-dir "C:\\Users\\John Doe\\Other Repo" --socket "\\\\.\\pipe\\xerxes-global-1234" --pid-file "C:\\Users\\John Doe\\.xerxes\\daemon\\global-1234.pid"', winLaunch, 'win32')).toBe(true)
  })

  it('restarts only a mismatched default daemon with matching RPC, pid file, and process identity', () => {
    const local = { activeSubagents: 0 as number | undefined, activeTurns: false, actualBuildId: 'old', commandMatches: true, daemonPid: 123, daemonProtocol: 35, daemonRuntime: 'bun-typescript', expectedBuildId: 'new', explicitSocket: false, pidFilePid: 123 }
    expect(daemonBuildDecision(local)).toBe('restart')
    expect(daemonBuildDecision({ ...local, actualBuildId: 'new' })).toBe('current')
    expect(daemonBuildDecision({ ...local, activeSubagents: undefined, actualBuildId: 'new' })).toBe('current')
    for (const patch of [{ actualBuildId: 'new', daemonProtocol: 34 }, { explicitSocket: true }, { activeTurns: true }, { activeSubagents: 1 }, { activeSubagents: undefined }, { pidFilePid: 999 }, { commandMatches: false }]) {
      expect(daemonBuildDecision({ ...local, ...patch })).toBe('reject')
    }
  })

  it('derives deterministic build-scoped fallback socket and pid paths on POSIX and Windows', async () => {
    await withDaemonHome('xerxes-scoped-', undefined, async () => {
      process.env.XERXES_HOME = '/tmp/xh-fallback'
      const d = 'global-' + createHash('sha256').update('/tmp/xh-fallback', 'utf8').digest('hex').slice(0, 16)
      expect(buildScopedDaemonPaths('058142acb7131513', 'darwin')).toEqual({ socketPath: `/tmp/xh-fallback/daemon/${d}-058142ac.sock`, pidPath: `/tmp/xh-fallback/daemon/${d}-058142ac.pid` })
      expect(buildScopedDaemonPaths('058142acb7131513', 'win32')).toEqual({ socketPath: `\\\\.\\pipe\\xerxes-${d}-058142ac`, pidPath: `/tmp/xh-fallback/daemon/${d}-058142ac.pid` })
    })
  })

  it('falls back to a build-scoped socket only for cross-install/unowned v35 Bun daemons on the default socket', () => {
    const base = { activeSubagents: 0, activeTurns: false, actualBuildId: '82de1171440590ad', commandMatches: false, daemonPid: 27046, daemonProtocol: 35, daemonRuntime: 'bun-typescript', expectedBuildId: '058142acb7131513', explicitSocket: false, pidFilePid: 27046 }
    for (const patch of [{}, { activeTurns: true, activeSubagents: 2 }, { pidFilePid: 99999 }]) expect(shouldFallbackToBuildScopedDaemon({ ...base, ...patch })).toBe(true)
    for (const patch of [{ explicitSocket: true }, { actualBuildId: base.expectedBuildId }, { daemonProtocol: 34 }, { daemonRuntime: 'other' }, { commandMatches: true, activeTurns: true }]) expect(shouldFallbackToBuildScopedDaemon({ ...base, ...patch })).toBe(false)
  })

  it('falls back to a build-scoped socket when another install owns the global socket without stopping it', async () => {
    await withDaemonHome('xerxes-fallback-home-', undefined, async () => {
      const expectedBuildId = '058142acb7131513', globalPaths = daemonPaths(PROJ), scopedPaths = buildScopedDaemonPaths(expectedBuildId)
      const client = new GatewayClient({ expectedDaemonBuildId: expectedBuildId, projectDir: PROJ })
      const priv = client as unknown as StartPriv
      let connectedPath = '', scopedSpawned = false
      const spawnedTargets: Array<{ socketPath: string; pidPath: string }> = [], rpcMethods: string[] = []
      priv.tryConnect = async p => { if (p === globalPaths.socketPath || (p === scopedPaths.socketPath && scopedSpawned)) { connectedPath = p; return true } return false }
      priv.detachSocketSilently = async () => { connectedPath = '' }
      priv.probeDaemonIdentity = async () => connectedPath === globalPaths.socketPath ? makeIdentity('82de1171440590ad', 27046) : makeIdentity(expectedBuildId, 55555)
      priv.rawRequest = async method => { rpcMethods.push(method); return { sessions: [] } }
      priv.spawnBunDaemon = (socketPath, pidPath) => { spawnedTargets.push({ socketPath, pidPath }); scopedSpawned = true }

      const ready = vi.fn(); client.on('gateway.ready', ready)
      await client.start()
      expect(rpcMethods).not.toContain('runtime.restart_if_idle')
      expect(spawnedTargets).toEqual([scopedPaths])
      expect(ready).toHaveBeenCalledWith(expect.objectContaining({ payload: expect.objectContaining({ socketPath: scopedPaths.socketPath, spawned: true }) }))
    })
  })

  it('reuses an already-running build-scoped daemon when another install owns the global socket', async () => {
    await withDaemonHome('xerxes-fallback-reuse-', undefined, async () => {
      const expectedBuildId = '058142acb7131513', globalPaths = daemonPaths(PROJ), scopedPaths = buildScopedDaemonPaths(expectedBuildId)
      const client = new GatewayClient({ expectedDaemonBuildId: expectedBuildId, projectDir: PROJ })
      const priv = client as unknown as StartPriv
      let connectedPath = ''
      const spawnSpy = vi.fn()
      priv.tryConnect = async p => { if (p === globalPaths.socketPath || p === scopedPaths.socketPath) { connectedPath = p; return true } return false }
      priv.detachSocketSilently = async () => { connectedPath = '' }
      priv.probeDaemonIdentity = async () => connectedPath === globalPaths.socketPath ? makeIdentity('82de1171440590ad', 27046) : makeIdentity(expectedBuildId, 55555)
      priv.rawRequest = async () => ({ sessions: [] })
      priv.spawnBunDaemon = spawnSpy

      const ready = vi.fn(); client.on('gateway.ready', ready)
      await client.start()
      expect(spawnSpy).not.toHaveBeenCalled()
      expect(ready).toHaveBeenCalledWith(expect.objectContaining({ payload: expect.objectContaining({ socketPath: scopedPaths.socketPath, spawned: false }) }))
    })
  })

  it('still fails closed on build mismatch when XERXES_DAEMON_SOCKET is explicitly set', async () => {
    await withDaemonHome('xerxes-explicit-sock-', '$HOME/explicit.sock', async () => {
      const client = new GatewayClient({ expectedDaemonBuildId: '058142acb7131513', projectDir: PROJ })
      const priv = client as unknown as StartPriv
      const spawnSpy = vi.fn()
      priv.tryConnect = async () => true
      priv.detachSocketSilently = async () => undefined
      priv.probeDaemonIdentity = async () => makeIdentity('82de1171440590ad', 27046)
      priv.rawRequest = async () => ({ sessions: [] })
      priv.spawnBunDaemon = spawnSpy

      await expect(client.start()).rejects.toThrow('Bun daemon build mismatch (running 82de1171440590ad, expected 058142acb7131513)')
      expect(spawnSpy).not.toHaveBeenCalled()
    })
  })
})

describe('native RPC compatibility boundary', () => {
  it.each([
    ['skills.manage', 'Use /skills'],
    ['reload.mcp', 'Use /reload-mcp'],
    ['process.stop', 'Use /runs or /terminals'],
    ['session.close', 'Native sessions are persistent'],
  ])('rejects %s instead of fabricating a success response', async (method, guidance) => {
    const client = new GatewayClient({ projectDir: PROJ })
    await expect(client.request(method)).rejects.toEqual(expect.objectContaining({ method, name: NativeDaemonUnsupportedError.name, message: expect.stringContaining(guidance) }))
  })
})

describe('normalizeEventType', () => {
  it('folds PascalCase (bridge) names to snake_case (socket)', () => {
    expect(normalizeEventType('TextPart')).toBe('text_part')
    expect(normalizeEventType('QuestionRequest')).toBe('question_request')
    expect(normalizeEventType('MCPLoadingBegin')).toBe('mcp_loading_begin')
    expect(normalizeEventType('SubagentEvent')).toBe('subagent_event')
  })

  it('passes snake_case through unchanged', () => {
    expect(normalizeEventType('text_part')).toBe('text_part')
    expect(normalizeEventType('init_done')).toBe('init_done')
  })

  it('leaves unknown names untouched', () => {
    expect(normalizeEventType('something_new')).toBe('something_new')
  })
})

describe('isResponseFrame', () => {
  it('treats id-bearing frames as responses', () => {
    expect(isResponseFrame({ id: 1, result: {} })).toBe(true)
    expect(isResponseFrame({ id: 0, result: {} })).toBe(true)
  })

  it('treats id-less event frames as not-responses', () => {
    expect(isResponseFrame({ method: 'event', params: {} })).toBe(false)
    expect(isResponseFrame({})).toBe(false)
  })
})

describe('shellResultFromSlashResponse', () => {
  it('preserves native stdout, stderr and nonzero exit codes', () => {
    expect(shellResultFromSlashResponse({ ok: true, code: 0, stdout: 'src\nREADME.md\n', stderr: '' })).toEqual({ code: 0, stdout: 'src\nREADME.md\n', stderr: '' })
    expect(shellResultFromSlashResponse({ ok: false, code: 2, stdout: 'partial\n', stderr: 'failed\n' })).toEqual({ code: 2, stdout: 'partial\n', stderr: 'failed\n' })
  })

  it('does not turn an unsupported Bun bang command into a false code-0 success', () => {
    expect(shellResultFromSlashResponse({ ok: false, error: 'Bang commands are not supported.' })).toEqual({ code: 127, stderr: 'Bang commands are not supported.', stdout: '' })
  })

  it('keeps successful slash output in the shell-response shape', () => {
    expect(shellResultFromSlashResponse({ ok: true, output: 'done', stderr: '' })).toEqual({ code: 0, stderr: '', stdout: 'done' })
  })
})
