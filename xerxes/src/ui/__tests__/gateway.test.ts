// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { tmpdir } from 'node:os'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  buildScopedDaemonPaths,
  bunDaemonLaunch,
  bunDaemonEnvironment,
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
  shouldFallbackToBuildScopedDaemon
} from '../gatewayClient.js'
import { isResponseFrame, normalizeEventType } from '../gatewayTypes.js'

describe('daemonPaths', () => {
  const prevHome = process.env.XERXES_HOME
  const prevSock = process.env.XERXES_DAEMON_SOCKET

  afterEach(() => {
    if (prevHome === undefined) delete process.env.XERXES_HOME
    else process.env.XERXES_HOME = prevHome
    if (prevSock === undefined) delete process.env.XERXES_DAEMON_SOCKET
    else process.env.XERXES_DAEMON_SOCKET = prevSock
  })

  it('derives the per-user digest socket under $XERXES_HOME/daemon', () => {
    delete process.env.XERXES_DAEMON_SOCKET
    process.env.XERXES_HOME = '/tmp/xh'
    const dir = '/Users/me/proj'
    const digest = 'global-' + createHash('sha256').update('/tmp/xh', 'utf8').digest('hex').slice(0, 16)
    const { socketPath, pidPath } = daemonPaths(dir)
    expect(socketPath).toBe(`/tmp/xh/daemon/${digest}.sock`)
    expect(pidPath).toBe(`/tmp/xh/daemon/${digest}.pid`)
  })

  it('defaults $XERXES_HOME to ~/.xerxes', () => {
    delete process.env.XERXES_HOME
    delete process.env.XERXES_DAEMON_SOCKET
    const { socketPath } = daemonPaths('/x')
    expect(socketPath.startsWith(join(homedir(), '.xerxes', 'daemon'))).toBe(true)
    expect(socketPath.endsWith('.sock')).toBe(true)
  })

  it('honors XERXES_DAEMON_SOCKET override for the socket, keeps digest pid', () => {
    process.env.XERXES_HOME = '/tmp/xh'
    process.env.XERXES_DAEMON_SOCKET = '/run/custom.sock'
    const { socketPath, pidPath } = daemonPaths('/x')
    expect(socketPath).toBe('/run/custom.sock')
    expect(pidPath).toContain('/tmp/xh/daemon/')
  })

  it('produces a 16-hex-char digest', () => {
    delete process.env.XERXES_DAEMON_SOCKET
    process.env.XERXES_HOME = '/tmp/xh'
    const { socketPath } = daemonPaths('/any/where')
    const name = socketPath.split('/').pop() ?? ''
    expect(name).toMatch(/^global-[0-9a-f]{16}\.sock$/)
  })

  it('canonicalizes subdirectories to the git repository root', () => {
    const root = mkdtempSync(join(tmpdir(), 'xerxes-gateway-'))
    try {
      execFileSync('git', ['init'], { cwd: root, stdio: 'ignore' })
      const child = join(root, 'xerxes', 'src', 'ui')
      mkdirSync(child, { recursive: true })
      expect(resolveProjectDir(child)).toBe(realpathSync(root))
    } finally {
      rmSync(root, { force: true, recursive: true })
    }
  })
})

describe('Bun daemon launcher', () => {
  it('passes the expected build identity to a spawned daemon without dropping host variables', () => {
    expect(bunDaemonEnvironment('build-123', { HOME: '/home/test', XERXES_DAEMON_BUILD_ID: 'old' })).toEqual({
      HOME: '/home/test',
      XERXES_DAEMON_BUILD_ID: 'build-123'
    })
  })

  it('honors configured Bun binary and entry paths while preserving v35 daemon arguments', () => {
    const root = mkdtempSync(join(tmpdir(), 'xerxes-bun-launch-'))
    try {
      const entryPath = join(root, 'runtime', 'cli.ts')
      mkdirSync(join(root, 'runtime'), { recursive: true })
      writeFileSync(entryPath, 'console.log("daemon")\n')

      const launch = bunDaemonLaunch('/work/project', '/run/xerxes.sock', '/run/xerxes.pid', {
        XERXES_TUI_BUN: '/opt/bun/bin/bun',
        XERXES_TUI_BUN_DAEMON: entryPath
      })

      expect(launch).toEqual({
        binary: '/opt/bun/bin/bun',
        entryPath,
        args: [
          entryPath,
          'daemon',
          '--project-dir',
          '/work/project',
          '--socket',
          '/run/xerxes.sock',
          '--pid-file',
          '/run/xerxes.pid'
        ]
      })
    } finally {
      rmSync(root, { force: true, recursive: true })
    }
  })

  it('resolves a relative configured entry from the selected project root', () => {
    const root = mkdtempSync(join(tmpdir(), 'xerxes-bun-entry-'))
    try {
      const entryPath = join(root, 'runtime', 'cli.ts')
      mkdirSync(join(root, 'runtime'), { recursive: true })
      writeFileSync(entryPath, 'console.log("daemon")\n')

      expect(resolveBunDaemonEntry(root, { XERXES_BUN_DAEMON: 'runtime/cli.ts' })).toBe(entryPath)
    } finally {
      rmSync(root, { force: true, recursive: true })
    }
  })

  it('finds the colocated TypeScript runtime without configuration', () => {
    const entryPath = resolveBunDaemonEntry('/tmp/independent-xerxes-project', {})

    expect(entryPath.endsWith(join('xerxes', 'src', 'cli.ts'))).toBe(true)
  })

  it('fails early for an explicitly configured missing entry instead of timing out a launch', () => {
    expect(() => resolveBunDaemonEntry('/work/project', { XERXES_TUI_BUN_DAEMON: 'missing/cli.ts' })).toThrow(
      'Configured Bun daemon entry does not exist'
    )
  })

  it('renders a Bun daemon startup failure for the TUI without retired Python wording', () => {
    const message = formatBunDaemonStartupFailure(
      new Error('Configured Bun daemon entry does not exist: /tmp/missing.ts')
    )

    expect(message).toBe('Bun daemon startup failed: Configured Bun daemon entry does not exist: /tmp/missing.ts')
    expect(message).not.toContain('Python')
  })

  it('retries a cold daemon at a short cadence without busy-spinning', async () => {
    vi.useFakeTimers()
    try {
      const client = new GatewayClient({ projectDir: '/fixture/gateway-project' })
      const privateClient = client as unknown as {
        ensureConnectedDaemonCurrent: (socketPath: string, pidPath: string) => Promise<boolean>
        spawnBunDaemon: (socketPath: string, pidPath: string) => void
        tryConnect: (socketPath: string) => Promise<boolean>
      }
      let attempts = 0
      let spawns = 0
      privateClient.tryConnect = async () => {
        attempts += 1
        return attempts === 3
      }
      privateClient.spawnBunDaemon = () => {
        spawns += 1
      }
      privateClient.ensureConnectedDaemonCurrent = async () => true

      const starting = client.start()
      await Promise.resolve()
      await Promise.resolve()

      expect(DAEMON_CONNECT_RETRY_MS).toBe(25)
      expect(attempts).toBe(2)
      expect(spawns).toBe(1)

      vi.advanceTimersByTime(DAEMON_CONNECT_RETRY_MS - 1)
      await Promise.resolve()
      expect(attempts).toBe(2)

      vi.advanceTimersByTime(1)
      await Promise.resolve()
      await starting
      expect(attempts).toBe(3)
    } finally {
      vi.useRealTimers()
    }
  })

  it('shares one cold-daemon startup across concurrent callers', async () => {
    const client = new GatewayClient({ projectDir: '/fixture/gateway-project' })
    const privateClient = client as unknown as {
      ensureConnectedDaemonCurrent: (socketPath: string, pidPath: string) => Promise<boolean>
      spawnBunDaemon: (socketPath: string, pidPath: string) => void
      tryConnect: (socketPath: string) => Promise<boolean>
    }
    let attempts = 0
    const spawn = vi.fn()
    // The first probe is the expected cold miss; the first post-spawn probe
    // succeeds, so this test isolates concurrent start de-duplication without
    // relying on wall-clock sleeps.
    privateClient.tryConnect = async () => ++attempts >= 2
    privateClient.ensureConnectedDaemonCurrent = async () => true
    privateClient.spawnBunDaemon = spawn

    const first = client.start()
    const second = client.start()
    expect(second).toBe(first)
    await Promise.all([first, second])

    expect(spawn).toHaveBeenCalledTimes(1)
    expect(attempts).toBe(2)
  })

  it('replaces a verified stale local daemon before reporting gateway.ready', async () => {
    const client = new GatewayClient({
      expectedDaemonBuildId: 'expected-build',
      projectDir: '/fixture/gateway-project'
    })
    const privateClient = client as unknown as {
      ensureConnectedDaemonCurrent: (socketPath: string, pidPath: string) => Promise<boolean>
      spawnBunDaemon: (socketPath: string, pidPath: string) => void
      tryConnect: (socketPath: string) => Promise<boolean>
    }
    let checks = 0
    let spawns = 0
    privateClient.tryConnect = async () => true
    privateClient.ensureConnectedDaemonCurrent = async () => ++checks > 1
    privateClient.spawnBunDaemon = () => {
      spawns += 1
    }

    const ready = vi.fn()
    client.on('gateway.ready', ready)
    await client.start()

    expect(checks).toBe(2)
    expect(spawns).toBe(1)
    expect(ready).toHaveBeenCalledWith(
      expect.objectContaining({ payload: expect.objectContaining({ spawned: true }) })
    )
  })
})

describe('source daemon build compatibility', () => {
  const launch = {
    binary: 'bun',
    entryPath: '/checkout/src/cli.ts',
    args: [
      '/checkout/src/cli.ts',
      'daemon',
      '--project-dir',
      '/work/project',
      '--socket',
      '/run/xerxes.sock',
      '--pid-file',
      '/run/xerxes.pid'
    ]
  } as const

  it('matches only daemons belonging to the same Xerxes install on the same control channel', () => {
    expect(
      daemonCommandMatches(
        'bun /checkout/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(true)
    // Sibling entry points (dist/cli.js, bin/xerxes.js) in the same install root match.
    expect(
      daemonCommandMatches(
        '/opt/homebrew/bin/bun /checkout/dist/cli.js daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(true)
    expect(
      daemonCommandMatches(
        'bun /checkout/bin/xerxes.js daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(true)
    // Shared global per-user daemon started from another workspace (including spaces in path).
    expect(
      daemonCommandMatches(
        'bun /checkout/src/cli.ts daemon --project-dir /work/Another Repo --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(true)
    // Different install roots, unrelated executables, and suffix mismatches remain fail-closed.
    expect(
      daemonCommandMatches(
        'bun /other/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(false)
    expect(
      daemonCommandMatches(
        'bun /other/dist/cli.js daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(false)
    expect(
      daemonCommandMatches(
        'grep /checkout/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid',
        launch
      )
    ).toBe(false)
    expect(
      daemonCommandMatches(
        'bun /checkout/src/cli.ts daemon --project-dir /work/project --socket /run/xerxes.sock --pid-file /run/xerxes.pid.extra',
        launch
      )
    ).toBe(false)
  })

  it('distinguishes Desktop-bundled daemons with spaces from source checkouts while matching their own install', () => {
    const desktopCommand =
      '/Applications/Xerxes Agents.app/Contents/Resources/bun /Applications/Xerxes Agents.app/Contents/Resources/runtime/cli.js daemon --project-dir /Users/erfan/Documents/Projects/Xerxes-Agents --socket /Users/erfan/.xerxes/daemon/global-2cdb10cdaa6c2c03.sock --pid-file /Users/erfan/.xerxes/daemon/global-2cdb10cdaa6c2c03.pid'
    const repoLaunch = {
      binary: 'bun',
      entryPath: '/Users/erfan/Documents/Projects/Xerxes-Agents/xerxes/src/cli.ts',
      args: [
        '/Users/erfan/Documents/Projects/Xerxes-Agents/xerxes/src/cli.ts',
        'daemon',
        '--project-dir',
        '/Users/erfan/Documents/Projects/Xerxes-Agents',
        '--socket',
        '/Users/erfan/.xerxes/daemon/global-2cdb10cdaa6c2c03.sock',
        '--pid-file',
        '/Users/erfan/.xerxes/daemon/global-2cdb10cdaa6c2c03.pid'
      ]
    } as const
    const desktopLaunch = {
      binary: '/Applications/Xerxes Agents.app/Contents/Resources/bun',
      entryPath: '/Applications/Xerxes Agents.app/Contents/Resources/runtime/cli.js',
      args: [
        '/Applications/Xerxes Agents.app/Contents/Resources/runtime/cli.js',
        'daemon',
        '--project-dir',
        '/Users/erfan/Documents/Projects/Other',
        '--socket',
        '/Users/erfan/.xerxes/daemon/global-2cdb10cdaa6c2c03.sock',
        '--pid-file',
        '/Users/erfan/.xerxes/daemon/global-2cdb10cdaa6c2c03.pid'
      ]
    } as const

    // Source checkout MUST NOT stop a daemon started by the separate Desktop app install.
    expect(daemonCommandMatches(desktopCommand, repoLaunch, 'darwin')).toBe(false)
    expect(parseDaemonCommandEntry(desktopCommand, repoLaunch, 'darwin')).toBe(
      '/Applications/Xerxes Agents.app/Contents/Resources/runtime/cli.js'
    )
    // Desktop app install itself matches its own daemon despite the space in "Xerxes Agents.app".
    expect(daemonCommandMatches(desktopCommand, desktopLaunch, 'darwin')).toBe(true)
  })

  it('matches symlinks and Windows quoted sibling entries within the same install', () => {
    const root = mkdtempSync(join(tmpdir(), 'xerxes-daemon-match-'))
    try {
      const srcDir = join(root, 'pkg', 'src')
      const distDir = join(root, 'pkg', 'dist')
      mkdirSync(srcDir, { recursive: true })
      mkdirSync(distDir, { recursive: true })
      const srcEntry = join(srcDir, 'cli.ts')
      const distEntry = join(distDir, 'cli.js')
      const linkEntry = join(root, 'xerxes-bin')
      writeFileSync(srcEntry, '')
      writeFileSync(distEntry, '')
      symlinkSync(distEntry, linkEntry)

      const symlinkLaunch = {
        binary: 'bun',
        entryPath: srcEntry,
        args: [srcEntry, 'daemon', '--project-dir', root, '--socket', '/run/xerxes.sock', '--pid-file', '/run/xerxes.pid']
      } as const
      expect(
        daemonCommandMatches(
          `bun ${linkEntry} daemon --project-dir ${root} --socket /run/xerxes.sock --pid-file /run/xerxes.pid`,
          symlinkLaunch
        )
      ).toBe(true)
    } finally {
      rmSync(root, { force: true, recursive: true })
    }

    const winLaunch = {
      binary: 'bun',
      entryPath: 'C:\\Users\\John Doe\\xerxes\\src\\cli.ts',
      args: [
        'C:\\Users\\John Doe\\xerxes\\src\\cli.ts',
        'daemon',
        '--project-dir',
        'C:\\Users\\John Doe\\My Repo',
        '--socket',
        '\\\\.\\pipe\\xerxes-global-1234',
        '--pid-file',
        'C:\\Users\\John Doe\\.xerxes\\daemon\\global-1234.pid'
      ]
    } as const
    expect(
      daemonCommandMatches(
        '"C:\\Program Files\\bun\\bun.exe" "C:\\Users\\John Doe\\xerxes\\dist\\cli.js" daemon --project-dir "C:\\Users\\John Doe\\Other Repo" --socket "\\\\.\\pipe\\xerxes-global-1234" --pid-file "C:\\Users\\John Doe\\.xerxes\\daemon\\global-1234.pid"',
        winLaunch,
        'win32'
      )
    ).toBe(true)
  })

  it('restarts only a mismatched default daemon with matching RPC, pid file, and process identity', () => {
    const local = {
      activeSubagents: 0,
      activeTurns: false,
      actualBuildId: 'old',
      commandMatches: true,
      daemonPid: 123,
      daemonProtocol: 35,
      daemonRuntime: 'bun-typescript',
      expectedBuildId: 'new',
      explicitSocket: false,
      pidFilePid: 123
    } as const

    expect(daemonBuildDecision(local)).toBe('restart')
    expect(daemonBuildDecision({ ...local, actualBuildId: 'new' })).toBe('current')
    expect(daemonBuildDecision({ ...local, activeSubagents: undefined, actualBuildId: 'new' })).toBe('current')
    expect(daemonBuildDecision({ ...local, actualBuildId: 'new', daemonProtocol: 34 })).toBe('reject')
    expect(daemonBuildDecision({ ...local, explicitSocket: true })).toBe('reject')
    expect(daemonBuildDecision({ ...local, activeTurns: true })).toBe('reject')
    expect(daemonBuildDecision({ ...local, activeSubagents: 1 })).toBe('reject')
    expect(daemonBuildDecision({ ...local, activeSubagents: undefined })).toBe('reject')
    expect(daemonBuildDecision({ ...local, pidFilePid: 999 })).toBe('reject')
    expect(daemonBuildDecision({ ...local, commandMatches: false })).toBe('reject')
  })

  it('derives deterministic build-scoped fallback socket and pid paths on POSIX and Windows', () => {
    const prevHome = process.env.XERXES_HOME
    try {
      process.env.XERXES_HOME = '/tmp/xh-fallback'
      const globalDigest = 'global-' + createHash('sha256').update('/tmp/xh-fallback', 'utf8').digest('hex').slice(0, 16)
      expect(buildScopedDaemonPaths('058142acb7131513', 'darwin')).toEqual({
        socketPath: `/tmp/xh-fallback/daemon/${globalDigest}-058142ac.sock`,
        pidPath: `/tmp/xh-fallback/daemon/${globalDigest}-058142ac.pid`
      })
      expect(buildScopedDaemonPaths('058142acb7131513', 'win32')).toEqual({
        socketPath: `\\\\.\\pipe\\xerxes-${globalDigest}-058142ac`,
        pidPath: `/tmp/xh-fallback/daemon/${globalDigest}-058142ac.pid`
      })
    } finally {
      if (prevHome === undefined) delete process.env.XERXES_HOME
      else process.env.XERXES_HOME = prevHome
    }
  })

  it('falls back to a build-scoped socket only for cross-install/unowned v35 Bun daemons on the default socket', () => {
    const base = {
      activeSubagents: 0,
      activeTurns: false,
      actualBuildId: '82de1171440590ad',
      commandMatches: false,
      daemonPid: 27046,
      daemonProtocol: 35,
      daemonRuntime: 'bun-typescript',
      expectedBuildId: '058142acb7131513',
      explicitSocket: false,
      pidFilePid: 27046
    } as const

    // Different install owning default global socket (idle or busy) falls back cleanly.
    expect(shouldFallbackToBuildScopedDaemon(base)).toBe(true)
    expect(shouldFallbackToBuildScopedDaemon({ ...base, activeTurns: true, activeSubagents: 2 })).toBe(true)
    expect(shouldFallbackToBuildScopedDaemon({ ...base, pidFilePid: 99999 })).toBe(true)

    // Explicit socket overrides, matching builds, incompatible protocols, and busy same-install daemons NEVER fall back.
    expect(shouldFallbackToBuildScopedDaemon({ ...base, explicitSocket: true })).toBe(false)
    expect(shouldFallbackToBuildScopedDaemon({ ...base, actualBuildId: base.expectedBuildId })).toBe(false)
    expect(shouldFallbackToBuildScopedDaemon({ ...base, daemonProtocol: 34 })).toBe(false)
    expect(shouldFallbackToBuildScopedDaemon({ ...base, daemonRuntime: 'other' })).toBe(false)
    expect(shouldFallbackToBuildScopedDaemon({ ...base, commandMatches: true, activeTurns: true })).toBe(false)
  })

  it('falls back to a build-scoped socket when another install owns the global socket without stopping it', async () => {
    const prevHome = process.env.XERXES_HOME
    const prevSock = process.env.XERXES_DAEMON_SOCKET
    const home = mkdtempSync(join(tmpdir(), 'xerxes-fallback-home-'))
    try {
      process.env.XERXES_HOME = home
      delete process.env.XERXES_DAEMON_SOCKET
      const expectedBuildId = '058142acb7131513'
      const globalPaths = daemonPaths('/fixture/gateway-project')
      const scopedPaths = buildScopedDaemonPaths(expectedBuildId)

      const client = new GatewayClient({
        expectedDaemonBuildId: expectedBuildId,
        projectDir: '/fixture/gateway-project'
      })
      const priv = client as unknown as {
        detachSocketSilently: () => Promise<void>
        probeDaemonIdentity: () => Promise<Record<string, unknown>>
        rawRequest: (method: string) => Promise<Record<string, unknown>>
        spawnBunDaemon: (socketPath: string, pidPath: string) => void
        tryConnect: (socketPath: string) => Promise<boolean>
      }

      let connectedPath = ''
      const spawnedTargets: Array<{ socketPath: string; pidPath: string }> = []
      const rpcMethods: string[] = []
      let scopedSpawned = false

      priv.tryConnect = async socketPath => {
        if (socketPath === globalPaths.socketPath) {
          connectedPath = socketPath
          return true
        }
        if (socketPath === scopedPaths.socketPath && scopedSpawned) {
          connectedPath = socketPath
          return true
        }
        return false
      }
      priv.detachSocketSilently = async () => {
        connectedPath = ''
      }
      priv.probeDaemonIdentity = async () => {
        if (connectedPath === globalPaths.socketPath) {
          return {
            active_subagents: 0,
            daemon_build_id: '82de1171440590ad',
            daemon_protocol: 35,
            pid: 27046,
            runtime: 'bun-typescript'
          }
        }
        return {
          active_subagents: 0,
          daemon_build_id: expectedBuildId,
          daemon_protocol: 35,
          pid: 55555,
          runtime: 'bun-typescript'
        }
      }
      priv.rawRequest = async method => {
        rpcMethods.push(method)
        return { sessions: [] }
      }
      priv.spawnBunDaemon = (socketPath, pidPath) => {
        spawnedTargets.push({ socketPath, pidPath })
        scopedSpawned = true
      }

      const ready = vi.fn()
      client.on('gateway.ready', ready)
      await client.start()

      // Left the other install's daemon untouched (no restart RPC) and spawned on the build-scoped socket.
      expect(rpcMethods).not.toContain('runtime.restart_if_idle')
      expect(spawnedTargets).toEqual([scopedPaths])
      expect(ready).toHaveBeenCalledWith(
        expect.objectContaining({
          payload: expect.objectContaining({ socketPath: scopedPaths.socketPath, spawned: true })
        })
      )
    } finally {
      if (prevHome === undefined) delete process.env.XERXES_HOME
      else process.env.XERXES_HOME = prevHome
      if (prevSock === undefined) delete process.env.XERXES_DAEMON_SOCKET
      else process.env.XERXES_DAEMON_SOCKET = prevSock
      rmSync(home, { force: true, recursive: true })
    }
  })

  it('reuses an already-running build-scoped daemon when another install owns the global socket', async () => {
    const prevHome = process.env.XERXES_HOME
    const prevSock = process.env.XERXES_DAEMON_SOCKET
    const home = mkdtempSync(join(tmpdir(), 'xerxes-fallback-reuse-'))
    try {
      process.env.XERXES_HOME = home
      delete process.env.XERXES_DAEMON_SOCKET
      const expectedBuildId = '058142acb7131513'
      const globalPaths = daemonPaths('/fixture/gateway-project')
      const scopedPaths = buildScopedDaemonPaths(expectedBuildId)

      const client = new GatewayClient({
        expectedDaemonBuildId: expectedBuildId,
        projectDir: '/fixture/gateway-project'
      })
      const priv = client as unknown as {
        detachSocketSilently: () => Promise<void>
        probeDaemonIdentity: () => Promise<Record<string, unknown>>
        rawRequest: (method: string) => Promise<Record<string, unknown>>
        spawnBunDaemon: (socketPath: string, pidPath: string) => void
        tryConnect: (socketPath: string) => Promise<boolean>
      }

      let connectedPath = ''
      const spawnSpy = vi.fn()
      priv.tryConnect = async socketPath => {
        if (socketPath === globalPaths.socketPath || socketPath === scopedPaths.socketPath) {
          connectedPath = socketPath
          return true
        }
        return false
      }
      priv.detachSocketSilently = async () => {
        connectedPath = ''
      }
      priv.probeDaemonIdentity = async () =>
        connectedPath === globalPaths.socketPath
          ? {
              active_subagents: 0,
              daemon_build_id: '82de1171440590ad',
              daemon_protocol: 35,
              pid: 27046,
              runtime: 'bun-typescript'
            }
          : {
              active_subagents: 0,
              daemon_build_id: expectedBuildId,
              daemon_protocol: 35,
              pid: 55555,
              runtime: 'bun-typescript'
            }
      priv.rawRequest = async () => ({ sessions: [] })
      priv.spawnBunDaemon = spawnSpy

      const ready = vi.fn()
      client.on('gateway.ready', ready)
      await client.start()

      expect(spawnSpy).not.toHaveBeenCalled()
      expect(ready).toHaveBeenCalledWith(
        expect.objectContaining({
          payload: expect.objectContaining({ socketPath: scopedPaths.socketPath, spawned: false })
        })
      )
    } finally {
      if (prevHome === undefined) delete process.env.XERXES_HOME
      else process.env.XERXES_HOME = prevHome
      if (prevSock === undefined) delete process.env.XERXES_DAEMON_SOCKET
      else process.env.XERXES_DAEMON_SOCKET = prevSock
      rmSync(home, { force: true, recursive: true })
    }
  })

  it('still fails closed on build mismatch when XERXES_DAEMON_SOCKET is explicitly set', async () => {
    const prevHome = process.env.XERXES_HOME
    const prevSock = process.env.XERXES_DAEMON_SOCKET
    const home = mkdtempSync(join(tmpdir(), 'xerxes-explicit-sock-'))
    try {
      process.env.XERXES_HOME = home
      process.env.XERXES_DAEMON_SOCKET = join(home, 'explicit.sock')
      const client = new GatewayClient({
        expectedDaemonBuildId: '058142acb7131513',
        projectDir: '/fixture/gateway-project'
      })
      const priv = client as unknown as {
        detachSocketSilently: () => Promise<void>
        probeDaemonIdentity: () => Promise<Record<string, unknown>>
        rawRequest: (method: string) => Promise<Record<string, unknown>>
        spawnBunDaemon: (socketPath: string, pidPath: string) => void
        tryConnect: (socketPath: string) => Promise<boolean>
      }

      const spawnSpy = vi.fn()
      priv.tryConnect = async () => true
      priv.detachSocketSilently = async () => undefined
      priv.probeDaemonIdentity = async () => ({
        active_subagents: 0,
        daemon_build_id: '82de1171440590ad',
        daemon_protocol: 35,
        pid: 27046,
        runtime: 'bun-typescript'
      })
      priv.rawRequest = async () => ({ sessions: [] })
      priv.spawnBunDaemon = spawnSpy

      await expect(client.start()).rejects.toThrow('Bun daemon build mismatch (running 82de1171440590ad, expected 058142acb7131513)')
      expect(spawnSpy).not.toHaveBeenCalled()
    } finally {
      if (prevHome === undefined) delete process.env.XERXES_HOME
      else process.env.XERXES_HOME = prevHome
      if (prevSock === undefined) delete process.env.XERXES_DAEMON_SOCKET
      else process.env.XERXES_DAEMON_SOCKET = prevSock
      rmSync(home, { force: true, recursive: true })
    }
  })
})

describe('native RPC compatibility boundary', () => {
  it.each([
    ['skills.manage', 'Use /skills'],
    ['reload.mcp', 'Use /reload-mcp'],
    ['process.stop', 'Use /runs or /terminals'],
    ['session.close', 'Native sessions are persistent']
  ])('rejects %s instead of fabricating a success response', async (method, guidance) => {
    const client = new GatewayClient({ projectDir: '/fixture/gateway-project' })

    await expect(client.request(method)).rejects.toEqual(
      expect.objectContaining({
        method,
        name: NativeDaemonUnsupportedError.name,
        message: expect.stringContaining(guidance)
      })
    )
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
    expect(shellResultFromSlashResponse({ ok: false, error: 'Bang commands are not supported.' })).toEqual({
      code: 127,
      stderr: 'Bang commands are not supported.',
      stdout: ''
    })
  })

  it('keeps successful slash output in the shell-response shape', () => {
    expect(shellResultFromSlashResponse({ ok: true, output: 'done', stderr: '' })).toEqual({
      code: 0,
      stderr: '',
      stdout: 'done'
    })
  })
})
