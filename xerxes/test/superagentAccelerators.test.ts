// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { mkdtemp, mkdir, realpath, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  createAcceleratorProbeHost,
  parseNvidiaSmiCsv,
  parseRocmSmiJson,
  parseVmStatUsedBytes,
  type AcceleratorCommandRunner,
  type AcceleratorProbeResult,
} from '../src/daemon/superagentAccelerators.js'
import { createConfiguredGitHubHostFromEnv } from '../src/daemon/superagentGitHub.js'
import { observeWorkspace } from '../src/daemon/superagentObservation.js'
import { WorkspaceObservations } from '../src/hub/supervisor/abilities/observations.js'
import { REDACTED } from '../src/security/redact.js'

const roots: string[] = []
afterEach(async () => {
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true })
})

async function makeTempWorkspace(prefix = 'xerxes-senses-'): Promise<string> {
  const root = await realpath(await mkdtemp(join(tmpdir(), prefix)))
  roots.push(root)
  return root
}

function gitSync(cwd: string, args: readonly string[]): void {
  const res = Bun.spawnSync(['git', ...args], {
    cwd,
    env: {
      PATH: '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin',
      GIT_AUTHOR_NAME: 'Xerxes Test',
      GIT_AUTHOR_EMAIL: 'test@example.invalid',
      GIT_COMMITTER_NAME: 'Xerxes Test',
      GIT_COMMITTER_EMAIL: 'test@example.invalid',
    },
    stdout: 'pipe',
    stderr: 'pipe',
  })
  if (res.exitCode !== 0) {
    throw new Error(`git ${args.join(' ')} failed: ${res.stderr.toString()}`)
  }
}

test('NVIDIA probe parses structured CSV, scrubs child env and ignores malformed rows', async () => {
  const calls: { argv: readonly string[]; env: Readonly<Record<string, string>> }[] = []
  const run: AcceleratorCommandRunner = async (argv, { env }) => {
    calls.push({ argv, env })
    if (argv[0] === 'nvidia-smi') {
      return {
        exitCode: 0,
        stdout: [
          '0, NVIDIA H100 80GB HBM3, 12450, 81559, 67, 54',
          '1, NVIDIA L40S, [N/A], 46068, [Not Supported], 41',
          'malformed-line-without-commas',
          'notanumber, Fake GPU, 1, 2, 3, 4',
        ].join('\n'),
      }
    }
    return { exitCode: 127, stdout: '' }
  }

  const probe = createAcceleratorProbeHost({
    run,
    platform: 'linux',
    env: { SECRET_TOKEN: 'must-not-leak-to-child' },
    listDir: async () => [],
  })

  const result = await probe()
  expect(result.available).toBe(true)
  expect(result.host_platform).toBe('linux')
  expect(result.probed).toEqual(['nvidia-smi', 'rocm-smi', 'google-tpu'])
  expect(result.accelerators).toEqual([
    {
      vendor: 'nvidia',
      kind: 'gpu',
      index: 0,
      name: 'NVIDIA H100 80GB HBM3',
      memory_used_mib: 12450,
      memory_total_mib: 81559,
      utilization_percent: 67,
      temperature_c: 54,
    },
    {
      vendor: 'nvidia',
      kind: 'gpu',
      index: 1,
      name: 'NVIDIA L40S',
      memory_total_mib: 46068,
      temperature_c: 41,
    },
  ])
  expect(calls[0]?.argv).toEqual([
    'nvidia-smi',
    '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu',
    '--format=csv,noheader,nounits',
  ])
  expect(calls[0]?.env.SECRET_TOKEN).toBeUndefined()
  expect(calls[0]?.env.PATH).toContain('/usr/bin:/bin')
  expect(calls[0]?.env.PATH).toContain('/usr/sbin')
  expect(calls[0]?.env.PATH).toContain('/sbin')
  expect(parseNvidiaSmiCsv('')).toEqual([])
})

test('AMD ROCm probe parses rocm-smi JSON safely and skips system/empty entries', async () => {
  const run: AcceleratorCommandRunner = async argv => {
    if (argv[0] === 'rocm-smi') {
      return {
        exitCode: 0,
        stdout: JSON.stringify({
          system: { Driver: '6.2.0' },
          card0: {
            'Card series': 'AMD Instinct MI300X',
            'VRAM Total Memory (B)': String(192 * 1024 * 1024 * 1024),
            'VRAM Total Used Memory (B)': String(8 * 1024 * 1024 * 1024),
            'GPU use (%)': '35',
            'Temperature (Sensor edge) (C)': '48.6',
          },
          card1: {},
        }),
      }
    }
    throw new Error('ENOENT')
  }

  const probe = createAcceleratorProbeHost({ run, platform: 'linux', env: {}, listDir: async () => [] })
  const result = await probe()
  expect(result.available).toBe(true)
  expect(result.accelerators).toEqual([
    {
      vendor: 'amd',
      kind: 'gpu',
      index: 0,
      name: 'AMD Instinct MI300X',
      memory_used_mib: 8192,
      memory_total_mib: 196608,
      utilization_percent: 35,
      temperature_c: 49,
    },
  ])
  expect(parseRocmSmiJson('not-json')).toEqual([])
  expect(parseRocmSmiJson('[]')).toEqual([])
})

test('Apple Silicon probe reports unified memory on darwin and refuses to fabricate on Intel Macs', async () => {
  const appleRun: AcceleratorCommandRunner = async argv => {
    if (argv[0] === 'sysctl' && argv[2] === 'machdep.cpu.brand_string') {
      return { exitCode: 0, stdout: 'Apple M3 Max\n' }
    }
    if (argv[0] === 'sysctl' && argv[2] === 'hw.memsize') {
      return { exitCode: 0, stdout: String(64 * 1024 * 1024 * 1024) }
    }
    if (argv[0] === 'vm_stat') {
      return {
        exitCode: 0,
        stdout: [
          'Mach Virtual Memory Statistics: (page size of 16384 bytes)',
          'Pages free:                               100000.',
          'Pages active:                             655360.',
          'Pages wired down:                         262144.',
          'Pages occupied by compressor:             131072.',
        ].join('\n'),
      }
    }
    return { exitCode: 127, stdout: '' }
  }

  const appleProbe = createAcceleratorProbeHost({ run: appleRun, platform: 'darwin', env: {} })
  const appleResult = await appleProbe()
  expect(appleResult.available).toBe(true)
  expect(appleResult.host_platform).toBe('darwin')
  expect(appleResult.probed).toContain('apple-silicon')
  expect(appleResult.accelerators).toEqual([
    {
      vendor: 'apple',
      kind: 'gpu',
      index: 0,
      name: 'Apple M3 Max',
      unified_memory: true,
      memory_used_mib: 16384,
      memory_total_mib: 65536,
    },
  ])
  expect(parseVmStatUsedBytes('invalid output')).toBeUndefined()

  const intelRun: AcceleratorCommandRunner = async argv => {
    if (argv[0] === 'sysctl' && argv[2] === 'machdep.cpu.brand_string') {
      return { exitCode: 0, stdout: 'Intel(R) Core(TM) i9-9880H CPU @ 2.30GHz\n' }
    }
    return { exitCode: 127, stdout: '' }
  }
  const intelResult = await createAcceleratorProbeHost({ run: intelRun, platform: 'darwin', env: {} })()
  expect(intelResult.available).toBe(false)
  expect(intelResult.accelerators).toEqual([])

  // Live local host verification on macOS Apple Silicon (verifies /usr/sbin/sysctl is reachable in scrubbed PATH)
  if (process.platform === 'darwin' && process.arch === 'arm64') {
    const liveResult = (await createAcceleratorProbeHost()()) as AcceleratorProbeResult
    expect(liveResult.available).toBe(true)
    expect(liveResult.host_platform).toBe('darwin')
    const apple = liveResult.accelerators.find(device => device.vendor === 'apple')
    expect(apple).toBeDefined()
    expect(apple?.unified_memory).toBe(true)
    expect(apple?.memory_total_mib).toBeGreaterThan(0)
  }
})

test('Google TPU detection uses local /dev/accel* and explicit env metadata without cloud metadata calls', async () => {
  const commandsRun: string[] = []
  const run: AcceleratorCommandRunner = async argv => {
    commandsRun.push(argv[0] ?? '')
    return { exitCode: 127, stdout: '' }
  }

  const deviceProbe = createAcceleratorProbeHost({
    run,
    platform: 'linux',
    env: { TPU_NAME: 'v5e-pod-worker', CLOUD_TPU_TASK_ID: '0', TPU_ACCELERATOR_TYPE: 'v5litepod-4' },
    listDir: async path => (path === '/dev' ? ['null', 'accel1', 'accel0', 'random'] : []),
    readFile: async path => (path.includes('accel0') ? '0x0063\n' : undefined),
  })
  const deviceResult = await deviceProbe()
  expect(deviceResult.available).toBe(true)
  expect(deviceResult.accelerators).toEqual([
    {
      vendor: 'google',
      kind: 'tpu',
      index: 0,
      name: 'Google TPU (v5litepod-4)',
      device_path: '/dev/accel0',
      tpu_name: 'v5e-pod-worker',
      tpu_task_id: '0',
    },
    {
      vendor: 'google',
      kind: 'tpu',
      index: 1,
      name: 'Google TPU (v5litepod-4)',
      device_path: '/dev/accel1',
      tpu_name: 'v5e-pod-worker',
      tpu_task_id: '0',
    },
  ])
  expect(commandsRun).not.toContain('curl')

  const envOnlyProbe = createAcceleratorProbeHost({
    run,
    platform: 'linux',
    env: { CLOUD_TPU_TASK_ID: '3' },
    listDir: async () => [],
  })
  expect(await envOnlyProbe()).toMatchObject({
    available: true,
    accelerators: [{ vendor: 'google', kind: 'tpu', index: 0, name: 'Google Cloud TPU', tpu_task_id: '3' }],
  })
})

test('unavailable fallback returns truthful empty result and integrates cleanly with machine.health', async () => {
  const probe = createAcceleratorProbeHost({
    run: async () => { throw new Error('ENOENT') },
    platform: 'linux',
    env: {},
    listDir: async () => [],
  })
  const result = await probe()
  expect(result).toEqual({
    available: false,
    accelerators: [],
    host_platform: 'linux',
    probed: ['nvidia-smi', 'rocm-smi', 'google-tpu'],
    note: 'No supported GPU or TPU accelerators detected',
  })

  const root = await makeTempWorkspace()
  const health = await observeWorkspace(root, { ability: 'machine.health' }, { accelerators: probe })
  expect(health.accelerators).toEqual(result)
})

test('accelerator probe enforces abort signals and bounded timeout cleanly', async () => {
  let called = 0
  const preAborted = new AbortController()
  preAborted.abort()
  const probe = createAcceleratorProbeHost({
    run: async () => { called += 1; return { exitCode: 0, stdout: '' } },
    platform: 'linux',
    env: {},
    listDir: async () => [],
  })
  await expect(probe(preAborted.signal)).rejects.toThrow()
  expect(called).toBe(0)

  // Mid-flight caller abort rejects promptly
  const midController = new AbortController()
  const midProbe = createAcceleratorProbeHost({
    run: async (_argv, { signal }) => new Promise((_resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason ?? new Error('aborted')), { once: true })
    }),
    platform: 'linux',
    env: {},
    listDir: async () => [],
    timeoutMs: 2000,
  })
  const midWork = midProbe(midController.signal)
  midController.abort()
  await expect(midWork).rejects.toThrow()

  // Internal deadline timeout returns truthful note without hanging
  const timeoutProbe = createAcceleratorProbeHost({
    run: async (_argv, { signal }) => new Promise((_resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason ?? new Error('timeout')), { once: true })
    }),
    platform: 'linux',
    env: {},
    listDir: async () => [],
    timeoutMs: 25,
  })
  const timedOut = await timeoutProbe()
  expect(timedOut.available).toBe(false)
  expect(timedOut.accelerators).toEqual([])
  expect(timedOut.note).toContain('timed out')
})

test('createConfiguredGitHubHostFromEnv fails closed unless XERXES_SUPERAGENT_GITHUB_REPO is explicitly valid', async () => {
  // Unset or only ambient GitHub/gh env vars must NEVER activate
  expect(createConfiguredGitHubHostFromEnv({})).toBeUndefined()
  expect(createConfiguredGitHubHostFromEnv({
    GITHUB_TOKEN: 'ghp_ambient_secret',
    GH_TOKEN: 'gho_ambient_secret',
    GH_REPO: 'acme/ambient',
  })).toBeUndefined()

  // Malformed repo or token fails closed
  for (const badRepo of ['', '   ', '../private', 'acme/..', 'https://github.com/acme/repo', 'onlyowner']) {
    expect(createConfiguredGitHubHostFromEnv({ XERXES_SUPERAGENT_GITHUB_REPO: badRepo })).toBeUndefined()
  }
  expect(createConfiguredGitHubHostFromEnv({
    XERXES_SUPERAGENT_GITHUB_REPO: 'acme/project',
    XERXES_SUPERAGENT_GITHUB_TOKEN: 'bad\ntoken',
  })).toBeUndefined()

  // Explicit opt-in without token works and sends no Authorization header
  const seenHeaders: Headers[] = []
  const dnsLookup = async () => ['93.184.216.34']
  const publicHost = createConfiguredGitHubHostFromEnv(
    { XERXES_SUPERAGENT_GITHUB_REPO: 'acme/project', GITHUB_TOKEN: 'ambient-ignored' },
    {
      dnsLookup,
      fetcher: async (_url, init) => {
        seenHeaders.push(new Headers(init.headers))
        return Response.json([])
      },
    },
  )
  expect(publicHost).toBeDefined()
  await publicHost!('issues')
  expect(seenHeaders[0]?.get('authorization')).toBeNull()

  // Explicit opt-in with XERXES_SUPERAGENT_GITHUB_TOKEN uses only that token and redacts it
  const authedHost = createConfiguredGitHubHostFromEnv(
    {
      XERXES_SUPERAGENT_GITHUB_REPO: 'acme/project',
      XERXES_SUPERAGENT_GITHUB_TOKEN: 'explicit-token-123',
      GITHUB_TOKEN: 'ambient-ignored',
    },
    {
      dnsLookup,
      fetcher: async (_url, init) => {
        seenHeaders.push(new Headers(init.headers))
        return Response.json([{ number: 1, title: 'leak explicit-token-123', state: 'open', body: null }])
      },
    },
  )
  expect(authedHost).toBeDefined()
  const authedResult = await authedHost!('issues')
  expect(seenHeaders[1]?.get('authorization')).toBe('Bearer explicit-token-123')
  expect(JSON.stringify(authedResult)).toContain(REDACTED)
  expect(JSON.stringify(authedResult)).not.toContain('explicit-token-123')
})

test('WorkspaceObservations.diff supports working/staged/head scopes and excludes secret paths', async () => {
  const root = await makeTempWorkspace()
  await writeFile(join(root, 'app.ts'), 'export const v = 1\n')
  await writeFile(join(root, '.env'), 'API_KEY=initial\n')
  await writeFile(join(root, 'credentials.json'), '{"secret":"initial"}\n')
  await mkdir(join(root, '.ssh'))
  await writeFile(join(root, '.ssh', 'id_rsa'), 'PRIVATE-KEY-1\n')
  gitSync(root, ['init', '-q', '--template='])
  gitSync(root, ['add', '.'])
  gitSync(root, ['commit', '-q', '-m', 'initial'])

  await writeFile(join(root, 'app.ts'), 'export const v = 2\n')
  await writeFile(join(root, '.env'), 'API_KEY=STAGED-SECRET\n')
  await writeFile(join(root, 'credentials.json'), '{"secret":"STAGED-CRED"}\n')
  gitSync(root, ['add', 'app.ts', '.env', 'credentials.json'])
  await writeFile(join(root, 'app.ts'), 'export const v = 3\n')
  await writeFile(join(root, '.env'), 'API_KEY=WORKING-SECRET\n')
  await writeFile(join(root, '.ssh', 'id_rsa'), 'PRIVATE-KEY-WORKING\n')

  const observer = new WorkspaceObservations(root)
  const working = await observer.diff('working')
  expect(working.scope).toBe('working')
  expect(working.untrusted).toBe(true)
  expect(working.stat).toContain('app.ts')
  expect(working.patch).toContain('-export const v = 2')
  expect(working.patch).toContain('+export const v = 3')
  expect(working.stat + working.patch).not.toContain('WORKING-SECRET')
  expect(working.stat + working.patch).not.toContain('PRIVATE-KEY-WORKING')

  const staged = await observer.diff('staged')
  expect(staged.patch).toContain('-export const v = 1')
  expect(staged.patch).toContain('+export const v = 2')
  expect(staged.stat + staged.patch).not.toContain('STAGED-SECRET')
  expect(staged.stat + staged.patch).not.toContain('STAGED-CRED')

  const head = await observer.diff('head')
  expect(head.patch).toContain('-export const v = 1')
  expect(head.patch).toContain('+export const v = 3')
  expect(head.stat + head.patch).not.toContain('SECRET')
})

test('WorkspaceObservations.diff handles unborn HEAD, bounds large patches and rejects invalid inputs', async () => {
  const root = await makeTempWorkspace()
  await writeFile(join(root, 'app.ts'), 'export const v = 1\n')
  await writeFile(join(root, '.env'), 'API_KEY=UNBORN-SECRET\n')
  await writeFile(join(root, 'big.txt'), 'a\n')
  gitSync(root, ['init', '-q', '--template='])
  gitSync(root, ['add', '.'])

  const observer = new WorkspaceObservations(root)
  const unbornStaged = await observer.diff('staged')
  expect(unbornStaged.scope).toBe('staged')
  expect(unbornStaged.stat).toContain('app.ts')
  expect(unbornStaged.patch).not.toContain('UNBORN-SECRET')
  const unbornHead = await observer.diff('head')
  expect(unbornHead.scope).toBe('head')
  expect(unbornHead.stat).toContain('app.ts')

  // Large diff (> 64 KiB) is bounded and fits observeWorkspace's 60 KiB JSON cap
  await writeFile(join(root, 'big.txt'), 'line-of-text-0123456789\n'.repeat(4000))
  const boundedViaRoute = await observeWorkspace(root, { ability: 'workspace.diff', scope: 'working' })
  expect(boundedViaRoute.truncated).toBe(true)
  expect(boundedViaRoute.untrusted).toBe(true)
  expect(Buffer.byteLength(JSON.stringify(boundedViaRoute))).toBeLessThanOrEqual(60 * 1024)

  // Invalid scope and extra fields are rejected
  await expect(observeWorkspace(root, { ability: 'workspace.diff', scope: 'invalid' })).rejects.toThrow()
  await expect(observeWorkspace(root, { ability: 'workspace.diff', scope: 'working', cmd: 'evil' })).rejects.toThrow()
})

test('WorkspaceObservations.artifacts lists/reads .xerxes/artifacts and docs/ while refusing symlinks, traversal, and secrets', async () => {
  const root = await makeTempWorkspace()
  const outside = await makeTempWorkspace('xerxes-outside-')
  await writeFile(join(outside, 'secret.md'), 'TOP-SECRET-OUTSIDE')

  const observer = new WorkspaceObservations(root)
  // Empty workspace returns empty list without throwing
  expect(await observer.artifacts()).toEqual({ mode: 'list', entries: [], truncated: false, untrusted: true })

  // Populate .xerxes/artifacts, docs/, secret files, symlinks, and non-artifact files
  await mkdir(join(root, '.xerxes', 'artifacts', 'plans'), { recursive: true })
  await mkdir(join(root, 'docs', 'reports'), { recursive: true })
  await mkdir(join(root, 'src'), { recursive: true })
  await writeFile(join(root, '.xerxes', 'artifacts', 'plans', 'roadmap.md'), '# Plan\nStep 1\n')
  await writeFile(join(root, '.xerxes', 'artifacts', '.env'), 'SECRET=1\n')
  await writeFile(join(root, 'docs', 'design.md'), '# Design\nClean architecture\n')
  await writeFile(join(root, 'docs', 'reports', 'audit.md'), '# Audit\nAll clear\n')
  await writeFile(join(root, 'docs', 'credentials.json'), '{"key":"secret"}\n')
  await writeFile(join(root, 'docs', 'binary.bin'), Buffer.from([0, 1, 2, 3]))
  await writeFile(join(root, 'src', 'index.ts'), 'export const x = 1\n')
  await symlink(join(outside, 'secret.md'), join(root, 'docs', 'escape.md'))

  // Default list includes only non-private regular files under .xerxes/artifacts and docs/
  const listed = await observer.artifacts()
  if (listed.mode !== 'list') throw new Error('Expected list mode')
  expect(listed.untrusted).toBe(true)
  const paths = listed.entries.map(e => e.path)
  expect(paths).toContain('.xerxes/artifacts/plans/roadmap.md')
  expect(paths).toContain('docs/design.md')
  expect(paths).toContain('docs/reports/audit.md')
  expect(paths).not.toContain('.xerxes/artifacts/.env')
  expect(paths).not.toContain('docs/credentials.json')
  expect(paths).not.toContain('docs/escape.md')
  expect(paths).not.toContain('src/index.ts')

  // Limit truncation works
  const limited = await observer.artifacts(undefined, 2)
  if (limited.mode !== 'list') throw new Error('Expected list mode')
  expect(limited.entries).toHaveLength(2)
  expect(limited.truncated).toBe(true)

  // Reading a specific artifact file via observeWorkspace works
  const readDoc = await observeWorkspace(root, { ability: 'workspace.artifacts', subpath: 'docs/design.md' })
  expect(readDoc).toMatchObject({
    mode: 'read',
    path: 'docs/design.md',
    text: '# Design\nClean architecture\n',
    truncated: false,
    untrusted: true,
  })

  // Listing a specific subdirectory works
  const subList = await observeWorkspace(root, { ability: 'workspace.artifacts', subpath: 'docs/reports' })
  expect(subList).toMatchObject({
    mode: 'list',
    subpath: 'docs/reports',
    entries: [{ path: 'docs/reports/audit.md', kind: 'file' }],
    untrusted: true,
  })

  // Refuses symlinks, traversal, secrets, binary files, and paths outside .xerxes/artifacts or docs/
  for (const forbidden of [
    'docs/escape.md',
    'docs/../src/index.ts',
    'docs/credentials.json',
    '.xerxes/artifacts/.env',
    'docs/binary.bin',
    'src/index.ts',
    '../outside',
    '/etc/passwd',
  ]) {
    await expect(observer.artifacts(forbidden)).rejects.toThrow()
  }

  // Symlinked docs/ directory itself is ignored on default list and refused on explicit request
  const symRoot = await makeTempWorkspace('xerxes-symdocs-')
  await symlink(outside, join(symRoot, 'docs'))
  const symObserver = new WorkspaceObservations(symRoot)
  const symListed = await symObserver.artifacts()
  if (symListed.mode !== 'list') throw new Error('Expected list mode')
  expect(symListed.entries).toEqual([])
  await expect(symObserver.artifacts('docs')).rejects.toThrow()
  await expect(symObserver.artifacts('docs/secret.md')).rejects.toThrow()

  // Invalid limit and unknown fields rejected by observeWorkspace
  await expect(observeWorkspace(root, { ability: 'workspace.artifacts', limit: 0 })).rejects.toThrow()
  await expect(observeWorkspace(root, { ability: 'workspace.artifacts', limit: 101 })).rejects.toThrow()
  await expect(observeWorkspace(root, { ability: 'workspace.artifacts', extra: true })).rejects.toThrow()
})

test('WorkspaceObservations separates absolute-path errors from secret refusals and exposes file/git revisions', async () => {
  const root = await makeTempWorkspace()
  await writeFile(join(root, 'note.txt'), 'hello world\n')
  await writeFile(join(root, '.env'), 'TOKEN=secret\n')
  gitSync(root, ['init', '-q', '--template='])
  gitSync(root, ['add', 'note.txt'])
  gitSync(root, ['commit', '-q', '-m', 'init'])

  const observer = new WorkspaceObservations(root)

  // Absolute paths give a clear relative-path error instead of citing secrets
  await expect(observer.list('/')).rejects.toThrow(/relative to the workspace root/)
  await expect(observer.read('/etc/passwd')).rejects.toThrow(/relative to the workspace root/)
  // Secret paths still cite secrets/owner confirmation
  await expect(observer.read('.env')).rejects.toThrow(/secrets require owner confirmation/)

  // workspace_read exposes bounded file revision matching riskHost format
  const readRes = await observer.read('note.txt')
  expect(readRes.revision).toMatch(/^fs:\d+:\d+:\d+$/)

  // workspace_git exposes head_sha when HEAD exists
  const gitRes = await observer.git('status')
  expect(gitRes.head_sha).toMatch(/^[a-f0-9]{40,64}$/)
})

test('WorkspaceObservations.glob matches nested patterns, respects limit, excludes secrets/symlinks and refuses traversal', async () => {
  const root = await makeTempWorkspace('xerxes-glob-')
  const outside = await makeTempWorkspace('xerxes-glob-outside-')
  await writeFile(join(outside, 'escape.ts'), 'export const escaped = true\n')

  await mkdir(join(root, 'src', 'nested'), { recursive: true })
  await mkdir(join(root, '.git'), { recursive: true })
  await mkdir(join(root, 'node_modules', 'pkg'), { recursive: true })
  await mkdir(join(root, '.ssh'), { recursive: true })

  await writeFile(join(root, 'root.ts'), 'export const r = 1\n')
  await writeFile(join(root, 'README.md'), '# Readme\n')
  await writeFile(join(root, 'src', 'a.ts'), 'export const a = 1\n')
  await writeFile(join(root, 'src', 'nested', 'b.ts'), 'export const b = 2\n')
  await writeFile(join(root, 'src', 'nested', 'c.txt'), 'text\n')
  await writeFile(join(root, '.git', 'hidden.ts'), 'git internal\n')
  await writeFile(join(root, 'node_modules', 'pkg', 'dep.ts'), 'dep\n')
  await writeFile(join(root, '.env'), 'SECRET=1\n')
  await writeFile(join(root, '.ssh', 'id_rsa'), 'PRIVATE\n')
  await writeFile(join(root, 'credentials.json'), '{}')
  await symlink(join(outside, 'escape.ts'), join(root, 'src', 'linked.ts'))
  await symlink(outside, join(root, 'src', 'linked-dir'))

  const observer = new WorkspaceObservations(root)

  // Nested **/*.ts matches root and nested .ts files, excluding .git, node_modules, secrets, and symlinks
  const tsAll = await observer.glob('**/*.ts')
  expect(tsAll).toMatchObject({
    pattern: '**/*.ts',
    matches: ['root.ts', 'src/a.ts', 'src/nested/b.ts'],
    truncated: false,
    untrusted: true,
  })
  expect(tsAll.total_scanned).toBeGreaterThanOrEqual(5)

  // Exact relative path and scoped glob via observeWorkspace
  const exact = await observeWorkspace(root, { ability: 'workspace.glob', pattern: 'src/a.ts' })
  expect(exact).toMatchObject({ pattern: 'src/a.ts', matches: ['src/a.ts'], truncated: false, untrusted: true })

  // Limit truncation
  const limited = await observeWorkspace(root, { ability: 'workspace.glob', pattern: '**/*.ts', limit: 2 })
  expect(limited).toMatchObject({
    pattern: '**/*.ts',
    matches: ['root.ts', 'src/a.ts'],
    truncated: true,
    untrusted: true,
  })

  // Never surfaces .env, .git, node_modules, .ssh, credentials, or symlinks even with **/*
  const everything = await observer.glob('**/*')
  expect(everything.matches).not.toContain('.env')
  expect(everything.matches).not.toContain('credentials.json')
  expect(everything.matches).not.toContain('.ssh/id_rsa')
  expect(everything.matches).not.toContain('.git/hidden.ts')
  expect(everything.matches).not.toContain('node_modules/pkg/dep.ts')
  expect(everything.matches).not.toContain('src/linked.ts')
  expect(everything.matches).not.toContain('src/linked-dir/escape.ts')

  // Traversal, absolute patterns, invalid limits, missing pattern, and unknown fields are refused
  for (const badPattern of ['', '   ', '../**/*.ts', 'src/../**/*.ts', '/**/*.ts', '/etc/*']) {
    await expect(observer.glob(badPattern)).rejects.toThrow()
  }
  await expect(observeWorkspace(root, { ability: 'workspace.glob' })).rejects.toThrow()
  await expect(observeWorkspace(root, { ability: 'workspace.glob', pattern: '**/*.ts', limit: 0 })).rejects.toThrow()
  await expect(observeWorkspace(root, { ability: 'workspace.glob', pattern: '**/*.ts', limit: 201 })).rejects.toThrow()
  await expect(observeWorkspace(root, { ability: 'workspace.glob', pattern: '**/*.ts', extra: true })).rejects.toThrow()

  // AbortSignal honored
  const aborted = new AbortController()
  aborted.abort()
  await expect(observer.glob('**/*.ts', 100, aborted.signal)).rejects.toThrow()
})
