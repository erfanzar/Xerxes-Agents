// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  UpdateCommandError,
  checkBunPackageUpdate,
  compareReleaseVersions,
  executeGitUpdate,
  formatGitUpdateStatus,
  gitUpdateStatus,
  parseUpdateCommandOptions,
  planBunUpdate,
  planGitUpdate,
  runUpdateCommand,
  type UpdateProcessResult,
  type UpdateProcessRunner,
} from '../src/runtime/update.js'

const res = (stdout = '', exitCode = 0, stderr = '', timedOut = false): UpdateProcessResult => ({ exitCode, stderr, stdout, timedOut })

interface GitOverrides { readonly branch?: string; readonly counts?: string; readonly failStep?: 'fetch' | 'merge' | 'install' | 'build'; readonly isGit?: boolean; readonly upstream?: string; readonly verifyFallback?: string }

function gitRunner(calls: string[][], ov: GitOverrides = {}): UpdateProcessRunner {
  const branch = ov.branch ?? 'main'
  const upstream = ov.verifyFallback ?? `origin/${branch}`
  return async argv => {
    calls.push([...argv])
    const cmd = argv.slice(1).join(' ')
    if (argv[0] === 'git') {
      if (cmd === 'rev-parse --is-inside-work-tree') return ov.isGit === false ? res('', 1, 'not a git repo') : res('true\n')
      if (cmd === 'rev-parse --abbrev-ref HEAD') return res(branch + '\n')
      if (cmd === 'rev-parse --short=12 HEAD') return res('local12345678\n')
      if (cmd === 'rev-parse --abbrev-ref --symbolic-full-name @{u}') return ov.upstream === '' ? res('', 1, 'no upstream') : res(upstream + '\n')
      if (ov.verifyFallback && cmd === `rev-parse --verify ${ov.verifyFallback}`) return res('remote-tip\n')
      if (cmd === 'fetch --quiet --no-tags origin') return ov.failStep === 'fetch' ? res('', 1, 'network down') : res()
      if (cmd === `rev-list --left-right --count HEAD...${upstream}`) return res((ov.counts ?? '0\t1') + '\n')
      if (cmd === `rev-parse --short=12 ${upstream}`) return res('remote1234567\n')
      if (cmd === `merge --ff-only ${upstream}`) return ov.failStep === 'merge' ? res('', 1, 'refusing to merge unrelated histories') : res()
      throw new Error('Unexpected git command: ' + argv.join(' '))
    }
    if (argv[0] === 'bun') {
      if (cmd === 'install --frozen-lockfile') return ov.failStep === 'install' ? res('', 1, 'lockfile mismatch') : res('installed\n')
      if (cmd === 'run build') return ov.failStep === 'build' ? res('', 1, 'type error') : res('built\n')
    }
    throw new Error('Unexpected command: ' + argv.join(' '))
  }
}

const GIT_STEPS = [['git', 'fetch', '--quiet', '--no-tags', 'origin'], ['git', 'merge', '--ff-only', 'origin/main'], ['bun', 'install', '--frozen-lockfile'], ['bun', 'run', 'build']]
const mutCalls = (calls: string[][]) => calls.filter(c => (c[0] === 'git' && (c.includes('fetch') || c.includes('merge'))) || c[0] === 'bun')

test('git update status uses a local fallback upstream and fetches only when explicitly requested', async () => {
  const calls: string[][] = []
  const status = await gitUpdateStatus({ cwd: '/workspace', fetch: true, runner: gitRunner(calls, { branch: 'feature', counts: '2\t3', upstream: '', verifyFallback: 'origin/feature' }) })
  expect(status).toEqual({ isGit: true, branch: 'feature', headHash: 'local12345678', upstream: 'origin/feature', upstreamHash: 'remote1234567', aheadCount: 2, behindCount: 3, error: '' })
  expect(calls).toContainEqual(['git', 'fetch', '--quiet', '--no-tags', 'origin'])
  expect(formatGitUpdateStatus(status)).toContain('3 upstream commit(s) available')

  const noFetch: string[][] = []
  await gitUpdateStatus({ cwd: '/workspace', runner: gitRunner(noFetch, { counts: '0\t0' }) })
  expect(noFetch.some(c => c.includes('fetch'))).toBe(false)
})

test('Bun update plans require a caller-provided package or source spec', () => {
  expect(() => planBunUpdate({ bunExecutable: 'bun', environment: {} })).toThrow(UpdateCommandError)
  expect(() => planBunUpdate({ packageSpec: '--unsafe' })).toThrow('cannot start with a flag')
  expect(planBunUpdate({ bunExecutable: 'bun', environment: { XERXES_PACKAGE: 'github:example/xerxes#stable' } }))
    .toEqual({ argv: ['bun', 'add', '--global', 'github:example/xerxes#stable'], source: 'environment', spec: 'github:example/xerxes#stable' })
  expect(planBunUpdate({ bunExecutable: 'bun', packageSpec: 'file:./release' }))
    .toEqual({ argv: ['bun', 'add', '--global', 'file:./release'], source: 'argument', spec: 'file:./release' })
})

test('an invalid explicit spec fails loudly instead of falling back to the environment spec', () => {
  const environment = { XERXES_PACKAGE: 'github:example/xerxes#stable' }
  for (const invalid of ['--unsafe', '', '   ', 'bad\nspec']) expect(() => planBunUpdate({ bunExecutable: 'bun', environment, packageSpec: invalid })).toThrow(UpdateCommandError)
  expect(planBunUpdate({ bunExecutable: 'bun', environment }).spec).toBe('github:example/xerxes#stable')
  expect(planBunUpdate({ bunExecutable: 'bun', environment, packageSpec: 'file:./release' }).source).toBe('argument')
})

test('named registry checks use the supplied fetch boundary and do not guess an installed version', async () => {
  const urls: string[] = []
  const avail = await checkBunPackageUpdate({
    packageName: '@example/xerxes', currentVersion: '1.2.0',
    fetch: async url => { urls.push(url); return new Response(JSON.stringify({ version: '1.3.0' }), { status: 200 }) },
  })
  expect(urls).toEqual(['https://registry.npmjs.org/%40example%2Fxerxes/latest'])
  expect(avail).toEqual({ packageName: '@example/xerxes', currentVersion: '1.2.0', latestVersion: '1.3.0', updateAvailable: true })
  expect(await checkBunPackageUpdate({ packageName: 'example-xerxes', fetch: async () => new Response(JSON.stringify({ version: '2.0.0' }), { status: 200 }) }))
    .toEqual({ packageName: 'example-xerxes', latestVersion: '2.0.0' })
  expect(compareReleaseVersions('2.0.0', '2.0.0-rc.1')).toBe(1)
  expect(compareReleaseVersions('git-main', '1.0.0')).toBeUndefined()
})

test('update command remains status-only until dry-run or apply is explicitly supplied', async () => {
  const sCalls: string[][] = []; const sOut: string[] = []
  const status = await runUpdateCommand([], { cwd: '/workspace', fetch: async () => { throw new Error('status-only update must not query a registry') }, runner: gitRunner(sCalls, { counts: '0\t0' }), write: l => sOut.push(l) })
  expect(status.applied).toBe(false); expect(sCalls.every(c => c[0] === 'git')).toBe(true)
  expect(sOut.join('\n')).toContain('No Bun update command was run. Use --dry-run to review a spec or --apply to execute one.')

  const dCalls: string[][] = []; const dOut: string[] = []
  const dryRun = await runUpdateCommand(['--dry-run', '--spec', 'file:./release'], { bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner(dCalls, { counts: '0\t0' }), write: l => dOut.push(l) })
  expect(dryRun.applied).toBe(false); expect(dryRun.plan?.argv).toEqual(['bun', 'add', '--global', 'file:./release'])
  expect(dCalls.every(c => c[0] === 'git')).toBe(true); expect(dOut.join('\n')).toContain('Would run: bun add --global file:./release')

  const aCalls: string[][] = []
  const applied = await runUpdateCommand(['--apply', '--spec', 'file:./release'], {
    bunExecutable: 'bun', cwd: '/workspace', write: () => undefined,
    runner: async argv => argv[0] === 'bun' ? (aCalls.push([...argv]), res('Bun command output')) : gitRunner(aCalls, { counts: '0\t0' })(argv, { cwd: '/workspace', timeout: 1_000 }),
  })
  expect(applied.applied).toBe(true); expect(aCalls).toContainEqual(['bun', 'add', '--global', 'file:./release'])
})

test('update parser rejects Python-era and unsafe option combinations', () => {
  expect(() => parseUpdateCommandOptions(['--force'])).toThrow('not supported by the Bun update command')
  expect(() => parseUpdateCommandOptions(['--apply', '--dry-run'])).toThrow(UpdateCommandError)
  expect(() => parseUpdateCommandOptions(['--package', 'example-xerxes'])).toThrow('--package requires --check')
  expect(() => parseUpdateCommandOptions(['--current-version', '1.0.0'])).toThrow('--current-version requires --package')
})

test('update parser accepts --git alone, with --dry-run, or with --apply, but not with --spec', () => {
  expect(parseUpdateCommandOptions(['--git'])).toEqual({ apply: false, check: false, currentVersion: undefined, cwd: undefined, dryRun: false, git: true, packageName: undefined, packageSpec: undefined })
  expect(parseUpdateCommandOptions(['--git', '--dry-run'])).toMatchObject({ dryRun: true, git: true })
  expect(parseUpdateCommandOptions(['--git', '--apply'])).toMatchObject({ apply: true, git: true })
  expect(() => parseUpdateCommandOptions(['--git', '--spec', 'file:./release'])).toThrow('--git updates the managed checkout and cannot be combined with --spec')
  expect(() => parseUpdateCommandOptions(['--git', '--apply', '--dry-run'])).toThrow('--apply and --dry-run cannot be used together')
})

test('--git alone reports status plus a hint and runs nothing', async () => {
  const calls: string[][] = []; const out: string[] = []
  const r = await runUpdateCommand(['--git'], { bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner(calls), write: l => out.push(l) })
  expect(r.applied).toBe(false); expect(r.gitPlan).toBeUndefined(); expect(mutCalls(calls)).toEqual([])
  expect(out.join('\n')).toContain('Git update: not run; use --git --dry-run to review the plan or --git --apply to execute it.')
})

test('--git --dry-run prints the step plan and runs nothing', async () => {
  const calls: string[][] = []; const out: string[] = []
  const r = await runUpdateCommand(['--git', '--dry-run'], { bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner(calls), write: l => out.push(l) })
  expect(r.applied).toBe(false); expect(r.gitPlan?.checkout).toBe('/workspace'); expect(r.gitPlan?.upstream).toBe('origin/main'); expect(mutCalls(calls)).toEqual([])
  const plan = out.join('\n')
  for (const s of ['Git update plan for /workspace (upstream origin/main):', '1. fetch    git fetch --quiet --no-tags origin', '2. merge    git merge --ff-only origin/main', '3. install  bun install --frozen-lockfile', '4. build    bun run build', 'Dry run only; re-run with --git --apply to execute these steps.']) expect(plan).toContain(s)
})

test('--git --apply runs fetch, merge, install, and build in order through the injected runner', async () => {
  const calls: string[][] = []; const out: string[] = []
  const r = await runUpdateCommand(['--git', '--apply'], { bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner(calls), write: l => out.push(l) })
  expect(r.applied).toBe(true)
  expect(r.gitExecution).toEqual({ checkout: '/workspace', completedSteps: ['fetch', 'merge', 'install', 'build'], ok: true })
  expect(mutCalls(calls)).toEqual(GIT_STEPS)
  const fetchIdx = calls.findIndex(c => c.join(' ') === 'git fetch --quiet --no-tags origin')
  const mergeIdx = calls.findIndex(c => c.join(' ') === 'git merge --ff-only origin/main')
  const divIdx = calls.findIndex((c, i) => i > fetchIdx && c.join(' ') === 'git rev-list --left-right --count HEAD...origin/main')
  expect(fetchIdx).toBeGreaterThanOrEqual(0); expect(divIdx).toBeGreaterThan(fetchIdx); expect(mergeIdx).toBeGreaterThan(divIdx)
  expect(out.join('\n')).toContain('Git update completed; restart running Xerxes processes to use the new build.')
})

test('--git --apply aborts on the first failing step and names it', async () => {
  for (const [failStep, msg, count] of [['install', 'git update step "install" failed: lockfile mismatch', 3], ['fetch', 'git update step "fetch" failed: network down', 1]] as const) {
    const calls: string[][] = []
    await expect(runUpdateCommand(['--git', '--apply'], { bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner(calls, { failStep }), write: () => undefined })).rejects.toThrow(msg)
    expect(mutCalls(calls)).toEqual(GIT_STEPS.slice(0, count))
  }
})

test('--git --apply refuses a diverged checkout and never merges', async () => {
  const calls: string[][] = []
  await expect(runUpdateCommand(['--git', '--apply'], { bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner(calls, { counts: '2\t3' }), write: () => undefined }))
    .rejects.toThrow('local checkout has diverged from origin/main (2 ahead, 3 behind); refusing to merge --ff-only')
  expect(mutCalls(calls)).toEqual(GIT_STEPS.slice(0, 1))
})

test('planGitUpdate fails honestly for a non-git directory or a checkout without upstream', async () => {
  await expect(planGitUpdate({ cwd: '/tmp/source-install', runner: gitRunner([], { isGit: false }) })).rejects.toThrow('is not a git checkout; a git update requires the managed clone')
  await expect(planGitUpdate({ cwd: '/workspace', runner: gitRunner([], { upstream: '' }) })).rejects.toThrow('has no upstream ref')
})

test('executeGitUpdate requires the four named steps and aborts with step names on failure', async () => {
  const calls: string[][] = []
  const plan = await planGitUpdate({ bunExecutable: 'bun', cwd: '/workspace', runner: gitRunner([]) })
  expect(plan.steps.map(s => s.name)).toEqual(['fetch', 'merge', 'install', 'build'])
  expect(plan.steps[2]?.timeout).toBeGreaterThan(1_000); expect(plan.steps[3]?.timeout).toBeGreaterThan(1_000)
  await expect(executeGitUpdate(plan, { runner: gitRunner(calls, { failStep: 'build' }) })).rejects.toThrow('git update step "build" failed: type error')
  expect(mutCalls(calls)).toEqual(GIT_STEPS)
})
