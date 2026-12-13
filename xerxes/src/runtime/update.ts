// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'

import { errorMessage, isRecord } from '../core/parse.js'
import { CliWriter, createCliStyle } from './cliStyle.js'

const FIELD_WIDTH = 8
const RELEASE_VERSION_RE = /^v?((?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){0,2})(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$/

export const BUN_PACKAGE_SPEC_ENV = 'XERXES_PACKAGE'
export const DEFAULT_GIT_TIMEOUT = 1_000
export const DEFAULT_GIT_FETCH_TIMEOUT = 60_000
export const DEFAULT_GIT_MERGE_TIMEOUT = 30_000
export const DEFAULT_BUN_UPDATE_TIMEOUT = 120_000
export const DEFAULT_BUN_BUILD_TIMEOUT = 300_000
export const DEFAULT_PACKAGE_REGISTRY = 'https://registry.npmjs.org'

export interface UpdateProcessResult { readonly exitCode: number; readonly stderr: string; readonly stdout: string; readonly timedOut: boolean }
export interface UpdateProcessOptions { readonly cwd: string; readonly timeout: number }
export type UpdateProcessRunner = (argv: readonly string[], options: UpdateProcessOptions) => Promise<UpdateProcessResult>
export type UpdateFetch = (url: string, init?: RequestInit) => Promise<Response>

export interface GitUpdateStatus {
  readonly aheadCount: number; readonly behindCount: number; readonly branch: string; readonly error: string
  readonly headHash: string; readonly isGit: boolean; readonly upstream: string; readonly upstreamHash: string
}
export interface GitUpdateStatusOptions { readonly fetch?: boolean; readonly cwd?: string; readonly runner?: UpdateProcessRunner; readonly timeout?: number }
export interface GitUpdateStep { readonly argv: readonly string[]; readonly name: 'fetch' | 'merge' | 'install' | 'build'; readonly timeout: number }
export interface GitUpdatePlan { readonly checkout: string; readonly remote: string; readonly steps: readonly GitUpdateStep[]; readonly upstream: string }
export interface GitUpdatePlanOptions { readonly bunExecutable?: string; readonly cwd?: string; readonly runner?: UpdateProcessRunner; readonly status?: GitUpdateStatus; readonly timeout?: number }
export interface GitUpdateExecutionOptions { readonly runner?: UpdateProcessRunner; readonly timeout?: number }
export interface GitUpdateExecutionResult { readonly checkout: string; readonly completedSteps: readonly string[]; readonly ok: boolean }
export interface BunUpdatePlan { readonly argv: readonly string[]; readonly source: 'argument' | 'environment'; readonly spec: string }
export interface BunUpdatePlanOptions { readonly bunExecutable?: string; readonly environment?: Readonly<Record<string, string | undefined>>; readonly packageSpec?: string }
export interface BunUpdateExecutionOptions { readonly cwd?: string; readonly runner?: UpdateProcessRunner; readonly timeout?: number }
export interface BunUpdateExecutionResult extends UpdateProcessResult { readonly command: readonly string[]; readonly ok: boolean }
export interface BunPackageUpdateCheck { readonly currentVersion?: string; readonly error?: string; readonly latestVersion?: string; readonly packageName: string; readonly updateAvailable?: boolean }
export interface BunPackageUpdateCheckOptions { readonly currentVersion?: string; readonly fetch?: UpdateFetch; readonly packageName: string; readonly registryUrl?: string }

export interface UpdateCommandOptions {
  readonly apply: boolean; readonly check: boolean; readonly currentVersion: string | undefined; readonly cwd: string | undefined
  readonly dryRun: boolean; readonly git: boolean; readonly packageName: string | undefined; readonly packageSpec: string | undefined
}
export interface UpdateCommandHost {
  readonly bunExecutable?: string; readonly cwd?: string; readonly environment?: Readonly<Record<string, string | undefined>>
  readonly fetch?: UpdateFetch; readonly runner?: UpdateProcessRunner; readonly timeout?: number; readonly write?: (message: string) => void
}
export interface UpdateCommandResult {
  readonly applied: boolean; readonly execution?: BunUpdateExecutionResult; readonly git: GitUpdateStatus
  readonly gitExecution?: GitUpdateExecutionResult; readonly gitPlan?: GitUpdatePlan
  readonly packageCheck?: BunPackageUpdateCheck; readonly plan?: BunUpdatePlan
}

export class UpdateCommandError extends Error {
  constructor(message: string) { super(message); this.name = 'UpdateCommandError' }
}

export const UPDATE_HELP = `Inspect or explicitly run a Bun Xerxes update.

Usage:
  xerxes update
  xerxes update --git
  xerxes update --git --dry-run [--cwd <checkout>]
  xerxes update --git --apply [--cwd <checkout>]
  xerxes update --check [--package <npm-package> --current-version <version>]
  xerxes update --dry-run [--spec <package-or-source-spec>]
  xerxes update --apply [--spec <package-or-source-spec>]

Without flags, this only inspects local git tracking state. --check may fetch
the git upstream and, only with --package, query that named npm registry entry.
--dry-run prints the planned commands but never runs them. --apply is required
to run a planned command.

--git targets the managed git checkout that owns the running CLI (for an
installed copy that is the clone scripts/install.sh created, for example
~/.xerxes-bun; override with --cwd). --git alone reports status and a hint.
--git --apply runs, in order: git fetch --quiet --no-tags <remote>, a
fast-forward divergence check, git merge --ff-only <upstream>,
bun install --frozen-lockfile, and bun run build. A diverged checkout is
refused; Xerxes never forces and never resets. A git update requires a real
checkout with an upstream; installs from XERXES_SOURCE_DIRECTORY must be
updated at their source.

A package/source spec must be supplied with --spec or through
${BUN_PACKAGE_SPEC_ENV}; Xerxes does not assume a published package name.
--git cannot be combined with --spec.`

export async function runUpdateProcess(argv: readonly string[], options: UpdateProcessOptions): Promise<UpdateProcessResult> {
  if (argv.length === 0) throw new UpdateCommandError('cannot run an empty update command')
  const timeout = validateTimeout(options.timeout)
  let child: ReturnType<typeof Bun.spawn>
  try {
    child = Bun.spawn([...argv], { cwd: options.cwd, stdin: 'ignore', stderr: 'pipe', stdout: 'pipe' })
  } catch (error) {
    return { exitCode: -1, stderr: errorMessage(error), stdout: '', timedOut: false }
  }
  const readPipe = (stream: typeof child.stdout) => (stream === undefined || typeof stream === 'number' ? Promise.resolve('') : new Response(stream).text())
  const stdout = readPipe(child.stdout)
  const stderr = readPipe(child.stderr)
  let timer: ReturnType<typeof setTimeout> | undefined
  const done = await Promise.race([
    child.exited.then(exitCode => ({ exitCode, timedOut: false as const })),
    new Promise<{ readonly exitCode: number; readonly timedOut: true }>(res => {
      timer = setTimeout(() => { try { child.kill() } catch { /* already exited */ } res({ exitCode: -1, timedOut: true }) }, timeout)
      timer.unref?.()
    }),
  ])
  if (timer !== undefined) clearTimeout(timer)
  if (done.timedOut) await child.exited
  const [out, err] = await Promise.all([stdout, stderr])
  return { exitCode: done.exitCode, stderr: done.timedOut ? `process timed out after ${timeout}ms${err.trim() ? `: ${err}` : ''}` : err, stdout: out, timedOut: done.timedOut }
}

export async function gitUpdateStatus(options: GitUpdateStatusOptions = {}): Promise<GitUpdateStatus> {
  const cwd = resolve(options.cwd ?? process.cwd())
  const timeout = validateTimeout(options.timeout ?? DEFAULT_GIT_TIMEOUT)
  const runner = options.runner ?? runUpdateProcess
  const runGit = async (args: readonly string[], ms = timeout): Promise<string> => {
    const res = await runner(['git', ...args], { cwd, timeout: ms })
    if (res.exitCode !== 0 || res.timedOut) throw new UpdateCommandError(processFailure(res))
    return res.stdout.trim()
  }
  try { if (await runGit(['rev-parse', '--is-inside-work-tree']) !== 'true') return gitStatus({ isGit: false }) } catch { return gitStatus({ isGit: false }) }
  let branch: string, headHash: string
  try { [branch, headHash] = await Promise.all([runGit(['rev-parse', '--abbrev-ref', 'HEAD']), runGit(['rev-parse', '--short=12', 'HEAD'])]) } catch (error) {
    return gitStatus({ isGit: true, error: errorMessage(error) })
  }
  let upstream = ''
  try { upstream = await runGit(['rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{u}']) } catch {
    for (const ref of new Set([...(branch && branch !== 'HEAD' ? [`origin/${branch}`] : []), 'origin/main', 'origin/master'])) {
      try { await runGit(['rev-parse', '--verify', ref]); upstream = ref; break } catch { /* probe next */ }
    }
  }
  if (!upstream) return gitStatus({ isGit: true, branch, headHash, error: 'no upstream ref' })
  let fetchError = ''
  if (options.fetch ?? false) {
    try { await runGit(['fetch', '--quiet', '--no-tags', upstream.split('/', 1)[0] || 'origin'], Math.max(timeout, 10_000)) } catch (error) {
      fetchError = `fetch failed: ${errorMessage(error)}`
    }
  }
  try {
    const [counts, upstreamHash] = await Promise.all([runGit(['rev-list', '--left-right', '--count', `HEAD...${upstream}`]), runGit(['rev-parse', '--short=12', upstream])])
    const [aheadCount, behindCount] = parseGitCounts(counts)
    return gitStatus({ isGit: true, branch, headHash, upstream, upstreamHash, aheadCount, behindCount, error: fetchError })
  } catch (error) {
    return gitStatus({ isGit: true, branch, headHash, upstream, error: fetchError || errorMessage(error) })
  }
}

export function formatGitUpdateStatus(status: GitUpdateStatus): string {
  if (!status.isGit) return 'not a git checkout'
  const head = status.headHash ? `HEAD ${status.headHash}` : 'HEAD unknown'
  const up = `${status.upstream || 'upstream'}${status.upstreamHash ? ` ${status.upstreamHash}` : ''}`
  const fetchSuffix = status.error.startsWith('fetch failed:') ? `; ${status.error}` : ''
  if (status.behindCount > 0 && status.aheadCount > 0) return `${status.behindCount} upstream commit(s) available; local ${status.aheadCount} ahead (${up}; ${head}${fetchSuffix})`
  if (status.behindCount > 0) return `${status.behindCount} upstream commit(s) available (${up}; ${head}${fetchSuffix})`
  if (status.aheadCount > 0) return `current upstream; local ${status.aheadCount} ahead (${head}${fetchSuffix})`
  return status.error ? `unknown (${status.error}; ${head})` : `current (${head})`
}

export function resolveUpdateCheckoutDirectory(startDirectory?: string): string {
  for (let dir = resolve(startDirectory ?? import.meta.dir); ; ) {
    if (existsSync(join(dir, 'package.json')) && existsSync(join(dir, 'bun.lock')) && existsSync(join(dir, 'xerxes'))) return dir
    const parent = dirname(dir)
    if (parent === dir) return process.cwd()
    dir = parent
  }
}

export async function planGitUpdate(options: GitUpdatePlanOptions = {}): Promise<GitUpdatePlan> {
  const checkout = resolve(options.cwd ?? resolveUpdateCheckoutDirectory())
  const timeout = validateTimeout(options.timeout ?? DEFAULT_GIT_TIMEOUT)
  const status = options.status ?? await gitUpdateStatus({ cwd: checkout, timeout, ...(options.runner === undefined ? {} : { runner: options.runner }) })
  if (!status.isGit) throw new UpdateCommandError(`${checkout} is not a git checkout; a git update requires the managed clone (installs from XERXES_SOURCE_DIRECTORY must be updated at their source).`)
  if (!status.upstream) throw new UpdateCommandError(`git checkout at ${checkout} has no upstream ref; cannot plan a fast-forward update.`)
  const remote = status.upstream.split('/', 1)[0] || 'origin'
  const bunExe = options.bunExecutable === undefined ? process.execPath : normalizeExecutable(options.bunExecutable)
  return {
    checkout, remote, upstream: status.upstream,
    steps: [
      { name: 'fetch', argv: ['git', 'fetch', '--quiet', '--no-tags', remote], timeout: Math.max(timeout, DEFAULT_GIT_FETCH_TIMEOUT) },
      { name: 'merge', argv: ['git', 'merge', '--ff-only', status.upstream], timeout: Math.max(timeout, DEFAULT_GIT_MERGE_TIMEOUT) },
      { name: 'install', argv: [bunExe, 'install', '--frozen-lockfile'], timeout: DEFAULT_BUN_UPDATE_TIMEOUT },
      { name: 'build', argv: [bunExe, 'run', 'build'], timeout: DEFAULT_BUN_BUILD_TIMEOUT },
    ],
  }
}

export async function executeGitUpdate(plan: GitUpdatePlan, options: GitUpdateExecutionOptions = {}): Promise<GitUpdateExecutionResult> {
  const runner = options.runner ?? runUpdateProcess
  const gitTimeout = validateTimeout(options.timeout ?? DEFAULT_GIT_TIMEOUT)
  const reqStep = (name: GitUpdateStep['name']) => {
    const step = plan.steps.find(s => s.name === name)
    if (!step) throw new UpdateCommandError(`git update plan is missing the "${name}" step`)
    return step
  }
  const [fetchStep, mergeStep, installStep, buildStep] = (['fetch', 'merge', 'install', 'build'] as const).map(reqStep) as [GitUpdateStep, GitUpdateStep, GitUpdateStep, GitUpdateStep]
  const completedSteps: string[] = []
  const runStep = async (step: GitUpdateStep) => {
    const res = await runner(step.argv, { cwd: plan.checkout, timeout: step.timeout })
    if (res.exitCode !== 0 || res.timedOut) throw new UpdateCommandError(`git update step "${step.name}" failed: ${processFailure(res)}`)
    completedSteps.push(step.name)
  }
  await runStep(fetchStep)
  const counts = await runner(['git', 'rev-list', '--left-right', '--count', `HEAD...${plan.upstream}`], { cwd: plan.checkout, timeout: gitTimeout })
  if (counts.exitCode !== 0 || counts.timedOut) throw new UpdateCommandError(`git update divergence check failed: ${processFailure(counts)}`)
  const [ahead, behind] = parseGitCounts(counts.stdout)
  if (ahead > 0 && behind > 0) {
    throw new UpdateCommandError(`local checkout has diverged from ${plan.upstream} (${ahead} ahead, ${behind} behind); refusing to merge --ff-only. Resolve the divergence manually; Xerxes never forces or resets.`)
  }
  await runStep(mergeStep)
  await runStep(installStep)
  await runStep(buildStep)
  return { checkout: plan.checkout, completedSteps, ok: true }
}

export function planBunUpdate(options: BunUpdatePlanOptions = {}): BunUpdatePlan {
  const env = options.environment ?? process.env
  const explicit = options.packageSpec === undefined ? undefined : normalizePackageSpec(options.packageSpec)
  const spec = explicit ?? (env[BUN_PACKAGE_SPEC_ENV] === undefined ? undefined : normalizePackageSpec(env[BUN_PACKAGE_SPEC_ENV] ?? ''))
  if (spec === undefined) throw new UpdateCommandError(`No Bun package/source spec is configured. Pass --spec or set ${BUN_PACKAGE_SPEC_ENV}.`)
  const bunExe = options.bunExecutable === undefined ? process.execPath : normalizeExecutable(options.bunExecutable)
  return { argv: [bunExe, 'add', '--global', spec], source: explicit === undefined ? 'environment' : 'argument', spec }
}

export async function executeBunUpdate(plan: BunUpdatePlan, options: BunUpdateExecutionOptions = {}): Promise<BunUpdateExecutionResult> {
  const result = await (options.runner ?? runUpdateProcess)(plan.argv, {
    cwd: resolve(options.cwd ?? process.cwd()),
    timeout: validateTimeout(options.timeout ?? DEFAULT_BUN_UPDATE_TIMEOUT),
  })
  return { command: plan.argv, ok: result.exitCode === 0 && !result.timedOut, ...result }
}

export async function checkBunPackageUpdate(options: BunPackageUpdateCheckOptions): Promise<BunPackageUpdateCheck> {
  const packageName = normalizeNpmPackageName(options.packageName)
  const currentVersion = options.currentVersion === undefined ? undefined : normalizeVersion(options.currentVersion, 'current version')
  const base = { packageName, ...(currentVersion === undefined ? {} : { currentVersion }) }
  try {
    const url = packageRegistryUrl(options.registryUrl ?? DEFAULT_PACKAGE_REGISTRY, packageName)
    const fetcher = options.fetch ?? ((u: string, init?: RequestInit) => globalThis.fetch(u, init))
    const res = await fetcher(url, { headers: { accept: 'application/json' } })
    if (!res.ok) return { ...base, error: `registry returned HTTP ${res.status}` }
    const payload: unknown = await res.json()
    if (!isRecord(payload) || typeof payload.version !== 'string' || !payload.version.trim()) return { ...base, error: 'registry response has no version string' }
    const latestVersion = normalizeVersion(payload.version, 'registry version')
    if (currentVersion === undefined) return { packageName, latestVersion }
    const cmp = compareReleaseVersions(latestVersion, currentVersion)
    return cmp === undefined
      ? { packageName, currentVersion, latestVersion, error: 'versions are not comparable semantic versions' }
      : { packageName, currentVersion, latestVersion, updateAvailable: cmp > 0 }
  } catch (error) {
    return { ...base, error: errorMessage(error) }
  }
}

export function compareReleaseVersions(left: string, right: string): number | undefined {
  const l = parseReleaseVersion(left), r = parseReleaseVersion(right)
  if (!l || !r) return undefined
  for (let i = 0; i < 3; i += 1) {
    const diff = (l.core[i] ?? 0) - (r.core[i] ?? 0)
    if (diff !== 0) return diff > 0 ? 1 : -1
  }
  return comparePrerelease(l.prerelease, r.prerelease)
}

export function parseUpdateCommandOptions(args: readonly string[]): UpdateCommandOptions {
  let apply = false, check = false, dryRun = false, git = false
  let currentVersion: string | undefined, cwd: string | undefined, packageName: string | undefined, packageSpec: string | undefined
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    switch (arg) {
      case '--apply': apply = true; break
      case '--check': check = true; break
      case '--dry-run': dryRun = true; break
      case '--git': git = true; break
      case '--current-version': currentVersion = requiredOptionValue(args, ++i, arg); break
      case '--cwd': cwd = requiredOptionValue(args, ++i, arg); break
      case '--package': packageName = requiredOptionValue(args, ++i, arg); break
      case '--spec': packageSpec = requiredOptionValue(args, ++i, arg); break
      case '--force': throw new UpdateCommandError(`${arg} is not supported by the Bun update command.`)
      default: throw new UpdateCommandError(`Unknown update option: ${arg}`)
    }
  }
  if (apply && dryRun) throw new UpdateCommandError('--apply and --dry-run cannot be used together.')
  if (git && packageSpec !== undefined) throw new UpdateCommandError('--git updates the managed checkout and cannot be combined with --spec.')
  if (packageName !== undefined && !check) throw new UpdateCommandError('--package requires --check.')
  if (currentVersion !== undefined && packageName === undefined) throw new UpdateCommandError('--current-version requires --package.')
  return { apply, check, currentVersion, cwd, dryRun, git, packageName, packageSpec }
}

export async function runUpdateCommand(args: readonly string[], host: UpdateCommandHost = {}): Promise<UpdateCommandResult> {
  const opts = parseUpdateCommandOptions(args)
  const writer = new CliWriter(host.write === undefined ? {} : { style: createCliStyle('none'), write: host.write })
  const runner = host.runner ?? runUpdateProcess
  const cwd = resolve(host.cwd ?? opts.cwd ?? (opts.git ? resolveUpdateCheckoutDirectory() : process.cwd()))
  const gitTimeout = validateTimeout(host.timeout ?? DEFAULT_GIT_TIMEOUT)
  const updateTimeout = validateTimeout(host.timeout ?? DEFAULT_BUN_UPDATE_TIMEOUT)
  const git = await gitUpdateStatus({ cwd, fetch: opts.check, runner, timeout: gitTimeout })
  writer.heading('Xerxes update')
  writer.line()
  writer.field('Checkout', writer.value(cwd), FIELD_WIDTH)
  writer.field('Git', formatGitUpdateStatus(git), FIELD_WIDTH)

  let packageCheck: BunPackageUpdateCheck | undefined
  if (opts.check && opts.packageName !== undefined) {
    packageCheck = await checkBunPackageUpdate({
      packageName: opts.packageName,
      ...(opts.currentVersion === undefined ? {} : { currentVersion: opts.currentVersion }),
      ...(host.fetch === undefined ? {} : { fetch: host.fetch }),
    })
    writer.field('Registry', formatBunPackageUpdateCheck(packageCheck), FIELD_WIDTH)
  } else {
    writer.field('Registry', opts.check
      ? `skipped ${writer.style.dim('(pass --package <npm-package> to check a named registry entry)')}`
      : `not checked ${writer.style.dim('(use --check --package <npm-package> to opt in)')}`, FIELD_WIDTH)
  }
  writer.line()

  let plan: BunUpdatePlan | undefined, execution: BunUpdateExecutionResult | undefined
  let gitPlan: GitUpdatePlan | undefined, gitExecution: GitUpdateExecutionResult | undefined
  if (opts.git) {
    if (opts.dryRun || opts.apply) {
      gitPlan = await planGitUpdate({ cwd, runner, status: git, timeout: gitTimeout, ...(host.bunExecutable === undefined ? {} : { bunExecutable: host.bunExecutable }) })
    }
    if (opts.dryRun && gitPlan) {
      writer.status('pending', '', `Git update plan for ${gitPlan.checkout} (upstream ${gitPlan.upstream}):`)
      const width = Math.max(...gitPlan.steps.map(s => s.name.length))
      gitPlan.steps.forEach((step, idx) => writer.step(`${writer.style.bold(step.name.padEnd(width))}  ${writer.command(shellCommand(step.argv))}`, idx + 1))
      writer.line()
      writer.hint('Dry run only; re-run with --git --apply to execute these steps.')
    } else if (opts.apply && gitPlan) {
      gitExecution = await executeGitUpdate(gitPlan, { runner, timeout: gitTimeout })
      for (const name of gitExecution.completedSteps) writer.status('ok', '', `git update step "${name}" completed.`)
      writer.line()
      writer.status('ok', '', 'Git update completed; restart running Xerxes processes to use the new build.')
    } else {
      writer.status('info', '', 'Git update: not run; use --git --dry-run to review the plan or --git --apply to execute it.')
    }
  } else if (opts.dryRun || opts.apply) {
    plan = planBunUpdate({
      ...(host.bunExecutable === undefined ? {} : { bunExecutable: host.bunExecutable }),
      ...(host.environment === undefined ? {} : { environment: host.environment }),
      ...(opts.packageSpec === undefined ? {} : { packageSpec: opts.packageSpec }),
    })
    if (opts.dryRun) {
      writer.status('pending', '', `Would run: ${writer.command(shellCommand(plan.argv))}`)
    } else {
      execution = await executeBunUpdate(plan, { cwd, runner, timeout: updateTimeout })
      if (!execution.ok) throw new UpdateCommandError(`Bun update command failed: ${processFailure(execution)}`)
      if (execution.stdout.trim()) writer.line(execution.stdout.trim())
      if (execution.stderr.trim()) writer.status('warn', '', `Bun update stderr: ${oneLine(execution.stderr)}`)
      writer.status('ok', '', 'Bun update command exited successfully.')
    }
  } else {
    writer.status('info', '', 'No Bun update command was run. Use --dry-run to review a spec or --apply to execute one.')
  }

  return {
    applied: execution !== undefined || gitExecution !== undefined, git,
    ...(packageCheck === undefined ? {} : { packageCheck }), ...(plan === undefined ? {} : { plan }),
    ...(execution === undefined ? {} : { execution }), ...(gitPlan === undefined ? {} : { gitPlan }),
    ...(gitExecution === undefined ? {} : { gitExecution }),
  }
}

export function formatBunPackageUpdateCheck(check: BunPackageUpdateCheck): string {
  const prefix = `Package registry check for ${check.packageName}:`
  if (check.latestVersion === undefined) return `${prefix} unavailable (${oneLine(check.error ?? 'no version returned')})`
  if (check.currentVersion === undefined) return `${prefix} latest observed version is ${check.latestVersion}; no current version was supplied.`
  if (check.updateAvailable === undefined) return `${prefix} observed ${check.latestVersion}; ${oneLine(check.error ?? 'versions could not be compared safely')}.`
  return check.updateAvailable
    ? `${prefix} ${check.currentVersion} -> ${check.latestVersion} is available.`
    : `${prefix} current version ${check.currentVersion} matches or exceeds ${check.latestVersion}.`
}

const gitStatus = (v: Partial<GitUpdateStatus> & Pick<GitUpdateStatus, 'isGit'>): GitUpdateStatus => ({
  aheadCount: v.aheadCount ?? 0, behindCount: v.behindCount ?? 0, branch: v.branch ?? '', error: v.error ?? '',
  headHash: v.headHash ?? '', isGit: v.isGit, upstream: v.upstream ?? '', upstreamHash: v.upstreamHash ?? '',
})

function parseGitCounts(raw: string): readonly [number, number] {
  const [ahead, behind, ...rest] = raw.trim().split(/\s+/)
  if (ahead === undefined || behind === undefined || rest.length > 0) throw new UpdateCommandError(`unexpected git revision count: ${JSON.stringify(raw)}`)
  return [parseNonnegativeInteger(ahead, 'ahead count'), parseNonnegativeInteger(behind, 'behind count')]
}

function packageRegistryUrl(registryUrl: string, packageName: string): string {
  let registry: URL
  try { registry = new URL(registryUrl) } catch { throw new UpdateCommandError('package registry URL is invalid') }
  if (registry.protocol !== 'https:' && registry.protocol !== 'http:') throw new UpdateCommandError('package registry URL must use HTTP or HTTPS')
  if (registry.search || registry.hash) throw new UpdateCommandError('package registry URL cannot include a query or fragment')
  return `${registry.toString().replace(/\/+$/, '')}/${encodeURIComponent(packageName)}/latest`
}

function parseReleaseVersion(value: string): { readonly core: readonly number[]; readonly prerelease: readonly string[] | undefined } | undefined {
  const match = RELEASE_VERSION_RE.exec(value.trim())
  if (!match?.[1]) return undefined
  const core = match[1].split('.').map(Number)
  return core.every(Number.isSafeInteger) ? { core, prerelease: match[2]?.split('.') } : undefined
}

function comparePrerelease(left: readonly string[] | undefined, right: readonly string[] | undefined): number {
  if (!left && !right) return 0
  if (!left) return 1
  if (!right) return -1
  for (let i = 0; i < Math.max(left.length, right.length); i += 1) {
    const l = left[i], r = right[i]
    if (l === undefined) return -1
    if (r === undefined) return 1
    if (l === r) continue
    const ln = /^\d+$/.test(l), rn = /^\d+$/.test(r)
    if (ln && rn) {
      const a = l.replace(/^0+/, '') || '0', b = r.replace(/^0+/, '') || '0'
      if (a.length !== b.length) return a.length > b.length ? 1 : -1
      if (a !== b) return a > b ? 1 : -1
      continue
    }
    return ln ? -1 : rn ? 1 : l > r ? 1 : -1
  }
  return 0
}

function normalizePackageSpec(value: string): string {
  if (typeof value !== 'string') throw new UpdateCommandError('Bun package/source spec must be a string')
  const spec = value.trim()
  if (!spec || spec.startsWith('-') || /[\0\r\n]/.test(spec)) throw new UpdateCommandError('Bun package/source spec must be non-empty and cannot start with a flag')
  return spec
}

function normalizeNpmPackageName(value: string): string {
  if (typeof value !== 'string' || !/^(?:@[a-z0-9][a-z0-9._-]*\/)?[a-z0-9][a-z0-9._-]*$/.test(value)) throw new UpdateCommandError('npm package name is invalid')
  return value
}

function normalizeVersion(value: string, label: string): string {
  if (typeof value !== 'string') throw new UpdateCommandError(`${label} must be a string`)
  const version = value.trim()
  if (!version || /[\0\r\n]/.test(version)) throw new UpdateCommandError(`${label} is invalid`)
  return version
}

function normalizeExecutable(value: string): string {
  if (typeof value !== 'string' || !value.trim() || /[\0\r\n]/.test(value)) throw new UpdateCommandError('Bun executable path is invalid')
  return value.trim()
}

function validateTimeout(value: number): number {
  if (!Number.isSafeInteger(value) || value < 1) throw new UpdateCommandError('update timeout must be a positive safe integer')
  return value
}

function requiredOptionValue(args: readonly string[], index: number, flag: string): string {
  const value = args[index]?.trim()
  if (!value || value.startsWith('-')) throw new UpdateCommandError(`${flag} requires a value.`)
  return value
}

function parseNonnegativeInteger(value: string, label: string): number {
  if (!/^\d+$/.test(value)) throw new UpdateCommandError(`${label} is not a non-negative integer`)
  const parsed = Number(value)
  if (!Number.isSafeInteger(parsed)) throw new UpdateCommandError(`${label} is not a safe integer`)
  return parsed
}

const oneLine = (value: string): string => value.trim().replace(/\s+/g, ' ').slice(0, 500)
const processFailure = (r: Pick<UpdateProcessResult, 'exitCode' | 'stderr' | 'timedOut'>): string =>
  r.timedOut ? (oneLine(r.stderr) || 'process timed out') : (oneLine(r.stderr) || `process exited with code ${r.exitCode}`)
const shellCommand = (argv: readonly string[]): string => argv.map(v => (/^[A-Za-z0-9_@./:=+,-]+$/.test(v) ? v : JSON.stringify(v))).join(' ')
