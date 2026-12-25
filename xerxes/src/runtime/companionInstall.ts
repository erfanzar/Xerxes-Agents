// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { accessSync, constants as fsConstants } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { delimiter, join } from 'node:path'

import { errorMessage, isRecord } from '../core/parse.js'
import { loadSystemDaemonConfig } from '../daemon/config.js'
import { autoSetupCuaDriver, computerUseDisabled } from './cuaDriverConfig.js'

export const CLAUDE_CODE_PACKAGE = '@anthropic-ai/claude-code'
export const CODEX_PACKAGE = '@openai/codex'
export const AGY_INSTALL_SCRIPT_URL = 'https://antigravity.google/cli/install.sh'
export const AGY_WINDOWS_INSTALL_SCRIPT_URL = 'https://antigravity.google/cli/install.ps1'
export const AGY_TERMS_URL = 'https://antigravity.google/terms/'
export const AGY_OPT_IN_INSTALL_HINT =
  `Antigravity CLI (agy) is not installed and automatic install is off (opt-in required). `
  + `Install it explicitly with \`xerxes install --agy\` or from Desktop Settings → Providers. `
  + `Installing Google Antigravity is subject to the Google Antigravity Terms of Service (${AGY_TERMS_URL}).`

export type CompanionInstallTarget = 'claude-code' | 'codex' | 'agy' | 'cua-driver'

export const INSTALL_HELP = `Install optional Xerxes companion tools.

Usage:
  xerxes install --cloud-code [--force] [--dry-run]
  xerxes install --claude-code [--force] [--dry-run]
  xerxes install --codex [--force] [--dry-run]
  xerxes install --agy [--force] [--dry-run]
  xerxes install --antigravity [--force] [--dry-run]
  xerxes install --cua-driver [--dry-run]
  xerxes install --all [--force] [--dry-run]

CuaDriver (--cua-driver) lets agents see and control apps on macOS. Xerxes installs
it automatically; this command retries the install and opens the guide for its
macOS permissions if one is off.

Installing Google Antigravity CLI (--agy / --antigravity) is opt-in and subject
to the Google Antigravity Terms of Service: ${AGY_TERMS_URL}

The Bun runtime replaces Xerxes' former managed Node.js runtime. The --node
option is therefore no longer supported.`

export interface InstallCommandOptions { readonly dryRun: boolean; readonly force: boolean; readonly targets?: readonly CompanionInstallTarget[] }
export interface InstallCommandHost {
  readonly bunExecutable?: string; readonly findExecutable?: (name: string) => string | null
  readonly run?: (argv: readonly string[]) => Promise<number>; readonly write?: (message: string) => void
}
export interface InstallCommandResult { readonly command: readonly string[]; readonly status: 'already-installed' | 'dry-run' | 'installed' | 'skipped' }

export class InstallCommandError extends Error {
  constructor(message: string) { super(message); this.name = 'InstallCommandError' }
}

export type CapturedRunner = (argv: readonly string[], timeoutMs: number, signal?: AbortSignal) => Promise<{ code: number; output: string }>
export interface EnsureClaudeCodeHost {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly bunExecutable?: string
  readonly find: () => string | undefined; readonly run?: CapturedRunner; readonly now?: () => number
  readonly stateFile?: string; readonly autoInstall?: boolean; readonly signal?: AbortSignal
}
export type EnsureClaudeCodeResult = { readonly path: string; readonly status: 'present' | 'installed' }
export interface EnsureAgyCliHost {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly find: () => string | undefined
  readonly run?: CapturedRunner; readonly autoInstall?: boolean; readonly explicitOptIn?: boolean
}
export type EnsureAgyCliResult = { readonly path: string; readonly status: 'present' | 'installed' }
export interface EnsureCodexCliHost {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly bunExecutable?: string
  readonly find: () => string | undefined; readonly run?: CapturedRunner; readonly autoInstall?: boolean; readonly signal?: AbortSignal
}
export type EnsureCodexCliResult = { readonly path: string; readonly status: 'present' | 'installed' }
export type DaemonCompanionCliOutcome =
  | { readonly status: 'present' | 'installed'; readonly path: string }
  | { readonly status: 'skipped'; readonly reason: string }
  | { readonly status: 'failed'; readonly error: string }
export interface DaemonCompanionClisResult { readonly claude: DaemonCompanionCliOutcome; readonly codex: DaemonCompanionCliOutcome; readonly agy: DaemonCompanionCliOutcome }
export interface EnsureDaemonCompanionClisHost {
  readonly environment?: Readonly<Record<string, string | undefined>>; readonly bunExecutable?: string; readonly home?: string
  readonly find?: (name: 'claude' | 'codex' | 'agy') => string | undefined; readonly run?: CapturedRunner; readonly autoInstall?: boolean; readonly signal?: AbortSignal
  /** Only these are installed; the others are left for when something needs them. */
  readonly only?: readonly ('claude' | 'codex')[]
}

const INSTALL_TIMEOUT_MS = 5 * 60_000
const UPDATE_EVERY_MS = 24 * 60 * 60_000
const TARGET_META: Record<Exclude<CompanionInstallTarget, 'cua-driver'>, { binary: string; label: string; loginHint: string; pkg?: string }> = {
  'claude-code': { binary: 'claude', label: 'Claude Code', loginHint: 'claude auth login', pkg: CLAUDE_CODE_PACKAGE },
  codex: { binary: 'codex', label: 'Codex', loginHint: 'codex login', pkg: CODEX_PACKAGE },
  agy: { binary: 'agy', label: 'Antigravity CLI (agy)', loginHint: 'agy acp --login' },
}
let installingClaude: Promise<EnsureClaudeCodeResult> | undefined
let installingAgy: Promise<EnsureAgyCliResult> | undefined
let installingCodex: Promise<EnsureCodexCliResult> | undefined

export function parseInstallCommandOptions(args: readonly string[]): InstallCommandOptions {
  const targets = new Set<CompanionInstallTarget>()
  let dryRun = false, force = false
  for (const arg of args) {
    switch (arg) {
      case '--claude-code': case '--cloud-code': targets.add('claude-code'); break
      case '--codex': targets.add('codex'); break
      case '--agy': case '--antigravity': targets.add('agy'); break
      case '--cua-driver': targets.add('cua-driver'); break
      case '--all': targets.add('claude-code'); targets.add('codex'); targets.add('agy'); if (process.platform === 'darwin') targets.add('cua-driver'); break
      case '--dry-run': dryRun = true; break
      case '--force': force = true; break
      case '--node': throw new InstallCommandError('The Bun runtime replaces the managed Node.js installer; --node is no longer supported.')
      default: throw new InstallCommandError(`Unknown install option: ${arg}`)
    }
  }
  if (targets.size === 0) throw new InstallCommandError('Choose an install target, for example `xerxes install --cloud-code` or `xerxes install --agy`.')
  const list = [...targets]
  return list.length === 1 && list[0] === 'claude-code' ? { dryRun, force } : { dryRun, force, targets: list }
}

const agyInstallArgv = (): readonly string[] =>
  process.platform === 'win32'
    ? ['powershell', '-NoProfile', '-Command', `irm ${AGY_WINDOWS_INSTALL_SCRIPT_URL} | iex`]
    : ['sh', '-c', `tmp="$(mktemp "\${TMPDIR:-/tmp}/xerxes-agy-install.XXXXXX")"; trap 'rm -f "$tmp"' EXIT INT TERM; curl -fsSL ${AGY_INSTALL_SCRIPT_URL} -o "$tmp" && bash "$tmp"`]

export async function runInstallCommand(args: readonly string[], host: InstallCommandHost = {}): Promise<InstallCommandResult> {
  const options = parseInstallCommandOptions(args)
  const targets: readonly CompanionInstallTarget[] = options.targets ?? ['claude-code']
  const write = host.write ?? console.log
  const findExecutable = host.findExecutable ?? (name => Bun.which(name))
  const run = host.run ?? (argv => Bun.spawn([...argv], { stdin: 'inherit', stderr: 'inherit', stdout: 'inherit' }).exited)
  let lastCommand: readonly string[] = [], installedAny = false, dryRanAny = false
  for (const target of targets) {
    if (target === 'cua-driver') {
      // install.sh delegates to this command. Shell flags alone cannot tell us
      // about a saved opt-out, a custom driver, or the user's local-only mode.
      const { parseLocalOnlyConfig } = await import('./localOnly.js')
      const runtime = loadSystemDaemonConfig().runtime
      const local = parseLocalOnlyConfig(runtime, process.env)
      if (local || !autoSetupCuaDriver(runtime, process.env)) {
        const reason = local ? 'fully local mode' : computerUseDisabled(runtime, process.env) ? 'computer use is disabled' : 'a custom driver is configured'
        write(`Skipping managed CuaDriver setup: ${reason}.`)
        if (targets.length === 1) return { command: [], status: 'skipped' }
        continue
      }
      const { CUA_DRIVER_VERSION, setUpCuaDriver } = await import('./cuaDriverInstall.js')
      if (options.dryRun) { write(`Would install CuaDriver ${CUA_DRIVER_VERSION} in /Applications`); dryRanAny = true; continue }
      const result = await setUpCuaDriver({ explicit: true })
      write(result.status === 'present' ? `CuaDriver is already installed: ${result.path}` : `CuaDriver ${CUA_DRIVER_VERSION} ${result.status}: ${result.path}`)
      if (result.warning) write(`Warning: ${result.warning}`)
      if (result.permissions === 'ready') write('Accessibility and Screen Recording are on.')
      else if (result.permissions === 'desktop') write('Turn on Accessibility and Screen Recording in the Xerxes window that just opened.')
      else if (result.permissions === 'guide') write('Turn on Accessibility and Screen Recording in the CuaDriver window that just opened.')
      else write(`Could not read the CuaDriver permissions. To set them up, run: ${result.path} permissions grant`)
      if (result.status !== 'present') installedAny = true
      continue
    }
    const meta = TARGET_META[target]
    const existing = findExecutable(meta.binary)
    if (existing && !options.force) {
      write(`${meta.label} is already installed: ${existing}`)
      write(`Login or refresh credentials with: ${meta.loginHint}`)
      continue
    }
    const command: readonly string[] = target === 'agy'
      ? agyInstallArgv()
      : [host.bunExecutable ?? process.execPath, 'add', '--global', ...(options.force ? ['--force'] : []), meta.pkg!]
    lastCommand = command
    if (options.dryRun) {
      write(`Would run: ${command.map(v => (/^[A-Za-z0-9_@./:-]+$/.test(v) ? v : JSON.stringify(v))).join(' ')}`)
      if (target === 'agy') write(`Note: Installing Google Antigravity CLI (agy) is subject to the Google Antigravity Terms of Service: ${AGY_TERMS_URL}`)
      dryRanAny = true
      continue
    }
    if (target === 'agy') write(`Installing Google Antigravity CLI (agy) via Google's official installer. Subject to the Google Antigravity Terms of Service: ${AGY_TERMS_URL}`)
    const exitCode = await run(command)
    if (exitCode !== 0) throw new InstallCommandError(`${meta.label} installation failed with exit code ${exitCode}.`)
    write(`${meta.label} installed.`)
    write(`Login with: ${meta.loginHint}`)
    installedAny = true
  }
  return dryRanAny ? { command: lastCommand, status: 'dry-run' } : installedAny ? { command: lastCommand, status: 'installed' } : { command: [], status: 'already-installed' }
}

export const bunGlobalBin = (env: Readonly<Record<string, string | undefined>>, home: string): string =>
  join(env.BUN_INSTALL?.trim() || join(home, '.bun'), 'bin')

const isOff = (value: string | undefined): boolean => /^(0|off|false|no)$/i.test(value?.trim() ?? '')
export const autoInstallDisabled = (env: Readonly<Record<string, string | undefined>>, key: string): boolean =>
  isOff(env[key]) || isOff(process.env[key]) || isOff(env.XERXES_AUTO_INSTALL_COMPANIONS) || isOff(process.env.XERXES_AUTO_INSTALL_COMPANIONS)
const tailLines = (output: string): string => output.trim().split('\n').slice(-3).join(' ') || 'no output'

export async function runCaptured(argv: readonly string[], timeoutMs: number, signal?: AbortSignal): Promise<{ code: number; output: string }> {
  if (signal?.aborted) return { code: 1, output: 'aborted' }
  const child = Bun.spawn([...argv], { stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', timeout: timeoutMs })
  child.unref()
  const onAbort = (): void => { try { child.kill() } catch { /* already exited */ } }
  signal?.addEventListener('abort', onAbort, { once: true })
  try {
    const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
    return { code, output: `${stdout}\n${stderr}`.slice(-4000) }
  } finally { signal?.removeEventListener('abort', onAbort) }
}

export function ensureClaudeCode(host: EnsureClaudeCodeHost): Promise<EnsureClaudeCodeResult> {
  const env = host.environment ?? process.env
  const found = host.find()
  if (found) {
    void updateManagedClaudeCode(found, host, env).catch(err => console.warn(`Claude Code update check failed: ${errorMessage(err)}`))
    return Promise.resolve({ path: found, status: 'present' })
  }
  if (!(host.autoInstall ?? !autoInstallDisabled(env, 'XERXES_AUTO_INSTALL_CLAUDE_CODE'))) {
    return Promise.reject(new InstallCommandError("Claude Code is not installed and automatic install is off (XERXES_AUTO_INSTALL_CLAUDE_CODE). Install it from claude.com/code, sign in with 'claude', then retry."))
  }
  installingClaude ??= (async () => {
    const res = await (host.run ?? runCaptured)([host.bunExecutable ?? process.execPath, 'add', '--global', CLAUDE_CODE_PACKAGE], INSTALL_TIMEOUT_MS, host.signal)
    if (res.code !== 0) throw new InstallCommandError(`Could not install Claude Code automatically (bun add exited ${res.code}): ${tailLines(res.output)}. Install it from claude.com/code, sign in with 'claude', then retry.`)
    const path = host.find()
    if (!path) throw new InstallCommandError("Claude Code was installed but its 'claude' command was not found. Set CLAUDE_CODE_CLI to its path, then retry.")
    if (host.stateFile) await Bun.write(host.stateFile, JSON.stringify({ updatedAt: (host.now ?? Date.now)() }))
    return { path, status: 'installed' as const }
  })().finally(() => { installingClaude = undefined })
  return installingClaude
}

async function updateManagedClaudeCode(path: string, host: EnsureClaudeCodeHost, env: Readonly<Record<string, string | undefined>>): Promise<void> {
  if (!host.stateFile || !path.startsWith(`${bunGlobalBin(env, env.HOME?.trim() || homedir())}/`)) return
  const now = (host.now ?? Date.now)()
  const state: unknown = await Bun.file(host.stateFile).json().catch(() => ({}))
  const updatedAt = isRecord(state) && typeof state.updatedAt === 'number' ? state.updatedAt : 0
  if (now - updatedAt < UPDATE_EVERY_MS) return
  await Bun.write(host.stateFile, JSON.stringify({ updatedAt: now }))
  const res = await (host.run ?? runCaptured)([host.bunExecutable ?? process.execPath, 'add', '--global', `${CLAUDE_CODE_PACKAGE}@latest`], INSTALL_TIMEOUT_MS)
  if (res.code !== 0) throw new Error(`bun add exited ${res.code}`)
}

export function ensureAgyCli(host: EnsureAgyCliHost): Promise<EnsureAgyCliResult> {
  const found = host.find()
  if (found) return Promise.resolve({ path: found, status: 'present' })
  if (!(host.explicitOptIn === true || host.autoInstall === true)) return Promise.reject(new InstallCommandError(AGY_OPT_IN_INSTALL_HINT))
  installingAgy ??= (async () => {
    const res = await (host.run ?? runAgyInstallerCaptured)(agyInstallArgv(), INSTALL_TIMEOUT_MS)
    if (res.code !== 0) {
      throw new InstallCommandError(
        `Could not install Antigravity CLI (agy) (exited ${res.code}): ${tailLines(res.output)}. `
        + `Install it explicitly with \`xerxes install --agy\` or from https://antigravity.google/docs/install (Terms: ${AGY_TERMS_URL}).`,
      )
    }
    const path = host.find()
    if (!path) throw new InstallCommandError("Antigravity CLI (agy) was installed but its 'agy' command was not found on PATH. Ensure ~/.local/bin is on PATH or set XERXES_AGY_BIN, then retry.")
    return { path, status: 'installed' as const }
  })().finally(() => { installingAgy = undefined })
  return installingAgy
}

export function ensureCodexCli(host: EnsureCodexCliHost): Promise<EnsureCodexCliResult> {
  const env = host.environment ?? process.env
  const found = host.find()
  if (found) return Promise.resolve({ path: found, status: 'present' })
  if (!(host.autoInstall ?? !autoInstallDisabled(env, 'XERXES_AUTO_INSTALL_CODEX'))) {
    return Promise.reject(new InstallCommandError("Codex CLI is not installed and automatic install is off (XERXES_AUTO_INSTALL_CODEX). Install @openai/codex, sign in with 'codex login', then retry."))
  }
  installingCodex ??= (async () => {
    const res = await (host.run ?? runCaptured)([host.bunExecutable ?? process.execPath, 'add', '--global', CODEX_PACKAGE], INSTALL_TIMEOUT_MS, host.signal)
    if (res.code !== 0) throw new InstallCommandError(`Could not install Codex CLI automatically (bun add exited ${res.code}): ${tailLines(res.output)}. Install @openai/codex and retry.`)
    const path = host.find()
    if (!path) throw new InstallCommandError("Codex CLI was installed but its 'codex' command was not found on PATH. Ensure ~/.bun/bin is on PATH, then retry.")
    return { path, status: 'installed' as const }
  })().finally(() => { installingCodex = undefined })
  return installingCodex
}

export const companionCliSearchDirectories = (
  env: Readonly<Record<string, string | undefined>> = process.env,
  home: string = env.HOME?.trim() || homedir(),
): readonly string[] => [
  bunGlobalBin(env, home), join(home, '.local', 'bin'), join(home, '.claude', 'local'),
  join(home, '.gemini', 'antigravity', 'bin'), '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin',
]

export function findCompanionCliBinary(
  name: 'claude' | 'codex' | 'agy',
  env: Readonly<Record<string, string | undefined>> = process.env,
  home: string = env.HOME?.trim() || homedir(),
): string | undefined {
  const pathDirs = (env.PATH ?? '').split(delimiter).map(d => d.trim()).filter(Boolean)
  const exts = process.platform === 'win32' ? ['', '.exe', '.cmd', '.bat'] : ['']
  const mode = process.platform === 'win32' ? fsConstants.F_OK : fsConstants.X_OK
  for (const dir of new Set([...pathDirs, ...companionCliSearchDirectories(env, home)])) {
    for (const ext of exts) {
      const candidate = join(dir, `${name}${ext}`)
      try { accessSync(candidate, mode); return candidate } catch { /* next */ }
    }
  }
  return undefined
}

export async function ensureDaemonCompanionClis(host: EnsureDaemonCompanionClisHost = {}): Promise<DaemonCompanionClisResult> {
  const environment = host.environment ?? process.env
  const home = host.home ?? (environment.HOME?.trim() || homedir())
  const find = host.find ?? ((name: 'claude' | 'codex' | 'agy') => findCompanionCliBinary(name, environment, home))
  const runOne = async (task: () => Promise<{ readonly path: string; readonly status: 'present' | 'installed' }>): Promise<DaemonCompanionCliOutcome> => {
    try { const res = await task(); return { status: res.status, path: res.path } } catch (error) {
      const msg = errorMessage(error)
      return /automatic install is off/i.test(msg) ? { status: 'skipped', reason: msg } : { status: 'failed', error: msg }
    }
  }
  const existingAgy = find('agy')
  const agy: DaemonCompanionCliOutcome = existingAgy ? { status: 'present', path: existingAgy } : { status: 'skipped', reason: AGY_OPT_IN_INSTALL_HINT }
  const shared = {
    environment, ...(host.bunExecutable ? { bunExecutable: host.bunExecutable } : {}),
    ...(host.run ? { run: host.run } : {}), ...(host.autoInstall !== undefined ? { autoInstall: host.autoInstall } : {}),
    ...(host.signal ? { signal: host.signal } : {}),
  }
  const unused: DaemonCompanionCliOutcome = { status: 'skipped', reason: 'Nothing chosen in Xerxes uses it yet.' }
  const [claude, codex] = await Promise.all([
    host.only && !host.only.includes('claude') ? unused : runOne(() => ensureClaudeCode({ ...shared, find: () => find('claude') })),
    host.only && !host.only.includes('codex') ? unused : runOne(() => ensureCodexCli({ ...shared, find: () => find('codex') })),
  ])
  return { claude, codex, agy }
}

async function runAgyInstallerCaptured(argv: readonly string[], timeoutMs: number): Promise<{ code: number; output: string }> {
  if (process.platform !== 'win32') return runCaptured(argv, timeoutMs)
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-agy-install-'))
  try {
    const script = join(dir, 'install.ps1')
    const res = await fetch(AGY_WINDOWS_INSTALL_SCRIPT_URL)
    if (!res.ok) return { code: 1, output: `download failed (${res.status})` }
    await Bun.write(script, await res.text())
    return await runCaptured(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script], timeoutMs)
  } finally {
    await rm(dir, { recursive: true, force: true }).catch(() => undefined)
  }
}
