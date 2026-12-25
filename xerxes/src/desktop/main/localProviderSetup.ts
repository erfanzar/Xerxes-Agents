// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { access, constants, rm, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

import { errorMessage } from '../../core/parse.js'
import { mkdtempSafe } from './safeTmp.js'
import { bunBinaryOf } from './spawn.js'

export interface LocalProviderCliStatus { readonly claude: boolean; readonly codex: boolean; readonly agy: boolean }
export type LocalCliName = 'claude' | 'codex' | 'agy'
export const LOCAL_CLI_PACKAGES = { claude: '@anthropic-ai/claude-code', codex: '@openai/codex' } as const
export const AGY_INSTALL_SCRIPT_URL = 'https://antigravity.google/cli/install.sh'
export const AGY_WINDOWS_INSTALL_SCRIPT_URL = 'https://antigravity.google/cli/install.ps1'
export const AGY_TERMS_URL = 'https://antigravity.google/terms/'

const LOCAL_CLI_LABELS: Readonly<Record<LocalCliName, string>> = {
  claude: LOCAL_CLI_PACKAGES.claude, codex: LOCAL_CLI_PACKAGES.codex, agy: 'Antigravity CLI (agy)',
}

export const cliSearchDirectories = (home = homedir()): readonly string[] => [
  join(home, '.bun', 'bin'), join(home, '.local', 'bin'), join(home, '.claude', 'local'),
  join(home, '.gemini', 'antigravity', 'bin'), '/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin',
]

const executable = (path: string): Promise<boolean> => access(path, constants.X_OK).then(() => true, () => false)

async function resolveBunBinary(env: NodeJS.ProcessEnv, home = homedir()): Promise<string> {
  const configured = bunBinaryOf(env)
  if (configured !== 'bun' && await executable(configured)) return configured
  for (const dir of [...(env.PATH ?? '').split(':').filter(Boolean), ...cliSearchDirectories(home)]) {
    const candidate = join(dir, 'bun')
    if (await executable(candidate)) return candidate
  }
  return configured
}

function runSubprocess(binary: string, args: readonly string[], env: NodeJS.ProcessEnv, timeoutMs = 300_000): Promise<{ readonly code: number; readonly stderr: string }> {
  return new Promise(resolve => {
    let stderr = '', settled = false
    const child = spawn(binary, [...args], { env, stdio: ['ignore', 'ignore', 'pipe'] })
    const finish = (code: number, fallback?: string) => {
      if (settled) return
      settled = true; clearTimeout(timer)
      resolve({ code, stderr: (stderr.trim() || fallback || '').slice(0, 300) })
    }
    const timer = setTimeout(() => { child.kill('SIGKILL'); finish(-1, 'timed out') }, timeoutMs)
    timer.unref?.()
    child.stderr?.on('data', chunk => { if (stderr.length < 4096) stderr += String(chunk) })
    child.once('error', err => finish(-1, err.message))
    child.once('close', code => finish(code ?? -1))
  })
}

export async function probeLocalProviderClis(environment: NodeJS.ProcessEnv = process.env, home = homedir()): Promise<LocalProviderCliStatus> {
  const dirs = [...(environment.PATH ?? '').split(':').filter(Boolean), ...cliSearchDirectories(home)]
  const found = async (name: LocalCliName): Promise<boolean> => {
    for (const dir of dirs) if (await executable(join(dir, name))) return true
    return false
  }
  const [claude, codex, agy] = await Promise.all([found('claude'), found('codex'), found('agy')])
  return { claude, codex, agy }
}

export interface LocalProviderSetupOptions {
  readonly probe?: () => Promise<LocalProviderCliStatus>
  readonly install?: (name: LocalCliName) => Promise<void>
  readonly onProgress?: (message: string) => void
  readonly includeAgy?: boolean
  /** Only these, for a source that needs one of them. */
  readonly only?: readonly LocalCliName[]
}

/** Install missing automatic companions (`claude`, `codex`); `agy` is strictly opt-in (`includeAgy === true`). */
export async function ensureLocalProviderClis(options: LocalProviderSetupOptions = {}): Promise<LocalProviderCliStatus> {
  const probe = options.probe ?? (() => probeLocalProviderClis()), install = options.install ?? defaultInstall
  const before = await probe(), failures: string[] = []
  const targets: readonly LocalCliName[] = options.only ?? (options.includeAgy === true ? ['claude', 'codex', 'agy'] : ['claude', 'codex'])
  for (const name of targets) {
    if (before[name]) continue
    options.onProgress?.(`Installing ${LOCAL_CLI_LABELS[name]}…`)
    try { await install(name) } catch (e) { failures.push(`${name}: ${errorMessage(e)}`) }
  }
  const after = await probe()
  if (failures.length) throw new Error(`Provider CLI setup did not finish (${failures.join('; ')}). Install ${failures.length > 1 ? 'them' : 'it'} manually or check the network.`)
  return after
}

/** Explicitly install Google Antigravity CLI (`agy`) after user opt-in. */
export async function installLocalAgyCli(options: Omit<LocalProviderSetupOptions, 'includeAgy'> = {}): Promise<LocalProviderCliStatus> {
  const probe = options.probe ?? (() => probeLocalProviderClis()), install = options.install ?? defaultInstall
  if (!(await probe()).agy) {
    options.onProgress?.(`Installing ${LOCAL_CLI_LABELS.agy} (subject to ${AGY_TERMS_URL})…`)
    await install('agy')
  }
  const after = await probe()
  if (!after.agy) throw new Error(`Antigravity CLI (agy) installation did not make agy executable on PATH. Install it explicitly with \`xerxes install --agy\` (subject to ${AGY_TERMS_URL}).`)
  return after
}

async function defaultInstall(name: LocalCliName): Promise<void> {
  const env: NodeJS.ProcessEnv = { ...process.env, PATH: [...cliSearchDirectories(), process.env.PATH ?? ''].join(':') }
  if (name === 'agy') { await defaultInstallAgy(env); return }
  const res = await runSubprocess(await resolveBunBinary(env), ['add', '--global', LOCAL_CLI_PACKAGES[name]], env)
  if (res.code !== 0) throw new Error(res.stderr || `install exited ${res.code}`)
}

/** Install `agy` via official script downloaded to a temp file (never `curl | sh`). */
export async function defaultInstallAgy(env: NodeJS.ProcessEnv = process.env): Promise<void> {
  const dir = await mkdtempSafe('xerxes-agy-install-')
  try {
    if (process.platform === 'win32') {
      const script = join(dir, 'install.ps1'), response = await fetch(AGY_WINDOWS_INSTALL_SCRIPT_URL)
      if (!response.ok) throw new Error(`download failed (${response.status})`)
      await writeFile(script, await response.text(), 'utf8')
      const res = await runSubprocess('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script], env)
      if (res.code !== 0) throw new Error(res.stderr || `agy installer exited ${res.code}`)
      return
    }
    const script = join(dir, 'install.sh')
    const dl = await runSubprocess('curl', ['-fsSL', AGY_INSTALL_SCRIPT_URL, '-o', script], env, 60_000)
    if (dl.code !== 0) throw new Error(dl.stderr || `could not download agy installer (exit ${dl.code})`)
    const run = await runSubprocess('bash', [script], env)
    if (run.code !== 0) throw new Error(run.stderr || `agy installer exited ${run.code}`)
  } finally { await rm(dir, { recursive: true, force: true }).catch(() => undefined) }
}
