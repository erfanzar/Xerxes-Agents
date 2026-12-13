// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { type ChildProcess, execFileSync, spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { controlChannelPath } from '../../ui/lib/hostPlatform.js'

export type Env = Readonly<Record<string, string | undefined>>
export interface DaemonAddress { readonly socketPath: string; readonly pidPath: string }

export function xerxesHome(env: Env): string {
  const configured = env.XERXES_HOME?.trim()
  if (configured === '~') return homedir()
  if (configured?.startsWith('~/') || configured?.startsWith('~\\')) return resolve(homedir(), configured.slice(2))
  return configured ? resolve(configured) : join(homedir(), '.xerxes')
}

/** Nearest git root when available, else realpath — the exact digest input. */
export function canonicalProjectDir(projectDir?: string): string {
  const raw = resolve(projectDir ?? process.cwd())
  try {
    const root = execFileSync('git', ['-C', raw, 'rev-parse', '--show-toplevel'], {
      encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], timeout: 1_000, killSignal: 'SIGKILL', maxBuffer: 64 * 1024,
    }).trim()
    if (root) return realpathSync(root)
  } catch { /* not a git checkout */ }
  try { return realpathSync(raw) } catch { return raw }
}

function addressFor(base: string, digest: string, env: Env, platform: NodeJS.Platform): DaemonAddress {
  const override = env.XERXES_DAEMON_SOCKET?.trim()
  return { socketPath: override || controlChannelPath(base, digest, platform), pidPath: join(base, `${digest}.pid`) }
}

const digestOf = (input: string): string => createHash('sha256').update(input, 'utf8').digest('hex').slice(0, 16)

export function daemonAddress(_projectDir: string, env: Env = process.env, platform: NodeJS.Platform = process.platform): DaemonAddress {
  const home = xerxesHome(env)
  return addressFor(join(home, 'daemon'), `global-${digestOf(home)}`, env, platform)
}

/** Read-only migration address for an already-running project daemon. */
export function legacyProjectDaemonPaths(projectDir: string, env: Env = process.env, platform: NodeJS.Platform = process.platform): DaemonAddress {
  return addressFor(join(xerxesHome(env), 'daemon', 'projects'), digestOf(projectDir), env, platform)
}

export const bunBinaryOf = (env: Env): string => env.XERXES_TUI_BUN?.trim() || env.XERXES_BUN?.trim() || 'bun'

function appDirOf(): string {
  try { return dirname(fileURLToPath(import.meta.url)) } catch { return process.cwd() }
}

export function daemonEntryOf(projectDir: string, env: Env, appDir: string = appDirOf()): string {
  const configured = env.XERXES_TUI_BUN_DAEMON?.trim() || env.XERXES_BUN_DAEMON?.trim()
  if (configured) {
    const entry = isAbsolute(configured) ? configured : resolve(projectDir, configured)
    if (!existsSync(entry)) throw new Error(`Configured Bun daemon entry does not exist: ${entry}`)
    return entry
  }
  const candidates = [
    join(projectDir, 'xerxes', 'src', 'cli.ts'), join(projectDir, 'xerxes', 'dist', 'cli.js'),
    join(projectDir, 'src', 'cli.ts'), join(projectDir, 'dist', 'cli.js'),
    join(appDir, '..', '..', 'src', 'cli.ts'), join(appDir, '..', '..', 'dist', 'cli.js'),
    join(appDir, '..', '..', '..', 'src', 'cli.ts'), join(appDir, '..', '..', '..', 'dist', 'cli.js'),
    join(appDir, '..', '..', '..', '..', 'xerxes', 'src', 'cli.ts'), join(appDir, '..', '..', '..', '..', 'xerxes', 'dist', 'cli.js'),
    join(appDir, '..', 'runtime', 'cli.js'),
  ]
  const found = [...new Set(candidates)].find(existsSync)
  if (!found) throw new Error('Could not locate the Bun daemon entry. Set XERXES_TUI_BUN_DAEMON (or XERXES_BUN_DAEMON) to the runtime cli path.')
  return found
}

export const daemonArgv = (projectDir: string, socketPath: string, pidPath: string, env: Env): { binary: string; args: readonly string[] } => ({
  binary: bunBinaryOf(env),
  args: [daemonEntryOf(projectDir, env), 'daemon', '--project-dir', projectDir, '--socket', socketPath, '--pid-file', pidPath],
})

/** Launch the daemon detached; the child outlives this app by contract. */
export function launchDaemon(projectDir: string, socketPath: string, pidPath: string, env: Env, onStderr: (line: string) => void): ChildProcess {
  const { binary, args } = daemonArgv(projectDir, socketPath, pidPath, env)
  const child = spawn(binary, args, { stdio: ['ignore', 'ignore', 'pipe'], detached: true, env: env as NodeJS.ProcessEnv | undefined })
  child.unref()
  child.once('error', () => { /* connect polling surfaces the failure; stderr ring keeps the why */ })
  child.stderr?.setEncoding('utf8')
  child.stderr?.on('data', chunk => { for (const line of chunk.split('\n')) if (line) onStderr(line) })
  return child
}
