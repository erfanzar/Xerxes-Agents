// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, rmSync } from 'node:fs'
import { cp, mkdir, mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import { WorkspacePathResolver } from '../../src/tools/pathSafety.js'

function baseTempRoot(): string {
  return process.platform === 'win32' ? tmpdir() : (existsSync('/tmp') ? '/tmp' : tmpdir())
}

/** Create a canonicalized temporary directory (resolves macOS /var -> /private/var). */
export async function makeTempDir(prefix = 'xrx-test-'): Promise<string> {
  return realpath(await mkdtemp(join(baseTempRoot(), prefix)))
}

/** Run `body` inside an isolated temporary directory that is always removed afterward. */
export async function withTempDir<T>(
  body: (dir: string) => Promise<T> | T,
  prefix = 'xrx-test-',
): Promise<T> {
  const dir = await makeTempDir(prefix)
  try {
    return await body(dir)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

export interface TempWorkspaceContext {
  readonly dir: string
  readonly paths: WorkspacePathResolver
  readonly write: (relPath: string, content: string) => Promise<string>
}

/** Run `body` with an isolated directory, `WorkspacePathResolver`, and file writer. */
export async function withTempWorkspace<T>(
  body: (ctx: TempWorkspaceContext) => Promise<T>,
  prefix = 'xrx-ws-',
): Promise<T> {
  return withTempDir(async dir => {
    const paths = new WorkspacePathResolver(dir)
    const write = async (relPath: string, content: string): Promise<string> => {
      const target = join(dir, relPath)
      await mkdir(dirname(target), { recursive: true })
      await writeFile(target, content, 'utf8')
      return target
    }
    return body({ dir, paths, write })
  }, prefix)
}

/** Strip ambient GIT_* variables so fixture git commands never touch the enclosing repo. */
export function sanitizedGitEnv(extra?: Readonly<Record<string, string | undefined>>): Record<string, string> {
  const env: Record<string, string> = {}
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined && !key.startsWith('GIT_')) env[key] = value
  }
  if (extra) {
    for (const [key, value] of Object.entries(extra)) {
      if (value === undefined) delete env[key]
      else env[key] = value
    }
  }
  return env
}

/** Run git with hooks disabled and ambient GIT_* stripped. */
export async function runTestGit(
  cwd: string,
  args: readonly string[],
  env?: Readonly<Record<string, string | undefined>>,
): Promise<string> {
  const proc = Bun.spawn(
    [
      'git',
      '-c', 'core.hooksPath=/dev/null',
      '-c', 'user.name=Xerxes Test',
      '-c', 'user.email=test@example.invalid',
      '-c', 'commit.gpgsign=false',
      ...args,
    ],
    { cwd, env: sanitizedGitEnv(env), stdout: 'pipe', stderr: 'pipe' },
  )
  const [code, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ])
  if (code !== 0) throw new Error(`git ${args.join(' ')} failed (${code}): ${stderr.trim()}`)
  return stdout
}

let cachedTemplateRepo: Promise<string> | undefined
let cachedTemplateRepoPath: string | undefined

process.on('exit', () => {
  if (cachedTemplateRepoPath) {
    try { rmSync(cachedTemplateRepoPath, { recursive: true, force: true }) } catch { /* ignore */ }
  }
})

async function ensureTemplateGitRepo(): Promise<string> {
  if (!cachedTemplateRepo) {
    cachedTemplateRepo = (async () => {
      const dir = await makeTempDir('xrx-git-tpl-')
      cachedTemplateRepoPath = dir
      await runTestGit(dir, ['init', '-b', 'main'])
      await writeFile(join(dir, 'README.md'), 'fixture\n', 'utf8')
      await runTestGit(dir, ['add', 'README.md'])
      await runTestGit(dir, ['commit', '-m', 'init'])
      return dir
    })()
  }
  return cachedTemplateRepo
}

export interface TempGitRepoContext {
  readonly dir: string
  readonly git: (...args: string[]) => Promise<string>
  readonly write: (relPath: string, content: string) => Promise<string>
}

/**
 * Provision an isolated git repo by cloning a once-per-process template directory,
 * avoiding repeated `git init` + initial commit subprocesses across tests.
 */
export async function withTempGitRepo<T>(
  body: (ctx: TempGitRepoContext) => Promise<T>,
  options: { readonly files?: Readonly<Record<string, string>>; readonly commitMessage?: string; readonly prefix?: string } = {},
): Promise<T> {
  const template = await ensureTemplateGitRepo()
  return withTempDir(async dir => {
    await cp(template, dir, { recursive: true })
    const git = (...args: string[]) => runTestGit(dir, args)
    const write = async (relPath: string, content: string): Promise<string> => {
      const target = join(dir, relPath)
      await mkdir(dirname(target), { recursive: true })
      await writeFile(target, content, 'utf8')
      return target
    }
    if (options.files && Object.keys(options.files).length > 0) {
      for (const [rel, content] of Object.entries(options.files)) await write(rel, content)
      await git('add', '.')
      await git('commit', '-m', options.commitMessage ?? 'fixture files')
    }
    return body({ dir, git, write })
  }, options.prefix ?? 'xrx-git-')
}

/** Temporarily override `process.env` keys and restore exact prior state in `finally`. */
export async function withEnv<T>(
  overrides: Readonly<Record<string, string | undefined>>,
  body: () => Promise<T> | T,
): Promise<T> {
  const previous = new Map<string, string | undefined>()
  for (const [key, value] of Object.entries(overrides)) {
    previous.set(key, process.env[key])
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
  try {
    return await body()
  } finally {
    for (const [key, value] of previous) {
      if (value === undefined) delete process.env[key]
      else process.env[key] = value
    }
  }
}

/** Poll `predicate` until truthy or throw a clear timeout error. */
export async function waitUntil(
  predicate: () => boolean | Promise<boolean>,
  timeoutMs = 3_000,
  pollMs = 10,
  label = 'condition',
): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (await predicate()) return
    await Bun.sleep(pollMs)
  }
  if (await predicate()) return
  throw new Error(`Timed out waiting for ${label} after ${timeoutMs}ms`)
}

export interface Deferred<T> {
  readonly promise: Promise<T>
  readonly resolve: (value: T) => void
  readonly reject: (reason?: unknown) => void
}

/** Create an externally resolvable promise pair. */
export function deferred<T = void>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}
