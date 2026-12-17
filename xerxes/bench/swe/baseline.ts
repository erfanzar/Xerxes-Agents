// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Throwaway baseline build of Xerxes for before/after comparisons: a detached git worktree at a
 * ref (default HEAD) with its own `bun install --frozen-lockfile`. Nothing is committed or staged;
 * `cleanup()` removes the worktree again. Git runs with hooks disabled and no inherited GIT_* env.
 */

import { rm } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { toolEnv } from './runner.js'
import type { CommandRunner } from './types.js'

export interface BaselineOptions {
  /** Repository root (the directory holding `.git`). */
  readonly repoRoot: string
  /** Where the worktree goes; must not exist yet. */
  readonly directory: string
  readonly ref?: string
  readonly runCommand: CommandRunner
  readonly bunExecutable?: string
  readonly homeDir?: string
}

export interface Baseline {
  readonly directory: string
  readonly ref: string
  /** xerxes/src/cli.ts inside the worktree. */
  readonly cliPath: string
  cleanup(): Promise<void>
}

const GIT = ['git', '-c', 'core.hooksPath=/dev/null']

export async function createBaselineWorktree(options: BaselineOptions): Promise<Baseline> {
  const repoRoot = resolve(options.repoRoot)
  const directory = resolve(options.directory)
  const ref = options.ref ?? 'HEAD'
  if (ref.startsWith('-')) throw new Error(`baseline ref must not start with "-": ${ref}`)
  const env = toolEnv(options.homeDir ?? process.env.HOME ?? '/tmp')
  const run = async (argv: readonly string[], cwd: string, timeoutMs: number): Promise<void> => {
    const result = await options.runCommand({ argv, cwd, env, timeoutMs })
    if (result.exitCode !== 0) throw new Error(`${argv.slice(0, 4).join(' ')} failed (exit ${result.exitCode}): ${result.stderr.trim().slice(0, 400)}`)
  }
  const cleanup = (): Promise<void> => removeBaselineWorktree({ repoRoot, directory, runCommand: options.runCommand, ...(options.homeDir === undefined ? {} : { homeDir: options.homeDir }) })
  await run([...GIT, '-C', repoRoot, 'worktree', 'add', '--detach', directory, ref], repoRoot, 300_000)
  try {
    await run([options.bunExecutable ?? process.execPath, 'install', '--frozen-lockfile'], directory, 600_000)
  } catch (error) {
    await cleanup()
    throw error
  }
  return { directory, ref, cliPath: join(directory, 'xerxes', 'src', 'cli.ts'), cleanup }
}

/** Remove a baseline worktree (also usable on its own, e.g. from the CLI after a crash). */
export async function removeBaselineWorktree(options: { readonly repoRoot: string; readonly directory: string; readonly runCommand: CommandRunner; readonly homeDir?: string }): Promise<void> {
  const repoRoot = resolve(options.repoRoot)
  const directory = resolve(options.directory)
  const env = toolEnv(options.homeDir ?? process.env.HOME ?? '/tmp')
  try {
    const result = await options.runCommand({ argv: [...GIT, '-C', repoRoot, 'worktree', 'remove', '--force', directory], cwd: repoRoot, env, timeoutMs: 120_000 })
    if (result.exitCode !== 0 && !/not a working tree|is not a working tree/i.test(result.stderr)) {
      throw new Error(`git worktree remove failed (exit ${result.exitCode}): ${result.stderr.trim().slice(0, 400)}`)
    }
  } finally {
    await rm(directory, { recursive: true, force: true })
    await options.runCommand({ argv: [...GIT, '-C', repoRoot, 'worktree', 'prune'], cwd: repoRoot, env, timeoutMs: 60_000 })
  }
}
