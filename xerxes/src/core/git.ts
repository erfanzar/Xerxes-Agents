// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const GIT_NO_HOOKS_ARGS = ['-c', 'core.hooksPath=/dev/null'] as const

export interface GitRunOptions { readonly allowNonZero?: boolean; readonly cwd: string; readonly env?: Readonly<Record<string, string>>; readonly timeoutMs?: number }
export interface GitRunResult { readonly exitCode: number; readonly stderr: string; readonly stdout: string }

export function sanitizedGitEnv(base: NodeJS.ProcessEnv = process.env, extra?: Readonly<Record<string, string>>): Record<string, string> {
  const env: Record<string, string> = {}
  for (const [k, v] of Object.entries(base)) if (v !== undefined && !k.startsWith('GIT_')) env[k] = v
  env.GIT_TERMINAL_PROMPT = '0'
  if (extra) Object.assign(env, extra)
  return env
}

export async function runGit(args: readonly string[], options: GitRunOptions): Promise<GitRunResult> {
  const proc = Bun.spawn(['git', ...GIT_NO_HOOKS_ARGS, ...args], { cwd: options.cwd, env: sanitizedGitEnv(process.env, options.env), stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  let timer: ReturnType<typeof setTimeout> | undefined, timedOut = false
  if (options.timeoutMs !== undefined && options.timeoutMs > 0) {
    timer = setTimeout(() => { timedOut = true; try { proc.kill() } catch { /* ignore */ } }, options.timeoutMs)
    timer.unref?.()
  }
  try {
    const [stdout, stderr, exitCode] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited])
    if (timedOut) throw new Error(`git ${args[0] ?? ''} timed out after ${options.timeoutMs}ms`)
    if (exitCode !== 0 && !options.allowNonZero) throw new Error(stderr.trim() || `git ${args[0] ?? ''} failed with exit code ${exitCode}`)
    return { exitCode, stdout, stderr }
  } finally { if (timer !== undefined) clearTimeout(timer) }
}

export function runGitSync(args: readonly string[], options: GitRunOptions): GitRunResult {
  const res = Bun.spawnSync(['git', ...GIT_NO_HOOKS_ARGS, ...args], {
    cwd: options.cwd, env: sanitizedGitEnv(process.env, options.env), stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
    ...(options.timeoutMs !== undefined && options.timeoutMs > 0 ? { timeout: options.timeoutMs } : {}),
  })
  const stdout = Buffer.from(res.stdout).toString('utf8'), stderr = Buffer.from(res.stderr).toString('utf8')
  if (res.exitCode !== 0 && !options.allowNonZero) throw new Error(stderr.trim() || `git ${args[0] ?? ''} failed with exit code ${res.exitCode}`)
  return { exitCode: res.exitCode, stdout, stderr }
}
