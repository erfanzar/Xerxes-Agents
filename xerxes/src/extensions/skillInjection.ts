// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'

const INJECTION_PATTERN = /!`([^`\n]+)`/g
const MAX_INJECTIONS_PER_SKILL = 5
const INJECTION_TIMEOUT_MS = 10_000
const INJECTION_OUTPUT_CAP = 4 * 1024

export interface SkillExpansionOptions {
  readonly allowCommandExecution?: boolean; readonly args?: string; readonly cwd: string
  readonly run?: (command: string) => Promise<{ readonly code: number; readonly stdout: string; readonly stderr: string }>
  readonly timeoutMs?: number
}

export async function expandSkillInstructions(instructions: string, options: SkillExpansionOptions): Promise<string> {
  let expanded = substituteArguments(instructions, options.args)
  INJECTION_PATTERN.lastIndex = 0
  if (!INJECTION_PATTERN.test(expanded)) return expanded
  INJECTION_PATTERN.lastIndex = 0
  if (options.allowCommandExecution === false) {
    throw new Error('This project workflow uses shell preprocessing. Review it and run /skills trust <name> to enable command expansion.')
  }
  const run = options.run ?? defaultSkillCommandExecutor(options.cwd, options.timeoutMs ?? INJECTION_TIMEOUT_MS)
  const replacements: { readonly replacement: string; readonly span: string }[] = []
  let count = 0
  for (const match of expanded.matchAll(INJECTION_PATTERN)) {
    const span = match[0], command = (match[1] ?? '').trim()
    if (++count > MAX_INJECTIONS_PER_SKILL) {
      replacements.push({ replacement: `[skipped: more than ${MAX_INJECTIONS_PER_SKILL} command injections in one skill]`, span })
      continue
    }
    try {
      const { code, stdout, stderr } = await run(command)
      replacements.push({ span, replacement: code === 0 ? (stdout.trim() || '(no output)') : `[injected command failed: ${(stderr.trim() || `exit ${code}`).slice(0, 200)}]` })
    } catch (error) {
      replacements.push({ span, replacement: `[injected command failed: ${errorMessage(error).slice(0, 200)}]` })
    }
  }
  for (const { replacement, span } of replacements) expanded = expanded.replace(span, () => replacement)
  return expanded
}

export function substituteArguments(instructions: string, args?: string): string {
  if (!/\$(?:ARGUMENTS|\{ARGUMENTS\}|\d)/.test(instructions)) return instructions
  const words = (args ?? '').split(/\s+/).filter(Boolean)
  return instructions
    .replace(/\$\{ARGUMENTS\}|\$ARGUMENTS/g, () => args ?? '')
    .replace(/\$(\d)/g, (whole, digit: string) => words[Number(digit)] ?? whole)
}

function defaultSkillCommandExecutor(cwd: string, timeoutMs: number): NonNullable<SkillExpansionOptions['run']> {
  return async command => {
    const grouped = process.platform !== 'win32'
    const proc = Bun.spawn(grouped ? ['/bin/sh', '-c', command] : ['cmd.exe', '/d', '/s', '/c', command], {
      cwd, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', ...(grouped ? { detached: true } : {}),
    })
    const stdoutText = new Response(proc.stdout).text(), stderrText = new Response(proc.stderr).text()
    const killErrors: string[] = []
    const signal = (name: 'SIGTERM' | 'SIGKILL') => {
      try { if (grouped) process.kill(-proc.pid, name); else proc.kill(name) }
      catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ESRCH') killErrors.push(String(error)) }
    }
    const timedOutError = () => new Error(`timed out after ${timeoutMs}ms${killErrors.length ? '; cleanup: ' + killErrors.join('; ') : ''}`)
    let timedOut = false, timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => {
        timedOut = true; signal('SIGTERM')
        timer = setTimeout(() => {
          signal('SIGKILL'); void proc.stdout.cancel().catch(() => undefined); void proc.stderr.cancel().catch(() => undefined); reject(timedOutError())
        }, 200)
        timer.unref?.()
      }, timeoutMs)
      timer.unref?.()
    })
    try {
      const [stdout, stderr, code] = await Promise.race([Promise.all([stdoutText, stderrText, proc.exited]), timeout])
      if (timedOut) throw timedOutError()
      return { code, stdout: stdout.length > INJECTION_OUTPUT_CAP ? `${stdout.slice(0, INJECTION_OUTPUT_CAP)}\n… (truncated)` : stdout, stderr }
    } finally { clearTimeout(timer) }
  }
}
