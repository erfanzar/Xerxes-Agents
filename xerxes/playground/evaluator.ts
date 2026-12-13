// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath } from 'node:fs/promises'
import { isAbsolute, relative, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'

import { errorMessage, positiveInteger, requiredDirectory } from './cliCommon.js'

const DEFAULT_TIMEOUT_MS = 30_000

export interface WorkspaceModuleInvocation {
  readonly args: readonly unknown[]
  readonly exportName: string
  readonly modulePath: string
  readonly workspaceDirectory: string
}

export interface WorkspaceModuleEvaluator {
  invoke(invocation: WorkspaceModuleInvocation): Promise<unknown>
}

export interface BunWorkspaceModuleEvaluatorOptions {
  readonly executable?: string
  readonly timeoutMs?: number
}

/** Evaluate agent-authored TypeScript in a direct, shell-free Bun child process. */
export class BunWorkspaceModuleEvaluator implements WorkspaceModuleEvaluator {
  private readonly executable: string
  private readonly timeoutMs: number

  constructor(options: BunWorkspaceModuleEvaluatorOptions = {}) {
    this.executable = options.executable ?? process.execPath
    this.timeoutMs = positiveInteger(options.timeoutMs ?? DEFAULT_TIMEOUT_MS, 'timeoutMs')
  }

  async invoke(invocation: WorkspaceModuleInvocation): Promise<unknown> {
    const workspaceDirectory = requiredDirectory(invocation.workspaceDirectory, 'workspaceDirectory')
    const trimmedPath = invocation.modulePath.trim()
    if (!trimmedPath) throw new Error('modulePath must not be empty')
    const lexicalModulePath = resolve(workspaceDirectory, trimmedPath)
    assertInsideDirectory(workspaceDirectory, lexicalModulePath, invocation.modulePath)
    const [realWorkspace, realModule] = await Promise.all([realpath(workspaceDirectory), realpath(lexicalModulePath)])
    assertInsideDirectory(realWorkspace, realModule, invocation.modulePath)
    const exportName = invocation.exportName.trim()
    if (!/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(exportName)) throw new Error('exportName must be a JavaScript identifier')

    const marker = `__XERXES_EVAL_${crypto.randomUUID()}__`
    const child = Bun.spawn({
      cmd: [this.executable, '--eval', EVALUATOR_PROGRAM, pathToFileURL(realModule).href, exportName, JSON.stringify(invocation.args), marker],
      cwd: realWorkspace, stderr: 'pipe', stdin: 'ignore', stdout: 'pipe',
    })
    const stdoutPromise = new Response(child.stdout).text().catch(() => '')
    const stderrPromise = new Response(child.stderr).text().catch(() => '')
    const exitCode = await raceTimeout(child.exited, this.timeoutMs, undefined)
    if (exitCode === undefined) {
      child.kill('SIGKILL')
      await raceTimeout(Promise.all([child.exited, stdoutPromise, stderrPromise]).catch(() => undefined), 250, undefined)
      throw new Error(`behavioral evaluator timed out after ${this.timeoutMs}ms`)
    }
    const [stdout, stderr] = await raceTimeout(Promise.all([stdoutPromise, stderrPromise]), 250, ['', ''] as const)
    if (exitCode !== 0) {
      const detail = stderr.trim().split('\n').at(-1)?.slice(0, 240) ?? ''
      throw new Error(`behavioral evaluator failed: ${detail || `exit ${exitCode}`}`)
    }
    return parseEnvelope(stdout, marker)
  }
}

const EVALUATOR_PROGRAM = `
const [moduleUrl, exportName, encodedArgs, marker] = Bun.argv.slice(1)
const mod = await import(moduleUrl)
const fn = mod[exportName]
if (typeof fn !== 'function') throw new Error('missing function export: ' + exportName)
const value = await fn(...JSON.parse(encodedArgs))
const envelope = value === undefined ? { ok: true } : { ok: true, value }
process.stdout.write('\\n' + marker + JSON.stringify(envelope) + marker + '\\n')
`

async function raceTimeout<T, F>(promise: Promise<T>, ms: number, fallback: F): Promise<T | F> {
  let timeout: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([promise, new Promise<F>(r => { timeout = setTimeout(() => r(fallback), ms) })])
  } finally { if (timeout !== undefined) clearTimeout(timeout) }
}

function parseEnvelope(stdout: string, marker: string): unknown {
  const start = stdout.lastIndexOf(marker)
  const beforeEnd = start > 0 ? stdout.lastIndexOf(marker, start - 1) : -1
  const payload = beforeEnd >= 0 ? stdout.slice(beforeEnd + marker.length, start) : stdout
  try {
    const parsed: unknown = JSON.parse(payload)
    if (typeof parsed !== 'object' || parsed === null || !('ok' in parsed) || parsed.ok !== true) throw new Error('missing result envelope')
    return 'value' in parsed ? parsed.value : undefined
  } catch (error) {
    throw new Error(`behavioral evaluator returned invalid JSON: ${errorMessage(error)}`)
  }
}

function assertInsideDirectory(workspaceDirectory: string, candidate: string, originalPath: string): void {
  const rel = relative(workspaceDirectory, candidate)
  if (rel === '' || rel === '..' || rel.startsWith(`..${sep}`) || rel.startsWith('../') || isAbsolute(rel)) {
    throw new Error(`modulePath must remain inside the workspace: ${originalPath}`)
  }
}
