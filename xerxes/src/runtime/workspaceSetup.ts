// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { WorkspacePathResolver } from '../tools/pathSafety.js'
import { executeCommand } from '../tools/processTools.js'

export interface WorkspaceSetup { command: string[]; timeoutMs: number }
export interface WorkspaceSetupResult {
  status: 'running' | 'completed' | 'failed'; command: string[]; startedAt: string
  finishedAt?: string; stdout?: string; stderr?: string; error?: string; truncated?: boolean
}

export async function loadWorkspaceSetup(repository: string, path = join(xerxesHome(), 'workspace-setup.json')): Promise<WorkspaceSetup | undefined> {
  const text = await readFile(path, 'utf8').catch(err => { if (isMissingFileError(err)) return null; throw err })
  if (text === null) return undefined
  if (Buffer.byteLength(text) > 65_536) throw new Error(`Workspace setup configuration exceeds 64 KiB: ${path}`)
  const doc: unknown = JSON.parse(text)
  if (!isRecord(doc)) throw new Error(`Workspace setup configuration must be an object: ${path}`)
  if (!isRecord(doc.workspaces)) throw new Error(`Workspace setup requires a workspaces map: ${path}`)
  const row = doc.workspaces[repository]
  if (row === undefined) return undefined
  if (!isRecord(row)) throw new Error(`Invalid workspace setup for ${repository}`)
  if (!Array.isArray(row.command) || !row.command.length || row.command.length > 64 || row.command.some(a => typeof a !== 'string' || a.includes('\0') || a.length > 8192)) {
    throw new Error('Workspace setup command must be a bounded argv array')
  }
  if (!row.command[0] || /[\s;&|`$<>]/.test(row.command[0])) throw new Error('Workspace setup requires one executable; pass arguments separately')
  const timeoutMs = row.timeout_ms ?? 120_000
  if (typeof timeoutMs !== 'number' || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 120_000) {
    throw new Error('Workspace setup timeout_ms must be between 1 and 120000')
  }
  return { command: [...row.command], timeoutMs }
}

export async function runWorkspaceSetup(setup: WorkspaceSetup, cwd: string, signal: AbortSignal | undefined, save: (result: WorkspaceSetupResult) => Promise<void>) {
  const initial: WorkspaceSetupResult = { status: 'running', command: setup.command, startedAt: new Date().toISOString() }
  await save(initial)
  let latest = initial
  try {
    const res = await executeCommand({ cmd: setup.command[0]!, args: setup.command.slice(1), timeout_ms: setup.timeoutMs, max_output_chars: 4000 }, new WorkspacePathResolver(cwd), signal)
    if (!('exitCode' in res)) throw new Error('Workspace setup unexpectedly backgrounded')
    const saved: WorkspaceSetupResult = { ...initial, status: res.exitCode === 0 && !res.timedOut ? 'completed' : 'failed', finishedAt: new Date().toISOString(), stdout: res.stdout, stderr: res.stderr, truncated: res.truncated }
    latest = saved
    if (saved.status === 'failed') saved.error = res.timedOut ? 'Workspace setup timed out' : `Workspace setup exited with code ${res.exitCode}`
    await save(saved)
    if (saved.error) throw new Error(saved.error)
  } catch (err) {
    await save({ ...latest, status: 'failed', finishedAt: new Date().toISOString(), error: String(err) })
    throw err
  }
}
