// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyFile, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import type { Dirent } from 'node:fs'

import { requiredDirectory, safeChildPath } from './cliCommon.js'

const OWNER_FILE = '.evaluation-owner.json'
const PROFILE_FILE = 'profiles.json'
const RUN_PREFIX = 'run-'

export interface EvaluationIsolationOptions {
  readonly rootDirectory: string
  readonly profileSourceDirectory?: string
  readonly runId?: string
}

export interface EvaluationIsolation {
  readonly homeDirectory: string
  readonly runDirectory: string
  readonly runId: string
  readonly workspaceDirectory: string
  cleanup(): Promise<void>
}

interface OwnerRecord { readonly pid: number }

const childPath = (parent: string, child: string): string => safeChildPath(parent, child, 'unsafe child path')
const isNodeError = (error: unknown, code: string): boolean => typeof error === 'object' && error !== null && 'code' in error && error.code === code

/** Create a private home and workspace without mutating process environment. */
export async function createEvaluationIsolation(options: EvaluationIsolationOptions): Promise<EvaluationIsolation> {
  const rootDirectory = requiredDirectory(options.rootDirectory, 'rootDirectory')
  await mkdir(rootDirectory, { recursive: true })
  await sweepStaleEvaluationRuns(rootDirectory)

  const runId = options.runId === undefined ? `${RUN_PREFIX}${process.pid}-${crypto.randomUUID()}` : validateRunId(options.runId)
  const runDirectory = childPath(rootDirectory, runId)
  const existingOwner = await readOwner(runDirectory)
  if (existingOwner !== undefined && processIsAlive(existingOwner.pid)) {
    throw new Error(`evaluation run ${runId} is still owned by process ${existingOwner.pid}`)
  }
  await rm(runDirectory, { force: true, recursive: true })
  await mkdir(runDirectory, { recursive: true })

  const homeDirectory = childPath(runDirectory, 'home')
  const workspaceDirectory = childPath(runDirectory, 'workspace')
  await Promise.all([
    mkdir(homeDirectory, { recursive: true }),
    mkdir(workspaceDirectory, { recursive: true }),
    writeFile(childPath(runDirectory, OWNER_FILE), `${JSON.stringify({ pid: process.pid })}\n`, 'utf8'),
  ])

  if (options.profileSourceDirectory !== undefined) {
    const source = requiredDirectory(options.profileSourceDirectory, 'profileSourceDirectory')
    try { await copyFile(childPath(source, PROFILE_FILE), childPath(homeDirectory, PROFILE_FILE)) }
    catch (error) { if (!isNodeError(error, 'ENOENT')) throw error }
  }

  return { homeDirectory, runDirectory, runId, workspaceDirectory, cleanup: () => rm(runDirectory, { force: true, recursive: true }) }
}

/** Remove abandoned evaluation directories whose recorded owner is gone. */
export async function sweepStaleEvaluationRuns(rootDirectory: string): Promise<void> {
  const resolvedRoot = requiredDirectory(rootDirectory, 'rootDirectory')
  let entries: Dirent<string>[]
  try { entries = await readdir(resolvedRoot, { encoding: 'utf8', withFileTypes: true }) }
  catch (error) { if (isNodeError(error, 'ENOENT')) return; throw error }

  await Promise.all(entries
    .filter(e => (e.isDirectory() || e.isSymbolicLink()) && e.name.startsWith(RUN_PREFIX))
    .map(async entry => {
      const runDirectory = childPath(resolvedRoot, entry.name)
      if (entry.isSymbolicLink()) { await rm(runDirectory, { force: true }); return }
      const owner = await readOwner(runDirectory)
      if (owner !== undefined && processIsAlive(owner.pid)) return
      await rm(runDirectory, { force: true, recursive: true })
    }))
}

/** Return whether an OS process still owns a run directory. */
export function processIsAlive(pid: number): boolean {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false
  try { process.kill(pid, 0); return true }
  catch (error) {
    if (isNodeError(error, 'EPERM') || isNodeError(error, 'EACCES')) return true
    if (isNodeError(error, 'ESRCH')) return false
    throw error
  }
}

async function readOwner(runDirectory: string): Promise<OwnerRecord | undefined> {
  try {
    const parsed: unknown = JSON.parse(await readFile(childPath(runDirectory, OWNER_FILE), 'utf8'))
    return typeof parsed === 'object' && parsed !== null && 'pid' in parsed && typeof parsed.pid === 'number' ? parsed as OwnerRecord : undefined
  } catch (error) {
    if (isNodeError(error, 'ENOENT') || error instanceof SyntaxError) return undefined
    throw error
  }
}

function validateRunId(value: string): string {
  if (!/^run-[A-Za-z0-9][A-Za-z0-9._-]*$/.test(value)) {
    throw new Error('runId must begin with "run-" and contain only letters, digits, dot, underscore, or dash')
  }
  return value
}
