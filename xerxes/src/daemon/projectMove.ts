// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync } from 'node:fs'
import { sep } from 'node:path'
import { factoryDigest } from './factoryWorkflow.js'

const isRecord = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === 'object' && !Array.isArray(value)

/** False when the folder is gone, or something that is not a folder took its place. */
export function isFolder(path: string): boolean {
  try { return statSync(path).isDirectory() } catch { return false }
}

export const PROJECT_MISSING_CODE = 'project-missing'
export const projectMissingMessage = (cwd: string): string => `This thread's folder is missing: ${cwd}. It may have been renamed or moved.`

/** Where `path` is after its project moved, or undefined when it was never inside that project. */
export function movedPath(path: string, from: string, to: string): string | undefined {
  if (path === from) return to
  return path.startsWith(`${from}${sep}`) ? `${to}${path.slice(from.length)}` : undefined
}

/** The parts of a thread's metadata that name its project folder. */
export function movedMetadata(metadata: Readonly<Record<string, unknown>>, from: string, to: string): Record<string, unknown> {
  const next: Record<string, unknown> = { ...metadata }
  const root = typeof next.project_root === 'string' ? movedPath(next.project_root, from, to) : undefined
  if (root) next.project_root = root
  const binding = next.acp_binding
  const cwd = isRecord(binding) && typeof binding.cwd === 'string' ? movedPath(binding.cwd, from, to) : undefined
  if (isRecord(binding) && cwd) next.acp_binding = { ...binding, cwd }
  return next
}

/** A Darius job names its project too, and will not continue in any other. */
export function movedExtra<T extends Readonly<Record<string, unknown>>>(extra: T, from: string, to: string): T {
  const job = extra.factory_v1
  if (!isRecord(job) || typeof job.route !== 'string') return extra
  let parts: unknown
  try { parts = JSON.parse(job.route) } catch { return extra }
  const cwd = Array.isArray(parts) && typeof parts[0] === 'string' ? movedPath(parts[0], from, to) : undefined
  if (!cwd || !Array.isArray(parts)) return extra
  const route = JSON.stringify([cwd, ...parts.slice(1)]), run = job.run
  const next = isRecord(run) && isRecord(run.workflow) ? { ...run, workflow: { ...run.workflow, binding: factoryDigest(route) } } : run
  return { ...extra, factory_v1: { ...job, route, run: next } }
}
