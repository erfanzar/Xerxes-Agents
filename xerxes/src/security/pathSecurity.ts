// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpath } from 'node:fs/promises'
import { isAbsolute, parse, relative, resolve, sep } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { WorkspacePathError, WorkspacePathResolver } from '../tools/pathSafety.js'

export class PathEscape extends ValidationError {
  constructor(workspace: string, candidate: string, reason?: string) {
    super('path', reason ?? `path ${JSON.stringify(candidate)} escapes workspace root ${workspace}`, candidate, { workspace })
  }
}

export async function resolveWithin(workspace: string, candidate: string): Promise<string> {
  const resolver = new WorkspacePathResolver(workspace)
  try { return await resolver.resolve(await rerootAbsolute(resolver.root, candidate)) }
  catch (error) {
    if (error instanceof WorkspacePathError) throw new PathEscape(workspace, candidate, error.message)
    throw error
  }
}

export async function safePath(workspace: string, candidate: string): Promise<string | undefined> {
  try { return await resolveWithin(workspace, candidate) }
  catch (error) { if (error instanceof PathEscape) return undefined; throw error }
}

async function rerootAbsolute(workspaceRoot: string, candidate: string): Promise<string> {
  if (!isAbsolute(candidate)) return candidate
  const resolved = resolve(candidate)
  let canonical: string | undefined
  try { canonical = await realpath(workspaceRoot) } catch { canonical = undefined }
  for (const root of canonical && canonical !== workspaceRoot ? [canonical, workspaceRoot] : [workspaceRoot]) {
    const rel = relative(root, resolved)
    if (rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))) return resolve(canonical ?? root, rel)
  }
  return relative(parse(candidate).root, candidate) || '.'
}
