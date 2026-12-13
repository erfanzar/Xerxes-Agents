// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { isAbsolute, resolve, sep } from 'node:path'

import { xerxesHome } from '../daemon/paths.js'

export { xerxesHome }
export const XERXES_HOME_ENV = 'XERXES_HOME'

export const xerxesSubdir = (...parts: string[]): string => xerxesSubdirFor(process.env, ...parts)
export const xerxesSubdirFor = (environment: Record<string, string | undefined>, ...parts: string[]): string => resolveSubdir(xerxesHome(environment), parts)
export const agentsHome = (home = homedir()): string => resolve(home, '.agents')
export const agentsSubdir = (...parts: string[]): string => agentsSubdirFor(homedir(), ...parts)
export const agentsSubdirFor = (home: string, ...parts: string[]): string => resolveSubdir(agentsHome(home), parts)

function resolveSubdir(base: string, parts: readonly string[]): string {
  const resolvedBase = resolve(base)
  for (const part of parts) {
    if (typeof part !== 'string' || !part.length) throw new TypeError(`path segments must be non-empty strings, received: ${String(part)}`)
    if (isAbsolute(part) || part.split(/[\\/]/).includes('..')) throw new Error(`unsafe path segment '${part}': segments must stay below ${resolvedBase}`)
  }
  const resolved = resolve(resolvedBase, ...parts)
  if (resolved !== resolvedBase && !resolved.startsWith(resolvedBase + sep)) {
    throw new Error(`resolved path '${resolved}' escapes the base directory ${resolvedBase}`)
  }
  return resolved
}
