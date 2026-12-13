// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstatSync, realpathSync } from 'node:fs'
import { basename, dirname, isAbsolute, relative, resolve, sep } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'

export type CredentialEnvironment = Readonly<Record<string, string | undefined>>

export interface CredentialFileRegistryOptions {
  readonly baseDirectory: string
  readonly homeDirectory?: string
  readonly allowedRoots: readonly string[]
}

export class CredentialPathError extends ValidationError {
  constructor(candidate: string, allowedRoots: readonly string[], reason: string) {
    super('credentialPath', reason, candidate, { allowedRoots })
  }
}

export class CredentialFileRegistry {
  readonly allowedRoots: readonly string[]
  readonly baseDirectory: string
  readonly homeDirectory: string | undefined
  readonly #paths = new Set<string>()

  constructor(options: CredentialFileRegistryOptions) {
    if (options === null || typeof options !== 'object') {
      throw new ValidationError('credentialFileRegistry', 'requires explicit registry options', options)
    }
    this.homeDirectory = options.homeDirectory === undefined ? undefined : absDir(options.homeDirectory, 'homeDirectory', undefined)
    this.baseDirectory = absDir(options.baseDirectory, 'baseDirectory', this.homeDirectory)
    if (!Array.isArray(options.allowedRoots) || !options.allowedRoots.length) {
      throw new ValidationError('allowedRoots', 'must contain at least one absolute credential directory', options.allowedRoots)
    }
    this.allowedRoots = Object.freeze(options.allowedRoots.map((root, i) => absDir(root, `allowedRoots[${i}]`, this.homeDirectory)))
  }

  register(path: string): string {
    const resolved = this.#resolve(path)
    this.#paths.add(resolved)
    return resolved
  }

  unregister(path: string): boolean {
    const resolved = this.#safeResolve(path)
    return resolved !== undefined && this.#paths.delete(resolved)
  }

  allowedPaths(): string[] { return [...this.#paths].sort() }

  isAllowed(path: string): boolean {
    const resolved = this.#safeResolve(path)
    return resolved !== undefined && this.#paths.has(resolved)
  }

  clear(): void { this.#paths.clear() }

  #resolve(candidate: string): string {
    const expanded = expandExplicitHome(candidate, this.homeDirectory, 'credentialPath', this.allowedRoots)
    const lexical = isAbsolute(expanded) ? resolve(expanded) : resolve(this.baseDirectory, expanded)
    const physical = resolveExistingAncestor(lexical)
    if (!this.allowedRoots.some(root => isContained(resolveExistingAncestor(root), physical))) {
      throw new CredentialPathError(candidate, this.allowedRoots, `path ${JSON.stringify(candidate)} must remain inside a configured credential root`)
    }
    return lexical
  }

  #safeResolve(path: string): string | undefined {
    try { return this.#resolve(path) } catch (error) {
      if (error instanceof CredentialPathError) return undefined
      throw error
    }
  }
}

export function selectCredentialEnvironment(names: readonly string[], environment: CredentialEnvironment): Readonly<Record<string, string>> {
  if (!Array.isArray(names)) throw new ValidationError('credentialNames', 'must be an array of environment variable names', names)
  if (!isRecord(environment)) throw new ValidationError('credentialEnvironment', 'must be an explicit environment map', environment)
  const selected: Record<string, string> = {}
  for (const name of names) {
    if (typeof name !== 'string' || name.trim() === '' || name.includes('\0')) {
      throw new ValidationError('credentialName', 'must be a non-empty name without NUL bytes', name)
    }
    if (!Object.hasOwn(environment, name)) continue
    const value = environment[name]
    if (value === undefined) continue
    if (typeof value !== 'string') throw new ValidationError('credentialEnvironment', `value for ${name} must be a string`, value)
    Object.defineProperty(selected, name, { configurable: true, enumerable: true, value, writable: true })
  }
  return Object.freeze(selected)
}

function absDir(value: string, field: string, home: string | undefined): string {
  const expanded = expandExplicitHome(value, home, field, [])
  if (!isAbsolute(expanded)) throw new CredentialPathError(value, [], `${field} must be an absolute path`)
  return resolve(expanded)
}

function expandExplicitHome(value: string, home: string | undefined, field: string, roots: readonly string[]): string {
  if (typeof value !== 'string' || value.trim() === '' || value.includes('\0')) {
    throw new CredentialPathError(String(value), roots, `${field} must be a non-empty path without NUL bytes`)
  }
  if (value === '~' || value.startsWith('~/') || value.startsWith(`~${sep}`)) {
    if (home === undefined) throw new CredentialPathError(value, roots, `${field} uses ~ without an explicit homeDirectory`)
    return value === '~' ? home : resolve(home, value.slice(2))
  }
  if (value.startsWith('~')) throw new CredentialPathError(value, roots, `${field} supports only ~ or ~/ path expansion`)
  return value
}

function resolveExistingAncestor(candidate: string): string {
  let current = candidate
  const missing: string[] = []
  while (true) {
    try {
      lstatSync(current)
      return resolve(realpathSync(current), ...missing)
    } catch (error) {
      if (!(typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT')) {
        throw new CredentialPathError(candidate, [], `cannot resolve credential path: ${errorMessage(error)}`)
      }
      const parent = dirname(current)
      if (parent === current) throw new CredentialPathError(candidate, [], 'does not have an existing ancestor')
      missing.unshift(basename(current))
      current = parent
    }
  }
}

function isContained(root: string, candidate: string): boolean {
  const rel = relative(root, candidate)
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel))
}
