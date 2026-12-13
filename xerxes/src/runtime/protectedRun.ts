// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import type { ToolDefinition } from '../types/toolCalls.js'

export const PROTECTED_RUN_ENV = 'XERXES_PROTECTED_RUN'

const TRUE_WORDS = new Set(['1', 'true', 'yes', 'on'])
const FALSE_WORDS = new Set(['0', 'false', 'no', 'off'])
const SHELL_TOOLS: ReadonlySet<string> = new Set(['exec_command', 'executeshell', 'bash', 'shell', 'run_command', 'write_stdin', 'check_command', 'kill_command', 'list_commands'])
const PRIVILEGED_TOOLS: ReadonlySet<string> = new Set(['pluginmanagetool', 'computer_use'])

/** Resolve whether a protected run is requested: flag, XERXES_PROTECTED_RUN, runtime.protected_run, or false. */
export function parseProtectedRunConfig(runtime: Record<string, unknown>, env: Record<string, string | undefined>, flag?: boolean): boolean {
  if (flag !== undefined) return flag
  const fromEnv = env[PROTECTED_RUN_ENV]?.trim().toLowerCase()
  if (fromEnv) {
    if (TRUE_WORDS.has(fromEnv)) return true
    if (FALSE_WORDS.has(fromEnv)) return false
    throw new ValidationError(PROTECTED_RUN_ENV, 'must be one of 1, true, yes, on, 0, false, no, off', fromEnv)
  }
  const fromFile = runtime['protected_run']
  if (fromFile === undefined || fromFile === null) return false
  if (typeof fromFile !== 'boolean') throw new ValidationError('protected_run', 'must be a boolean', fromFile)
  return fromFile
}

export function protectedRunExclusion(name: string): 'shell' | 'mcp' | 'plugin' | 'privileged' | undefined {
  const lower = name.toLowerCase()
  if (SHELL_TOOLS.has(lower) || lower.startsWith('pty_')) return 'shell'
  if (lower.startsWith('mcp__') || lower.startsWith('mcp_')) return 'mcp'
  if (lower.startsWith('plugin_')) return 'plugin'
  if (PRIVILEGED_TOOLS.has(lower)) return 'privileged'
  return undefined
}

export function filterProtectedTools<T extends ToolDefinition>(definitions: readonly T[]): { readonly kept: T[]; readonly removed: T[] } {
  const kept: T[] = [], removed: T[] = []
  for (const d of definitions) (protectedRunExclusion(d.function.name) === undefined ? kept : removed).push(d)
  return { kept, removed }
}
