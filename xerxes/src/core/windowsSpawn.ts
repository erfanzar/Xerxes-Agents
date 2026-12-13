// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { XerxesError } from './errors.js'
import { isWindows } from './hostPlatform.js'

const BATCH_EXTENSIONS = ['.cmd', '.bat'] as const
const UNREPRESENTABLE_IN_CMD = /[%\r\n\0]/

export class WindowsSpawnError extends XerxesError {}

export interface SpawnPlan {
  readonly argv: string[]
  readonly windowsVerbatimArguments?: true
}

export interface PlanSpawnOptions {
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly platform?: NodeJS.Platform
  readonly which?: (command: string) => string | null
}

export const isBatchScript = (resolvedPath: string): boolean => {
  const lowered = resolvedPath.toLowerCase()
  return BATCH_EXTENSIONS.some(ext => lowered.endsWith(ext))
}

function quoteForCmd(argument: string): string {
  if (UNREPRESENTABLE_IN_CMD.test(argument)) {
    throw new WindowsSpawnError('argument cannot be passed to a Windows .cmd/.bat command safely: it contains a percent sign, newline, or null byte', { argument })
  }
  return `"${argument.replaceAll('"', '""')}"`
}

export function planSpawn(command: string, args: readonly string[] = [], options: PlanSpawnOptions = {}): SpawnPlan {
  const platform = options.platform ?? process.platform
  if (!isWindows(platform)) return { argv: [command, ...args] }
  const resolved = (options.which ?? (name => Bun.which(name)))(command) ?? command
  if (!isBatchScript(resolved)) return { argv: [resolved, ...args] }
  const comspec = (options.env ?? process.env).COMSPEC?.trim() || 'cmd.exe'
  return { argv: [comspec, '/d', '/s', '/c', `"${[resolved, ...args].map(quoteForCmd).join(' ')}"`], windowsVerbatimArguments: true }
}
