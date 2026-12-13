// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { delimiter, join } from 'node:path'

type Environment = Readonly<Record<string, string | undefined>>

export function engineSearchPath(environment: Environment = process.env): string {
  const home = environment.HOME?.trim() || homedir()
  const extra = ['/opt/homebrew/bin', '/usr/local/bin', join(home, '.local', 'bin'), join(home, '.lmstudio', 'bin')]
  return [...new Set([...(environment.PATH ?? '').split(delimiter), ...extra].filter(Boolean))].join(delimiter)
}

export const whichEngine = (name: string, environment: Environment = process.env): string | undefined =>
  Bun.which(name, { PATH: engineSearchPath(environment) }) ?? undefined
