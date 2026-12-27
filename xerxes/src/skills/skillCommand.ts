// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmod, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { delimiter, join, resolve } from 'node:path'

export interface SkillCommandOptions {
  readonly home: string; readonly env: Record<string, string | undefined>; readonly platform: NodeJS.Platform
  /** The Bun program and the Xerxes entry file this process runs from. */
  readonly bun: string; readonly entry: string
  readonly which?: (name: string, path: string) => string | null
}

const shellQuote = (value: string): string => `'${value.replaceAll("'", `'\\''`)}'`

/** The script's text. It passes on `xerxes skill …` only, so a skill's shell command cannot reach the rest of the CLI. */
export function skillCommandScript(bun: string, entry: string, platform: NodeJS.Platform): string {
  if (platform === 'win32') {
    return ['@echo off', 'if /i not "%~1"=="skill" (echo Only "xerxes skill" is available here. 1>&2 & exit /b 2)', `"${bun}" "${entry}" %*`, ''].join('\r\n')
  }
  return ['#!/bin/sh', '# Written by Xerxes so that skills can run their own commands.',
    'if [ "$1" != skill ]; then echo \'Only "xerxes skill" is available here.\' >&2; exit 2; fi', `exec ${shellQuote(bun)} ${shellQuote(entry)} "$@"`, ''].join('\n')
}

/**
 * Skills tell the agent to run `xerxes skill …`. The desktop app ships Xerxes inside itself and installs no command, so
 * those lines failed with "command not found". When the search path has no `xerxes`, write one under the Xerxes home and
 * add its folder last on this process's path, which every command the agent runs inherits.
 */
export async function provideSkillCommand(options: SkillCommandOptions): Promise<string | undefined> {
  const { env, platform } = options, which = options.which ?? ((name, path) => Bun.which(name, { PATH: path }))
  const folder = join(options.home, 'bin'), file = join(folder, platform === 'win32' ? 'xerxes.cmd' : 'xerxes')
  const found = which('xerxes', env.PATH ?? '')
  if (found !== null && resolve(found) !== resolve(file)) return undefined
  if (!await Bun.file(options.entry).exists()) throw new Error(`there is no Xerxes at ${options.entry}`)
  const script = skillCommandScript(options.bun, options.entry, platform)
  if (await readFile(file, 'utf8').catch(() => undefined) !== script) {
    await mkdir(folder, { recursive: true })
    const draft = `${file}.${crypto.randomUUID()}.tmp`
    await writeFile(draft, script, { mode: 0o755 })
    if (platform !== 'win32') await chmod(draft, 0o755)
    await rename(draft, file)
  }
  const parts = (env.PATH ?? '').split(delimiter).filter(Boolean)
  if (!parts.includes(folder)) env.PATH = [...parts, folder].join(delimiter)
  return file
}
