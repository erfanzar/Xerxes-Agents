// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../core/parse.js'

export type OutputFormat = 'json' | 'stream-json' | 'text'

export interface CommandResult {
  readonly ok: boolean
  readonly message?: string
  readonly error?: string
}

export const okResult = (message?: string): CommandResult => (message === undefined ? { ok: true } : { ok: true, message })
export const errResult = (error: unknown): CommandResult => ({ ok: false, error: errorMessage(error) })
export const formatKvLines = (entries: readonly (readonly [string, unknown])[]): string =>
  entries.map(([key, value]) => `${key}: ${String(value)}`).join('\n')

export function parseValueOptions(
  args: readonly string[],
  command: string,
  valueFlags: readonly string[],
): ReadonlyMap<string, string> {
  const known = new Set(valueFlags)
  const values = new Map<string, string>()
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    if (!arg.startsWith('-')) throw new Error(`Unexpected ${command} argument: ${arg}`)
    if (!known.has(arg)) throw new Error(`Unknown ${command} option: ${arg}`)
    const value = args[i + 1]
    if (value === undefined || value.startsWith('-')) throw new Error(`${command} option ${arg} requires a value`)
    values.set(arg, value)
    i += 1
  }
  return values
}

function extractOption(
  args: readonly string[],
  flag: string,
  onValue: (value: string | undefined, inline: boolean) => void,
): string[] {
  const prefix = `${flag}=`
  const rest: string[] = []
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === undefined) continue
    if (arg === flag) {
      onValue(args[i + 1], false)
      i += 1
    } else if (arg.startsWith(prefix)) {
      onValue(arg.slice(prefix.length), true)
    } else {
      rest.push(arg)
    }
  }
  return rest
}

export function extractAgentOption(
  args: readonly string[],
): { readonly agent: string | undefined; readonly rest: string[] } {
  let agent: string | undefined
  const rest = extractOption(args, '--agent', (value, inline) => {
    if (value === undefined || (!inline && value.startsWith('-')) || (inline && !value)) {
      throw new Error('The --agent option requires an agent name or file path')
    }
    agent = value
  })
  return { agent, rest }
}

export function extractOutputFormatOption(
  args: readonly string[],
): { readonly format: OutputFormat; readonly rest: string[] } {
  let format: OutputFormat = 'text'
  const rest = extractOption(args, '--output-format', value => {
    if (value === undefined) throw new Error('The --output-format option requires a value (text, json, or stream-json)')
    if (value !== 'text' && value !== 'json' && value !== 'stream-json') {
      throw new Error(`Unknown --output-format '${value}' (expected text, json, or stream-json)`)
    }
    format = value
  })
  return { format, rest }
}
