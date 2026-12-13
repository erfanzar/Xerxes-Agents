// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { optionalString, stringArray } from '../core/parse.js'
import type { ToolCall } from '../types/toolCalls.js'

export const PLUGIN_SUGGESTION_THRESHOLD = 3
export interface PluginSuggestion { readonly program: string; readonly pattern: string; readonly count: number; readonly example: string }

const SHELL_TOOLS = new Set(['Bash', 'ExecuteShell', 'shell'])
const FETCH_TOOLS = /^(?:web_?fetch|fetch|http_?request|WebFetch|WebScraper|web_extract)$/i
const MAX_EXAMPLE = 160
const programName = (v: string): string => v.split(/[\\/]/).at(-1) || v

/** Generalize an argument so calls differing only in ids, numbers, or queries group together. */
export function argumentShape(argument: string): string {
  if (/^[a-z][a-z0-9+.-]*:\/\//i.test(argument)) {
    try {
      const url = new URL(argument), first = url.pathname.split('/').filter(Boolean)[0]
      return `${url.protocol}//${url.host}/${first ? `${first.replace(/\d+/g, 'N')}/` : ''}…`
    } catch { /* not a URL */ }
  }
  return argument.includes('/') ? `${argument.split('/').slice(0, -1).join('/').replace(/\d+/g, 'N')}/…` : argument.replace(/\d+/g, 'N')
}

function commandOf(call: Pick<ToolCall, 'function'>): { program: string; args: string[]; example: string } | undefined {
  const { name, arguments: inputs = {} } = call.function
  if (name === 'exec_command') {
    const cmd = optionalString(inputs.cmd), args = stringArray(inputs.args)
    if (!cmd) return undefined
    const words = args.length ? [cmd, ...args] : cmd.split(/\s+/)
    return { program: programName(words[0]!), args: words.slice(1), example: words.join(' ') }
  }
  if (SHELL_TOOLS.has(name)) {
    const command = optionalString(inputs.command)
    if (!command) return undefined
    const words = command.split(/\s+/)
    return { program: programName(words[0]!), args: words.slice(1), example: command }
  }
  if (FETCH_TOOLS.test(name)) { const url = optionalString(inputs.url); return url ? { program: name, args: [url], example: `${name} ${url}` } : undefined }
  return undefined
}

/** Detect the most frequent repeated command shape in one turn at or above `threshold`. */
export function detectRepeatedCommand(calls: readonly Pick<ToolCall, 'function'>[], threshold = PLUGIN_SUGGESTION_THRESHOLD): PluginSuggestion | undefined {
  const groups = new Map<string, { program: string; pattern: string; count: number; example: string }>()
  for (const call of calls) {
    const command = commandOf(call)
    if (!command) continue
    const pattern = argumentShape(command.args.find(a => !a.startsWith('-')) ?? command.args[0] ?? '')
    const key = `${command.program}\0${pattern}`
    const group = groups.get(key) ?? { program: command.program, pattern, count: 0, example: command.example }
    group.count += 1; groups.set(key, group)
  }
  let best: PluginSuggestion | undefined
  for (const g of groups.values()) {
    if (g.count >= threshold && (!best || g.count > best.count)) best = { ...g, example: g.example.length > MAX_EXAMPLE ? `${g.example.slice(0, MAX_EXAMPLE - 1)}…` : g.example }
  }
  return best
}

export const pluginSuggestionMessage = (s: PluginSuggestion): string =>
  `This turn ran \`${s.program}${s.pattern ? ` ${s.pattern}` : ''}\` ${s.count} times (e.g. \`${s.example}\`). A plugin tool could do it in one call: run /plugin-creator and describe it. Nothing was created.`
