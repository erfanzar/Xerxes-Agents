// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from './definitions.js'
import type { ToolDefinition } from '../types/toolCalls.js'

export const PLUGIN_TOOL_PREFIX = 'plugin_'
export const PLUGIN_TOOL_PATTERN = `${PLUGIN_TOOL_PREFIX}*`
export const PLUGIN_MANAGE_TOOL_NAME = 'PluginManageTool'

export const isPluginToolName = (name: string): boolean => name.startsWith(PLUGIN_TOOL_PREFIX)

export const toolPatternMatches = (pattern: string, name: string): boolean =>
  pattern.length > 1 && pattern.endsWith('*') ? name.startsWith(pattern.slice(0, -1)) : pattern === name

export function toolListAdmits(list: Iterable<string>, name: string): boolean {
  for (const pattern of list) if (toolPatternMatches(pattern, name)) return true
  return false
}

/** Swap the plugin tools (or another live family, by `matches`) in `current` for the ones registered now. */
export function withPluginTools(
  current: readonly ToolDefinition[] | undefined,
  plugins: readonly ToolDefinition[],
  matches: (name: string) => boolean = isPluginToolName,
): readonly ToolDefinition[] | undefined {
  const byName = (a: ToolDefinition, b: ToolDefinition) => a.function.name.localeCompare(b.function.name)
  const existing = (current ?? []).filter(t => matches(t.function.name)).sort(byName)
  const next = plugins.filter(t => matches(t.function.name)).sort(byName)
  if (JSON.stringify(existing) === JSON.stringify(next)) return current
  return [...(current ?? []).filter(t => !matches(t.function.name)), ...next]
}

const PLUGIN_TOOL_AGENTS = ['default', 'creator', 'plugin-creator', 'coder', 'tester', 'objective', 'general-purpose']
const PLUGIN_MANAGER_AGENTS = new Set(['default', 'creator', 'plugin-creator'])

export function addPluginToolsToBuiltinAgents(definitions: Map<string, AgentDefinition>, options: { readonly manage?: boolean } = {}): void {
  for (const name of PLUGIN_TOOL_AGENTS) {
    const def = definitions.get(name)
    if (def?.source !== 'built-in') continue
    const extra = [PLUGIN_TOOL_PATTERN, ...(options.manage && PLUGIN_MANAGER_AGENTS.has(name) ? [PLUGIN_MANAGE_TOOL_NAME] : [])]
    definitions.set(name, {
      ...def,
      tools: def.tools.length ? [...new Set([...def.tools, ...extra])] : def.tools,
      allowedTools: def.allowedTools === null ? null : [...new Set([...def.allowedTools, ...extra])],
    })
  }
}
