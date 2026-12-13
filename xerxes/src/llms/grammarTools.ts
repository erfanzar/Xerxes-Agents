// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ProviderError, ValidationError } from '../core/errors.js'
import { isJsonObject, type JsonObject, type ToolDefinition } from '../types/toolCalls.js'

export type GrammarFormat = 'openai_lark' | 'openai_regex'
export interface GrammarConstrainedSampling { readonly type: 'grammar'; readonly variants: Partial<Record<GrammarFormat, string>> }
export interface ResolvedGrammar { readonly definition: string; readonly inputProperty: string; readonly syntax: 'lark' | 'regex' }
export interface GrammarInputAccumulator { closed: boolean; input: string; started: boolean }

export function resolveGrammar(tool: ToolDefinition, supportsGrammarTools: boolean): ResolvedGrammar | undefined {
  const sampling = tool.constrainedSampling
  if (!supportsGrammarTools || sampling === false || sampling === undefined || sampling.type !== 'grammar') return undefined
  const syntax = sampling.variants.openai_lark ? 'lark' as const : sampling.variants.openai_regex ? 'regex' as const : undefined
  const definition = sampling.variants.openai_lark ?? sampling.variants.openai_regex
  if (!syntax || !definition) {
    throw new ValidationError('constrained_sampling', `tool "${tool.function.name}" cannot use grammar constrained sampling: no supported grammar variant was provided`, { tool: tool.function.name })
  }
  return { definition, inputProperty: inferGrammarInputProperty(tool), syntax }
}

export function inferGrammarInputProperty(tool: ToolDefinition): string {
  const params = tool.function.parameters
  const req = Array.isArray(params.required) ? params.required.filter((e): e is string => typeof e === 'string') : []
  if (params.type !== 'object' || req.length !== 1) {
    throw new ValidationError('constrained_sampling', `tool "${tool.function.name}" grammar schema must declare exactly one required string property`, { tool: tool.function.name })
  }
  const property = req[0]!
  const schema = (isJsonObject(params.properties) ? params.properties : {})[property]
  if (!isJsonObject(schema) || schema.type !== 'string') {
    throw new ValidationError('constrained_sampling', `tool "${tool.function.name}" grammar input property "${property}" must be a string`, { tool: tool.function.name })
  }
  return property
}

export function createGrammarToolInputProperties(tools: readonly ToolDefinition[] | undefined, supportsGrammarTools: boolean): ReadonlyMap<string, string> {
  const map = new Map<string, string>()
  for (const tool of tools ?? []) { const g = resolveGrammar(tool, supportsGrammarTools); if (g) map.set(tool.function.name, g.inputProperty) }
  return map
}

export function grammarToolInput(toolName: string, property: string, args: JsonObject): string {
  const value = args[property]
  if (typeof value !== 'string') throw new ValidationError('tool_call', `grammar tool call "${toolName}" requires argument "${property}" to be a string`, args)
  return value
}

export const createGrammarInputAccumulator = (): GrammarInputAccumulator => ({ closed: false, input: '', started: false })

export function appendGrammarInput(acc: GrammarInputAccumulator, text: string, close: boolean, property: string): string {
  if (acc.closed) throw new ProviderError('grammar', `grammar tool input for property "${property}" changed after it was closed`)
  const next = close ? text : acc.input + text
  if (!next.startsWith(acc.input)) throw new ProviderError('grammar', `grammar tool input for property "${property}" changed non-monotonically`)
  const appended = next.slice(acc.input.length)
  acc.input = next; acc.closed = close
  let delta = ''
  if (!acc.started) { delta += `{"${property}":"`; acc.started = true }
  delta += JSON.stringify(appended).slice(1, -1)
  if (close) delta += '"}'
  return delta
}
