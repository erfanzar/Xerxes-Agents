// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { ASK_USER_POLICY } from './askUserPolicy.js'
import { optionalBoolean, optionalStringArray, requiredString } from './inputs.js'
import { sArr, sBool, sStr, toolDef } from './schemaKit.js'

export interface ClarifyResult { readonly answer: string; readonly answered: boolean; readonly selectedIndex?: number; readonly skipped: boolean }
export interface InteractiveAsker { ask(question: string, options: readonly string[], allowFreeform: boolean, context?: ToolExecutionContext): ClarifyResult | Promise<ClarifyResult> }

export class StaticAsker implements InteractiveAsker {
  constructor(private readonly options: { readonly answer?: string; readonly index?: number; readonly skip?: boolean } = {}) {}
  ask(_q: string, choices: readonly string[], _allow: boolean): ClarifyResult {
    if (this.options.skip) return { answered: false, answer: '', skipped: true }
    const i = this.options.index
    return i !== undefined && i >= 0 && i < choices.length ? { answered: true, answer: choices[i] ?? '', selectedIndex: i, skipped: false } : { answered: true, answer: this.options.answer ?? '', skipped: false }
  }
}

export async function clarify(
  options: { readonly allowFreeform?: boolean; readonly asker?: InteractiveAsker; readonly choices?: readonly string[]; readonly question: string },
  context?: ToolExecutionContext,
): Promise<JsonObject> {
  const question = options.question.trim()
  if (!question) return { ok: false, error: 'question required' }
  const choices = [...(options.choices ?? [])], allowFreeform = options.allowFreeform ?? true
  if (!choices.length && !allowFreeform) return { ok: false, error: 'either options must be supplied or allow_freeform=true' }
  if (!options.asker) return { ok: true, answered: false, needs_ui: true }
  const r = await options.asker.ask(question, choices, allowFreeform, context)
  return { ok: true, answered: r.answered, answer: r.answer, selected_index: r.selectedIndex ?? null, skipped: r.skipped }
}

export const CLARIFY_DEFINITION: ToolDefinition = toolDef('clarify', ASK_USER_POLICY + ' Shown through the configured interactive UI; the turn blocks until they answer.', {
  question: sStr(), options: sArr(sStr()), allow_freeform: sBool(undefined, { default: true }),
}, ['question'])

export interface ClarifyToolOptions { readonly asker?: InteractiveAsker }

export function registerClarifyTool(registry: ToolRegistry, options: ClarifyToolOptions = {}): void {
  registry.register(CLARIFY_DEFINITION, (inputs, context) => clarify({
    question: requiredString(inputs, 'question'), choices: optionalStringArray(inputs, 'options'),
    allowFreeform: optionalBoolean(inputs, 'allow_freeform', true), ...(options.asker === undefined ? {} : { asker: options.asker }),
  }, context))
}
