// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolCall } from '../types/toolCalls.js'
import { canonicalizeToolCallArguments } from './toolCallIds.js'
import { leanSearchExample } from '../runtime/leanToolGroups.js'

/**
 * The failed-call guard never sees a loop of calls that succeed. This one counts
 * two kinds of round that cannot move the work on: searching for tools without
 * loading any, and repeating a lookup whose answer has not changed.
 *
 * Only plain workspace lookups count as repeats. Waiting on a command, a board or
 * an agent returns the same text for good reasons, and a new page or pattern is
 * new information. Any successful call that can change something starts over.
 */
const LOOKUP_TOOLS: ReadonlySet<string> = new Set(['FileOutlineTool', 'GlobTool', 'GrepTool', 'ListDir', 'ReadFile'])

export const NO_PROGRESS_LOOP_PATTERN = 'no_progress_tool_loop'
export const NO_PROGRESS_NUDGE_ROUNDS = 3
export const MAX_REPEATED_LOOKUP_ROUNDS = 6
export const MAX_FRUITLESS_SEARCH_ROUNDS = 8

export interface NoProgressSignal { readonly action: 'nudge' | 'stop'; readonly kind: 'lookup' | 'search'; readonly rounds: number }

export class NoProgressGuard {
  private readonly seen = new Set<string>()
  private lookups = 0
  private searches = 0
  private round = { calls: 0, repeated: 0, fruitless: false, progress: false }

  reset(): void { this.seen.clear(); this.lookups = 0; this.searches = 0 }

  searched(loadedNew: boolean): void {
    this.round.calls += 1
    if (loadedNew) this.round.progress = true
    else { this.round.repeated += 1; this.round.fruitless = true }
  }

  ran(call: ToolCall, output: string, result: { readonly failed: boolean; readonly readOnly: boolean }): void {
    this.round.calls += 1
    const { name } = call.function
    if (LOOKUP_TOOLS.has(name)) {
      const key = new Bun.CryptoHasher('sha256').update(`${name}\0${canonicalizeToolCallArguments(call.function.arguments)}\0${output}`).digest('hex')
      if (this.seen.has(key)) this.round.repeated += 1
      else this.seen.add(key)
    } else if (!result.failed && !result.readOnly) this.round.progress = true
  }

  endRound(): NoProgressSignal | undefined {
    const { calls, repeated, fruitless, progress } = this.round
    this.round = { calls: 0, repeated: 0, fruitless: false, progress: false }
    if (!calls) return undefined
    if (progress) { this.reset(); return undefined }
    this.lookups = repeated === calls ? this.lookups + 1 : 0
    if (fruitless) this.searches += 1
    if (fruitless && this.searches >= MAX_FRUITLESS_SEARCH_ROUNDS) return { action: 'stop', kind: 'search', rounds: this.searches }
    if (this.lookups >= MAX_REPEATED_LOOKUP_ROUNDS) return { action: 'stop', kind: fruitless ? 'search' : 'lookup', rounds: this.lookups }
    if (fruitless && this.searches === NO_PROGRESS_NUDGE_ROUNDS) return { action: 'nudge', kind: 'search', rounds: this.searches }
    if (this.lookups === NO_PROGRESS_NUDGE_ROUNDS) return { action: 'nudge', kind: fruitless ? 'search' : 'lookup', rounds: this.lookups }
    return undefined
  }
}

export function noProgressNudge(signal: NoProgressSignal, visible: readonly string[], loadable?: readonly string[]): string {
  // Lean turns hide loadable tools, so "every tool is already in your list" would be false there.
  if (signal.kind === 'search' && loadable?.length) {
    const example = leanSearchExample(loadable)
    return `[harness] You searched for tools in ${signal.rounds} steps and nothing new was loaded. Search with one exact tool name from the list in your instructions${example ? ` (e.g. ${example})` : ''}, or call one of your current tools: ${visible.filter(n => n !== 'ToolSearchTool').join(', ')}. If none of them can do the work, say what is missing and stop.`
  }
  return signal.kind === 'search'
    ? `[harness] You searched for tools in ${signal.rounds} steps and nothing new was loaded. Every tool you can use is already in your tool list: ${visible.filter(n => n !== 'ToolSearchTool').join(', ')}. Call the one you need now. If none of them can do the work, say what is missing and stop.`
    : `[harness] Your last ${signal.rounds} steps repeated lookups you already have the answer to, and nothing changed. Use those results: make the change, run the command, or report the concrete blocker.`
}

export const noProgressStopText = (signal: NoProgressSignal): string => signal.kind === 'search'
  ? `\n[Stopped: the model searched for tools in ${signal.rounds} steps without loading anything new or doing the work; ending the turn instead of looping.]`
  : `\n[Stopped: the model repeated the same lookups for ${signal.rounds} steps with unchanged results; ending the turn instead of looping.]`
