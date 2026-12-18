// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolCall } from '../types/toolCalls.js'
import { canonicalizeToolCallArguments } from './toolCallIds.js'
import { leanSearchExample } from '../runtime/leanToolGroups.js'

/**
 * The failed-call guard never sees a loop of calls that succeed. This one counts
 * tool searches without new loads and exact lookups with unchanged answers.
 *
 * Only plain workspace lookups count as repeats. Waiting on a command, a board or
 * an agent returns the same text for good reasons. Different patterns can also
 * rule out hypotheses even with identical results: suggest a pivot, never count
 * this weaker signal toward a stop.
 */
const LOOKUP_TOOLS: ReadonlySet<string> = new Set(['FileOutlineTool', 'GlobTool', 'GrepTool', 'ListDir', 'ReadFile'])

export const NO_PROGRESS_LOOP_PATTERN = 'no_progress_tool_loop'
export const NO_PROGRESS_NUDGE_ROUNDS = 3
export const MAX_REPEATED_LOOKUP_ROUNDS = 6
export const MAX_FRUITLESS_SEARCH_ROUNDS = 8

const READ_PATH_CAP = 16
export interface NoProgressSignal {
  readonly action: 'nudge' | 'stop'
  readonly kind: 'lookup' | 'search'
  readonly rounds: number
  /** Present only for a soft no-new-hits cue, including zero when no files were read. */
  readonly readPaths?: number
}

// Match only the file tools' empty result shapes, not snippets containing them.
function emptyResult(name: string, output: string): boolean {
  return !output || (name === 'GlobTool' ? output === '[]' : /^No matches found\.(?:\n\[GrepTool\] Skipped [^\n]+)?$/.test(output))
}

export class NoProgressGuard {
  private readonly seen = new Set<string>()
  private readonly recentHits: string[] = []
  private readPaths = 0
  private dryRounds = 0
  private lookups = 0
  private searches = 0
  private round = { calls: 0, repeated: 0, dry: 0, fruitless: false, progress: false }

  reset(): void {
    this.seen.clear(); this.lookups = 0; this.searches = 0
    this.recentHits.length = 0; this.dryRounds = 0; this.readPaths = 0
  }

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
      // Share the exact-lookup reset boundary, but ignore paging when counting paths.
      const path = call.function.arguments.file_path
      if (!result.failed && name === 'ReadFile' && typeof path === 'string' && path && this.readPaths < READ_PATH_CAP) {
        const pathKey = `read:${new Bun.CryptoHasher('sha256').update(path).digest('hex')}`
        if (!this.seen.has(pathKey)) { this.seen.add(pathKey); this.readPaths += 1 }
      }
      if (!result.failed && (name === 'GrepTool' || name === 'GlobTool')) {
        if (emptyResult(name, output)) this.round.dry += 1
        else {
          const hit = new Bun.CryptoHasher('sha256').update(name).update(output).digest('hex')
          if (this.recentHits.includes(hit)) this.round.dry += 1
          else {
            this.recentHits.push(hit)
            if (this.recentHits.length > 16) this.recentHits.shift()
          }
        }
      }
    } else if (!result.failed && !result.readOnly) this.round.progress = true
  }

  endRound(): NoProgressSignal | undefined {
    const { calls, repeated, dry, fruitless, progress } = this.round
    this.round = { calls: 0, repeated: 0, dry: 0, fruitless: false, progress: false }
    this.dryRounds = calls && dry === calls ? this.dryRounds + 1 : 0
    if (!calls) return undefined
    if (progress) { this.reset(); return undefined }
    this.lookups = repeated === calls ? this.lookups + 1 : 0
    if (fruitless) this.searches += 1
    if (fruitless && this.searches >= MAX_FRUITLESS_SEARCH_ROUNDS) return { action: 'stop', kind: 'search', rounds: this.searches }
    if (this.lookups >= MAX_REPEATED_LOOKUP_ROUNDS) return { action: 'stop', kind: fruitless ? 'search' : 'lookup', rounds: this.lookups }
    if (fruitless && this.searches === NO_PROGRESS_NUDGE_ROUNDS) return { action: 'nudge', kind: 'search', rounds: this.searches }
    if (this.dryRounds === NO_PROGRESS_NUDGE_ROUNDS) return { action: 'nudge', kind: 'lookup', rounds: this.dryRounds, readPaths: this.readPaths }
    if (this.lookups === NO_PROGRESS_NUDGE_ROUNDS && this.dryRounds < NO_PROGRESS_NUDGE_ROUNDS) return { action: 'nudge', kind: fruitless ? 'search' : 'lookup', rounds: this.lookups }
    return undefined
  }
}

export function noProgressNudge(signal: NoProgressSignal, visible: readonly string[], loadable?: readonly string[]): string {
  if (signal.readPaths !== undefined) {
    const n = signal.readPaths
    const next = n
      ? `${n === READ_PATH_CAP ? 'At least ' : ''}${n} distinct file path${n === 1 ? '' : 's'} read. Use what you read to check a specific hypothesis.`
      : 'Inspect a likely file or directory, or try a different source.'
    return `[harness] Working state: ${signal.rounds} consecutive search rounds returned no new hits. ${next} If blocked, explain what is missing.`
  }
  // Lean turns hide loadable tools, so "every tool is already in your list" would be false there.
  if (signal.kind === 'search' && loadable?.length) {
    const example = leanSearchExample(loadable)
    return `[harness] You searched for tools in ${signal.rounds} steps and nothing new was loaded. Search with one exact tool name from the list in your instructions${example ? ` (e.g. ${example})` : ''}, or call one of your current tools: ${visible.filter(n => n !== 'ToolSearchTool').join(', ')}. If none of them can do the work, say what is missing and stop.`
  }
  return signal.kind === 'search'
    ? `[harness] You searched for tools in ${signal.rounds} steps and nothing new was loaded. Every tool you can use is already in your tool list: ${visible.filter(n => n !== 'ToolSearchTool').join(', ')}. Call the one you need now. If none of them can do the work, say what is missing and stop.`
    : `[harness] Working state: ${signal.rounds} consecutive rounds repeated lookups with unchanged results. Use those results, try another source, or report the concrete blocker.`
}

export const noProgressStopText = (signal: NoProgressSignal): string => signal.kind === 'search'
  ? `\n[Stopped: the model searched for tools in ${signal.rounds} steps without loading anything new or doing the work; ending the turn instead of looping.]`
  : `\n[Stopped: the model repeated the same lookups for ${signal.rounds} steps with unchanged results; ending the turn instead of looping.]`
