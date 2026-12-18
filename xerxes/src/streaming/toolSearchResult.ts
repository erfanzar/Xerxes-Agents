// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import { TOOL_SEARCH_LOADED_KEY } from '../executors/toolRegistry.js'
import { leanNothingMatchedNote } from '../runtime/leanToolGroups.js'

/** Tools this agent could call if they were loaded, under the mode it is in now. */
export interface ToolSearchScope {
  readonly callable: ReadonlySet<string>; readonly mode: string
  /** Lean turns only: every tool the catalog advertises, so an empty result lists them instead of implying there are none. */
  readonly loadable?: readonly string[]
  /** Full deferred turns: callable minus the current round's visible tools is the remaining index. */
  readonly fullDeferred?: boolean
}

export interface ToolSearchContext {
  readonly visible: readonly string[]
  /** Names an earlier search loaded. Their receipt must stay, or they drop out once that result is compacted away. */
  readonly loadedEarlier: ReadonlySet<string>
  readonly scope?: ToolSearchScope | undefined
}

/**
 * The registry searches every registered tool, not the ones this request can
 * call. Say which matches are callable already and which the mode withholds, so
 * the model acts instead of searching again. Reporting a listed tool as newly
 * loaded also made some providers move it out of the callable list.
 */
export function settleToolSearch(content: string, context: ToolSearchContext): { readonly content: string; readonly loadedNew: boolean } {
  let found: unknown
  try { found = JSON.parse(content) } catch { return { content, loadedNew: true } }
  if (!Array.isArray(found)) return { content, loadedNew: true }
  const visible = new Set(context.visible), ready: string[] = [], withheld: string[] = []
  let fresh = 0
  let example: string | undefined
  const entries = found.map((entry: unknown) => {
    if (!isRecord(entry) || typeof entry.name !== 'string') return entry
    const { name } = entry
    if (visible.has(name)) {
      ready.push(name)
      return { name, loaded: true, already_available: true, ...(context.loadedEarlier.has(name) ? { [TOOL_SEARCH_LOADED_KEY]: name } : {}) }
    }
    if (context.scope && !context.scope.callable.has(name)) { withheld.push(name); return { name, loaded: false, unavailable: true } }
    if (entry.loaded === true) {
      fresh += 1
      if (name === 'list_commands') example = 'list_commands {}'
      else if (!example && name === 'ListDir') example = 'ListDir {}'
    }
    return entry
  })
  const notes = [
    ...(fresh && context.scope?.loadable ? [`Loaded, not executed. Call the requested tool next${example ? ` (e.g. ${example})` : ' with its required arguments'}; use its result to answer.`] : []),
    ...(fresh ? [] : ['No new tools were loaded.']),
    ...(ready.length ? [`Already in your tool list, call directly without searching: ${ready.join(', ')}.`] : []),
    ...(withheld.length ? [`Not available in ${context.scope!.mode} mode: ${withheld.join(', ')}.${context.scope!.mode === 'plan' ? ' They return when ExitPlanModeTool is approved.' : ''}`] : []),
    ...(!fresh && !ready.length && !withheld.length
      ? [nothingMatchedNote(context, visible)]
      : []),
  ]
  return notes.length ? { content: JSON.stringify([{ note: notes.join(' ') }, ...entries]), loadedNew: fresh > 0 } : { content, loadedNew: true }
}

function nothingMatchedNote({ scope, visible }: ToolSearchContext, shown: ReadonlySet<string>): string {
  if (scope?.loadable) return leanNothingMatchedNote(scope.loadable, visible)
  if (scope?.fullDeferred) {
    const remaining = [...scope.callable].filter(name => !shown.has(name)).sort()
    if (remaining.length) return `Nothing matched. Call visible tools directly or use ToolSearchTool with exact names from: ${remaining.join(', ')}.`
  }
  return `Nothing else matches. Your tools are: ${visible.join(', ')}.`
}
