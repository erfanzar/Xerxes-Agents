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
  const entries = found.map((entry: unknown) => {
    if (!isRecord(entry) || typeof entry.name !== 'string') return entry
    const { name } = entry
    if (visible.has(name)) {
      ready.push(name)
      return { name, loaded: true, already_available: true, ...(context.loadedEarlier.has(name) ? { [TOOL_SEARCH_LOADED_KEY]: name } : {}) }
    }
    if (context.scope && !context.scope.callable.has(name)) { withheld.push(name); return { name, loaded: false, unavailable: true } }
    if (entry.loaded === true) fresh += 1
    return entry
  })
  const notes = [
    ...(fresh ? [] : ['No new tools were loaded.']),
    ...(ready.length ? [`Already in your tool list, call directly without searching: ${ready.join(', ')}.`] : []),
    ...(withheld.length ? [`Not available in ${context.scope!.mode} mode: ${withheld.join(', ')}.${context.scope!.mode === 'plan' ? ' They return when ExitPlanModeTool is approved.' : ''}`] : []),
    ...(!fresh && !ready.length && !withheld.length
      ? [context.scope?.loadable ? leanNothingMatchedNote(context.scope.loadable, context.visible) : `Nothing else matches. Your tools are: ${context.visible.join(', ')}.`]
      : []),
  ]
  return notes.length ? { content: JSON.stringify([{ note: notes.join(' ') }, ...entries]), loadedNew: fresh > 0 } : { content, loadedNew: true }
}
