// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const GLYPH = {
  state: '●', brand: '✦', spinner: '✻', thinking: '○', bullet: '•',
  collapsed: '▸', expanded: '▾', tool: '●', prompt: '>', hook: '⎿',
  ledger: '⎿', wrap: '↳', separator: '·', sectionBreak: '│', mode: '◆', fastForward: '⏵⏵'
} as const

export type NocturneState = 'done' | 'failed' | 'needsInput' | 'working'
export const ATTENTION_ORDER: readonly NocturneState[] = ['needsInput', 'working', 'done', 'failed']
export const attentionRank = (state: NocturneState): number => {
  const rank = ATTENTION_ORDER.indexOf(state)
  return rank < 0 ? ATTENTION_ORDER.length : rank
}
export const byAttention = <T>(state: (item: T) => NocturneState) => (a: T, b: T): number => attentionRank(state(a)) - attentionRank(state(b))

export interface StateSkin { border: string; dot: string; ground: string; text: string }

export function stateSkin(
  state: NocturneState,
  ds: {
    done: string; doneCardBg: string; doneCardBorder: string; failed: string; failedCardBg: string; failedCardBorder: string
    failedText: string; hairline: string; needsInput: string; needsInputCardBg: string; needsInputCardBorder: string
    needsInputText: string; prose: string; working: string; workingCardBg: string
  }
): StateSkin {
  if (state === 'needsInput') return { dot: ds.needsInput, ground: ds.needsInputCardBg, border: ds.needsInputCardBorder, text: ds.needsInputText }
  if (state === 'done') return { dot: ds.done, ground: ds.doneCardBg, border: ds.doneCardBorder, text: ds.prose }
  if (state === 'failed') return { dot: ds.failed, ground: ds.failedCardBg, border: ds.failedCardBorder, text: ds.failedText }
  return { dot: ds.working, ground: ds.workingCardBg, border: ds.hairline, text: ds.prose }
}

export const LEADER_SAFETY = 5

export function leaderRun(available: number, leftWidth: number, rightWidth: number, safety = LEADER_SAFETY): string {
  const count = Math.floor(available) - leftWidth - rightWidth - safety
  return count >= 2 ? ` ${'·'.repeat(count)}` : ''
}

export interface NocturneDensity { captionSource: boolean; cardBudget: boolean; goals: boolean; sidePanels: boolean }
export const FULL_DENSITY: NocturneDensity = { cardBudget: true, captionSource: true, goals: true, sidePanels: true }
export const RAIL_DENSITY: NocturneDensity = { cardBudget: true, captionSource: false, goals: false, sidePanels: false }

export const densityFor = (columns: number): NocturneDensity => {
  const cols = Math.floor(columns)
  return { sidePanels: cols >= 100, goals: cols >= 88, captionSource: cols >= 76, cardBudget: cols >= 64 }
}

export function wrapWithContinuation(text: string, columns: number): string[] {
  const width = Math.floor(columns)
  if (width < 4 || !text) return [text]
  const lines: string[] = []
  let budget = width, current = ''
  const push = () => { lines.push(lines.length === 0 ? current : `${GLYPH.wrap} ${current}`); current = ''; budget = width - 2 }

  for (const token of text.split(/(\s+)/)) {
    if (!token) continue
    if (current.length + token.length <= budget) { current += token; continue }
    if (current.trim()) push()
    let rest = token.trimStart()
    while (rest.length > budget) { current = rest.slice(0, budget); rest = rest.slice(budget); push() }
    current = rest
  }
  if (current.trim() || !lines.length) push()
  return lines
}

export function clipPath(path: string, max: number): string {
  const limit = Math.floor(max)
  return limit <= 1 || path.length <= limit ? path : `…${path.slice(path.length - (limit - 1))}`
}
