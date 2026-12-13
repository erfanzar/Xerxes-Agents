// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface FuzzyMatch { score: number; positions: number[] }
export interface RankedItem<T> { item: T; score: number; positions: number[] }

const WORD_BOUNDARY = /[-_/.\s]/

function isBoundary(target: string, index: number): boolean {
  if (index === 0) return true
  const prev = target[index - 1]!, cur = target[index]!
  return WORD_BOUNDARY.test(prev) || (prev === prev.toLowerCase() && cur !== cur.toLowerCase() && cur === cur.toUpperCase())
}

export function fuzzyScore(target: string, query: string): FuzzyMatch | null {
  if (!query) return { score: 0, positions: [] }
  const lowerTarget = target.toLowerCase(), lowerQuery = query.toLowerCase(), positions: number[] = []
  let score = 0, prevIndex = -1, searchFrom = 0
  for (const ch of lowerQuery) {
    const idx = lowerTarget.indexOf(ch, searchFrom)
    if (idx < 0) return null
    positions.push(idx)
    score += 1
    if (prevIndex >= 0) score += idx === prevIndex + 1 ? 5 : -Math.min(idx - prevIndex - 1, 3)
    if (isBoundary(target, idx)) score += 3
    if (idx === 0) score += 5
    prevIndex = idx; searchFrom = idx + 1
  }
  if (positions.length && positions[0] === 0 && positions.at(-1) === positions.length - 1) score += 8
  if (lowerTarget === lowerQuery) score += 20
  score -= lowerTarget.length * 0.01
  return { score, positions }
}

export function fuzzyScoreMulti(target: string, query: string): FuzzyMatch | null {
  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!tokens.length) return { score: 0, positions: [] }
  let score = 0
  const positionSet = new Set<number>()
  for (const token of tokens) {
    const m = fuzzyScore(target, token)
    if (!m) return null
    score += m.score
    for (const pos of m.positions) positionSet.add(pos)
  }
  return { score, positions: [...positionSet].sort((a, b) => a - b) }
}

export function fuzzyRank<T>(items: readonly T[], query: string, toText: (item: T) => string): RankedItem<T>[] {
  const trimmed = query.trim()
  if (!trimmed) return items.map(item => ({ item, score: 0, positions: [] }))
  const ranked: Array<RankedItem<T> & { index: number }> = []
  items.forEach((item, index) => {
    const m = fuzzyScoreMulti(toText(item), trimmed)
    if (m) ranked.push({ item, score: m.score, positions: m.positions, index })
  })
  ranked.sort((a, b) => b.score - a.score || a.index - b.index)
  return ranked.map(({ item, score, positions }) => ({ item, score, positions }))
}
