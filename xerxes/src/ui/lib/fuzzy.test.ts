// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { fuzzyRank, fuzzyScore, fuzzyScoreMulti } from './fuzzy.js'

describe('fuzzyScore', () => {
  it('matches a query as a subsequence (g4o → gpt-4o)', () => { for (const q of ['g4o', 'gpt', '4o']) expect(fuzzyScore('gpt-4o', q)).not.toBeNull() })
  it('returns null when characters are out of order or absent', () => { for (const q of ['o4g', 'xyz', 'gptx']) expect(fuzzyScore('gpt-4o', q)).toBeNull() })
  it('returns matched positions into the original target', () => expect(fuzzyScore('gpt-4o', 'g4o')?.positions).toEqual([0, 4, 5]))
  it('treats an empty query as a zero-score match', () => expect(fuzzyScore('anything', '')).toEqual({ score: 0, positions: [] }))
  it('scores an exact match highest', () => {
    const [exact, prefix, scattered] = ['sonnet', 'sonnet-extended', 'snorkel-online-nnet'].map(t => fuzzyScore(t, 'sonnet')!.score)
    expect(exact).toBeGreaterThan(prefix!); expect(prefix).toBeGreaterThan(scattered!)
  })
  it('ranks a prefix match above a scattered subsequence', () => expect(fuzzyScore('gpt-4o-mini', 'gpt')!.score).toBeGreaterThan(fuzzyScore('a-g-p-t', 'gpt')!.score))
  it('rewards word-boundary matches', () => expect(fuzzyScore('claude-sonnet-4', 'cs4')).not.toBeNull())
})

describe('fuzzyScoreMulti', () => {
  it('requires every space-separated token to match (AND)', () => {
    expect(fuzzyScoreMulti('claude-sonnet-4', 'clad snnt')).not.toBeNull()
    expect(fuzzyScoreMulti('claude-sonnet-4', 'claude haiku')).toBeNull()
  })
  it('unions matched positions across tokens, sorted', () => {
    const m = fuzzyScoreMulti('claude-sonnet', 'son cla')
    expect(m).not.toBeNull(); expect(m!.positions).toEqual([...m!.positions].sort((a, b) => a - b))
  })
  it('treats whitespace-only query as a zero-score match', () => expect(fuzzyScoreMulti('x', '   ')).toEqual({ score: 0, positions: [] }))
})

describe('fuzzyRank', () => {
  const models = ['gpt-4o', 'gpt-4o-mini', 'claude-sonnet-4', 'claude-haiku', 'o1-preview']
  it('drops non-matching items and ranks matches by score', () => {
    const ids = fuzzyRank(models, 'g4o', m => m).map(r => r.item)
    expect(ids).toContain('gpt-4o'); expect(ids).toContain('gpt-4o-mini'); expect(ids).not.toContain('claude-haiku')
    expect(ids.indexOf('gpt-4o')).toBeLessThan(ids.indexOf('gpt-4o-mini'))
  })
  it('ranks son4 so a sonnet model surfaces', () => expect(fuzzyRank(models, 'son4', m => m)[0]?.item).toBe('claude-sonnet-4'))
  it('returns all items in original order for an empty query', () => {
    const ranked = fuzzyRank(models, '', m => m)
    expect(ranked.map(r => r.item)).toEqual(models); expect(ranked.every(r => r.positions.length === 0)).toBe(true)
  })
  it('is stable for equal scores (original index tiebreak)', () => {
    expect(fuzzyRank(['ab', 'ab', 'ab'].map((v, i) => ({ v, i })), 'ab', x => x.v).map(r => r.item.i)).toEqual([0, 1, 2])
  })
  it('matches across a derived key, not just the raw string', () => {
    const providers = [{ slug: 'openai', name: 'OpenAI' }, { slug: 'anthropic', name: 'Anthropic' }]
    expect(fuzzyRank(providers, 'anth', p => `${p.name} ${p.slug}`)[0]?.item.slug).toBe('anthropic')
  })
})
