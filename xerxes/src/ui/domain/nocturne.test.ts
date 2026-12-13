// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { NOCTURNE_DARK } from '../theme.js'
import {
  ATTENTION_ORDER, attentionRank, byAttention, clipPath, densityFor,
  FULL_DENSITY, GLYPH, leaderRun, type NocturneState, stateSkin, wrapWithContinuation
} from './nocturne.js'

describe('the glyph table', () => {
  it('gives every canonical mark a distinct job while preserving intentional aliases', () => {
    expect([GLYPH.brand, GLYPH.prompt, GLYPH.thinking, GLYPH.bullet]).toEqual(['✦', '>', '○', '•'])
    expect(GLYPH.tool).toBe(GLYPH.state)
    expect(GLYPH.hook).toBe(GLYPH.ledger)
    const aliases = new Set<keyof typeof GLYPH>(['tool', 'hook'])
    const canonical = (Object.entries(GLYPH) as [keyof typeof GLYPH, string][]).filter(([k]) => !aliases.has(k)).map(([, g]) => g)
    expect(new Set(canonical).size).toBe(canonical.length)
  })
})

describe('attention order', () => {
  it('ranks by what you have to do, not by lifecycle', () => expect(ATTENTION_ORDER).toEqual(['needsInput', 'working', 'done', 'failed']))
  it('sorts a mixed list so nothing blocked sits under something finished', () => {
    const rows: { state: NocturneState }[] = [{ state: 'done' }, { state: 'failed' }, { state: 'needsInput' }, { state: 'working' }]
    expect([...rows].sort(byAttention(r => r.state)).map(r => r.state)).toEqual(['needsInput', 'working', 'done', 'failed'])
  })
  it('puts an unknown state last rather than first', () => expect(attentionRank('nonsense' as NocturneState)).toBe(ATTENTION_ORDER.length))
})

describe('state skins', () => {
  it('maps each state onto its one voice colour', () => {
    for (const s of ['needsInput', 'working', 'done', 'failed'] as const) expect(stateSkin(s, NOCTURNE_DARK).dot).toBe(NOCTURNE_DARK[s])
  })
  it('gives the working state the plain hairline, so a busy board is not four tinted frames', () => {
    expect(stateSkin('working', NOCTURNE_DARK).border).toBe(NOCTURNE_DARK.hairline)
    expect(stateSkin('needsInput', NOCTURNE_DARK).border).toBe(NOCTURNE_DARK.needsInputCardBorder)
  })
  it('softens prose that has to carry a state colour itself', () => {
    expect(stateSkin('needsInput', NOCTURNE_DARK).text).toBe(NOCTURNE_DARK.needsInputText)
    expect(stateSkin('failed', NOCTURNE_DARK).text).toBe(NOCTURNE_DARK.failedText)
  })
})

describe('leaderRun', () => {
  it('fills the gap between a label and its right-aligned quantity', () => expect(leaderRun(40, 10, 5)).toBe(` ${'·'.repeat(20)}`))
  it('prints nothing rather than a stub — one or two dots read as a fault', () => {
    expect(leaderRun(20, 10, 4)).toBe(''); expect(leaderRun(10, 40, 5)).toBe('')
  })
  it('stops short of the edge so an ambiguous-width glyph cannot push the quantity off', () => {
    const run = leaderRun(30, 10, 5)
    expect(run.length).toBe(1 + (30 - 10 - 5 - 5)); expect(10 + run.length + 5).toBeLessThan(30)
  })
})

describe('densityFor', () => {
  it('gives things up in the canvas order as the terminal narrows', () => {
    expect(densityFor(150)).toEqual(FULL_DENSITY)
    expect(densityFor(95)).toMatchObject({ sidePanels: false, goals: true })
    expect(densityFor(80)).toMatchObject({ goals: false, captionSource: true })
    expect(densityFor(70)).toMatchObject({ captionSource: false, cardBudget: true })
    expect(densityFor(50).cardBudget).toBe(false)
  })
  it('never gives up in a different order, however narrow', () => {
    for (let cols = 20; cols <= 160; cols += 1) {
      const d = densityFor(cols)
      expect(!d.sidePanels || d.goals).toBe(true); expect(!d.goals || d.captionSource).toBe(true); expect(!d.captionSource || d.cardBudget).toBe(true)
    }
  })
})

describe('clipPath', () => {
  it.each([
    ['clips from the left', 'packages/runtime/scheduler.ts', 16, '…me/scheduler.ts'],
    ['leaves a fitting path alone', 'scheduler.ts', 16, 'scheduler.ts']
  ])('%s', (_label, path, max, expected) => expect(clipPath(path, max)).toBe(expected))
})

describe('wrapWithContinuation', () => {
  it.each([
    ['marks every continuation', 'rm -rf node_modules && bun install --frozen-lockfile', 26, ['rm -rf node_modules && bun', '↳ install ', '↳ --frozen-lockfile']],
    ['leaves fitting command alone', 'bun test', 40, ['bun test']],
    ['breaks mid-token when wider than column', '/very/long/path/that/never/breaks', 12, ['/very/long/p', '↳ ath/that/n', '↳ ever/break', '↳ s']],
    ['gives up when column too narrow', 'bun test', 3, ['bun test']]
  ])('%s', (_label, cmd, width, expected) => expect(wrapWithContinuation(cmd, width)).toEqual(expected))
})
