// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { activeToken, applyCompletion, COMPLETION_MENU_MAX_ROWS, completionColumns, completionMenuRows, completionMeta, cycleIndex, isCompletionMenuVisible, rankCompletionItems, shouldRequestCompletion } from '../lib/completion.js'

describe('completionMenuRows', () => {
  it('exposes completion keys only above the 19-row reserve', () => {
    expect(isCompletionMenuVisible(19)).toBe(false); expect(isCompletionMenuVisible(20)).toBe(true)
  })
  it('caps the menu however tall the terminal is', () => { expect(completionMenuRows(200, 120)).toBe(COMPLETION_MENU_MAX_ROWS) })
  it('never asks for more rows than there are items', () => { expect(completionMenuRows(3, 60)).toBe(3) })
  it('shrinks with the terminal and bottoms out at zero', () => {
    expect(completionMenuRows(40, 24)).toBe(5); expect(completionMenuRows(40, 19)).toBe(0); expect(completionMenuRows(40, 8)).toBe(0)
  })
})

describe('completionColumns', () => {
  it('sizes the name column to the widest item, not the visible window', () => {
    expect(completionColumns([{ display: '/a' }, { display: '/eternal-army' }], 96).nameWidth).toBe('/eternal-army'.length)
  })
  it('clamps the name column so one long name cannot eat the row', () => {
    expect(completionColumns([{ display: `/${'x'.repeat(60)}` }], 200).nameWidth).toBe(28)
  })
  it('drops the description column when it would be too clipped to inform', () => {
    expect(completionColumns([{ display: '/eternal-army-command' }], 34).metaWidth).toBe(0)
    expect(completionColumns([{ display: '/model' }], 96).metaWidth).toBeGreaterThan(0)
  })
})

describe('completionMeta', () => {
  it.each<[string, string | undefined, number, string]>([
    ['strips the boilerplate every bundled skill description opens with', 'Use this skill whenever the user wants a chart.', 80, 'the user wants a chart.'],
    ['keeps only the first sentence', 'First thing. Second thing. Third thing.', 80, 'First thing.'],
    ['collapses whitespace and clamps to the column', 'alpha   beta\n gamma delta', 12, 'alpha beta…']
  ])('%s', (_label, text, width, expected) => { expect(completionMeta(text, width)).toBe(expected) })
  it('is empty for missing text or no column', () => {
    expect(completionMeta(undefined, 40)).toBe(''); expect(completionMeta('anything', 0)).toBe('')
  })
})

describe('shouldRequestCompletion', () => {
  it('triggers on a slash command being typed', () => {
    expect(shouldRequestCompletion('/prov')).toBe(true); expect(shouldRequestCompletion('/help now')).toBe(false)
  })
  it('triggers on path-like last tokens', () => {
    for (const s of ['open ./src/ap', 'see ~/notes', 'look @src/x', 'cat /etc/ho']) expect(shouldRequestCompletion(s)).toBe(true)
  })
  it('does not trigger on plain prose', () => {
    expect(shouldRequestCompletion('just a sentence')).toBe(false); expect(shouldRequestCompletion('')).toBe(false)
  })
})

describe('activeToken', () => {
  it('is the whole draft for a slash command', () => { expect(activeToken('/prov')).toBe('/prov') })
  it('is the last whitespace token otherwise', () => { expect(activeToken('open ./src/ap')).toBe('./src/ap') })
})

describe('applyCompletion', () => {
  it('replaces the whole draft for a slash command', () => { expect(applyCompletion('/prov', '/provider')).toBe('/provider') })
  it('replaces only the trailing token for paths', () => {
    expect(applyCompletion('open ./src/ap', './src/app/')).toBe('open ./src/app/')
    expect(applyCompletion('cat @src/m', '@src/main.ts')).toBe('cat @src/main.ts')
  })
  it('appends when the draft ends with whitespace', () => { expect(applyCompletion('edit ', 'foo.ts')).toBe('edit foo.ts') })
})

describe('cycleIndex', () => {
  it('wraps in both directions', () => {
    expect(cycleIndex(0, 3, 1)).toBe(1); expect(cycleIndex(2, 3, 1)).toBe(0); expect(cycleIndex(0, 3, -1)).toBe(2); expect(cycleIndex(0, 0, 1)).toBe(0)
  })
})

describe('rankCompletionItems', () => {
  const item = (display: string, meta?: string) => ({ display, ...(meta ? { meta } : {}), group: 'skills', text: `/${display}` })
  it('orders exact, then prefix, then substring, then description matches', () => {
    expect(rankCompletionItems([item('code-audit', 'runs a review of the tree'), item('pre-review', 'nothing to see here'), item('review-pr', 'pull request checks'), item('review', 'review things')], 'review').map(e => e.display)).toEqual(['review', 'review-pr', 'pre-review', 'code-audit'])
  })
  it('matches descriptions case-insensitively and never ahead of names', () => {
    expect(rankCompletionItems([item('model', 'switch the active model'), item('docx', 'Word DOCUMENTS and templates')], 'documents').map(e => e.display)).toEqual(['docx', 'model'])
  })
  it('ranks items matching neither name nor description below description matches', () => {
    expect(rankCompletionItems([item('model', 'switch the active model'), item('docx', 'Word documents')], 'documents').map(e => e.display)).toEqual(['docx', 'model'])
  })
  it('keeps the bare-slash view untouched when nothing has been typed', () => {
    expect(rankCompletionItems([item('undo'), item('btw', 'before the wind')], '').map(e => e.display)).toEqual(['btw', 'undo'])
  })
})
