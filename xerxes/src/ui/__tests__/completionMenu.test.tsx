// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it } from 'vitest'
import type { CompletionItem } from '../app/interfaces.js'
import { resetUiState } from '../app/uiStore.js'
import { CompletionMenu } from '../opentui/completionMenu.js'
import { expectFrame, frameText, withScreen } from './support/overlayRenderHarness.js'

const SKILL_META = 'Use this skill whenever the user wants to create, read, edit, or manipulate Word documents (.docx files) or Word templates (.dotx files). Triggers include: any mention of Word doc, word document, .docx, or requests to produce professional documents with formatting like tables of contents, headings, page numbers, or letterheads.'
const item = (display: string, meta?: string): CompletionItem => ({ display, ...(meta ? { meta } : {}), text: display })
const many = (n: number): CompletionItem[] => Array.from({ length: n }, (_, i) => item(`/command-${String(i).padStart(2, '0')}`, SKILL_META))
const renderMenu = ({ compIdx = 0, completions, height = 24, width = 96 }: { compIdx?: number; completions: CompletionItem[]; height?: number; width?: number }) =>
  withScreen(<box flexDirection="column" height="100%" width="100%"><CompletionMenu compIdx={compIdx} completions={completions} width={width} /></box>, async ({ screen }) => frameText(screen), { height, width })
const contentLines = (frame: string) => frame.split('\n').filter(line => line.trim().length > 0)
const itemRows = (frame: string, needle: string) => contentLines(frame).filter(line => line.includes(needle))

describe('completion menu', () => {
  afterEach(() => resetUiState())
  it('stays inside the terminal with many long-description items', async () => {
    expect(contentLines(await renderMenu({ completions: many(40) })).length).toBeLessThanOrEqual(12)
  })
  it('shrinks its row count on a short terminal', async () => {
    expect(contentLines(await renderMenu({ completions: many(40), height: 20 })).length).toBeLessThanOrEqual(8)
  })
  it('renders a multi-sentence skill description on a single row', async () => {
    const rows = itemRows(await renderMenu({ completions: [item('/docx', SKILL_META)] }), 'docx')
    expect(rows).toHaveLength(1); expectFrame(rows[0]!, ['/ docx', '…'], ['Use this skill'])
  })
  it('aligns the description column regardless of command-name length', async () => {
    const rows = itemRows(await renderMenu({ completions: [item('/a', 'alpha description'), item('/eternal-army', 'beta description')] }), ' description')
    expect(rows).toHaveLength(2); expect(rows[0]!.indexOf('alpha description')).toBe(rows[1]!.indexOf('beta description'))
  })
  it('keeps the column aligned even when a name overflows it', async () => {
    const rows = itemRows(await renderMenu({ completions: [item('/a', 'alpha description'), item(`/${'x'.repeat(60)}`, 'beta description'), item('/mid', 'gamma description')] }), ' description')
    expect(rows).toHaveLength(3)
    expect(rows[1]!.indexOf('beta description')).toBe(rows[0]!.indexOf('alpha description'))
    expect(rows[2]!.indexOf('gamma description')).toBe(rows[0]!.indexOf('alpha description'))
  })
  it('reports how much of the list is off-screen', async () => {
    expectFrame(await renderMenu({ compIdx: 20, completions: many(40), height: 30 }), ['21/40', 'more'])
  })
  it('drops the description column but keeps names readable when narrow', async () => {
    expectFrame(await renderMenu({ completions: [item('/model', 'switch the active model')], width: 40 }), ['/ model', 'switch the active model'])
    expectFrame(await renderMenu({ completions: [item('/eternal-army-command', 'switch the active model')], width: 34 }), ['/ eternal-army-command'], ['switch'])
  })
  it('renders nothing when there is no room for even one row', async () => {
    expect(contentLines(await renderMenu({ completions: many(10), height: 14 }))).toHaveLength(0)
  })
})
