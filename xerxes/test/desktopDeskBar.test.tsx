// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { DeskBar } from '../src/desktop/renderer/DeskBar.js'
import { CONVERSATION_MIN, SHEET_MIN, deskSplit, deskTabs } from '../src/desktop/renderer/deskTabs.js'
import { repoRelativePath } from '../src/desktop/renderer/GitPanel.js'
import { parsePanelLayout } from '../src/desktop/renderer/layout.js'
import { parseThreadInboxState } from '../src/desktop/renderer/threadInbox.js'

const noop = (): void => {}
const row = (id: string, status = 'idle', current = false) => ({ id, status, current })

describe('Review desk top bar and split', () => {
  test('requests come first, then running work, then recent threads, and the open thread is never dropped', () => {
    const rows = [row('a'), row('b', 'working'), row('c'), row('d', 'waiting'), row('e', 'idle', true)]
    expect(deskTabs(rows, 3).map(r => r.id)).toEqual(['d', 'b', 'e'])
    expect(deskTabs(rows, 5).map(r => r.id)).toEqual(['d', 'b', 'a', 'c', 'e'])
    expect(deskTabs([...rows, row('d', 'waiting')], 9)).toHaveLength(5)
    expect(deskTabs([...rows, row('f', 'done')], 3).map(r => r.id)).toEqual(['d', 'f', 'e'])
    expect(deskTabs(rows, 0)).toEqual([])
  })

  test('the conversation and the sheet share the window without either falling under its minimum', () => {
    for (const width of [960, 1100, 1440, 2560]) {
      for (const preferred of [undefined, 100, 5000]) {
        const split = deskSplit(width, 0, preferred)
        expect(split.full).toBe(false)
        expect(split.conversation).toBeGreaterThanOrEqual(CONVERSATION_MIN)
        expect(split.sheet).toBeGreaterThanOrEqual(SHEET_MIN)
        expect(split.conversation + split.sheet).toBe(width)
      }
    }
    // Without a dragged width the conversation grows with the window; a dragged width wins.
    expect([1000, 1440, 1800, 2560].map(width => deskSplit(width, 0).conversation)).toEqual([400, 698, 873, 1242])
    expect(deskSplit(2560, 0, 500).conversation).toBe(500)
    expect(deskSplit(959, 0).full).toBe(true)
    expect(deskSplit(1000, 270).full).toBe(true)
  })

  test('the stored layout keeps the new fields and ignores bad ones', () => {
    expect(parsePanelLayout({ conversationWidth: 520, threadsOpen: true })).toMatchObject({ conversationWidth: 520, threadsOpen: true })
    const bad = parsePanelLayout({ conversationWidth: 'wide', threadsOpen: 'yes' })
    expect(bad.conversationWidth).toBeUndefined(); expect(bad.threadsOpen).toBeUndefined()
  })

  test('a changed file from a thread is found by the path Git uses, even when the project sits inside the repository', () => {
    expect(repoRelativePath('/repo', '/repo/app', 'src/a.ts')).toBe('app/src/a.ts')
    expect(repoRelativePath('/repo', '/repo/app', '/repo/app/src/a.ts')).toBe('app/src/a.ts')
    expect(repoRelativePath('/repo/', '/repo', './src/a.ts')).toBe('src/a.ts')
    expect(repoRelativePath('C:\\repo', 'C:\\repo\\app', 'src\\a.ts')).toBe('app/src/a.ts')
    expect(repoRelativePath('/repo', '/repo', '/elsewhere/a.ts')).toBe('/elsewhere/a.ts')
  })

  test('finished threads are listed by default and stay closed once the user closes them', () => {
    expect(parseThreadInboxState(null).settledOpen).toBe(true)
    expect(parseThreadInboxState({ settledOpen: false }).settledOpen).toBe(false)
  })

  test('a thread states its status in words, and destinations collapse into one labelled menu', () => {
    const props = {
      threads: [{ id: 't1', title: 'Reconnect after sleep', status: 'waiting', current: true }, { id: 't2', title: 'Docs pass', status: 'idle', current: false }],
      page: null, destinations: [{ id: 'agents' as const, label: 'Agents' }, { id: 'schedules' as const, label: 'Schedules', disabled: true }],
      threadsOpen: false, online: true, onToggleThreads: noop, onThread: noop, onThreadMenu: noop, onHome: noop, onOpen: noop, onSearch: noop, onSettings: noop, onNew: noop,
    }
    const wide = renderToStaticMarkup(createElement(DeskBar, { ...props, inline: true }))
    for (const part of ['aria-current="page"', ', needs you', 'aria-label="Workspace destinations"', '>Agents<', 'aria-expanded="false"', 'aria-controls="session-sidebar"', 'aria-label="New thread"']) expect(wide).toContain(part)
    expect(wide).toContain('aria-label="All threads"')
    const crowded = renderToStaticMarkup(createElement(DeskBar, { ...props, inline: false, hidden: { waiting: 1, failed: 2 } }))
    expect(crowded).toContain('aria-label="All threads, 1 more needs you, 2 more failed"'); expect(crowded).toContain('data-status="waiting"')
    expect(wide).toMatch(/disabled=""[^>]*>Schedules/)
    const narrow = renderToStaticMarkup(createElement(DeskBar, { ...props, inline: false }))
    expect(narrow).toContain('aria-haspopup="menu"'); expect(narrow).not.toContain('>Agents<')
    const onPage = renderToStaticMarkup(createElement(DeskBar, { ...props, page: 'agents', inline: false }))
    expect(onPage).toContain('data-active="true"'); expect(onPage).toContain('>Agents<')
  })
})
