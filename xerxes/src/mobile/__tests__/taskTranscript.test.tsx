// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { parseHistoryPage } from '../../client/hubParsers.js'
import { reduceHub } from '../../client/hubStore.js'
import type { Block } from '../../client/sessionFold.js'
import { BlockList } from '../components/BlockList.js'
import { createTranscriptScroll } from '../transcriptScroll.js'
import { liveState } from './helpers.js'
import { plainHtml as plain, render, renderEl } from './renderHelpers.js'

const tool = (id: string, state: 'working' | 'done' | 'error' = 'done', name = 'exec_command'): Block => ({ kind: 'tool', id, callId: id, name, summary: 'bun test', state, output: 'output' })

describe('tool rows and tool groups', () => {
  it('folds consecutive commands into one collapsed group whose every call still expands on its own', () => {
    const html = renderEl(<BlockList blocks={[tool('1'), tool('2', 'error'), tool('3'), tool('4', 'error')]} prefix="test" />)
    expect(html.match(/class="fold tool-group"/g)).toHaveLength(1)
    expect(html).toContain('<summary><span>Ran 4 commands<span class="tool-state tool-error"> · 2 failed</span></span></summary>')
    for (const re of [/class="fold tool-row"/g, />Ran</g, /<code class="tool-target">bun test<\/code>/g, />output<\/pre>/g]) expect(html.match(re)).toHaveLength(4)
    expect(html).not.toMatch(/<details[^>]*\sopen[\s=>]/)
  })
  it('groups every run of two or more tools of any kind, breaks it around other blocks, and leaves a lone call as a row', () => {
    const html = renderEl(<BlockList blocks={[tool('1'), tool('2', 'working', 'ReadFile'), tool('3', 'error', 'GrepTool'), tool('5', 'done', 'GlobTool'), { kind: 'assistant', id: 'reply', text: 'The full reply', streaming: false }, { kind: 'user', id: 'user', text: 'The full question', images: 0, steer: false }, tool('6', 'done', 'ReadFile'), tool('7', 'done', 'GrepTool'), { kind: 'thinking', id: 'thought', text: 'Reasoning', streaming: false }, tool('4')]} prefix="test" />)
    expect(html.match(/class="fold tool-group"/g)).toHaveLength(2); expect(html.match(/class="fold tool-row"/g)).toHaveLength(7)
    for (const s of ['Ran 1 command, read 1 file, 2 searches', 'Read 1 file, 1 search', ' · running', '1 failed', 'aria-label="Tool steps"', '<div class="md block-md"><p>The full reply</p></div>', '<p class="block-text">The full question</p>', '<summary>Thought it through</summary>']) expect(html).toContain(s)
    expect(html).not.toMatch(/<details[^>]*\sopen[\s=>]/)
  })
  it('names command checks apart from commands and never shows a bare JSON brace as the target', () => {
    const check: Block = { kind: 'tool', id: 'c', callId: 'c', name: 'check_command', summary: '', state: 'working', args: '{\n  "proc_id": "p3",\n  "wait_ms": 60000\n}' }
    const html = renderEl(<BlockList blocks={[check, tool('1')]} prefix="test" />)
    for (const s of ['Ran 1 command, 1 command check', '>Checking a command<', '<code class="tool-target">proc_id=p3 wait_ms=60000</code>']) expect(html).toContain(s)
    expect(html).not.toContain('<code class="tool-target">{</code>'); expect(html).not.toContain('tool-args is-command">{')
  })
  it('renders exhausted older history instead of hiding it, newest last, and offers fallback while more exists', () => {
    let s = reduceHub(liveState(), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
    const page = parseHistoryPage({ history: { actions: [{ id: '0:message', messages: [{ role: 'user', content: 'Old question' }] }, { id: '1:message', messages: [{ role: 'assistant', content: 'Newest reply' }] }], has_more: false } })
    s = reduceHub(s, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page, throughIds: [] })
    const html = plain(render(s, '/w/w1/s/s1'))
    expect(html).toContain('Old question'); expect(html.indexOf('Newest reply')).toBeGreaterThan(html.indexOf('Old question'))
    expect(html).not.toContain('Load earlier messages'); expect(html).not.toContain('Nothing recorded')
    expect(plain(render({ ...s, selected: { ...s.selected!, hasOlder: true } }, '/w/w1/s/s1'))).toContain('Load earlier messages')
  })
})

describe('transcript document scroll policy', () => {
  const fixture = () => {
    let y = 0, height = 2000, positions = [{ id: 'a', y: 100 }, { id: 'b', y: 1000 }, { id: 'c', y: 1600 }]
    const scroll = createTranscriptScroll({ y: () => y, height: () => height, viewport: () => 500, top: () => 200 - y, blocks: () => positions.map(i => ({ id: i.id, top: i.y - y })), scrollTo: v => { y = v } })
    return { scroll, y: () => y, move: (v: number) => { y = v; return scroll.moved() }, grow: (d: number) => { height += d }, prepend: (d: number) => { height += d; positions = positions.map(i => ({ ...i, y: i.y + d })) } }
  }
  it('opens at the bottom and follows new content while pinned', () => {
    const f = fixture(); f.scroll.changed(); expect([f.y(), f.move(1500)]).toEqual([1500, false])
    f.grow(300); f.scroll.changed(); expect(f.y()).toBe(1800)
  })
  it('does not yank a reader down, and only requests older content near the top while scrolling upward', () => {
    const f = fixture(); f.scroll.changed(); expect(f.move(800)).toBe(false)
    f.grow(300); f.scroll.changed(); expect([f.y(), f.move(260), f.move(280)]).toEqual([800, true, false])
  })
  it('preserves the visible block when history prepends, even if height changes elsewhere too', () => {
    const f = fixture(); f.scroll.changed(); f.move(260); f.scroll.beforePrepend(); f.prepend(700); f.grow(200); f.scroll.changed(); expect(f.y()).toBe(960)
  })
})
