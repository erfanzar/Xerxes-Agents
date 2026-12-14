// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { chatTurnLinks, supervisorTurnLinks, TurnNavigator } from '../src/desktop/renderer/TurnNavigator.js'

test('turn navigation pairs user messages with the last reply and skips summaries and unsent follow-ups', () => {
  const links = chatTurnLinks([
    { kind: 'user', id: 1, text: 'Internal summary', contextSummary: true },
    { kind: 'user', id: 2, text: 'Check the [preview](/tmp/demo.html)' },
    { kind: 'agent', id: 3, text: 'Checking…', streaming: false },
    { kind: 'thinking', id: 4, text: 'Not for preview', streaming: false },
    { kind: 'agent', id: 5, text: '**Ready**\n\nSee [demo](/tmp/a.html).', streaming: false },
    { kind: 'user', id: 6, text: 'failed', unsent: { id: 7, text: 'failed' } },
    { kind: 'user', id: 8, text: '', images: ['data:image/png;base64,abc'] },
  ])
  expect(links.map(t => [t.id, t.prompt, t.reply])).toEqual([['2', 'Check the preview', 'Ready See demo.'], ['8', 'Image attachment', '']])
  expect(JSON.stringify(links)).not.toContain('base64')
  const html = renderToStaticMarkup(createElement(TurnNavigator, {
    turns: links, scope: 'host:project:session', stream: { current: null }, unpin() {},
  }))
  expect(html).toContain('aria-label="Conversation navigation"')
  expect(html).toContain('aria-label="Jump to Check the preview"')
  expect(html).not.toContain('host:project')
})

test('repeat prompts have separate bookmark keys that survive changing from live to stored block IDs', () => {
  const turns = (sign: number) => chatTurnLinks([1, 2].map(n => ({ kind: 'user', id: sign * n, text: 'Continue' })))
  expect(turns(1).map(t => t.key)).toEqual(turns(-1).map(t => t.key))
  expect(turns(1)[0]?.key).not.toBe(turns(1)[1]?.key)
})

test('Superagent turn previews skip background events and keep prompts without replies', () => {
  const fields = { at: '2026-12-14T00:00:00Z', source: 'text' as const }
  const links = supervisorTurnLinks([
    { ...fields, id: 'a', role: 'user', text: 'Status' },
    { ...fields, id: 'b', role: 'xerxes', text: 'Running' },
    { ...fields, id: 'c', role: 'system', text: 'Script approved' },
    { ...fields, id: 'd', role: 'user', text: 'Status' },
  ])
  expect(links.map(t => [t.id, t.prompt, t.reply])).toEqual([['a', 'Status', 'Running'], ['d', 'Status', '']])
})
