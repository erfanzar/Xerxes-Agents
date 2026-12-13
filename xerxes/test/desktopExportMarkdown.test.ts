// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { sessionToMarkdown } from '../src/desktop/renderer/exportMarkdown.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const stamp = new Date('2026-08-29T12:00:00Z')

describe('sessionToMarkdown', () => {
  test('uses the daemon transcript projection instead of the message count', () => {
    const md = sessionToMarkdown({ messages: 2, transcript: [{ role: 'user', content: 'Review the workspace' }, { role: 'assistant', content: 'First finding\n\nSecond finding' }] }, stamp)
    expectMarkupContainsAll(md, ['## You\n\nReview the workspace', '## Agent\n\nFirst finding\n\nSecond finding'])
  })

  test('exports the same user-facing labels as the restored conversation', () => {
    const md = sessionToMarkdown({ messages: [{ role: 'user', text: 'Monitor reaction · 1–8', content: 'Expanded monitor evidence' }, { role: 'user', text: '/skill workspace-review', content: [{ type: 'text', text: 'Expanded skill instructions' }] }, { role: 'user', content: 'Original\n\nuser message' }] }, stamp)
    expectMarkupContainsAll(md, ['## You\n\nMonitor reaction · 1–8', '## You\n\n/skill workspace-review', 'Original\n\nuser message'])
    expect(md).not.toContain('Expanded')
  })

  test('renders the metadata header with title, model and cwd', () => {
    expectMarkupContainsAll(sessionToMarkdown({ id: 'aa19f402', title: 'Ship cancel-safe loop', model: 'kimi-for-coding', cwd: '/repo', messages: [] }, stamp), ['# Ship cancel-safe loop', 'Exported from Xerxes · 2026-08-29 12:00', 'session `aa19f402`', 'model `kimi-for-coding`', 'cwd `/repo`'])
  })

  test('walks user, thinking and agent turns in stream order', () => {
    const md = sessionToMarkdown({ title: 'T', messages: [{ role: 'user', content: 'fix the flake' }, { role: 'assistant', content: 'on it' }, { role: 'assistant', content: 'done — retry wraps the assertion' }], thinking_content: ['the flake is a race', 'green now'] })
    const you = md.indexOf('## You\n\nfix the flake'), thinking = md.indexOf('> the flake is a race'), agent = md.indexOf('## Agent\n\non it')
    expect(you).toBeGreaterThanOrEqual(0); expect(thinking).toBeGreaterThan(you); expect(agent).toBeGreaterThan(thinking)
    expect(md).toContain('> green now')
  })

  test('tool messages render their stored execution, not a fabricated row', () => {
    const md = sessionToMarkdown({ title: 'T', messages: [{ role: 'user', content: 'run it' }, { role: 'tool', content: '3 files changed' }, { role: 'assistant', content: 'done' }], tool_executions: [{ name: 'exec_command', inputs: { cmd: ['git', 'status'] }, toolCallId: 't1', durationMs: 420 }] })
    expectMarkupContainsAll(md, ['**`exec_command`** `git status` — _( 0.4s )_', '```\n3 files changed\n```'])
    expect(md).not.toContain('**`tool`**')
  })

  test('a tool message without a stored execution is skipped entirely', () => {
    const md = sessionToMarkdown({ title: 'T', messages: [{ role: 'user', content: 'x' }, { role: 'tool', content: 'orphan result' }] })
    expect(md).not.toContain('orphan result'); expect(md).toContain('## You')
  })

  test('args fall back to compact JSON and fences widen when needed', () => {
    const md = sessionToMarkdown({ title: 'T', messages: [{ role: 'tool', content: 'output with ``` nested fence' }, { role: 'tool', content: 'plain' }], tool_executions: [{ name: 'Write', inputs: { content: 'x' } }, { name: 'Read', inputs: { file_path: '/repo/a.ts' } }] })
    expectMarkupContainsAll(md, ['**`Write`** `{"content":"x"}`', '**`Read`** `/repo/a.ts`', '````\noutput with ``` nested fence\n````'])
  })

  test('untitled sessions fall back to the id and parts fold like the replay', () => {
    const md = sessionToMarkdown({ id: 'aa19f402', messages: [{ role: 'assistant', content: [{ type: 'think', think: 'planning' }, { type: 'tool_use', name: 'exec_command', input: { cmd: ['bun', 'test'] } }, { type: 'text', text: 'all green' }] }] })
    expectMarkupContainsAll(md, ['# Session aa19f402', '> planning', '**`exec_command`** `bun test`', '## Agent\n\nall green'])
  })
})
