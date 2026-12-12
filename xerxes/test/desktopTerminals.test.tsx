// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { TerminalCard } from '../src/desktop/renderer/TerminalsPanel.js'
import type { TerminalRow } from '../src/desktop/renderer/types.js'

test('terminal rows show the complete command once and expose only supported controls', () => {
  const row: TerminalRow = { id: 'terminal-1', kind: 'foreground', label: 'bun test src/…', command: 'bun test src/deep/workspace/session.test.ts', cwd: '/repo', running: false, startedAt: 1000, endedAt: 2000, exitCode: 1, outputChars: 100, canWrite: false, canInterrupt: false, canKill: false }
  const html = renderToStaticMarkup(createElement(TerminalCard, { row, online: true }))
  expect(html.split(row.command)).toHaveLength(2)
  expect(html).toContain('exit 1')
  expect(html).toContain('ended')
  expect(html).not.toContain('Interrupt')
  expect(html).not.toContain('Kill')
  const running = renderToStaticMarkup(createElement(TerminalCard, { row: { ...row, running: true, exitCode: null, canInterrupt: true }, online: true }))
  expect(running).toContain('Interrupt')
  expect(running).not.toContain('Kill')
})

test('overnight terminal records give each clock a date and identify the inspected process', () => {
  const start = new Date(2022, 11, 31, 23, 59)
  const end = new Date(2023, 0, 1, 0, 1)
  const row: TerminalRow = {
    id: 'overnight', kind: 'foreground', label: 'shell', command: 'bun test', cwd: '/repo',
    running: false, startedAt: start.getTime(), endedAt: end.getTime(), exitCode: 0, outputChars: 10,
    canWrite: false, canInterrupt: false, canKill: false,
  }
  const html = renderToStaticMarkup(createElement(TerminalCard, { row, online: true }))
  for (const date of [start, end]) {
    expect(html).toContain(date.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' }))
  }
  const id = html.match(/class="terminal-row__identity" id="([^"]+)"/)?.[1]
  expect(id).toBeDefined()
  expect(html).toContain('aria-labelledby="' + id + '"')
  expect(html).toContain('aria-describedby="' + id + '" aria-expanded="false"')
})
