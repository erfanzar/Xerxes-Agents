// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import type { Snapshot } from '../src/desktop/renderer/store.js'
import { compactTokens, LineageSection, machineOf, PullRequestRows, pullsOf, usageLabel, UsageSections } from '../src/desktop/renderer/ThreadDetailsSections.js'
import type { SessionRow } from '../src/desktop/renderer/types.js'
import type { PullRequest } from '../src/workspace/pullRequests.js'

const noop = () => {}
const pull = (number: number, extra: Partial<PullRequest> = {}): PullRequest =>
  ({ number, title: `Change ${number}`, url: `https://github.com/acme/app/pull/${number}`, state: 'open', checks: 'passed', current: false, ...extra })
const row = (id: string, status: string, extra: Partial<SessionRow> = {}): SessionRow =>
  ({ id, key: id, title: `Thread ${id}`, status, age: '', current: false, kind: 'main', turns: 1, messages: 2, cwd: '/w', untitled: false, ...extra })
const lineage = (sessions: SessionRow[], fleet: SessionRow[] = []) =>
  renderToStaticMarkup(<LineageSection snap={{ currentId: 'me', sessions, live: [] } as unknown as Snapshot} fleet={fleet} onAgents={noop} onOpenThread={noop} />)

test('pull requests show two rows, then how many more; unavailable is quiet and an error is not', () => {
  const html = renderToStaticMarkup(<PullRequestRows read={{ value: { pulls: [pull(365, { state: 'merged', current: true }), pull(371, { checks: 'failed' }), pull(372), pull(373)], has_more: true } }} />)
  for (const part of ['#365', 'data-state="merged"', '#371', 'data-checks="failed"', 'Show 2+ more', 'Opens in the browser']) expect(html).toContain(part)
  expect(html).not.toContain('#372')
  expect(renderToStaticMarkup(<PullRequestRows read={{ value: null }} />)).toBe('')
  expect(renderToStaticMarkup(<PullRequestRows read={{}} />)).toBe('')
  expect(renderToStaticMarkup(<PullRequestRows read={{ error: 'run gh auth login' }} />)).toContain('Pull requests unavailable')
})

test('lineage names the parent and branches, and spells out only failed or waiting threads', () => {
  const html = lineage([row('me', 'idle', { parentId: 'up' }), row('up', 'failed'), row('kid', 'working', { parentId: 'me' }), row('other', 'idle')], [row('agent', 'done', { kind: 'subagent' })])
  for (const part of ['Branched from: Thread up', '>Failed<', 'Branch of this thread: Thread kid', 'data-tone="working"', 'Previous agents']) expect(html).toContain(part)
  expect(html).not.toContain('>Working<')
  expect(html).not.toContain('Thread other')
  expect(lineage([], [row('agent', 'working', { kind: 'subagent' })])).toContain('1 working')
})

test('a thread with no parent, branches or agents has no Lineage section', () => {
  expect(lineage([row('me', 'idle'), row('other', 'idle')])).toBe('')
  // The parent was deleted or is outside the loaded list.
  expect(lineage([row('me', 'idle', { parentId: 'gone' })])).toBe('')
})

test('usage reads as the machine reports it and leaves out what is unknown', () => {
  expect([950, 62_100, 298_000, 999_800, 1_000_000].map(compactTokens)).toEqual(['950', '62.1k', '298k', '1m', '1m'])
  expect(usageLabel({ used: 15.8 * 1024 ** 3, total: 96 * 1024 ** 3 }, 1024)).toBe('15.8 GB / 96 GB')
  expect(usageLabel({ used: 1.39e12, total: 1.86e12 }, 1000)).toBe('1.39 TB / 1.86 TB')
  const html = renderToStaticMarkup(<UsageSections tokens={298_000} limit={1_000_000} machine={{ cpu_percent: null, memory: { used: 95, total: 100 }, disk: null }} />)
  expect(html).toContain('298k / 1m')
  expect(html).toContain('aria-valuenow="30"')
  expect(html).toContain('data-full="true"')
  for (const absent of ['CPU', 'Disk']) expect(html).not.toContain(absent)
  expect(renderToStaticMarkup(<UsageSections tokens={null} limit={null} machine={null} />)).toBe('')
})

test('replies without the data hide the section', () => {
  expect(pullsOf({ ok: true, available: false, pulls: [] })).toBeNull()
  expect(machineOf({ ok: true })).toBeNull()
})
