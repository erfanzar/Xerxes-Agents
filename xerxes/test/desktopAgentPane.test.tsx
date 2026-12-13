// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { AgentDetailsCard, AgentInspector, retainedAgentBlocks } from '../src/desktop/renderer/AgentInspector.js'
import { AgentMenu, agentMenuRows } from '../src/desktop/renderer/AgentSwitcher.js'
import type { SessionRow } from '../src/desktop/renderer/types.js'

const agent = (id: string, title: string, status: string, extra: Partial<SessionRow> = {}): SessionRow => ({ id, key: id, title, status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false, ...extra })
const inspect = (row: SessionRow, online = true, rows = [row]) => renderToStaticMarkup(createElement(AgentInspector, { row, rows, sessionKey: 'parent', online }))

test('the agent menu lists working agents first, keeps runtime order within a state, and filters by title or id', () => {
  const rows = [agent('a', 'Finished review', 'completed'), agent('b', 'Live probe', 'running'), agent('c', 'Broken build', 'failed'), agent('d', 'Second probe', 'working')]
  expect(agentMenuRows(rows).map(r => r.id)).toEqual(['b', 'd', 'c', 'a'])
  expect(agentMenuRows(rows, 'PROBE').map(r => r.id)).toEqual(['b', 'd'])
  expect(agentMenuRows(rows, 'c').map(r => r.id)).toContain('c')
  expect(agentMenuRows(rows, 'nothing-matches')).toEqual([])
})

test('the closed agent menu is one labelled trigger and renders no rows', () => {
  const html = renderToStaticMarkup(createElement(AgentMenu, { rows: [agent('a', 'Unique agent title', 'running')], label: '1 agent', title: 'Open a sub-agent', onPick: () => {} }))
  for (const s of ['aria-haspopup="menu"', 'aria-expanded="false"', '1 agent']) expect(html).toContain(s)
  expect(html).not.toContain('Unique agent title')
})

test('an open working agent takes the pane as a plain chat, with its details in the rail card', () => {
  const row = agent('child-1', 'Inspect reconnect', 'running', { agentDetails: { goal: 'Inspect the reconnect path', model: 'glm-5', baseAgent: 'researcher', summary: '', error: '', filesRead: [], filesWritten: ['src/a.ts'] } })
  const html = inspect(row)
  for (const s of ['class="agent-inspector agent-pane"', 'aria-label="Agent conversation"', 'class="msg-turn msg-turn--user"', 'Inspect the reconnect path', 'aria-label="Message this agent"', 'aria-label="Stop agent"', 'aria-label="Send to agent"', 'The task and other agents keep running']) expect(html).toContain(s)
  for (const gone of ['Assigned task', 'Base agent', 'glm-5', 'Runtime details', 'src/a.ts', 'aria-label="Retry agent"', 'agent-inspector__back']) expect(html).not.toContain(gone)
  const loading = inspect(agent('child-1b', 'Inspect reconnect', 'running', { agentDetails: { goal: 'Inspect the reconnect path', summary: 'Partial summary text', error: '', model: '', filesRead: [], filesWritten: [] } }))
  expect(loading).toContain('Loading the agent’s conversation…'); expect(loading).not.toContain('Partial summary text')
  const card = renderToStaticMarkup(createElement(AgentDetailsCard, { row, rows: [row], sessionKey: 'parent' }))
  for (const s of ['aria-label="Agent details"', 'Inspect reconnect', 'Working', 'Base agent', 'researcher', 'glm-5', 'Assigned task', 'Files changed', 'src/a.ts', 'Runtime details']) expect(card).toContain(s)
})

test('an older runtime’s retained summary still reads as a chat: task bubble, replies, one closed work group', () => {
  const calls = [{ id: 'c1', name: 'exec_command', verb: 'exec_command', arg: 'ls', dur: '0.1s', state: 'done' as const }]
  const blocks = retainedAgentBlocks({ summary: '', error: '', model: '', filesRead: [], filesWritten: [], notes: ['I’ll list the folder.', '  '], toolCalls: calls }, 'List the renderer folder', 'Listed 40 files.')
  expect(blocks.map(b => b.kind)).toEqual(['user', 'agent', 'tools', 'agent'])
  expect(blocks[0]).toMatchObject({ kind: 'user', text: 'List the renderer folder' })
  expect(blocks.at(-1)).toMatchObject({ kind: 'agent', text: 'Listed 40 files.' })
  expect(retainedAgentBlocks(undefined, '', '')).toEqual([])
})

test('a finished agent offers retry instead of stop, and a disconnected one disables its dock', () => {
  const html = inspect(agent('child-2', 'Done review', 'completed'))
  for (const s of ['aria-label="Retry agent"', 'aria-label="Follow-up for retry"']) expect(html).toContain(s)
  expect(html).not.toContain('aria-label="Stop agent"')
  const offline = inspect(agent('child-3', 'Live', 'running'), false, [])
  expect(offline).toMatch(/<fieldset class="agent-dock composer-wrap" disabled/); expect(offline).toContain('Disconnected')
})

test('an unconfirmed spawn request shows a read-only bar and no controls', () => {
  const html = inspect(agent('call:0', 'Pending spawn', 'starting', { agentDetails: { provisional: true, goal: 'Review code', summary: '', error: '', model: '', filesRead: [], filesWritten: [] } }))
  for (const s of ['agent-dock--readonly', 'Not controllable yet.']) expect(html).toContain(s)
  for (const gone of ['aria-label="Stop agent"', 'aria-label="Message this agent"']) expect(html).not.toContain(gone)
})
