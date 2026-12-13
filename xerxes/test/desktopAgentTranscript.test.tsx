// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { keyedActivityGroups } from '../src/desktop/renderer/activityGroups.js'
import { AgentTranscriptFeed } from '../src/desktop/renderer/AgentInspector.js'
import { agentHistoryBlocks, agentLiveEventOf, agentTranscriptBlocks, liveAgentBlocks, prependAgentHistory, readAgentHistory, refreshAgentHistory, retainLiveEvents, settleSavedTools, toolIdsOf, type HistoryAction } from '../src/desktop/renderer/agentTranscript.js'
import { BlockView } from '../src/desktop/renderer/App.js'
import type { Block, ToolItem } from '../src/desktop/renderer/types.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const say = (id: string, content: string, thinking?: string): HistoryAction => ({ id, messages: [{ role: 'assistant', content }], executions: [], thinking: thinking ? [thinking] : [] })
const call = (id: string, callId: string, name: string, args: unknown, result?: string): HistoryAction => ({
  id, executions: [{ toolCallId: callId, name, durationMs: 1500 }], thinking: [],
  messages: [{ role: 'assistant', content: '', tool_calls: [{ id: callId, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }, ...(result === undefined ? [] : [{ role: 'tool', tool_call_id: callId, content: result }])],
})
const tools = (blocks: readonly Block[]): ToolItem[] => blocks.flatMap(b => b.kind === 'tools' ? [...b.items] : [])

const actions: HistoryAction[] = [
  { id: '0:message', messages: [{ role: 'user', content: 'Fix reconnect' }], executions: [], thinking: [] },
  say('1:message', 'Reading the controller first.', 'Find where the session is restored.'),
  call('2:tool:0', 'c-run', 'exec_command', { cmd: 'bun', args: ['test', 'recovery'] }, JSON.stringify({ stdout: '1 fail\n', stderr: 'boom\n', exitCode: 1 })),
  call('3:tool:0', 'c-edit', 'FileEditTool', { file_path: 'src/a.ts', old_string: 'a\n', new_string: 'b\nc\n' }, 'Applied 1 replacement(s).'),
  call('4:tool:0', 'c-denied', 'exec_command', { cmd: 'rm' }, 'Tool execution failed: denied'),
  call('5:tool:0', 'c-pending', 'exec_command', { cmd: 'bun', args: ['test'] }),
]

test('a saved page folds into the main transcript blocks: prose, reasoning, commands, edits and failures', () => {
  const blocks = agentHistoryBlocks(actions, new Map(), true)
  expect(blocks.map(b => b.kind)).toEqual(['user', 'thinking', 'agent', 'tools', 'tools', 'tools', 'tools'])
  expect(keyedActivityGroups(blocks).map(g => g.blocks.map(b => b.kind))).toEqual([['user'], ['thinking'], ['agent'], ['tools', 'tools', 'tools', 'tools']])
  const items = tools(blocks)
  expect(items.map(i => i.id)).toEqual(['c-run', 'c-edit', 'c-denied', 'c-pending'])
  expect(items.find(i => i.id === 'c-run')).toMatchObject({ state: 'done', dur: '1.5s' })
  expect(items.find(i => i.id === 'c-edit')).toMatchObject({ path: 'src/a.ts', diff: { adds: 2, dels: 1 } })
  expect(items.find(i => i.id === 'c-denied')).toMatchObject({ state: 'failed' })
  expect(items.find(i => i.id === 'c-pending')).toMatchObject({ state: 'working' })
  expect(items.find(i => i.id === 'c-pending')?.error).toBeUndefined()
  expect(tools(agentHistoryBlocks(actions, new Map(), false)).find(i => i.id === 'c-pending')).toMatchObject({ state: 'failed', error: 'The agent stopped before this call returned a result.' })
})

test('block ids stay stable across reads of the same actions', () => {
  const ids = new Map<string, number>(), first = agentHistoryBlocks(actions.slice(0, 3), ids, true).map(b => b.id)
  expect(agentHistoryBlocks(actions, ids, true).map(b => b.id).slice(0, first.length - 1)).toEqual(first.slice(0, -1))
})

test('the inspect reply says whether history is unsupported, unavailable or a page', () => {
  expect(readAgentHistory({ ok: true, agent: {} })).toEqual({ kind: 'unsupported' })
  expect(readAgentHistory({ ok: true, history: null, history_note: 'Not saved.' })).toEqual({ kind: 'unavailable', note: 'Not saved.' })
  const read = readAgentHistory({ ok: true, history: { actions, has_more: false, before: null, clipped: true } })
  expect(read.kind).toBe('page')
  if (read.kind === 'page') expect(read.clipped).toBe(true)
  expect(() => readAgentHistory({ history: { actions: 'no', has_more: false, before: null } })).toThrow()
})

test('a fresh newest page keeps older loaded actions and paging prepends without duplicates', () => {
  const page = (list: HistoryAction[], before: string | null) => ({ actions: list, has_more: before !== null, before })
  const paged = prependAgentHistory(refreshAgentHistory(null, page(actions.slice(3), 'cursor-3'), false), page(actions.slice(0, 4), null), false)
  expect(paged.actions.map(a => a.id)).toEqual(actions.map(a => a.id))
  expect(paged.more).toBe(false)
  const later = refreshAgentHistory(paged, page([...actions.slice(4), say('6:message', 'Done.')], 'cursor-4'), false)
  expect(later.actions.map(a => a.id)).toEqual([...actions.map(a => a.id), '6:message'])
  expect(later.more).toBe(false)
})

test('live subagent_event envelopes fold for exactly this agent, using the full fields', () => {
  const env = (agent: string, type: string, payload: Record<string, unknown>) => ({ agent_id: agent, event: { type, payload } })
  const nested = { agent_id: 'parent-agent', event: { type: 'subagent_event', payload: env('me', 'text_part', { text: '…tail', text_full: 'Whole **reply**' }) } }
  expect(agentLiveEventOf(nested, 'me')?.type).toBe('text_part')
  for (const [ev, id] of [[nested, 'parent-agent'], [env('other', 'tool_call', { id: 'x' }), 'me'], [env('me', 'usage', {}), 'me']] as const) expect(agentLiveEventOf(ev, id)).toBeNull()
  const events = [
    agentLiveEventOf(env('me', 'think_part', { think: 'Plan it.' }), 'me')!, agentLiveEventOf(nested, 'me')!,
    agentLiveEventOf(env('me', 'tool_call', { id: 'c-run', name: 'exec_command', arguments: 'preview' }), 'me')!,
    agentLiveEventOf(env('me', 'tool_call', { id: 'l-1', name: 'exec_command', arguments: 'bun …', arguments_full: JSON.stringify({ cmd: 'bun', args: ['test'] }) }), 'me')!,
    agentLiveEventOf(env('me', 'tool_result', { tool_call_id: 'l-1', name: 'exec_command', return_value: 'short', result_full: JSON.stringify({ stdout: 'all 8 pass\n', exitCode: 0 }), duration_ms: 900 }), 'me')!,
    agentLiveEventOf(env('me', 'tool_call', { id: 'l-2', name: 'exec_command', arguments_full: JSON.stringify({ cmd: 'rm' }) }), 'me')!,
    agentLiveEventOf(env('me', 'tool_result', { tool_call_id: 'l-2', name: 'exec_command', return_value: 'Permission denied', permitted: false }), 'me')!,
  ]
  const saved = agentHistoryBlocks(actions, new Map(), true), live = liveAgentBlocks(events, toolIdsOf(saved), true), items = tools(live)
  expect(live.map(b => b.kind)).toEqual(['thinking', 'agent', 'tools'])
  expect(live.find(b => b.kind === 'agent')).toMatchObject({ text: 'Whole **reply**' })
  expect(items.map(i => i.id)).toEqual(['l-1', 'l-2'])
  expect(JSON.parse(items[0]!.input)).toEqual({ cmd: 'bun', args: ['test'] })
  expect(items[0]).toMatchObject({ state: 'done', dur: '0.9s' })
  expect(items[0]!.output).toContain('all 8 pass')
  expect(items[1]).toMatchObject({ state: 'failed' })
  expect(agentTranscriptBlocks(saved, live, true).length).toBe(saved.length + live.length)
})

test('a live result settles a saved running call, and a fresh page retires covered events', () => {
  const saved = agentHistoryBlocks(actions, new Map(), true)
  const result = { type: 'tool_result', payload: { tool_call_id: 'c-pending', name: 'exec_command', result_full: JSON.stringify({ stdout: 'ok\n', exitCode: 0 }), duration_ms: 2000 }, seq: 1 }
  const settled = tools(settleSavedTools(saved, [result])).find(i => i.id === 'c-pending')
  expect(settled).toMatchObject({ state: 'done', dur: '2.0s' })
  expect(settled?.output).toContain('ok')
  const evs = [result, { type: 'text_part', payload: { text: 'old' }, seq: 2 }, { type: 'text_part', payload: { text: 'new' }, seq: 5 }]
  expect(retainLiveEvents(evs, 3, { actions, has_more: false, before: null }).map(e => e.seq)).toEqual([1, 5])
  expect(retainLiveEvents(evs, 3, { actions: [...actions.slice(0, 5), call('5:tool:0', 'c-pending', 'exec_command', {}, 'ok')], has_more: false, before: null }).map(e => e.seq)).toEqual([5])
})

test('a saved reply still being written carries the streaming caret only while the agent works', () => {
  const saved = agentHistoryBlocks([say('0:message', 'Partial reply')], new Map(), true)
  expect(agentTranscriptBlocks(saved, [], true).at(-1)).toMatchObject({ kind: 'agent', streaming: true })
  expect(agentTranscriptBlocks(saved, [], false).at(-1)).toMatchObject({ kind: 'agent', streaming: false })
})

test('the inspector feed renders with the main conversation components', () => {
  const html = renderToStaticMarkup(createElement(AgentTranscriptFeed, { blocks: agentHistoryBlocks(actions.slice(0, 4), new Map(), false), active: false }))
  expectMarkupContainsAll(html, ['msg msg--agent', 'Reading the controller first.', 'class="activity-group', 'msg--user'])
  expect(renderToStaticMarkup(createElement(AgentTranscriptFeed, { blocks: [], active: true }))).toContain('Waiting for the agent')
})

test('human commands keep the original spelling, spaces and text without turning paths into labels', () => {
  const user = (text: string) => renderToStaticMarkup(createElement(BlockView, { block: { kind: 'user', text, id: 1 } }))
  expect(user('/swarm   review this')).toContain('<span class="msg__command">/swarm</span>   review this')
  expect(user('/immortals')).toContain('msg__command')
  expect(user('/swarm/file.md')).not.toContain('msg__command')
  expect(user('hey')).not.toContain('msg__command')
  const notice = renderToStaticMarkup(createElement(BlockView, { block: { kind: 'notice', id: 2, error: false, text: 'Immortals · #21 from @reviewer' } }))
  expect(notice).toContain('posted #21')
  expect(notice).not.toContain('msg--user')
})
