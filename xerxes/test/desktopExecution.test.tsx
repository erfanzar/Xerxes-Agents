// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { activityGroupKey, groupActivity, keyedActivityGroups } from '../src/desktop/renderer/activityGroups.js'
import { AgentDetailsCard, AgentInspector } from '../src/desktop/renderer/AgentInspector.js'
import { activityFleetRows, AgentRoster } from '../src/desktop/renderer/AgentRoster.js'
import { BlockBuilder, blocksFromStoredMessages } from '../src/desktop/renderer/blocks.js'
import { CommandActivity } from '../src/desktop/renderer/CommandActivity.js'
import { ExecutionDetails, executionView, ToolCallRow, ToolCallsSection } from '../src/desktop/renderer/Execution.js'
import { OutputViewer, readableOutput } from '../src/desktop/renderer/OutputViewer.js'
import type { SessionRow, ToolItem } from '../src/desktop/renderer/types.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const item: ToolItem = { id: 'call-1', name: 'exec_command', verb: 'exec_command', arg: 'sed', dur: '0.0s', state: 'done', input: JSON.stringify({ cmd: 'sed', args: ['-n', '10,20p', 'path with spaces/file.ts'] }), output: JSON.stringify({ stdout: 'function run() {\n  return 1\n}\n', stderr: '', exitCode: 0, cwd: '/repo' }) }
const subRow = (id: string, o: Partial<SessionRow> = {}): SessionRow => ({ id, key: id, title: id, status: 'completed', age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false, ...o })
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }

test('rejected spawn evidence replaces stale pending status without mislabelling confirmed children', () => {
  const failure = 'Tool execution failed: Agent provider profile unavailable: zai'
  const member = { key: 'spawn:0', title: 'Derive QKV probe', status: 'working', baseAgent: 'researcher', model: 'glm-5.3-flash', providerProfile: 'zai', prompt: 'Inspect the permutation' }
  const blocks = [{ kind: 'tools' as const, id: 1, running: false, items: [{ ...item, id: 'spawn', output: failure }] }, { kind: 'agents' as const, id: 2, members: [member, { ...member, key: 'spawn:1', runtimeId: 'real-child' }] }]
  const rows = activityFleetRows([], blocks)
  expect(rows[0]).toMatchObject({ status: 'failed', agentDetails: { error: failure, model: member.model, providerProfile: 'zai' } })
  expect(rows[1]?.status).toBe('starting')
  const html = renderToStaticMarkup(createElement(AgentInspector, { row: rows[0]!, rows, sessionKey: 'parent', online: true }))
  const card = renderToStaticMarkup(createElement(AgentDetailsCard, { row: rows[0]!, rows, sessionKey: 'parent' }))
  expectMarkupContainsAll(card, ['Requested model', 'glm-5.3-flash'])
  expect(card).not.toContain('Not assigned yet')
  expect(html).toContain('spawn request failed')
  notContainsAll(html, ['Waiting for the runtime', 'Not assigned yet', 'Stop agent'])
  expect(activityFleetRows([], [...blocks, { kind: 'user', id: 3, text: 'Next turn' }, { kind: 'agents', id: 4, members: [{ ...member, key: 'spawn:2', title: 'Next turn probe' }] }]).find(r => r.id === 'spawn:2')).toMatchObject({ status: 'starting' })
})

test('failed model discovery stays failed after live delivery and saved history replay', () => {
  const failure = 'Tool execution failed: Function_list_available_models: Provider profile unavailable'
  const call = { id: 'models', type: 'function', function: { name: 'list_available_models', arguments: '{"provider_profile":""}' } }
  const messages = [{ role: 'assistant', content: '', tool_calls: [call] }, { role: 'tool', tool_call_id: 'models', content: failure }]
  const live = new BlockBuilder()
  live.push('tool_call', { id: call.id, name: call.function.name, arguments: call.function.arguments })
  live.push('tool_result', { tool_call_id: call.id, return_value: failure, permitted: true })
  for (const blocks of [live.all(), blocksFromStoredMessages(messages), blocksFromStoredMessages(messages, { executions: [{ toolCallId: call.id, name: call.function.name, result: failure, permitted: true }] })]) {
    const block = blocks.find(b => b.kind === 'tools')
    if (block?.kind !== 'tools') throw new Error('Missing failed tool')
    const tool = block.items[0]!
    expect(tool).toMatchObject({ state: 'failed', error: failure, output: failure })
    expect(renderToStaticMarkup(createElement(ToolCallRow, { item: tool, label: 'List available models' }))).toContain('Failed')
    notContainsAll(renderToStaticMarkup(createElement(ExecutionDetails, { item: tool })), ['Completed', 'class="execution__error"'])
  }
  expect(blocksFromStoredMessages([messages[0], { role: 'tool', tool_call_id: 'models', content: 'Documentation mentions Tool execution failed: as an example.' }])[0]).toMatchObject({ kind: 'tools', items: [{ state: 'done' }] })
  expect(blocksFromStoredMessages([messages[0], { role: 'tool', tool_call_id: 'models', content: 'Cancelled before execution.' }], { executions: [{ toolCallId: 'models', permitted: false, result: 'Cancelled before execution.' }] })[0]).toMatchObject({ kind: 'tools', items: [{ state: 'failed', error: 'Cancelled before execution.' }] })
  expect(blocksFromStoredMessages(messages, { executions: [{ toolCallId: 'models', permitted: true, error: 'Explicit failure' }] })[0]).toMatchObject({ kind: 'tools', items: [{ error: 'Explicit failure' }] })
})

test('collapsed calls do not construct large output viewers', () => {
  const html = renderToStaticMarkup(createElement(ToolCallRow, { label: 'Exec command', item: { ...item, output: 'Large result line\n'.repeat(10_000) } }))
  expect(html).toContain('Exec command')
  notContainsAll(html, ['Large result line', 'execution__viewer'])
  expect(html.length).toBeLessThan(3000)
})

test('collapsed tool rows show complete command arguments and surface nonzero exit failures', () => {
  const html = renderToStaticMarkup(createElement(ToolCallRow, { label: 'Exec command', item: { ...item, output: JSON.stringify({ exitCode: 2, stderr: 'Permission denied' }) } }))
  expectMarkupContainsAll(html.slice(0, html.indexOf('</summary>')), ['10,20p', 'path with spaces/file.ts', 'Failed', 'Permission denied'])
})

test('agent roster puts active work first and collapses failed and completed history', () => {
  const html = renderToStaticMarkup(createElement(AgentRoster, { rows: [subRow('a', { title: 'Completed review' }), subRow('b', { title: 'Active review', status: 'running' }), subRow('c', { title: 'Failed review', status: 'failed', agentDetails: { summary: 'Checked cancellation', error: 'Permission denied', model: 'test-model', toolCount: 4, filesRead: ['src/deep/path.ts'], filesWritten: [] } })] }))
  expect(html.indexOf('Active review')).toBeLessThan(html.indexOf('Failed review'))
  expect(html.indexOf('Past agents')).toBeLessThan(html.indexOf('Failed review'))
  expect(html.indexOf('Active review')).toBeLessThan(html.indexOf('Completed review'))
  expectMarkupContainsAll(html, ['2 · 1 failed', 'Permission denied', 'src/deep/path.ts', '4 tools'])
  expect(html).not.toContain('0 turns')
})

test("an agent's tool calls are folded behind one closed header and not rendered until opened", () => {
  const calls: ToolItem[] = Array.from({ length: 100 }, (_, i) => ({ ...item, id: `c${i}`, arg: `unique-target-${i}`, ...(i === 3 ? { state: 'working' as const } : {}) }))
  const html = renderToStaticMarkup(createElement(ToolCallsSection, { items: calls }))
  expectMarkupContainsAll(html, ['<details class="toolcalls">', 'Tool calls', '>100<', '1 running'])
  notContainsAll(html, ['<details class="toolcalls" open', 'unique-target-0'])
  const row = subRow('a', { title: 'Busy agent', status: 'running', agentDetails: { toolCalls: calls } })
  const inspector = renderToStaticMarkup(createElement(AgentInspector, { row, rows: [row], sessionKey: 'parent', online: false }))
  expect(inspector).toContain('class="activity-group')
  notContainsAll(inspector, ['<details class="activity-group is-running" open', 'unique-target-0'])
})

test('execution decodes output line breaks and safely displays argument boundaries', () => {
  const view = executionView(item)
  expect(view.command).toBe("sed -n 10,20p 'path with spaces/file.ts'")
  expect(view.stdout).toBe('function run() {\n  return 1\n}\n')
  expectMarkupContainsAll(renderToStaticMarkup(createElement(ExecutionDetails, { item })), ['aria-label="Command output" tabindex="0">function run() {\n  return 1\n}', '<summary>Raw details</summary>', 'Copy command'])
})

test('nonzero results expose failure and stderr even without a transport error', () => {
  expectMarkupContainsAll(renderToStaticMarkup(createElement(ExecutionDetails, { item: { ...item, output: JSON.stringify({ stdout: '', stderr: 'Permission denied\n', exitCode: 2 }) } })), ['Failed · Exit 2', 'Permission denied\n'])
})

test('plain output and malformed payloads remain visible without invented success data', () => {
  const html = renderToStaticMarkup(createElement(ExecutionDetails, { item: { ...item, output: 'partial { output', error: 'Cancelled by user', state: 'failed' } }))
  expectMarkupContainsAll(html, ['partial { output', 'Cancelled by user'])
  expect(html).not.toContain('Exit 0')
})

test('activity grouping preserves prose and keeps approval operations outside disclosures', () => {
  const blocks = [{ kind: 'thinking' as const, id: 1, text: 'Inspect', streaming: false }, { kind: 'tools' as const, id: 2, items: [item], running: false }, { kind: 'agent' as const, id: 3, text: 'Result', streaming: false }]
  expect(groupActivity(blocks).map(g => g.length)).toEqual([2, 1])
  expect(groupActivity(blocks, item.id).map(g => g.length)).toEqual([2, 1])
  expect(groupActivity(blocks).flat()).toEqual(blocks)
})

test('activity identity survives tool results, subsequent calls and turn finalization', () => {
  for (const error of ['', 'Permission denied', 'Cancelled by user']) {
    const b = new BlockBuilder()
    b.push('think_part', { think: 'Inspect the files' })
    b.push('tool_call', { id: 'first-call', name: 'read_file', arguments: { path: 'README.md' } })
    const key = activityGroupKey(groupActivity(b.snapshot(true))[0]!)
    b.push('tool_result', { tool_call_id: 'first-call', return_value: 'Contents', error })
    b.push('tool_call', { id: 'second-call', name: 'exec_command', arguments: { cmd: 'bun test' } })
    expect(activityGroupKey(groupActivity(b.snapshot(true))[0]!)).toBe(key)
    b.push('tool_result', { tool_call_id: 'second-call', return_value: 'Tests passed' })
    b.finalize()
    expect(activityGroupKey(groupActivity(b.snapshot(false))[0]!)).toBe(key)
  }
})

test('reused call IDs in different turns get separate disclosure identities', () => {
  const groups = keyedActivityGroups([{ kind: 'user', id: 1, text: 'First request' }, { kind: 'tools', id: 2, items: [item], running: false }, { kind: 'user', id: 3, text: 'Second request' }, { kind: 'tools', id: 4, items: [item], running: false }])
  expect(groups[1]!.key).not.toBe(groups[3]!.key)
})

test('completed agent history is collapsed without hiding failures or active agents', () => {
  const html = renderToStaticMarkup(createElement(AgentRoster, { rows: [subRow('done', { title: 'Finished research', agentDetails: { toolCount: 0 } }), subRow('live', { title: 'Research in progress', status: 'running' })] }))
  expect(html).toContain('<details class="agent-roster__history">')
  expect(html.indexOf('Research in progress')).toBeLessThan(html.indexOf('agent-roster__history'))
  expect(html.indexOf('Finished research')).toBeGreaterThan(html.indexOf('agent-roster__history'))
  expect(html).not.toContain('0 tools')
})

test('reasoning owns the work group before tools, notices and agents arrive', () => {
  const b = new BlockBuilder()
  b.push('think_part', { think: 'Inspect' })
  const initial = keyedActivityGroups(b.snapshot(true))[0]!.key
  b.push('tool_call', { id: 'slow-call', name: 'exec_command', arguments: { cmd: 'bun test' } })
  b.push('notification', { message: 'Background agent completed' })
  b.pushAgents([{ key: 'child', title: 'Reviewer', status: 'working' }])
  const during = b.snapshot(true), groups = keyedActivityGroups(during)
  expect(groups[0]!.key).toBe(initial)
  expect(groups.filter(g => g.blocks.some(bl => bl.kind === 'agents'))).toEqual([expect.objectContaining({ blocks: [expect.objectContaining({ kind: 'agents' })] })])
  const toolsBlock = during.find(bl => bl.kind === 'tools')
  expect(toolsBlock?.kind === 'tools' && toolsBlock.items[0]?.state).toBe('working')
  b.push('tool_result', { tool_call_id: 'slow-call', return_value: 'kept result' })
  expect(b.snapshot(true).filter(bl => bl.kind === 'tools')).toHaveLength(1)
  b.finalize()
  expect(keyedActivityGroups(b.snapshot(false))[0]!.key).toBe(initial)
  expect(b.snapshot(false).some(bl => bl.kind === 'tools' && bl.items[0]?.output === 'kept result')).toBe(true)
})

test('unconfirmed spawn requests stay visible without fake agent controls', () => {
  const rows = activityFleetRows([], [{ kind: 'agents', id: 1, members: [{ key: 'call:0', title: 'Review code', status: 'working' }] }])
  expect(rows).toHaveLength(1)
  expect(rows[0]?.agentDetails?.provisional).toBe(true)
  const html = renderToStaticMarkup(createElement(AgentRoster, { rows }))
  expect(html).toContain('Awaiting runtime status')
  expect(html).not.toContain('Stop agent')
  expect(activityFleetRows([{ ...rows[0]!, id: 'real-id', status: 'working', agentDetails: undefined }], [{ kind: 'agents', id: 1, members: [{ key: 'call:0', runtimeId: 'real-id', title: 'Different title', status: 'working' }] }])).toHaveLength(1)
})

test('long commands use a collapsed compact summary without constructing output', () => {
  const html = renderToStaticMarkup(createElement(CommandActivity, { row: { id: 'command-1', kind: 'shell', title: 'env ' + 'LONG_VARIABLE=value '.repeat(80) + 'bun test', detail: '/repo', state: 'running' }, sessionKey: 'session', online: true }))
  expectMarkupContainsAll(html, ['command-activity__preview', '>running<'])
  notContainsAll(html, ['Shell command', 'aria-label="Command output"', '<strong>env '])
})

test('agent inspection keeps a spawn selection mapped to its renamed runtime identity', () => {
  const member = { key: 'spawn:0', runtimeId: 'runtime-child', title: 'Requested title', status: 'working', baseAgent: 'reviewer', prompt: 'Check cancellation and reconnect' }
  const result = activityFleetRows([subRow('runtime-child', { title: 'Runtime renamed title', status: 'running' })], [{ kind: 'agents', id: 1, members: [member] }])
  expect(result).toHaveLength(1)
  expect(result[0]?.agentDetails).toMatchObject({ requestKey: 'spawn:0', baseAgent: 'reviewer', goal: 'Check cancellation and reconnect' })
  expect(activityFleetRows([], [{ kind: 'agents', id: 1, members: [member] }])[0]?.agentDetails).toMatchObject({ provisional: true, baseAgent: 'reviewer', goal: member.prompt })
})

test('output viewer decodes valid strings and envelopes, preserves literal paths and malformed logs', () => {
  expect(readableOutput(JSON.stringify('first\nsecond'))).toBe('first\nsecond')
  expect(readableOutput(JSON.stringify({ output: 'first\nsecond' }))).toBe('first\nsecond')
  for (const raw of ['C:\\new\\test', 'partial {"output":', '<script>alert(1)</script>']) expect(readableOutput(raw)).toBe(raw)
  const html = renderToStaticMarkup(createElement(OutputViewer, { text: '<script>alert(1)</script>\nActual output' }))
  expectMarkupContainsAll(html, ['&lt;script&gt;', 'Wrap lines', 'Copy output', 'Expand output'])
  notContainsAll(html, ['<script>', '<dialog'])
})

test('compact output viewer trims trailing blank lines without inflating line counts or mutating full mode', () => {
  const compactHtml = renderToStaticMarkup(createElement(OutputViewer, { text: 'eyvan/sdk/commands/head_discovery.py:75: def url(self) -> str | None:\neyvan/sdk/commands/head_discovery.py:83: return None\n\n  \n', compact: true }))
  expect(compactHtml).toContain('return None</pre>')
  expect(compactHtml).not.toContain('return None\n</pre>')
  const fourteenHtml = renderToStaticMarkup(createElement(OutputViewer, { text: `${Array.from({ length: 14 }, (_, i) => `line ${i + 1}`).join('\n')}\n\n`, compact: true }))
  expect(fourteenHtml).toContain('line 14</pre>')
  expect(fourteenHtml).not.toContain('Show all')
  expect(renderToStaticMarkup(createElement(OutputViewer, { text: 'kept\n\n', compact: false }))).toContain('kept\n\n</pre>')
})

test('expanded execution unifies raw details and copy actions inside one compact footer row', () => {
  const html = renderToStaticMarkup(createElement(ExecutionDetails, { item }))
  const footerIndex = html.indexOf('<div class="execution__footer">')
  expect(footerIndex).toBeGreaterThan(-1)
  const footer = html.slice(footerIndex)
  expectMarkupContainsAll(footer, ['<details class="execution__raw"><summary>Raw details</summary>', '<div class="execution__actions">', 'Copy command', 'Copy output', 'Copy arguments'])
  expect(footer.indexOf('class="execution__raw"')).toBeLessThan(footer.indexOf('class="execution__actions"'))
  expect(html).toContain('return 1\n}</pre>')
  const emptyHtml = renderToStaticMarkup(createElement(ExecutionDetails, { item: { id: 'call-empty', name: 'noop', verb: 'noop', arg: '', dur: '0.0s', state: 'done', input: '', output: '' } }))
  expectMarkupContainsAll(emptyHtml, ['<div class="execution__footer">', '<details class="execution__raw">'])
  expect(emptyHtml).not.toContain('class="execution__actions"')
})

test('layout.css and vibes.css eliminate nested tool pre fills, stacked footer margins, and user bubble bottom dead space', async () => {
  const [layoutCss, vibesCss] = await Promise.all(['layout.css', 'vibes.css'].map(f => Bun.file(new URL(`../src/desktop/renderer/${f}`, import.meta.url)).text()))
  expectMarkupContainsAll(layoutCss!, [
    '.execution-row[open]>.execution{display:grid;gap:6px;margin:4px 0 6px;padding:8px 12px;border:1px solid var(--x-hairline);border-radius:min(var(--r-md,10px),10px);background:var(--x-card)}',
    '.execution :is(.output-viewer--compact .output-viewer__text,.execution__error pre){margin:0;padding:0;border:0;border-radius:0;background:transparent;',
    '.execution__footer{display:flex;flex-wrap:wrap;align-items:flex-start;justify-content:space-between;gap:4px 12px;margin-top:2px;padding-top:6px;border-top:1px solid var(--x-hairline);',
    '.execution__footer .execution__raw[open]{flex:1 0 100%;max-width:100%;opacity:1}',
    '.msg-turn--user>.msg__actions{position:absolute;top:6px;right:6px;z-index:2;margin-top:0;pointer-events:none}',
    '.msg-turn--user:is(:hover,:focus-within)>.msg__actions{pointer-events:auto}',
  ])
  expectMarkupContainsAll(vibesCss!, [
    '.activity-group__body .execution-row[open]>.execution{padding:8px 12px;gap:6px;border:1px solid var(--x-hairline);background:var(--x-card)}',
    '.activity-group__body .output-viewer{margin:0}',
    '.activity-group__body .output-viewer--compact .output-viewer__text{background:transparent;border:0;border-radius:0;margin:0;padding:0}',
    '.msg-turn--user{position:relative;display:flex;flex-direction:row;flex-wrap:wrap;justify-content:flex-end;align-items:flex-end;column-gap:4px;max-width:100%}',
    '.msg-turn--user>.msg__actions{position:static;order:1;flex:none;align-self:flex-end;margin:0 0 8px;pointer-events:none}',
    '.msg-turn--user:is(:hover,:focus-within)>.msg__actions{pointer-events:auto}',
  ])
  expect(vibesCss).not.toContain('.activity-group__body .execution__raw{display:block;margin-top:6px;')
})

test('prose deltas reuse agent cards and rosters while member changes and new turns refresh them', () => {
  const b = new BlockBuilder(), rows: SessionRow[] = [], member = { key: 'spawn:0', title: 'Review', status: 'working' } as const
  b.pushAgents([member])
  const before = b.snapshot(true), fleet = activityFleetRows(rows, before)
  b.push('think_part', { think: 'More reasoning' })
  const after = b.snapshot(true)
  expect(after.find(bl => bl.kind === 'agents')).toBe(before[0])
  expect(activityFleetRows(rows, after)).toBe(fleet)
  b.pushAgents([{ ...member, status: 'done' }])
  const updated = activityFleetRows(rows, b.snapshot(true))
  expect(updated[0]?.status).toBe('done')
  expect(updated).not.toBe(fleet)
  expect(activityFleetRows(rows, [])).toEqual([])
})
