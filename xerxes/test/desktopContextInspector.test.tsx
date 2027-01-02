// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, test } from 'bun:test'
import { contextSections, parseContextPage } from '../src/desktop/renderer/ContextInspector.js'
const page = () => ({ ok:true, generation:'gen-1', controls_revision:1, note:'Local estimate', section:'memory', offset:0, next_offset:20, sections:contextSections.map(id=>({id,count:21,available:true,estimated_tokens:200,provenance:'Saved session'})), entries:[{index:0,title:'Project notes',text:'Retained source text',estimated_tokens:10,truncated:false,control:{scope:'project',path:'notes.md',pinned:false,excluded:false}}] })
test('context inspector preserves paging generation, source identity and revision',()=>{const result=parseContextPage(page(),'memory',0);expect(result.generation).toBe('gen-1');expect(result.next_offset).toBe(20);expect(result.controls_revision).toBe(1);expect(result.entries[0]?.control?.path).toBe('notes.md')})
test('rejects stale section and offset responses',()=>{expect(()=>parseContextPage(page(),'tools',0)).toThrow();expect(()=>parseContextPage(page(),'memory',20)).toThrow()})
test('rejects malformed controls and non advancing pagination',()=>{for(const update of [{controls_revision:-1},{next_offset:0},{sections:[]},{entries:[{...page().entries[0],control:{scope:'arbitrary'}}]}])expect(()=>parseContextPage({...page(),...update},'memory',0)).toThrow()})

import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { ContextMeter, contextRows, contextShare, contextTitle, parseContextUse, reflowContextText } from '../src/desktop/renderer/ContextInspector.js'
import { monitorIsLive, monitorLabel } from '../src/desktop/renderer/Monitors.js'
import type { MonitorView } from '../src/ui/lib/monitors.js'

const measured = { ok: true, assembled: true, external: false, system_prompt_tokens: 28_800, memory_tokens: 2_600, tools_tokens: 15_700, messages_tokens: 112_700, tool_result_tokens: 74_500, run_tokens: 18_300, summary_count: 14, compact_at_tokens: 220_000, total_tokens: 157_200, context_limit: 262_100 }
const meter = (value: unknown) => renderToStaticMarkup(createElement(ContextMeter, { use: parseContextUse(value) }))

test('context parts are listed biggest first and add up to the total', () => {
  const rows = contextRows(parseContextUse(measured))
  expect(rows).toEqual([{ id: 'conversation', tokens: 112_700 }, { id: 'instructions', tokens: 26_200 }, { id: 'tools', tokens: 15_700 }, { id: 'memory', tokens: 2_600 }])
  expect(rows.reduce((sum, row) => sum + (row.tokens ?? 0), 0)).toBe(measured.total_tokens)
  expect([contextShare(0, 100), contextShare(1, 1_000), contextShare(43, 100), contextShare(5, 0)]).toEqual(['', '<1%', '43%', ''])
})

test('the meter shows how full the context is and what the run added', () => {
  const html = meter(measured)
  for (const part of ['60% <small>full</small>', '157.2K of 262.1K', 'Added by this run', '18.3K · 7%', 'data-part="run"']) expect(html).toContain(part)
  expect(html).not.toContain('data-full')
  expect(meter({ ...measured, total_tokens: 235_900 })).toContain('data-full')
  const { run_tokens: _run, ...idle } = measured
  expect(meter(idle)).not.toContain('Added by this run')
})

test('an unknown limit never becomes a percentage of full', () => {
  const html = meter({ ...measured, context_limit: 0 })
  for (const part of ['157.2K <small>in use</small>', 'Limit unknown']) expect(html).toContain(part)
  expect(html).not.toContain('full')
})

test('after a restart only the conversation is listed', () => {
  const use = parseContextUse({ ...measured, assembled: false, system_prompt_tokens: 0, memory_tokens: 0, tools_tokens: 0, total_tokens: 112_700 })
  expect(contextRows(use)).toEqual([{ id: 'conversation', tokens: 112_700 }])
})

test('a runtime without the newer fields still gives sizes, and unknown parts stay unknown', () => {
  const use = parseContextUse({ ok: true, system_prompt_tokens: 1_000, tools_tokens: 500, messages_tokens: 2_000, total_tokens: 3_500, context_limit: 10_000 })
  expect(use).toMatchObject({ assembled: true, external: false, instructions: 1_000, memory: null, toolResults: null, run: null })
  expect(contextRows(use).at(-1)).toEqual({ id: 'memory', tokens: null })
  expect(() => parseContextUse({ ok: true })).toThrow('Context sizes are not available')
})

test('a monitor row names what it watches and what it waits for', () => {
  const row = (rest: Partial<MonitorView>): MonitorView => ({ id: 'm', terminalId: 'shell-1', match: '', state: 'watching', expiresAt: 0, trigger: 'completion', stopAction: 'stop-watch', reaction: '', error: '', events: [], omittedEvents: 0, ...rest })
  const commands = new Map([['shell-1', 'bun run bench']])
  expect(monitorLabel(row({}), commands)).toEqual({ name: 'bun run bench', detail: 'When it finishes' })
  expect(monitorLabel(row({}))).toEqual({ name: 'shell-1', detail: 'When it finishes' })
  expect(monitorLabel(row({ trigger: 'change', source: { kind: 'file', path: 'out.json', workspace: '/repo' }, policy: { revision: '1', maxReactions: 1, maxDurationMs: 1, maxTotalTokens: null } }))).toEqual({ name: 'out.json', detail: 'When it changes · agent reacts' })
  expect(monitorLabel(row({ trigger: 'output', match: 'DONE', source: { kind: 'webhook', name: 'builds' } }))).toEqual({ name: 'builds', detail: 'When it says “DONE”' })
  expect(monitorLabel(row({ state: 'expired', stopAction: null })).detail).toBe('Time ran out')
  expect([monitorIsLive(row({})), monitorIsLive(row({ state: 'expired', stopAction: 'cancel-reactions' })), monitorIsLive(row({ state: 'failed', stopAction: null }))]).toEqual([true, true, false])
})

test('identifier titles read as words; paths and prose stay as written', () => {
  expect(contextTitle('goal_policy')).toBe('Goal policy')
  expect(contextTitle('mode_hint')).toBe('Mode hint')
  expect(contextTitle('~/.xerxes/memory/user.md')).toBe('~/.xerxes/memory/user.md')
  expect(contextTitle('Project notes')).toBe('Project notes')
  expect(contextTitle('memory · assembled reference')).toBe('Memory (as last assembled)')
})

test('hard-wrapped prompt text reflows into paragraphs without flattening structure', () => {
  const wrapped = 'Mark complete only when the objective\nis actually achieved and THIS turn ran\nthe check.\n\nNo goal is set.'
  expect(reflowContextText(wrapped)).toBe('Mark complete only when the objective is actually achieved and THIS turn ran the check.\n\nNo goal is set.')
  const list = 'Rules:\n- one\n- two\n1. first\n  indented code'
  expect(reflowContextText(list)).toBe('Rules:\n- one\n- two\n1. first\n  indented code')
  const fenced = 'Run:\n```\nbun test\nbun run check\n```'
  expect(reflowContextText(fenced)).toBe(fenced)
})
