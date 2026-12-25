// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { AgentsCard } from '../src/desktop/renderer/AgentsCard.js'
import { foldAgentEvent } from '../src/desktop/renderer/agentEvents.js'
import { previewArguments, syncAgentMembers } from '../src/desktop/renderer/agentMembers.js'
import { DELEGATION_CHOICES } from '../src/desktop/renderer/Overlays.js'
import { RailWorkflows, workflowRuns } from '../src/desktop/renderer/RailLists.js'
import { spawnMembersOf } from '../src/desktop/renderer/store.js'
import type { AgentMember, SessionRow } from '../src/desktop/renderer/types.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const group = (phase: string) => ({ id: 'wf_1', label: 'Review vnext', phase })
const readAtelier = () => Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()

test('a workflow card is titled by the run and grouped by phase, with live activity and models', () => {
  const now = Date.now()
  const members: AgentMember[] = [
    { key: 'a', runtimeId: 'a', title: 'Slice files', status: 'completed', group: group('Slice'), model: 'claude-code/opus', startedAt: now - 60_000, finishedAt: now - 50_000, summary: '272 files into 15 slices' },
    { key: 'b', runtimeId: 'b', title: 'S01 attention kernels', status: 'working', group: group('Review'), model: 'claude-code/sonnet', startedAt: now - 30_000, activity: 'Reading kda.py', tokens: 12_400, toolUses: 9, recentTools: ['Searching for shard_map', 'Reading kda.py'] },
    { key: 'c', runtimeId: 'c', title: 'S09 ejkernel', status: 'failed', group: group('Review'), model: 'claude-code/sonnet', error: 'Prompt too long\nstack' },
  ]
  const html = renderToStaticMarkup(createElement(AgentsCard, { members }))
  expect(html.indexOf('>Slice<')).toBeLessThan(html.indexOf('>Review<'))
  expectMarkupContainsAll(html, ['aria-label="Workflow: Review vnext"', '>Review vnext<', '3 agents · 2 phases · Claude Opus, Claude Sonnet · 9 tool uses · 12.4K tokens', 'Reading kda.py', '9 tool uses · 12.4K tokens', '⎿', '+8 more tool uses', '>Done (10s)<', '272 files into 15 slices', '>Prompt too long</span>', '1 running'])
})

test('a local agent’s row gives its reply, its model’s name and how much of the reply went to the cloud', () => {
  const card = (summary: string): string => renderToStaticMarkup(createElement(AgentsCard, { members: [{ key: 'a', runtimeId: 'a', title: 'Read the invoice', status: 'completed', model: 'ternary-bonsai-2.5-27b', providerProfile: 'bonsai-local', reasoningEffort: 'off', summary }] }))
  const whole = card('[Reply of local agent subagent_8aa, which read private data: 33 bytes go to the cloud model.]\n€ 388.00')
  expectMarkupContainsAll(whole, ['Ternary Bonsai 2.5 27B', '>€ 388.00<', 'Sent to the cloud: this reply, 33 bytes, and the names of the files it used.'])
  for (const raw of ['subagent_8aa', 'private data', '[off]', 'bonsai-local']) expect(whole).not.toContain(raw)
  expect(card('[Reply of local agent s1, which read private data: the first 3000 of 9120 bytes go to the cloud model; the rest stays on this machine.]\nTotals')).toContain('Sent to the cloud: the start of this reply, 3,000 bytes, and')
  expect(card('[Local agent s1 read private data and has sent all it may to the cloud model; this reply of 90 bytes stays on this machine. Start a new agent for the next step, or have the result written to a file.]\n')).toContain('This reply stayed on this computer.')
})

test('a phase of thousands draws as a dot grid with rows only for live and failed agents', () => {
  const members: AgentMember[] = Array.from({ length: 2_000 }, (_, i) => ({ key: `m${i}`, runtimeId: `m${i}`, title: `shard ${i}`, status: i < 20 ? 'working' : i < 25 ? 'failed' : 'completed', group: group('Classify') }))
  const html = renderToStaticMarkup(createElement(AgentsCard, { members }))
  expect(html.match(/class="acard__dot"/g)?.length).toBe(2_000)
  expect(html.match(/class="acard__row"/g)?.length).toBe(13)
  expectMarkupContainsAll(html, ['Show all 2000', '20 running'])
})

test('workflow agents join the card from their own events, matched by id and never quadratically', () => {
  let fleet: readonly SessionRow[] = []
  for (let i = 0; i < 500; i++) fleet = foldAgentEvent(fleet, { agent_id: `sub_${i}`, title: `shard ${i}`, model: 'fast-model', group: { id: 'wf_9', label: 'Sweep', phase: 'Scan' }, event: { type: 'turn_begin', payload: { status: 'running' } } })
  fleet = foldAgentEvent(fleet, { agent_id: 'sub_3', event: { type: 'tool_call', payload: { id: 't1', name: 'ReadFile', arguments: JSON.stringify({ file_path: 'src/model/kda.py' }) } } })
  const members = new Map<string, AgentMember>(), started = performance.now()
  expect(syncAgentMembers(members, fleet)).toBe(true)
  expect(performance.now() - started).toBeLessThan(250)
  expect(members.size).toBe(500)
  expect(members.get('sub_3')).toMatchObject({ group: { id: 'wf_9', label: 'Sweep', phase: 'Scan' }, activity: 'Reading kda.py', model: 'fast-model' })
  expect(syncAgentMembers(members, fleet)).toBe(false)
  fleet = foldAgentEvent(fleet, { agent_id: 'sub_3', summary: 'Found 3 issues\nmore', event: { type: 'turn_end', payload: { status: 'completed' } } })
  expect(syncAgentMembers(members, fleet)).toBe(true)
  expect(members.get('sub_3')).toMatchObject({ status: 'completed', summary: 'Found 3 issues' })
  expect(members.get('sub_3')?.activity).toBeUndefined()
})

test('a Workflow call opens no placeholder member, and spawn batches are no longer cut at 24', () => {
  expect(spawnMembersOf('Workflow', JSON.stringify({ name: 'Review', script: 'return 1' }), 'call-1')).toEqual([])
  expect(spawnMembersOf('SpawnAgents', JSON.stringify({ agents: Array.from({ length: 32 }, (_, i) => ({ title: `t${i}`, prompt: 'p' })) }), 'call-2')).toHaveLength(32)
})

test('a child tool preview reads as a command line, not key=value pairs', () => {
  expect(previewArguments('cmd=env, args=JAX_PLATFORMS=cpu,mps python bench.py, workdir=.')).toEqual({ cmd: 'env', args: 'JAX_PLATFORMS=cpu,mps python bench.py', workdir: '.' })
  expect(previewArguments('{"file_path":"src/a.ts"}')).toEqual({ file_path: 'src/a.ts' })
  let fleet: readonly SessionRow[] = foldAgentEvent([], { agent_id: 'x', title: 'bench', event: { type: 'turn_begin', payload: {} } })
  fleet = foldAgentEvent(fleet, { agent_id: 'x', event: { type: 'tool_call', payload: { id: 't', name: 'exec_command', arguments: 'cmd=env, args=JAX_PLATFORMS=cpu,mps python bench.py' } } })
  const members = new Map<string, AgentMember>()
  syncAgentMembers(members, fleet)
  expect(members.get('x')?.activity).toBe('Running env JAX_PLATFORMS=cpu,mps python bench.py')
  expect(members.get('x')?.toolUses).toBe(1)
})

test('workflow runs get their own panel card, grouped by phase, apart from other agents', () => {
  const row = (id: string, status: string, phase?: string, label = 'f16 perf gaps'): SessionRow => ({
    id, key: id, title: id, status, age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false,
    agentDetails: { summary: '', error: '', model: 'claude-code/sonnet', filesRead: [], filesWritten: [], ...(phase ? { group: { id: `wf-${label}`, label, phase } } : {}) },
  })
  const rows = [row('softmax_f16', 'running', 'Investigate'), row('gpt2_f16', 'completed', 'Investigate'), row('verify', 'running', 'Verify'), row('Map native core', 'completed')]
  const runs = workflowRuns(rows)
  expect(runs).toHaveLength(1)
  expect(runs[0]!.phases.map(p => [p.name, p.rows.length])).toEqual([['Investigate', 2], ['Verify', 1]])
  const html = renderToStaticMarkup(createElement(RailWorkflows, { rows, onInspect: () => {} }))
  expectMarkupContainsAll(html, ['aria-label="Workflows"', 'f16 perf gaps', '2 working · 1 done', 'Investigate', 'softmax_f16'])
  expect(html).not.toContain('Map native core')
})

test('a finished run shows its cost in the card header', () => {
  const g = { id: 'wf_c', label: 'Review', phase: 'Find', costUsd: 0.4217 }
  expect(renderToStaticMarkup(createElement(AgentsCard, { members: [{ key: 'a', runtimeId: 'a', title: 'slice 1', status: 'completed', group: g }, { key: 'b', runtimeId: 'b', title: 'slice 2', status: 'completed', group: { ...g, costPartial: true } }] }))).toContain('$0.42')
})

test('card counts sit at the right edge and composer images get their own row', async () => {
  const css = await readAtelier()
  expectMarkupContainsAll(css, ['.atelier .acard .acard__heading{flex:1 1 auto}', '.atelier .acard .acard__counts+.acard__chev{margin-left:0}', '.atelier .composer{flex-wrap:wrap}'])
  expect(css).toMatch(/\.atelier \.composer__images\{[^}]*flex:1 0 100%[^}]*overflow-x:auto[^}]*order:-1/)
})

test('the Agents chip menu lists off, auto and eager with auto as the default', () => {
  expect(DELEGATION_CHOICES.map(c => c.mode)).toEqual(['off', 'auto', 'eager'])
})

test('a running batch spins its header icon with the agents in it, and a finished one stops', async () => {
  const now = Date.now()
  const html = renderToStaticMarkup(createElement(AgentsCard, { members: [{ key: 'p', runtimeId: 'p', title: 'Plan', status: 'completed', group: group('Plan'), startedAt: now - 9_000, finishedAt: now - 8_000 }, { key: 'w', runtimeId: 'w', title: 'Write', status: 'working', group: group('Write'), startedAt: now - 5_000 }] }))
  expect(html).toMatch(/class="acard__phase" data-state="working"><div class="acard__phasehead"><span class="acard__phaseicon" aria-hidden="true"><svg/)
  expect(html).toContain('class="acard__phase" data-state="done"')
  const css = await readAtelier(), idx = css.indexOf('/* The spinner icon only spins')
  expectMarkupContainsAll(css.slice(idx, css.indexOf('@media (prefers-reduced-motion:reduce)', idx)), [".acard__phase[data-state='working'] .acard__phaseicon svg", ".acard__row[data-tone='working'] .acard__glyph svg", 'animation:studio-spin'])
})

test('working verifier sprites use the working token instead of green --x-done, and snapshot summaries replace Starting', () => {
  const members = new Map<string, AgentMember>()
  const fleet: SessionRow[] = [{ id: 'agy-sub-1', key: 'agy-sub-1', title: 'ACP Security Auditor', status: 'running', age: '', current: false, kind: 'subagent', turns: 0, messages: 0, cwd: '', untitled: false, agentDetails: { summary: 'read_file: Read server.ts', error: '', model: 'gemini-4-neon-xhigh', filesRead: [], filesWritten: [] } }]
  expect(syncAgentMembers(members, fleet)).toBe(true)
  expect(members.get('agy-sub-1')?.activity).toBe('read_file: Read server.ts')
  const html = renderToStaticMarkup(createElement(AgentsCard, { members: [...members.values()] }))
  expectMarkupContainsAll(html, ['read_file: Read server.ts', 'data-simurgh-role="verifier"', 'var(--x-working'])
  expect(html).not.toContain('>Starting<')
  expect(html).not.toContain('stroke="var(--x-done')
})
