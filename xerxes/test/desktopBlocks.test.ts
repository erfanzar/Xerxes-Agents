// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { BlockBuilder, blocksFromStoredMessages, isAgentRunNotice, isControlStateNotice } from '../src/desktop/renderer/blocks.js'

const kinds = (blocks: readonly { kind: string }[]) => blocks.map(b => b.kind)
const userTexts = (blocks: readonly { kind: string; text?: string }[]) => blocks.filter(b => b.kind === 'user').map(b => b.text ?? '')
const notices = (b: BlockBuilder) => b.snapshot(false).filter(x => x.kind === 'notice').map(x => (x.kind === 'notice' ? x.text : ''))
const feed = (evs: Array<[string, Record<string, unknown>]>, fin = false) => { const b = new BlockBuilder(); for (const [t, p] of evs) b.push(t, p); if (fin) b.finalize(); return b }

describe('BlockBuilder', () => {
  test('reset with seeded blocks never reuses their ids for live runs', () => {
    const b = new BlockBuilder()
    b.reset([...blocksFromStoredMessages([{ role: 'user', content: 'first' }, { role: 'assistant', content: 'answer' }])])
    b.pushUser('next'); b.push('text_part', { text: 'reply' })
    const ids = b.all().map(x => x.id)
    expect(new Set(ids).size).toBe(ids.length)
  })

  test('text deltas accumulate into one agent block', () => {
    const blocks = [...feed([['text_part', { text: 'hel' }], ['text_part', { text: 'lo' }]], true).all()]
    expect(blocks).toHaveLength(1)
    expect(blocks[0]).toMatchObject({ kind: 'agent', text: 'hello', streaming: false })
  })

  test('tool rows retain exact names, arguments, and outputs for expansion', () => {
    const b = feed([['tool_call', { tool_call_id: 'call-1', name: 'exec_command', arguments: '{"command":"ls","workdir":"/tmp"}' }], ['tool_result', { tool_call_id: 'call-1', name: 'exec_command', return_value: { files: ['README.md'] }, duration_ms: 150 }]], true)
    expect([...b.all()][0]).toMatchObject({ kind: 'tools', items: [{ arg: 'ls', input: '{\n  "command": "ls",\n  "workdir": "/tmp"\n}', name: 'exec_command', output: '{\n  "files": [\n    "README.md"\n  ]\n}', state: 'done' }] })
  })

  test('consecutive tool calls collapse into a single trail', () => {
    const blocks = [...feed([['tool_call', { id: 't1', name: 'ext.fs.read', arguments: '{"path":"a.ts"}' }], ['tool_call', { id: 't2', name: 'grep', arguments: '{"pattern":"x"}' }], ['tool_result', { tool_call_id: 't1', duration_ms: 400 }], ['tool_result', { tool_call_id: 't2', duration_ms: 15_000 }]], true).all()]
    expect(blocks).toHaveLength(1)
    const trail = blocks[0]!
    expect(trail.kind).toBe('tools')
    if (trail.kind !== 'tools') return
    expect(trail.items.map(i => i.verb)).toEqual(['read', 'grep'])
    expect(trail.items.map(i => i.dur)).toEqual(['0.4s', '15s'])
    expect(trail.running).toBe(false)
  })

  test('a working tool still running at turn end is closed out honestly', () => {
    const trail = [...feed([['tool_call', { id: 't1', name: 'bash', arguments: '{"cmd":"ls"}' }]], true).all()][0]!
    expect(trail.kind).toBe('tools')
    if (trail.kind !== 'tools') return
    expect(trail.items[0]!.state).toBe('failed'); expect(trail.items[0]!.error).toContain('before a tool result')
  })

  test('streaming snapshot interleaves scratch state without mutating the fold', () => {
    const b = new BlockBuilder()
    b.pushUser('map the repo'); b.push('tool_call', { id: 't1', name: 'read', arguments: '{"p":"x"}' }); b.push('think_part', { think: 'analyzing' }); b.push('text_part', { text: 'start' })
    expect(kinds(b.snapshot(true))).toEqual(['user', 'tools', 'thinking', 'agent'])
    b.finalize(); const done = [...b.all()]
    expect(kinds(done)).toEqual(['user', 'tools', 'thinking', 'agent'])
    b.finalize(); expect(b.all().length).toBe(done.length)
  })

  test('error notifications become error notices', () => {
    const b = feed([['notification', { severity: 'error', body: 'quota exhausted' }], ['notification', { level: 'info', message: 'resumed session' }]])
    expect([...b.all()]).toEqual([expect.objectContaining({ kind: 'notice', error: true, text: 'quota exhausted' }), expect.objectContaining({ kind: 'notice', error: false, text: 'resumed session' })])
  })

  test('history replay preserves message and tool semantics without fabricated output', () => {
    const b = new BlockBuilder()
    const replay = (type: string, body: string, payload = {}) => b.push('notification', { category: 'history', type, body, payload })
    replay('replay_user', '✨ Review\nthis file')
    replay('replay_assistant', 'Checking it.', { thinking: 'Inspect the file' })
    replay('replay_tool', '✓ ReadFile', { name: 'ReadFile', context: '{"file_path":"src/index.ts"}', ok: true, duration_ms: 500 })
    replay('replay_tool', '✗ exec_command', { name: 'exec_command', ok: false, preview: 'Permission denied' })
    replay('resumed', '── resumed session ──')
    const blocks = [...b.all()], tools = blocks.find(x => x.kind === 'tools')
    expect(kinds(blocks)).toEqual(['user', 'thinking', 'agent', 'tools'])
    expect(blocks[0]).toMatchObject({ text: 'Review\nthis file' })
    expect(tools?.kind === 'tools' && tools.items).toEqual([
      expect.objectContaining({ name: 'ReadFile', state: 'done', output: expect.stringContaining('History preview only') }),
      expect.objectContaining({ name: 'exec_command', state: 'failed', error: 'Permission denied' }),
    ])
  })
})

describe('blocksFromStoredMessages', () => {
  test('restores daemon display text without exposing expanded provider prompts', () => {
    const msgs = [
      { role: 'user', text: 'Monitor reaction · 1–8', content: 'Expanded monitor evidence' },
      { role: 'user', text: '/skill workspace-review', content: [{ type: 'text', text: 'Expanded skill instructions' }] },
      { role: 'user', text: '  Keep spacing\n\nand line breaks  ' }, { role: 'user', text: ' ', content: 'Legacy user message' },
      { role: 'assistant', text: 'Unrelated metadata', content: 'Actual answer' },
    ]
    const before = structuredClone(msgs)
    expect(blocksFromStoredMessages(msgs).map(b => ('text' in b ? b.text : ''))).toEqual(['Monitor reaction · 1–8', '/skill workspace-review', '  Keep spacing\n\nand line breaks  ', 'Legacy user message', 'Actual answer'])
    expect(msgs).toEqual(before)
  })

  test('role/content pairs hydrate in order; system rows drop; parts fold sequentially', () => {
    const blocks = blocksFromStoredMessages([{ role: 'user', content: 'fix the loop' }, { role: 'system', content: 'hidden' }, { role: 'assistant', content: [{ type: 'text', text: 'on it' }, { type: 'think', think: 'plan' }] }])
    expect(kinds(blocks)).toEqual(['user', 'agent', 'thinking'])
    expect(blocks[1]).toMatchObject({ kind: 'agent', text: 'on it' }); expect(blocks[2]).toMatchObject({ kind: 'thinking', text: 'plan' })
  })

  test('stored tool messages replay as tool rows from tool_executions, not thinking', () => {
    const blocks = blocksFromStoredMessages(
      [{ role: 'user', content: 'inspect changes' }, { role: 'assistant', content: 'running the diff' }, { role: 'tool', content: ' file | +12 -4' }, { role: 'tool', content: 'M src/loop.ts' }, { role: 'assistant', content: 'large change set' }],
      { executions: [{ name: 'exec_command', inputs: { args: ['diff', '--stat'], cmd: 'git' }, toolCallId: 'c1', durationMs: 420 }, { name: 'exec_command', inputs: { args: ['status', '--porcelain'], cmd: 'git' }, toolCallId: 'c2', durationMs: 180 }], thinking: ['think about the diff'] },
    )
    expect(kinds(blocks)).toEqual(['user', 'thinking', 'agent', 'tools', 'agent'])
    const trail = blocks[3]
    if (trail?.kind !== 'tools') return
    expect(trail.items.map(i => i.verb)).toEqual(['exec_command', 'exec_command']); expect(trail.items.map(i => i.dur)).toEqual(['0.4s', '0.2s']); expect(trail.items[0]?.arg).toBe('git')
  })

  test('structured tool_use parts in assistant content replay as call+result rows', () => {
    const blocks = blocksFromStoredMessages([{ role: 'user', content: 'read a.ts' }, { role: 'assistant', content: [{ type: 'tool_use', id: 'u1', name: 'read', input: { path: 'a.ts' } }, { type: 'tool_result', tool_use_id: 'u1', content: 'const x = 1' }, { type: 'text', text: 'it is a constant' }] }])
    expect(kinds(blocks)).toEqual(['user', 'tools', 'agent'])
    if (blocks[1]?.kind !== 'tools') return
    expect(blocks[1].items[0]).toMatchObject({ verb: 'read', arg: 'a.ts', state: 'done' })
  })

  test('alternating think/tools/text streams open new blocks instead of appending to the first', () => {
    const b = feed([
      ['think_part', { think: 'need the files' }], ['tool_call', { id: 't1', name: 'ls', arguments: '{"cmd":"ls src"}' }], ['tool_call', { id: 't2', name: 'grep', arguments: '{"pattern":"x"}' }],
      ['tool_result', { tool_call_id: 't1', duration_ms: 100 }], ['tool_result', { tool_call_id: 't2', duration_ms: 200 }],
      ['think_part', { think: 'found it, checking more' }], ['tool_call', { id: 't3', name: 'read', arguments: '{"path":"a.ts"}' }], ['tool_call', { id: 't4', name: 'read', arguments: '{"path":"b.ts"}' }],
      ['tool_call', { id: 't5', name: 'edit', arguments: '{"file_path":"a.ts","old_string":"x","new_string":"y"}' }],
      ['tool_result', { tool_call_id: 't3', duration_ms: 100 }], ['tool_result', { tool_call_id: 't4', duration_ms: 100 }], ['tool_result', { tool_call_id: 't5', duration_ms: 300 }],
      ['think_part', { think: 'one more check' }], ['tool_call', { id: 't6', name: 'bash', arguments: '{"cmd":"bun test"}' }], ['tool_result', { tool_call_id: 't6', duration_ms: 900 }],
      ['think_part', { think: 'writing the answer' }], ['text_part', { text: 'here is the summary' }],
    ], true)
    expect(kinds(b.all())).toEqual(['thinking', 'tools', 'thinking', 'tools', 'thinking', 'tools', 'thinking', 'agent'])
    const first = b.all()[1], second = b.all()[3]
    if (first?.kind !== 'tools' || second?.kind !== 'tools') return
    expect(first.items.map(i => i.id)).toEqual(['t1', 't2']); expect(second.items.map(i => i.id)).toEqual(['t3', 't4', 't5'])
    expect(b.all()[0]).toMatchObject({ kind: 'thinking', text: 'need the files', streaming: false })
    expect(b.all()[2]).toMatchObject({ kind: 'thinking', text: 'found it, checking more' })
  })

  test('mid-turn snapshots render runs in stream order, caret on the trailing run only', () => {
    const b = feed([['think_part', { think: 'thinking first' }], ['tool_call', { id: 't1', name: 'ls', arguments: '{"cmd":"ls"}' }], ['tool_result', { tool_call_id: 't1', duration_ms: 50 }], ['think_part', { think: 'thinking again' }], ['text_part', { text: 'partial answer' }]])
    const live = [...b.snapshot(true)]
    expect(kinds(live)).toEqual(['thinking', 'tools', 'thinking', 'agent'])
    expect(live[0]).toMatchObject({ kind: 'thinking', text: 'thinking first', streaming: false })
    expect(live[2]).toMatchObject({ kind: 'thinking', text: 'thinking again', streaming: false })
    expect(live[3]).toMatchObject({ kind: 'agent', text: 'partial answer', streaming: true })
    b.finalize(); expect(kinds(b.all())).toEqual(['thinking', 'tools', 'thinking', 'agent'])
  })

  test('a still-working tool keeps its live marker when a later run takes the tail', () => {
    const b = feed([['tool_call', { id: 't1', name: 'bash', arguments: '{"cmd":"bun test"}' }], ['text_part', { text: 'while that runs…' }]])
    const live = [...b.snapshot(true)], trail = live[0]!
    expect(trail.kind).toBe('tools')
    if (trail.kind !== 'tools') return
    expect(trail.running).toBe(true); expect(live[1]).toMatchObject({ kind: 'agent', streaming: true })
    b.finalize()
    const done = [...b.all()][0]!
    expect(done.kind).toBe('tools')
    if (done.kind !== 'tools') return
    expect(done.running).toBe(false); expect(done.items[0]!.state).toBe('failed')
  })

  test('the agents card trails live runs, updates in place, and resets per turn', () => {
    const b = new BlockBuilder()
    b.pushUser('map the repo'); b.push('tool_call', { id: 't1', name: 'SpawnAgents', arguments: '{"agents":[]}' })
    b.pushAgents([{ key: 't1:0', title: 'Map entry points', status: 'working' }, { key: 't1:1', title: 'Map hot paths', status: 'working' }])
    const live = [...b.snapshot(true)]
    expect(kinds(live)).toEqual(['user', 'tools', 'agents'])
    expect(live[2]!.kind === 'agents' && live[2]!.members).toHaveLength(2)
    b.pushAgents([{ key: 't1:0', title: 'Map entry points', status: 'completed' }, { key: 't1:1', title: 'Map hot paths', status: 'working' }])
    const updated = [...b.snapshot(true)][2]!
    expect(updated.kind === 'agents' && updated.members[0]?.status).toBe('completed')
    b.finalize(); expect(kinds(b.all())).toEqual(['user', 'tools', 'agents'])
    b.pushAgents([{ key: 't1:0', title: 'Map entry points', status: 'completed' }, { key: 't1:1', title: 'Map hot paths', status: 'completed' }])
    const settled = [...b.all()][2]!
    expect(settled.kind === 'agents' && settled.members.every(m => m.status === 'completed')).toBe(true)
    b.closeAgentsCard(); b.pushAgents([{ key: 't2:0', title: 'Next batch', status: 'working' }])
    expect(b.all().filter(x => x.kind === 'agents')).toHaveLength(2)
  })

  test('agents still running move to the next turn’s card; finished ones stay where they were', () => {
    const b = new BlockBuilder(), member = (key: string, status: string) => ({ key, title: key, status })
    b.pushUser('go'); b.pushAgents([member('a', 'working'), member('b', 'completed')]); b.finalize()
    b.closeAgentsCard(new Set(['a'])); b.pushAgents([member('a', 'working')])
    const cards = () => b.snapshot(true).flatMap(x => x.kind === 'agents' ? [x.members.map(m => m.key)] : [])
    expect(cards()).toEqual([['b'], ['a']])
    b.finalize(); b.closeAgentsCard(new Set(['a'])); b.pushAgents([member('a', 'working')])
    expect(cards()).toEqual([['b'], ['a']])
  })

  test('the agents card stays behind its spawn, never after the final answer', () => {
    const b = new BlockBuilder()
    b.pushUser('review the daemon'); b.push('tool_call', { id: 't1', name: 'SpawnAgents', arguments: '{"agents":[]}' })
    b.pushAgents([{ key: 't1:0', title: 'Review runtime', status: 'working' }])
    b.push('tool_result', { tool_call_id: 't1', result: 'spawned' }); b.push('text_part', { text: 'All three reviews are in.' })
    expect(kinds(b.snapshot(true))).toEqual(['user', 'tools', 'agents', 'agent'])
    b.finalize(); expect(kinds(b.all())).toEqual(['user', 'tools', 'agents', 'agent'])
    b.pushAgents([{ key: 't1:0', title: 'Review runtime', status: 'completed' }])
    const card = b.all()[2]!
    expect(card.kind === 'agents' && card.members[0]?.status).toBe('completed')
  })
})

test('replay restores exact result content and matches IDs after execution retention truncation', () => {
  const blocks = blocksFromStoredMessages([
    { role: 'assistant', content: '', tool_calls: [{ id: 'old', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"first"}' } }] },
    { role: 'tool', tool_call_id: 'old', content: '{"stdout":"first\\noutput","exitCode":0}' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'new', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"second"}' } }] },
    { role: 'tool', tool_call_id: 'new', content: 'Permission denied' },
  ], { executions: [{ toolCallId: 'new', name: 'exec_command', inputs: { cmd: 'second' }, result: 'Permission denied', permitted: false, durationMs: 120 }] })
  const tools = blocks.flatMap(b => (b.kind === 'tools' ? b.items : []))
  expect(tools.map(i => i.id)).toEqual(['old', 'new']); expect(tools[0]?.arg).toBe('first')
  expect(JSON.parse(tools[0]!.output)).toEqual({ stdout: 'first\noutput', exitCode: 0 })
  expect(tools[1]).toMatchObject({ arg: 'second', output: 'Permission denied', state: 'failed' })
})

test('restored compaction summaries use typed metadata, not quoted marker text', () => {
  const content = '[CONTEXT COMPACTION — REFERENCE ONLY]\n\nPreserve the earlier task.'
  const blocks = blocksFromStoredMessages([{ role: 'user', content, xerxes_compaction_summary: true }, { role: 'user', content }, { role: 'user', content: [{ type: 'text', text: content }], xerxes_compaction_summary: true }])
  expect(blocks).toMatchObject([{ kind: 'user', text: content, contextSummary: true }, { kind: 'user', text: content }, { kind: 'user', text: content, contextSummary: true }])
  expect(blocks[1]).not.toHaveProperty('contextSummary')
})

test('accepted steering remains an ordinary user message after cancel and reload', () => {
  expect(userTexts(blocksFromStoredMessages([
    { role: 'user', content: 'continue' }, { role: 'assistant', content: 'Earlier answer' },
    { role: 'user', content: '[steer from user]\nNew instruction' }, { role: 'assistant', content: 'Reply to new instruction' },
    { role: 'user', content: '[steer from user saved for next turn]\nPending instruction' },
  ]))).toEqual(['continue', 'New instruction', 'Pending instruction'])
})

test('a steer from the phone or another person reloads without its named marker', () => {
  expect(userTexts(blocksFromStoredMessages([{ role: 'user', content: 'continue' }, { role: 'user', content: '[steer from Erfan]\nCan we make it streaming TTS?' }, { role: 'user', content: '[steer from Ann saved for next turn]\nLater' }]))).toEqual(['continue', 'Can we make it streaming TTS?', 'Later'])
})

test('a late correction updates just the matching activity after steering and history changes', () => {
  const b = new BlockBuilder()
  const call = () => b.push('tool_call', { id: 'tool', name: 'bash', arguments: { command: 'list' } })
  const res = (o: string) => b.push('tool_result', { tool_call_id: 'tool', result: o })
  call(); res('earlier turn'); b.finalize(); call(); res('first report'); b.pushUser('Also check this')
  const before = b.snapshot(true)
  b.prepend([{ id: 100, kind: 'user', text: 'old message' }])
  expect(b.removeBlockById(100)).toBe(true)
  b.push('tool_update', { tool_call_id: 'tool', output: 'revising' }); res('final report')
  expect(before[1]).toMatchObject({ kind: 'tools', items: [{ output: 'first report' }] })
  const after = b.all()
  expect(kinds(after)).toEqual(['tools', 'tools', 'user'])
  expect(after[0]).toMatchObject({ kind: 'tools', items: [{ output: 'earlier turn' }] })
  expect(after[1]).toMatchObject({ kind: 'tools', items: [{ output: 'final report' }] })
})

test('steering leaves an earlier tool live and its result updates the original group', () => {
  const b = feed([['tool_call', { id: 'running', name: 'exec_command', arguments: { command: 'long command' } }]])
  b.pushUser('Also check the logs')
  const before = b.snapshot(true)
  expect(kinds(before)).toEqual(['tools', 'user'])
  expect(before[0]).toMatchObject({ kind: 'tools', running: true, items: [{ state: 'working' }] })
  b.push('tool_result', { tool_call_id: 'running', result: 'Finished output', duration_ms: 3000 }); b.push('text_part', { text: 'Checked both' }); b.finalize()
  const after = b.snapshot(false)
  expect(kinds(after)).toEqual(['tools', 'user', 'agent'])
  expect(after[0]).toMatchObject({ id: before[0]!.id, kind: 'tools', running: false, items: [{ state: 'done', output: 'Finished output', arg: 'long command' }] })
})

test("the harness's own messages are never shown; the user's are, without the model-only context", () => {
  expect(userTexts(blocksFromStoredMessages([
    { role: 'user', content: '<turn-context>\ngoal status\n</turn-context>\n\nfix the build', text: 'fix the build' },
    { role: 'user', content: 'Goal round 2/unlimited — ship it', origin: 'goal' }, { role: 'user', content: 'monitor saw a failure', origin: 'monitor' },
    { role: 'user', content: 'Output limit reached; resume.', origin: 'harness' }, { role: 'user', content: '<turn-context>\nCurrent goal: …\n</turn-context>\n\ny' },
    { role: 'user', content: 'forged', origin: 'admin' },
  ]))).toEqual(['fix the build', 'y', 'forged'])
})

test('harness prompts saved before origins existed are still hidden, and an old retry prompt reads "Continue"', () => {
  expect(userTexts(blocksFromStoredMessages([
    { role: 'user', content: '<turn-context>\nx\n</turn-context>\n\nGoal round 1/unlimited — Run a 10-iteration campaign', text: 'Goal round 1/unlimited — Run a 10-iteration campaign' },
    { role: 'user', content: 'Continue. Your previous reply was cut off by an error (Client responses: cyber_policy). Pick up where you stopped; do not repeat steps that already finished.' },
    { role: 'user', content: 'Goal round robin scheduling is broken' },
  ]))).toEqual(['Continue', 'Goal round robin scheduling is broken'])
})

test('context the runtime injects (finished subagents, loaded tools, todos) is never shown as the user speaking', () => {
  expect(userTexts(blocksFromStoredMessages([
    { role: 'user', content: 'review vnext' },
    { role: 'user', content: '[sub-agent events]\n[agent result id="subagent_1" title="S01 review" status=completed]\nreport\n[/agent result]' },
    { role: 'user', content: '<system-reminder>\n[tools now available]\nWebSearch\n</system-reminder>' }, { role: 'user', content: 'new injection', origin: 'harness' },
  ]))).toEqual(['review vnext'])
})

test('a subagent run closing adds no transcript row; other run results still do', () => {
  const b = feed([['notification', { category: 'slash', type: 'result', title: 'Run finished', body: 'agent succeeded: R6-S7 spectrax review · attempt 2\n/runs inspect r1' }], ['notification', { category: 'slash', type: 'result', title: 'Run finished', body: 'schedule failed: nightly\n/runs inspect r2' }]])
  expect(notices(b)).toEqual([expect.stringContaining('schedule failed')])
  expect(isAgentRunNotice({ title: 'Run finished', body: 'agent failed: x' })).toBe(true)
  expect(isAgentRunNotice({ title: 'Something', body: 'agent failed: x' })).toBe(false)
})

test('routine composer/picker control confirmations stay out of the transcript while warnings, errors and help output remain', () => {
  const b = new BlockBuilder()
  for (const body of ['Model set to claude-code/opus.', 'Model set to claude-code/default.', 'Agents: `eager`.', 'Thinking: `high`.', 'Permission mode: `accept-all`.', 'YOLO mode ON.', 'Switched to provider profile `claude-code`.', 'provider `anthropic` saved and activated']) {
    expect(isControlStateNotice({ category: 'slash', type: 'result', severity: 'info', body })).toBe(true)
    b.push('notification', { category: 'slash', type: 'result', severity: 'info', body })
  }
  expect(notices(b)).toEqual([])
  for (const [severity, body] of [['warning', 'Model set to invalid-model.'], ['error', 'Thinking: `high`.'], ['info', 'Thinking: `high`\nLevels: low | medium | high\nSet with `/thinking <level>`.'], ['info', 'Agents: `auto` (off, auto or eager).']] as const) b.push('notification', { category: 'slash', type: 'result', severity, body })
  expect(notices(b)).toEqual(['Model set to invalid-model.', 'Thinking: `high`.', 'Thinking: `high`\nLevels: low | medium | high\nSet with `/thinking <level>`.', 'Agents: `auto` (off, auto or eager).'])
})

test("a stored message with an attached image replays the image in the person's bubble", () => {
  const png = 'data:image/png;base64,iVBORw0KGgo='
  const users = blocksFromStoredMessages([
    { role: 'user', content: [{ type: 'text', text: 'trash tbh' }, { type: 'image_url', image_url: { url: png } }] },
    { role: 'user', content: [{ type: 'image_url', image_url: { url: png } }] },
    { role: 'user', content: [{ type: 'text', text: 'look' }, { type: 'text', text: '[image omitted: 2400 KB]' }] },
  ]).filter(b => b.kind === 'user')
  expect(users[0]).toMatchObject({ text: 'trash tbh', images: [png] }); expect(users[1]).toMatchObject({ text: '', images: [png] })
  expect(users[2]).toMatchObject({ text: 'look\n[image omitted: 2400 KB]' }); expect(users[2]).not.toHaveProperty('images')
})

test('restored attachments keep their positions even if every image exceeded the inline budget', () => {
  const ref = `706690-${'b'.repeat(64)}`, image = { type: 'text', text: '[image omitted: 690 KB]', xerxes_image_ref: ref }
  const png = 'data:image/png;base64,AAAA'
  const users = blocksFromStoredMessages([
    { role: 'user', content: [{ type: 'text', text: 'compare' }, { type: 'image_url', image_url: { url: png } }, image] },
    { role: 'user', text: 'caption', content: [image, image] },
    { role: 'user', content: [image] },
  ])
  expect(users[0]).toMatchObject({ text: 'compare', images: [png, { ref }] })
  expect(users[1]).toMatchObject({ text: 'caption', images: [{ ref }, { ref }] })
  expect(users[2]).toMatchObject({ text: '', images: [{ ref }] })
})

test('blocksFromStoredMessages preserves tool diffs, locations, title, kind, and per-message inline thinking on reload', () => {
  const blocks = blocksFromStoredMessages([
    { role: 'user', content: 'update app' },
    { role: 'assistant', content: '', thinking: 'First step reasoning', tool_calls: [{ id: 'tc-edit', type: 'function', function: { name: 'EditFile', arguments: '{"path":"src/app.ts"}' } }] },
    { role: 'tool', tool_call_id: 'tc-edit', name: 'EditFile', content: 'Updated src/app.ts' },
    { role: 'assistant', content: 'All done.', thinking: 'Second step reasoning' },
  ], { executions: [{ toolCallId: 'tc-edit', name: 'EditFile', title: 'Edit src/app.ts', kind: 'edit', inputs: { path: 'src/app.ts' }, result: 'Updated src/app.ts', permitted: true, durationMs: 42, diff: { path: 'src/app.ts', old_text: 'old\n', new_text: 'new\nline2\n' }, locations: [{ path: 'src/app.ts', line: 1 }] }] })
  expect(kinds(blocks)).toEqual(['user', 'thinking', 'tools', 'thinking', 'agent'])
  expect(blocks.filter(b => b.kind === 'thinking').map(b => b.text)).toEqual(['First step reasoning', 'Second step reasoning'])
  const toolsBlock = blocks.find(b => b.kind === 'tools')
  expect(toolsBlock?.kind).toBe('tools')
  if (toolsBlock?.kind === 'tools') expect(toolsBlock.items[0]).toMatchObject({ id: 'tc-edit', title: 'Edit src/app.ts', kind: 'edit', path: 'src/app.ts', diff: { adds: 2, dels: 1, path: 'src/app.ts', old_text: 'old\n', new_text: 'new\nline2\n' } })
})

test('blocksFromStoredMessages places tool executions above final assistant content on flat single-message turns', () => {
  const stringTurn = blocksFromStoredMessages([
    { role: 'user', content: 'Deploy slice' },
    { role: 'assistant', content: 'Deployment Summary: ready.', thinking: 'Verifying slice state.', tool_calls: [{ id: 'tc-1', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"eray status"}' } }] },
    { role: 'tool', tool_call_id: 'tc-1', content: 'ok' },
  ], { executions: [{ toolCallId: 'tc-1', name: 'exec_command', inputs: { cmd: 'eray status' }, result: 'ok', permitted: true, durationMs: 80 }] })
  expect(kinds(stringTurn)).toEqual(['user', 'thinking', 'tools', 'agent']); expect(stringTurn.at(-1)).toMatchObject({ kind: 'agent', text: 'Deployment Summary: ready.' })
  const arrayTurn = blocksFromStoredMessages([
    { role: 'user', content: 'Check slice' },
    { role: 'assistant', content: [{ type: 'text', text: 'All hosts healthy.' }], tool_calls: [{ id: 'tc-2', type: 'function', function: { name: 'exec_command', arguments: '{"cmd":"ping"}' } }] },
    { role: 'tool', tool_call_id: 'tc-2', content: 'pong' },
  ], { executions: [{ toolCallId: 'tc-2', name: 'exec_command', inputs: { cmd: 'ping' }, result: 'pong', permitted: true, durationMs: 25 }] })
  expect(kinds(arrayTurn)).toEqual(['user', 'tools', 'agent']); expect(arrayTurn.at(-1)).toMatchObject({ kind: 'agent', text: 'All hosts healthy.' })
})
