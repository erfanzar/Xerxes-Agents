// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { turnController } from '../app/turnController.js'
import { beginTurnPulse, endTurnPulse, getTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { adaptDaemonEvent } from '../gatewayAdapter.js'
import type { GatewayEvent } from '../gatewayTypes.js'
import { formatAbandonedClarify } from '../lib/text.js'
import { makeGatewayEventHarness } from './support/opentuiHarness.js'

const liveClarify = () => patchOverlayState({ clarify: { choices: ['alpha', 'beta'], question: 'Which model?', requestId: 'req-1:q' } })
const sendStatus = (handler: (e: GatewayEvent) => void, payload: Record<string, unknown>) => {
  for (const event of adaptDaemonEvent('status_update', payload)) handler(event as GatewayEvent)
}

it('reattaches the recovering session without treating it as a fresh navigation', () => {
  const { ctx, handler } = makeGatewayEventHarness()
  ctx.session.recoverSidRef!.current = 'recover-session'
  handler({ type: 'gateway.ready', payload: {} } as GatewayEvent)
  expect(ctx.session.resumeById).toHaveBeenCalledWith('recover-session', { preserveView: true, keepCurrent: true })
})

describe('createGatewayEventHandler', () => {
  afterEach(() => { turnController.fullReset(); resetOverlayState(); resetUiState(); vi.restoreAllMocks() })

  it('stamps a live turn’s wall-clock length on its outcome row, not the tools’ total', () => {
    const { appended, handler } = makeGatewayEventHarness()
    beginTurnPulse(Date.now() - 90_000)
    handler({ type: 'transcript.append', payload: { outcome: 'completed' } } as unknown as GatewayEvent)
    endTurnPulse()
    expect(appended.find(m => m.kind === 'outcome')?.durationMs).toBeGreaterThanOrEqual(90_000)
    handler({ type: 'transcript.append', payload: { outcome: 'completed' } } as unknown as GatewayEvent)
    expect(appended.at(-1)?.durationMs).toBeUndefined()
  })

  it('keeps an idle daemon log line out of the turn, so the home screen stays up', () => {
    const { handler } = makeGatewayEventHarness()
    patchUiState({ busy: false })
    handler({ type: 'gateway.stderr', payload: { line: 'Claude Code updated: Claude Code is up to date' } } as GatewayEvent)
    expect(getTurnState().activity).toHaveLength(0)
    patchUiState({ busy: true })
    handler({ type: 'gateway.stderr', payload: { line: 'provider retry 1/3' } } as GatewayEvent)
    expect(getTurnState().activity).toHaveLength(1)
  })

  it('keeps connection retry visible across attempts until provider output resumes', () => {
    const { handler } = makeGatewayEventHarness()
    sendStatus(handler, { kind: 'network_retry', text: 'Retrying connection…' })
    expect(getTurnState().networkRetrying).toBe(true)
    sendStatus(handler, { kind: 'provider_wait', text: 'Waiting for model response…' })
    sendStatus(handler, { input_tokens: 123 })
    expect(getTurnState().networkRetrying).toBe(true)
    sendStatus(handler, { kind: 'provider_ready', text: '' })
    expect(getTurnState().networkRetrying).toBe(false)
  })

  it('clears a retry that never got its provider_ready when the next turn starts', () => {
    const { handler } = makeGatewayEventHarness()
    sendStatus(handler, { kind: 'network_retry', text: 'Retrying connection…' })
    sendStatus(handler, { kind: 'provider_wait', text: 'Waiting for model response…' })
    expect(getTurnState()).toMatchObject({ networkRetrying: true, providerWaiting: true })
    turnController.startMessage()
    expect(getTurnState()).toMatchObject({ networkRetrying: false, providerWaiting: false })
  })

  it('preserves provider waiting until response or failure ends that phase', () => {
    const { handler } = makeGatewayEventHarness()
    sendStatus(handler, { kind: 'provider_wait', text: 'Waiting for model response…' })
    expect(getTurnState().providerWaiting).toBe(true)
    sendStatus(handler, { input_tokens: 123 })
    expect(getTurnState().providerWaiting).toBe(true)
    sendStatus(handler, { kind: 'provider_ready', text: '' })
    expect(getTurnState().providerWaiting).toBe(false)
  })

  it('shows compaction until its lifecycle ends, despite intervening telemetry', () => {
    const { appended, handler } = makeGatewayEventHarness()
    sendStatus(handler, { kind: 'compressing', text: 'Compacting conversation…' })
    expect(getTurnState().compacting).toBe(true); expect(appended).toHaveLength(0)
    sendStatus(handler, { input_tokens: 123 }); expect(getTurnState().compacting).toBe(true)
    sendStatus(handler, { kind: 'compaction', text: 'Compaction ended.' })
    expect(getTurnState().compacting).toBe(false); expect(appended).toHaveLength(0)
    sendStatus(handler, { kind: 'compaction', compacted: true, text: 'Conversation compacted · 34935 → 7959 tokens' })
    expect(appended).toContainEqual({ kind: 'compaction', role: 'system', text: 'Conversation compacted · 34935 → 7959 tokens' })
  })

  it('updates and clears the shared goal display from live status without erasing it on telemetry', () => {
    const { handler } = makeGatewayEventHarness()
    patchUiState({ info: { model: 'test', skills: {}, tools: {}, goal: 'Old review', goal_phase: 'active' } })
    sendStatus(handler, { goal: 'Optimize TPU kernels', goal_phase: 'active' })
    expect(getUiState().info?.goal).toBe('Optimize TPU kernels')
    sendStatus(handler, { input_tokens: 42 })
    expect(getUiState().info?.goal).toBe('Optimize TPU kernels')
    sendStatus(handler, { goal: 'Optimize TPU kernels', goal_phase: 'complete' })
    expect(getUiState().info?.goal_phase).toBe('complete')
    sendStatus(handler, { goal: null, goal_phase: null })
    expect(getUiState().info?.goal).toBeUndefined(); expect(getUiState().info?.goal_phase).toBeUndefined()
  })

  it('accumulates live LLM timing without mixing a final round with cumulative TTFT', () => {
    const { handler } = makeGatewayEventHarness()
    patchUiState({
      usage: { calls: 11, input: 340_000, llm_ms: 180_000, llm_steps: 11, output: 6_000, total: 346_000, ttft_avg_ms: 16_000, ttft_samples: 11, ttft_total_ms: 176_000 },
    })
    handler({
      type: 'status.update',
      payload: { telemetry_delta: { llm_ms: 12_000, ttft_ms: 16_100 }, text: 'working', usage: { calls: 12, input: 353_500, output: 6_900, tok_per_sec: 52, total: 360_400 } },
    })
    expect(getUiState().usage).toMatchObject({
      calls: 12, input: 353_500, llm_ms: 192_000, llm_steps: 12, output: 6_900, tok_per_sec: 52,
      ttft_avg_ms: 16_008.333333333334, ttft_samples: 12, ttft_total_ms: 192_100,
    })
  })

  it('passes replayed thinking through to the transcript row', () => {
    const { appended, handler } = makeGatewayEventHarness()
    handler({ payload: { role: 'assistant', text: 'old answer', thinking: 'old trace' }, type: 'transcript.append' } as GatewayEvent)
    expect(appended).toEqual([{ role: 'assistant', text: 'old answer', thinking: 'old trace' }])
  })

  it('isolates background deltas while still clearing completed task chrome', () => {
    const { appended, handler, sys } = makeGatewayEventHarness()
    patchUiState({ bgTasks: new Set(['bg-1']), sid: 'foreground' })
    handler({ payload: { text: 'background text' }, session_id: 'bg-1', type: 'message.delta' })
    handler({ payload: { task_id: 'bg-1', text: 'finished' }, type: 'background.complete' })
    expect(appended).toEqual([]); expect(getTurnState().streaming).toBe('')
    expect(getUiState().bgTasks.has('bg-1')).toBe(false); expect(sys).toHaveBeenCalledWith('[bg bg-1] finished')
  })

  it('records an abandoned clarify prompt instead of dropping it at message.complete', () => {
    const { appended, handler } = makeGatewayEventHarness()
    liveClarify(); turnController.startMessage()
    handler({ payload: { text: 'done' }, type: 'message.complete' } as GatewayEvent)
    const abandoned = formatAbandonedClarify('Which model?', ['alpha', 'beta'], 'timed out')
    expect(appended.some(m => m.role === 'system' && m.text === abandoned)).toBe(true)
    expect(getOverlayState().clarify).toBeNull()
    expect(appended.at(-1)).toEqual({ role: 'assistant', text: 'done' })
  })

  it('records an abandoned clarify prompt on a turn-level error too', () => {
    const { appended, handler } = makeGatewayEventHarness()
    liveClarify(); turnController.startMessage()
    handler({ payload: { message: 'boom' }, type: 'error' } as GatewayEvent)
    expect(appended.some(m => m.text === formatAbandonedClarify('Which model?', ['alpha', 'beta'], 'timed out'))).toBe(true)
    expect(getOverlayState().clarify).toBeNull()
  })

  it('flushes an abandoned clarify only once across tool.complete and message.complete', () => {
    const { appended, handler } = makeGatewayEventHarness()
    liveClarify(); turnController.startMessage()
    handler({ payload: { name: 'clarify', tool_id: 'clarify-1' }, type: 'tool.complete' } as GatewayEvent)
    handler({ payload: { text: 'done' }, type: 'message.complete' } as GatewayEvent)
    const abandoned = formatAbandonedClarify('Which model?', ['alpha', 'beta'], 'timed out')
    expect(appended.filter(m => m.text === abandoned)).toHaveLength(1)
  })

  it('keeps a live clarify overlay untouched when the turn answered it first', () => {
    const { appended, handler } = makeGatewayEventHarness()
    turnController.startMessage()
    handler({ payload: { text: 'done' }, type: 'message.complete' } as GatewayEvent)
    expect(appended.every(m => !m.text.includes('no selection'))).toBe(true)
  })

  it('rings the completion bell on the real stdout, past the guarded proxy', () => {
    const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
    const { handler } = makeGatewayEventHarness({ bellOnComplete: true, isTTY: true })
    turnController.startMessage()
    handler({ payload: { text: 'done' }, type: 'message.complete' } as GatewayEvent)
    expect(write).toHaveBeenCalledWith('\x07')
  })

  it('stays silent when the bell is disabled or stdout is not a TTY', () => {
    const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
    for (const overrides of [{ bellOnComplete: false, isTTY: true }, { bellOnComplete: true, isTTY: false }]) {
      write.mockClear()
      const { handler } = makeGatewayEventHarness(overrides)
      turnController.startMessage()
      handler({ payload: { text: 'done' }, type: 'message.complete' } as GatewayEvent)
      expect(write).not.toHaveBeenCalled()
    }
  })

  it('appends the archived turn ending without a bell on a daemon-confirmed interrupt', () => {
    const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
    const { appended, handler, sys } = makeGatewayEventHarness({ bellOnComplete: true, isTTY: true })
    turnController.startMessage(); turnController.recordMessageDelta({ text: 'Partial draft' })
    turnController.interruptTurn({ gw: { request: vi.fn().mockResolvedValue({ ok: true }) }, sid: 'session-cut', sys })
    handler({ payload: { interrupted: true }, type: 'message.complete' } as GatewayEvent)
    expect(appended).toEqual([{ role: 'assistant', text: 'Partial draft\n\n*[interrupted]*' }, { kind: 'outcome', role: 'assistant', text: '', outcome: 'aborted' }])
    expect(write).not.toHaveBeenCalled()
  })

  it('records a confirmed interrupt with nothing to archive once, as its outcome row', () => {
    const { appended, handler, sys } = makeGatewayEventHarness()
    turnController.startMessage()
    turnController.interruptTurn({ gw: { request: vi.fn().mockResolvedValue({ ok: true }) }, sid: 'session-empty', sys })
    handler({ payload: { interrupted: true }, type: 'message.complete' } as GatewayEvent)
    expect(appended).toEqual([{ kind: 'outcome', role: 'assistant', text: '', outcome: 'aborted' }])
    expect(sys).not.toHaveBeenCalledWith('interrupted')
  })

  it('renders the real final messages when a natural completion races the Esc interrupt', () => {
    const { appended, handler, sys } = makeGatewayEventHarness()
    turnController.startMessage(); turnController.recordMessageDelta({ text: 'The real answer.' })
    turnController.interruptTurn({ gw: { request: vi.fn().mockResolvedValue({ ok: true }) }, sid: 'session-race', sys })
    handler({ payload: {}, type: 'message.complete' } as GatewayEvent)
    expect(appended).toEqual([{ role: 'assistant', text: 'The real answer.' }])
    expect(sys).not.toHaveBeenCalled()
  })

  it('pairs a subagent tool result with its call so the inspector can show a duration', () => {
    const { handler } = makeGatewayEventHarness()
    const base = { depth: 0, goal: 'audit policy', subagent_id: 'child-1', task_index: 0 }
    handler({ payload: { ...base, status: 'running' }, type: 'subagent.start' } as GatewayEvent)
    handler({ payload: { ...base, tool_call_id: 'call-1', tool_name: 'ReadFile', tool_preview: '{"file_path":"src/auth.ts"}' }, type: 'subagent.tool' } as GatewayEvent)
    handler({ payload: { ...base, tool_call_id: 'call-1', tool_duration_ms: 1_250, tool_name: 'ReadFile', tool_ok: true }, type: 'subagent.tool_result' } as GatewayEvent)
    const [agent] = getTurnState().subagents
    const [call] = agent?.toolCalls ?? []
    expect(agent?.toolCalls).toHaveLength(1)
    expect(call).toMatchObject({ id: 'call-1', name: 'ReadFile', ok: true, preview: '{"file_path":"src/auth.ts"}' })
    expect(agent?.tools.at(-1)).toContain('src/auth.ts')
    expect(agent?.tools.at(-1)).not.toContain('{"file_path"')
    expect((call?.endedAt ?? 0) - (call?.startedAt ?? 0)).toBe(1_250)
  })

  it('keeps a denied tool call visible as a failure rather than dropping it', () => {
    const { handler } = makeGatewayEventHarness()
    const base = { depth: 0, goal: 'audit policy', subagent_id: 'child-2', task_index: 0 }
    handler({ payload: { ...base, status: 'running' }, type: 'subagent.start' } as GatewayEvent)
    handler({ payload: { ...base, tool_name: 'ExecCommand' }, type: 'subagent.tool' } as GatewayEvent)
    handler({ payload: { ...base, tool_name: 'ExecCommand', tool_ok: false }, type: 'subagent.tool_result' } as GatewayEvent)
    const agent = getTurnState().subagents.find(i => i.id === 'child-2')
    expect(agent?.toolCalls).toHaveLength(1)
    expect(agent?.toolCalls?.[0]).toMatchObject({ name: 'ExecCommand', ok: false })
    expect(agent?.toolCalls?.[0]?.endedAt).toBeDefined()
  })
})

it.each(['provider_failed', 'aborted', 'tool_budget_exhausted', 'completed'] as const)(
  'archives explicit %s and notifies appropriately',
  outcome => {
    const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
    try {
      const { handler, appended } = makeGatewayEventHarness({ bellOnComplete: true, isTTY: true })
      turnController.startMessage()
      for (const event of adaptDaemonEvent('turn_end', { stop_reason: outcome })) handler(event as GatewayEvent)
      expect(appended).toEqual([{ kind: 'outcome', role: 'assistant', text: '', outcome }])
      const chunks = write.mock.calls.map(c => String(c[0]))
      if (outcome === 'completed') { expect(chunks.some(c => c.includes('Task finished'))).toBe(true); expect(chunks).toContain('\x07') }
      else if (outcome === 'provider_failed') { expect(chunks.some(c => c.includes('Task failed'))).toBe(true); expect(chunks).not.toContain('\x07') }
      else expect(chunks.filter(c => c === '\x07' || c.includes('Task '))).toEqual([])
    } finally { write.mockRestore() }
  },
)

it('emits terminal notifications on approval, plan ready, and clarify requests', () => {
  const write = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
  try {
    const { handler } = makeGatewayEventHarness({ bellOnComplete: true, isTTY: true })
    handler({ type: 'approval.request', payload: { request_id: 'plan-1', command: 'ExitPlanModeTool', description: 'Exit plan mode' } } as GatewayEvent)
    handler({ type: 'approval.request', payload: { request_id: 'cmd-1', command: 'rm -rf dist', description: 'Delete dist folder' } } as GatewayEvent)
    handler({ type: 'clarify.request', payload: { request_id: 'q-1', question: 'Deploy to staging?' } } as GatewayEvent)
    const chunks = write.mock.calls.map(c => String(c[0]))
    expect(chunks.some(c => c.includes('Plan ready'))).toBe(true)
    expect(chunks.some(c => c.includes('Approval needed') && c.includes('Delete dist folder'))).toBe(true)
    expect(chunks.some(c => c.includes('Xerxes has a question') && c.includes('Deploy to staging?'))).toBe(true)
  } finally { write.mockRestore() }
})
