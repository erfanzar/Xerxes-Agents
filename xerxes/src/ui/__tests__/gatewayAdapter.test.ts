// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { adaptDaemonEvent, sessionInfoFromInit, transcriptFromStoredMessages, usageFromStatus } from '../gatewayAdapter.js'

describe('gatewayAdapter', () => {
  it('keeps reflection proposals sticky and records a transcript breadcrumb, leaving ordinary notices transient', () => {
    const events = adaptDaemonEvent('notification', {
      category: 'reflection', type: 'proposal', message: 'Review a proposed skill',
      reflection: { id: 'p1', kind: 'skill_create', target: 'safe-build', rationale: 'Evidence', evidence_count: 1 },
    })
    expect(events).toEqual([
      { type: 'notification.show', payload: expect.objectContaining({ key: 'reflection', kind: 'sticky', text: expect.stringContaining('/xerxes') }) },
      { type: 'transcript.append', payload: { role: 'system', text: 'Reflection proposal p1: skill_create safe-build — /xerxes to review' } },
    ])
    expect(events[0]?.payload).not.toHaveProperty('ttl_ms')
    expect(adaptDaemonEvent('notification', { message: 'ordinary notice' })[0]?.payload).toMatchObject({ kind: 'ttl', ttl_ms: 8000 })
  })

  it('adapts workspace learning count broadcasts as typed app events', () => {
    expect(adaptDaemonEvent('learning_changed', { workspace: '/repo', counts: { pending_proposals: 2, pending_lessons: 3 } }))
      .toEqual([{ type: 'learning.changed', payload: { workspace: '/repo', counts: { pending_proposals: 2, pending_lessons: 3 } } }])
  })

  it('maps init payloads into session info', () => {
    const info = sessionInfoFromInit({
      agent_name: 'xerxes', context_tokens: 12, cwd: '/repo', head_hash: 'abc123', max_context: 200,
      mode: 'researcher', model: 'claude-code/opus', permission_mode: 'accept-all', session_id: 'sid123',
      skills: ['deep-scan'], skill_descriptions: { 'deep-scan': 'scan deeply' }, version: '0.2.6',
    })
    expect(info).toMatchObject({
      cwd: '/repo', head_hash: 'abc123', mode: 'researcher', model: 'claude-code/opus',
      permission_mode: 'accept-all', profile_name: 'xerxes', session_id: 'sid123', version: '0.2.6',
      usage: { context_used: 12, context_max: 200 },
      skills: { skills: ['deep-scan'] }, skillDescriptions: { 'deep-scan': 'scan deeply' },
    })
  })

  it('keeps full multiline tool output while bounding its compact summary', () => {
    const payload = adaptDaemonEvent('tool_result', {
      duration_ms: 1, name: 'ReadFile', return_value: 'x'.repeat(1000) + '\nlast line', tool_call_id: 'call_1',
    })[0]?.payload as { result_text?: string; summary?: string }
    expect(payload.result_text).toBe('x'.repeat(1000) + '\nlast line')
    expect(payload.summary).toHaveLength(600)
    expect(String(payload.summary)).toMatch(/…$/)
  })

  it('forwards a cancelled turn_end as a daemon-confirmed interruption', () => {
    expect(adaptDaemonEvent('turn_end', { cancelled: true, session_id: 's1' })).toEqual([{ payload: { interrupted: true }, type: 'message.complete' }])
    expect(adaptDaemonEvent('turn_end', { cancelled: false, session_id: 's1' })).toEqual([{ payload: {}, type: 'message.complete' }])
    expect(adaptDaemonEvent('turn_end', {})).toEqual([{ payload: {}, type: 'message.complete' }])
  })

  it('adapts tolerated PascalCase bridge event aliases through the native event path', () => {
    expect(adaptDaemonEvent('TextPart', { text: 'hello' })).toEqual([{ payload: { text: 'hello' }, type: 'message.delta' }])
    expect(adaptDaemonEvent('TurnEnd', { cancelled: true })).toEqual([{ payload: { interrupted: true }, type: 'message.complete' }])
    expect(adaptDaemonEvent('FutureEvent', { value: 1 })).toEqual([{ payload: { value: 1 }, type: 'future_event' }])
  })

  it('maps background completion and generated title events', () => {
    expect(adaptDaemonEvent('background.complete', { task_id: 'bg-1', text: 'finished' }))
      .toEqual([{ payload: { task_id: 'bg-1', text: 'finished' }, type: 'background.complete' }])
    expect(adaptDaemonEvent('session_title', { session_id: 'bg-1', title: 'Audit runtime' }))
      .toEqual([{ payload: { session_id: 'bg-1', title: 'Audit runtime' }, type: 'session_title' }])
  })

  it('marks denied and failed tool results without exposing successful payloads as errors', () => {
    const errOf = (permitted: boolean, return_value: string, tool_call_id: string) =>
      (adaptDaemonEvent('tool_result', { name: 'ExecCommand', permitted, return_value, tool_call_id })[0]?.payload as { error?: string }).error
    expect(errOf(false, 'Cancelled before execution.', 'call_denied')).toBe('Cancelled before execution.')
    expect(errOf(true, 'Tool execution failed: command not found', 'call_failed')).toBe('Tool execution failed: command not found')
    expect(errOf(true, '{"stdout":"ok"}', 'call_ok')).toBeUndefined()
  })

  it('reads flat token usage from the native daemon status payload', () => {
    const events = adaptDaemonEvent('status_update', {
      context_tokens: 21, input_tokens: 8, max_context: 1000, mode: 'code', output_tokens: 13,
      permission_mode: 'auto', total_input_tokens: 8, total_output_tokens: 13, total_tokens: 21,
    })
    expect((events[0]?.payload as { usage?: Record<string, unknown> }).usage)
      .toMatchObject({ context_max: 1000, context_used: 21, input: 8, output: 13, total: 21 })
    expect((events[1]?.payload as Record<string, unknown>).permission_mode).toBe('auto')
    expect(events.some(e => e.type === 'transcript.append')).toBe(false)
  })

  it('does not invent a code mode for usage-only turn-end status updates', () => {
    const [statusEv, infoEv] = adaptDaemonEvent('status_update', { context_tokens: 21, input_tokens: 8, output_tokens: 13, total_tokens: 21 })
    for (const payload of [statusEv?.payload, infoEv?.payload]) {
      expect(payload).not.toHaveProperty('mode')
      expect(payload).not.toHaveProperty('reasoning_effort')
    }
  })

  it('normalizes stored transcript messages', () => {
    expect(transcriptFromStoredMessages([
      { content: '<attached_files>hidden</attached_files>\n\nhi', role: 'user', text: 'hi' },
      { content: [{ text: 'hello' }, { content: 'again' }], role: 'assistant' },
      { content: 'internal system prompt', role: 'system' },
      { content: 'x'.repeat(700), role: 'tool' },
      { content: 'skip', role: 'bad' },
    ])).toEqual([{ role: 'user', text: 'hi' }, { role: 'assistant', text: 'hello\nagain' }])
  })

  it('keeps thinking and reconciles stored tool calls like the replay path', () => {
    expect(transcriptFromStoredMessages([
      { content: 'check auth', role: 'user' },
      {
        content: 'Let me read the file.', role: 'assistant', thinking: 'reasoning trace',
        tool_calls: [
          { function: { arguments: { path: 'src/auth.ts' }, name: 'ReadFile' }, id: 'call_1', type: 'function' },
          { id: 'call_2', name: 'GrepTool', input: { pattern: 'token' } },
        ],
      },
      { content: 'file body', name: 'ReadFile', role: 'tool', tool_call_id: 'call_1', duration_ms: 250 },
      { content: 'Tool execution failed: grep exploded', is_error: true, role: 'tool', tool_call_id: 'call_2' },
      { content: 'The flow starts in auth.ts.', role: 'assistant' },
    ])).toEqual([
      { role: 'user', text: 'check auth' },
      { role: 'assistant', text: 'Let me read the file.', thinking: 'reasoning trace' },
      { context: 'src/auth.ts', duration_s: 0.25, name: 'ReadFile', role: 'tool' },
      { context: 'token', error: 'Tool execution failed: grep exploded', name: 'GrepTool', role: 'tool' },
      { role: 'assistant', text: 'The flow starts in auth.ts.' },
    ])
  })

  it('summarizes long stored arguments instead of echoing truncated JSON', () => {
    const longCommand = `grep -aE 'LOADED' engine.log ${'x'.repeat(300)}`
    const rows = transcriptFromStoredMessages([{
      content: '', role: 'assistant',
      tool_calls: [{ function: { arguments: JSON.stringify({ args: ['-o', 'BatchMode=yes', 'n_server_spot_m', longCommand] }), name: 'exec_command' }, id: 'call_long' }],
    }])
    const context = rows[0]?.context ?? ''
    expect(context.startsWith('-o BatchMode=yes n_server_spot_m')).toBe(true)
    expect(context).not.toContain('"args"')
    expect(context.endsWith('\u2026')).toBe(true)
    expect(context.length).toBeLessThanOrEqual(200)
  })

  it('bounds stored tool argument previews like replayPreviewText', () => {
    const rows = transcriptFromStoredMessages([{
      content: '', role: 'assistant',
      tool_calls: [{ function: { arguments: JSON.stringify({ q: 'x'.repeat(500) }), name: 'Search' }, id: 'call_9' }],
    }])
    expect(rows).toHaveLength(1)
    expect(rows[0]).toMatchObject({ role: 'tool', name: 'Search' })
    expect(String(rows[0]?.context).length).toBeLessThanOrEqual(200)
    expect(String(rows[0]?.context)).toMatch(/…$/)
  })

  it('drops orphan stored tool results instead of leaking tool output', () => {
    expect(transcriptFromStoredMessages([
      { content: 'visible', role: 'user' },
      { content: 'x'.repeat(700), name: 'ReadFile', role: 'tool', tool_call_id: 'missing' },
      { content: 'answer', role: 'assistant' },
    ])).toEqual([{ role: 'user', text: 'visible' }, { role: 'assistant', text: 'answer' }])
  })

  it('filters internal user prompts from stored messages like the daemon replay', () => {
    expect(transcriptFromStoredMessages([
      { content: 'real question', role: 'user' },
      { content: "[Skill 'deepscan' activated]\n\n## Skill: deepscan\nprivate instructions", role: 'user' },
      { content: '[Skill deepscan activated]\n\nprivate instructions', role: 'user' },
      { content: '[sub-agent events]\n[Agent scan] -> ReadFile', role: 'user' },
      { content: '[steer from user]\nfocus on tests', role: 'user' },
      { content: '[steer from user saved for next turn]\nremember this', role: 'user' },
      { content: 'Please compact this conversation: internal compaction prompt', role: 'user' },
      { content: 'visible follow up', role: 'user' },
      { content: 'answer', role: 'assistant' },
    ])).toEqual([{ role: 'user', text: 'real question' }, { role: 'user', text: 'visible follow up' }, { role: 'assistant', text: 'answer' }])
  })

  it('maps stream and tool events to UI events', () => {
    expect(adaptDaemonEvent('text_part', { text: 'hello' })).toEqual([{ payload: { text: 'hello' }, type: 'message.delta' }])
    expect(adaptDaemonEvent('think_part', { think: 'hidden chain' })).toEqual([{ payload: { text: 'hidden chain' }, type: 'thinking.delta' }])
    expect(adaptDaemonEvent('tool_call', { arguments: '{"q":"x"}', id: 'call_1', name: 'ReadFile' }))
      .toEqual([{ payload: { args_text: '{"q":"x"}', name: 'ReadFile', tool_id: 'call_1' }, type: 'tool.start' }])
    expect(adaptDaemonEvent('tool_result', { display_blocks: [{ body: 'short', type: 'brief' }], duration_ms: 250, name: 'ReadFile', return_value: 'full output', tool_call_id: 'call_1' }))
      .toEqual([{ payload: { duration_s: 0.25, inline_diff: '', name: 'ReadFile', result_text: 'full output', summary: 'short', todos: undefined, tool_id: 'call_1' }, type: 'tool.complete' }])
  })

  it('surfaces runtime {level, message} notices instead of showing a blank toast', () => {
    expect(adaptDaemonEvent('notification', { level: 'info', message: 'Interrupt stopped 2 delegated agents.' }))
      .toEqual([{ payload: { id: '', key: '', kind: 'ttl', level: 'info', text: 'Interrupt stopped 2 delegated agents.', ttl_ms: 8000 }, type: 'notification.show' }])
    expect(adaptDaemonEvent('notification', { level: 'error', message: 'provider exploded' })[0])
      .toMatchObject({ payload: { level: 'error', text: 'provider exploded' }, type: 'notification.show' })
    expect(adaptDaemonEvent('notification', { level: 'info' })).toEqual([])
  })

  it('maps replay notifications to transcript append events instead of live streaming', () => {
    const cases: Array<[Record<string, unknown>, Record<string, unknown>]> = [
      [{ body: 'old answer', type: 'replay_assistant' }, { role: 'assistant', text: 'old answer' }],
      [{ body: '✨ old prompt', type: 'replay_user' }, { role: 'user', text: 'old prompt' }],
      [{ body: '✨ <turn-context>\nCurrent goal: keep going\n</turn-context>\n\nfollow as the goal says', type: 'replay_user' }, { role: 'user', text: 'follow as the goal says' }],
      [{ body: 'old answer', payload: { thinking: 'old trace' }, type: 'replay_assistant' }, { role: 'assistant', text: 'old answer', thinking: 'old trace' }],
      [{ body: 'old answer', thinking: 'legacy trace', type: 'replay_assistant' }, { role: 'assistant', text: 'old answer', thinking: 'legacy trace' }],
    ]
    for (const [input, expected] of cases) {
      expect(adaptDaemonEvent('notification', { category: 'history', ...input })).toEqual([{ payload: expected, type: 'transcript.append' }])
    }
  })

  it('keeps compaction notices as visible transcript rows', () => {
    expect(adaptDaemonEvent('notification', {
      body: 'Auto-compacted 42 message(s): 100000 → 12000 tokens.', category: 'history',
      payload: { automatic: true, tokens_after: 12000, tokens_before: 100000 }, type: 'compaction',
    })).toEqual([{ payload: { role: 'system', text: 'Auto-compacted 42 message(s): 100000 → 12000 tokens.' }, type: 'transcript.append' }])
  })

  it('maps replay_tool notifications to tool transcript rows like live completions', () => {
    const cases: Array<[string, Record<string, unknown>, Record<string, unknown>]> = [
      ['✓ ReadFile', { context: '{"path":"src/auth.ts"}', duration_ms: 250, name: 'ReadFile', ok: true }, { context: 'src/auth.ts', duration_s: 0.25, name: 'ReadFile', role: 'tool' }],
      ['✗ ExecCommand', { name: 'ExecCommand', ok: false, preview: 'Tool execution denied.' }, { error: 'Tool execution denied.', name: 'ExecCommand', role: 'tool' }],
      ['✗ GrepTool', { name: 'GrepTool', ok: false }, { error: 'Tool execution failed.', name: 'GrepTool', role: 'tool' }],
    ]
    for (const [body, payload, expected] of cases) {
      expect(adaptDaemonEvent('notification', { body, category: 'history', payload, type: 'replay_tool' }))
        .toEqual([{ payload: expected, type: 'transcript.append' }])
    }
  })

  it('keeps clarify responses addressable by daemon request id and question id', () => {
    expect(adaptDaemonEvent('question_request', {
      flow: 'provider', id: 'req_1', tool_call_id: 'tool-clarify-1',
      questions: [{ allow_free_form: false, id: 'q1', options: ['yes', 'no'], placeholder: 'Pick one', question: 'Continue?' }],
    })).toEqual([{
      payload: { allow_free_form: false, choices: ['yes', 'no'], placeholder: 'Pick one', question: 'Continue?', question_id: 'q1', request_id: 'req_1:q1', source: 'provider', tool_id: 'tool-clarify-1' },
      type: 'clarify.request',
    }])
  })

  it('maps a question_response (another client, or the daemon timeout) to clarify.resolved', () => {
    expect(adaptDaemonEvent('question_response', { id: 'req_1', answers: { q1: 'yes (Recommended)' }, auto: true }))
      .toEqual([{ type: 'clarify.resolved', payload: { request_id: 'req_1', answer: 'yes (Recommended)', auto: true } }])
    expect(adaptDaemonEvent('question_response', { id: 'req_2', answers: { answer: 'no' } }))
      .toEqual([{ type: 'clarify.resolved', payload: { request_id: 'req_2', answer: 'no', auto: false } }])
  })

  it('keeps approval responses addressable by their daemon request id', () => {
    expect(adaptDaemonEvent('approval_request', { action: 'ExecCommand', allow_permanent: false, description: 'Run the test suite', request_id: 'permission-42' }))
      .toEqual([{ payload: { allow_permanent: false, command: 'ExecCommand', description: 'Run the test suite', request_id: 'permission-42' }, type: 'approval.request' }])
  })

  it('maps nested subagent progress', () => {
    expect(adaptDaemonEvent('subagent_event', {
      agent_id: 'a1', agent_name: 'security-review', event: { payload: { text: 'working' }, type: 'text_part' }, subagent_type: 'reviewer', task_index: 2,
    })).toEqual([{
      payload: { agent_name: 'security-review', agent_type: 'reviewer', depth: 0, goal: 'reviewer', parent_id: null, status: 'running', subagent_id: 'a1', task_index: 2, text: 'working' },
      type: 'subagent.progress',
    }])
  })

  it('preserves agent-panel metadata and completion metrics', () => {
    const [event] = adaptDaemonEvent('subagent_event', {
      agent_id: 'policy-child', agent_name: 'policy-review', agent_type: 'reviewer', creator_id: 'runtime-parent',
      event: {
        payload: { api_calls: 4, duration_seconds: 12.5, files_read: ['src/auth.ts'], files_written: ['src/policy.ts'], input_tokens: 1200, output_tokens: 320, reasoning_tokens: 90, status: 'completed', summary: 'Policy review complete.', tool_count: 7 },
        type: 'turn_end',
      },
      model: 'grok-code-fast', provider_profile: 'audit-profile', reasoning_effort: 'high',
      parent_id: 'runtime-parent', rules: ['read-only audit'], task_index: 1, title: 'Policy audit', toolsets: ['ReadFile', 'Grep'],
    })
    expect(event).toMatchObject({
      type: 'subagent.complete',
      payload: {
        api_calls: 4, creator_id: 'runtime-parent', duration_seconds: 12.5, files_read: ['src/auth.ts'], files_written: ['src/policy.ts'],
        input_tokens: 1200, model: 'grok-code-fast', provider_profile: 'audit-profile', reasoning_effort: 'high',
        output_tokens: 320, reasoning_tokens: 90, rules: ['read-only audit'], status: 'completed',
        summary: 'Policy review complete.', title: 'Policy audit', tool_count: 7, toolsets: ['ReadFile', 'Grep'],
      },
    })
  })

  it('falls back to subagent ids when nested subagent type is empty', () => {
    expect(adaptDaemonEvent('subagent_event', {
      agent_id: 'r01-runtime', event: { payload: { name: 'ListDir' }, type: 'tool_call' }, subagent_type: '', task_index: 2,
    })).toEqual([{
      payload: { agent_type: '', depth: 0, goal: 'r01-runtime', parent_id: null, status: 'running', subagent_id: 'r01-runtime', task_index: 2, tool_name: 'ListDir', tool_preview: '' },
      type: 'subagent.tool',
    }])
  })

  it('maps daemon subagent stream notifications into live subagent events', () => {
    const expected = { agent_type: 'researcher', goal: 'researcher', parent_id: 'call_spawn', status: 'running', subagent_id: 'task_1', task_index: 0, text: 'ReadFile README.md', tool_count: 3 }
    expect(adaptDaemonEvent('notification', {
      body: 'ReadFile README.md', category: 'subagent_stream', type: 'subagent_stream',
      payload: { action: 'ReadFile README.md', agent_type: 'researcher', count: 3, parent: 'call_spawn', status: 'running', task_id: 'task_1' },
    })).toEqual([{ payload: expected, type: 'subagent.start' }, { payload: expected, type: 'subagent.progress' }])
  })

  it('uses daemon stream labels when subagent agent_type is empty', () => {
    const expected = { agent_name: 'r01-runtime#agent123', goal: 'r01-runtime#agent123', parent_id: 'call_spawn', status: 'running', subagent_id: 'agent123456789', task_index: 0, text: 'ListDir', tool_count: 20 }
    expect(adaptDaemonEvent('notification', {
      body: 'ListDir', category: 'subagent_stream', type: 'subagent_stream',
      payload: { action: 'ListDir', agent_type: '', count: 20, label: 'r01-runtime#agent123', parent: 'call_spawn', status: 'running', task_id: 'agent123456789' },
    })).toEqual([{ payload: expected, type: 'subagent.start' }, { payload: expected, type: 'subagent.progress' }])
  })

  it('maps terminal daemon subagent stream notifications into completion events', () => {
    expect(adaptDaemonEvent('notification', {
      body: 'done', category: 'subagent_stream', type: 'subagent_stream',
      payload: { agent_type: 'reviewer', count: 8, result: 'final notes', status: 'completed', task_id: 'task_2' },
    })).toEqual([{
      payload: { agent_type: 'reviewer', goal: 'reviewer', parent_id: null, status: 'completed', subagent_id: 'task_2', summary: 'final notes', task_index: 0, text: 'done', tool_count: 8 },
      type: 'subagent.complete',
    }])
  })

  it('normalizes PascalCase nested tool events while preserving parallel agent identity', () => {
    expect(adaptDaemonEvent('subagent_event', {
      agent_id: 'research-child', depth: 1, goal: 'inspect documentation', parent_id: 'root-agent', subagent_type: 'researcher', task_index: 0,
      event: { payload: { arguments: '{"file_path":"README.md"}', name: 'ReadFile' }, type: 'ToolCall' },
    })).toEqual([{
      payload: { agent_type: 'researcher', depth: 1, goal: 'inspect documentation', parent_id: 'root-agent', status: 'running', subagent_id: 'research-child', task_index: 0, tool_name: 'ReadFile', tool_preview: '{"file_path":"README.md"}' },
      type: 'subagent.tool',
    }])
    const reviewBase = { agent_type: 'reviewer', depth: 1, goal: 'run verification', parent_id: 'root-agent', status: 'running', subagent_id: 'review-child', task_index: 1 }
    expect(adaptDaemonEvent('subagent_event', {
      agent_id: 'review-child', depth: 1, goal: 'run verification', parent_id: 'root-agent', subagent_type: 'reviewer', task_index: 1,
      event: { payload: { name: 'ExecCommand', permitted: true, return_value: 'checks passed\nmore output' }, type: 'ToolResult' },
    })).toEqual([
      { payload: { ...reviewBase, tool_name: 'ExecCommand', tool_ok: true, tool_preview: 'checks passed\nmore output' }, type: 'subagent.tool_result' },
      { payload: { ...reviewBase, text: '✓ ExecCommand — checks passed' }, type: 'subagent.progress' },
    ])
  })
})

describe('usageFromStatus partial updates', () => {
  it('omits fields the payload does not carry so a merge cannot erase them', () => {
    const full = usageFromStatus({ total_input_tokens: 100, total_output_tokens: 10, cache_read_tokens: 5_000, context_tokens: 8_000, max_context: 272_000 })
    const tick = usageFromStatus({ total_input_tokens: 120, total_output_tokens: 14 })
    expect(tick).not.toHaveProperty('cache_read')
    expect(tick).not.toHaveProperty('context_used')
    expect(tick).not.toHaveProperty('context_max')
    expect({ ...full, ...tick }).toMatchObject({ cache_read: 5_000, context_used: 8_000, context_max: 272_000, input: 120 })
  })

  it('still reports an explicit zero the payload does carry', () => {
    expect(usageFromStatus({ total_input_tokens: 5, cache_read_tokens: 0 }).cache_read).toBe(0)
  })

  it('does not reset token totals when a status event carries no token fields', () => {
    const tick = usageFromStatus({ mode: 'plan', reasoning_effort: 'high' })
    expect(tick).not.toHaveProperty('input'); expect(tick).not.toHaveProperty('output'); expect(tick).not.toHaveProperty('total')
  })

  it('marks per-round timing as a delta instead of replacing cumulative session timing', () => {
    const events = adaptDaemonEvent('status_update', {
      llm_duration_ms: 12_000, model: 'openai-codex/gpt-5.4', tokens_per_second: 52,
      total_input_tokens: 353_500, total_output_tokens: 6_900, ttft_ms: 16_100,
    })
    expect(events[0]).toMatchObject({
      type: 'status.update',
      payload: { telemetry_delta: { llm_ms: 12_000, ttft_ms: 16_100 }, usage: { input: 353_500, output: 6_900, tok_per_sec: 52 } },
    })
    expect((events[0]?.payload as Record<string, unknown> | undefined)?.usage).not.toHaveProperty('llm_ms')
    expect((events[1]?.payload as Record<string, unknown> | undefined)?.usage).not.toHaveProperty('llm_ms')
  })

  it('parses cumulative telemetry when the daemon sends it and omits it otherwise', () => {
    expect(usageFromStatus({
      total_input_tokens: 592_000_000, total_output_tokens: 931_000, turn_count: 64, llm_steps: 1_200,
      tool_steps: 906, llm_duration_ms: 53_111_000, tool_duration_ms: 11_665_000, ttft_avg_ms: 8_800,
      ttft_samples: 1_200, ttft_total_ms: 10_560_000, tokens_per_second: 44, cache_hit_rate: 0.98,
    })).toMatchObject({
      turns: 64, llm_steps: 1_200, tool_steps: 906, llm_ms: 53_111_000, tool_ms: 11_665_000,
      ttft_avg_ms: 8_800, ttft_samples: 1_200, ttft_total_ms: 10_560_000, tok_per_sec: 44, cache_hit_rate: 0.98,
    })
    const legacy = usageFromStatus({ total_input_tokens: 10, total_output_tokens: 2 })
    expect(legacy).not.toHaveProperty('turns'); expect(legacy).not.toHaveProperty('llm_ms'); expect(legacy).not.toHaveProperty('cache_hit_rate')
  })
})

describe('harness-written prompts in history', () => {
  it('never shows them, and shows the user only what they typed', () => {
    const rows = transcriptFromStoredMessages([
      { role: 'user', content: '<turn-context>\ngoal status\n</turn-context>\n\nfix the build', text: 'fix the build' },
      { role: 'user', content: 'Goal round 2/unlimited — ship it', origin: 'goal' },
      { role: 'user', content: 'monitor saw a failure', origin: 'monitor' },
      { role: 'user', content: 'Output limit reached; resume.', origin: 'harness' },
      { role: 'user', content: '<turn-context>\nCurrent goal: …\n</turn-context>\n\ny' },
    ])
    expect(rows.filter(r => r.role === 'user').map(r => r.text)).toEqual(['fix the build', 'y'])
  })
})

describe('harness prompts saved before origins existed', () => {
  it('hides old goal rounds and shows an old retry prompt as Continue', () => {
    const rows = transcriptFromStoredMessages([
      { role: 'user', content: 'Goal round 1/unlimited — Run a 10-iteration campaign' },
      { role: 'user', content: 'Continue. Your previous reply was cut off by an error (cyber_policy). Pick up where you stopped.' },
      { role: 'user', content: 'Goal round robin scheduling is broken' },
    ])
    expect(rows.filter(r => r.role === 'user').map(r => r.text)).toEqual(['Continue', 'Goal round robin scheduling is broken'])
  })
})
