// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import {
  transcriptContextComposedEvent, transcriptMessageAppendedEvent, transcriptPolicyDecidedEvent,
  transcriptRequestPreparedEvent, transcriptToolCompletedEvent, transcriptToolStartedEvent,
  transcriptTurnCompletedEvent, transcriptTurnStartedEvent,
} from '../src/session/transcriptEventLog.js'
import { projectTranscriptEvents } from '../src/session/transcriptProjection.js'

const sid = 'facefeedfacefeed', turnId = 'turn-1'
const id = (sequence: number) => ({ eventId: `event-${sequence}`, sequence })

test('typed lifecycle events deterministically project turn, request, context, policy, and tool state', () => {
  const events = [
    transcriptTurnStartedEvent(sid, turnId, { mode: 'objective' }, id(1)),
    transcriptRequestPreparedEvent(sid, turnId, { model: 'openai/gpt-test', provider: 'openai', ephemeralFields: ['provider_api_key'] }, id(2)),
    transcriptContextComposedEvent(sid, turnId, { messageCount: 4, modelVisible: true, sources: ['transcript', 'project_context'] }, id(3)),
    transcriptPolicyDecidedEvent(sid, turnId, { action: 'tool.execute', decision: 'allow', reason: 'approved capability' }, id(4)),
    transcriptToolStartedEvent(sid, turnId, { callId: 'call-1', name: 'ReadFile', arguments: { file_path: 'README.md' } }, id(5)),
    transcriptToolCompletedEvent(sid, turnId, { callId: 'call-1', name: 'ReadFile', ok: true, result: { bytes: 42 } }, id(6)),
    transcriptMessageAppendedEvent(sid, 0, { role: 'assistant', content: 'done' }, id(7)),
    transcriptTurnCompletedEvent(sid, turnId, { stopReason: 'completed', usage: { inputTokens: 10, outputTokens: 2 } }, id(8)),
  ]
  const projection = projectTranscriptEvents(events)
  expect(projection).toEqual({
    lastSequence: 8,
    messages: [{ role: 'assistant', content: 'done' }],
    turns: [{
      context: { messageCount: 4, modelVisible: true, sources: ['transcript', 'project_context'] },
      ended: true, mode: 'objective',
      policies: [{ action: 'tool.execute', decision: 'allow', reason: 'approved capability' }],
      request: { model: 'openai/gpt-test', provider: 'openai', ephemeralFields: ['provider_api_key'] },
      stopReason: 'completed',
      tools: [{ arguments: { file_path: 'README.md' }, callId: 'call-1', name: 'ReadFile', ok: true, result: { bytes: 42 }, status: 'completed' }],
      turnId, usage: { inputTokens: 10, outputTokens: 2 },
    }],
  })
  expect(projectTranscriptEvents([...events].reverse())).toEqual(projection)
})

test('projection rejects duplicate or gapped current event sequences', () => {
  const first = transcriptTurnStartedEvent(sid, turnId, {}, id(1))
  expect(() => projectTranscriptEvents([first, transcriptTurnCompletedEvent(sid, turnId, { stopReason: 'completed' }, id(1))])).toThrow('duplicate transcript event sequence 1')
  expect(() => projectTranscriptEvents([first, transcriptTurnCompletedEvent(sid, turnId, { stopReason: 'completed' }, id(3))])).toThrow('transcript event sequence gap: expected 2, received 3')
})

test('projection marks incomplete turns and tools without inventing terminal success', () => {
  const projection = projectTranscriptEvents([
    transcriptTurnStartedEvent(sid, turnId, {}, id(1)),
    transcriptToolStartedEvent(sid, turnId, { callId: 'call-1', name: 'ReadFile', arguments: {} }, id(2)),
  ])
  expect(projection.turns[0]?.ended).toBeFalse()
  expect(projection.turns[0]?.stopReason).toBeUndefined()
  expect(projection.turns[0]?.tools[0]?.status).toBe('running')
})
