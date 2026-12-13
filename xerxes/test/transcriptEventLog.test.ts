// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  encodeTranscriptEvent, readTranscriptEventLines, transcriptMessageAppendedEvent,
  transcriptTurnCompletedEvent, transcriptTurnStartedEvent,
} from '../src/session/transcriptEventLog.js'

const SID = 'facefeedfacefeed'

test('typed transcript events round-trip with stable JSONL field names', () => {
  const event = transcriptMessageAppendedEvent(SID, 2, { role: 'assistant', content: 'done' }, { eventId: 'event-00000002', sequence: 7 })
  const encoded = encodeTranscriptEvent(event)
  expect(JSON.parse(encoded)).toEqual({ event_schema_version: 1, type: 'message_appended', session_id: SID, event_id: 'event-00000002', sequence: 7, index: 2, message: { role: 'assistant', content: 'done' } })
  expect(readTranscriptEventLines(encoded, SID)).toEqual({ events: [event], malformedLines: 0, partialTail: false })
})

test('lifecycle events round-trip through the shared JSONL codec', () => {
  const events = [
    transcriptTurnStartedEvent(SID, 'turn-1', { mode: 'code' }, { eventId: 'event-1', sequence: 1 }),
    transcriptTurnCompletedEvent(SID, 'turn-1', { stopReason: 'completed' }, { eventId: 'event-2', sequence: 2 }),
  ]
  expect(readTranscriptEventLines(events.map(encodeTranscriptEvent).join(''), SID)).toMatchObject({ events, malformedLines: 0 })
})

test('event reader accepts legacy journal rows and rejects cross-session events', () => {
  const text = `${JSON.stringify({ index: 1, message: { role: 'assistant', content: 'legacy' } })}\n${JSON.stringify({ event_schema_version: 1, type: 'message_appended', session_id: 'other-session', index: 2, message: { role: 'assistant', content: 'wrong session' } })}\n`
  expect(readTranscriptEventLines(text, SID)).toEqual({ events: [transcriptMessageAppendedEvent(SID, 1, { role: 'assistant', content: 'legacy' })], malformedLines: 1, partialTail: false })
})

test('event reader preserves the valid prefix and reports a torn final line', () => {
  const first = encodeTranscriptEvent(transcriptMessageAppendedEvent(SID, 0, { role: 'user', content: 'hello' }))
  const res = readTranscriptEventLines(`${first}{"event_schema_version":1`, SID)
  expect(res).toMatchObject({ malformedLines: 0, partialTail: true })
  expect(res.events).toHaveLength(1)
  expect(res.events[0]?.type).toBe('message_appended')
  expect(res.events[0] && 'index' in res.events[0] ? res.events[0].index : -1).toBe(0)
})

test('event reader treats complete JSON without a newline delimiter as a partial tail', () => {
  const unterminated = encodeTranscriptEvent(transcriptMessageAppendedEvent(SID, 0, { role: 'user', content: 'hello' })).trimEnd()
  expect(readTranscriptEventLines(unterminated, SID)).toEqual({ events: [], malformedLines: 0, partialTail: true })
})

test('current events require stable IDs and safe positive sequences', () => {
  const current = { event_schema_version: 1, type: 'message_appended', session_id: SID, event_id: 'event-00000001', sequence: 1, index: 0, message: { role: 'user', content: 'hello' } }
  expect(readTranscriptEventLines(`${JSON.stringify(current)}\n`, SID).events[0]).toMatchObject({ eventId: 'event-00000001', sequence: 1 })
  expect(readTranscriptEventLines(`${JSON.stringify({ ...current, event_id: '' })}\n`, SID).malformedLines).toBe(1)
  expect(readTranscriptEventLines(`${JSON.stringify({ ...current, sequence: 0 })}\n`, SID).malformedLines).toBe(1)
})

test('event factory rejects unsafe indexes', () => {
  expect(() => transcriptMessageAppendedEvent(SID, -1, {})).toThrow('invalid transcript message event')
  expect(() => transcriptMessageAppendedEvent(SID, Number.NaN, {})).toThrow('invalid transcript message event')
})
