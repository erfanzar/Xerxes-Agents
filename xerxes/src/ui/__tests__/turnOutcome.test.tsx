// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { expect, it } from 'vitest'
import { TURN_STOP_REASONS, turnOutcomeLabel } from '../../types/turnOutcome.js'
import { toTranscriptMessages } from '../domain/messages.js'
import { adaptDaemonEvent, transcriptFromStoredMessages } from '../gatewayAdapter.js'
import { MessageLine } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import { expectFrame, withScreen } from './support/overlayRenderHarness.js'

const codeTheme = themeForMode(DEFAULT_THEME, 'code')
const titleCase = (l: string) => (l ? `${l[0]!.toUpperCase()}${l.slice(1)}` : l)
const ABNORMAL = TURN_STOP_REASONS.filter(o => o !== 'completed' && o !== 'objective_verified')

it('retains outcomes on user, assistant and tool boundaries without fabricating assistant text', () => {
  const messages = toTranscriptMessages(transcriptFromStoredMessages([
    { role: 'user', content: 'No output', turn_outcome: { version: 1, reason: 'provider_failed' } }, { role: 'user', content: 'Tool only' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'c', function: { name: 'read_file', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c', content: 'file contents', turn_outcome: { version: 1, reason: 'aborted' } },
    { role: 'user', content: 'Success' }, { role: 'assistant', content: 'Actual answer', turn_outcome: { version: 1, reason: 'completed' } },
  ]))
  expect(messages.filter(m => m.kind === 'outcome').map(m => m.outcome)).toEqual(['provider_failed', 'aborted', 'completed'])
  expect(messages.filter(m => m.role === 'assistant' && !m.kind).map(m => m.text)).toEqual(['Actual answer'])
  expect(messages.findIndex(m => m.kind === 'trail')).toBe(messages.findIndex(m => m.outcome === 'aborted') - 1)
  expect(toTranscriptMessages(transcriptFromStoredMessages([{ role: 'tool', turn_outcome: { version: 1, reason: 'aborted' } }]))).toEqual([{ kind: 'outcome', role: 'assistant', text: '', outcome: 'aborted' }])
})

it('validates replay metadata instead of trusting displayed diagnostic text', () => {
  const frame = { category: 'history', type: 'replay_outcome', body: 'arbitrary provider error', payload: { version: 1, reason: 'aborted' } }
  expect(adaptDaemonEvent('notification', frame)).toEqual([{ type: 'transcript.append', payload: { role: 'assistant', text: 'interrupted', outcome: 'aborted' } }])
  expect(adaptDaemonEvent('notification', { ...frame, payload: { version: 1, reason: 'secret-value' } })).toEqual([])
  expect(transcriptFromStoredMessages([{ role: 'user', content: 'Request', turn_outcome: { version: 1, reason: 'completed', diagnostic: 'secret' } }])).toEqual([{ role: 'user', text: 'Request' }])
})

it.each([28, 80])('renders truthful one-line receipts for abnormal stops and stays quiet on normal completion at %i columns', width =>
  withScreen(<box flexDirection="column">{TURN_STOP_REASONS.map(outcome => <MessageLine key={outcome} msg={{ kind: 'outcome', role: 'assistant', text: '', outcome }} t={codeTheme} />)}</box>,
    async ({ screen }) => { expectFrame(screen, ['● Interrupted', '● Failed', ...(width === 80 ? ABNORMAL.map(o => titleCase(turnOutcomeLabel(o))) : [])], ['Completed', 'Worked for', '✻', 'done']) }, { width, height: 20 }))

it('omits outcome-unknown noise and does not claim success for historical turns with no outcome', () =>
  withScreen(<MessageLine msg={{ role: 'assistant', text: 'Old reply' }} rail="end" t={codeTheme} />, async ({ screen }) => {
    expectFrame(screen, [], ['outcome unknown', 'Completed', 'Worked for', 'done'])
  }, { width: 80, height: 8 }))
