// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { INITIAL_VOICE_STATE, createVoiceStateStore, recoveryFor, voiceReducer, voiceStatusView, type VoiceEvent, type VoiceUiState } from '../../client/voiceState.js'

const run = (events: readonly VoiceEvent[], from: VoiceUiState = INITIAL_VOICE_STATE): VoiceUiState => events.reduce(voiceReducer, from)
const orbOf = (state: VoiceUiState) => {
  const { view } = voiceStatusView(state)
  if (view.kind !== 'orb') throw new Error(`expected an orb, got a ${view.kind} (${view.label})`)
  return { state: view.state, label: view.label, live: view.live }
}

describe('voice orb states (plan table)', () => {
  it('idle breathes without motion', () => { expect(orbOf(INITIAL_VOICE_STATE)).toEqual({ state: 'breathing', label: 'Idle', live: false }) })
  it('opening the microphone reads as connecting, not listening', () => { expect(orbOf(run([{ type: 'connecting' }]))).toMatchObject({ state: 'connecting', label: 'Connecting' }) })
  it('listening shows the measured input level, only while listening', () => {
    const listening = run([{ type: 'connecting' }, { type: 'listening' }, { type: 'level', level: 0.4 }])
    expect(orbOf(listening)).toMatchObject({ state: 'listening', label: 'Listening' })
    expect([voiceStatusView(listening).level, run([{ type: 'level', level: 0.9 }]).level, run([{ type: 'listening' }, { type: 'level', level: 7 }]).level, run([{ type: 'listening' }, { type: 'level', level: Number.NaN }]).level, voiceStatusView(run([{ type: 'listening' }, { type: 'level', level: 0.5 }, { type: 'transcribing' }])).level]).toEqual([0.4, 0, 1, 0, 0])
  })
  it('transcribing is working with a label', () => { expect(orbOf(run([{ type: 'listening' }, { type: 'transcribing' }]))).toMatchObject({ state: 'working', label: 'Transcribing' }) })
  it('thinking reports the real number of agents working, and never invents one', () => {
    const thinking = run([{ type: 'submitted' }])
    expect(orbOf(thinking)).toMatchObject({ label: 'Thinking', state: 'solving' })
    expect([orbOf(run([{ type: 'agents', count: 1 }], thinking)).label, orbOf(run([{ type: 'agents', count: 3 }], thinking)).label, run([{ type: 'agents', count: -2 }]).agentsWorking]).toEqual(['1 agent working', '3 agents working', 0])
  })
  it('buffering says "Preparing audio" and can be interrupted', () => {
    const b = run([{ type: 'audio_start', responseId: 'r1', generation: 1 }])
    expect(orbOf(b)).toMatchObject({ state: 'working', label: 'Preparing audio' }); expect(voiceStatusView(b).interruptible).toBe(true)
  })
  it('speaking lasts until playback ends, not until the Hub finishes sending', () => {
    let s = run([{ type: 'audio_start', responseId: 'r1', generation: 1 }, { type: 'playback_started', responseId: 'r1', generation: 1 }])
    expect(orbOf(s)).toMatchObject({ state: 'composing', label: 'Speaking' }); expect(voiceStatusView(s).interruptible).toBe(true)
    s = run([{ type: 'audio_end', responseId: 'r1', generation: 1, interrupted: false }], s); expect([s.phase, s.streamEnded]).toEqual(['speaking', true])
    s = run([{ type: 'playback_ended', responseId: 'r1', generation: 1 }], s); expect([s.phase, s.responseId, voiceStatusView(s).interruptible]).toEqual(['idle', undefined, false])
  })
  it('interrupted and failed are explicit marks with a recovery', () => {
    expect(voiceStatusView(run([{ type: 'audio_start', responseId: 'r1', generation: 1 }, { type: 'interrupt' }])).view).toMatchObject({ kind: 'mark', label: 'Interrupted', detail: 'Playback stopped. Agents keep working.' })
    const failed = voiceStatusView(run([{ type: 'failed', code: 'VOICE_BUDGET', message: 'limit reached' }]))
    expect(failed.view).toMatchObject({ kind: 'mark', mark: 'failed', label: 'Voice failed', detail: 'limit reached', tone: 'problem' })
    expect(failed.recovery).toBe(recoveryFor('VOICE_BUDGET')); expect(recoveryFor('VOICE_DENIED')).toContain('microphone'); expect(recoveryFor('SOMETHING_ELSE')).toContain('Try again')
  })
})

describe('voice reducer transitions', () => {
  it('shows the editable transcript caption, and an empty recognition says nothing was heard', () => {
    const partial = run([{ type: 'transcribing' }, { type: 'transcript', text: 'run the', final: false }])
    expect([partial.caption, partial.phase]).toEqual(['run the', 'transcribing'])
    expect(run([{ type: 'transcript', text: 'run the tests', final: true }], partial)).toMatchObject({ phase: 'idle', caption: undefined, notice: undefined })
    const empty = run([{ type: 'transcribing' }, { type: 'transcript', text: '  ', final: true }])
    expect(empty).toMatchObject({ phase: 'idle', notice: 'Nothing was heard.' }); expect(orbOf(empty).label).toBe('Nothing was heard.')
  })
  it('a spoken reply moves to buffering, a text-only reply releases thinking', () => {
    expect([run([{ type: 'submitted' }, { type: 'reply', spoken: true }]).phase, run([{ type: 'submitted' }, { type: 'reply', spoken: false }]).phase, run([{ type: 'reply', spoken: false }]).phase]).toEqual(['buffering', 'idle', 'idle'])
  })
  it('server state follows thinking and idle only where it is safe to', () => {
    const speaking = run([{ type: 'audio_start', responseId: 'r', generation: 1 }, { type: 'playback_started', responseId: 'r', generation: 1 }])
    expect([run([{ type: 'server_state', state: 'thinking' }]).phase, run([{ type: 'submitted' }, { type: 'server_state', state: 'idle' }]).phase, run([{ type: 'server_state', state: 'idle' }], speaking).phase]).toEqual(['thinking', 'idle', 'speaking'])
  })
  it('rejects stale playback events: wrong response, wrong generation, or after an interrupt', () => {
    const playing = run([{ type: 'audio_start', responseId: 'r2', generation: 5 }, { type: 'playback_started', responseId: 'r2', generation: 5 }])
    for (const ev of [{ type: 'playback_ended', responseId: 'r1', generation: 5 }, { type: 'playback_ended', responseId: 'r2', generation: 4 }, { type: 'audio_end', responseId: 'r1', generation: 5, interrupted: true }, { type: 'audio_start', responseId: 'r0', generation: 4 }] as const) {
      expect(run([ev], playing)).toBe(playing)
    }
    const interrupted = run([{ type: 'interrupt' }], playing); expect(interrupted.phase).toBe('interrupted')
    expect(run([{ type: 'playback_started', responseId: 'r2', generation: 5 }], interrupted)).toBe(interrupted)
    expect(run([{ type: 'playback_ended', responseId: 'r2', generation: 5 }], interrupted)).toBe(interrupted)
  })
  it('audio_end before the first sound keeps the orb until playback reports started/ended or empty', () => {
    const s = run([{ type: 'audio_start', responseId: 'r', generation: 1 }, { type: 'audio_end', responseId: 'r', generation: 1, interrupted: false }])
    expect(s).toMatchObject({ phase: 'buffering', streamEnded: true, responseId: 'r' })
    const speaking = run([{ type: 'playback_started', responseId: 'r', generation: 1 }], s)
    expect([speaking.phase, run([{ type: 'playback_ended', responseId: 'r', generation: 1 }], speaking).phase, run([{ type: 'playback_empty', responseId: 'r', generation: 1 }], s).phase]).toEqual(['speaking', 'idle', 'idle'])
    expect(run([{ type: 'playback_empty', responseId: 'old', generation: 1 }], s)).toBe(s)
    expect(run([{ type: 'audio_start', responseId: 'r', generation: 1 }, { type: 'audio_end', responseId: 'r', generation: 1, interrupted: true }]).phase).toBe('interrupted')
  })
  it('keeps the agent count across resets', () => {
    expect(run([{ type: 'agents', count: 2 }, { type: 'failed', code: 'VOICE_PROVIDER', message: 'x' }, { type: 'reset' }])).toMatchObject({ phase: 'idle', agentsWorking: 2, failure: undefined })
  })
  it('a live session rests on listening, not idle, and a failure ends it', () => {
    const live = run([{ type: 'live', active: true }]); expect(live).toMatchObject({ live: true, phase: 'connecting' })
    const listening = run([{ type: 'server_state', state: 'listening' }], live); expect(listening.phase).toBe('listening')
    const speaking = run([{ type: 'audio_start', responseId: 'r', generation: 2 }, { type: 'playback_started', responseId: 'r', generation: 2 }], listening)
    expect(run([{ type: 'interrupt' }], speaking).phase).toBe('listening')
    expect(run([{ type: 'audio_end', responseId: 'r', generation: 2, interrupted: false }, { type: 'playback_ended', responseId: 'r', generation: 2 }], speaking).phase).toBe('listening')
    expect(run([{ type: 'server_state', state: 'thinking' }], listening).phase).toBe('thinking')
    expect(run([{ type: 'transcript', text: 'status', final: false, live: true }], listening)).toMatchObject({ phase: 'listening', caption: 'status' })
    expect(run([{ type: 'failed', code: 'VOICE_DISCONNECTED', message: 'dropped' }], listening)).toMatchObject({ phase: 'failed', live: false })
    expect(run([{ type: 'live', active: false }], listening)).toMatchObject({ live: false, phase: 'idle' })
  })
})

describe('voice state store', () => {
  it('notifies subscribers only when the state changed, and unsubscribes', () => {
    const store = createVoiceStateStore(); let calls = 0; const off = store.subscribe(() => { calls += 1 })
    store.dispatch({ type: 'level', level: 0.5 }); expect(calls).toBe(0)
    store.dispatch({ type: 'connecting' }); store.dispatch({ type: 'listening' })
    expect([calls, store.getSnapshot().phase]).toEqual([2, 'listening'])
    off(); store.dispatch({ type: 'transcribing' }); expect(calls).toBe(2)
  })
})
