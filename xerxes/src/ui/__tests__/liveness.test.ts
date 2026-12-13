// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, describe, expect, it } from 'vitest'

import { $turnLive, beginTurnPulse, endTurnPulse, getTurnPulse, patchTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { BRAILLE_SPINNER_FRAMES, brailleSpinnerFrame, describeLiveness, LIVENESS_PULSE_MS, LIVENESS_STALL_MS, LIVENESS_TOKENS_AFTER_MS, LIVENESS_VERB_MS, livenessGlyph, livenessLabel, livenessTokens, livenessVerb, pulsingAccentColor, shimmerPalette, shimmerPingPongCenter, shimmerSpinnerColor, shimmerTextRuns, shimmerWaveColor, SPINNER_FRAMES, spinnerFrame } from '../lib/liveness.js'
import { DEFAULT_BRANDING, Skin } from '../lib/skinEngine.js'

const at = (startedAt: number, now: number, extra: Partial<{ lastDeltaAt: number; toolCount: number }> = {}) =>
  describeLiveness({ lastDeltaAt: extra.lastDeltaAt ?? 0, now, startedAt, toolCount: extra.toolCount ?? 0 })

describe('liveness phases', () => {
  it('reports streaming while deltas keep arriving', () => { expect(at(1_000, 9_000, { lastDeltaAt: 8_500 })).toMatchObject({ phase: 'streaming', elapsedMs: 8_000, stallMs: 500 }) })
  it('reports a running tool even when the text stream has been quiet for minutes', () => { expect(at(1_000, 300_000, { lastDeltaAt: 2_000, toolCount: 1 })).toMatchObject({ phase: 'tool', stallMs: 298_000 }) })
  it('falls to stalled once nothing runs and no delta lands for the stall window', () => {
    expect(at(1_000, 5_000 + LIVENESS_STALL_MS - 1, { lastDeltaAt: 5_000 }).phase).toBe('streaming')
    expect(at(1_000, 5_000 + LIVENESS_STALL_MS, { lastDeltaAt: 5_000 }).phase).toBe('stalled')
  })
  it('measures the first-token wait from the turn start, so a slow open still stalls', () => { expect(at(1_000, 1_000 + LIVENESS_STALL_MS)).toMatchObject({ stallMs: LIVENESS_STALL_MS, phase: 'stalled' }) })
  it('stays at zero before a turn has started', () => { expect(at(0, 50_000)).toMatchObject({ elapsedMs: 0, phase: 'streaming', stallMs: 0 }) })
})

describe('liveness intensity', () => {
  it('breathes up and back down across one pulse period', () => {
    expect(at(1, 1, { lastDeltaAt: 1 }).intensity).toBeCloseTo(0)
    expect(at(1, 1 + LIVENESS_PULSE_MS / 2, { lastDeltaAt: 1 }).intensity).toBeCloseTo(1)
    expect(at(1, 1 + LIVENESS_PULSE_MS, { lastDeltaAt: 1 }).intensity).toBeCloseTo(0)
  })
  it('ramps on the clock, so a dropped frame resumes where time went, not where the frames stopped', () => {
    const late = 1 + LIVENESS_PULSE_MS * 8.25
    expect(at(1, late, { lastDeltaAt: late }).intensity).toBeCloseTo(at(1, 1 + LIVENESS_PULSE_MS / 4, { lastDeltaAt: 1 }).intensity)
  })
  it('damps a stalled turn to a faint heartbeat instead of a full beat', () => {
    const s = at(1, 1 + LIVENESS_PULSE_MS / 2 + LIVENESS_PULSE_MS * 10)
    expect(s.phase).toBe('stalled'); expect(s.intensity).toBeGreaterThan(0); expect(s.intensity).toBeLessThan(0.5)
  })
})

describe('liveness glyph and verb', () => {
  it('walks the spinner frames with intensity, cycles Braille shimmer frames, and freezes when stalled', () => {
    expect(SPINNER_FRAMES).toEqual(['·', '✢', '✳', '✶', '✻', '✽']); expect(BRAILLE_SPINNER_FRAMES).toEqual(['⣿', '⣷', '⣯', '⣟', '⡿', '⢿', '⣻', '⣽'])
    expect(livenessGlyph('streaming', 0)).toBe('·'); expect(livenessGlyph('streaming', 1)).toBe('✽'); expect(livenessGlyph('tool', 0.5)).toBe('✶'); expect(livenessGlyph('stalled', 1)).toBe('◌')
    expect(spinnerFrame(0)).toBe('·'); expect(spinnerFrame(120)).toBe('✢'); expect(spinnerFrame(480)).toBe('✻'); expect(spinnerFrame(720)).toBe('·')
    expect(brailleSpinnerFrame(0)).toBe('⣿'); expect(brailleSpinnerFrame(100)).toBe('⣷'); expect(brailleSpinnerFrame(800)).toBe('⣿')
  })
  it('rotates verbs on the clock and wraps around the list', () => {
    const v = ['inscribing', 'consulting', 'surveying']
    expect(livenessVerb(v, 0)).toBe('inscribing'); expect(livenessVerb(v, LIVENESS_VERB_MS)).toBe('consulting'); expect(livenessVerb(v, LIVENESS_VERB_MS * 3)).toBe('inscribing')
  })
  it('never renders an empty verb when a skin ships a blank list', () => { expect(livenessVerb([], 0)).toBe('working'); expect(livenessVerb(['  ', ''], 12_345)).toBe('working') })
  it('sources its verbs from the skin branding rather than a hard-coded list', () => {
    const skin = new Skin({ name: 'test', branding: { spinner_verbs: 'charging, striking' } })
    expect(skin.spinnerVerbs()).toEqual(['charging', 'striking']); expect(livenessVerb(skin.spinnerVerbs(), LIVENESS_VERB_MS)).toBe('striking')
    expect(new Skin({ name: 'default' }).spinnerVerbs()).toEqual(DEFAULT_BRANDING.spinner_verbs!.split(','))
  })
})

describe('liveness label', () => {
  const verbs = ['inscribing'], base = 1_000
  it('shows the verb and an elapsed clock', () => { expect(livenessLabel(at(base, base + 72_000, { lastDeltaAt: base + 71_900 }), { tokens: 0, verbs: ['gilding'] })).toBe('gilding… 01:12') })
  it('keeps short turns quiet by withholding token counts', () => {
    expect(livenessLabel(at(base, base + LIVENESS_TOKENS_AFTER_MS - 1, { lastDeltaAt: base + LIVENESS_TOKENS_AFTER_MS - 1 }), { tokens: 4_200, verbs })).not.toContain('tokens')
    expect(livenessLabel(at(base, base + LIVENESS_TOKENS_AFTER_MS, { lastDeltaAt: base + LIVENESS_TOKENS_AFTER_MS }), { tokens: 4_200, verbs })).toContain('4.2K tokens')
  })
  it('tells the user Esc interrupts once the turn looks wedged', () => {
    expect(livenessLabel(at(base, base + LIVENESS_STALL_MS), { tokens: 0, verbs })).toContain('Esc to interrupt')
    expect(livenessLabel(at(base, base + LIVENESS_STALL_MS - 1, { lastDeltaAt: base + LIVENESS_STALL_MS - 1 }), { tokens: 0, verbs })).not.toContain('Esc')
  })
  it('counts reasoning, tool, and streamed text towards the turn token volume', () => { expect(livenessTokens({ reasoningTokens: 10, streaming: '12345678', toolTokens: 5 })).toBe(17) })
})

describe('turn pulse stamping', () => {
  afterEach(() => { resetTurnState(); resetUiState() })
  it('stamps a delta whenever streamed or reasoning text grows', () => {
    beginTurnPulse(1_000); expect(getTurnPulse().lastDeltaAt).toBe(0)
    patchTurnState({ streaming: 'hel' }); const afterStream = getTurnPulse().lastDeltaAt; expect(afterStream).toBeGreaterThan(0)
    patchTurnState({ reasoning: 'because' }); expect(getTurnPulse().lastDeltaAt).toBeGreaterThanOrEqual(afterStream)
  })
  it('does not treat the end-of-turn blanking of the stream as a delta', () => {
    beginTurnPulse(1_000); patchTurnState({ streaming: 'hello' }); const stamped = getTurnPulse().lastDeltaAt
    patchTurnState({ streaming: '' }); expect(getTurnPulse().lastDeltaAt).toBe(stamped)
  })
  it('keeps the original start when a turn already in flight re-opens the window', () => {
    beginTurnPulse(1_000); beginTurnPulse(9_000); expect(getTurnPulse().startedAt).toBe(1_000)
    endTurnPulse(); expect(beginTurnPulse(9_000).startedAt).toBe(9_000)
  })
  it('clears the pulse when the turn store resets', () => { beginTurnPulse(1_000); resetTurnState(); expect(getTurnPulse()).toMatchObject({ lastDeltaAt: 0, startedAt: 0 }) })
  it('bumps the epoch for every new liveness window, even within one millisecond', () => {
    beginTurnPulse(1_000); const first = getTurnPulse().epoch; endTurnPulse(); beginTurnPulse(1_000)
    expect(getTurnPulse()).toMatchObject({ startedAt: 1_000, epoch: first + 1 })
  })
})

describe('coarse liveness gate', () => {
  afterEach(() => { resetTurnState(); resetUiState() })
  it('is live while the turn is busy or a tool is still running', () => {
    expect($turnLive.get()).toBe(false); patchUiState({ busy: true }); expect($turnLive.get()).toBe(true)
    patchUiState({ busy: false }); patchTurnState({ tools: [{ id: 't1', name: 'Read', context: '' }] }); expect($turnLive.get()).toBe(true)
  })
  it('opens and closes the pulse window itself, so a remounted indicator cannot leak a stale start', () => {
    expect(getTurnPulse().startedAt).toBe(0); patchUiState({ busy: true }); expect(getTurnPulse().startedAt).toBeGreaterThan(0)
    patchTurnState({ streaming: 'partial' }); patchUiState({ busy: false }); expect(getTurnPulse()).toMatchObject({ lastDeltaAt: 0, startedAt: 0 })
  })
  it('does not re-notify subscribers on every delta', () => {
    let n = 0; const unlisten = $turnLive.listen(() => n++)
    patchUiState({ busy: true }); for (let i = 0; i < 20; i += 1) patchTurnState({ streaming: 'x'.repeat(i + 1) })
    expect(n).toBe(1); unlisten()
  })
})

describe('pulsingAccentColor', () => {
  it('sweeps cyan → purple → cyan over one period', () => {
    expect(pulsingAccentColor(0)).toBe('#22d3ee'); expect(pulsingAccentColor(1_200)).toBe('#a78bfa')
    expect(pulsingAccentColor(2_400)).toBe('#22d3ee'); expect(pulsingAccentColor(2_401)).toBe(pulsingAccentColor(1))
  })
})

describe('ping-pong blue light beam shimmer', () => {
  it('sweeps forward left → right and returns smoothly right → left', () => {
    const length = 16, half = Math.max(10, Math.round(length * 1.15))
    const c0 = shimmerPingPongCenter(length, 0), cQ = shimmerPingPongCenter(length, Math.floor(half / 2))
    const cH = shimmerPingPongCenter(length, half), c3Q = shimmerPingPongCenter(length, half + Math.floor(half / 2))
    expect(c0).toBeCloseTo(0, 5); expect(cQ).toBeGreaterThan(c0); expect(cH).toBeCloseTo(length - 1, 5)
    expect(c3Q).toBeLessThan(cH); expect(c3Q).toBeGreaterThan(0); expect(shimmerPingPongCenter(length, half * 2)).toBeCloseTo(0, 5)
  })
  it('keeps distant characters calm grey while illuminating the beam peak in saturated AGY blue', () => {
    const d = shimmerPalette(false)
    expect(d).toMatchObject({ base: '#6e7681', beam: '#3b82f6', peak: '#6ea8fe' })
    expect(shimmerWaveColor(0, 16, 0, d.base, d.beam, d.peak)).toBe(d.peak); expect(shimmerWaveColor(15, 16, 0, d.base, d.beam, d.peak)).toBe(d.base)
    const mid = 9, center = Math.round(shimmerPingPongCenter(16, mid))
    expect(shimmerWaveColor(center, 16, mid, d.base, d.beam, d.peak)).not.toBe(d.base); expect(shimmerWaveColor(0, 16, mid, d.base, d.beam, d.peak)).toBe(d.base)
  })
  it('coalesces consecutive identical-color runs and preserves full text', () => {
    const d = shimmerPalette(false), text = 'Compacting context…', runs = shimmerTextRuns(text, 0, d.base, d.beam, d.peak)
    expect(runs.map(r => r.text).join('')).toBe(text); expect(runs.length).toBeLessThan(Array.from(text).length)
    expect(runs[0]!.color).toBe(d.peak); expect(runs.at(-1)!.color).toBe(d.base)
  })
  it('tints the unified Braille spinner in AGY blue for dark and deep blue for light themes', () => {
    expect(shimmerSpinnerColor(0, false)).toBe('#3b82f6'); expect(shimmerSpinnerColor(12, false)).toBe('#6ea8fe')
    expect(shimmerSpinnerColor(0, true)).toBe('#1f64b5'); expect(shimmerSpinnerColor(12, true)).toBe('#2563eb')
  })
})
