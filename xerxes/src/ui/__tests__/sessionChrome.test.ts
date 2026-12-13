// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { ctxMeterBar, sessionDisplayTitle, sessionTelemetryLine, statusIdentity, telemetryDuration } from '../domain/statusFormat.js'
import { configuredModelLabel, displayModeLabel, planComposerStatusBar } from '../opentui/appChrome.js'

describe('session chrome', () => {
  it('keeps model and mode as the compact status identity', () => {
    expect(statusIdentity('anthropic/claude-sonnet-4-5', 'plan', 'high', true)).toBe('sonnet 4.5 high fast · plan')
    expect(statusIdentity('', undefined)).toBe('model unset · code')
  })
  it('uses Grok-style title case for mode labels in both prompt and session chrome', () => {
    expect(['code', 'researcher', ''].map(m => displayModeLabel(m))).toEqual(['Code', 'Researcher', 'Code'])
  })
  it('leaves an unnamed session blank rather than inventing a title', () => {
    expect(['tui:400b8d876331', '', null].map(t => sessionDisplayTitle(t))).toEqual(['', '', ''])
  })
  it('still shows and clamps a real title', () => {
    expect(sessionDisplayTitle('Release audit')).toBe('Release audit')
    expect(sessionDisplayTitle('Release audit for the daemon', 12)).toBe('Release aud…')
  })
  it('renders the five-cell context meter bar across the pressure range', () => {
    expect([0, 38, 50, 100, 120].map(p => ctxMeterBar(p))).toEqual(['▱▱▱▱▱', '▰▰▱▱▱', '▰▰▰▱▱', '▰▰▰▰▰', '▰▰▰▰▰'])
  })
  it('keeps the meter honest at the edges', () => {
    expect([undefined, Number.NaN, 4, -10].map(p => ctxMeterBar(p))).toEqual(['▱▱▱▱▱', '▱▱▱▱▱', '▰▱▱▱▱', '▱▱▱▱▱'])
  })
  it('hides only zero telemetry and paints first-step data before turn completion', () => {
    expect(sessionTelemetryLine({ calls: 0, input: 0, output: 0, total: 0 })).toBe('')
    expect(sessionTelemetryLine({ cache_hit_rate: 0.91, calls: 1, input: 10, llm_ms: 2_400, output: 5, tok_per_sec: 37, total: 15, turns: 0 }))
      .toBe('LLM 2s · 37 tok/s · cache 91% · 10 in · 5 out')
  })
  it('renders the desktop-parity cumulative stats line', () => {
    expect(sessionTelemetryLine({
      calls: 64, input: 592_000_000, output: 931_000, total: 592_931_000, turns: 64, llm_steps: 1_200, tool_steps: 906,
      llm_ms: 885 * 60_000 + 11_000, tool_ms: 194 * 60_000 + 25_000, ttft_avg_ms: 8_800, tok_per_sec: 44, cache_hit_rate: 0.98
    })).toBe('64 turns · 2.1k steps · LLM 885m11s · tools 194m25s · TTFT 8.8s · 44 tok/s · cache 98% · 592m in · 931k out')
  })
  it('omits unknown telemetry instead of faking it', () => {
    expect(sessionTelemetryLine({ calls: 1, input: 100, output: 20, total: 120, turns: 1, llm_ms: 45 * 60_000 })).toBe('1 turn · LLM 45m00s · 100 in · 20 out')
  })
  it('keeps the desktop duration format: minutes run past 60', () => {
    expect([885 * 60_000 + 11_000, 14 * 3_600_000 + 45 * 60_000, 9_400, 0].map(d => telemetryDuration(d))).toEqual(['885m11s', '885m00s', '9s', '0s'])
  })
  it('strips duplicate provider prefixes in configuredModelLabel while preserving ACP runtime labels', () => {
    expect([
      'anthropic/claude-sonnet-4.6', 'claude-code/claude-code/opus', 'Claude Code: claude-code/claude-code/opus',
      'Claude Code: Claude Sonnet 4.6', 'Claude Code: Claude Code'
    ].map(m => configuredModelLabel(m))).toEqual(['claude-sonnet-4.6', 'opus', 'Claude Code: opus', 'Claude Code: Claude Sonnet 4.6', 'Claude Code'])
  })
  it('sheds idle mode tag cleanly when mode + model exceeds a narrow status bar budget', () => {
    const plan = planComposerStatusBar({
      width: 36, mode: { label: 'bypass', tone: 'warn' }, model: 'Claude Code: claude-sonnet-4.6',
      reasoning: '', subagentLabel: '', ctxLabel: '', busy: false, busyLeftFull: 'esc to cancel', busyLeftShort: 'esc to cancel'
    })
    expect(plan.showMode).toBe(false); expect(plan.showModel).toBe(true)
  })
})
