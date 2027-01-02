// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

import { tierDownloadBytes } from '../../client/voiceModelManifest.js'
import { MobileApp } from '../MobileApp.js'
import { createDebugCapture } from '../voice/call/debugCapture.js'
import type { CallSnapshot } from '../voice/call/engine.js'
import { voiceOrbInput, voiceStateLine } from '../voice/call/presentation.js'
import { liveState, withSupervisorConfig } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'
import { voiceServiceFixture } from './voiceCallServiceFakes.js'

const ready = () => withSupervisorConfig(liveState(), { status: 'configured' })
const renderCall = (call: ReturnType<typeof voiceServiceFixture>['service']) => renderEl(<MobileApp services={makeServices(ready(), '/xerxes', { call })} />)

describe('app-level voice scene', () => {
  it('uses the live microphone only while listening and output only during playback', () => {
    const f = voiceServiceFixture(), base = f.service.getSnapshot()
    const input = (phase: CallSnapshot['phase'], muted = false, spokenSentence = 'Hello') => voiceOrbInput({
      ...base, connected: true, call: { ...base.call, phase, muted, spokenSentence, inputLevel: 0.3, outputLevel: 0.8 },
    })
    for (const phase of ['listening', 'hearing'] as const) {
      expect(input(phase)).toEqual({ state: 'hearing', level: 0.3 })
      expect(input(phase, true)).toEqual({ state: 'idle', level: 0 })
    }
    expect(input('speaking', true)).toEqual({ state: 'speaking', level: 0.8 })
    expect(input('speaking', false, '')).toEqual({ state: 'working', level: 0 })
    for (const phase of ['thinking', 'transcribing', 'loading'] as const) expect(input(phase)).toEqual({ state: 'working', level: 0 })
    expect(input('idle')).toEqual({ state: 'idle', level: 0 })
    expect(input('error')).toEqual({ state: 'error', level: 0 })
    f.service.dispose()
  })
  it('bounds the canvas by the safe stage in either orientation, without the old CSS animation', () => {
    const css = readFileSync(new URL('../mobile.css', import.meta.url), 'utf8')
    expect(css).toMatch(/\.voice-stage\s*\{[^}]*container-type: size/u)
    expect(css).toMatch(/\.voice-orb\s*\{[^}]*min\(100cqw, 100cqh,/u)
    for (const edge of ['top', 'right', 'bottom', 'left']) expect(css.match(/\.voice-screen\s*\{[^}]+/u)?.[0]).toContain(`var(--safe-${edge})`)
    expect(css).not.toMatch(/voice-float|voice-orb-(core|aura|shine)/u)
  })
  it('says what is missing and offers the model page when Xerxes cannot talk yet', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); f.service.open()
    const html = renderEl(<MobileApp services={makeServices(withSupervisorConfig(liveState(), { status: 'unconfigured', canEdit: true }), '/', { call: f.service })} />)
    expect(html).toContain('Xerxes needs a model before it can talk with you.'); expect(html).toContain('>Choose a model</button>'); expect(html).not.toContain('Start voice</button>')
    f.service.dispose()
  })
  it('keeps errors readable during a call', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start()
    f.emit({ phase: 'listening', error: 'The reply was not spoken.' })
    expect(renderCall(f.service)).toContain('<p role="alert" class="voice-error">The reply was not spoken.</p>'); f.service.dispose()
  })
  it('puts the voice button where Send appears once there is text', () => {
    const html = plain(render(ready(), '/xerxes')), composer = html.slice(html.indexOf('<form class="composer"'), html.indexOf('</form>'))
    for (const s of ['aria-label="Talk to Xerxes"', 'class="composer-voice"']) expect(composer).toContain(s)
    expect(composer).not.toContain('>Send<')
    expect(html).not.toContain('>Call</button>'); expect(html).not.toContain('voice-screen')
  })
  it('has a dark full-screen orb scene, accessible controls, settings tiers and first-download notice, not a sheet', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); f.service.open()
    const html = renderCall(f.service)
    for (const s of ['role="dialog" aria-modal="true"', 'class="voice-screen', 'data-voice-orb="idle"', 'aria-label="Voice settings"', `This call downloads ~${Math.round(tierDownloadBytes('standard') / 1_000_000)} MB once`, 'Natural voice (Kokoro)', `Light · ${Math.round(tierDownloadBytes('light') / 1_000_000)} MB`, 'Start voice</button>', 'aria-label="Close voice"', 'aria-label="Live call captions"', 'What you say is sent to your Mac and turned into text there.']) expect(html).toContain(s)
    expect(html).not.toContain('Moonshine')
    expect(html).not.toContain('sheet-fullscreen'); f.service.dispose()
  })
  it.each([['loading', 'Downloading voice (80 MB of 162 MB)'], ['listening', 'Listening'], ['hearing', 'Listening'], ['transcribing', 'Thinking'], ['thinking', 'Thinking'], ['speaking', 'Speaking']] satisfies readonly [CallSnapshot['phase'], string][])('renders %s with short captions and the appropriate state', async (phase, expected) => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start()
    f.emit({ phase, progress: { loaded: 80_000_000, total: 162_000_000 }, heard: 'What needs my attention?', spokenSentence: phase === 'speaking' ? 'Your build is ready.' : '', inputLevel: 0.2, outputLevel: 0.7 })
    const html = renderCall(f.service)
    expect(html).toContain(`>${expected}</h2>`); expect(html).toContain('What needs my attention?')
    const scene = html.slice(html.indexOf('class="voice-screen'), html.indexOf('</section>', html.indexOf('class="voice-screen')))
    const orb = phase === 'speaking' ? 'speaking' : phase === 'listening' || phase === 'hearing' ? 'hearing' : 'working'
    expect(scene).toContain(`<canvas aria-hidden="true" data-voice-orb="${orb}"`)
    expect(scene).toContain(`class="${phase === 'loading' ? 'voice-state' : 'visually-hidden'}" role="status" aria-live="polite"`)
    expect(scene).toContain('class="visually-hidden" aria-label="Live call captions" aria-live="polite"')
    expect(scene.match(/<button /gu)).toHaveLength(4) // Orb (tap to interrupt), minimize, mute and end.
    for (const label of ['Minimize voice', 'Mute', 'End voice call']) expect(scene).toContain(`aria-label="${label}"`)
    expect(scene).not.toMatch(/voice-settings|voice-footer-note|>Chat<|voice-start|voice-orb-core/u)
    if (phase === 'speaking') { expect(scene).toContain('Your build is ready.'); expect(scene).toContain('aria-label="Interrupt Xerxes"') }
    f.service.dispose()
  })
  it('shows idle on mute and the error orb with a restart action after failure', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start()
    f.service.mute()
    const muted = renderCall(f.service)
    expect(muted).toContain('data-voice-orb="idle"')
    expect(muted).toContain('aria-label="Mute" aria-pressed="true"')
    f.emit({ phase: 'error', error: 'Microphone unavailable' })
    const error = renderCall(f.service)
    expect(error).toContain('data-voice-orb="error"')
    expect(error).toContain('Microphone unavailable')
    expect(error).toContain('Restart voice</button>')
    f.service.dispose()
  })
  it('minimizes to a pill with a return control, survives navigation, returns to the orb and only End hangs up', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start()
    const services = makeServices(ready(), '/xerxes', { call: f.service }); f.service.minimize()
    let html = renderEl(<MobileApp services={services} />)
    expect(html).not.toContain('class="voice-screen')
    for (const s of ['aria-label="Voice call in progress"', 'aria-label="Return to voice mode — Listening"', 'class="pill-orb"', 'aria-label="Message to Xerxes"']) expect(html).toContain(s)
    expect(f.engine.hangup).not.toHaveBeenCalled()
    services.router.navigate({ name: 'usage' }); renderEl(<MobileApp services={services} />); expect(f.engine.hangup).not.toHaveBeenCalled()
    services.router.navigate({ name: 'xerxes' }); f.service.open(); html = renderEl(<MobileApp services={services} />)
    expect(html).toContain('class="voice-screen'); expect(html).not.toContain('aria-label="Voice call in progress"')
    expect(f.engine.start).toHaveBeenCalledOnce(); expect(f.engine.hangup).not.toHaveBeenCalled()
    f.service.end(); html = renderEl(<MobileApp services={services} />)
    expect(html).not.toContain('class="voice-screen'); expect(html).not.toContain('aria-label="Voice call in progress"'); expect(f.engine.hangup).toHaveBeenCalledOnce(); f.service.dispose()
  })
  it('renders the debug capture preference off by default, with local-only retention text and no capture panel', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); f.service.open(); const html = renderCall(f.service)
    expect(html).toContain('Keep last utterance for debugging'); expect(html.match(/<input[^>]*type="checkbox"[^>]*>/u)?.[0]).not.toContain('checked')
    expect(html).toContain('End or turning this off clears it'); expect(html).not.toContain('never uploaded'); expect(html).not.toContain('aria-label="Last utterance capture"'); expect(html).not.toContain('>Save WAV</button>'); f.service.dispose()
  })
  it('renders the enabled capture transcript, precise duration/levels, VAD offsets and local Play/Save controls, then removes it when disabled', async () => {
    const f = voiceServiceFixture(); f.service.setDebugCaptureEnabled(true); await f.service.loadStatus(); await f.service.start()
    f.emit({ debugCapture: { ...createDebugCapture(new Float32Array(16000).fill(0.25), { startSample: 3200, endSample: 12000, preRollSamples: 3200 }), transcript: 'Check <this> sentence.' } })
    expect(renderCall(f.service)).not.toContain('aria-label="Last utterance capture"')
    f.service.minimize()
    const services = makeServices(ready(), '/xerxes', { call: f.service }); let html = renderEl(<MobileApp services={services} />)
    expect(html.match(/<input[^>]*type="checkbox"[^>]*>/u)?.[0]).toContain('checked')
    for (const s of ['aria-label="Last utterance capture"', 'Check &lt;this&gt; sentence.', '1.000 s · 16 kHz mono · 16,000 samples', 'Peak 0.2500 · RMS 0.2500', 'VAD start 0.200 s · end 0.750 s · pre-roll 0.200 s', '>Play</button>', '>Save WAV</button>']) expect(html).toContain(s)
    f.service.setDebugCaptureEnabled(false); html = renderEl(<MobileApp services={services} />)
    expect(html).not.toContain('aria-label="Last utterance capture"'); expect(f.service.getSnapshot().call.debugCapture).toBeUndefined(); expect(f.engine.hangup).not.toHaveBeenCalled(); f.service.dispose()
  })
  it('renders Connecting without ending or disposing the call', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start(); f.service.setConnected(false)
    expect(voiceStateLine(f.service.getSnapshot())).toBe('Connecting'); expect(renderCall(f.service)).toContain('>Connecting</h2>'); expect(f.engine.hangup).not.toHaveBeenCalled(); f.service.dispose()
  })
})
