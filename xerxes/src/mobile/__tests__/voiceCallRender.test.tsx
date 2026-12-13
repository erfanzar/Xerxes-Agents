// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { tierDownloadBytes } from '../../client/voiceModelManifest.js'
import { MobileApp } from '../MobileApp.js'
import { createDebugCapture } from '../voice/call/debugCapture.js'
import type { CallSnapshot } from '../voice/call/engine.js'
import { voiceStateLine } from '../voice/call/presentation.js'
import { liveState, withSupervisorConfig } from './helpers.js'
import { makeServices, plainHtml as plain, render, renderEl } from './renderHelpers.js'
import { voiceServiceFixture } from './voiceCallServiceFakes.js'

const ready = () => withSupervisorConfig(liveState(), { status: 'configured' })
const renderCall = (call: ReturnType<typeof voiceServiceFixture>['service']) => renderEl(<MobileApp services={makeServices(ready(), '/xerxes', { call })} />)

describe('app-level voice scene', () => {
  it('puts the prominent waveform voice button next to Send inside the composer, not in the model toolbar', () => {
    const html = plain(render(ready(), '/xerxes')), composer = html.slice(html.indexOf('<form class="composer"'), html.indexOf('</form>'))
    for (const s of ['aria-label="Start voice mode"', 'class="composer-voice"', '<svg', '>Send</button>']) expect(composer).toContain(s)
    expect(html).not.toContain('>Call</button>'); expect(html).not.toContain('voice-screen')
  })
  it('has a dark full-screen orb scene, accessible controls, settings tiers and first-download notice, not a sheet', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); f.service.open()
    const html = renderCall(f.service)
    for (const s of ['role="dialog" aria-modal="true"', 'class="voice-screen', 'class="voice-orb"', 'aria-label="Voice settings"', `This call downloads ~${Math.round(tierDownloadBytes('standard') / 1_000_000)} MB once`, 'Moonshine Streaming small + Kokoro', `Light · ${Math.round(tierDownloadBytes('light') / 1_000_000)} MB`, '>Mute</span>', '>Chat</span>', 'aria-label="End voice call"', 'aria-label="Live call captions"', 'No Hub voice provider is needed']) expect(html).toContain(s)
    expect(html).not.toContain('sheet-fullscreen'); f.service.dispose()
  })
  it.each([['loading', 'Downloading voice (80 MB of 162 MB)'], ['listening', 'Listening'], ['hearing', 'Listening'], ['transcribing', 'Thinking'], ['thinking', 'Thinking'], ['speaking', 'Speaking']] satisfies readonly [CallSnapshot['phase'], string][])('renders %s with short captions and the appropriate state', async (phase, expected) => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start()
    f.emit({ phase, progress: { loaded: 80_000_000, total: 162_000_000 }, heard: 'What needs my attention?', spokenSentence: phase === 'speaking' ? 'Your build is ready.' : '', inputLevel: 0.2, outputLevel: 0.7 })
    const html = renderCall(f.service)
    expect(html).toContain(`>${expected}</h2>`); expect(html).toContain('What needs my attention?')
    if (phase === 'speaking') { expect(html).toContain('Your build is ready.'); expect(html).toContain('aria-label="Interrupt XERXES"'); expect(html).toContain('--voice-level:0.7') }
    f.service.dispose()
  })
  it('minimizes to a pill with a return control, survives navigation, returns to the orb and only End hangs up', async () => {
    const f = voiceServiceFixture(); await f.service.loadStatus(); await f.service.start()
    const services = makeServices(ready(), '/xerxes', { call: f.service }); f.service.minimize()
    let html = renderEl(<MobileApp services={services} />)
    expect(html).not.toContain('class="voice-screen')
    for (const s of ['aria-label="Voice call in progress"', 'aria-label="Return to voice mode — Listening"', 'voice-live-dot', 'aria-label="Message to XERXES"', '>Send</button>']) expect(html).toContain(s)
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
    expect(html).toContain('Audio is never uploaded'); expect(html).not.toContain('aria-label="Last utterance capture"'); expect(html).not.toContain('>Save WAV</button>'); f.service.dispose()
  })
  it('renders the enabled capture transcript, precise duration/levels, VAD offsets and local Play/Save controls, then removes it when disabled', async () => {
    const f = voiceServiceFixture(); f.service.setDebugCaptureEnabled(true); await f.service.loadStatus(); await f.service.start()
    f.emit({ debugCapture: { ...createDebugCapture(new Float32Array(16000).fill(0.25), { startSample: 3200, endSample: 12000, preRollSamples: 3200 }), transcript: 'Check <this> sentence.' } })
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
