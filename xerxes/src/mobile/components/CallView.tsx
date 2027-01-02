// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useRef, useSyncExternalStore, type ReactElement } from 'react'

import { VoiceOrb } from '../../client/VoiceOrb.js'
import { tierDownloadBytes } from '../../client/voiceModelManifest.js'
import { useCallService, useHubState, useServices } from '../context.js'
import { shortVoiceCaption, voiceMegabytes, voiceOrbInput, voiceStateLine } from '../voice/call/presentation.js'
import { isCallActive } from '../voice/call/service.js'
import { Glyph } from './Glyph.js'
import { SelectField, useFocusTrap } from './Sheet.js'

const CALL_FOCUSABLE = 'button:not([disabled]), summary, select:not([disabled]), input:not([disabled]), [tabindex="0"]'

export function CallView(): ReactElement {
  const call = useCallService()
  const state = useSyncExternalStore(call.subscribe, call.getSnapshot, call.getSnapshot)
  const hub = useHubState(), { router } = useServices()
  const panel = useRef<HTMLElement>(null)
  const current = state.call, active = isCallActive(current), speaking = current.phase === 'speaking'
  const ready = state.connected && hub.supervisor.phase === 'ready' && hub.supervisorConfig.status !== 'unconfigured'
  const needsModel = state.connected && hub.supervisorConfig.status === 'unconfigured'
  const chooseModel = (): void => { call.minimize(); router.navigate({ name: 'model' }) }
  // The orb says what a running call is doing. A download or a lost connection needs words.
  const wordless = !active || (current.phase !== 'loading' && state.connected)
  // Every screen shows a running call, so leaving this view returns to wherever the person was.
  const minimize = (): void => call.minimize()
  const totalBytes = state.phoneCache?.totalBytes ?? tierDownloadBytes(state.tier)
  const missingBytes = Math.max(0, totalBytes - Math.max(0, state.phoneCache?.cachedBytes ?? 0))
  const onKey = useFocusTrap(panel, minimize, CALL_FOCUSABLE, el => !el.closest('details:not([open])') || el.tagName === 'SUMMARY')

  return (
    <section ref={panel} className="voice-screen" role="dialog" aria-modal="true" aria-labelledby="voice-title" tabIndex={-1} onKeyDown={onKey}>
      {active ? <h1 className="visually-hidden" id="voice-title">Xerxes voice</h1> : <header className="voice-head">
        <h1 id="voice-title">Xerxes <span>voice</span></h1>
        <details className="voice-settings">
          <summary aria-label="Voice settings" title="Voice settings"><Glyph name="tune" /></summary>
          <div className="voice-settings-panel">
            <SelectField label="Voice quality / download size" value={state.tier} onChange={v => call.setTier(v === 'light' ? 'light' : 'standard')}>
              <option value="standard">Standard · {voiceMegabytes(state.models?.standard.bytes ?? tierDownloadBytes('standard'))} · Natural voice (Kokoro)</option>
              <option value="light">Light · {voiceMegabytes(state.models?.light.bytes ?? tierDownloadBytes('light'))} · This phone’s own voice</option>
            </SelectField>
            <p>What you say is sent to your Mac and turned into text there. The Hub doesn’t save the recording. Replies are spoken on this phone, in English.</p>
            <p>Light needs an installed local English voice. Change tiers before starting a call.</p>
            {state.models ? <p>{state.models[state.tier].ready ? 'Models are cached on the Hub; this phone may still need to download them.' : 'The Hub will fetch and verify models on the first call.'}</p> : null}
            <label className="voice-debug-toggle"><input type="checkbox" checked={state.debugCaptureEnabled} onChange={e => call.setDebugCaptureEnabled(e.target.checked)} /><span>Keep last utterance for debugging</span></label>
            <p>Off by default. Keeps only the last 30 seconds or less in memory on this phone. End or turning this off clears it. Only this setting is remembered.</p>
            {state.debugCaptureEnabled ? <p>Minimize the call and open the Xerxes chat to review the last utterance.</p> : null}
          </div>
        </details>
      </header>}
      <div className="voice-stage">
        <button type="button" className="voice-orb" disabled={!active} aria-label={speaking ? 'Interrupt Xerxes' : active ? 'Minimize and keep voice running' : 'Voice activity'} onClick={speaking ? () => call.interrupt() : minimize}>
          <VoiceOrb {...voiceOrbInput(state)} />
        </button>
      </div>
      <h2 className={wordless ? 'visually-hidden' : 'voice-state'} role="status" aria-live="polite">{voiceStateLine(state)}</h2>
      <div className="visually-hidden" aria-label="Live call captions" aria-live="polite" aria-atomic="true">
        {current.heard ? <p>You: {shortVoiceCaption(current.heard)}</p> : null}
        {current.spokenSentence ? <p>Xerxes: {shortVoiceCaption(current.spokenSentence)}</p> : null}
      </div>
      {current.notice ? <p role="status" className="voice-notice">{current.notice}</p> : null}
      {state.error || current.error ? <p role="alert" className="voice-error">{state.error ?? current.error}</p> : null}
      {!active ? (
        <div className="voice-start">
          {current.endReason ? <p role="alert" className="voice-error">{current.endReason}</p> : null}
          {!ready || !state.models ? null : state.phoneCache !== undefined && missingBytes === 0
            ? <p className="voice-notice">Voice models are downloaded on this phone. Nothing to download.</p>
            : !state.downloadNoticeSeen || state.phoneCache !== undefined
              ? <p className="voice-notice">This call downloads ~{voiceMegabytes(missingBytes)} once{state.tier === 'standard' ? ` (Light needs ~${voiceMegabytes(tierDownloadBytes('light'))})` : ''}. Kept on this phone after that.</p>
              : null}
          {ready ? null : <p role="status" className="voice-notice">{!state.connected ? 'Waiting for the Hub connection…' : !needsModel ? 'Getting Xerxes ready…' : hub.supervisorConfig.canEdit ? 'Xerxes needs a model before it can talk with you.' : 'Xerxes needs a model first. The Hub owner chooses it under You, then Model.'}</p>}
          {needsModel && hub.supervisorConfig.canEdit
            ? <button type="button" className="voice-start-button" onClick={chooseModel}>Choose a model</button>
            : <button type="button" className="voice-start-button" disabled={!ready || !state.models || state.checking} onClick={() => { void call.start() }}>{current.endReason || current.phase === 'error' ? 'Restart voice' : 'Start voice'}</button>}
          {state.error ? <button type="button" className="voice-retry" onClick={() => { void call.loadStatus() }}>Try again</button> : null}
        </div>
      ) : null}
      <footer className="voice-controls" aria-label="Voice controls">
        {active ? <button type="button" className="voice-control" aria-label="Minimize voice" onClick={minimize}><Glyph name="down" size={26} /></button> : null}
        {active ? <button type="button" disabled={current.phase === 'loading'} aria-label="Mute" aria-pressed={current.muted} className={current.muted ? 'voice-control is-muted' : 'voice-control'} onClick={() => call.mute()}>
          <svg aria-hidden="true" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
            <path d="M5 10a7 7 0 0 0 14 0M12 17v4m-3 0h6" />
            {current.muted ? <path d="M3 3l18 18M9 5a3 3 0 0 1 6 0v5m-6-1v1a3 3 0 0 0 4 3" /> : <rect x="9" y="2" width="6" height="12" rx="3" />}
          </svg>
        </button> : null}
        {active ? <button type="button" className="voice-control voice-end" aria-label="End voice call" onClick={() => call.end()}>
          <svg aria-hidden="true" viewBox="0 0 24 24" width="26" height="26" fill="currentColor"><path d="M2 16q-2-2 0-5c5-6 15-6 20 0q2 3 0 5l-4-1q-1 0-1-2v-2q-5-2-10 0v2q0 2-1 2z" /></svg>
        </button> : <button type="button" className="voice-control" aria-label="Close voice" onClick={() => call.end()}><Glyph name="close" size={26} /></button>}
      </footer>
    </section>
  )
}
