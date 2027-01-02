// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useSyncExternalStore, type ReactElement } from 'react'

import { VoiceOrb } from '../../client/VoiceOrb.js'
import { useCallService, useHubState } from '../context.js'
import { voiceOrbInput, voiceStateLine } from '../voice/call/presentation.js'
import { isCallActive } from '../voice/call/service.js'
import { CallDebugCapture } from './CallDebugCapture.js'
import { CallView } from './CallView.js'
import { Glyph } from './Glyph.js'

export function AppCallHost(): ReactElement | null {
  const call = useCallService()
  const state = useSyncExternalStore(call.subscribe, call.getSnapshot, call.getSnapshot)
  const hub = useHubState()
  useEffect(() => { call.setConnected(hub.connection.state === 'live') }, [call, hub.connection.state])
  useEffect(() => {
    const visibility = (): void => call.visibility(document.hidden)
    const shown = (): void => call.visibility(false)
    document.addEventListener('visibilitychange', visibility)
    window.addEventListener('pageshow', shown)
    visibility()
    return () => { document.removeEventListener('visibilitychange', visibility); window.removeEventListener('pageshow', shown) }
  }, [call])
  return state.view === 'voice' ? <CallView /> : null
}

/** Starts a live call with Xerxes. Always opens: the voice screen says what is missing when a call cannot start yet. */
export function ComposerVoiceButton(): ReactElement {
  const call = useCallService()
  const state = useSyncExternalStore(call.subscribe, call.getSnapshot, call.getSnapshot)
  const active = isCallActive(state.call)
  return (
    <button type="button" className={`composer-voice${active ? ' is-active' : ''}`} aria-label={active ? 'Return to voice mode' : 'Talk to Xerxes'} title={active ? 'Return to voice' : 'Talk to Xerxes'} aria-haspopup="dialog" onClick={() => call.open()}>
      {active ? <VoiceOrb {...voiceOrbInput(state)} contained /> : <Glyph name="wave" />}
    </button>
  )
}

export function CallPill(): ReactElement | null {
  const call = useCallService()
  const state = useSyncExternalStore(call.subscribe, call.getSnapshot, call.getSnapshot)
  if (state.view !== 'chat' || !isCallActive(state.call)) return null
  return (
    <div className="voice-pill" role="region" aria-label="Voice call in progress">
      <button type="button" className="voice-pill-return" aria-label={`Return to voice mode — ${voiceStateLine(state)}`} onClick={() => call.open()}><span className="pill-orb"><VoiceOrb {...voiceOrbInput(state)} contained /></span><span><strong>Voice is on</strong><span className="voice-pill-state" role="status">{voiceStateLine(state)}</span></span><span className="voice-pill-open" aria-hidden="true">↗</span></button>
      <button type="button" className="voice-pill-end" aria-label="End voice call" onClick={() => call.end()}><span aria-hidden="true">×</span></button>
      {state.debugCaptureEnabled ? <details className="voice-settings">
        <summary aria-label="Voice debugging">⚙</summary>
        <div className="voice-settings-panel">
          <label className="voice-debug-toggle"><input type="checkbox" checked onChange={() => call.setDebugCaptureEnabled(false)} />Keep last utterance for debugging</label>
          {state.call.debugCapture ? <CallDebugCapture capture={state.call.debugCapture} /> : null}
        </div>
      </details> : null}
    </div>
  )
}
