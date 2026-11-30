// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useRef, useState, type KeyboardEvent, type ReactElement } from 'react'

import type { VoiceControl } from '../../client/voiceControl.js'

type Phase = 'idle' | 'recording' | 'processing'

export const TALK_CANCELLED = 'Recording cancelled. Hold the button again to talk.'

/**
 * Push-to-talk over an injected VoiceControl: hold to talk (pointer), or press
 * Enter/Space to start and again to stop (keyboard). The transcript only fills
 * an editable draft; it never sends, approves or confirms anything. Without a
 * VoiceControl nothing is rendered.
 */
export function TalkButton({ voice, onTranscript }: { voice: VoiceControl | undefined; onTranscript: (text: string) => void }): ReactElement | null {
  const [phase, setPhase] = useState<Phase>('idle')
  const [error, setError] = useState<string | undefined>(undefined)
  const [notice, setNotice] = useState<string | undefined>(undefined)
  const starting = useRef<Promise<void> | undefined>(undefined)

  if (voice === undefined) return null

  const begin = (): void => {
    if (phase !== 'idle') return
    setError(undefined)
    setNotice(undefined)
    setPhase('recording')
    starting.current = voice.start().catch((reason: unknown) => {
      starting.current = undefined
      setPhase('idle')
      setError(reason instanceof Error ? reason.message : 'The microphone is not available.')
    })
  }

  const end = (): void => {
    if (phase !== 'recording') return
    setPhase('processing')
    void (async () => {
      try {
        await starting.current
        if (starting.current === undefined) return
        const text = await voice.stop()
        if (text !== undefined && text.trim()) onTranscript(text.trim())
      } catch (reason) {
        setError(reason instanceof Error ? reason.message : 'Could not finish the recording.')
      } finally {
        starting.current = undefined
        setPhase('idle')
      }
    })()
  }

  const cancel = (): void => {
    if (phase !== 'recording') return
    voice.cancel()
    starting.current = undefined
    setPhase('idle')
    // Never discard a recording silently.
    setNotice(TALK_CANCELLED)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>): void => {
    if (event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    if (event.repeat) return
    if (phase === 'recording') end()
    else begin()
  }

  const label = phase === 'recording' ? 'Release to finish' : phase === 'processing' ? 'Transcribing…' : 'Hold to talk'
  return (
    <span className="talk">
      <button
        type="button"
        className={`btn btn-talk${phase === 'recording' ? ' is-recording' : ''}`}
        aria-pressed={phase === 'recording'}
        disabled={phase === 'processing'}
        // No browser pan/zoom on the button: a small finger movement must not cancel the pointer.
        style={{ touchAction: 'none' }}
        onPointerDown={event => {
          event.preventDefault()
          // The release still reaches this button when the finger drifts off it.
          try { event.currentTarget.setPointerCapture(event.pointerId) } catch { /* capture is best effort */ }
          begin()
        }}
        onPointerUp={end}
        onPointerCancel={cancel}
        onKeyDown={onKeyDown}
      >
        <svg className="btn-icon" viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <rect x="5.8" y="2" width="4.4" height="7.4" rx="2.2" />
          <path d="M3.6 7.5a4.4 4.4 0 0 0 8.8 0M8 11.9V14M5.8 14h4.4" />
        </svg>
        <span className="talk-label">{label}</span>
      </button>
      {error === undefined ? null : <span role="alert" className="field-error">{error}</span>}
      {error === undefined && notice !== undefined ? <span role="status" className="field-status">{notice}</span> : null}
    </span>
  )
}
