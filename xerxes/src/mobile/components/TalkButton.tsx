// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useRef, useState, type KeyboardEvent, type ReactElement } from 'react'

import type { VoiceControl } from '../../client/voiceControl.js'
import { Icon } from './Sheet.js'

export const TALK_CANCELLED = 'Recording cancelled. Hold the button again to talk.'
export const TALK_NOTHING_HEARD = 'Nothing was heard. Hold the button while you talk.'

export function TalkButton({ voice, onTranscript }: { voice: VoiceControl | undefined; onTranscript: (text: string) => void }): ReactElement | null {
  const [phase, setPhase] = useState<'idle' | 'recording' | 'processing'>('idle')
  const [error, setError] = useState<string | undefined>(undefined)
  const [notice, setNotice] = useState<string | undefined>(undefined)
  const starting = useRef<Promise<void> | undefined>(undefined), attempt = useRef(0)
  if (voice === undefined) return null

  const begin = (): void => {
    if (phase !== 'idle') return
    setError(undefined); setNotice(undefined); setPhase('recording')
    const id = ++attempt.current
    starting.current = voice.start().catch((r: unknown) => {
      if (attempt.current !== id) return
      starting.current = undefined; setPhase('idle'); setError(r instanceof Error ? r.message : 'The microphone is not available.')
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
        if (text?.trim()) onTranscript(text.trim()); else setNotice(TALK_NOTHING_HEARD)
      } catch (r) { setError(r instanceof Error ? r.message : 'Could not finish the recording.') }
      finally { starting.current = undefined; setPhase('idle') }
    })()
  }
  const cancel = (): void => { if (phase === 'recording') { attempt.current += 1; voice.cancel(); starting.current = undefined; setPhase('idle'); setNotice(TALK_CANCELLED) } }
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>): void => {
    if ((e.key === 'Enter' || e.key === ' ') && !e.repeat) { e.preventDefault(); if (phase === 'recording') end(); else begin() }
  }

  return (
    <span className="talk">
      <button type="button" className={`btn btn-talk${phase === 'recording' ? ' is-recording' : ''}`} aria-pressed={phase === 'recording'} disabled={phase === 'processing'} style={{ touchAction: 'none' }}
        onPointerDown={e => { e.preventDefault(); try { e.currentTarget.setPointerCapture(e.pointerId) } catch { /* best effort */ } begin() }}
        onPointerUp={end} onPointerCancel={cancel} onKeyDown={onKeyDown}>
        <Icon d="M3.6 7.5a4.4 4.4 0 0 0 8.8 0M8 11.9V14M5.8 14h4.4" size={15} strokeWidth={1.65} roundJoin><rect x="5.8" y="2" width="4.4" height="7.4" rx="2.2" /></Icon>
        <span className="talk-label">{phase === 'recording' ? 'Release to finish' : phase === 'processing' ? 'Transcribing…' : 'Hold to talk'}</span>
      </button>
      {error === undefined ? null : <span role="alert" className="field-error">{error}</span>}
      {error === undefined && notice !== undefined ? <span role="status" className="field-status">{notice}</span> : null}
    </span>
  )
}
