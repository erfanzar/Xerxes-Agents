// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useContext, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type ReactElement, type Ref, type RefObject } from 'react'
import { createPortal } from 'react-dom'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { LiveVoiceActive } from './LiveVoice.js'
import { promptSpeech } from './promptSpeech.js'
import { isMacPlatform } from './runModeView.js'
import { VoiceMeter } from './VoiceEdge.js'
import { cleanTranscript, dictate, holdThresholdMs, preferencesKey, readVoicePreferences, voiceChange, type Recording, type VoiceStep } from './voiceInput.js'

export type VoicePhase = 'idle' | 'starting' | 'recording' | 'live' | 'transcribing'
export interface DictationControl { finishAndSend(submit: (previous: string) => void): boolean; edited(): void }
interface Take { controller: AbortController; recording?: Recording; prompt?: ReturnType<typeof promptSpeech>; submit?: (previous: string) => void }

const HINTS: Record<VoicePhase, string> = { starting: 'Preparing microphone…', recording: 'Listening… Text appears when you finish.', live: 'Listening…', transcribing: 'Finishing dictation…', idle: '' }
export const voiceHint = (phase: VoicePhase): string => HINTS[phase]

function message(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === 'NotAllowedError') return 'Allow microphone access for Xerxes Agents in System Settings, then try again.'
    if (err.name === 'NotFoundError' || err.name === 'OverconstrainedError') return 'Microphone unavailable. Choose a connected device in Settings → Voice.'
  }
  const detail = desktopError(err)
  return detail.includes('XERXES_DICTATION_') ? 'No transcription provider is configured. Choose a method in Voice settings.' : detail
}

export function Dictation({ control, input, onText, onPreview, onPhase, onSettings, compact = false }: {
  control: Ref<DictationControl>; input?: RefObject<HTMLTextAreaElement | null>; onPreview?: (words: string) => void
  onText: (text: string) => string; onPhase: (phase: VoicePhase) => void; onSettings?: () => void; compact?: boolean
}): ReactElement | null {
  const [step, setStep] = useState<VoiceStep | null>(null), [prefs, setPrefs] = useState(readVoicePreferences), [error, setError] = useState('')
  const dictating = !!step
  useEffect(() => {
    if (!dictating) return
    window.dispatchEvent(new Event('xerxes:dictation-start'))
    return () => { window.dispatchEvent(new Event('xerxes:dictation-end')) }
  }, [dictating])
  const button = useRef<HTMLButtonElement>(null), current = useRef<Take | null>(null)
  const liveVoice = useContext(LiveVoiceActive)
  const held = useRef<{ kind: 'key' | 'pointer'; since: number } | null>(null), insert = useRef(onText)
  useLayoutEffect(() => { insert.current = onText })

  const cancel = () => {
    held.current = null; const take = current.current; current.current = null
    take?.controller.abort(); take?.prompt?.restore(); if (take) onPreview?.(''); onPhase('idle'); setStep(null)
  }
  const finish = (submit?: (previous: string) => void) => {
    held.current = null; const take = current.current; if (!take?.recording) return
    if (submit) take.submit = submit
    take.recording.stop(); delete take.recording; onPhase('transcribing'); setStep('transcribing')
  }
  useImperativeHandle(control, () => ({
    edited() { if (current.current?.prompt) { delete current.current.prompt; cancel() } },
    finishAndSend(submit) { if (!current.current) return false; finish(submit); return true },
  }))

  const press = (kind: 'key' | 'pointer' | 'click') => {
    if (current.current) { if (current.current.recording) finish(); else cancel(); return }
    const take: Take = { controller: new AbortController() }
    current.current = take; held.current = kind === 'click' ? null : { kind, since: performance.now() }
    setError(''); onPreview?.(''); input?.current?.focus({ preventScroll: true })
    const invoke = async (action: string, payload?: Record<string, unknown>) => {
      if (!window.xerxes.voice) throw new Error('Dictation requires the native desktop app.')
      return window.xerxes.voice(action, payload)
    }
    void dictate(prefs, take.controller.signal, state => {
      if (take !== current.current) return
      if (typeof state === 'object') take.recording = state; else delete take.recording
      onPhase(typeof state === 'object' ? (state.live ? 'live' : 'recording') : state === 'transcribing' ? 'transcribing' : 'starting'); setStep(state)
    }, invoke, part => {
      if (take !== current.current || take.controller.signal.aborted) return
      const words = cleanTranscript(part, prefs)
      if (input?.current && words) take.prompt ??= promptSpeech(input.current)
      if (take.prompt && !take.prompt.update(words)) { cancel(); return }
      onPreview?.(words)
    }).then(text => {
      if (take !== current.current || (take.prompt && !take.prompt.restore())) return
      current.current = null
      const previous = insert.current(text)
      take.submit?.(previous)
    }).catch(failure => {
      if (!take.controller.signal.aborted) { take.prompt?.restore(); onPreview?.(''); setError(message(failure)) }
    }).finally(() => {
      if (take.controller.signal.aborted || (current.current && current.current !== take)) return
      current.current = null; held.current = null; onPhase('idle'); setStep(null)
    })
  }
  const release = (kind: 'key' | 'pointer') => {
    if (held.current?.kind !== kind) return
    const dur = performance.now() - held.current.since; held.current = null
    if (prefs.shortcut === 'hold' || (prefs.shortcut === 'auto' && dur >= holdThresholdMs)) { if (current.current?.recording) finish(); else cancel() }
  }

  useLayoutEffect(() => {
    const hide = () => { if (document.hidden || button.current?.closest('[hidden]')) cancel() }
    const refresh = (e: Event) => { if (e instanceof StorageEvent && e.key && e.key !== preferencesKey) return; cancel(); setError(''); setPrefs(readVoicePreferences()) }
    const blur = () => { if (held.current) cancel() }
    const observe = new MutationObserver(hide), host = button.current?.closest('.chat__composer-host')
    if (host) observe.observe(host, { attributes: true, attributeFilter: ['hidden'] })
    const winEv: [string, EventListener][] = [['blur', blur], ['pagehide', cancel], ['storage', refresh], [voiceChange, refresh]]
    for (const [n, fn] of winEv) window.addEventListener(n, fn); document.addEventListener('visibilitychange', hide)
    return () => { observe.disconnect(); for (const [n, fn] of winEv) window.removeEventListener(n, fn); document.removeEventListener('visibilitychange', hide); cancel() }
  }, [prefs.engine === 'off'])

  useEffect(() => {
    if (liveVoice) { cancel(); return }
    if (prefs.engine === 'off') return
    const down = (e: KeyboardEvent) => {
      if (e.isComposing || e.defaultPrevented) return
      if (e.key === 'Escape' && current.current) { e.preventDefault(); e.stopImmediatePropagation(); cancel(); return }
      if (!compact || !e.shiftKey || e.altKey || !(isMacPlatform() ? e.metaKey : e.ctrlKey) || e.key.toLowerCase() !== 'd' || !button.current?.getClientRects().length || document.querySelector('[aria-modal="true"], [role="menu"]')) return
      if (e.target instanceof HTMLElement && e.target.closest('input, textarea, [contenteditable="true"]') && !e.target.matches('.composer__input')) return
      e.preventDefault(); e.stopImmediatePropagation(); if (!e.repeat) press('key')
    }
    const up = (e: KeyboardEvent) => { if (['d', 'shift', 'meta', 'control'].includes(e.key.toLowerCase())) release('key') }
    window.addEventListener('keydown', down, true); window.addEventListener('keyup', up, true)
    return () => { window.removeEventListener('keydown', down, true); window.removeEventListener('keyup', up, true) }
  }, [prefs, liveVoice])

  if (prefs.engine === 'off') return null
  const recording = step && typeof step === 'object' ? step : null, host = button.current?.closest('.composer-wrap, .voice-test'), mac = isMacPlatform()
  const label = recording ? 'Finish dictation' : step ? 'Cancel dictation' : 'Dictate'
  const hint = recording ? 'Finish dictation · Esc to discard' : `${label} · ${mac ? '⌘⇧D' : 'Ctrl+Shift+D'} · ${prefs.engine === 'apple' ? 'On this Mac' : prefs.engine === 'parakeet' || prefs.engine === 'tinyasr' ? 'On this device' : 'Configured provider'}`
  return <span className="dictation">
    <button ref={button} type="button" disabled={liveVoice} className={compact ? 'cchip composer__icon' : 'cchip'} aria-label={label} aria-pressed={Boolean(step)} title={liveVoice ? 'End live voice to dictate' : hint} aria-keyshortcuts={mac ? 'Meta+Shift+D' : 'Control+Shift+D'}
      onPointerDown={e => { if (e.button !== 0 || !e.isPrimary) return; e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId); press('pointer') }}
      onPointerUp={() => release('pointer')} onPointerCancel={cancel} onClick={e => { if (!e.detail) press('click') }}>
      {compact && recording && <VoiceMeter recording={recording} host={host ?? null} />}
      <Icon name={recording ? 'check' : step ? 'spinner' : 'mic'} size={16} />{!compact && (step ? label : 'Test microphone')}
    </button>
    {host && error && createPortal(<div className="voice-error-host"><div className="dictation-error" role="alert"><strong>Couldn’t dictate</strong><span>{error}</span><div className="voice-actions">{onSettings && <button type="button" className="cchip" onClick={() => { setError(''); onSettings() }}>Voice settings</button>}<button type="button" className="cchip" onClick={() => setError('')}>Dismiss</button></div></div></div>, host)}
  </span>
}
