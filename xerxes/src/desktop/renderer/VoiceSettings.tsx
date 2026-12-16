// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useContext, useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { Icon } from './Icon.js'
import { WakeStatus } from './LiveVoice.js'
import { dictionaryText, wordLimit, wordRows, type WordRow } from './speechText.js'
import { PHONON_VOICES } from '../main/phononManifest.js'
import { chooseSpeaker, selectedSpeaker } from './phononSpeech.js'
import type { SpeechModelState } from '../main/speechModel.js'
import { desktopError } from './desktopRpc.js'
import { Dictation, voiceHint, type VoicePhase } from './Dictation.js'
import { isMacPlatform } from './runModeView.js'
import { readVoicePreferences, saveVoicePreferences, type VoicePreferences } from './voiceInput.js'

const languages: Record<string, string> = {
  'en-US': 'English (US)', 'en-GB': 'English (UK)', 'en-AU': 'English (Australia)', 'ar-SA': 'Arabic', 'zh-CN': 'Chinese (Mandarin)', 'nl-NL': 'Dutch', 'fr-FR': 'French',
  'de-DE': 'German', 'hi-IN': 'Hindi', 'it-IT': 'Italian', 'ja-JP': 'Japanese', 'ko-KR': 'Korean', 'fa-IR': 'Persian', 'pt-BR': 'Portuguese (Brazil)', 'ru-RU': 'Russian',
  'es-ES': 'Spanish', 'es-MX': 'Spanish (Mexico)', 'sv-SE': 'Swedish', 'tr-TR': 'Turkish',
}
const FieldRow = ({ id, title, hint, children }: { id: string; title: string; hint?: string; children: ReactNode }): ReactElement =>
  <div className="row settings-row-control"><div className="row__main"><label className="row__t" htmlFor={id}>{title}</label>{hint && <p className="row__s">{hint}</p>}</div>{children}</div>

function Toggle({ id, on, disabled, change }: { id: string; on: boolean; disabled?: boolean; change: (on: boolean) => void }) {
  return <button id={id} type="button" className={`switch${on ? ' is-on' : ''}`} role="switch" aria-checked={on} disabled={disabled} onClick={() => change(!on)} />
}

function Section({ title, hint, children }: { title: string; hint: string; children: ReactNode }) {
  return <section aria-label={title}><h3>{title}</h3><p className="voice-help">{hint}</p>{children}</section>
}

type ModelAction = 'state' | 'download' | 'cancel' | 'remove'
const megabytes = (bytes: number): string => Math.round(bytes / 1e6).toLocaleString('en-US')

export function SpeechModelRow({ state, onAction }: { state: SpeechModelState | null; onAction: (action: ModelAction) => void }): ReactElement {
  const hint = !state ? 'Checking…'
    : state.phase === 'ready' ? `Downloaded · ${megabytes(state.total)} MB`
    : state.phase === 'downloading' ? `Downloading ${megabytes(state.received)} of ${megabytes(state.total)} MB`
    : state.phase === 'error' ? state.message
    : `Download ${megabytes(state.total)} MB once from Hugging Face. It then works offline.`
  const [action, label]: [ModelAction, string] = state?.phase === 'ready' ? ['remove', 'Remove']
    : state?.phase === 'downloading' ? ['cancel', 'Cancel'] : ['download', state?.phase === 'error' ? 'Try again' : 'Download']
  return <div className="row settings-row-control">
    <div className="row__main"><div className="row__t">Speech model</div><p className="row__s" role={state?.phase === 'error' ? 'alert' : undefined}>{hint}</p></div>
    {state && <button type="button" className="btn" aria-label={`${label} speech model`} onClick={() => onAction(action)}>{label}</button>}
  </div>
}

const groups = ['Female', 'Male', 'Characters'] as const
const accent = (group: string) => group === 'Characters' ? 'Character' : group.split(' · ')[0]

function SpeakerPicker(): ReactElement {
  const [saved, setSaved] = useState(selectedSpeaker)
  const current = PHONON_VOICES.find(v => v.id === saved)!
  const [group, setGroup] = useState(() => groups.find(g => current.group.endsWith(g)) ?? 'Male')
  const [busy, setBusy] = useState(''), [playing, setPlaying] = useState(false), [error, setError] = useState('')
  const audio = useRef<AudioContext | null>(null)
  useEffect(() => () => { void audio.current?.close(); audio.current = null }, [])
  const pick = async (choice: string, preview: boolean) => {
    const voice = window.xerxes.voice
    setBusy(choice); setError('')
    try {
      if (!voice) throw new Error('Desktop speech unavailable.')
      if (!preview) { await chooseSpeaker(choice, voice); setSaved(choice); return }
      const context = audio.current = new AudioContext()
      await context.resume()
      const pcm = await voice('speaker-preview', { id: choice })
      if (!(pcm instanceof Float32Array) || !pcm.length || audio.current !== context) throw new Error('Preview unavailable.')
      const buffer = context.createBuffer(1, pcm.length, 24000)
      buffer.getChannelData(0).set(pcm)
      const source = context.createBufferSource(); source.buffer = buffer; source.connect(context.destination)
      setPlaying(true)
      await new Promise<void>(resolve => { source.onended = () => resolve(); source.start() })
    } catch { setError(choice) }
    finally { void audio.current?.close(); audio.current = null; setBusy(''); setPlaying(false) }
  }
  return <>
    <div className="voice-choice">
      <div role="status">Current voice <strong>{current.name} · {accent(current.group)}</strong></div>
      <div className="seg" role="group" aria-label="Voice category">{groups.map(g => <button key={g} type="button" className={group === g ? 'is-on' : ''} aria-pressed={group === g} disabled={!!busy} onClick={() => setGroup(g)}>{g}</button>)}</div>
    </div>
    <div className="voice-grid">{PHONON_VOICES.filter(v => v.group.endsWith(group)).map(v =>
      <div className={`voice-tile${v.id === saved ? ' is-selected' : ''}`} key={v.id}>
        <button type="button" className="voice-select" aria-pressed={v.id === saved} disabled={!!busy} onClick={() => { if (v.id !== saved) void pick(v.id, false) }}>
          <span>{v.name} {v.id === saved && <Icon name="check" size={13} />}</span>
          <small>{accent(v.group)}</small>
        </button>
        <button type="button" className="voice-play" aria-label={`Preview ${v.name}`} title={`Preview ${v.name}`} disabled={!!busy} onClick={() => void pick(v.id, true)}><Icon name="play" size={15} /></button>
        {busy === v.id && <small role="status">{playing ? 'Playing…' : 'Downloading and checking…'}</small>}
        {error === v.id && <small role="alert">Couldn’t load voice. Check your connection or end the call and retry.</small>}
      </div>)}</div>
  </>
}

function WordTable({ dictionary, save }: { dictionary: string; save: (text: string) => void }) {
  const [rows, setRows] = useState(() => wordRows(dictionary))
  const [page, setPage] = useState(0)
  const start = Math.min(page, Math.max(0, Math.ceil(rows.length / wordLimit) - 1)) * wordLimit
  const addTarget = useRef<HTMLInputElement>(null)
  const change = (next: WordRow[]) => { setRows(next); save(dictionaryText(next)) }
  function edit(index: number, patch: Partial<WordRow>) {
    change(rows.map((row, i) => i === index ? { ...row, ...patch } : row))
  }
  return <div className="voice-words settings-group">
    <table aria-label="Words and corrections">
      <thead><tr><th scope="col">I say</th><th scope="col">Write it as</th><th aria-label="Remove" /></tr></thead>
      <tbody>{rows.slice(start, start + wordLimit).map((row, offset) => {
        const i = start + offset
        return <tr key={i}>
          <td><input ref={i === rows.length - 1 ? addTarget : null} aria-label={`I say ${i + 1}`} spellCheck={false} value={row.heard} placeholder="Enter a word or phrase" onChange={e => edit(i, { heard: e.target.value.replaceAll('=', '') })} /></td>
          <td><input aria-label={`Write it as ${i + 1}`} spellCheck={false} value={row.written} placeholder="Keep spelling" onChange={e => edit(i, { written: e.target.value })} /></td>
          <td><button type="button" aria-label={`Remove row ${i + 1}`} title="Remove row" onClick={() => change(rows.filter((_, n) => n !== i))}><Icon name="close" size={15} /></button></td>
        </tr>
      })}</tbody>
    </table>
    <div className="voice-choice">
      <button type="button" className="btn" disabled={rows.length >= wordLimit} onClick={() => {
        setRows([...rows, { heard: '', written: '' }]); requestAnimationFrame(() => addTarget.current?.focus())
      }}><Icon name="plus" size={14} /> Add row</button>
      {rows.length > wordLimit ? <span>Imported {rows.length} rows · <button className="btn" type="button" onClick={() => setPage(start ? page - 1 : page + 1)}>{start ? 'Previous' : 'More rows'}</button></span>
        : <span>{rows.length} / {wordLimit}</span>}
    </div>
  </div>
}

export function VoiceSettings(): ReactElement {
  const wakeStatus = useContext(WakeStatus)
  const lastEngine = useRef<VoicePreferences['engine']>(isMacPlatform() ? 'apple' : 'provider')
  const [prefs, setPrefs] = useState(readVoicePreferences), [options, setOptions] = useState<{ apple: boolean; parakeet: boolean; host: string; model: string } | null>(null)
  const [model, setModel] = useState<SpeechModelState | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]), [preview, setPreview] = useState(''), [failed, setFailed] = useState(false), [phase, setPhase] = useState<VoicePhase>('idle')
  const recording = phase === 'recording' || phase === 'live', local = prefs.engine === 'apple', off = prefs.engine === 'off', parakeet = prefs.engine === 'parakeet'
  const update = (patch: Partial<VoicePreferences>) => { const next = { ...prefs, ...patch }; try { saveVoicePreferences(next); setPrefs(next); setFailed(false); setPreview('') } catch { setFailed(true) } }
  useEffect(() => {
    let active = true
    void window.xerxes.voice?.('options').then(r => { if (active && r && typeof r === 'object' && 'apple' in r && 'host' in r && 'model' in r) setOptions({ apple: r.apple === true, parakeet: 'parakeet' in r && r.parakeet === true, host: String(r.host), model: String(r.model) }) }).catch(() => { if (active) setOptions({ apple: false, parakeet: false, host: '', model: '' }) })
    return () => { active = false }
  }, [])
  const modelAction = useCallback((action: ModelAction) => {
    void window.xerxes.voice?.(`model-${action}`).then(r => setModel(r as SpeechModelState)).catch(error => setModel({ phase: 'error', total: 0, message: desktopError(error) }))
  }, [])
  useEffect(() => { if (parakeet) modelAction('state') }, [parakeet, modelAction])
  useEffect(() => {
    if (!parakeet || model?.phase !== 'downloading') return
    const timer = setTimeout(() => modelAction('state'), 700)
    return () => clearTimeout(timer)
  }, [parakeet, model, modelAction])
  useEffect(() => {
    const media = navigator.mediaDevices
    if (!media || off) return
    let active = true
    const refresh = () => { void media.enumerateDevices().then(all => { if (active) setDevices(all.filter(i => i.kind === 'audioinput' && i.deviceId && i.deviceId !== 'default')) }).catch(() => {}) }
    refresh(); media.addEventListener('devicechange', refresh)
    return () => { active = false; media.removeEventListener('devicechange', refresh) }
  }, [off, recording])
  const engineHint = off ? 'Dictation and its shortcut are disabled.'
    : local ? (options && !options.apple ? 'Requires macOS 26 or later and a build with Apple Speech.' : 'See live text as you speak. Audio stays on this Mac. Apple may download a language model on first use.')
    : parakeet ? (options && !options.parakeet ? 'This build does not include the Parakeet speech engine.' : 'English only. See live text as you speak. Audio stays on this device.')
    : options?.host ? 'Recordings go to ' + options.host + ' after you stop. Model · ' + options.model
    : 'Set XERXES_DICTATION_BASE_URL and XERXES_DICTATION_API_KEY in the desktop environment and relaunch.'
  return <div className="voice-settings">
    <Section title="Speaking voice" hint="Choose a voice for chats and live voice, or press play to preview it first.">
      <SpeakerPicker />
    </Section>
    <Section title="Wake word" hint={'Say "Artemis" or "Hey Artemis" to start live voice.'}>
      <div className="rowlist settings-group">
      <FieldRow id="voice-wake" title={'Listen for "Artemis"'}>
        <div className="voice-wake-control"><span role="status">{options && !options.apple ? 'Needs macOS 26' : !prefs.wake ? 'Off' : wakeStatus === 'Mic error' ? 'Mic error · Check microphone access and English Speech' : wakeStatus}</span>
          <Toggle id="voice-wake" on={!!prefs.wake} disabled={!prefs.wake && options?.apple !== true} change={wake => update({ wake })} /></div>
      </FieldRow>
      </div>
    </Section>
    <Section title="Your voice" hint="Choose how your microphone turns speech into text.">
    <div className="rowlist settings-group">
      <FieldRow id="voice-enabled" title="Dictation"><Toggle id="voice-enabled" on={!off} change={enabled => {
        if (!enabled) lastEngine.current = prefs.engine
        update({ engine: enabled ? lastEngine.current : 'off' })
      }} /></FieldRow>
      {!off && <>
        <FieldRow id="voice-engine" title="Transcribe with" hint={engineHint}><select id="voice-engine" value={prefs.engine} onChange={e => {
          const engine = e.target.value
          if (engine === 'apple' || engine === 'provider' || engine === 'parakeet') update({ engine })
        }}>{(isMacPlatform() || local) && <option value="apple">On this Mac · Apple Speech</option>}{(options?.parakeet || parakeet) && <option value="parakeet">On this device · Parakeet (English)</option>}<option value="provider">Configured provider</option></select></FieldRow>
        {parakeet ? options?.parakeet !== false && <SpeechModelRow state={model} onAction={modelAction} />
          : <div className="row settings-row-control"><label className="row__t" htmlFor="voice-language">Language</label><select id="voice-language" value={prefs.language} onChange={e => update({ language: e.target.value })}><option value="">{local ? 'Mac language' : 'Detect automatically'}</option>{Object.entries(languages).map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select></div>}
        <FieldRow id="voice-mic" title="Microphone" {...(!devices.length ? { hint: 'Allow microphone access during a test to list inputs.' } : {})}><select id="voice-mic" value={prefs.microphone} onChange={e => update({ microphone: e.target.value })}><option value="">System default</option>{prefs.microphone && !devices.some(i => i.deviceId === prefs.microphone) && <option value={prefs.microphone}>Selected input unavailable</option>}{devices.map((i, idx) => <option value={i.deviceId} key={i.deviceId}>{i.label || 'Microphone ' + (idx + 1)}</option>)}</select></FieldRow>
        <div className="row settings-row-control voice-test"><div className="row__main"><div className="row__t">Test dictation</div><p className="row__s" role="status">{preview || voiceHint(phase) || 'See the result here without changing your chat.'}</p></div><Dictation control={null} onPreview={setPreview} onText={t => { setPreview(t); return '' }} onPhase={setPhase} /></div>
        <FieldRow id="voice-shortcut" title={`Microphone and ${isMacPlatform() ? '⌘⇧D' : 'Ctrl+Shift+D'}`} hint="Done inserts at the cursor. Esc discards. Send transcribes and submits."><select id="voice-shortcut" value={prefs.shortcut} onChange={e => update({ shortcut: e.target.value as VoicePreferences['shortcut'] })}><option value="auto">Tap or hold</option><option value="hold">Hold to talk</option><option value="toggle">Tap to toggle</option></select></FieldRow>
      </>}
      <FieldRow id="voice-fillers" title="Remove fillers like “um” and “uh”"><Toggle id="voice-fillers" on={prefs.removeFillers} change={removeFillers => update({ removeFillers })} /></FieldRow>
    </div>
    </Section>
    <Section title="Words and corrections" hint="Leave “Write it as” blank to keep your spelling, or enter a correction for dictation and live voice.">
      <WordTable dictionary={prefs.dictionary} save={dictionary => update({ dictionary, rules: '' })} />
    </Section>
    {failed && <p role="alert">Couldn’t save your voice preferences on this device.</p>}
  </div>
}
