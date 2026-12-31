// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useContext, useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { Icon } from './Icon.js'
import { WakeStatus } from './LiveVoice.js'
import { SHORTCUTS, type ShortcutState } from '../artemis.js'
import { defaultNames, dictionaryText, wordLimit, wordRows, type WordRow } from './speechText.js'
import { PHONON_VOICES, WAKE_REPLY_VOICES } from '../main/phononManifest.js'
import { chooseSpeaker, selectedSpeaker } from './phononSpeech.js'
import type { SpeechModelState } from '../main/speechModel.js'
import { desktopError } from './desktopRpc.js'
import { Dictation, voiceHint, type VoicePhase } from './Dictation.js'
import { isMacPlatform } from './runModeView.js'
import { defaultEngine, preferencesKey, readVoicePreferences, saveVoicePreferences, voiceChange, type VoicePreferences } from './voiceInput.js'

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

const sections = { live: 'Live voice', wake: 'Wake word', dictation: 'Dictation', words: 'Words and corrections' } as const

function Section({ name, hint, children }: { name: keyof typeof sections; hint: string; children: ReactNode }) {
  const id = `voice-heading-${name}`
  return <section aria-labelledby={id}><h3 id={id} tabIndex={-1}>{sections[name]}</h3><p className="voice-help">{hint}</p>{children}</section>
}

type ModelAction = 'state' | 'download' | 'cancel' | 'remove'
const megabytes = (bytes: number): string => Math.round(bytes / 1e6).toLocaleString('en-US')

export function SpeechModelRow({ state, onAction }: { state: SpeechModelState | null; onAction: (action: ModelAction) => void }): ReactElement {
  const hint = !state ? 'Checking…'
    : state.phase === 'built-in' ? 'Included with the app. Works offline.'
    : state.phase === 'ready' ? `Downloaded · ${megabytes(state.total)} MB`
    : state.phase === 'downloading' ? `Downloading ${megabytes(state.received)} of ${megabytes(state.total)} MB`
    : state.phase === 'error' ? state.message
    : `Download ${megabytes(state.total)} MB once from Hugging Face. It then works offline.`
  const [action, label]: [ModelAction, string] = state?.phase === 'ready' ? ['remove', 'Remove']
    : state?.phase === 'downloading' ? ['cancel', 'Cancel'] : ['download', state?.phase === 'error' ? 'Try again' : 'Download']
  return <div className="row settings-row-control">
    <div className="row__main"><div className="row__t">Speech model</div><p className="row__s" role={state?.phase === 'error' ? 'alert' : undefined}>{hint}</p></div>
    {state && state.phase !== 'built-in' && <button type="button" className="btn" aria-label={`${label} speech model`} onClick={() => onAction(action)}>{label}</button>}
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
          <td><input ref={i === rows.length - 1 ? addTarget : null} aria-label={`I say ${i + 1}`} spellCheck={false} value={row.heard} onChange={e => edit(i, { heard: e.target.value.replaceAll('=', '') })} /></td>
          <td><input aria-label={`Write it as ${i + 1}`} spellCheck={false} value={row.written} onChange={e => edit(i, { written: e.target.value })} /></td>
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

function ArtemisShortcut(): ReactElement | null {
  const [binding, setBinding] = useState<ShortcutState>(), [saving, setSaving] = useState(false)
  const read = useCallback(async (key?: string) => {
    const { voice, onArtemis } = window.xerxes
    if (!voice || !onArtemis) return
    setSaving(true)
    try {
      const result = await voice('artemis-shortcut', key === undefined ? {} : { key })
      if (!result || typeof result !== 'object' || !('active' in result) || typeof result.active !== 'string') throw new Error('Shortcut unavailable')
      setBinding({ active: result.active, ...('error' in result && typeof result.error === 'string' ? { error: result.error } : {}) })
    } catch (error) { setBinding(old => ({ active: old?.active ?? 'off', error: desktopError(error) })) }
    finally { setSaving(false) }
  }, [])
  useEffect(() => { void read() }, [read])
  if (!binding) return null
  return <div className="rowlist settings-group">
    <FieldRow id="artemis-shortcut" title="Ask Artemis from any app" hint={binding.error ?? 'Or use File → Ask Artemis. The shortcut opens a text box, not the microphone.'}>
      <select id="artemis-shortcut" value={binding.active} disabled={saving} onChange={event => void read(event.target.value)}>
        {SHORTCUTS.map(key => <option value={key} key={key}>{key === 'off' ? 'Off' : key.replace('CmdOrCtrl', isMacPlatform() ? '⌘' : 'Ctrl').replace('Alt', isMacPlatform() ? 'Option' : 'Alt').replaceAll('+', ' + ')}</option>)}
      </select>
    </FieldRow>
  </div>
}

export function VoiceSettings(): ReactElement {
  const wakeStatus = useContext(WakeStatus)
  const lastEngine = useRef<VoicePreferences['engine']>(defaultEngine())
  const [prefs, setPrefs] = useState(readVoicePreferences), [options, setOptions] = useState<{ apple: boolean; parakeet: boolean; tinyasr: boolean; host: string; model: string } | null>(null)
  const [model, setModel] = useState<SpeechModelState | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]), [preview, setPreview] = useState(''), [failed, setFailed] = useState(false), [phase, setPhase] = useState<VoicePhase>('idle')
  const recording = phase === 'recording' || phase === 'live', local = prefs.engine === 'apple', off = prefs.engine === 'off', parakeet = prefs.engine === 'parakeet', tinyasr = prefs.engine === 'tinyasr', downloads = parakeet || tinyasr
  const modelLanguage = tinyasr ? prefs.language : '', modelRequest = useRef(0)
  const update = (patch: Partial<VoicePreferences>) => { const next = { ...readVoicePreferences(), ...patch }; try { saveVoicePreferences(next); setPrefs(next); setFailed(false); setPreview('') } catch { setFailed(true) } }
  useEffect(() => {
    const refresh = (event: Event) => {
      if (!(event instanceof StorageEvent) || !event.key || event.key === preferencesKey) setPrefs(readVoicePreferences())
    }
    window.addEventListener('storage', refresh); window.addEventListener(voiceChange, refresh)
    return () => { window.removeEventListener('storage', refresh); window.removeEventListener(voiceChange, refresh) }
  }, [])
  useEffect(() => {
    let active = true
    void window.xerxes.voice?.('options').then(r => { if (active && r && typeof r === 'object' && 'apple' in r && 'host' in r && 'model' in r) setOptions({ apple: r.apple === true, parakeet: 'parakeet' in r && r.parakeet === true, tinyasr: 'tinyasr' in r && r.tinyasr === true, host: String(r.host), model: String(r.model) }) }).catch(() => { if (active) setOptions({ apple: false, parakeet: false, tinyasr: false, host: '', model: '' }) })
    return () => { active = false }
  }, [])
  const modelAction = useCallback((action: ModelAction) => {
    // Another engine or language is another model, so a late answer must not show for it.
    const request = ++modelRequest.current, show = (state: SpeechModelState) => { if (request === modelRequest.current) setModel(state) }
    void window.xerxes.voice?.(`model-${action}`, { engine: prefs.engine, language: modelLanguage }).then(r => show(r as SpeechModelState))
      .catch(error => show({ phase: 'error', total: 0, message: desktopError(error) }))
  }, [prefs.engine, modelLanguage])
  useEffect(() => { setModel(null); if (downloads) modelAction('state') }, [downloads, modelAction])
  useEffect(() => {
    if (!downloads || model?.phase !== 'downloading') return
    const timer = setTimeout(() => modelAction('state'), 700)
    return () => clearTimeout(timer)
  }, [downloads, model, modelAction])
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
    : tinyasr ? (options && !options.tinyasr ? 'This build does not include Built-In ASR. Choose another method.' : 'English and Persian are included. Other languages are a small download. See live text as you speak. Audio stays on this device.')
    : options?.host ? 'Recordings go to ' + options.host + ' after you stop. Model · ' + options.model
    : 'Set XERXES_DICTATION_BASE_URL and XERXES_DICTATION_API_KEY in the desktop environment and relaunch.'
  return <div className="voice-settings">
    <nav className="voice-jumps" aria-label="Voice sections">
      {Object.entries(sections).map(([name, title]) => <button key={name} type="button" aria-controls={`voice-heading-${name}`} onClick={() => {
        const heading = document.getElementById(`voice-heading-${name}`)
        heading?.focus({ preventScroll: true })
        heading?.scrollIntoView({ block: 'start' })
      }}>{title}</button>)}
    </nav>
    <Section name="live" hint="Choose Live voice in Superagent to start a call.">
      <ArtemisShortcut />
      <SpeakerPicker />
    </Section>
    <Section name="wake" hint="Say the name on its own, with or without “Hey”. Wake detection stays on this Mac.">
      <div className="rowlist settings-group">
      <FieldRow id="voice-wake" title="Listen for a wake word" hint={wakeStatus === 'Storage error' ? 'Mute could not be saved. Wake is paused until you quit. Turn it off here before restarting.' : wakeStatus === 'Mic error' ? 'Check microphone access and on-device English Speech.' : wakeStatus === 'Headset only' ? 'Paused so your Bluetooth headphones keep full audio quality. Connect another microphone to resume.' : 'While Xerxes is in front, unless you enable background wake.'}>
        <div className="voice-wake-control"><span role="status">{options && !options.apple ? 'Needs macOS 26' : !prefs.wake ? 'Off' : wakeStatus}</span>
          <Toggle id="voice-wake" on={!!prefs.wake} disabled={!prefs.wake && options?.apple !== true} change={wake => update({ wake })} /></div>
      </FieldRow>
      <FieldRow id="voice-name" title="Wake name" hint={`“Hey Artemis” answers as ${WAKE_REPLY_VOICES.Artemis}, “Hey Xerxes” as ${WAKE_REPLY_VOICES.Xerxes}. Calls you start yourself use the current voice.`}>
        <select id="voice-name" value={prefs.wakeName} onChange={event => {
          const wakeName = event.target.value
          if (wakeName === 'Artemis' || wakeName === 'Xerxes' || wakeName === 'both') update({ wakeName })
        }}><option>Artemis</option><option>Xerxes</option><option value="both">Artemis or Xerxes</option></select>
      </FieldRow>
      <FieldRow id="voice-background" title="Background wake" hint="Keep the mic listening while Xerxes is hidden or you use other apps. After wake, speech is transcribed locally and sent as text to your configured Superagent. Replies play aloud.">
        <Toggle id="voice-background" on={!!prefs.backgroundWake} disabled={!prefs.backgroundWake && (!prefs.wake || options?.apple !== true)} change={backgroundWake => update({ backgroundWake })} />
      </FieldRow>
      <FieldRow id="voice-screen" title="Let Artemis look at the screen when asked" hint="Ask to describe a window, region or display. Choose and review one screenshot before sharing it with the selected Superagent model. Requires Screen Recording permission.">
        <Toggle id="voice-screen" on={!!prefs.screenLook} change={screenLook => update({ screenLook })} />
      </FieldRow>
      <FieldRow id="voice-captions" title="Show captions in the floating panel" hint="During background wake, show what you said, the reply and what Artemis is doing next to the orb.">
        <Toggle id="voice-captions" on={!!prefs.overlayCaptions} change={overlayCaptions => update({ overlayCaptions })} />
      </FieldRow>
      </div>
      <p className="voice-help">Wait for the orb before speaking. Say “Hang up” to end, or “Mute” to turn wake off. Calls end after 20 seconds of quiet. Locking or sleeping pauses wake.</p>
    </Section>
    <Section name="dictation" hint="Turn speech into text in the composer without starting a call.">
    <div className="rowlist settings-group">
      <FieldRow id="voice-enabled" title="Enable dictation"><Toggle id="voice-enabled" on={!off} change={enabled => {
        if (!enabled) lastEngine.current = prefs.engine
        update({ engine: enabled ? lastEngine.current : 'off' })
      }} /></FieldRow>
      {!off && <>
        <FieldRow id="voice-engine" title="Transcribe with" hint={engineHint}><select id="voice-engine" value={prefs.engine} onChange={e => {
          const engine = e.target.value
          if (engine === 'apple' || engine === 'provider' || engine === 'parakeet' || engine === 'tinyasr') update({ engine })
        }}>{(options?.tinyasr || tinyasr) && <option value="tinyasr">On this device · Built-In ASR</option>}{(isMacPlatform() || local) && <option value="apple">On this Mac · Apple Speech</option>}{(options?.parakeet || parakeet) && <option value="parakeet">On this device · Parakeet (English)</option>}<option value="provider">Configured provider</option></select></FieldRow>
        {!parakeet && <FieldRow id="voice-language" title="Language" {...(tinyasr && !prefs.language ? { hint: 'Hears whether you speak English, Persian or a language you downloaded. One language per recording.' } : {})}><select id="voice-language" value={prefs.language} onChange={e => update({ language: e.target.value })}><option value="">{local ? `${isMacPlatform() ? 'Mac' : 'System'} language` : tinyasr ? 'Automatic' : 'Detect automatically'}</option>{Object.entries(languages).map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select></FieldRow>}
        {downloads && options?.[parakeet ? 'parakeet' : 'tinyasr'] !== false && <SpeechModelRow state={model} onAction={modelAction} />}
        <FieldRow id="voice-mic" title="Microphone" {...(!devices.length ? { hint: 'Allow microphone access during a test to list inputs.' } : {})}><select id="voice-mic" value={prefs.microphone} onChange={e => update({ microphone: e.target.value })}><option value="">System default</option>{prefs.microphone && !devices.some(i => i.deviceId === prefs.microphone) && <option value={prefs.microphone}>Selected input unavailable</option>}{devices.map((i, idx) => <option value={i.deviceId} key={i.deviceId}>{i.label || 'Microphone ' + (idx + 1)}</option>)}</select></FieldRow>
        <div className="row settings-row-control voice-test"><div className="row__main"><div className="row__t">Test dictation</div><p className="row__s" role="status">{preview || voiceHint(phase) || 'See the result here without changing your chat.'}</p></div><Dictation control={null} onPreview={setPreview} onText={t => { setPreview(t); return '' }} onPhase={setPhase} /></div>
        <FieldRow id="voice-shortcut" title={`Microphone and ${isMacPlatform() ? '⌘⇧D' : 'Ctrl+Shift+D'}`} hint="Done inserts at the cursor. Esc discards. Send transcribes and submits."><select id="voice-shortcut" value={prefs.shortcut} onChange={e => update({ shortcut: e.target.value as VoicePreferences['shortcut'] })}><option value="auto">Tap or hold</option><option value="hold">Hold to talk</option><option value="toggle">Tap to toggle</option></select></FieldRow>
      </>}
      <FieldRow id="voice-fillers" title="Remove fillers like “um” and “uh”"><Toggle id="voice-fillers" on={prefs.removeFillers} change={removeFillers => update({ removeFillers })} /></FieldRow>
    </div>
    </Section>
    <Section name="words" hint={`${prefs.dictionary === defaultNames ? 'These built-in corrections apply' : 'Corrections apply'} to dictation and live voice. Leave “Write it as” blank to keep your spelling. Example: “tea time” → “TeeTime”.`}>
      <WordTable dictionary={prefs.dictionary} save={dictionary => update({ dictionary, rules: '' })} />
    </Section>
    {failed && <p role="alert">Couldn’t save your voice preferences on this device.</p>}
  </div>
}
