// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useState, type ReactElement, type ReactNode } from 'react'
import { Dictation, voiceHint, type VoicePhase } from './Dictation.js'
import { isMacPlatform } from './runModeView.js'
import { readVoicePreferences, saveVoicePreferences, type VoicePreferences } from './voiceInput.js'

const languages: Record<string, string> = {
  'en-US': 'English (US)', 'en-GB': 'English (UK)', 'en-AU': 'English (Australia)', 'ar-SA': 'Arabic', 'zh-CN': 'Chinese (Mandarin)', 'nl-NL': 'Dutch', 'fr-FR': 'French',
  'de-DE': 'German', 'hi-IN': 'Hindi', 'it-IT': 'Italian', 'ja-JP': 'Japanese', 'ko-KR': 'Korean', 'fa-IR': 'Persian', 'pt-BR': 'Portuguese (Brazil)', 'ru-RU': 'Russian',
  'es-ES': 'Spanish', 'es-MX': 'Spanish (Mexico)', 'sv-SE': 'Swedish', 'tr-TR': 'Turkish',
}
const FieldRow = ({ id, title, hint, stack, children }: { id: string; title: string; hint?: string; stack?: boolean; children: ReactNode }): ReactElement =>
  <div className={stack ? 'row settings-row-stack' : 'row settings-row-control'}><div className="row__main"><label className="row__t" htmlFor={id}>{title}</label>{hint && <p className="row__s">{hint}</p>}</div>{children}</div>

export function VoiceSettings(): ReactElement {
  const [prefs, setPrefs] = useState(readVoicePreferences), [options, setOptions] = useState<{ apple: boolean; host: string; model: string } | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]), [preview, setPreview] = useState(''), [failed, setFailed] = useState(false), [phase, setPhase] = useState<VoicePhase>('idle')
  const recording = phase === 'recording' || phase === 'live', local = prefs.engine === 'apple', off = prefs.engine === 'off'
  const update = (patch: Partial<VoicePreferences>) => { const next = { ...prefs, ...patch }; try { saveVoicePreferences(next); setPrefs(next); setFailed(false); setPreview('') } catch { setFailed(true) } }
  useEffect(() => {
    let active = true
    void window.xerxes.voice?.('options').then(r => { if (active && r && typeof r === 'object' && 'apple' in r && 'host' in r && 'model' in r) setOptions({ apple: r.apple === true, host: String(r.host), model: String(r.model) }) }).catch(() => { if (active) setOptions({ apple: false, host: '', model: '' }) })
    return () => { active = false }
  }, [])
  useEffect(() => {
    const media = navigator.mediaDevices
    if (!media || off) return
    let active = true
    const refresh = () => { void media.enumerateDevices().then(all => { if (active) setDevices(all.filter(i => i.kind === 'audioinput' && i.deviceId && i.deviceId !== 'default')) }).catch(() => {}) }
    refresh(); media.addEventListener('devicechange', refresh)
    return () => { active = false; media.removeEventListener('devicechange', refresh) }
  }, [off, recording])
  const engineHint = off ? 'The microphone and shortcut are disabled.'
    : local ? (options && !options.apple ? 'Requires macOS 26 or later and a build with Apple Speech.' : 'See live text as you speak. Audio stays on this Mac. Apple may download a language model on first use.')
    : options?.host ? 'Recordings go to ' + options.host + ' after you stop. Model · ' + options.model
    : 'Set XERXES_DICTATION_BASE_URL and XERXES_DICTATION_API_KEY in the desktop environment and relaunch.'
  return <div className="voice-settings">
    <h2 className="modal__title">Voice</h2>
    <div className="rowlist settings-group">
      <FieldRow id="voice-engine" title="Transcribe with" hint={engineHint}><select id="voice-engine" value={prefs.engine} onChange={e => update({ engine: e.target.value as VoicePreferences['engine'] })}>{(isMacPlatform() || local) && <option value="apple">On this Mac · Apple Speech</option>}<option value="provider">Configured provider</option><option value="off">Off</option></select></FieldRow>
      {!off && <>
        <div className="row settings-row-control"><label className="row__t" htmlFor="voice-language">Language</label><select id="voice-language" value={prefs.language} onChange={e => update({ language: e.target.value })}><option value="">{local ? 'Mac language' : 'Detect automatically'}</option>{Object.entries(languages).map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select></div>
        <FieldRow id="voice-mic" title="Microphone" {...(!devices.length ? { hint: 'Allow microphone access during a test to list inputs.' } : {})}><select id="voice-mic" value={prefs.microphone} onChange={e => update({ microphone: e.target.value })}><option value="">System default</option>{prefs.microphone && !devices.some(i => i.deviceId === prefs.microphone) && <option value={prefs.microphone}>Selected input unavailable</option>}{devices.map((i, idx) => <option value={i.deviceId} key={i.deviceId}>{i.label || 'Microphone ' + (idx + 1)}</option>)}</select></FieldRow>
        <div className="row settings-row-control voice-test"><div className="row__main"><div className="row__t">Test dictation</div><p className="row__s" role="status">{preview || voiceHint(phase) || 'See the result here without changing your chat.'}</p></div><Dictation control={null} onPreview={setPreview} onText={t => { setPreview(t); return '' }} onPhase={setPhase} /></div>
      </>}
    </div>
    {!off && <section className="settings-section-block" aria-labelledby="voice-draft">
      <h3 id="voice-draft" className="row__t settings-section">Dictation</h3>
      <div className="rowlist settings-group">
        <FieldRow id="voice-shortcut" title={`Microphone and ${isMacPlatform() ? '⌘⇧D' : 'Ctrl+Shift+D'}`} hint="Done inserts at the cursor. Esc discards. Send transcribes and submits."><select id="voice-shortcut" value={prefs.shortcut} onChange={e => update({ shortcut: e.target.value as VoicePreferences['shortcut'] })}><option value="auto">Tap or hold</option><option value="hold">Hold to talk</option><option value="toggle">Tap to toggle</option></select></FieldRow>
        <div className="row settings-row-control"><label className="row__t" htmlFor="voice-fillers">Remove English hesitations like “um” and “uh”</label><input type="checkbox" id="voice-fillers" checked={prefs.removeFillers} onChange={e => update({ removeFillers: e.target.checked })} /></div>
        <FieldRow id="voice-dictionary" title="Personal dictionary" hint="One spelling or correction per line, up to 100. Applied locally after transcription." stack><textarea id="voice-dictionary" rows={4} maxLength={4000} spellCheck={false} placeholder={'Xerxes\neasy dell = EasyDeL'} value={prefs.dictionary} onChange={e => update({ dictionary: e.target.value })} /></FieldRow>
      </div>
    </section>}
    {failed && <p role="alert">Couldn’t save your voice preferences on this device.</p>}
  </div>
}
