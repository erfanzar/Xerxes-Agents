// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createContext, useContext, useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import { VoiceOrb } from '../../client/VoiceOrb.js'
import { micLevel } from '../../client/voiceOrbMotion.js'
import { tierDownloadBytes } from '../../client/voiceModelManifest.js'
import { isPlainObject } from '../../client/wireSchema.js'
import { browserCallModels, browserCallOutput } from '../../mobile/voice/call/browser.js'
import { CallEngine, STREAM_NOTICES } from '../../mobile/voice/call/engine.js'
import { CallLanguageError } from '../../mobile/voice/call/protocol.js'
import { browserLiveCaptureDeps } from '../../mobile/voice/liveCapture.js'
import { voiceViewOf, type VoiceView } from '../voiceView.js'
import { handsFreeCommand, screenScope, voiceControl, type WakeName, type WakeWord } from '../wake.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { isVscodeHost } from './host.js'
import { Icon } from './Icon.js'
import { createLocalSuperagentSession, type LocalDaemonBridge } from './localSuperagentClient.js'
import { phononSpeech, selectedSpeaker } from './phononSpeech.js'
import { replySpeaker } from '../main/phononManifest.js'
import { store } from './store.js'
import { cleanTranscript, preferencesKey, readVoicePreferences, saveVoicePreferences, speechPcm, voiceChange } from './voiceInput.js'
import { listenForWake } from './wakeWord.js'
import { HeadsetOnlyError, wakeCapture } from './wakeInput.js'
import { connectChatVoice, connectVoice, createCallCaptions, voiceChatProblem, voiceChatTarget, voiceOrbInput, type VoiceChat } from './voiceSession.js'

const mb = (n: number) => Math.round(n / 1e6)
type Wake = { token: number; background: boolean; name: WakeName; heard: WakeWord }
type Destination = { bridge: LocalDaemonBridge; wake?: Wake } | { chat: VoiceChat | string }
const StartVoice = createContext<((destination: Destination) => void) | null>(null)
export const LiveVoiceActive = createContext(false)
type WakeLabel = 'Listening' | 'Off' | 'Mic error' | 'Storage error' | 'In call' | 'Headset only'
export const WakeStatus = createContext<WakeLabel>('Off')
const Stage = createContext<{ target: 'supervisor' | 'chat'; mount(node: HTMLDivElement | null): void; requests: ReactNode } | null>(null)
export const useVoiceTarget = () => useContext(Stage)?.target
export const SHOW_VOICE_CHAT = 'xerxes:show-voice-chat'

/** Only the visible, pinned chat mounts a slot. The engine is owned by the
 * shell, never by the slot, so changing pages cannot restart capture. */
export function VoiceSurface({ children }: { children?: ReactNode }): ReactElement | null {
  const stage = useContext(Stage)
  if (!stage) return null
  return <section className="voice-surface" aria-label="Live voice">
    <div className="voice-surface__slot" ref={stage.mount} />
    <div className="voice-surface__requests">{children}{stage.requests}</div>
  </section>
}

/** The shell stays mounted across page and thread changes. Keep the call's
 * local Xerxes subscription independent of the page's selected Satrap. */
export function LiveVoiceHost({ children, requests }: { children: ReactNode; requests?: ReactNode }): ReactElement {
  const [destination, setDestination] = useState<Destination>()
  const [mirror, setMirror] = useState<VoiceView | 'hands-free' | null>(null)
  const background = !!(destination && 'bridge' in destination && destination.wake?.background)
  const [slot, mount] = useState<HTMLDivElement | null>(null), [ready, setReady] = useState(false)
  const navigate = useDesktopNavigation()
  const exit = () => { setReady(false); setDestination(undefined) }
  const show = useRef<(target?: Destination) => void>(() => {})
  show.current = (target = destination) => {
    if (!target || ('bridge' in target && target.wake?.background)) return
    if ('bridge' in target) {
      navigate('xerxes')
      window.dispatchEvent(new Event(SHOW_VOICE_CHAT))
    } else { store.setTab('activity'); navigate(null) }
  }
  useEffect(() => {
    const { voice, onVoiceView } = window.xerxes
    if (isVscodeHost() || !onVoiceView || !voice) return
    let current = true
    const off = onVoiceView(view => {
      if (view === 'reset-wake') return
      current = false
      if (view === 'end') exit()
      else if (view === 'show') show.current()
      else setMirror(view)
    })
    void voice('call-view', { current: true }).then(view => {
      if (current) setMirror(view === 'hands-free' ? view : voiceViewOf(view))
    }).catch(() => { /* An older host has no workspace mirror. */ })
    return () => { current = false; off() }
  }, [])
  useEffect(() => {
    store.setVoiceMirror(!!mirror && mirror !== 'hands-free')
    return () => store.setVoiceMirror(false)
  }, [!!mirror, mirror === 'hands-free'])
  const active = !!(destination || mirror)
  const [{ wake, backgroundWake = false, wakeName = 'Artemis' }, setWake] = useState(readVoicePreferences)
  const [dictating, setDictating] = useState(false)
  useEffect(() => {
    const { voice, onArtemis, superagentCall: call, onSuperagentEvent: onEvent } = window.xerxes
    if (isVscodeHost() || !voice || !onArtemis) return
    let current = true
    const off = onArtemis(command => {
      if (command.kind !== 'voice') return
      const accept = !!call && !!onEvent && !active && !dictating
      void voice('artemis-voice', { requestId: command.requestId, accept }).then(ok => {
        if (!current || ok !== true || !accept || !call || !onEvent) return
        const target = { bridge: { call, onEvent } }
        store.closeSettings(); setDestination(target); show.current(target)
      }).catch(() => { /* Host times out the pending request in the launcher. */ })
    })
    void voice('artemis-ready').catch(() => { /* Older hosts have no launcher. */ })
    return () => { current = false; off() }
  }, [active, dictating])
  const [wakeStatus, setWakeStatus] = useState<WakeLabel>('Off')
  useEffect(() => {
    const refresh = (event: Event) => {
      if (!(event instanceof StorageEvent) || !event.key || event.key === preferencesKey) setWake(readVoicePreferences())
    }
    const start = () => setDictating(true), stop = () => setDictating(false)
    window.addEventListener(voiceChange, refresh); window.addEventListener('storage', refresh)
    window.addEventListener('xerxes:dictation-start', start); window.addEventListener('xerxes:dictation-end', stop)
    return () => {
      window.removeEventListener(voiceChange, refresh); window.removeEventListener('storage', refresh)
      window.removeEventListener('xerxes:dictation-start', start); window.removeEventListener('xerxes:dictation-end', stop)
    }
  }, [])
  useEffect(() => {
    setWakeStatus('Off')
    if (!wake || active || dictating || isVscodeHost()) return
    const { voice, superagentCall: call, onSuperagentEvent: onEvent } = window.xerxes
    const live = browserLiveCaptureDeps(new URL('./voice-worklet.js', location.href).href)
    if (!voice || !call || !onEvent || !live) { setWakeStatus('Mic error'); return }
    // Never hold a Bluetooth headset mic open: macOS would drop the headphones to low-quality call audio.
    const capture = wakeCapture(live, () => navigator.mediaDevices.enumerateDevices(), () => readVoicePreferences().microphone)
    let disposed = false, probing = false, retryAfter = 0, generation = 0, matched = false
    let token: number | undefined
    const failed = (error?: unknown) => {
      retryAfter = Date.now() + 15000
      if (error instanceof HeadsetOnlyError) { if (!disposed) setWakeStatus('Headset only'); return }
      if (!disposed) setWakeStatus('Mic error'); console.warn('Wake word paused. Check microphone access and on-device English Speech.')
    }
    const listener = listenForWake(capture, async clip => {
      const words = await voice('wake-recognize', { token, bytes: speechPcm(clip) })
      return typeof words === 'string' ? words : ''
    }, heard => {
      const prefs = readVoicePreferences()
      if (!disposed && token !== undefined && prefs.wake && prefs.backgroundWake === backgroundWake && prefs.wakeName === wakeName) {
        matched = true
        const target = { bridge: { call, onEvent }, wake: { token, background: backgroundWake, name: wakeName, heard } }
        setDestination(current => current ?? target)
      }
    }, failed, open => { if (!disposed) setWakeStatus(open ? 'Listening' : 'Off') }, wakeName)
    const release = (id: number) => { void voice('wake-state', { release: id }).catch(() => { /* Host closing. */ }) }
    const pause = () => {
      generation++; listener.enable(false)
      if (token !== undefined && !matched) release(token)
      token = undefined
    }
    const sync = async () => {
      if (disposed || matched || probing || Date.now() < retryAfter) return
      const current = generation
      probing = true
      try {
        const eligible = await voice('wake-state', { background: backgroundWake, name: wakeName })
        if (matched) return
        if (disposed || current !== generation) { if (typeof eligible === 'number') release(eligible); return }
        if (typeof eligible !== 'number') {
          pause()
          if (eligible === 'permission') setWakeStatus('Mic error')
          if (eligible === 'storage') setWakeStatus('Storage error')
          return
        }
        if (token !== undefined && eligible !== token) listener.enable(false)
        token = eligible; listener.enable(true)
      } catch { pause(); failed() } finally { probing = false }
    }
    const restart = () => { pause(); retryAfter = 0; void sync() }
    const off = window.xerxes.onVoiceView?.(event => { if (event === 'reset-wake') pause() })
    navigator.mediaDevices.addEventListener('devicechange', restart)
    window.addEventListener('pageshow', restart)
    const timer = setInterval(sync, 1500); void sync()
    return () => {
      disposed = true; clearInterval(timer); off?.(); pause()
      navigator.mediaDevices.removeEventListener('devicechange', restart)
      window.removeEventListener('pageshow', restart)
    }
  }, [wake, backgroundWake, wakeName, active, dictating])
  return <StartVoice.Provider value={active ? null : target => { setDestination(target); show.current(target) }}>
    <Stage.Provider value={destination && ready && !background ? { target: 'bridge' in destination ? 'supervisor' : 'chat', mount, requests } : null}>
      <LiveVoiceActive.Provider value={active}><WakeStatus.Provider value={background || mirror === 'hands-free' ? 'In call' : wakeStatus}>{children}</WakeStatus.Provider></LiveVoiceActive.Provider>
    </Stage.Provider>
    {destination ? <LiveVoice destination={destination} exit={exit} slot={slot} setReady={setReady} returnTo={() => show.current()} />
      : mirror && mirror !== 'hands-free' && createPortal(<VoiceStage {...mirror} returnTo={() => { void window.xerxes.voice?.('call-view', { show: true }) }} />, document.body)}
  </StartVoice.Provider>
}

type StageControls = { returnTo(): void } | { exit(): void; toggleMute(): void; muted: boolean; locked?: boolean }
export function VoiceStage(props: VoiceView & StageControls & { readSamples?: () => Float32Array | undefined }): ReactElement {
  const { state, level, readSamples } = props
  const orb = <VoiceOrb contained state={state} level={level} {...(readSamples ? { readSamples } : {})} />
  if ('returnTo' in props) return <div className="live-voice-edge">
    <button className="live-voice live-voice--corner" type="button" title="Return to live voice" aria-label="Return to live voice" onClick={props.returnTo}>{orb}</button>
  </div>
  const label = props.muted ? 'Unmute microphone' : 'Mute microphone'
  return <div className="voice-stage">
    <div className="voice-stage__orb">{orb}</div>
    <div className="voice-stage__controls">
      <button className="voice-stage__mute" type="button" aria-label={label} title={label} aria-pressed={props.muted} disabled={props.locked} onClick={props.toggleMute}>
        <Icon name="mic" size={22} />
      </button>
      <button className="live-voice__end" type="button" aria-label="End live voice" title="End live voice (Esc)" onClick={props.exit}>
        <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M1 14.8C1 11.6 6 8 12 8s11 3.6 11 6.8c0 .7-.5 1.2-1.2 1.2h-4.1c-.7 0-1.2-.5-1.2-1.2v-2.4a15 15 0 0 0-9 0v2.4c0 .7-.5 1.2-1.2 1.2H2.2c-.7 0-1.2-.5-1.2-1.2Z" /></svg>
      </button>
    </div>
  </div>
}

function LiveVoice({ destination, exit, slot, setReady, returnTo }: {
  destination: Destination; exit(): void; slot: HTMLDivElement | null; setReady(ready: boolean): void; returnTo(): void
}): ReactElement | null {
  const wake = 'bridge' in destination ? destination.wake : undefined
  const background = wake?.background === true
  const [notice, setNotice] = useState('Checking local English voice models…')
  const [error, setError] = useState(''), [orb, setOrb] = useState<VoiceView>()
  const [muted, setMuted] = useState(false), [locked, setLocked] = useState(false)
  const control = useRef<CallEngine | undefined>(undefined)
  const latest = useRef<{ samples: Float32Array; at: number } | undefined>(undefined)
  const readSamples = () => latest.current && performance.now() - latest.current.at < 140 ? latest.current.samples : undefined
  useEffect(() => {
    if (background || (orb && !slot)) return
    const escape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || event.isComposing || event.repeat ||
          document.querySelector('dialog[open],[role="dialog"][aria-modal="true"],[role="menu"]')) return
      event.preventDefault(); event.stopPropagation(); exit()
    }
    document.addEventListener('keydown', escape)
    return () => document.removeEventListener('keydown', escape)
  }, [background, !!orb, slot, exit])
  useEffect(() => {
    let closed = false, entered = false, working = false, failed = false
    let engine: CallEngine | undefined, link: ReturnType<typeof connectVoice | typeof connectChatVoice> | undefined
    let unsubscribe: (() => void) | undefined, unwatch: (() => void) | undefined, unpin: (() => void) | undefined
    let poll: ReturnType<typeof setInterval> | undefined, reset: ReturnType<typeof setTimeout> | undefined
    let fallback: SpeechSynthesisUtterance | undefined
    const voice = window.xerxes.voice
    // A wake word picks its reply voice; other calls keep the speaker chosen in Settings.
    const speaker = () => replySpeaker(wake?.heard, selectedSpeaker())
    const session = 'bridge' in destination ? createLocalSuperagentSession(destination.bridge) : undefined
    const chat = 'chat' in destination ? destination.chat : undefined
    let sent: VoiceView | undefined, lastSent = 0
    let idle: ReturnType<typeof setTimeout> | undefined
    const end = () => { if (!closed) { cleanup(); exit() } }
    const scopeChanged = () => {
      const prefs = readVoicePreferences()
      return !prefs.wake || !prefs.backgroundWake || prefs.wakeName !== wake?.name
    }
    const checkScope = () => { if (background && scopeChanged()) end() }
    // Captions go only to the floating hands-free panel, never to other workspace views.
    const captions = background && readVoicePreferences().overlayCaptions === true
    let looking = ''
    const panelCaptions = createCallCaptions()
    const captionOf = () => {
      const steps = session?.getSnapshot().hub.supervisor.steps ?? []
      const running = [...steps].reverse().find(step => step.state === 'running' && step.kind === 'tool')
      return panelCaptions.caption(engine!.getSnapshot(), looking ? `Review ${looking} before sharing` : running ? running.text || running.tool || 'Working' : '')
    }
    const paint = () => {
      if (closed || !entered || !engine) return
      const next = voiceOrbInput(engine.getSnapshot(), working, failed)
      // The canvas reads raw frames directly. Only phase and playback need
      // React updates, never each individual microphone fluctuation.
      const level = next.state === 'speaking' ? next.level : 0
      if (!background) setOrb(old => old?.state === next.state && old.level === level ? old : { state: next.state, level })
      if (background && sent?.state !== next.state) {
        clearTimeout(idle)
        // Meter noise cannot extend the follow-up window. Bound stuck setup or model work too.
        idle = setTimeout(end, next.state === 'idle' ? 20_000 : 120_000)
      }
      // The display-only window and workspace mirrors receive scalar levels only.
      if (window.xerxes.onVoiceView && (sent?.state !== next.state ||
          ((background || document.documentElement.hasAttribute('data-occluded')) && performance.now() - lastSent >= 60))) {
        sent = next; lastSent = performance.now()
        const samples = readSamples()
        const view = samples && next.state !== 'speaking' && next.state !== 'error' ? { ...next, level: micLevel(samples) } : next
        void voice?.('call-view', { orb: view, ...(captions ? { caption: captionOf() } : {}) }).then(ok => { if (background && ok !== true) end() }).catch(() => { if (background) end() })
      }
    }
    const inputLost = () => {
      if (closed) return
      clearTimeout(reset); failed = true; paint()
      reset = setTimeout(() => { failed = false; paint() }, 4200)
    }
    const fail = (text: string, outputFailed = false) => {
      if (closed) return
      if (outputFailed) {
        if (background) { end(); return }
        setLocked(true)
        clearTimeout(reset); failed = true; paint()
        // No PCM is available for echo rejection on this last-resort path.
        if (engine && !engine.getSnapshot().muted) engine.mute(true)
        // If a worker or capture failed we can only use an installed voice.
        const local = window.speechSynthesis?.getVoices().find(v => v.localService && /^en(?:-|$)/iu.test(v.lang))
        if (local && !fallback) {
          fallback = new SpeechSynthesisUtterance(text); fallback.voice = local
          window.speechSynthesis.speak(fallback)
        }
      } else {
        inputLost(); engine?.announce(text)
      }
    }
    const cleanup = () => {
      if (closed) return
      closed = true; clearInterval(poll); clearTimeout(reset); clearTimeout(idle)
      window.removeEventListener('storage', checkScope); window.removeEventListener(voiceChange, checkScope)
      control.current = undefined; latest.current = undefined
      unsubscribe?.(); unwatch?.(); link?.close(); engine?.hangup(); session?.dispose(); unpin?.()
      if (fallback) window.speechSynthesis.cancel()
      void voice?.('call-view', { active: false }).catch(() => { /* Window closed. */ })
    }
    const stop = (message: string) => {
      if (closed) return
      if (background) { end(); return }
      cleanup()
      setReady(false); setOrb(undefined); setError(message)
    }
    // Keep new replies that arrive during local model preparation. The
    // pending callback still suppresses cards resolved before playback.
    const buffered: { text: string; pending?: () => boolean }[] = []
    const sink = {
      speak(text: string, pending?: () => boolean) {
        if (entered) engine?.announce(text, pending)
        else buffered.push(pending ? { text, pending } : { text })
      },
      interrupt: () => engine?.interrupt(),
      error: fail, inputLost, stop,
      working: (busy: boolean) => { if (working !== busy) { working = busy; paint() } },
    }
    const start = async () => {
      if (typeof chat === 'string') throw new Error(chat)
      if (chat) {
        const problem = voiceChatProblem(chat, store.getSnapshot())
        if (problem) throw new Error(problem)
        unpin = store.pinVoiceChat()
      }
      if (!voice) throw new Error('Live voice needs the matching desktop runtime.')
      if (background) {
        window.addEventListener('storage', checkScope); window.addEventListener(voiceChange, checkScope)
        if (scopeChanged()) { end(); return }
        idle = setTimeout(end, 120_000)
      }
      const active = await voice('call-view', { active: true, ...wake, orb: { state: 'working', level: 0 }, ...(captions ? { captions: true } : {}) })
      if (closed) return
      if (active !== true) throw new Error('End the other live voice session before starting one here.')
      if (wake && !background) returnTo()
      if (chat) {
        link = connectChatVoice(chat, store, window.xerxes, sink)
        if (closed) return
      }
      if (session) {
        await session.open()
        if (closed) return
        const snap = session.getSnapshot()
        if (snap.hub.supervisor.phase === 'error') throw new Error(snap.hub.supervisor.error || 'Could not connect to Superagent.')
        if (snap.hub.supervisorConfig.status !== 'configured') throw new Error('Choose a model for Superagent before starting live voice.')
        if (!snap.liveVoice) throw new Error('Live voice needs the matching desktop runtime. Restart the runtime and try again.')
      }
      const capture = browserLiveCaptureDeps(new URL('./voice-worklet.js', location.href).href)
      if (!capture) throw new Error('A microphone and audio playback are required for live voice.')
      poll = setInterval(() => {
        void voice('call-progress').then(p => {
          if (!closed && poll && isPlainObject(p) && typeof p.loaded === 'number') {
            setNotice(`Downloading and verifying local voice files… ${mb(p.loaded)} of ${mb(typeof p.total === 'number' ? p.total : tierDownloadBytes('standard'))} MB`)
          }
        }).catch(() => { /* The preparation request reports the terminal error. */ })
      }, 250)
      let native = false, phonon = false, recognitionOnly = false
      let voiceEngine = 'fallback', voiceReason: string | undefined, noSpeech: string | undefined
      try {
        const ready = await voice('call-prepare', { speaker: speaker() })
        native = isPlainObject(ready) && ready.native === true
        phonon = isPlainObject(ready) && ready.phonon === true
        recognitionOnly = isPlainObject(ready) && ready.recognitionOnly === true
        if (isPlainObject(ready) && typeof ready.engine === 'string') voiceEngine = ready.engine
        if (isPlainObject(ready) && typeof ready.reason === 'string') voiceReason = ready.reason
        if (isPlainObject(ready) && typeof ready.error === 'string') noSpeech = ready.error
      }
      catch { throw new Error('Local voice models are missing or could not be verified. Check your connection and free space, then try again.') }
      finally { clearInterval(poll); poll = undefined }
      if (closed) return
      if (noSpeech !== undefined) throw new Error(noSpeech)
      // Never hide a degraded voice: say which engine speaks and why.
      if (voiceEngine !== 'phonon') console.warn(`Live voice is using the ${voiceEngine} voice. ${voiceReason ?? ''}`.trim())
      setNotice(voiceEngine === 'phonon'
        ? 'Starting local speech… Allow microphone access if prompted.'
        : `Starting local speech with the ${voiceEngine === 'apple' ? 'Apple' : 'basic fallback'} voice (${voiceReason ?? 'Phonon voice unavailable.'}) Allow microphone access if prompted.`)
      engine = new CallEngine({
        capture: { async open(signal) {
          const stream = await capture.open(signal)
          if (background && (closed || scopeChanged())) { stream.close(); throw new Error('Background wake stopped.') }
          return { ...stream, onFrame(send) {
            stream.onFrame(samples => {
              if (!closed && !signal.aborted && !engine?.getSnapshot().muted) {
                latest.current = { samples, at: performance.now() }
                if ((background || document.documentElement.hasAttribute('data-occluded')) && performance.now() - lastSent >= 60) paint()
              }
              send(samples)
            })
          } }
        } }, output: browserCallOutput,
        models() {
          // The same Built-In ASR as dictation. When it fails, the call says so and stops.
          const transcribe = async (samples: Float32Array, signal: AbortSignal): Promise<string> => {
            signal.throwIfAborted()
            const heard = await voice('call-transcribe', { bytes: speechPcm(samples) })
            signal.throwIfAborted()
            if (typeof heard === 'string') return heard
            throw isPlainObject(heard) && typeof heard.otherLanguage === 'string' ? new CallLanguageError(heard.otherLanguage) : new Error('Built-In ASR did not answer.')
          }
          const local = browserCallModels({ transcribe }, location.href, recognitionOnly)
          const synthesize = async (text: string, signal: AbortSignal) => {
            if (native) {
              signal.throwIfAborted()
              const pcm = await voice('call-synthesize', { text }).catch(() => null)
              signal.throwIfAborted()
              if (isPlainObject(pcm) && pcm.samples instanceof Float32Array && typeof pcm.sampleRate === 'number') {
                return { samples: pcm.samples, sampleRate: pcm.sampleRate }
              }
              native = false
            }
            return local.synthesize(text, signal)
          }
          return { ...local, synthesize, ...(phonon ? { streamSpeech: phononSpeech(voice, synthesize, speaker) } : {}) }
        },
        conversational: !!session,
        stream: {
          transcript: text => {
            if (closed) return
            if (background) {
              if (scopeChanged()) { end(); return }
              const command = handsFreeCommand(text)
              if (command === 'ignore') return
              if (command !== 'send') {
                if (command === 'mute') {
                  // Background wake keeps its own setting, so turning wake back on restores it.
                  try { saveVoicePreferences({ ...readVoicePreferences(), wake: false }) }
                  catch {
                    console.warn('Wake paused for this run. Could not save mute in Voice settings.')
                    void voice('wake-state', { muteFailed: true }).catch(() => { /* Host closing. */ })
                  }
                }
                end()
                return
              }
            } else {
              // Standalone controls take the End and Mute button paths and never reach the model.
              const control = voiceControl(text)
              if (control === 'end') { end(); return }
              if (control) {
                // A muted engine drops microphone frames, so a spoken unmute can only
                // arrive while already listening. It is swallowed rather than sent.
                if (control === 'mute' && !engine?.getSnapshot().muted) engine?.mute(true)
                return
              }
            }
            const words = cleanTranscript(text, readVoicePreferences())
            panelCaptions.sent(words)
            link?.transcript(words)
          }, interrupted: () => link?.interrupted(), failed: reason => link?.failed(reason),
        },
      })
      await engine.start('standard')
      if (closed) return
      const call = engine.getSnapshot()
      if (call.phase !== 'listening') {
        if (call.error?.includes('denied')) throw new Error('Microphone access denied. Allow Xerxes Agents in your system microphone settings and try again.')
        throw new Error('The microphone or local speech models could not start. Check your input device and try again.')
      }
      entered = true; control.current = engine
      if (!background) { store.showInteraction(); setReady(true) }
      unsubscribe = engine.subscribe(() => {
        const { phase, endReason, error, muted } = engine!.getSnapshot()
        if (background && (muted || phase === 'error' || endReason)) { end(); return }
        setMuted(muted)
        if (muted) latest.current = undefined
        if (phase === 'error' || endReason) { setLocked(true); link?.close() }
        if (endReason === STREAM_NOTICES.stopped) {
          clearTimeout(reset); failed = true; paint()
        } else if (phase === 'error' || endReason) fail(error === STREAM_NOTICES.stopped ? error : 'Voice stopped. Close the orb and try again.', true)
        else paint()
      })
      for (const { text, pending } of buffered) engine.announce(text, pending)
      buffered.length = 0
      if (session) {
        const look = async (text: string) => {
          const scope = screenScope(text)
          if (!scope) return undefined
          if (!readVoicePreferences().screenLook) return { error: 'Screen sharing is off. You can enable it in Voice settings.' }
          if (looking) return { error: 'Finish the open preview first.' }
          looking = scope; sent = undefined; paint()
          const shot = await voice('screen-look', { scope }).catch(() => null).finally(() => { looking = ''; sent = undefined; paint() })
          if (isPlainObject(shot) && typeof shot.id === 'string' && !readVoicePreferences().screenLook) {
            await window.xerxes.superagentCall?.('superagent.discard', { id: shot.id })
            return { error: 'Screen sharing is off.' }
          }
          if (isPlainObject(shot) && shot.ok === true && typeof shot.id === 'string') return { id: shot.id }
          return { error: isPlainObject(shot) && typeof shot.error === 'string' ? shot.error : 'I could not look at the screen.' }
        }
        const supervisor = link = connectVoice(session, sink, background, look, {
          async local(text) {
            const result = await voice('artemis-local', { text })
            return typeof result === 'string' ? result : 'Check Xerxes for the result.'
          },
          interrupt() { void voice('artemis-interrupt').catch(() => { if (!closed) fail('Could not close the preview. Check Xerxes.') }) },
          async discard(id) { await window.xerxes.superagentCall?.('superagent.discard', { id }) },
        })
        const approvals = () => {
          const { approval, waitingInteractions } = store.getSnapshot()
          // A question can be in front of a permission in the desktop queue.
          supervisor.approval(approval?.id ?? waitingInteractions?.find(item => 'id' in item)?.id)
        }
        unwatch = store.subscribe(approvals); approvals()
      }
      paint()
    }
    void start().catch((e: unknown) => {
      if (closed) return
      stop(e instanceof Error ? e.message : 'Could not start live voice.')
    })
    return cleanup
  }, [destination])
  if (background) return null
  if (orb) return slot ? createPortal(<VoiceStage {...orb} readSamples={readSamples} exit={exit} muted={muted} locked={locked}
    toggleMute={() => control.current?.mute(!muted)} />, slot)
    : createPortal(<VoiceStage {...orb} readSamples={readSamples} returnTo={returnTo} />, document.body)
  return createPortal(<section className="live-voice live-voice--setup" aria-label="Live voice" data-error={error ? '' : undefined}>
    <div className="live-voice__mark" aria-hidden="true">{error ? <span className="live-voice__alert">!</span> : <VoiceOrb contained state="working" level={0} />}</div>
    <div className="live-voice__copy">
      <strong>{error ? 'Live voice stopped' : 'Starting live voice'}</strong>
      <p role={error ? 'alert' : 'status'}>{error || notice}</p>
      {!error && <span className="live-voice__progress" aria-hidden="true"><span /></span>}
    </div>
    <button className="live-voice__cancel" type="button" onClick={exit}>{error ? 'Close' : 'Cancel'}</button>
  </section>, document.body)
}

export function LiveVoiceButton({ bridge, disabled }: { bridge?: LocalDaemonBridge; disabled: boolean }): ReactElement {
  const start = useContext(StartVoice)
  const label = bridge ? 'Start live voice' : 'Start live voice in this chat'
  return <button className={bridge ? 'xpill' : 'cchip composer__icon'} type="button" disabled={disabled || !start}
    onClick={() => start?.(bridge ? { bridge } : { chat: voiceChatTarget(store.getSnapshot()) })} title={label} aria-label={label}>
    <svg width={bridge ? 14 : 16} height={bridge ? 14 : 16} viewBox="0 0 16 16" aria-hidden="true" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round">
      <path d="M2 7v2M5 4v8M8 2v12M11 5v6M14 7v2" />
    </svg>{bridge && <span className="xpill__name">Live voice</span>}
  </button>
}
