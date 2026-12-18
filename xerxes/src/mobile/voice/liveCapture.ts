// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { classifyMediaError, MicrophoneError } from './capture.js'

export type CaptureInterruption = 'paused' | 'resumed' | 'lost'
export interface LiveCapture {
  readonly sampleRate: number
  /** The opened input's label; empty when the browser hides it. */
  readonly label?: string
  onFrame(listener: (samples: Float32Array) => void): void
  onInterruption?(listener: (event: CaptureInterruption) => void): void
  resume?(): Promise<boolean>
  close(): void
}
/** `input` opens that exact device; omitted, the system default input. */
export interface LiveCaptureDeps { open(signal: AbortSignal, input?: string): Promise<LiveCapture> }

export const LIVE_WORKLET_URL = '/voice-worklet.js'
const PROCESSOR = 'xerxes-pcm-capture'

export function browserLiveCaptureDeps(workletUrl: string = LIVE_WORKLET_URL): LiveCaptureDeps | undefined {
  if (typeof navigator === 'undefined' || typeof AudioContext === 'undefined' || typeof AudioWorkletNode === 'undefined') return undefined
  const devices = (navigator as Navigator & { mediaDevices?: MediaDevices }).mediaDevices
  if (devices === undefined || typeof devices.getUserMedia !== 'function') return undefined
  return {
    async open(signal, input) {
      let context: AudioContext, resumed: Promise<void>, stream: MediaStream | undefined, closed = false
      try { context = new AudioContext() } catch (e) { throw new MicrophoneError('unavailable', 'Microphone audio could not initialize.', e) }
      try { resumed = context.resume().catch(() => undefined) } catch { resumed = Promise.resolve() }
      const closeAll = (): void => {
        if (closed) return; closed = true
        signal.removeEventListener('abort', closeAll)
        for (const t of stream?.getTracks() ?? []) t.stop()
        void context.close().catch(() => undefined)
      }
      signal.addEventListener('abort', closeAll, { once: true })
      try { stream = await devices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true, ...(input === undefined ? {} : { deviceId: { exact: input } }) } }) }
      catch (e) { closeAll(); throw classifyMediaError(e) }
      if (signal.aborted || closed) { for (const t of stream.getTracks()) t.stop(); closeAll(); throw new MicrophoneError('cancelled', 'The live session was cancelled.') }
      try {
        await context.audioWorklet.addModule(workletUrl)
        if (signal.aborted) throw new MicrophoneError('cancelled', 'The live session was cancelled.')
        await resumed
        if (context.state !== 'running') await context.resume()
        if (context.state !== 'running') throw new MicrophoneError('unavailable', 'The browser blocked microphone audio. Tap Start again to allow it.')
        if (signal.aborted) throw new MicrophoneError('cancelled', 'The live session was cancelled.')
        const source = context.createMediaStreamSource(stream)
        const node = new AudioWorkletNode(context, PROCESSOR, { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1 })
        const mute = context.createGain(); mute.gain.value = 0
        source.connect(node); node.connect(mute); mute.connect(context.destination)
        let listener: ((samples: Float32Array) => void) | undefined, interrupted: ((event: CaptureInterruption) => void) | undefined
        node.port.onmessage = event => { if (event.data instanceof Float32Array) listener?.(event.data) }
        const tracks = stream.getAudioTracks?.() ?? stream.getTracks()
        const report = (event: CaptureInterruption): void => { if (!closed) interrupted?.(event) }
        const tryResume = async (): Promise<boolean> => {
          if (closed || tracks.some(t => t.readyState === 'ended')) return false
          if (context.state !== 'running') { try { await context.resume() } catch { /* reported below */ } }
          return !closed && context.state === 'running' && !tracks.some(t => t.muted)
        }
        const onState = (): void => {
          if (closed) return
          const st: string = context.state
          if (st === 'running') report('resumed')
          else if (st === 'closed') report('lost')
          else void tryResume().then(ok => report(ok ? 'resumed' : 'paused'))
        }
        const onEnded = (): void => report('lost'), onMute = (): void => report('paused'), onUnmute = (): void => report('resumed')
        context.addEventListener?.('statechange', onState)
        for (const t of tracks) { t.addEventListener?.('ended', onEnded); t.addEventListener?.('mute', onMute); t.addEventListener?.('unmute', onUnmute) }
        return {
          sampleRate: context.sampleRate, label: tracks[0]?.label ?? '', onFrame: next => { listener = next }, onInterruption: next => { interrupted = next }, resume: tryResume,
          close: () => {
            listener = interrupted = undefined; node.port.onmessage = null
            context.removeEventListener?.('statechange', onState)
            for (const t of tracks) { t.removeEventListener?.('ended', onEnded); t.removeEventListener?.('mute', onMute); t.removeEventListener?.('unmute', onUnmute) }
            try { source.disconnect() } catch { /* disconnected */ }
            closeAll()
          },
        }
      } catch (e) {
        closeAll()
        if (signal.aborted) throw new MicrophoneError('cancelled', 'The live session was cancelled.')
        if (e instanceof MicrophoneError) throw e
        throw new MicrophoneError('unavailable', 'Live voice could not start on this browser.', e)
      }
    },
  }
}
