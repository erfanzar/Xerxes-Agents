// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useLayoutEffect, useRef, type ReactElement } from 'react'
import { createPortal } from 'react-dom'
import { AnimatedEdge } from './DecisionEdge.js'
import type { Recording } from './voiceInput.js'

export function voiceLevel(samples: Float32Array, previous: number, seconds: number): number {
  let sum = 0
  for (const s of samples) sum += s * s
  const target = Math.min(1, Math.sqrt(Math.max(0, Math.sqrt(sum / samples.length) - 0.003) * 15))
  return target + (previous - target) * Math.exp(-seconds / (target > previous ? .036 : .18))
}

// One analyser drives both the microphone and the edge of the active composer.
export function VoiceMeter({ recording, host }: { recording: Recording; host?: Element | null }): ReactElement {
  const meter = useRef<HTMLSpanElement>(null), volume = useRef(0)
  useLayoutEffect(() => {
    const node = meter.current
    if (!node || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const samples = new Float32Array(1024)
    let context: AudioContext | undefined, source: MediaStreamAudioSourceNode | undefined, analyser: AnalyserNode | undefined
    let frame = 0, last = 0, level = 0
    const draw = (time: number) => {
      frame = requestAnimationFrame(draw)
      if (!analyser || time - last < 40) return
      analyser.getFloatTimeDomainData(samples)
      level = voiceLevel(samples, level, (time - last) / 1000)
      volume.current = level
      last = time
      node.style.transform = 'scale(' + (.72 + level * .33) + ')'
    }
    try {
      context = recording.context ?? new AudioContext()
      analyser = context.createAnalyser()
      analyser.fftSize = samples.length
      source = context.createMediaStreamSource(recording.stream)
      source.connect(analyser)
      frame = requestAnimationFrame(draw)
    } catch { /* The checkmark still indicates recording when metering is unavailable. */ }
    return () => {
      cancelAnimationFrame(frame)
      source?.disconnect()
      analyser?.disconnect()
      if (!recording.context) void context?.close().catch(() => {})
    }
  }, [recording])
  return <>
    <span className="voice-meter" ref={meter} aria-hidden="true" />
    {host && createPortal(<AnimatedEdge voice={volume} />, host)}
  </>
}
