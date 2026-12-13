// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useLayoutEffect, useRef, type ReactElement } from 'react'
import type { Recording } from './voiceInput.js'

const bleed = 14, tau = Math.PI * 2
export function voiceContour(width: number, height: number, radius: number) {
  const r = Math.min(radius, width / 2, height / 2), sides = [width - 2 * r, height - 2 * r], points: { x: number; y: number; nx: number; ny: number }[] = []
  let x = r, y = 0
  for (let side = 0; side < 4; side++) {
    const angle = side * Math.PI / 2, dx = Math.cos(angle), dy = Math.sin(angle), len = sides[side % 2]!, steps = Math.ceil(len / 2)
    for (let i = 0; i < steps; i++) points.push({ x: x + i / steps * len * dx, y: y + i / steps * len * dy, nx: dy, ny: -dx })
    const cx = x + len * dx - r * dy, cy = y + len * dy + r * dx, arc = Math.ceil(r * Math.PI / 4)
    for (let i = 0; i < arc; i++) { const a = angle + Math.PI / 2 * i / arc, nx = Math.sin(a), ny = -Math.cos(a); points.push({ x: cx + r * nx, y: cy + r * ny, nx, ny }) }
    x = cx + r * dx; y = cy + r * dy
  }
  return points
}
export function voiceLevel(samples: Float32Array, previous: number, seconds: number): number {
  let sum = 0
  for (const s of samples) sum += s * s
  const target = Math.min(1, Math.sqrt(Math.max(0, Math.sqrt(sum / samples.length) - 0.003) * 15))
  return target + (previous - target) * Math.exp(-seconds / (target > previous ? .036 : .18))
}
function framePainter(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D) {
  const bounds = canvas.getBoundingClientRect(), ratio = Math.min(window.devicePixelRatio || 1, 2), w = bounds.width - 2 * bleed, h = bounds.height - 2 * bleed
  if (w <= 0 || h <= 0) return
  canvas.width = Math.round(bounds.width * ratio); canvas.height = Math.round(bounds.height * ratio); ctx.setTransform(ratio, 0, 0, ratio, bleed * ratio, bleed * ratio)
  const style = getComputedStyle(canvas), radius = parseFloat(style.borderTopLeftRadius) || 18, pts = voiceContour(w, h, radius), base = new Path2D()
  base.roundRect(.5, .5, w - 1, h - 1, radius); ctx.strokeStyle = ctx.fillStyle = style.color; ctx.lineJoin = 'round'
  const strands = Math.max(3, Math.round(pts.length / 150)), span = Math.ceil(pts.length / strands * 1.08)
  const offsets = new Float32Array(span + 1), widths = new Float32Array(span + 1), history = new Float32Array(32)
  let travel = 0, phase = 0
  return (level: number, seconds: number, reduced: boolean) => {
    ctx.clearRect(-bleed, -bleed, bounds.width, bounds.height)
    ctx.globalAlpha = reduced ? .55 + .45 * level : .32 + .3 * level; ctx.lineWidth = 1.15 + level * .7; ctx.stroke(base)
    if (reduced) return
    history.copyWithin(1, 0, history.length - 1); history[0] = level
    travel = (travel + seconds * (16 + level * 92)) % pts.length; phase += seconds * (1.6 + level * 3)
    for (let k = 0; k < strands; k++) {
      const seed = k * 2.4, head = travel + k * pts.length / strands + 7 * Math.sin(phase + seed), first = Math.floor(head), frac = head - first
      for (let i = 0; i <= span; i++) {
        const t = i / span, age = t * 26, a = Math.floor(age), taper = Math.sin(t * Math.PI) * (1.4 - .82 * t)
        const strength = level * .46 + (history[a]! + (history[a + 1]! - history[a]!) * (age - a)) * .54
        const ripple = .5 + .32 * Math.sin(tau * t * 2 - phase + seed) + .18 * Math.sin(tau * t * 4.5 - phase * 1.7)
        widths[i] = taper * (.95 + strength * (1.45 + ripple ** 2 * 6.4))
        offsets[i] = taper * Math.sqrt(strength) * (1.4 + 8.6 * (.5 + .5 * Math.sin(t * 13 - phase * 1.3 + seed + ripple * 2)))
      }
      const ribbon = (inner: number, outer: number, lift: number, opacity: number) => {
        ctx.beginPath()
        for (const rev of [false, true]) for (let j = 0; j <= span; j++) {
          const i = rev ? span - j : j, idx = (first - i + pts.length) % pts.length, p = pts[idx]!, q = pts[(idx + 1) % pts.length]!, d = offsets[i]! * lift + widths[i]! * (rev ? inner : outer)
          ctx.lineTo(p.x + d * p.nx + frac * (q.x - p.x + d * (q.nx - p.nx)), p.y + d * p.ny + frac * (q.y - p.y + d * (q.ny - p.ny)))
        }
        ctx.closePath(); ctx.globalAlpha = opacity; ctx.fill()
      }
      if (level > .04) { ribbon(-.82, 1.16, .15, .12 * level); ribbon(.06, .48, 1, .32 + .6 * level); ribbon(.15, .38, .56, .64 * level) }
      ribbon(-.36, .64, .06, .68 + .32 * level)
    }
  }
}
export function VoiceEdge({ recording }: { recording: Recording }): ReactElement {
  const canvas = useRef<HTMLCanvasElement>(null)
  useLayoutEffect(() => {
    const node = canvas.current, ctx = node?.getContext('2d')
    if (!node || !ctx) return
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)'), samples = new Float32Array(1024)
    let context: AudioContext | undefined, source: MediaStreamAudioSourceNode | undefined, analyser: AnalyserNode | undefined
    try { context = recording.context ?? new AudioContext(); analyser = context.createAnalyser(); analyser.fftSize = samples.length; source = context.createMediaStreamSource(recording.stream); source.connect(analyser) } catch {}
    let paint = framePainter(node, ctx), frame = 0, last = 0, level = 0
    const resize = new ResizeObserver(() => { paint = framePainter(node, ctx) })
    resize.observe(node)
    const draw = (time: number) => { frame = requestAnimationFrame(draw); if (!paint || time - last < (motion.matches ? 200 : 32)) return; const s = Math.min(.08, (time - last) / 1000); last = time; analyser?.getFloatTimeDomainData(samples); level = voiceLevel(samples, level, s); paint(level, s, motion.matches) }
    frame = requestAnimationFrame(draw)
    return () => { cancelAnimationFrame(frame); resize.disconnect(); source?.disconnect(); analyser?.disconnect(); if (!recording.context) void context?.close().catch(() => {}) }
  }, [recording])
  return <span className="voice-edge" aria-hidden="true"><canvas ref={canvas} style={{ inset: -bleed, width: 'calc(100% + ' + bleed * 2 + 'px)', height: 'calc(100% + ' + bleed * 2 + 'px)' }} /></span>
}
