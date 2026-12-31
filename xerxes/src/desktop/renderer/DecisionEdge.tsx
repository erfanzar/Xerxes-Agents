// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useLayoutEffect, useRef, type ReactElement, type RefObject } from 'react'
import { isVscodeHost } from './host.js'
import { isPerfPaused, subscribeDocumentTheme, subscribePerfPaused } from './pageVisibility.js'

const bleed = 14, tau = Math.PI * 2
export function decisionContour(width: number, height: number, radius: number) {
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
function framePainter(canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D) {
  const width = canvas.clientWidth, height = canvas.clientHeight, w = width - 2 * bleed, h = height - 2 * bleed
  if (w <= 0 || h <= 0) return
  const ratio = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(2_000_000 / (width * height)), 8192 / Math.max(width, height))
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); ctx.setTransform(ratio, 0, 0, ratio, bleed * ratio, bleed * ratio)
  const style = getComputedStyle(canvas.parentElement ?? canvas), radius = parseFloat(style.borderTopLeftRadius) || 0, pts = decisionContour(w, h, radius), base = new Path2D()
  base.roundRect(.5, .5, w - 1, h - 1, radius); ctx.strokeStyle = ctx.fillStyle = style.color; ctx.lineJoin = 'round'
  const strands = Math.max(3, Math.round(pts.length / 150)), span = Math.ceil(pts.length / strands * 1.08)
  const offsets = new Float32Array(span + 1), widths = new Float32Array(span + 1)
  let travel = 0, phase = 0
  return (level: number, seconds: number, reduced: boolean) => {
    ctx.clearRect(-bleed, -bleed, width, height)
    ctx.globalAlpha = reduced ? .55 + .45 * level : .20 + .24 * level; ctx.lineWidth = 1.15 + level * .7; ctx.stroke(base)
    if (reduced) return
    travel = (travel + seconds * (13 + level * 62)) % pts.length; phase += seconds * (.9 + level * 2)
    for (let k = 0; k < strands; k++) {
      const seed = k * 2.4, head = travel + k * pts.length / strands + 7 * Math.sin(phase + seed), first = Math.floor(head), frac = head - first
      for (let i = 0; i <= span; i++) {
        const t = i / span, taper = Math.sin(t * Math.PI) * (1.4 - .82 * t)
        const strength = level * (.88 + .12 * Math.sin(seed + phase - t * 5))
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

// A waiting decision pulses on its own. Recording uses the live microphone level.
export function AnimatedEdge({ voice }: { voice?: RefObject<number> }): ReactElement {
  const canvas = useRef<HTMLCanvasElement>(null)
  useLayoutEffect(() => {
    const node = canvas.current, ctx = node?.getContext('2d')
    if (!node || !ctx) return
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)')
    let visible = false, frame = 0, last = 0, elapsed = 0
    let paint: ReturnType<typeof framePainter>
    const draw = (time: number) => {
      frame = requestAnimationFrame(draw)
      if (time - last < 1000 / 30 - 1) return
      const seconds = Math.min(.08, (time - last) / 1000)
      elapsed += seconds
      last = time
      const pulse = .42 + .12 * Math.sin(elapsed * 1.65) + .05 * Math.sin(elapsed * 3.8)
      paint?.(voice ? .12 + voice.current * .88 : pulse, seconds, false)
    }
    const sync = () => {
      cancelAnimationFrame(frame)
      if (!visible || !paint) return
      paint(.42, 0, motion.matches)
      if (!motion.matches && !isPerfPaused()) {
        last = performance.now()
        frame = requestAnimationFrame(draw)
      }
    }
    const refresh = () => {
      paint = visible ? framePainter(node, ctx) : undefined
      sync()
    }
    const resize = new ResizeObserver(refresh)
    const intersection = new IntersectionObserver(([entry]) => {
      visible = Boolean(entry?.isIntersecting)
      refresh()
    })
    resize.observe(node)
    intersection.observe(node)
    const stopPause = subscribePerfPaused(sync), stopTheme = subscribeDocumentTheme(refresh)
    motion.addEventListener('change', sync)
    return () => {
      cancelAnimationFrame(frame)
      resize.disconnect()
      intersection.disconnect()
      stopPause()
      stopTheme()
      motion.removeEventListener('change', sync)
    }
  }, [voice])
  const size = 'calc(100% + ' + bleed * 2 + 'px)'
  return <span className={voice ? 'voice-edge' : 'decision-edge'} aria-hidden="true"><canvas ref={canvas} style={{ inset: -bleed, width: size, height: size }} /></span>
}

/** Marks the card that is waiting on the user. The desktop draws a plain edge in CSS; only the editor panel keeps the inked one. */
export function DecisionEdge(): ReactElement { return isVscodeHost() ? <AnimatedEdge /> : <span className="decision-edge" aria-hidden="true" /> }
