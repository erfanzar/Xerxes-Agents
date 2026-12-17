// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, type ReactElement } from 'react'

import { CANVAS_TO_BALL, displayMeter, easeEnergy, micLevel, ORB_FRAME_MS, orbAnimating, orbFlows, orbGrid, orbLights, orbMotion, smoothMeter, waveBars, type VoiceOrbState } from './voiceOrbMotion.js'

// Desktop orb: one sphere with soft light flowing inside it. No dot grid and nothing outside the glass.
function paintContained(ctx: CanvasRenderingContext2D, phase: VoiceOrbState, time: number, energy: number, speaking: number, rotation: number) {
  const radius = ctx.canvas.width / (2 * CANVAS_TO_BALL), centre = ctx.canvas.width / 2
  ctx.setTransform(radius, 0, 0, radius, centre, centre)
  ctx.clearRect(-CANVAS_TO_BALL, -CANVAS_TO_BALL, 2 * CANVAS_TO_BALL, 2 * CANVAS_TO_BALL)
  ctx.save()
  ctx.beginPath(); ctx.arc(0, 0, 1, 0, 2 * Math.PI); ctx.clip()
  const body = ctx.createLinearGradient(-0.45, -0.65, 0.8, 0.75)
  body.addColorStop(0, 'rgb(14 14 14)'); body.addColorStop(0.78, 'rgb(7 7 7)'); body.addColorStop(1, 'black')
  ctx.fillStyle = body; ctx.fillRect(-1, -1, 2, 2)
  ctx.globalCompositeOperation = 'lighter'
  for (const flow of orbFlows(time, phase, energy, speaking, rotation)) {
    const light = ctx.createRadialGradient(flow.x, flow.y, 0, flow.x, flow.y, flow.r)
    light.addColorStop(0, `rgb(255 255 255 / ${flow.alpha})`); light.addColorStop(0.45, `rgb(255 255 255 / ${flow.alpha * 0.32})`)
    light.addColorStop(1, 'rgb(255 255 255 / 0)')
    ctx.fillStyle = light; ctx.fillRect(-1, -1, 2, 2)
  }
  ctx.globalCompositeOperation = 'source-over'
  // Depth: the lower right falls into shadow, like the glass of the original sphere.
  const depth = ctx.createRadialGradient(-0.3, -0.35, 0.15, 0, 0, 1.05)
  depth.addColorStop(0, 'rgb(0 0 0 / 0)'); depth.addColorStop(0.62, 'rgb(0 0 0 / 0.25)'); depth.addColorStop(1, 'rgb(0 0 0 / 0.8)')
  ctx.fillStyle = depth; ctx.fillRect(-1, -1, 2, 2)
  const rim = ctx.createRadialGradient(0, 0, 0.9, 0, 0, 1)
  rim.addColorStop(0, 'rgb(48 48 48 / 0)'); rim.addColorStop(0.85, 'rgb(48 48 48 / 0.4)'); rim.addColorStop(1, 'rgb(60 60 60 / 0.75)')
  ctx.fillStyle = rim; ctx.fillRect(-1, -1, 2, 2)
  ctx.restore()
  ctx.save()
  ctx.translate(-0.34, -0.55); ctx.rotate(-Math.PI / 6); ctx.scale(0.24, 0.135)
  const glint = ctx.createRadialGradient(0, 0, 0, 0, 0, 1)
  glint.addColorStop(0, 'rgb(255 255 255 / 0.38)'); glint.addColorStop(0.55, 'rgb(255 255 255 / 0.1)'); glint.addColorStop(1, 'rgb(255 255 255 / 0)')
  ctx.fillStyle = glint; ctx.beginPath(); ctx.arc(0, 0, 1, 0, 2 * Math.PI); ctx.fill(); ctx.restore()
}

function paint(ctx: CanvasRenderingContext2D, grid: ReturnType<typeof orbGrid>, phase: VoiceOrbState, time: number, energy: number, speaking: number, rotation: number, level: number, contained: boolean, samples?: Float32Array) {
  if (contained) { paintContained(ctx, phase, time, energy, speaking, rotation); return }
  const radius = ctx.canvas.width / (2 * CANVAS_TO_BALL), centre = ctx.canvas.width / 2
  ctx.setTransform(radius, 0, 0, radius, centre, centre)
  ctx.clearRect(-CANVAS_TO_BALL, -CANVAS_TO_BALL, 2 * CANVAS_TO_BALL, 2 * CANVAS_TO_BALL)
  const disc = () => { ctx.beginPath(); ctx.arc(0, 0, 1, 0, 2 * Math.PI); ctx.fill() }
  const body = ctx.createLinearGradient(-0.45, -0.65, 0.8, 0.75)
  body.addColorStop(0, 'rgb(10 10 10)'); body.addColorStop(0.78, 'rgb(6 6 6)'); body.addColorStop(1, 'black')
  ctx.save()
  if (!contained) {
    ctx.shadowOffsetX = 0.045 * radius; ctx.shadowOffsetY = 0.055 * radius; ctx.shadowBlur = 0.09 * radius
    ctx.shadowColor = 'rgb(0 0 0 / 0.85)'
  }
  ctx.fillStyle = body; disc()
  ctx.restore()
  const rim = ctx.createRadialGradient(0, 0, 0.88, 0, 0, 1)
  const tint = !contained && phase === 'error' ? '226 85 77' : '48 48 48'
  rim.addColorStop(0, `rgb(${tint} / 0)`); rim.addColorStop(0.65, `rgb(${tint} / 0.34)`)
  rim.addColorStop(0.94, `rgb(${tint})`); rim.addColorStop(1, `rgb(${tint} / 0.48)`)
  ctx.fillStyle = rim; disc()
  const shade = ctx.createLinearGradient(-0.7, -0.7, 0.68, 0.66)
  shade.addColorStop(0, 'rgb(6 6 6 / 0)'); shade.addColorStop(0.52, 'rgb(6 6 6 / 0.95)'); shade.addColorStop(1, 'black')
  ctx.fillStyle = shade; disc()

  const lights = orbLights(time, speaking, rotation)
  ctx.fillStyle = 'white'
  for (const dot of grid) {
    // Gather the light towards the centre while working, including when
    // motion is disabled. Neither the grid nor the glass changes size.
    const light = contained && phase === 'working' ? lights(dot.u * 1.45, dot.v * 1.45) : lights(dot.u, dot.v)
    ctx.globalAlpha = dot.edge * Math.min(1, 0.048 + light * (0.25 + energy * 0.75))
    ctx.beginPath(); ctx.arc(dot.x, dot.y, dot.radius * (0.85 + light * 0.15), 0, 2 * Math.PI); ctx.fill()
  }
  ctx.globalAlpha = 1
  ctx.save()
  ctx.translate(-0.34, -0.55); ctx.rotate(-Math.PI / 6); ctx.scale(0.24, 0.135)
  const glint = ctx.createRadialGradient(0, 0, 0, 0, 0, 1)
  glint.addColorStop(0, 'rgb(255 255 255 / 0.45)'); glint.addColorStop(0.55, 'rgb(255 255 255 / 0.13)'); glint.addColorStop(1, 'rgb(255 255 255 / 0)')
  ctx.fillStyle = glint; disc(); ctx.restore()

  if (contained || phase === 'error') return
  const pulse = phase === 'working' ? (1 - Math.cos(time * 4)) / 2 : 0
  for (let i = 0; i < 2; i++) {
    ctx.beginPath(); ctx.arc(0, 0, 1.045 + i * 0.045 + level * (0.08 + i * 0.13) + pulse * 0.025, 0, 2 * Math.PI)
    ctx.strokeStyle = `rgb(255 255 255 / ${0.08 + level * (0.67 - i * 0.18) + pulse * 0.1})`
    ctx.lineWidth = Math.max(0.005, 0.8 / radius) + level * 0.004; ctx.stroke()
  }
  if (level < 0.035 || phase === 'speaking') return
  const count = 80, bars = samples ? waveBars(samples, count) : undefined
  ctx.lineWidth = Math.max(0.009, 1 / radius); ctx.strokeStyle = `rgb(255 255 255 / ${0.22 + 0.72 * level})`; ctx.beginPath()
  for (let i = 0; i < count; i++) {
    const angle = 2 * Math.PI * i / count, x = Math.sin(angle), y = -Math.cos(angle)
    const strength = bars?.[i] ?? (0.4 + 0.28 * Math.sin(angle * 3) + 0.23 * Math.cos(angle * 7))
    const start = 1.06, end = start + level * (0.02 + 0.21 * strength)
    ctx.moveTo(start * x, start * y); ctx.lineTo(end * x, end * y)
  }
  ctx.stroke()
}

export function VoiceOrb({ state, level, readSamples, contained = false }: { state: VoiceOrbState; level: number; readSamples?: () => Float32Array | undefined; contained?: boolean }): ReactElement {
  const canvas = useRef<HTMLCanvasElement>(null), input = useRef({ state, level, readSamples })
  input.current = { state, level, readSamples }
  const wake = useRef<() => void>(() => {})
  useEffect(() => {
    const el = canvas.current, ctx = el?.getContext('2d')
    if (!el || !ctx) return
    const motion = matchMedia('(prefers-reduced-motion: reduce)')
    let frame = 0, last = 0, sampledAt = 0, meter = 0, time = 0, energy = 0.05, speaking = 0, rotation = 0, grid = orbGrid(el.clientWidth / CANVAS_TO_BALL)
    let intersecting = true, sized = el.clientWidth > 0, lastDisplay = -1, lastPhase: VoiceOrbState | undefined
    const visibleStyle = () => el.checkVisibility?.({ checkVisibilityCSS: true, checkOpacity: true }) ?? getComputedStyle(el).visibility === 'visible'
    let styleVisible = visibleStyle()
    const hidden = () => !sized || !intersecting || !styleVisible || document.hidden || document.documentElement.hasAttribute('data-occluded')
    const tick = (now: number) => {
      frame = 0
      if (hidden()) return
      const { state, level, readSamples } = input.current
      const working = contained && state === 'working'
      const samples = !working && state !== 'error' && state !== 'speaking' ? readSamples?.() : undefined
      const targetLevel = working ? 0 : samples ? micLevel(samples) : Math.max(0, Math.min(1, level))
      meter = sampledAt && !working ? smoothMeter(meter, targetLevel, Math.max(0, now - sampledAt) / 1000) : targetLevel
      sampledAt = now
      const animate = orbAnimating(state, document.hidden, motion.matches)
      if (!last || now - last >= (motion.matches ? 160 : ORB_FRAME_MS) - 0.01) {
        const dt = last ? Math.min(0.1, (now - last) / 1000) : 0
        const display = displayMeter(meter, motion.matches), target = orbMotion(state, display)
        energy = last && animate ? easeEnergy(energy, target.energy, dt) : target.energy
        const band = state === 'speaking' ? 1 : 0
        speaking = last && animate ? easeEnergy(speaking, band, dt) : band
        if (animate) {
          const step = dt * target.speed * (contained ? 0.6 : 1) * Math.PI / 180
          time += step
          if (state === 'working') rotation += step * 0.35
        }
        if (animate || display !== lastDisplay || lastPhase !== state || !last || (samples && !motion.matches && display > 0.035)) {
          paint(ctx, grid, state, time, energy, speaking, rotation, display, contained, motion.matches ? undefined : samples)
          lastDisplay = display; lastPhase = state
        }
        last = now
      } else {
        frame = requestAnimationFrame(tick)
        return
      }
      if (animate || (!working && state !== 'error' && ((state !== 'speaking' && readSamples) || Math.abs(targetLevel - meter) > 0.001))) frame = requestAnimationFrame(tick)
    }
    const schedule = () => {
      if (!frame && !hidden()) frame = requestAnimationFrame(tick)
    }
    const resume = () => { cancelAnimationFrame(frame); frame = last = sampledAt = 0; schedule() }
    const resize = new ResizeObserver(() => {
      const size = Math.round(el.clientWidth * Math.min(2, devicePixelRatio))
      sized = size > 0
      if (sized) { el.width = el.height = size; grid = orbGrid(el.clientWidth / CANVAS_TO_BALL) }
      resume()
    })
    resize.observe(el)
    const intersection = new IntersectionObserver(entries => { intersecting = entries[0]?.isIntersecting === true; resume() })
    intersection.observe(el)
    document.addEventListener('visibilitychange', resume); motion.addEventListener('change', resume)
    const visibility = new MutationObserver(records => {
      const visible = visibleStyle()
      if (visible !== styleVisible || records.some(record => record.attributeName === 'data-occluded')) { styleVisible = visible; resume() }
    })
    for (let ancestor: Element | null = el; ancestor; ancestor = ancestor.parentElement) {
      visibility.observe(ancestor, { attributes: true, attributeFilter: ['class', 'style', 'hidden', 'data-occluded'] })
    }
    wake.current = schedule
    resume()
    return () => {
      visibility.disconnect(); intersection.disconnect(); resize.disconnect(); cancelAnimationFrame(frame); wake.current = () => {}
      document.removeEventListener('visibilitychange', resume); motion.removeEventListener('change', resume)
    }
  }, [contained])
  useEffect(() => { wake.current() }, [state, level, readSamples])
  return <canvas aria-hidden="true" data-voice-orb={state} ref={canvas} style={{ width: '100%', aspectRatio: '1', display: 'block' }} />
}
