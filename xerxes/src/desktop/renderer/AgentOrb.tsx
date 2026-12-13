// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { memo, useEffect, useState, type ReactElement } from 'react'
import { MODE_FRAMES, paintFrame, resolvePreset, type ModeKey, type OrbSize, type OrbState } from 'thinking-orbs/engine'
import { XerxesStatusMark, resolveXerxesStatusTone, type XerxesStatusState } from './XerxesSprites.js'

export type { OrbSize, OrbState }
export type AgentOrbState = XerxesStatusState
export type AgentOrbSize = OrbSize | number
export interface OrbOptions { readonly state: OrbState; readonly live: boolean; readonly settleMs?: number | undefined }
export interface AgentOrbProps { readonly state: AgentOrbState; readonly size: AgentOrbSize; readonly live?: boolean; readonly settleMs?: number; readonly className?: string; readonly label?: string }

const ORB_FPS = 30, STILL_TIME = 0.6, FRAME_LOST_MS = 1000
const lightTheme = () => typeof document !== 'undefined' && document.documentElement.getAttribute('data-theme') === 'light'
const reducedMotion = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches

export class OrbEngine {
  readonly #size: OrbSize; readonly #ratio: number; #ctx: CanvasRenderingContext2D | null; #options: OrbOptions; #preset: ReturnType<typeof resolvePreset>; #time = 0; #stateAge = 0; visible = true
  constructor(canvas: HTMLCanvasElement, size: OrbSize, options: OrbOptions, ratio = 1) {
    this.#size = size; this.#ratio = Math.min(Math.max(ratio, 1), 2)
    canvas.width = canvas.height = Math.round(size * this.#ratio)
    this.#ctx = canvas.getContext('2d'); this.#options = options; this.#preset = resolvePreset(options.state, size)
  }
  get mode(): ModeKey { return this.#preset.mode }
  update(options: OrbOptions): void {
    if (options.state !== this.#options.state) { this.#stateAge = 0; this.#preset = resolvePreset(options.state, this.#size) }
    this.#options = options
  }
  wantsFrames(): boolean { return this.visible && this.#options.live && !reducedMotion() && (this.#options.settleMs === undefined || this.#stateAge * 1000 < this.#options.settleMs) }
  step(dt: number): void { this.#time += dt; this.#stateAge += dt; this.paint() }
  paint(): void {
    const ctx = this.#ctx
    if (!ctx) return
    const t = this.#options.live && !reducedMotion() ? this.#time * this.#preset.speed : STILL_TIME
    ctx.setTransform(this.#ratio, 0, 0, this.#ratio, 0, 0); ctx.clearRect(0, 0, this.#size, this.#size)
    paintFrame(ctx, MODE_FRAMES[this.#preset.mode](this.#size, t, this.#preset.opts), !lightTheme())
  }
  dispose(): void { this.#ctx = null }
}

const mounted = new Set<OrbEngine>()
let timer: ReturnType<typeof setTimeout> | undefined, framePending = 0, lastTick = 0
const paused = () => typeof document === 'undefined' || document.hidden || document.documentElement.getAttribute('data-perf-paused') === 'true'
  || document.documentElement.hasAttribute('data-window-unfocused') || document.documentElement.hasAttribute('data-occluded')

function tick(now: number): void {
  framePending = 0
  if (paused()) { lastTick = 0; return }
  const dt = lastTick ? Math.min((now - lastTick) / 1000, 0.1) : 1 / ORB_FPS
  lastTick = now
  for (const engine of mounted) if (engine.wantsFrames()) engine.step(dt)
  wake()
}

export function wake(): void {
  if (framePending && performance.now() - framePending > FRAME_LOST_MS) framePending = 0
  if (timer !== undefined || framePending || paused()) return
  if (![...mounted].some(e => e.wantsFrames())) { lastTick = 0; return }
  timer = setTimeout(() => { timer = undefined; framePending = performance.now(); requestAnimationFrame(tick) }, 1000 / ORB_FPS)
}

export const AgentOrb = memo(function AgentOrb({ state, size, live = true, settleMs, className, label }: AgentOrbProps): ReactElement {
  const [settled, setSettled] = useState(false)
  useEffect(() => {
    setSettled(false)
    if (!live || settleMs === undefined) return
    if (settleMs <= 0) { setSettled(true); return }
    const handle = setTimeout(() => setSettled(true), settleMs)
    return () => clearTimeout(handle)
  }, [state, live, settleMs])
  const isLive = live && !settled
  return <span className={`agent-orb${className ? ` ${className}` : ''}`} data-state={state} data-tone={resolveXerxesStatusTone(state)} data-live={isLive ? 'true' : 'false'} style={{ width: size, height: size }} role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : true}><XerxesStatusMark state={state} size={size} live={isLive} /></span>
})
