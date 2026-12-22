// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'

import { ClientError, ConfigurationError } from '../../core/errors.js'
import { sniffImageMediaType } from '../../core/multimodal.js'
import { isRecord } from '../../core/parse.js'
import type { JsonObject, JsonValue } from '../../types/toolCalls.js'
import { appKey, assertLiveElements, InputRefused, inputOutcome, matchesLocalConfirm, targetRefusal, type InputBinding, type InputTarget } from './inputSafety.js'

const MAX_CAPTURE_DIMENSION = 100_000, MAX_CAPTURE_ELEMENTS = 10_000, MAX_PNG_BASE64_CHARACTERS = 32 * 1024 * 1024
const SUPPORTED_MEDIA = new Set(['image/gif', 'image/jpeg', 'image/png', 'image/webp'])
const BASE64_RE = /^[A-Za-z0-9+/]*={0,2}$/

export type ComputerCaptureMode = 'ax' | 'som' | 'vision'
export type ComputerMouseButton = 'left' | 'middle' | 'right'
export interface UIElement {
  readonly app?: string; readonly attributes?: JsonObject; readonly bounds?: readonly [number, number, number, number]
  readonly index: number; readonly label?: string; readonly pid?: number; readonly role: string; readonly windowId?: number
}
export interface CaptureResult {
  /** Port-only alias resolved from the running process, not copied into the observation. */
  readonly resolvedAlias?: string
  readonly app?: string; readonly backend?: string; readonly elements?: readonly UIElement[]; readonly height: number
  readonly mediaType?: string; readonly mode: ComputerCaptureMode; readonly pngB64?: string; readonly pngBytesLength?: number
  readonly warning?: string; readonly width: number; readonly windowTitle?: string
}
export interface ActionResult {
  readonly action: string; readonly capture?: CaptureResult; readonly message?: string; readonly meta?: JsonObject; readonly ok: boolean
  readonly dispatch?: 'acknowledged' | 'unknown'; readonly outcome?: 'verified' | 'unknown'
}
export interface CaptureRequest { readonly app?: string; readonly mode: ComputerCaptureMode }
export interface ClickRequest { readonly button: ComputerMouseButton; readonly captureAfter: boolean; readonly clickCount: number; readonly element?: number; readonly x?: number; readonly y?: number }
export interface DragRequest { readonly captureAfter: boolean; readonly endElement?: number; readonly endX?: number; readonly endY?: number; readonly startElement?: number; readonly startX?: number; readonly startY?: number }
export interface ScrollRequest { readonly captureAfter: boolean; readonly dx: number; readonly dy: number; readonly element?: number; readonly x?: number; readonly y?: number }
export interface TextRequest { readonly captureAfter: boolean; readonly element?: number; readonly text: string }
export interface KeyRequest { readonly captureAfter: boolean; readonly key: string }
export interface SetValueRequest { readonly captureAfter: boolean; readonly element?: number; readonly value: string }
export interface MouseMoveRequest { readonly captureAfter: boolean; readonly x: number; readonly y: number }
export interface ComputerUseSessionOptions { readonly port?: ComputerUsePort; readonly inputActivity?: () => string; readonly lastHidEventAt?: (type: number) => number }
type SecondaryClick = Omit<ClickRequest, 'button' | 'clickCount'>

export interface ComputerUsePort {
  /** Refresh only previously requested AX handles, or check the window without capturing pixels. */
  preflight?(request: InputTarget, signal?: AbortSignal): Promise<CaptureResult | undefined>
  windowStamp?(signal?: AbortSignal): Promise<string>
  capture(request: CaptureRequest, signal?: AbortSignal): CaptureResult | Promise<CaptureResult>
  click(request: ClickRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  cursorPosition?(signal?: AbortSignal): ActionResult | Promise<ActionResult>
  doubleClick(request: SecondaryClick, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  drag(request: DragRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  focusApp(app: string, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  isAvailable(signal?: AbortSignal): boolean | Promise<boolean>
  key(request: KeyRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  listApps(signal?: AbortSignal): ActionResult | Promise<ActionResult>
  middleClick(request: SecondaryClick, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  mouseMove?(request: MouseMoveRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  rightClick(request: SecondaryClick, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  scroll(request: ScrollRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  setValue(request: SetValueRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  start?(signal?: AbortSignal): void | Promise<void>
  stop?(signal?: AbortSignal): void | Promise<void>
  tripleClick?(request: SecondaryClick, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  type(request: TextRequest, signal?: AbortSignal): ActionResult | Promise<ActionResult>
  wait(ms: number, signal?: AbortSignal): ActionResult | Promise<ActionResult>
}
export interface ComputerUseBackend extends ComputerUsePort {}

export class ComputerUseUnavailableError extends ClientError {
  constructor(message: string, cause: unknown = undefined) { super('computer_use', message, cause) }
}

/** Serialized lifecycle and validation boundary around a configured desktop port. */
export class ComputerUseSession {
  private operationTail: Promise<void> = Promise.resolve()
  private port: ComputerUsePort | undefined
  private started = false

  private readonly activity: (() => string) | undefined
  private readonly lastHidEventAt: ComputerUseSessionOptions['lastHidEventAt']
  private decision: { capture: CaptureResult; activity: string; window: string | undefined } | undefined
  private lifetime = new AbortController()

  constructor(options: ComputerUseSessionOptions = {}) {
    this.port = options.port; this.activity = options.inputActivity; this.lastHidEventAt = options.lastHidEventAt
  }

  setPort(port: ComputerUsePort | undefined): void {
    if (this.started) throw new ConfigurationError('computerUse.port', 'cannot replace a started ComputerUsePort; stop it first')
    this.port = port
  }

  async isAvailable(signal?: AbortSignal): Promise<boolean> { return this.port !== undefined && Boolean(await this.port.isAvailable(signal)) }
  async start(signal?: AbortSignal): Promise<void> { await this.exclusive(async () => { await this.requireStartedPort(signal) }) }
  async stop(signal?: AbortSignal): Promise<void> {
    this.lifetime.abort(); this.decision = undefined
    this.lifetime = new AbortController()
    await this.exclusive(async () => { if (!this.started || this.port === undefined) return; try { await this.port.stop?.(signal) } finally { this.started = false } })
  }
  capture(request: CaptureRequest, signal?: AbortSignal): Promise<CaptureResult> {
    const active = this.activeSignal(signal)
    return this.exclusive(async () => {
      this.decision = undefined
      active.throwIfAborted()
      const port = await this.requireStartedPort(active), activity = this.sampleActivity()
      const window = this.activity && request.mode !== 'ax' ? await port.windowStamp?.(active) : undefined
      active.throwIfAborted()
      const raw = await port.capture(request, active)
      const capture = normalizeCaptureResult(raw)
      active.throwIfAborted()
      if (request.mode !== capture.mode) throw err('Unexpected capture mode')
      if (request.app !== undefined && (!capture.app?.trim() || ![capture.app, raw.resolvedAlias].some(name =>
        typeof name === 'string' && appKey(name) === appKey(request.app ?? '')))) {
        throw targetRefusal(request.app, capture.app || 'no verified app identity')
      }
      const { pngB64, ...state } = capture
      const snapshot = Object.freeze(state)
      if (this.activity || request.mode === 'ax') this.decision = { capture: snapshot, activity, window }
      return request.mode === 'ax' ? snapshot : capture
    })
  }
  click(request: ClickRequest, signal?: AbortSignal, binding?: InputBinding): Promise<ActionResult> { return this.input('click', request, signal, (p, s) => p.click(request, s), binding) }
  doubleClick(request: SecondaryClick, signal?: AbortSignal): Promise<ActionResult> { return this.input('double_click', request, signal, (p, s) => p.doubleClick(request, s)) }
  rightClick(request: SecondaryClick, signal?: AbortSignal): Promise<ActionResult> { return this.input('right_click', request, signal, (p, s) => p.rightClick(request, s)) }
  middleClick(request: SecondaryClick, signal?: AbortSignal): Promise<ActionResult> { return this.input('middle_click', request, signal, (p, s) => p.middleClick(request, s)) }
  tripleClick(request: SecondaryClick, signal?: AbortSignal): Promise<ActionResult> { return this.input('triple_click', request, signal, (p, s) => p.tripleClick?.(request, s)) }
  mouseMove(request: MouseMoveRequest, signal?: AbortSignal): Promise<ActionResult> { return this.input('mouse_move', request, signal, (p, s) => p.mouseMove?.(request, s)) }
  cursorPosition(signal?: AbortSignal): Promise<ActionResult> { return this.optAction('cursor_position', signal, p => p.cursorPosition?.(signal)) }
  drag(request: DragRequest, signal?: AbortSignal): Promise<ActionResult> { return this.input('drag', request, signal, (p, s) => p.drag(request, s)) }
  scroll(request: ScrollRequest, signal?: AbortSignal, binding?: InputBinding): Promise<ActionResult> { return this.input('scroll', request, signal, (p, s) => p.scroll(request, s), binding) }
  type(request: TextRequest, signal?: AbortSignal, binding?: InputBinding): Promise<ActionResult> { return this.input('type', request, signal, (p, s) => p.type(request, s), binding) }
  key(request: KeyRequest, signal?: AbortSignal): Promise<ActionResult> { return this.input('key', request, signal, (p, s) => p.key(request, s)) }
  setValue(request: SetValueRequest, signal?: AbortSignal): Promise<ActionResult> { return this.input('set_value', request, signal, (p, s) => p.setValue(request, s)) }
  wait(ms: number, signal?: AbortSignal): Promise<ActionResult> { return this.action('wait', signal, p => p.wait(ms, signal)) }
  listApps(signal?: AbortSignal): Promise<ActionResult> { return this.action('list_apps', signal, p => p.listApps(signal)) }
  focusApp(app: string, signal?: AbortSignal): Promise<ActionResult> { return this.input('focus_app', {}, signal, (p, s) => p.focusApp(app, s)) }

  private activeSignal(signal?: AbortSignal): AbortSignal {
    return signal ? AbortSignal.any([signal, this.lifetime.signal]) : this.lifetime.signal
  }

  /** Local approval may explain a single click only for a revalidated element, never global input. */
  confirmedElement(localConfirmAt: number, check: () => void): InputBinding {
    const capture = this.decision?.capture
    if (!capture?.app) throw new InputRefused('No app-bound observation')
    return { capture, localConfirmAt, check }
  }

  private sampleActivity(): string {
    if (!this.activity) return ''
    const stamp = this.activity()
    if (!stamp) throw new InputRefused('Native input activity unavailable')
    return stamp
  }

  private input(action: string, request: InputTarget, signal: AbortSignal | undefined,
    invoke: (p: ComputerUsePort, s: AbortSignal) => ActionResult | Promise<ActionResult> | undefined, binding?: InputBinding): Promise<ActionResult> {
    const active = this.activeSignal(signal), prior = this.decision
    return this.exclusive(async () => {
      const guarded = this.activity !== undefined || binding !== undefined
      if (guarded && (!prior || prior !== this.decision || (binding && binding.capture !== prior.capture))) throw new InputRefused('No current decision')
      this.decision = undefined // consume before any await, including failed or cancelled checks
      active.throwIfAborted()
      const port = await this.requireStartedPort(active)
      const readTarget = async () => {
        const live = port.preflight ? await port.preflight(request, active)
          : binding && prior?.capture.app ? await port.capture({ mode: 'ax', app: prior.capture.app }, active) : undefined
        if (live && live.mode !== 'ax') throw new InputRefused('Unexpected target check mode')
        return live ? normalizeCaptureResult(live) : undefined
      }
      if (guarded && prior) {
        try {
          active.throwIfAborted(); binding?.check()
          const activity = this.sampleActivity()
          if (activity !== prior.activity && !(binding?.localConfirmAt !== undefined && this.lastHidEventAt
            && matchesLocalConfirm(prior.activity, activity, binding.localConfirmAt, this.lastHidEventAt))) {
            throw new InputRefused('Native mouse or keyboard activity changed')
          }
          if (port.windowStamp && (!prior.window || prior.window !== await port.windowStamp(active))) throw new InputRefused('Window changed')
          const live = await readTarget()
          if (live) assertLiveElements(prior.capture, live, request)
          else if (request.element !== undefined || request.startElement !== undefined || request.endElement !== undefined) throw new InputRefused('No live AX target')
          active.throwIfAborted(); binding?.check()
          if (this.sampleActivity() !== activity) throw new InputRefused('Native mouse or keyboard activity changed')
        } catch (error) {
          if (binding && active.aborted) throw new InputRefused('Cancelled during preflight')
          throw error
        }
      }
      active.throwIfAborted()
      const pending = invoke(port, active)
      if (pending === undefined) throw new ComputerUseUnavailableError(`configured ComputerUsePort does not support ${action}`)
      const result = normalizeActionResult(await pending, action)
      active.throwIfAborted()
      if (!guarded || !prior) return result
      let after = request.captureAfter ? result.capture : undefined
      if (result.ok && !request.captureAfter && request.element !== undefined && prior.capture.mode !== 'vision') {
        // One private, same-window AX check only. Never return it as an
        // observation, arm a second input, or fall back to a pixel capture.
        try {
          binding?.check()
          // Start a new baseline only after the driver has returned; never
          // infer takeover from a counter delta across our own dispatch.
          const activity = this.sampleActivity()
          after = await readTarget()
          binding?.check()
          if (activity !== this.sampleActivity()) after = undefined
        } catch {
          // A missing/stale target or lost consent *after* dispatch is not a refusal.
          after = undefined
        }
        active.throwIfAborted()
      }
      return inputOutcome(result, prior.capture, request, after)
    })
  }

  private action(expected: string, signal: AbortSignal | undefined, invoke: (p: ComputerUsePort) => ActionResult | Promise<ActionResult>): Promise<ActionResult> {
    return this.exclusive(async () => normalizeActionResult(await invoke(await this.requireStartedPort(signal)), expected))
  }
  private optAction(expected: string, signal: AbortSignal | undefined, invoke: (p: ComputerUsePort) => ActionResult | Promise<ActionResult> | undefined): Promise<ActionResult> {
    return this.action(expected, signal, p => { const r = invoke(p); if (r === undefined) throw new ComputerUseUnavailableError(`configured ComputerUsePort does not support ${expected}`); return r })
  }

  private async requireStartedPort(signal: AbortSignal | undefined): Promise<ComputerUsePort> {
    const port = this.port
    if (port === undefined) throw new ComputerUseUnavailableError('no ComputerUsePort is configured; inject a privileged desktop backend before registering computer_use')
    let available: boolean
    try { available = Boolean(await port.isAvailable(signal)) }
    catch (error) { if (error instanceof ComputerUseUnavailableError) throw error; throw new ComputerUseUnavailableError('configured ComputerUsePort could not determine availability', error) }
    if (!available) throw new ComputerUseUnavailableError('configured ComputerUsePort is unavailable on this host')
    if (!this.started) {
      try { await port.start?.(signal) }
      catch (error) { if (error instanceof ComputerUseUnavailableError) throw error; throw new ComputerUseUnavailableError('configured ComputerUsePort could not start', error) }
      this.started = true
    }
    return port
  }

  private async exclusive<T>(operation: () => Promise<T>): Promise<T> {
    const previous = this.operationTail
    let release: (() => void) | undefined
    const current = new Promise<void>(resolve => { release = resolve })
    this.operationTail = current
    await previous
    try { return await operation() }
    finally { release?.(); if (this.operationTail === current) this.operationTail = Promise.resolve() }
  }
}

const err = (msg: string): ClientError => new ClientError('computer_use', msg)

export function normalizeCaptureResult(source: CaptureResult): CaptureResult {
  if (!isRecord(source)) throw err('ComputerUsePort returned an invalid capture result')
  if (source.mode !== 'som' && source.mode !== 'vision' && source.mode !== 'ax') throw err('ComputerUsePort returned an invalid capture mode')
  const pngB64 = source.pngB64 === undefined ? undefined : pngBase64(source.pngB64)
  const pngBytesLength = source.pngBytesLength === undefined ? undefined : nonNegInt(source.pngBytesLength, 'capture png byte length')
  if (pngBytesLength !== undefined && pngBytesLength > MAX_PNG_BASE64_CHARACTERS) throw err('ComputerUsePort returned an oversized screenshot byte length')
  const mediaType = pngB64 === undefined ? undefined : captureMediaType(source.mediaType, pngB64)
  const app = source.app === undefined ? undefined : portStr(source.app, 'capture app')
  const backend = source.backend === undefined ? undefined : portStr(source.backend, 'capture backend')
  const windowTitle = source.windowTitle === undefined ? undefined : portStr(source.windowTitle, 'capture window title')
  const warning = source.warning === undefined ? undefined : portStr(source.warning, 'capture warning')
  return Object.freeze({
    mode: source.mode, width: captureDim(source.width, 'capture width'), height: captureDim(source.height, 'capture height'),
    ...(pngB64 === undefined ? {} : { pngB64 }), ...(pngBytesLength === undefined ? {} : { pngBytesLength }), ...(mediaType === undefined ? {} : { mediaType }),
    elements: Object.freeze(source.elements === undefined ? [] : normalizeElements(source.elements)),
    ...(app === undefined ? {} : { app }), ...(backend === undefined ? {} : { backend }),
    ...(windowTitle === undefined ? {} : { windowTitle }), ...(warning === undefined ? {} : { warning }),
  })
}

export function normalizeActionResult(source: ActionResult, expectedAction?: string): ActionResult {
  if (!isRecord(source) || typeof source.ok !== 'boolean') throw err('ComputerUsePort returned an invalid action result')
  const action = portNonBlank(source.action, 'action name')
  if (expectedAction !== undefined && action !== expectedAction) throw err(`ComputerUsePort reported action ${action} while ${expectedAction} was requested`)
  const capture = source.capture === undefined ? undefined : normalizeCaptureResult(source.capture)
  return Object.freeze({
    ok: source.ok, action, message: source.message === undefined ? '' : portStr(source.message, 'action message'),
    meta: source.meta === undefined ? {} : jsonObj(source.meta, 'action metadata'), ...(capture === undefined ? {} : { capture }),
  })
}

function normalizeElements(source: readonly UIElement[]): UIElement[] {
  if (!Array.isArray(source)) throw err('ComputerUsePort capture elements must be an array')
  if (source.length > MAX_CAPTURE_ELEMENTS) throw err('ComputerUsePort returned too many capture elements')
  const seen = new Set<number>()
  return source.map((el, i) => {
    if (!isRecord(el)) throw err(`ComputerUsePort returned an invalid capture element at index ${i}`)
    const idx = intVal(el.index, 'element index')
    if (idx < 1) throw err('ComputerUsePort returned a non-positive element index')
    if (seen.has(idx)) throw err(`ComputerUsePort returned duplicate element index ${idx}`)
    seen.add(idx)
    const bounds = el.bounds === undefined ? undefined : normalizeBounds(el.bounds)
    const label = el.label === undefined ? undefined : portStr(el.label, 'element label')
    const app = el.app === undefined ? undefined : portStr(el.app, 'element app')
    const pid = el.pid === undefined ? undefined : nonNegInt(el.pid, 'element pid')
    const windowId = el.windowId === undefined ? undefined : nonNegInt(el.windowId, 'element window id')
    const attributes = el.attributes === undefined ? undefined : jsonObj(el.attributes, 'element attributes')
    return Object.freeze({
      index: idx, role: portNonBlank(el.role, 'element role'),
      ...(label === undefined ? {} : { label }), ...(bounds === undefined ? {} : { bounds }), ...(app === undefined ? {} : { app }),
      ...(pid === undefined ? {} : { pid }), ...(windowId === undefined ? {} : { windowId }), ...(attributes === undefined ? {} : { attributes }),
    })
  })
}

function normalizeBounds(source: unknown): readonly [number, number, number, number] {
  if (!Array.isArray(source) || source.length !== 4) throw err('ComputerUsePort element bounds must contain x, y, width, and height')
  const [x, y, w, h] = source.map((v, i) => intVal(v, `element bounds[${i}]`))
  if (x === undefined || y === undefined || w === undefined || h === undefined || w < 0 || h < 0) throw err('ComputerUsePort returned invalid element bounds')
  return Object.freeze([x, y, w, h])
}

function captureDim(v: unknown, label: string): number { const n = nonNegInt(v, label); if (n > MAX_CAPTURE_DIMENSION) throw err(`ComputerUsePort returned an oversized ${label}`); return n }
function nonNegInt(v: unknown, label: string): number { const n = intVal(v, label); if (n < 0) throw err(`ComputerUsePort returned a negative ${label}`); return n }
function intVal(v: unknown, label: string): number { if (typeof v !== 'number' || !Number.isSafeInteger(v)) throw err(`ComputerUsePort returned an invalid ${label}`); return v }
function portStr(v: unknown, label: string): string { if (typeof v !== 'string') throw err(`ComputerUsePort returned an invalid ${label}`); return v }
function portNonBlank(v: unknown, label: string): string { const s = portStr(v, label).trim(); if (!s) throw err(`ComputerUsePort returned an empty ${label}`); return s }

function pngBase64(v: unknown): string {
  const b64 = portNonBlank(v, 'PNG base64 data')
  if (b64.length > MAX_PNG_BASE64_CHARACTERS || b64.length % 4 === 1 || !BASE64_RE.test(b64)) throw err('ComputerUsePort returned invalid or oversized PNG base64 data')
  return b64
}

function captureMediaType(declared: unknown, base64: string): string {
  const declaredType = declared === undefined ? undefined : portStr(declared, 'capture media type').toLowerCase()
  if (declaredType !== undefined && !SUPPORTED_MEDIA.has(declaredType)) throw err('ComputerUsePort returned an unsupported capture media type')
  let sniffed: string | undefined
  try { sniffed = sniffImageMediaType(new Uint8Array(Buffer.from(base64.slice(0, 32), 'base64'))) } catch { sniffed = undefined }
  if (sniffed === undefined) throw err('ComputerUsePort returned screenshot bytes that are not a recognized image format')
  if (declaredType !== undefined && declaredType !== sniffed) throw err('ComputerUsePort capture media type does not match the screenshot bytes')
  return declaredType ?? sniffed
}

function jsonObj(v: unknown, label: string): JsonObject {
  if (!isRecord(v) || !Object.values(v).every(isJsonVal)) throw err(`ComputerUsePort returned invalid ${label}`)
  return Object.freeze({ ...v } as JsonObject)
}
function isJsonVal(v: unknown): v is JsonValue {
  if (v === null || typeof v === 'boolean' || typeof v === 'string') return true
  if (typeof v === 'number') return Number.isFinite(v)
  return Array.isArray(v) ? v.every(isJsonVal) : isRecord(v) && Object.values(v).every(isJsonVal)
}
