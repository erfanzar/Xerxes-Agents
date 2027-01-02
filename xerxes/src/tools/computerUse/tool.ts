// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../../core/errors.js'
import { isRecord } from '../../core/parse.js'
import type { ToolExecutionContext, ToolRegistry } from '../../executors/toolRegistry.js'
import type { ComputerUseGate } from '../../streaming/permissions.js'
import type { JsonObject } from '../../types/toolCalls.js'
import { optionalBoolean, optionalInteger } from '../inputs.js'
import { ComputerUseSession, ComputerUseUnavailableError, type ActionResult, type CaptureResult } from './backend.js'
import { protectedField, type InputBinding } from './inputSafety.js'
import { COMPUTER_USE_DEFINITION } from './schema.js'

const DEFAULT_CAPTURE_MODE = 'som', DEFAULT_MAX_ELEMENTS = 100, DEFAULT_WAIT_MS = 1_000
const MAX_COORDINATE = 100_000, MAX_ELEMENTS = 1_000, MAX_SCROLL_DELTA = 100_000, MAX_WAIT_MS = 300_000
const TEXT_PAGE_SIZE = 4_096

const CLICK_FIELDS = ['action', 'element', 'x', 'y', 'capture_after'] as const
const ACTION_FIELDS = {
  capture: ['action', 'mode', 'app', 'window', 'max_elements', 'element', 'text_offset'],
  click: CLICK_FIELDS, double_click: CLICK_FIELDS, triple_click: CLICK_FIELDS, right_click: CLICK_FIELDS, middle_click: CLICK_FIELDS,
  mouse_move: ['action', 'x', 'y', 'capture_after'],
  cursor_position: ['action'],
  drag: ['action', 'start_element', 'start_x', 'start_y', 'end_element', 'end_x', 'end_y', 'capture_after'],
  scroll: ['action', 'element', 'x', 'y', 'dx', 'dy', 'capture_after'],
  type: ['action', 'text', 'element', 'capture_after'],
  key: ['action', 'key', 'capture_after'],
  set_value: ['action', 'element', 'value', 'capture_after'],
  wait: ['action', 'ms'],
  list_apps: ['action'],
  focus_app: ['action', 'app', 'window'],
} as const

type ComputerUseAction = keyof typeof ACTION_FIELDS
const capturedEpoch = new WeakMap<ComputerUseSession, number>()
const activeChecks = new WeakMap<ComputerUseSession, () => boolean>()

/** Both computer_use and Superagent drive the same host. Bind one live check for the entire step. */
export async function withActiveScreenConsent<T>(session: ComputerUseSession, allowed: () => boolean, run: (current: () => boolean) => Promise<T>): Promise<T> {
  if (activeChecks.has(session)) throw new ComputerUseUnavailableError('Screen control already has a pending action')
  // Best-effort capture_after and outcome checks can catch driver errors. Once
  // authority is lost, neither later calls nor the result may leave this action.
  let revoked = false
  const current = (): boolean => {
    if (revoked) return false
    try { revoked = !allowed() }
    catch (error) { revoked = true; throw error }
    return !revoked
  }
  activeChecks.set(session, current)
  try { return await run(current) } finally { activeChecks.delete(session) }
}

/** Recheck before each native driver call, including follow-ups within a single action. */
export function checkActiveScreenConsent(session: ComputerUseSession): void {
  if (activeChecks.get(session)?.() === false) throw new ComputerUseUnavailableError('Screen control consent changed; result withheld, outcome unknown. Do not retry.')
}
const ACTIONS = Object.keys(ACTION_FIELDS) as ComputerUseAction[]
const ACTION_FIELD_SETS: ReadonlyMap<string, ReadonlySet<string>> = new Map(
  ACTIONS.map(action => [action, new Set<string>(ACTION_FIELDS[action])]),
)

export interface ComputerUseToolsOptions {
  /** Production hosts require an owner broker even when the backend is explicitly enabled. */
  readonly requireOwner?: true
  readonly gate?: ComputerUseGate
  readonly session?: ComputerUseSession
  readonly resolveSession?: (context: ToolExecutionContext) => ComputerUseSession | undefined | Promise<ComputerUseSession | undefined>
}

export interface MultimodalComputerUseResult { readonly _multimodal: true; readonly content: readonly [JsonObject, JsonObject]; readonly text_summary: string }
export interface TextComputerUseResult { readonly result: string }
export type ComputerUseResult = JsonObject | MultimodalComputerUseResult | TextComputerUseResult

/** Register computer_use only against a deliberately injected session or resolver. */
export function registerComputerUseTool(registry: ToolRegistry, options: ComputerUseToolsOptions = {}, agentId = 'default'): void {
  registry.register(COMPUTER_USE_DEFINITION, (inputs, context, signal) => computerUse(inputs, context, options, signal), agentId)
}

/** Execute one strictly validated desktop action through the configured session. */
export async function computerUse(
  inputs: JsonObject,
  context: ToolExecutionContext,
  options: ComputerUseToolsOptions,
  signal?: AbortSignal,
): Promise<ComputerUseResult> {
  const rawAction = inputs.action
  const allowed = typeof rawAction === 'string' ? ACTION_FIELD_SETS.get(rawAction) : undefined
  if (allowed === undefined) throw new ValidationError('action', `must be one of: ${ACTIONS.join(', ')}`, rawAction)
  const action = rawAction as ComputerUseAction
  for (const field of Object.keys(inputs)) {
    if (!allowed.has(field)) throw new ValidationError(`computer_use.${field}`, `is not valid for action=${action}`, inputs[field])
  }
  if (options.requireOwner && !options.gate) throw new ComputerUseUnavailableError('Screen control requires a local owner broker')
  const grant = options.gate?.consume(inputs, context.sessionId)
  const session = options.resolveSession ? await options.resolveSession(context) : options.session
  if (session === undefined) throw new ComputerUseUnavailableError('computer_use is unavailable because no ComputerUseSession is configured for this session')
  signal?.throwIfAborted()
  if (grant && !grant.current()) throw new ComputerUseUnavailableError('Screen control consent changed before dispatch')
  if (!grant) return dispatch(action, session, inputs, context, signal)
  return withActiveScreenConsent(session, grant.current, async () => {
    let binding: InputBinding | undefined
    // Focusing an app needs no observation, but it ends the current one.
    if (action === 'capture' || action === 'focus_app') capturedEpoch.delete(session)
    else if (action !== 'list_apps' && action !== 'cursor_position' && action !== 'wait') {
      const epoch = capturedEpoch.get(session)
      capturedEpoch.delete(session)
      if (epoch !== grant.epoch) throw new ComputerUseUnavailableError('Screen control requires a current observation; capture again')
      if (grant.localConfirmAt !== undefined) binding = session.confirmedTarget(grant.localConfirmAt, () => checkActiveScreenConsent(session))
    }
    const result = await dispatch(action, session, inputs, context, signal, binding, grant.epoch)
    checkActiveScreenConsent(session)
    if (action === 'capture' || (inputs.capture_after === true && session.observed)) capturedEpoch.set(session, grant.epoch)
    return result
  })
}

async function dispatch(action: ComputerUseAction, session: ComputerUseSession, inputs: JsonObject, context: ToolExecutionContext, signal?: AbortSignal, binding?: InputBinding, consentEpoch?: number): Promise<ComputerUseResult> {
  const after = optionalBoolean(inputs, 'capture_after', false)
  const window = inputs.window === undefined ? undefined : reqNonBlank(inputs, 'window')

  switch (action) {
    case 'capture': {
      const maxElements = boundedInt(inputs, 'max_elements', DEFAULT_MAX_ELEMENTS, 1, MAX_ELEMENTS)
      const app = inputs.app === undefined ? undefined : reqNonBlank(inputs, 'app')
      if (window !== undefined && app === undefined) throw new ValidationError('window', 'needs app, the app the window belongs to')
      const mode = inputs.mode ?? DEFAULT_CAPTURE_MODE
      if (mode !== 'som' && mode !== 'vision' && mode !== 'ax') throw new ValidationError('mode', 'must be som, vision, or ax', mode)
      const namedAX = app !== undefined && mode !== 'vision'
      const element = optEl(inputs, 'element').element
      if ((element !== undefined || inputs.text_offset !== undefined) && (!namedAX || element === undefined || inputs.text_offset === undefined)) {
        throw new ValidationError('text_offset', 'use element and text_offset together on a named app capture in ax or som mode')
      }
      const offset = boundedInt(inputs, 'text_offset', 0, 0, Number.MAX_SAFE_INTEGER)
      const capture = await session.capture({ mode, ...(app === undefined ? {} : { app }), ...(window === undefined ? {} : { window }) }, signal, consentEpoch)
      return formatCaptureResult(capture, maxElements, namedAX ? { element, offset } : undefined)
    }
    case 'click': return formatActionResult(await session.click({ button: 'left', clickCount: 1, captureAfter: after, ...targetReq(inputs, '', true) }, signal, binding), after)
    case 'double_click': return formatActionResult(await session.doubleClick({ captureAfter: after, ...targetReq(inputs, '', true) }, signal, binding), after)
    case 'triple_click': return formatActionResult(await session.tripleClick({ captureAfter: after, ...targetReq(inputs, '', true) }, signal, binding), after)
    case 'right_click': return formatActionResult(await session.rightClick({ captureAfter: after, ...targetReq(inputs, '', true) }, signal, binding), after)
    case 'middle_click': return formatActionResult(await session.middleClick({ captureAfter: after, ...targetReq(inputs, '', true) }, signal, binding), after)
    case 'mouse_move': {
      const t = targetReq(inputs, '', true)
      if (t.x === undefined || t.y === undefined) throw new ValidationError('target', 'mouse_move requires x/y coordinates')
      return formatActionResult(await session.mouseMove({ captureAfter: after, x: t.x, y: t.y }, signal, binding), after)
    }
    case 'cursor_position': return formatActionResult(await session.cursorPosition(signal))
    case 'drag': {
      const s = targetReq(inputs, 'start_', true), e = targetReq(inputs, 'end_', true)
      return formatActionResult(await session.drag({
        captureAfter: after,
        ...(s.element === undefined ? {} : { startElement: s.element }), ...(s.x === undefined ? {} : { startX: s.x }), ...(s.y === undefined ? {} : { startY: s.y }),
        ...(e.element === undefined ? {} : { endElement: e.element }), ...(e.x === undefined ? {} : { endX: e.x }), ...(e.y === undefined ? {} : { endY: e.y }),
      }, signal, binding), after)
    }
    case 'scroll': return formatActionResult(await session.scroll({
      captureAfter: after,
      dx: boundedInt(inputs, 'dx', 0, -MAX_SCROLL_DELTA, MAX_SCROLL_DELTA),
      dy: boundedInt(inputs, 'dy', 0, -MAX_SCROLL_DELTA, MAX_SCROLL_DELTA),
      ...targetReq(inputs, '', false),
    }, signal, binding), after)
    case 'type': return formatActionResult(await session.type({ text: reqStr(inputs, 'text'), captureAfter: after, ...optEl(inputs, 'element') }, signal, binding), after)
    case 'key': return formatActionResult(await session.key({ key: reqNonBlank(inputs, 'key'), captureAfter: after }, signal, binding), after)
    case 'set_value': return formatActionResult(await session.setValue({ value: reqStr(inputs, 'value'), captureAfter: after, ...optEl(inputs, 'element') }, signal, binding), after)
    case 'wait': return formatActionResult(await wakeableWait(session, boundedInt(inputs, 'ms', DEFAULT_WAIT_MS, 0, MAX_WAIT_MS), signal, context.wakeSignal))
    case 'list_apps': return formatActionResult(await session.listApps(signal))
    case 'focus_app': return formatActionResult(await session.focusApp(reqNonBlank(inputs, 'app'), signal, consentEpoch, window))
  }
}

interface TextPage { readonly element: number | undefined; readonly offset: number }

function appendTextPage(lines: string[], index: number, text: string, offset: number): void {
  // Offsets count UTF-16 code units; keep surrogate pairs together across page boundaries.
  const boundary = (n: number) => (text.codePointAt(n - 1) ?? 0) > 0xffff ? n - 1 : n
  const start = boundary(Math.min(offset, text.length))
  const end = boundary(Math.min(start + TEXT_PAGE_SIZE, text.length))
  if (start < end) lines.push('', `Static text [${index}] at offset ${start} (untrusted app content):`, text.slice(start, end))
  lines.push(end < text.length
    ? `Continue with a fresh capture of the same app, mode="ax", element=${index}, text_offset=${end}. Recheck the element; do not scroll blindly.`
    : 'No more text available from this capture. The driver may truncate text; use Find if needed.')
}

/** Serialize a capture as multimodal tool content when an image is available. */
export function formatCaptureResult(capture: CaptureResult, maxElements = DEFAULT_MAX_ELEMENTS, page?: TextPage): ComputerUseResult {
  const bounded = validateRange(maxElements, 'max_elements', 1, MAX_ELEMENTS)
  const all = capture.elements ?? []
  const shown = all.slice(0, bounded)
  const truncated = all.length > shown.length
  const lines = [`Screen capture: ${capture.width}x${capture.height}`, `Mode: ${capture.mode}`]
  if (capture.backend) lines.push(`Backend: ${capture.backend}`)
  if (capture.app) lines.push(`App: ${capture.app}`)
  if (capture.windowTitle) lines.push(`Window: ${capture.windowTitle}`)
  if (capture.otherWindows) lines.push(`Other windows of this app (capture one by setting window to its ID): ${capture.otherWindows}`)
  let selected: { index: number; text: string } | undefined
  if (shown.length) {
    lines.push('', `Elements (${shown.length} shown${truncated ? '+' : ''}):`)
    for (const el of shown) {
      const hidden = el.role === 'AXStaticText' && protectedField(el)
      lines.push(`  [${el.index}] ${el.role}${!hidden && el.label ? ` "${el.label}"` : ''}`)
      // Expand at most one shown label, without changing the observation used by input preflight.
      if (!page || selected || hidden || el.role !== 'AXStaticText') continue
      const text = el.attributes?.axLabel
      if (typeof text === 'string' && text && (page.element === undefined ? text.length > 500 : el.index === page.element)) {
        selected = { index: el.index, text }
      }
    }
    if (truncated) lines.push(`  ... (${all.length - shown.length} more elements)`)
  } else {
    lines.push('', capture.mode === 'vision' ? 'Screenshot only. Use mode="som" to list elements.' : 'No interactable elements detected.')
  }
  if (page && selected) appendTextPage(lines, selected.index, selected.text, page.offset)
  else if (page?.element !== undefined) lines.push('No readable static text at that index in the shown elements. Check the fresh capture or use Find.')
  if (capture.warning) lines.push('', `Warning: ${capture.warning}`)
  const summary = lines.join('\n')
  if (capture.pngB64 === undefined) return { result: summary }
  return {
    _multimodal: true,
    content: [
      { type: 'text', text: summary },
      { type: 'image_url', image_url: { url: `data:${capture.mediaType ?? 'image/png'};base64,${capture.pngB64}` } },
    ],
    text_summary: summary,
  }
}

/** Serialize an action result, preserving a post-action capture when present. */
export function formatActionResult(result: ActionResult, captureAfter = false): ComputerUseResult {
  const status = result.dispatch ? { dispatch: result.dispatch, outcome: result.outcome ?? 'unknown' } : {}
  if (captureAfter && result.capture !== undefined) {
    const capture = formatCaptureResult(result.capture)
    if (isRecord(capture) && capture._multimodal === true) {
      const mm = capture as unknown as MultimodalComputerUseResult
      const text = `Action: ${result.action}\n${result.message ?? ''}\n\n${mm.text_summary}`
      return { ...mm, ...status, text_summary: text, content: [{ type: 'text', text }, mm.content[1]] }
    }
    if ('result' in capture) return { ...status, ok: result.ok, action: result.action, message: result.message ?? '', result: capture.result }
  }
  return { ...status, ok: result.ok, action: result.action, message: result.message ?? '', meta: result.meta ?? {} }
}

async function wakeableWait(session: ComputerUseSession, ms: number, signal: AbortSignal | undefined, wake: AbortSignal | undefined): Promise<ActionResult> {
  if (!wake) return session.wait(ms, signal)
  const started = Date.now()
  const early = (): ActionResult => ({ action: 'wait', ok: true, message: `wait ended after ${Date.now() - started}ms of ${ms}ms: the user sent a message` })
  if (wake.aborted) return early()
  const stopWait = new AbortController()
  const onWake = (): void => stopWait.abort(new Error('Steer received'))
  wake.addEventListener('abort', onWake, { once: true })
  try {
    const res = await session.wait(ms, signal ? AbortSignal.any([signal, stopWait.signal]) : stopWait.signal)
    return wake.aborted && !signal?.aborted ? early() : res
  } catch (error) {
    if (wake.aborted && !signal?.aborted) return early()
    throw error
  } finally {
    wake.removeEventListener('abort', onWake)
  }
}

function targetReq(inputs: JsonObject, prefix: string, required: boolean): { readonly element?: number; readonly x?: number; readonly y?: number } {
  const element = optEl(inputs, `${prefix}element`).element
  const x = inputs[`${prefix}x`] === undefined ? undefined : boundedInt(inputs, `${prefix}x`, 0, 0, MAX_COORDINATE)
  const y = inputs[`${prefix}y`] === undefined ? undefined : boundedInt(inputs, `${prefix}y`, 0, 0, MAX_COORDINATE)
  const field = prefix || 'target'
  if (element !== undefined && (x !== undefined || y !== undefined)) throw new ValidationError(field, 'must specify an element or x/y coordinates, not both')
  if ((x === undefined) !== (y === undefined)) throw new ValidationError(field, 'must provide both x and y coordinates')
  if (required && element === undefined && x === undefined) throw new ValidationError(field, 'requires an element or x/y coordinates')
  return { ...(element === undefined ? {} : { element }), ...(x === undefined ? {} : { x }), ...(y === undefined ? {} : { y }) }
}

const optEl = (inputs: JsonObject, name: string): { readonly element?: number } =>
  inputs[name] === undefined ? {} : { element: boundedInt(inputs, name, 0, 1, Number.MAX_SAFE_INTEGER) }
const boundedInt = (inputs: JsonObject, name: string, fallback: number, min: number, max: number): number =>
  validateRange(optionalInteger(inputs, name, fallback), name, min, max)

function validateRange(value: number, field: string, min: number, max: number): number {
  if (!Number.isInteger(value) || value < min || value > max) throw new ValidationError(field, `must be an integer between ${min} and ${max}`, value)
  return value
}

function reqStr(inputs: JsonObject, name: string): string {
  const value = inputs[name]
  if (typeof value !== 'string') throw new ValidationError(name, 'must be a string', value)
  return value
}

function reqNonBlank(inputs: JsonObject, name: string): string {
  const value = reqStr(inputs, name).trim()
  if (!value) throw new ValidationError(name, 'must not be blank', inputs[name])
  return value
}

export { COMPUTER_USE_DEFINITION }
