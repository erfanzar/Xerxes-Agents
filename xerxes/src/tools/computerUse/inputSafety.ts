// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dlopen } from 'bun:ffi'
import { ClientError } from '../../core/errors.js'
import type { ActionResult, CaptureResult, UIElement } from './backend.js'

// CoreGraphics CGEventTypes: mouse buttons, motion & drags, keys, modifiers, scroll.
// Query the HID system state (1), NOT combined session state (0), cursor position,
// keystroke contents, or an event tap. Counters cannot identify the app that
// received an event. Never compare across our own dispatch.
const EVENTS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 22, 25, 26, 27]
function openCounters() {
  return dlopen('/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics', {
    CGEventSourceCounterForEventType: { args: ['i32', 'u32'], returns: 'u32' },
    CGEventSourceSecondsSinceLastEventType: { args: ['i32', 'u32'], returns: 'f64' },
  })
}
let counters: ReturnType<typeof openCounters> | undefined
export function macInputActivity(): string {
  const { CGEventSourceCounterForEventType: count } = (counters ??= openCounters()).symbols
  return inputActivityStamp(count)
}
export function macLastHidEventAt(type: number): number {
  const age = (counters ??= openCounters()).symbols.CGEventSourceSecondsSinceLastEventType(1, type)
  return Number.isFinite(age) && age >= 0 ? performance.now() - 1000 * age : NaN
}
export function inputActivityStamp(count: (source: number, event: number) => number): string {
  const values = EVENTS.map(type => count(1, type))
  if (!values.some(Boolean) || values.some(n => !Number.isSafeInteger(n) || n < 0)) throw new InputRefused('Native input counters unavailable')
  return values.join(':')
}

/** A definite refusal before dispatch, distinct from a driver/transport failure. */
export class InputRefused extends ClientError {
  constructor(reason: string) { super('computer_use', `${reason}; no input sent, capture again before deciding`) }
}

/** Only for a known pre-dispatch limitation, never an uncertain native outcome. */
export class ForegroundRequired extends InputRefused {
  constructor(reason: string) { super(`${reason}. This action needs the intended window in the foreground`) }
}

export const appKey = (name: string): string => name.trim().normalize('NFC').toLowerCase()

/** Only bounded identity metadata, never a window title, AX text or raw driver error. */
export function targetRefusal(requested: string, found: string): InputRefused {
  const clean = (s: string) => s.replace(/[\x00-\x1f\x7f]/g, ' ').slice(0, 90)
  return new InputRefused(`Requested ${clean(requested)}, found ${clean(found)}. Check the running app name and restore its intended window`)
}

export interface InputBinding {
  readonly capture: CaptureResult
  readonly localConfirmAt?: number
  /** Other bindings (including Superagent) require the strict activity check. */
  readonly source?: 'native-confirmation'
  check(): void
}

/** Only an authenticated local Confirm may account for one completed left click
 * and its approach. No keystroke, drag, scroll, second click or later movement.
 * HID counters cannot prove which UI received a click: timing is corroboration,
 * not authority. Revalidate the AX target, keyboard recipient or exact pixels and check activity again. */
export function matchesLocalConfirm(before: string, current: string, received: number, lastAt: (type: number) => number): boolean {
  const a = before.split(':').map(Number), b = current.split(':').map(Number)
  if (a.length !== EVENTS.length || b.length !== EVENTS.length || ![...a, ...b].every(n => Number.isSafeInteger(n) && n >= 0)) return false
  if (!EVENTS.every((type, i) => type === 5 ? b[i]! >= a[i]! : b[i]! - a[i]! === (type === 1 || type === 2 ? 1 : 0))) return false
  const down = lastAt(1), up = lastAt(2), move = EVENTS.indexOf(5)
  if (!(down <= up && up - down <= 750 && up <= received && received - up <= 350)) return false
  if (a[move] === b[move]) return true
  const approach = lastAt(5)
  return approach <= down && down - approach <= 3000
}
export interface InputTarget {
  readonly element?: number; readonly startElement?: number; readonly endElement?: number
  readonly value?: string; readonly text?: string; readonly captureAfter?: boolean
  readonly key?: string; readonly button?: string; readonly clickCount?: number
  readonly x?: number; readonly y?: number; readonly dx?: number; readonly dy?: number
  readonly startX?: number; readonly endX?: number
}

const label = (e: UIElement) => e.attributes?.axLabel ?? e.label ?? ''
const frame = (e: UIElement) => e.attributes?.frame ?? e.bounds
export function protectedField(e: UIElement): boolean {
  return e.attributes?.protected === true || /secure|password|passphrase/i.test(`${e.role} ${label(e)} ${e.attributes?.identifier ?? ''}`)
}
export function uniqueElement(elements: readonly UIElement[], index: number): UIElement | undefined {
  const el = elements.find(e => e.index === index)
  if (!el || !el.pid || !el.windowId || protectedField(el)) return undefined
  const box = frame(el)
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)
    || typeof box[2] !== 'number' || box[2] <= 0 || typeof box[3] !== 'number' || box[3] <= 0) return undefined
  return elements.filter(e => e.role === el.role && label(e) === label(el)).length === 1 ? el : undefined
}

function sameElement(before: CaptureResult, after: CaptureResult, index: number, post: boolean): boolean {
  const a = uniqueElement(before.elements ?? [], index), b = uniqueElement(after.elements ?? [], index)
  if (!a || !b || !before.app || before.app !== after.app || !before.windowTitle || before.windowTitle !== after.windowTitle) return false
  return a.app === b.app && a.pid === b.pid && a.windowId === b.windowId && a.role === b.role && label(a) === label(b)
    && a.attributes?.driverIndex === b.attributes?.driverIndex && a.attributes?.identifier === b.attributes?.identifier
    && JSON.stringify(frame(a)) === JSON.stringify(frame(b)) && (post || (a.label === b.label && a.attributes?.value === b.attributes?.value
      && a.attributes?.reportedWindow === b.attributes?.reportedWindow))
}

export function assertLiveElements(before: CaptureResult, live: CaptureResult, request: InputTarget): void {
  for (const index of [request.element, request.startElement, request.endElement]) {
    if (index !== undefined && !sameElement(before, live, index, false)) throw new InputRefused('Element missing, ambiguous or changed')
  }
}

/** Verification can use a private AX-only check; never attach that read to the returned result. */
export function inputOutcome(result: ActionResult, before: CaptureResult, request: InputTarget, after?: CaptureResult): ActionResult {
  const index = request.element
  let verified = false
  if (result.ok && after && before.mode !== 'vision' && (after.mode === 'ax' || before.mode === after.mode)
    && index !== undefined && sameElement(before, after, index, true)) {
    const a = before.elements?.find(e => e.index === index), b = after.elements?.find(e => e.index === index)
    const old = a?.attributes?.value, next = b?.attributes?.value
    // A window ID inferred solely from the request is not independent post-action evidence.
    if (a?.attributes?.reportedWindow === true && b?.attributes?.reportedWindow === true && old !== undefined && next !== undefined && old !== next) {
      if (result.action === 'click' && a?.role === 'AXCheckBox') {
        verified = (old === true && next === false) || (old === false && next === true)
          || (old === 1 && next === 0) || (old === 0 && next === 1)
      } else if (result.effect === undefined && (a?.role === 'AXTextArea' || a?.role === 'AXTextField')) {
        // Web views can echo an edit through AX without accepting it. Never upgrade the driver's verdict.
        verified = (result.action === 'set_value' && next === request.value)
          || (result.action === 'type' && typeof old === 'string' && !!request.text && next === old + request.text)
      }
    }
  }
  // `ok` means the input was delivered; `outcome` says whether its effect was confirmed.
  // The driver checks its own target, so its explicit confirmation counts as evidence.
  const confirmed = result.ok && result.effect === 'confirmed', noop = result.effect === 'suspected_noop'
  const next = after && request.captureAfter ? 'Check the attached capture' : 'Take a fresh capture'
  const missingCapture = result.ok && request.captureAfter && !after ? ' capture_after failed; no observation is available.' : ''
  return {
    ...result, ok: result.ok && (verified || !noop), dispatch: result.ok ? 'acknowledged' : 'unknown', outcome: verified || confirmed ? 'verified' : 'unknown',
    message: (verified ? 'Verified the expected AX state change on the same target.'
      : confirmed ? 'The driver confirmed that the input took effect.'
      : !result.ok ? `${result.message ?? 'Dispatch uncertain.'} Outcome unknown. Observe before deciding; do not retry blindly.`
      : noop ? `Input was sent, but the driver saw no effect. ${next}, then try another way.`
      : `Input was sent; its effect is not confirmed. ${next} before repeating it.`) + missingCapture,
  }
}
