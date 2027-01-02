// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'

import { ClientError } from '../../core/errors.js'
import { errorMessage, isRecord } from '../../core/parse.js'
import type { MCPToolCallResult } from '../../mcp/types.js'
import type { JsonObject } from '../../types/toolCalls.js'
import {
  ComputerUseUnavailableError,
  type ActionResult, type CaptureRequest, type CaptureResult, type ClickRequest, type ComputerUseBackend,
  type DragRequest, type KeyRequest, type MouseMoveRequest, type ScrollRequest, type SetValueRequest, type TextRequest, type UIElement,
} from './backend.js'
import { appKey, ForegroundRequired, InputRefused, protectedField, targetRefusal, type InputTarget } from './inputSafety.js'

export { MCPClientCuaDriverPort, type MCPClientCuaDriverPortOptions } from './cuaDriverPort.js'

export interface CuaDriverMcpPort {
  callTool(name: string, arguments_: JsonObject, signal?: AbortSignal, checkConsent?: () => void): MCPToolCallResult | Promise<MCPToolCallResult>
  isAvailable(signal?: AbortSignal, checkConsent?: () => void): boolean | Promise<boolean>
  start?(signal?: AbortSignal, checkConsent?: () => void): void | Promise<void>
  stop?(signal?: AbortSignal): void | Promise<void>
}
export interface CuaBackendOptions {
  readonly maxDimension?: number; readonly maxElements?: number; readonly ownsDriver?: boolean
  /** Opens the window that guides the user through the macOS switches. */
  readonly requestPermissions?: (signal?: AbortSignal) => void | Promise<void>
  readonly checkConsent?: () => void
}

interface TargetWindow {
  readonly pid: number; readonly window_id: number; readonly fingerprint: string; readonly name: string; readonly bundle: string
  readonly focus: 'frontmost' | 'background' | 'unknown'; readonly onlyWindow: boolean
  /** A hidden alternative is valid only while the original choice is unchanged and no window has come forward. */
  readonly alternateFor?: string
  /** The agent named this window, so follow it by ID whatever the stacking order. */
  readonly chosen?: true
  /** Another window of this app may be in front, so keys sent to the app could land there instead. */
  readonly rear?: true
  /** Other titled windows of the app, listed for the agent. */
  readonly others?: string
}
const windowArgs = (target: TargetWindow) => ({ pid: target.pid, window_id: target.window_id })
type WindowInput = 'click' | 'double_click' | 'drag' | 'scroll' | 'type_text' | 'press_key' | 'hotkey' | 'move_cursor' | 'set_value'
interface ElementHandle { readonly token?: string; readonly bounds?: readonly [number, number, number, number]; readonly role: string }
interface Snapshot {
  readonly target?: TargetWindow; readonly request: CaptureRequest
  readonly verified: boolean; readonly captureId?: string
  readonly frameHash?: string
  readonly keyboardContext?: string
  /** Explicit focus is a request, not authority. Only prepareDelivery can arm a foreground dispatch. */
  readonly delivery?: 'focus-requested' | 'foreground'
  readonly screenshotScale: number; readonly width: number; readonly height: number; readonly elements: ReadonlyMap<number, ElementHandle>
}

const PERMISSION_HINT = 'CuaDriver needs Accessibility and Screen Recording permissions under its own identity (com.trycua.driver). Only the user can turn them on. They can open the setup again in Xerxes Desktop under Settings, macOS permissions, or by running `xerxes install --cua-driver`. Do not use another way to control the screen.'
const PERMISSION_GUIDE = 'A setup window is open on the user\'s screen and walks them through both switches. Ask the user to finish it, then retry.'
const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
const KEY_ALIASES: Readonly<Record<string, string>> = { command: 'cmd', control: 'ctrl', option: 'alt', enter: 'return', esc: 'escape', arrowup: 'up', arrowdown: 'down', arrowleft: 'left', arrowright: 'right' }
const KEY_MODIFIERS = new Set(['cmd', 'ctrl', 'alt', 'shift', 'fn'])
const normalizedKeys = (key: string) => key.toLowerCase().split('+').map(p => { const k = p.trim(); return KEY_ALIASES[k] ?? k })
// No clipboard, system shortcuts, automation prompts, or arbitrary menu invocations.
const BACKGROUND_KEYS = new Set(['cmd+f', 'cmd+g', 'cmd+l', 'cmd+a', 'tab', 'shift+tab', 'return', 'escape', 'space', 'up', 'down', 'left', 'right', 'home', 'end', 'pageup', 'pagedown'])
// Even token-targeted type_text can fall back to process-directed key events.
const processDirected = (request: InputTarget) => request.key !== undefined || request.text !== undefined
  || (request.dy !== undefined && request.element === undefined && request.x === undefined)
const MENU_ROLE = /menu|popup|combobox/i
const REFUSAL_CODES = new Set(['user_busy', 'target_focus_unconfirmed', 'background_unavailable', 'select_menu_would_raise_window', 'popup_menu_would_raise_window'])
const STALE_TOKEN_RE = /stale|snapshot|token/i, PERM_ERROR_RE = /permission|accessibility.*(denied|missing)|screen.recording.*(denied|missing)/i

/** Opens the setup window and returns the error that tells the agent to wait for the user. */
export async function permissionsNeeded(open?: () => void | Promise<void>, detail = ''): Promise<ComputerUseUnavailableError> {
  let guide = ''
  if (open) {
    try { await open(); guide = `${PERMISSION_GUIDE} ` }
    catch (error) {
      // Loss of authority is not a failed launch and must not suggest retrying setup.
      if (error instanceof ComputerUseUnavailableError) return error
      guide = `The permission window could not be opened: ${errorMessage(error)}. `
    }
  }
  return new ComputerUseUnavailableError(`${guide}${PERMISSION_HINT}${detail && `\n${detail}`}`)
}

/** CuaDriver 0.84: exact window targets, opaque AX handles, and screenshot-pixel input. */
export class CuaBackend implements ComputerUseBackend {
  private started = false
  private snapshot: Snapshot | undefined
  private focusedWindow: { target: TargetWindow; consentEpoch: number | undefined } | undefined
  private elementsValid = false

  constructor(private readonly driver: CuaDriverMcpPort, private readonly options: CuaBackendOptions = {}) {}

  async isAvailable(signal?: AbortSignal): Promise<boolean> {
    throwIfAborted(signal)
    this.options.checkConsent?.()
    if (!await this.driver.isAvailable(signal, this.options.checkConsent)) throw new ComputerUseUnavailableError(cuaDriverInstallHint())
    return true
  }

  async start(signal?: AbortSignal): Promise<void> {
    if (this.started) return
    await this.isAvailable(signal)
    try {
      await this.driver.start?.(signal, this.options.checkConsent)
      const perms = await this.dispatch('check_permissions', { prompt: false, probe_direct_capture: false }, signal), state = structured(perms)
      if (perms.isError || typeof state.accessibility !== 'boolean' || typeof state.screen_recording !== 'boolean') {
        throw new ComputerUseUnavailableError(`Could not verify CuaDriver permissions: ${textFromResult(perms) || 'incomplete reply'}. Re-check the connection before retrying.`)
      }
      if (!state.accessibility || !state.screen_recording || state.screen_recording_capturable === false) {
        this.options.checkConsent?.()
        const open = this.options.requestPermissions
        throw await permissionsNeeded(open ? () => open(signal) : undefined, textFromResult(perms))
      }
      this.started = true
    } catch (error) {
      if (this.options.ownsDriver !== false) await this.driver.stop?.()
      if (error instanceof ComputerUseUnavailableError) throw error
      throw new ComputerUseUnavailableError(`CuaDriver is unavailable: ${errorMessage(error)}`, error)
    }
  }

  async stop(): Promise<void> {
    this.snapshot = undefined; this.focusedWindow = undefined; this.elementsValid = false; this.started = false
    if (this.options.ownsDriver !== false) await this.driver.stop?.()
  }

  async capture(request: CaptureRequest, signal?: AbortSignal, consentEpoch?: number): Promise<CaptureResult> {
    const focused = this.focusedWindow?.consentEpoch === consentEpoch ? this.focusedWindow?.target : undefined
    this.snapshot = undefined; this.focusedWindow = undefined; this.elementsValid = false
    let [target, alternate] = await this.resolveWindows(request.app, signal, undefined, request.window)
    if (!target) {
      if (request.app !== undefined) throw targetRefusal(request.app, 'no usable window. Use focus_app for this app, then make a fresh named capture')
      if (request.mode === 'ax') throw new InputRefused('No window available for AX-only capture')
      return this.captureTarget(request, undefined, signal)
    }
    // Only a new, explicitly scoped observation may rediscover a window. Preflight and capture_after
    // always use the exact prior target; no input is ever redirected.
    let result = await this.readState(request, target, signal)
    if (request.app && windowError(result) === 'window_id_not_found') {
      const [fresh, other] = await this.resolveWindows(request.app, signal, undefined, request.window)
      if (!fresh || fresh.name !== target.name || fresh.bundle !== target.bundle ||
        (fresh.pid !== target.pid && !target.bundle) || (fresh.pid === target.pid && fresh.window_id === target.window_id)) {
        throw targetRefusal(request.app, 'window_id_not_found: no verified replacement window')
      }
      target = fresh; alternate = other
      result = await this.readState(request, target, signal)
    }
    if (request.mode !== 'vision' && transientTree(result)) {
      if (!result.isError) captureApp(request, target, structured(result))
      result = await this.readState(request, target, signal)
      // Safari can leave a hidden WindowServer surface on this Space with no AX window. Only
      // consider one unambiguous, titled sibling of the same process, never a visible window's rear.
      if (alternate && !result.isError && transientTree(result) === 'ax_window_unresolved' && echoes(structured(result), target)) {
        captureApp(request, target, structured(result))
        const other = await this.readState(request, alternate, signal), state = structured(other)
        if (!other.isError && echoes(state, alternate) && !transientTree(other) && recs(state.elements).length) {
          return this.recordCapture(request, alternate, other)
        }
      }
    }
    return this.recordCapture(request, target, result, focused)
  }

  allowsConcurrentInput(action: string, request: InputTarget): boolean {
    const snap = this.snapshot
    if (snap?.target?.focus !== 'background' || !snap.verified || !snap.request.app) return false
    const { onlyWindow } = snap.target
    const handle = request.element === undefined ? undefined : snap.elements.get(request.element)
    if (request.element !== undefined && (!handle?.token || MENU_ROLE.test(handle.role))) return false
    switch (action) {
      case 'key': return onlyWindow && BACKGROUND_KEYS.has(normalizedKeys(request.key ?? '').join('+'))
      case 'type': return onlyWindow
      case 'click': return request.button === 'left' && request.clickCount === 1 && (!!handle || !!snap.captureId)
      case 'scroll': return !!request.dx !== !!request.dy && (!!handle || request.x !== undefined || onlyWindow)
      case 'mouse_move': case 'drag': return true
      default: return false
    }
  }

  private async pinnedWindow(saved: TargetWindow, app: string | undefined, signal: AbortSignal | undefined, afterInput?: 'background' | 'foreground'): Promise<TargetWindow> {
    const choices = await this.resolveWindows(app, signal, undefined, saved.chosen ? String(saved.window_id) : undefined)
    const current = afterInput === 'foreground' ? choices.find(w => sameWindow(w, saved)) : saved.alternateFor ? choices[1] : choices[0]
    // A follow-up observation may have a new title or geometry, never a new recipient.
    if (!current || !sameWindow(current, saved) || (!afterInput && current.fingerprint !== saved.fingerprint)) throw new InputRefused('Window changed')
    if (afterInput === 'foreground') {
      // The driver can leave the window in front or restore the previous app.
      if (current.focus === 'unknown') throw new InputRefused('Unconfirmed focus after foreground delivery')
    } else {
      if (current.alternateFor !== saved.alternateFor) throw new InputRefused('Window changed')
      if (saved.focus === 'background' && current.focus !== 'background') throw new InputRefused('Background target is no longer separate from the user')
    }
    return current
  }

  async preflight(request: InputTarget, signal?: AbortSignal): Promise<CaptureResult | undefined> {
    const saved = this.snapshot
    if (!saved?.target) throw new InputRefused('No window-bound capture')
    const current = await this.pinnedWindow(saved.target, saved.request.app, signal)
    if (saved.delivery === 'focus-requested' && current.focus !== 'frontmost') throw new InputRefused('The focused window lost focus')
    this.snapshot = { ...saved, target: current }
    const live = request.element === undefined && request.startElement === undefined && request.endElement === undefined
      ? undefined : await this.refreshHandles(saved, current, signal)
    if (current.focus === 'background') {
      // The AX read can take time. A new window can receive process-directed input even on an idle Mac.
      const checked = live ? await this.pinnedWindow(current, saved.request.app, signal) : current
      if (processDirected(request) && !checked.onlyWindow) {
        if (saved.target.onlyWindow) throw new InputRefused('Background target changed: another window opened')
        throw new ForegroundRequired('Background input could reach another window of this app')
      }
      if (appFocus(await this.apps(signal), checked) !== 'background') throw new InputRefused('Background target changed')
    } else if (current.rear && processDirected(request)) {
      throw new ForegroundRequired('Input could reach another window of this app')
    } else if (current.focus === 'frontmost' && live && request.element !== undefined
      && MENU_ROLE.test(this.requireSnapshot().elements.get(request.element)?.role ?? '')
      && appFocus(await this.apps(signal), current) !== 'frontmost') {
      throw new InputRefused('Menu target lost focus during the accessibility check')
    }
    return live
  }

  async prepareDelivery(action: string, request: InputTarget, reason: 'confirm' | 'foreground', signal?: AbortSignal): Promise<CaptureResult> {
    const saved = this.snapshot, target = saved?.target
    if (!saved?.request.app || !saved.verified || !target || target.focus === 'unknown') {
      throw new InputRefused('Delivery needs a verified named window. Use focus_app and capture it again')
    }
    if (request.dx && request.dy) throw new InputRefused('Use one scroll axis at a time for targeted delivery')
    if (reason === 'confirm' && request.key !== undefined && !BACKGROUND_KEYS.has(normalizedKeys(request.key).join('+'))) {
      throw new InputRefused('Native activity changed before a shared shortcut')
    }
    const current = await this.pinnedWindow(target, saved.request.app, signal)
    // Clicking Confirm can put the controller in front. Account for that transition only
    // on the first check, never on a retry, and pin the new focus throughout revalidation.
    const leftTarget = reason === 'confirm' && target.focus === 'frontmost' && current.focus === 'background'
    if ((!leftTarget && current.focus !== target.focus) || current.onlyWindow !== target.onlyWindow) throw new InputRefused('Delivery target changed')
    if (reason === 'confirm' && action !== 'mouse_move' && action !== 'set_value' && (saved.delivery === 'focus-requested'
      || ((current.focus === 'background' ? !current.onlyWindow : current.rear) && processDirected(request)))) {
      this.snapshot = { ...saved, target: current }
      throw new ForegroundRequired('This window needs targeted foreground delivery')
    }
    // A background attempt may have consumed the capture ID or AX token. Rebuild the input
    // from a fresh read of the pinned window, never from a second app lookup or desktop pixels.
    const checkContext = processDirected(request) && request.element === undefined
    const pixels = (checkContext && !!saved.frameHash) || request.x !== undefined || request.startX !== undefined || request.endX !== undefined
      || request.startElement !== undefined || request.endElement !== undefined || request.clickCount === 3
    const live = pixels || saved.request.mode === 'vision' ? await this.captureTarget(saved.request, current, signal)
      : await this.refreshHandles(saved, current, signal)
    const fresh = this.requireSnapshot()
    if (!fresh.verified || live.pid !== target.pid || live.windowId !== target.window_id) throw new InputRefused('Window identity changed before delivery')
    if (pixels && (!saved.frameHash || saved.frameHash !== fresh.frameHash || saved.width !== fresh.width || saved.height !== fresh.height
      || (saved.captureId && !fresh.captureId))) throw new InputRefused('Screenshot changed before delivery')
    if (checkContext && saved.keyboardContext !== fresh.keyboardContext) {
      throw new InputRefused(request.dy !== undefined ? 'Scroll target changed before delivery' : 'Keyboard target changed before delivery')
    }
    const checked = await this.pinnedWindow(current, saved.request.app, signal)
    if (checked.focus !== current.focus || checked.onlyWindow !== current.onlyWindow
      || appFocus(await this.apps(signal), current) !== current.focus) throw new InputRefused('Delivery target changed')
    if (reason === 'foreground') this.snapshot = { ...fresh, delivery: 'foreground' }
    return live
  }

  private async refreshHandles(saved: Snapshot, current: TargetWindow, signal?: AbortSignal): Promise<CaptureResult> {
    if (saved.request.mode === 'vision') throw new InputRefused('No authorized AX state')
    const live = await this.captureTarget({ mode: 'ax' }, current, signal)
    // Keep pixel scaling and the explicitly requested capture_after mode, but
    // use only handles freshly minted for this exact window.
    const elements = new Map<number, ElementHandle>()
    for (const [index, handle] of this.requireSnapshot().elements) {
      const bounds = saved.elements.get(index)?.bounds
      elements.set(index, { ...handle, ...(bounds ? { bounds } : {}) })
    }
    this.snapshot = { ...this.requireSnapshot(), request: saved.request, width: saved.width, height: saved.height, screenshotScale: saved.screenshotScale, elements,
      ...(saved.frameHash ? { frameHash: saved.frameHash } : {}), ...(saved.delivery === 'focus-requested' ? { delivery: saved.delivery } : {}) }
    return live
  }

  click(req: ClickRequest, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('click', req, req.button, req.clickCount, signal) }
  doubleClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('double_click', req, 'left', 2, signal) }
  rightClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('right_click', req, 'right', 1, signal) }
  middleClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('middle_click', req, 'middle', 1, signal) }
  tripleClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('triple_click', req, 'left', 3, signal) }
  setValue(req: SetValueRequest, signal?: AbortSignal): Promise<ActionResult> {
    if (req.element === undefined) throw recapture('set_value requires an element index')
    return this.act('set_value', 'set_value', { ...this.elementArgs(req.element), value: req.value }, req.captureAfter, signal)
  }
  async cursorPosition(signal?: AbortSignal): Promise<ActionResult> { const r = await this.call('get_cursor_position', {}, signal); return { ...this.actionResult('cursor_position', r), meta: structured(r) } }
  async listApps(signal?: AbortSignal): Promise<ActionResult> { const r = await this.call('list_apps', {}, signal); return { ...this.actionResult('list_apps', r), meta: structured(r) } }

  async drag(req: DragRequest, signal?: AbortSignal): Promise<ActionResult> {
    const from = this.point(req.startX, req.startY, req.startElement), to = this.point(req.endX, req.endY, req.endElement)
    return this.act('drag', 'drag', { ...this.targetArgs(), from_x: from.x, from_y: from.y, to_x: to.x, to_y: to.y }, req.captureAfter, signal)
  }

  async scroll(req: ScrollRequest, signal?: AbortSignal): Promise<ActionResult> {
    const target = req.element !== undefined ? this.elementArgs(req.element) : this.targetArgs()
    if (req.x !== undefined || req.y !== undefined) Object.assign(target, this.point(req.x, req.y))
    let result: MCPToolCallResult | undefined
    for (const [delta, pos, neg] of [[req.dy, 'down', 'up'], [req.dx, 'right', 'left']] as const) {
      if (!delta) continue
      // The other axis might already have landed. Never repeat a compound action.
      result = await this.sendInput('scroll', { ...target, direction: delta > 0 ? pos : neg, amount: Math.min(50, Math.max(1, Math.round(Math.abs(delta) / 40))), by: 'line' }, signal, !req.dx || !req.dy)
      if (!this.actionResult('scroll', result).ok) break
    }
    if (!result) throw new InputRefused('Scroll requires a nonzero dx or dy')
    return this.finish('scroll', result, req.captureAfter, signal)
  }

  async type(req: TextRequest, signal?: AbortSignal): Promise<ActionResult> {
    const target = req.element === undefined ? this.targetArgs() : this.elementArgs(req.element)
    return this.act('type', 'type_text', { ...target, text: req.text }, req.captureAfter, signal)
  }

  async key(req: KeyRequest, signal?: AbortSignal): Promise<ActionResult> {
    const norm = normalizedKeys(req.key)
    if (norm.some(k => !k) || norm.slice(0, -1).some(k => !KEY_MODIFIERS.has(k))) {
      return { action: 'key', ok: false, message: 'CuaDriver: invalid key chord; use command+a, shift+tab, or Enter' }
    }
    const target = this.targetArgs()
    return norm.length > 1
      ? this.act('key', 'hotkey', { ...target, keys: norm }, req.captureAfter, signal)
      : this.act('key', 'press_key', { ...target, key: norm[0] ?? '' }, req.captureAfter, signal)
  }

  async mouseMove(req: MouseMoveRequest, signal?: AbortSignal): Promise<ActionResult> {
    const target = { kind: 'window', ...windowArgs(this.requireWindow()) }
    return this.act('mouse_move', 'move_cursor', { target, scope: 'window', ...this.point(req.x, req.y) }, req.captureAfter, signal)
  }

  async wait(ms: number, signal?: AbortSignal): Promise<ActionResult> {
    throwIfAborted(signal)
    await new Promise<void>((resolve, reject) => {
      const abort = (): void => { clearTimeout(timer); reject(new ClientError('computer_use', 'computer-use wait was cancelled')) }
      const timer = setTimeout(() => { signal?.removeEventListener('abort', abort); resolve() }, ms)
      signal?.addEventListener('abort', abort, { once: true })
    })
    return { action: 'wait', ok: true, message: `CuaDriver: waited ${ms}ms` }
  }

  async focusApp(app: string, signal?: AbortSignal, consentEpoch?: number, window?: string): Promise<ActionResult> {
    const previous = this.snapshot?.verified ? this.snapshot.target : undefined
    this.snapshot = undefined; this.focusedWindow = undefined; this.elementsValid = false
    const failure = (message: string): ActionResult => ({ action: 'focus_app', ok: false, message: `CuaDriver: ${message}` })
    const apps = await this.apps(signal), running = findApp(apps, app)
    // Without a new choice, stay with the window the agent picked for its last capture.
    const wanted = window ?? (previous?.chosen && running?.pid === previous.pid ? String(previous.window_id) : undefined)
    const choices = running ? await this.resolveWindows(app, signal, apps, wanted) : []
    let target = choices[0]
    if (!target && window !== undefined) return failure('That window is not open. Check list_apps, or omit window to open the app.')
    if (previous && running?.pid === previous.pid && target && wanted === undefined) {
      // The named capture may have selected an off-Space sibling, not the first listed window.
      target = choices.find(w => sameWindow(w, previous))
      if (!target) return failure('Window changed. Capture the intended app again before focusing it.')
    }
    if (!target) {
      if (!app.trim() || /^\d+$/.test(app.trim())) return failure('No usable window for that pid. Use the app name or bundle identifier to open it.')
      // A GUI process can outlive its last window. Ask Launch Services to open it once via
      // CuaDriver; do not spawn another instance, synthesize Cmd+N or use desktop input.
      const bundle = typeof running?.bundle_id === 'string' && running.bundle_id.trim() ? running.bundle_id.trim()
        : /^[\w-]+(?:\.[\w-]+)+$/.test(app) && !/\.app$/i.test(app) ? app : undefined
      const launched = await this.call('launch_app', bundle ? { bundle_id: bundle } : { name: displayName(app) }, signal)
      const report = structured(launched)
      if (rejected(launched, report)) return this.actionResult('focus_app', launched)
      const expectedPid = running?.pid ?? report.pid, expectedBundle = bundle ?? report.bundle_id
      for (const delay of [0, 60, 120, 240, 480]) {
        if (delay) await this.wait(delay, signal)
        const fresh = await this.apps(signal), owner = findApp(fresh, app)
        if (!owner) continue
        if ((positive(expectedPid) && owner.pid !== expectedPid) || (positive(report.pid) && owner.pid !== report.pid)
          || (expectedBundle && owner.bundle_id !== expectedBundle)) return failure('App identity changed while waiting for a window. Capture the intended app again.')
        target = (await this.resolveWindows(app, signal, fresh))[0]
        if (target) break
      }
      if (!target) return failure('No usable window appeared after opening the app. Check list_apps and the intended document; do not repeat focus_app in a loop.')
    }
    const response = await this.call('bring_to_front', windowArgs(target), signal)
    const result = this.actionResult('focus_app', response)
    if (!result.ok) return result
    if (result.effect && result.effect !== 'confirmed') return failure('Window activation was not confirmed. Take a fresh named capture to check it.')
    throwIfAborted(signal)
    this.options.checkConsent?.()
    this.focusedWindow = { target, consentEpoch }
    return { ...result, message: `${result.message} Take a fresh named capture and verify the intended window before input.` }
  }

  private async captureTarget(request: CaptureRequest, target: TargetWindow | undefined, signal?: AbortSignal): Promise<CaptureResult> {
    this.snapshot = undefined; this.elementsValid = false
    return this.recordCapture(request, target, await this.readState(request, target, signal))
  }

  private readState(request: CaptureRequest, target: TargetWindow | undefined, signal?: AbortSignal): Promise<MCPToolCallResult> {
    return this.call(target ? 'get_window_state' : 'get_desktop_state', target ? {
      ...windowArgs(target), include_screenshot: request.mode !== 'ax', include_accessibility_tree: request.mode !== 'vision',
      max_image_dimension: this.options.maxDimension ?? 1568, max_elements: this.options.maxElements ?? 300,
      // The default is Markdown only, without the structured rows and tokens used below.
      ...(request.mode === 'vision' ? {} : { tree_format: 'elements' }),
    } : {}, signal)
  }

  private recordCapture(request: CaptureRequest, target: TargetWindow | undefined, result: MCPToolCallResult, focused?: TargetWindow): CaptureResult {
    requireSuccess(result)
    const state = structured(result), image = request.mode === 'ax' || state.screenshot_frame_valid === false ? undefined : result.content.find(c => c.type === 'image')
    const app = captureApp(request, target, state), unresolved = transientTree(result)
    if (unresolved && !image) throw recapture(`${unresolved}: no accessible controls. Use focus_app for the intended app, then take a named capture`)
    const dims = image?.mimeType === 'image/png' ? pngDimensions(image.data) : { width: 0, height: 0 }
    const width = image ? (positive(state.screenshot_width) ? state.screenshot_width : 0) || dims.width : 0
    const height = image ? (positive(state.screenshot_height) ? state.screenshot_height : 0) || dims.height : 0
    const handles = new Map<number, ElementHandle>(), elements: UIElement[] = [], wb = rec(state.window_bounds)
    const sx = width / (finite(wb.width) || 1), sy = height / (finite(wb.height) || 1)
    // A degraded AX tree can include stale rows. A valid frame is useful on its own, but never mix in those handles.
    const rows = unresolved || request.mode === 'vision' ? [] : recs(state.elements)
    for (const row of rows.slice(0, this.options.maxElements ?? 300)) {
      if (typeof row.element_index !== 'number' || !Number.isSafeInteger(row.element_index) || row.element_index < 0 || typeof row.role !== 'string' || !row.role.trim()) continue
      const index = elements.length + 1, f = rec(row.frame)
      const bounds: readonly [number, number, number, number] | undefined = width && height && ['x', 'y', 'w', 'h'].every(k => typeof f[k] === 'number')
        ? [Math.round((finite(f.x) - finite(wb.x)) * sx), Math.round((finite(f.y) - finite(wb.y)) * sy), Math.max(0, Math.round(finite(f.w) * sx)), Math.max(0, Math.round(finite(f.h) * sy))]
        : undefined
      const token = typeof row.element_token === 'string' && row.element_token ? row.element_token : undefined
      handles.set(index, { role: row.role, ...(token ? { token } : {}), ...(bounds ? { bounds } : {}) })
      const rawLabel = typeof row.label === 'string' ? row.label : ''
      const hidden = row.secure === true || row.is_secure === true || row.protected === true || protectedField({
        index, role: `${row.role} ${row.subrole ?? row.sub_role ?? ''}`, label: rawLabel, attributes: row,
      })
      const val = hidden ? '' : typeof row.value === 'string' ? row.value : typeof row.value === 'number' || typeof row.value === 'boolean' ? String(row.value) : ''
      const label = hidden ? '' : [rawLabel, val ? `value: ${val.slice(0, 160)}` : ''].filter(Boolean).join(' — ').slice(0, 500)
      const attributes: JsonObject = {
        driverIndex: row.element_index, ...(hidden ? { protected: true } : { axLabel: rawLabel }),
        reportedWindow: !!target && state.pid === target.pid && state.window_id === target.window_id,
      }
      if (!hidden && typeof row.identifier === 'string') attributes.identifier = row.identifier
      if (!hidden && (typeof row.value === 'boolean' || typeof row.value === 'number' || (typeof row.value === 'string' && row.value.length <= 160))) attributes.value = row.value
      if (typeof f.x === 'number' && typeof f.y === 'number' && typeof f.w === 'number' && typeof f.h === 'number'
        && [f.x, f.y, f.w, f.h].every(Number.isFinite) && f.w > 0 && f.h > 0) attributes.frame = [f.x, f.y, f.w, f.h]
      elements.push({ index, role: row.role, attributes, ...(label ? { label } : {}), ...(bounds ? { bounds } : {}), ...(target ? { pid: target.pid, windowId: target.window_id } : {}) })
    }
    if (!elements.length && (!image || !width || !height)) {
      throw recapture(`no usable controls or pixels. Use focus_app for the intended app, then take a named capture${screenshotErrorHint(state.screenshot_error)}`)
    }
    const reported = target && echoes(state, target)
    this.snapshot = { request, ...(target ? { target } : {}), verified: !!reported && !unresolved,
      ...(focused && request.app && reported && target?.focus === 'frontmost' && sameWindow(target, focused) ? { delivery: 'focus-requested' } : {}),
      ...(image ? { frameHash: String(Bun.hash(image.data)) } : {}),
      // Compare visible controls and any focus evidence, not per-read AX tokens or snapshot IDs.
      ...(elements.length ? { keyboardContext: String(Bun.hash(JSON.stringify([state.focused_element_index, elements,
        rows.map(row => row.focused ?? row.is_focused)]))) } : {}),
      ...(image && typeof state.capture_id === 'string' && state.capture_id.trim() ? { captureId: state.capture_id } : {}),
      screenshotScale: finite(state.screenshot_scale) || 1, width, height, elements: handles }
    this.elementsValid = true
    const warnings = [
      !target ? 'Desktop scope: full-display native pixels for inspection only. Capture a specific window before input.' : '',
      target?.alternateFor ? 'The first hidden window had no accessible controls. Showing another window of the same app; verify it is the intended one before acting.' : '',
      typeof state.degraded_reason === 'string' ? state.degraded_reason : '',
      request.mode !== 'ax' && !image ? `CuaDriver returned no screenshot/pixel frame; use AX elements or capture again.${screenshotErrorHint(state.screenshot_error)}` : '',
    ].filter(Boolean)
    return {
      mode: request.mode, width, height, elements, backend: 'cua',
      ...(target && reported ? { pid: target.pid, windowId: target.window_id } : {}),
      ...(target && request.app !== undefined ? { resolvedAlias: request.app === String(target.pid) || appKey(displayName(request.app)) === appKey(target.name) ? request.app : target.bundle } : {}),
      ...(app ? { app } : {}), ...(typeof state.window_title === 'string' ? { windowTitle: state.window_title } : {}),
      ...(target?.others && request.app !== undefined ? { otherWindows: target.others } : {}),
      ...(image ? { pngB64: image.data, mediaType: image.mimeType, pngBytesLength: Buffer.byteLength(image.data, 'base64') } : {}),
      ...(warnings.length ? { warning: warnings.join(' ') } : {}),
    }
  }

  private async apps(signal?: AbortSignal): Promise<JsonObject[]> { const r = await this.call('list_apps', {}, signal); requireSuccess(r); return recs(structured(r).apps) }

  /** `wanted` is the ID or title of one window of the app. */
  private async resolveWindows(app: string | undefined, signal?: AbortSignal, knownApps?: readonly JsonObject[], wanted?: string): Promise<TargetWindow[]> {
    const apps = knownApps ?? await this.apps(signal)
    const match = app === undefined ? apps.find(r => r.active === true && positive(r.pid)) : findApp(apps, app)
    if (app !== undefined && (!match || !positive(match.pid) || match.running === false)) return []
    const r = await this.call('list_windows', match && positive(match.pid) ? { pid: match.pid } : { on_screen_only: true }, signal)
    requireSuccess(r)
    const windows = recs(structured(r).windows).filter(usableWindow).filter(w => !match || w.pid === match.pid).sort(compareWindows)
    const front = windows[0]
    if (!front) return []
    // Missing or tied stacking is not permission to use list order, even while the owner is idle.
    const tied = windows.slice(1).some(w => windowPriority(front) === windowPriority(w) &&
      (!Number.isSafeInteger(front.z_index) || !Number.isSafeInteger(w.z_index) || front.z_index === w.z_index))
    if (tied && wanted === undefined) {
      throw new InputRefused(`Ambiguous window order. Name the app and set window to the ID or title you want: ${listWindows(windows)}`)
    }
    const first = wanted === undefined ? front : chooseWindow(windows, wanted)
    const name = typeof match?.name === 'string' ? match.name.trim() : ''
    const bundle = typeof match?.bundle_id === 'string' ? match.bundle_id.trim() : ''
    const focus = appFocus(apps, { pid: first.pid, name, bundle })
    const target = (win: WindowRecord): TargetWindow => {
      const b = rec(win.bounds)
      return { pid: win.pid, window_id: win.window_id, name, bundle, focus, onlyWindow: windows.length === 1,
        fingerprint: JSON.stringify([win.pid, win.window_id, win.title, b.x, b.y, b.width, b.height, win.is_on_screen, win.on_current_space, win.layer]) }
    }
    const siblings = app === undefined ? [] : windows.filter(w => w !== first && titled(w))
    const primary: TargetWindow = { ...target(first), ...(siblings.length ? { others: listWindows(siblings) } : {}),
      ...(wanted === undefined ? {} : { chosen: true, ...(tied || first !== front ? { rear: true } : {}) }) }
    if (wanted !== undefined) return [primary]
    if (!app || first.on_current_space !== true || windows.some(w => w.is_on_screen !== false || w.layer !== 0)) return [primary]
    const others = windows.slice(1).filter(titled), other = others[0]
    return others.length === 1 && other?.on_current_space === false ? [primary, { ...target(other), alternateFor: primary.fingerprint }] : [primary]
  }

  private requireSnapshot(): Snapshot { if (!this.snapshot) throw recapture('no target snapshot'); return this.snapshot }
  private requireWindow(): TargetWindow {
    const target = this.requireSnapshot().target
    if (!target) throw new InputRefused('No window-bound capture')
    return target
  }
  private targetArgs(): JsonObject { return { ...windowArgs(this.requireWindow()), scope: 'window' } }
  private elementArgs(index: number): JsonObject {
    const s = this.requireSnapshot(), h = s.elements.get(index)
    if (!s.target || !this.elementsValid || !h) throw recapture(`missing, unknown, or stale element index ${index}`)
    if (h.token) return { ...windowArgs(s.target), element_token: h.token }
    throw recapture(`driver returned no snapshot-bound handle for element ${index}`)
  }

  private point(x: number | undefined, y: number | undefined, element?: number): { x: number; y: number } {
    const s = this.requireSnapshot()
    if (element !== undefined) {
      this.elementArgs(element)
      const b = s.elements.get(element)?.bounds
      if (!b) throw recapture('element has no screenshot bounds')
      x = b[0] + b[2] / 2; y = b[1] + b[3] / 2
    }
    if (!s.width || !s.height || x === undefined || y === undefined || !Number.isFinite(x) || !Number.isFinite(y) || x < 0 || y < 0 || x >= s.width || y >= s.height) {
      throw recapture('coordinates are outside the last screenshot or no pixel frame is available')
    }
    return { x, y }
  }

  private clickLike(action: string, req: Omit<ClickRequest, 'button' | 'clickCount'>, button: string, count: number, signal?: AbortSignal): Promise<ActionResult> {
    const snap = this.requireSnapshot()
    // A background menu press can raise the app. Route that through the strict foreground checks instead.
    if (snap.delivery !== 'foreground' && (snap.target?.focus !== 'frontmost' || snap.target.rear)) {
      for (const [index, handle] of snap.elements) {
        if (!MENU_ROLE.test(handle.role)) continue
        const box = handle.bounds
        if (req.element === index || (box && req.x !== undefined && req.y !== undefined
          && req.x >= box[0] && req.x < box[0] + box[2] && req.y >= box[1] && req.y < box[1] + box[3])) {
          if (snap.target?.focus === 'background' || snap.target?.focus === 'frontmost') throw new ForegroundRequired('Opening this menu can raise the window')
          throw new InputRefused('Menu target has unknown focus. Use focus_app and capture it again')
        }
      }
    }
    const target: JsonObject = req.element === undefined || count === 3 ? { ...this.targetArgs(), ...this.point(req.x, req.y, req.element) } : this.elementArgs(req.element)
    if (req.element === undefined && snap.captureId) target.capture_id = snap.captureId
    return action === 'double_click' && req.element !== undefined ? this.act(action, 'double_click', target, req.captureAfter, signal) : this.act(action, 'click', { ...target, button, count }, req.captureAfter, signal)
  }

  private async sendInput(tool: WindowInput, args: JsonObject, signal?: AbortSignal, single = true): Promise<MCPToolCallResult> {
    const snap = this.requireSnapshot()
    this.elementsValid = false
    // Window hover uses the agent cursor and set_value uses AX. Neither accepts a mode.
    if (tool === 'move_cursor' || tool === 'set_value') return this.call(tool, args, signal)
    if (snap.delivery === 'focus-requested') throw new ForegroundRequired('The intended window was explicitly focused')
    const mode = snap.delivery ?? 'background'
    const result = await this.call(tool, { ...args, delivery_mode: mode }, signal)
    if (mode === 'background' && single && snap.verified && snap.request.app && backgroundNotSent(tool, result)) {
      throw new ForegroundRequired('CuaDriver could not deliver this input in the background')
    }
    return result
  }

  private async act(action: string, tool: WindowInput, args: JsonObject, captureAfter: boolean, signal?: AbortSignal): Promise<ActionResult> {
    return this.finish(action, await this.sendInput(tool, args, signal), captureAfter, signal)
  }

  private async finish(action: string, result: MCPToolCallResult, captureAfter: boolean, signal?: AbortSignal): Promise<ActionResult> {
    const outcome = this.actionResult(action, result)
    if (!outcome.ok || !captureAfter) return outcome
    const snap = this.snapshot
    try {
      if (!snap?.target) throw recapture('missing original window')
      const follow = snap.delivery === 'foreground' ? 'foreground' : snap.target.focus === 'background' ? 'background' : undefined
      const target = follow ? await this.pinnedWindow(snap.target, snap.request.app, signal, follow) : snap.target
      const capture = await this.captureTarget(snap.request, target, signal)
      if (follow && (capture.pid !== target.pid || capture.windowId !== target.window_id
        || appFocus(await this.apps(signal), target) !== target.focus)) throw recapture('unverified follow-up window')
      return { ...outcome, capture }
    }
    catch (error) { return { ...outcome, message: `${outcome.message ?? ''}; capture_after failed: ${errorMessage(error)}` } }
  }

  private actionResult(action: string, result: MCPToolCallResult): ActionResult {
    const text = textFromResult(result) || JSON.stringify(structured(result)), stale = result.isError === true && STALE_TOKEN_RE.test(text)
    if (stale) this.elementsValid = false
    const data = structured(result), effect = typeof data.effect === 'string' ? data.effect : undefined
    return { action, ok: !rejected(result, data), ...(effect === undefined ? {} : { effect }), message: `CuaDriver: ${text}${stale ? '; capture again before using an element' : ''}` }
  }

  private async call(name: string, args: JsonObject, signal?: AbortSignal): Promise<MCPToolCallResult> {
    if (!this.started) throw new ComputerUseUnavailableError('CuaBackend has not been started; use ComputerUseSession')
    return this.dispatch(name, args, signal)
  }

  private async dispatch(name: string, args: JsonObject, signal?: AbortSignal): Promise<MCPToolCallResult> {
    throwIfAborted(signal)
    this.options.checkConsent?.()
    return this.driver.callTool(name, args, signal, this.options.checkConsent)
  }
}

export const cuaDriverInstallHint = (): string => 'CuaDriver is unavailable. Xerxes installs it automatically on macOS; to retry, run `xerxes install --cua-driver`. If computer_use_cua_driver or XERXES_CUA_DRIVER is set, check that path.'
export const parseCuaWindows = (text: string): JsonObject[] => [...text.matchAll(/^-\s+(.+?)\s+\(pid\s+(\d+)\)\s+.*\[window_id:\s+(\d+)\]/gm)].map(m => ({ app: m[1]?.trim() ?? '', pid: Number(m[2]), window_id: Number(m[3]) }))
export const parseCuaElements = (text: string): UIElement[] =>
  [...text.matchAll(/^\s*(?:-\s+)?\[(\d+)\]\s+(\w+)(?:\s+"([^"]*)"|(?:\s+\(\d+\))?\s+id=([^\s\[\]]*))?/gm)]
    .filter(m => Number(m[1]) > 0)
    .map(m => ({ index: Number(m[1]), role: m[2] ?? '', ...((m[3] ?? m[4]) ? { label: (m[3] ?? m[4] ?? '').trim() } : {}) }))
export function pngDimensions(base64: string): { width: number; height: number } {
  const b = Buffer.from(base64.slice(0, 32), 'base64')
  return b.length >= 24 && b.subarray(0, 8).equals(PNG_SIG) ? { width: b.readUInt32BE(16), height: b.readUInt32BE(20) } : { width: 0, height: 0 }
}

const rec = (v: unknown): JsonObject => (isRecord(v) ? v as JsonObject : {})
const recs = (v: unknown): JsonObject[] => (Array.isArray(v) ? v.filter(isRecord) as JsonObject[] : [])
const finite = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) ? v : 0)
const positive = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v > 0
type WindowRecord = JsonObject & { pid: number; window_id: number }
function usableWindow(w: JsonObject): w is WindowRecord {
  // A pid query returns every layer. Keep normal windows and modal panels, not menus or sharing indicators.
  return (w.layer === undefined || w.layer === 0 || w.layer === 8) && w.kind !== 'window_sharing_indicator'
    && positive(w.pid) && positive(w.window_id) && finite(rec(w.bounds).width) > 0 && finite(rec(w.bounds).height) > 50
}
const titled = (w: WindowRecord): boolean => typeof w.title === 'string' && w.title.trim().length > 0
const listWindows = (windows: readonly WindowRecord[]): string =>
  windows.slice(0, 20).map(w => `${w.window_id} ${titled(w) ? JSON.stringify(String(w.title).trim().slice(0, 80)) : '(untitled)'}`).join(', ')
/** An ID wins, then an exact title, then part of a title. Anything but one match is refused with the list. */
function chooseWindow(windows: readonly WindowRecord[], wanted: string): WindowRecord {
  const key = wanted.trim().toLowerCase(), title = (w: WindowRecord) => typeof w.title === 'string' ? w.title.trim().toLowerCase() : ''
  const byId = windows.find(w => String(w.window_id) === key)
  if (byId) return byId
  const exact = windows.filter(w => title(w) === key), matches = exact.length ? exact : windows.filter(w => title(w).includes(key))
  const [match] = matches
  if (match && matches.length === 1) return match
  throw new InputRefused(`${match ? 'Several windows match' : 'No window matches'} ${JSON.stringify(wanted)}. Use an ID from this list: ${listWindows(windows)}`)
}
// Visible windows are ordered only by stacking. For hidden ones prefer the current Space, then a titled window.
function windowPriority(w: WindowRecord): number {
  if (w.is_on_screen === true) return 4
  return (w.on_current_space === true ? 2 : 0) + Number(titled(w))
}
function compareWindows(a: WindowRecord, b: WindowRecord): number {
  return windowPriority(b) - windowPriority(a) || finite(b.z_index) - finite(a.z_index)
}

const echoes = (state: JsonObject, target: TargetWindow): boolean => state.pid === target.pid && state.window_id === target.window_id
const sameWindow = (a: TargetWindow, b: TargetWindow): boolean => a.pid === b.pid && a.window_id === b.window_id && a.name === b.name && a.bundle === b.bundle
function captureApp(request: CaptureRequest, target: TargetWindow | undefined, state: JsonObject): string {
  const app = typeof state.app_name === 'string' ? state.app_name.trim() : ''
  if (!target) return app
  const requested = request.app ?? (target.name || `pid ${target.pid}`), bound = echoes(state, target)
  if ((state.pid !== undefined && state.pid !== target.pid) || (state.window_id !== undefined && state.window_id !== target.window_id)
    || (target.alternateFor && !bound)) throw targetRefusal(requested, 'Driver window changed (process or window ID mismatch)')
  // Only an echoed pair can disambiguate a missing display name or a bundle ID. Never synthesize identity from the prompt.
  if (target.name && (app || request.app !== undefined || bound) && appKey(app) !== appKey(target.name)) {
    if (!bound || (app && appKey(app) !== appKey(target.bundle))) throw targetRefusal(requested, app || 'no verified app identity')
    return target.name
  }
  return app
}

function windowError(result: MCPToolCallResult): string | undefined {
  if (!result.isError) return undefined
  const state = structured(result), code = state.code ?? rec(state.error).code
  return typeof code === 'string' ? code : /\b(window_id_not_found|ax_window_unresolved|ax_app_launching)\b/.exec(textFromResult(result))?.[1]
}
function transientTree(result: MCPToolCallResult): string | undefined {
  const reason = result.isError ? windowError(result) : structured(result).degraded_reason
  return typeof reason === 'string' ? /\b(ax_window_unresolved|ax_app_launching)\b/.exec(reason)?.[1] : undefined
}

function appFocus(apps: readonly JsonObject[], target: Pick<TargetWindow, 'pid' | 'name' | 'bundle'>): TargetWindow['focus'] {
  const active = apps.filter(r => r.active === true), front = active[0]
  const owners = apps.filter(r => r.pid === target.pid), owner = owners[0]
  if (active.length !== 1 || front?.running !== true || !positive(front.pid) || apps.filter(r => r.pid === front.pid).length !== 1
    || typeof front.name !== 'string' || !front.name.trim() || owners.length !== 1 || owner?.running !== true || !target.name
    || typeof owner.name !== 'string' || owner.name.trim() !== target.name
    || (typeof owner.bundle_id === 'string' ? owner.bundle_id.trim() : '') !== target.bundle) return 'unknown'
  if (front.pid === target.pid) return 'frontmost'
  if (owner.active !== false || appKey(front.name) === appKey(target.name)
    || (target.bundle && typeof front.bundle_id === 'string' && appKey(front.bundle_id) === appKey(target.bundle))) return 'unknown'
  return 'background'
}

const displayName = (app: string): string => app.includes('/') ? app : app.trim().replace(/\.app$/i, '')
function findApp(apps: readonly JsonObject[], app: string): JsonObject | undefined {
  const key = appKey(app)
  const name = appKey(displayName(app))
  const matches = apps.filter(r => positive(r.pid) && r.running !== false && (
    (typeof r.name === 'string' && name && appKey(r.name) === name) || [r.name, r.bundle_id, String(r.pid)].some(v => typeof v === 'string' && appKey(v) === key)))
  if (matches.length > 1) throw targetRefusal(app, 'multiple matching processes')
  return matches[0]
}
const textFromResult = (r: MCPToolCallResult): string => r.content.filter(c => c.type === 'text').map(c => c.text).join('\n')
const recapture = (reason: string): ClientError => new ClientError('computer_use', `CuaDriver: ${reason}; capture again before addressing elements or pixels`)
const throwIfAborted = (signal?: AbortSignal): void => { if (signal?.aborted) throw new ClientError('computer_use', 'computer-use action was cancelled before the driver call') }

function* representations(result: MCPToolCallResult): Generator<JsonObject, void> {
  if (result.structuredContent) yield result.structuredContent
  for (const c of result.content) {
    if (c.type !== 'text') continue
    try { const p: unknown = JSON.parse(c.text); if (isRecord(p)) yield p as JsonObject } catch { /* plain text */ }
  }
}
function structured(result: MCPToolCallResult): JsonObject {
  return representations(result).next().value ?? {}
}
/** A routing refusal is not an acknowledgement. Do not infer one from prose, a code on
 * a successful reply, a drag session, or a reply with conflicting dispatch information. */
function backgroundNotSent(tool: WindowInput, result: MCPToolCallResult): boolean {
  if (tool === 'drag') return false
  const replies = [...representations(result)], data = replies[0] ?? {}, error = rec(data.error)
  if (!result.isError && data.effect !== 'refused') return false
  const code = data.code ?? error.code ?? (result.isError ? textFromResult(result).trim() : undefined)
  for (const part of replies.flatMap(reply => [reply, rec(reply.error)])) {
    if (part.code !== undefined && part.code !== code) return false
    if (part.reason !== undefined && part.reason !== 'popup_menu_would_raise_window') return false
    if ((part.effect !== undefined && part.effect !== 'refused') || part.ok === true || part.success === true
      || (part.sent !== undefined && part.sent !== false) || (part.dispatched !== undefined && part.dispatched !== false)
      || part.dispatch !== undefined || part.outcome !== undefined) return false
  }
  if (code === 'target_focus_unconfirmed') return tool === 'press_key' || tool === 'type_text'
  if (code === 'select_menu_would_raise_window' || code === 'popup_menu_would_raise_window') return tool === 'click' || tool === 'press_key'
  return code === 'background_unavailable'
}
function rejected(result: MCPToolCallResult, data: JsonObject): boolean {
  const code = data.code ?? rec(data.error).code
  return result.isError === true || data.success === false || data.ok === false || data.effect === 'refused'
    || (typeof code === 'string' && REFUSAL_CODES.has(code))
}
function requireSuccess(result: MCPToolCallResult): void {
  if (!rejected(result, structured(result))) return
  const msg = textFromResult(result) || JSON.stringify(structured(result))
  if (PERM_ERROR_RE.test(msg)) throw new ComputerUseUnavailableError(`${PERMISSION_HINT}\n${msg}`)
  throw new ClientError('computer_use', `CuaDriver: ${msg}`)
}
function screenshotErrorHint(value: unknown): string {
  const e = rec(value), code = typeof e.code === 'string' ? e.code.slice(0, 80) : '', reason = typeof e.reason === 'string' ? e.reason.slice(0, 300) : ''
  return !code && !reason ? '' : ` Driver reason${code ? ` (${code})` : ''}: ${reason || 'unspecified'}. Try a named AX capture first. Use focus_app only if raising the window is authorized and necessary.`
}
