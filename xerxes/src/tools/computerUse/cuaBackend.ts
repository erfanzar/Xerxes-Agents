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
import { appKey, InputRefused, protectedField, targetRefusal, type InputTarget } from './inputSafety.js'

export { MCPClientCuaDriverPort, type MCPClientCuaDriverPortOptions } from './cuaDriverPort.js'

export interface CuaDriverMcpPort {
  callTool(name: string, arguments_: JsonObject, signal?: AbortSignal): MCPToolCallResult | Promise<MCPToolCallResult>
  isAvailable(signal?: AbortSignal): boolean | Promise<boolean>
  start?(signal?: AbortSignal): void | Promise<void>
  stop?(signal?: AbortSignal): void | Promise<void>
}
export interface CuaBackendOptions { readonly maxDimension?: number; readonly maxElements?: number; readonly ownsDriver?: boolean }

interface TargetWindow { readonly pid: number; readonly window_id: number; readonly fingerprint: string; readonly name: string; readonly bundle: string }
const windowArgs = (target: TargetWindow) => ({ pid: target.pid, window_id: target.window_id })
interface ElementHandle { readonly driverIndex: number; readonly token?: string; readonly bounds?: readonly [number, number, number, number] }
interface Snapshot {
  readonly target?: TargetWindow; readonly request: CaptureRequest; readonly snapshotId?: string
  readonly screenshotScale: number; readonly width: number; readonly height: number; readonly elements: ReadonlyMap<number, ElementHandle>
}

const PERMISSION_HINT = 'CuaDriver needs Accessibility and Screen Recording permissions under its own identity (com.trycua.driver). Run `cua-driver permissions grant` (or the configured binary with `permissions grant`), then retry. Xerxes never grants permissions or changes driver configuration.'
const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
const KEY_ALIASES: Readonly<Record<string, string>> = { command: 'cmd', control: 'ctrl', option: 'alt', enter: 'return', esc: 'escape', arrowup: 'up', arrowdown: 'down', arrowleft: 'left', arrowright: 'right' }
const KEY_MODIFIERS = new Set(['cmd', 'ctrl', 'alt', 'shift', 'fn'])
const STALE_TOKEN_RE = /stale|snapshot|token/i, PERM_ERROR_RE = /permission|accessibility.*(denied|missing)|screen.recording.*(denied|missing)/i

/** CuaDriver 0.28: exact window targets, opaque AX handles, and screenshot-pixel input. */
export class CuaBackend implements ComputerUseBackend {
  private started = false
  private snapshot: Snapshot | undefined
  private elementsValid = false

  constructor(private readonly driver: CuaDriverMcpPort, private readonly options: CuaBackendOptions = {}) {}

  async isAvailable(signal?: AbortSignal): Promise<boolean> {
    throwIfAborted(signal)
    if (!await this.driver.isAvailable(signal)) throw new ComputerUseUnavailableError(cuaDriverInstallHint())
    return true
  }

  async start(signal?: AbortSignal): Promise<void> {
    if (this.started) return
    await this.isAvailable(signal)
    try {
      await this.driver.start?.(signal)
      const perms = await this.driver.callTool('check_permissions', { prompt: false, probe_direct_capture: false }, signal), state = structured(perms)
      if (perms.isError || state.accessibility !== true || state.screen_recording !== true || state.screen_recording_capturable === false) {
        throw new ComputerUseUnavailableError(`${PERMISSION_HINT}\n${textFromResult(perms)}`)
      }
      this.started = true
    } catch (error) {
      if (this.options.ownsDriver !== false) await this.driver.stop?.()
      if (error instanceof ComputerUseUnavailableError) throw error
      throw new ComputerUseUnavailableError(`CuaDriver is unavailable: ${errorMessage(error)}. ${PERMISSION_HINT}`, error)
    }
  }

  async stop(): Promise<void> {
    this.snapshot = undefined; this.elementsValid = false; this.started = false
    if (this.options.ownsDriver !== false) await this.driver.stop?.()
  }

  async capture(request: CaptureRequest, signal?: AbortSignal): Promise<CaptureResult> {
    this.snapshot = undefined; this.elementsValid = false
    const target = await this.resolveWindow(request.app, signal)
    if (!target && request.app !== undefined) throw targetRefusal(request.app, 'no usable window for that app')
    if (!target && request.mode === 'ax') throw new InputRefused('No window available for AX-only capture')
    return this.captureTarget(request, target, signal)
  }

  async preflight(request: InputTarget, signal?: AbortSignal): Promise<CaptureResult | undefined> {
    const saved = this.snapshot
    if (!saved?.target) throw new InputRefused('No window-bound capture')
    const current = await this.resolveWindow(saved.request.app, signal)
    if (!current || current.fingerprint !== saved.target.fingerprint) throw new InputRefused('Window changed')
    if (request.element === undefined && request.startElement === undefined && request.endElement === undefined) return undefined
    if (saved.request.mode === 'vision') throw new InputRefused('No authorized AX state')
    const live = await this.captureTarget({ mode: 'ax' }, current, signal)
    // Keep pixel scaling and the explicitly requested capture_after mode, but
    // use only handles freshly minted for this exact window.
    const elements = new Map<number, ElementHandle>()
    for (const [index, handle] of this.requireSnapshot().elements) {
      const bounds = saved.elements.get(index)?.bounds
      elements.set(index, { ...handle, ...(bounds ? { bounds } : {}) })
    }
    this.snapshot = { ...this.requireSnapshot(), request: saved.request, width: saved.width, height: saved.height, screenshotScale: saved.screenshotScale, elements }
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
    let result: MCPToolCallResult = { content: [{ type: 'text', text: 'No scroll requested (zero deltas).' }] }
    for (const [delta, pos, neg] of [[req.dy, 'down', 'up'], [req.dx, 'right', 'left']] as const) {
      if (!delta) continue
      this.elementsValid = false
      result = await this.call('scroll', { ...target, direction: delta > 0 ? pos : neg, amount: Math.min(50, Math.max(1, Math.round(Math.abs(delta) / 40))), by: 'line' }, signal)
      if (result.isError) break
    }
    return this.finish('scroll', result, req.captureAfter, signal)
  }

  async type(req: TextRequest, signal?: AbortSignal): Promise<ActionResult> {
    const target = req.element === undefined ? await this.keyboardTarget(signal) : this.elementArgs(req.element)
    return this.act('type', 'type_text', { ...target, text: req.text }, req.captureAfter, signal)
  }

  async key(req: KeyRequest, signal?: AbortSignal): Promise<ActionResult> {
    const norm = req.key.toLowerCase().split('+').map(p => { const k = p.trim(); return KEY_ALIASES[k] ?? k })
    if (norm.some(k => !k) || norm.slice(0, -1).some(k => !KEY_MODIFIERS.has(k))) {
      return { action: 'key', ok: false, message: 'CuaDriver: invalid key chord; use command+a, shift+tab, or Enter' }
    }
    const target = await this.keyboardTarget(signal)
    return norm.length > 1
      ? this.act('key', 'hotkey', { ...target, keys: norm }, req.captureAfter, signal)
      : this.act('key', 'press_key', { ...target, key: norm[0] ?? '' }, req.captureAfter, signal)
  }

  async mouseMove(req: MouseMoveRequest, signal?: AbortSignal): Promise<ActionResult> {
    const snap = this.requireSnapshot()
    const target: JsonObject = snap.target ? { kind: 'window', ...windowArgs(snap.target) } : { kind: 'desktop', display_id: 'primary' }
    return this.act('mouse_move', 'move_cursor', { target, scope: snap.target ? 'window' : 'desktop', ...this.point(req.x, req.y) }, req.captureAfter, signal)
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

  async focusApp(app: string, signal?: AbortSignal): Promise<ActionResult> {
    this.snapshot = undefined; this.elementsValid = false
    let match = findApp(await this.apps(signal), app)
    if (!match || !positive(match.pid) || match.running === false) {
      if (!app.trim() || /^\d+$/.test(app.trim())) return { action: 'focus_app', ok: false, message: 'CuaDriver: no running app for that pid; launching requires an app name' }
      const launched = await this.call('launch_app', { name: app }, signal)
      if (launched.isError) return this.actionResult('focus_app', launched)
      match = findApp(await this.apps(signal), app)
    }
    if (!match || !positive(match.pid)) return { action: 'focus_app', ok: false, message: `CuaDriver: app is not running after launch: ${app}` }
    return this.actionResult('focus_app', await this.call('bring_to_front', { pid: match.pid }, signal))
  }

  private async captureTarget(request: CaptureRequest, target: TargetWindow | undefined, signal?: AbortSignal): Promise<CaptureResult> {
    this.snapshot = undefined; this.elementsValid = false
    const result = await this.call(target ? 'get_window_state' : 'get_desktop_state', target ? {
      ...windowArgs(target), include_screenshot: request.mode !== 'ax', include_accessibility_tree: request.mode !== 'vision',
      max_dimension: this.options.maxDimension ?? 1568, max_elements: this.options.maxElements ?? 300,
    } : {}, signal)
    requireSuccess(result)
    const state = structured(result), image = request.mode === 'ax' || state.screenshot_frame_valid === false ? undefined : result.content.find(c => c.type === 'image')
    let app = typeof state.app_name === 'string' ? state.app_name.trim() : ''
    if (target) {
      const requested = request.app ?? (target.name || `pid ${target.pid}`)
      if ((state.pid !== undefined && state.pid !== target.pid) || (state.window_id !== undefined && state.window_id !== target.window_id)) {
        throw targetRefusal(requested, 'Driver window changed (process or window ID mismatch)')
      }
      // Only a matching pair echoed by the driver can disambiguate a missing
      // display name or a bundle ID. Never synthesize identity from the prompt.
      if (target.name && (app || request.app !== undefined || state.pid === target.pid && state.window_id === target.window_id) && appKey(app) !== appKey(target.name)) {
        const bound = state.pid === target.pid && state.window_id === target.window_id
        if (!bound || (app && appKey(app) !== appKey(target.bundle))) throw targetRefusal(requested, app || 'no verified app identity')
        app = target.name
      }
    }
    const dims = image?.mimeType === 'image/png' ? pngDimensions(image.data) : { width: 0, height: 0 }
    const width = image ? (positive(state.screenshot_width) ? state.screenshot_width : 0) || dims.width : 0
    const height = image ? (positive(state.screenshot_height) ? state.screenshot_height : 0) || dims.height : 0
    const handles = new Map<number, ElementHandle>(), elements: UIElement[] = [], wb = rec(state.window_bounds)
    const sx = width / (finite(wb.width) || 1), sy = height / (finite(wb.height) || 1)
    for (const row of recs(state.elements).slice(0, this.options.maxElements ?? 300)) {
      if (typeof row.element_index !== 'number' || !Number.isSafeInteger(row.element_index) || row.element_index < 0 || typeof row.role !== 'string' || !row.role.trim()) continue
      const index = elements.length + 1, f = rec(row.frame)
      const bounds: readonly [number, number, number, number] | undefined = width && height && ['x', 'y', 'w', 'h'].every(k => typeof f[k] === 'number')
        ? [Math.round((finite(f.x) - finite(wb.x)) * sx), Math.round((finite(f.y) - finite(wb.y)) * sy), Math.max(0, Math.round(finite(f.w) * sx)), Math.max(0, Math.round(finite(f.h) * sy))]
        : undefined
      const token = typeof row.element_token === 'string' && row.element_token ? row.element_token : undefined
      handles.set(index, { driverIndex: row.element_index, ...(token ? { token } : {}), ...(bounds ? { bounds } : {}) })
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
    this.snapshot = { request, ...(target ? { target } : {}), ...(typeof state.snapshot_id === 'string' ? { snapshotId: state.snapshot_id } : {}), screenshotScale: finite(state.screenshot_scale) || 1, width, height, elements: handles }
    this.elementsValid = true
    const warnings = [
      !target ? 'Desktop scope: full-display native pixels; CuaDriver does not support max_dimension for desktop captures.' : '',
      typeof state.degraded_reason === 'string' ? state.degraded_reason : '',
      request.mode !== 'ax' && !image ? `CuaDriver returned no screenshot/pixel frame; use AX elements or capture again.${screenshotErrorHint(state.screenshot_error)}` : '',
    ].filter(Boolean)
    return {
      mode: request.mode, width, height, elements, backend: 'cua',
      ...(target && request.app !== undefined ? { resolvedAlias: request.app === String(target.pid) ? String(target.pid) : target.bundle } : {}),
      ...(app ? { app } : {}), ...(typeof state.window_title === 'string' ? { windowTitle: state.window_title } : {}),
      ...(image ? { pngB64: image.data, mediaType: image.mimeType, pngBytesLength: Buffer.byteLength(image.data, 'base64') } : {}),
      ...(warnings.length ? { warning: warnings.join(' ') } : {}),
    }
  }

  private async apps(signal?: AbortSignal): Promise<JsonObject[]> { const r = await this.call('list_apps', {}, signal); requireSuccess(r); return recs(structured(r).apps) }

  private async resolveWindow(app: string | undefined, signal?: AbortSignal): Promise<TargetWindow | undefined> {
    const apps = await this.apps(signal)
    const match = app === undefined ? apps.find(r => r.active === true && positive(r.pid)) : findApp(apps, app)
    if (app !== undefined && (!match || !positive(match.pid) || match.running === false)) return undefined
    const r = await this.call('list_windows', match && positive(match.pid) ? { pid: match.pid } : { on_screen_only: true }, signal)
    requireSuccess(r)
    const win = recs(structured(r).windows)
      .filter(w => positive(w.pid) && positive(w.window_id) && (!match || w.pid === match.pid) && finite(rec(w.bounds).width) > 0 && finite(rec(w.bounds).height) > 50)
      .sort((a, b) => Number(b.on_current_space === true) - Number(a.on_current_space === true)
        || Number(b.is_on_screen === true) - Number(a.is_on_screen === true)
        || Number(typeof b.title === 'string' && b.title.trim().length > 0) - Number(typeof a.title === 'string' && a.title.trim().length > 0)
        || finite(a.z_index) - finite(b.z_index))[0]
    if (!win || !positive(win.pid) || !positive(win.window_id)) return undefined
    const b = rec(win.bounds)
    const name = typeof match?.name === 'string' ? match.name.trim() : ''
    const bundle = typeof match?.bundle_id === 'string' ? match.bundle_id.trim() : ''
    return { pid: win.pid, window_id: win.window_id, name, bundle, fingerprint: JSON.stringify([name, bundle, win.pid, win.window_id, win.title, b.x, b.y, b.width, b.height, win.is_on_screen, win.on_current_space]) }
  }

  private requireSnapshot(): Snapshot { if (!this.snapshot) throw recapture('no target snapshot'); return this.snapshot }
  private targetArgs(): JsonObject { const s = this.requireSnapshot(); return s.target ? { ...windowArgs(s.target), scope: 'window' } : { scope: 'desktop' } }
  private elementArgs(index: number): JsonObject {
    const s = this.requireSnapshot(), h = s.elements.get(index)
    if (!s.target || !this.elementsValid || !h) throw recapture(`missing, unknown, or stale element index ${index}`)
    if (h.token) return { ...windowArgs(s.target), element_token: h.token }
    if (s.snapshotId) return { ...windowArgs(s.target), element_index: h.driverIndex, snapshot_id: s.snapshotId }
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

  private async keyboardTarget(signal?: AbortSignal): Promise<JsonObject> {
    if (this.snapshot) return this.targetArgs()
    const app = (await this.apps(signal)).find(r => r.active === true && positive(r.pid))
    return app && positive(app.pid) ? { pid: app.pid } : { scope: 'desktop' }
  }

  private clickLike(action: string, req: Omit<ClickRequest, 'button' | 'clickCount'>, button: string, count: number, signal?: AbortSignal): Promise<ActionResult> {
    const target = req.element === undefined || count === 3 ? { ...this.targetArgs(), ...this.point(req.x, req.y, req.element) } : this.elementArgs(req.element)
    return action === 'double_click' && req.element !== undefined ? this.act(action, 'double_click', target, req.captureAfter, signal) : this.act(action, 'click', { ...target, button, count }, req.captureAfter, signal)
  }

  private async act(action: string, tool: string, args: JsonObject, captureAfter: boolean, signal?: AbortSignal): Promise<ActionResult> {
    this.elementsValid = false
    return this.finish(action, await this.call(tool, args, signal), captureAfter, signal)
  }

  private async finish(action: string, result: MCPToolCallResult, captureAfter: boolean, signal?: AbortSignal): Promise<ActionResult> {
    const outcome = this.actionResult(action, result)
    if (!outcome.ok || !captureAfter) return outcome
    const snap = this.snapshot
    try { return { ...outcome, capture: snap ? await this.captureTarget(snap.request, snap.target, signal) : await this.capture({ mode: 'som' }, signal) } }
    catch (error) { return { ...outcome, message: `${outcome.message ?? ''}; capture_after failed: ${errorMessage(error)}` } }
  }

  private actionResult(action: string, result: MCPToolCallResult): ActionResult {
    const text = textFromResult(result) || JSON.stringify(structured(result)), stale = result.isError === true && STALE_TOKEN_RE.test(text)
    if (stale) this.elementsValid = false
    const data = structured(result)
    return { action, ok: result.isError !== true && data.success !== false && data.ok !== false, message: `CuaDriver: ${text}${stale ? '; capture again before using an element' : ''}` }
  }

  private async call(name: string, args: JsonObject, signal?: AbortSignal): Promise<MCPToolCallResult> {
    throwIfAborted(signal)
    if (!this.started) throw new ComputerUseUnavailableError('CuaBackend has not been started; use ComputerUseSession')
    return this.driver.callTool(name, args, signal)
  }
}

export const cuaDriverInstallHint = (): string => `CuaDriver is unavailable. Install CuaDriver 0.28 or set computer_use_cua_driver / XERXES_CUA_DRIVER to its absolute binary path. ${PERMISSION_HINT}`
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
function findApp(apps: readonly JsonObject[], app: string): JsonObject | undefined {
  const key = appKey(app)
  const matches = apps.filter(r => positive(r.pid) && r.running !== false && [r.name, r.bundle_id, String(r.pid)].some(v => typeof v === 'string' && appKey(v) === key))
  if (matches.length > 1) throw targetRefusal(app, 'multiple matching processes')
  return matches[0]
}
const textFromResult = (r: MCPToolCallResult): string => r.content.filter(c => c.type === 'text').map(c => c.text).join('\n')
const recapture = (reason: string): ClientError => new ClientError('computer_use', `CuaDriver: ${reason}; capture again before addressing elements or pixels`)
const throwIfAborted = (signal?: AbortSignal): void => { if (signal?.aborted) throw new ClientError('computer_use', 'computer-use action was cancelled before the driver call') }

function structured(result: MCPToolCallResult): JsonObject {
  if (result.structuredContent) return result.structuredContent
  for (const c of result.content) { if (c.type === 'text') { try { const p: unknown = JSON.parse(c.text); if (isRecord(p)) return p as JsonObject } catch { /* plain text */ } } }
  return {}
}
function requireSuccess(result: MCPToolCallResult): void {
  if (!result.isError) return
  const msg = textFromResult(result) || JSON.stringify(structured(result))
  if (PERM_ERROR_RE.test(msg)) throw new ComputerUseUnavailableError(`${PERMISSION_HINT}\n${msg}`)
  throw new ClientError('computer_use', `CuaDriver: ${msg}`)
}
function screenshotErrorHint(value: unknown): string {
  const e = rec(value), code = typeof e.code === 'string' ? e.code.slice(0, 80) : '', reason = typeof e.reason === 'string' ? e.reason.slice(0, 300) : ''
  return !code && !reason ? '' : ` Driver reason${code ? ` (${code})` : ''}: ${reason || 'unspecified'}. If the window is off-screen or minimized, focus_app to bring it forward, then capture again.`
}
