// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'
import { existsSync } from 'node:fs'
import { unlink } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ConfigurationError, ValidationError } from '../../core/errors.js'
import { errorMessage, isRecord } from '../../core/parse.js'
import {
  ComputerUseUnavailableError,
  type ActionResult, type CaptureRequest, type CaptureResult, type ClickRequest, type ComputerUsePort,
  type DragRequest, type KeyRequest, type MouseMoveRequest, type ScrollRequest, type SetValueRequest, type TextRequest,
} from './backend.js'
import { targetRefusal } from './inputSafety.js'
import {
  AX_CONTROL_ROLES, AX_SENSITIVE_LABEL, JXA_NAMED_AX, JXA_CLICK, JXA_CURSOR_POSITION, JXA_DRAG, JXA_FOCUS_APP, JXA_KEY_CHORD,
  JXA_LIST_APPS, JXA_MOUSE_MOVE, JXA_SCREEN_INFO, JXA_SCROLL, JXA_TYPE, KEY_CODES, MODIFIER_ALIASES,
} from './macosScripts.js'

export { createMacOSComputerUseToolOptions } from './host.js'

const DEFAULT_MAX_CAPTURE_EDGE = 1568, MIN_CAPTURE_EDGE = 256, MAX_CAPTURE_EDGE = 8_192
const DEFAULT_JPEG_QUALITY = 70, MIN_JPEG_QUALITY = 1, MAX_JPEG_QUALITY = 100
const DEFAULT_SCREENCAPTURE = '/usr/sbin/screencapture', DEFAULT_SIPS = '/usr/bin/sips', DEFAULT_OSASCRIPT = '/usr/bin/osascript'
const DRAG_STEPS = 24, PIXELS_PER_SCROLL_LINE = 40
const PERMISSION_PROBLEM = /assistive|accessibility|screen recording|not permitted|not allowed|denied|could not create image/i
const PERMISSION_HINT = 'macOS blocked the action. Grant Screen Recording and Accessibility to the app that runs Xerxes (Xerxes Agents for the desktop app, VS Code for the extension, or your terminal app) in System Settings > Privacy & Security, then relaunch that app and retry.'

export interface MacOSCommandResult { readonly code: number; readonly stderr: string; readonly stdout: string }
export type MacOSCommandRunner = (argv: readonly string[], signal?: AbortSignal) => Promise<MacOSCommandResult>
export interface ComputerUseCaptureBounds { readonly jpegQuality: number; readonly maxCaptureEdge: number }
export interface MacOSComputerUsePortOptions {
  readonly fileExists?: (path: string) => boolean; readonly jpegQuality?: number; readonly maxCaptureEdge?: number
  readonly osascriptPath?: string; readonly platform?: string; readonly readFile?: (path: string) => Promise<Uint8Array>
  readonly removeFile?: (path: string) => Promise<void>; readonly runner?: MacOSCommandRunner; readonly screencapturePath?: string
  readonly sipsPath?: string; readonly sleep?: (ms: number, signal?: AbortSignal) => Promise<void>; readonly tmpDir?: string; readonly uniqueId?: () => string
}

interface ScreenInfo { readonly backingScale: number; readonly logicalHeight: number; readonly logicalWidth: number }

async function defaultRunner(argv: readonly string[], signal?: AbortSignal): Promise<MacOSCommandResult> {
  signal?.throwIfAborted()
  const [command, ...args] = argv
  if (command === undefined) throw new Error('macOS command runner requires an executable')
  const proc = Bun.spawn([command, ...args], { stderr: 'pipe', stdout: 'pipe' })
  const onAbort = (): void => { try { proc.kill() } catch { /* already exited */ } }
  signal?.addEventListener('abort', onAbort, { once: true })
  try {
    const [stdout, stderr, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited])
    return { code, stderr, stdout }
  } finally { signal?.removeEventListener('abort', onAbort) }
}

async function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0 || signal?.aborted) return
  await new Promise<void>(resolve => {
    const onAbort = (): void => { clearTimeout(timer); resolve() }
    const timer = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve() }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

/** Zero-install macOS desktop backend using screencapture, sips, and argv-only JXA. */
export class MacOSComputerUsePort implements ComputerUsePort {
  private namedObservation = false
  private coordinateScale = 1
  private screenInfoCache: ScreenInfo | undefined
  private readonly cfg: {
    readonly fileExists: (path: string) => boolean; readonly jpegQuality: number; readonly maxCaptureEdge: number
    readonly osascript: string; readonly platform: string; readonly readFile: (path: string) => Promise<Uint8Array>
    readonly removeFile: (path: string) => Promise<void>; readonly runner: MacOSCommandRunner; readonly screencapture: string
    readonly sips: string; readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>; readonly tmpDir: string; readonly uniqueId: () => string
  }

  constructor(options: MacOSComputerUsePortOptions = {}) {
    this.cfg = {
      fileExists: options.fileExists ?? existsSync,
      jpegQuality: boundedOption(options.jpegQuality ?? DEFAULT_JPEG_QUALITY, 'jpegQuality', MIN_JPEG_QUALITY, MAX_JPEG_QUALITY),
      maxCaptureEdge: boundedOption(options.maxCaptureEdge ?? DEFAULT_MAX_CAPTURE_EDGE, 'maxCaptureEdge', MIN_CAPTURE_EDGE, MAX_CAPTURE_EDGE),
      osascript: options.osascriptPath ?? DEFAULT_OSASCRIPT,
      platform: options.platform ?? process.platform,
      readFile: options.readFile ?? (async path => new Uint8Array(await Bun.file(path).arrayBuffer())),
      removeFile: options.removeFile ?? (path => unlink(path).then(() => undefined, () => undefined)),
      runner: options.runner ?? defaultRunner,
      screencapture: options.screencapturePath ?? DEFAULT_SCREENCAPTURE,
      sips: options.sipsPath ?? DEFAULT_SIPS,
      sleep: options.sleep ?? defaultSleep,
      tmpDir: options.tmpDir ?? tmpdir(),
      uniqueId: options.uniqueId ?? (() => crypto.randomUUID()),
    }
  }

  isAvailable(): boolean {
    const c = this.cfg
    return c.platform === 'darwin' && c.fileExists(c.screencapture) && c.fileExists(c.sips) && c.fileExists(c.osascript)
  }

  /** No titles, content or pixels. Global JXA input must not cross a focus,
   * stacking order or window geometry change during the decision interval. */
  async windowStamp(signal?: AbortSignal): Promise<string> {
    const script = `function run(){
      ObjC.import('AppKit');ObjC.import('CoreGraphics');
      var pid=Number($.NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier);
      // A CF return value is an opaque ref in JXA until it is cast; unwrapping it directly yields a function.
      var windows=ObjC.deepUnwrap(ObjC.castRefToObject($.CGWindowListCopyWindowInfo(1,0)));
      if(!pid||!windows||!windows.length) throw Error('Missing native window state');
      return JSON.stringify([pid,windows.map(function(w){var b=w.kCGWindowBounds;
        return [w.kCGWindowOwnerPID,w.kCGWindowNumber,b.X,b.Y,b.Width,b.Height];})]);
    }`
    const stamp = await this.runJxa(script, [], signal)
    if (!stamp.ok || !stamp.message.trim()) throw new ComputerUseUnavailableError('Cannot establish native window state')
    return stamp.message.trim()
  }

  async capture(request: CaptureRequest, signal?: AbortSignal): Promise<CaptureResult> {
    if (request.mode === 'ax' && request.app !== undefined) {
      this.namedObservation = true
      return this.observeApp(request.app.trim(), signal)
    }
    if (request.mode === 'ax') throw new ComputerUseUnavailableError('mode="ax" needs app on the built-in macOS backend: pass a running app name from list_apps, or use mode="vision" for a full-screen screenshot')
    if (request.app !== undefined) throw new ComputerUseUnavailableError('The macOS fallback cannot isolate an app; refusing full-screen capture. Omit app to capture the whole screen, or use mode="ax" with app to read its control labels')
    const path = join(this.cfg.tmpDir, `xerxes-cua-${this.cfg.uniqueId()}.png`)
    const jpegPath = join(this.cfg.tmpDir, `xerxes-cua-${this.cfg.uniqueId()}.jpg`)
    try {
      await this.mustRun([this.cfg.screencapture, '-x', '-t', 'png', path], signal)
      const pixels = await this.imageDimensions(path, signal), screen = await this.screenInfo(pixels, signal)
      const logicalWidth = Math.max(1, Math.round(pixels.width / screen.backingScale))
      const logicalHeight = Math.max(1, Math.round(pixels.height / screen.backingScale))
      const scale = Math.min(1, this.cfg.maxCaptureEdge / Math.max(logicalWidth, logicalHeight))
      const targetWidth = Math.max(1, Math.round(logicalWidth * scale)), targetHeight = Math.max(1, Math.round(logicalHeight * scale))
      let mediaType = 'image/jpeg', warning: string | undefined, capturePath = jpegPath
      try {
        const resize = targetWidth !== pixels.width || targetHeight !== pixels.height ? ['-z', String(targetHeight), String(targetWidth)] : []
        await this.mustRun([this.cfg.sips, '-s', 'format', 'jpeg', '-s', 'formatOptions', String(this.cfg.jpegQuality), ...resize, path, '--out', jpegPath], signal)
      } catch (error) {
        mediaType = 'image/png'; capturePath = path
        warning = `screenshot could not be downscaled/recompressed (${errorMessage(error)}); full-size ${pixels.width}x${pixels.height} PNG kept inline`
      }
      const bytes = await this.cfg.readFile(capturePath)
      const shownWidth = mediaType === 'image/jpeg' ? targetWidth : pixels.width
      const shownHeight = mediaType === 'image/jpeg' ? targetHeight : pixels.height
      this.coordinateScale = shownWidth / logicalWidth
      this.namedObservation = false
      return {
        backend: 'macos', elements: [], height: shownHeight, mediaType, mode: request.mode,
        pngB64: Buffer.from(bytes).toString('base64'), pngBytesLength: bytes.length, width: shownWidth,
        ...(warning === undefined ? {} : { warning }),
      }
    } finally { await Promise.all([this.cfg.removeFile(path), this.cfg.removeFile(jpegPath)]) }
  }

  click(req: ClickRequest, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('click', req, 'left', req.clickCount, signal) }
  doubleClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('double_click', req, 'left', 2, signal) }
  tripleClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('triple_click', req, 'left', 3, signal) }
  rightClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('right_click', req, 'right', 1, signal) }
  middleClick(req: Omit<ClickRequest, 'button' | 'clickCount'>, signal?: AbortSignal): Promise<ActionResult> { return this.clickLike('middle_click', req, 'middle', 1, signal) }
  mouseMove(req: MouseMoveRequest, signal?: AbortSignal): Promise<ActionResult> { const p = this.logicalPoint(req.x, req.y); return this.runJxaAction('mouse_move', JXA_MOUSE_MOVE, [String(p.x), String(p.y)], req.captureAfter, signal) }
  type(req: TextRequest, signal?: AbortSignal): Promise<ActionResult> {
    return req.element !== undefined
      ? Promise.resolve({ action: 'type', ok: false, message: 'element-targeted type requires an accessibility-tree backend; capture and click by x/y first' })
      : this.runJxaAction('type', JXA_TYPE, [req.text], req.captureAfter, signal)
  }
  setValue(_req: SetValueRequest): Promise<ActionResult> {
    return Promise.resolve({ action: 'set_value', ok: false, message: 'set_value needs an accessibility-tree backend, which this zero-install port does not have. Click the field by x/y coordinates and use type instead.' })
  }
  async wait(ms: number, signal?: AbortSignal): Promise<ActionResult> { await this.cfg.sleep(ms, signal); return { action: 'wait', message: `waited ${ms}ms`, ok: true } }

  drag(req: DragRequest, signal?: AbortSignal): Promise<ActionResult> {
    if (req.startX === undefined || req.startY === undefined) return Promise.resolve({ action: 'drag', ok: false, message: 'drag requires start_x/start_y coordinates on this backend' })
    if (req.endX === undefined || req.endY === undefined) return Promise.resolve({ action: 'drag', ok: false, message: 'drag requires end_x/end_y coordinates on this backend' })
    const a = this.logicalPoint(req.startX, req.startY), b = this.logicalPoint(req.endX, req.endY)
    return this.runJxaAction('drag', JXA_DRAG, [String(a.x), String(a.y), String(b.x), String(b.y), String(DRAG_STEPS)], req.captureAfter, signal)
  }

  async scroll(req: ScrollRequest, signal?: AbortSignal): Promise<ActionResult> {
    if (req.element !== undefined) return { action: 'scroll', ok: false, message: 'element-targeted scroll requires an accessibility-tree backend; pass x/y or scroll at the cursor' }
    if (req.x !== undefined && req.y !== undefined) {
      const p = this.logicalPoint(req.x, req.y)
      const moved = await this.runJxaAction('scroll', JXA_MOUSE_MOVE, [String(p.x), String(p.y)], false, signal)
      if (!moved.ok) return moved
    }
    return this.runJxaAction('scroll', JXA_SCROLL, [String(-scrollLines(req.dy)), String(-scrollLines(req.dx))], req.captureAfter, signal)
  }

  key(req: KeyRequest, signal?: AbortSignal): Promise<ActionResult> {
    const chord = parseChord(req.key)
    if (!chord) return Promise.resolve({ action: 'key', ok: false, message: `unknown key in chord "${req.key}"; use names like enter, tab, a, f5, or modifiers command+shift+...` })
    return this.runJxaAction('key', JXA_KEY_CHORD, [String(chord.keyCode), chord.cmd ? '1' : '0', chord.shift ? '1' : '0', chord.alt ? '1' : '0', chord.ctrl ? '1' : '0'], req.captureAfter, signal)
  }

  async listApps(signal?: AbortSignal): Promise<ActionResult> {
    const r = await this.runJxa(JXA_LIST_APPS, [], signal)
    if (!r.ok) return { action: 'list_apps', message: r.message, ok: false }
    const apps = r.message.split(',').map(n => n.trim()).filter(Boolean)
    return { action: 'list_apps', message: apps.join(', '), meta: { apps }, ok: true }
  }

  async focusApp(app: string, signal?: AbortSignal): Promise<ActionResult> {
    if (!app.trim()) return { action: 'focus_app', message: 'app must not be empty', ok: false }
    const r = await this.runJxa(JXA_FOCUS_APP, [app], signal)
    if (!r.ok) return { action: 'focus_app', message: r.message, ok: false }
    return r.message.trim() === 'ok' ? { action: 'focus_app', message: `focused ${app}`, ok: true } : { action: 'focus_app', message: `no running app matches "${app}"`, ok: false }
  }

  async cursorPosition(signal?: AbortSignal): Promise<ActionResult> {
    const r = await this.runJxa(JXA_CURSOR_POSITION, [], signal)
    if (!r.ok) return { action: 'cursor_position', message: r.message, ok: false }
    const parts = r.message.trim().split(','), x = Number(parts[0]), y = Number(parts[1])
    if (parts.length !== 2 || !Number.isFinite(x) || !Number.isFinite(y)) return { action: 'cursor_position', message: `could not parse cursor position from "${r.message.trim()}"`, ok: false }
    return { action: 'cursor_position', message: `cursor at ${Math.round(x)}, ${Math.round(y)}`, meta: { x: Math.round(x), y: Math.round(y) }, ok: true }
  }

  private clickLike(action: string, req: { readonly captureAfter: boolean; readonly x?: number; readonly y?: number }, button: string, count: number, signal?: AbortSignal): Promise<ActionResult> {
    if (req.x === undefined || req.y === undefined) return Promise.resolve({ action, ok: false, message: `${action} needs x/y coordinates on this backend; element addressing requires an accessibility-tree backend` })
    const p = this.logicalPoint(req.x, req.y)
    return this.runJxaAction(action, JXA_CLICK, [String(p.x), String(p.y), button, String(Math.max(1, Math.round(count)))], req.captureAfter, signal)
  }

  private logicalPoint(x: number, y: number): { readonly x: number; readonly y: number } { const s = this.coordinateScale || 1; return { x: Math.round(x / s), y: Math.round(y / s) } }

  private async observeApp(app: string, signal?: AbortSignal): Promise<CaptureResult> {
    if (!app || app.length > 256 || /[\p{Cc}\p{Zl}\p{Zp}]/u.test(app)) throw new ComputerUseUnavailableError('Provide an exact running app name or bundle ID')
    const timeout = AbortSignal.timeout(5_000)
    const result = await this.runJxa(JXA_NAMED_AX, [JSON.stringify(app)], signal ? AbortSignal.any([signal, timeout]) : timeout)
    signal?.throwIfAborted()
    if (timeout.aborted) throw targetRefusal(app, 'AX observation timed out')
    const unavailable = new ComputerUseUnavailableError('Named AX observation unavailable; check Accessibility access')
    if (!result.ok || result.message.length > 65_536) throw unavailable
    const raw = result.message.trim()
    switch (raw) {
      case 'missing-app': throw targetRefusal(app, 'no matching running app')
      case 'ambiguous-app': throw targetRefusal(app, 'ambiguous running app; use a unique bundle ID')
      case 'missing-window': throw targetRefusal(app, 'no accessible AX window')
      case 'ambiguous-window': throw targetRefusal(app, 'ambiguous AX target with multiple windows')
    }
    let payload: unknown
    try { payload = JSON.parse(raw) } catch { throw unavailable }
    if (!isRecord(payload)) throw unavailable
    const { localizedName, rows } = payload
    if (typeof localizedName !== 'string' || !localizedName.trim() || localizedName.length > 256 || /[\p{Cc}\p{Zl}\p{Zp}]/u.test(localizedName)) throw unavailable
    if (!Array.isArray(rows) || rows.length > 100) throw unavailable
    const elements = rows.map((row: unknown, i) => {
      if (!isRecord(row) || typeof row.role !== 'string' || !AX_CONTROL_ROLES.some(role => role === row.role)
        || typeof row.label !== 'string' || !row.label || row.label.length > 96 || AX_SENSITIVE_LABEL.test(row.label)
        || /[\p{Cc}\p{Zl}\p{Zp}]/u.test(row.label)) throw unavailable
      return { index: i + 1, role: row.role, label: row.label }
    })
    return { app: localizedName.trim(), ...(typeof payload.bundle === 'string' ? { resolvedAlias: payload.bundle } : {}),
      backend: 'macos', elements, height: 0, mode: 'ax', width: 0,
      warning: 'Limited read-only AX control labels; these indices cannot be used for input' }
  }

  private async runJxaAction(action: string, script: string, args: readonly string[], captureAfter: boolean, signal?: AbortSignal): Promise<ActionResult> {
    if (this.namedObservation) return { action, message: 'Named AX observation is read-only; refusing global input', ok: false }
    const r = await this.runJxa(script, args, signal)
    if (!r.ok) return { action, message: r.message, ok: false }
    if (!captureAfter) return { action, message: 'ok', ok: true }
    try { return { action, capture: await this.capture({ mode: 'vision' }, signal), message: 'ok', ok: true } }
    catch (error) { return { action, message: `ok (capture_after failed: ${errorMessage(error)})`, ok: true } }
  }

  private async runJxa(script: string, args: readonly string[], signal?: AbortSignal): Promise<{ readonly message: string; readonly ok: boolean }> {
    signal?.throwIfAborted()
    try {
      const r = await this.cfg.runner([this.cfg.osascript, '-l', 'JavaScript', '-e', script, ...args], signal)
      return r.code === 0 ? { message: r.stdout, ok: true } : { message: permissionHint(r.stderr.trim() || `osascript exited ${r.code}`), ok: false }
    } catch (error) { return { message: permissionHint(errorMessage(error)), ok: false } }
  }

  private async mustRun(argv: readonly string[], signal?: AbortSignal): Promise<MacOSCommandResult> {
    let r: MacOSCommandResult
    try { r = await this.cfg.runner(argv, signal) }
    catch (error) { throw new ComputerUseUnavailableError(permissionHint(errorMessage(error)), error) }
    if (r.code !== 0) throw new ComputerUseUnavailableError(permissionHint(r.stderr.trim() || `${argv[0]} exited ${r.code}`))
    return r
  }

  private async imageDimensions(path: string, signal?: AbortSignal): Promise<{ readonly height: number; readonly width: number }> {
    const r = await this.mustRun([this.cfg.sips, '-g', 'pixelWidth', '-g', 'pixelHeight', path], signal)
    const w = /pixelWidth:\s*(\d+)/.exec(r.stdout)?.[1], h = /pixelHeight:\s*(\d+)/.exec(r.stdout)?.[1]
    if (!w || !h) throw new ComputerUseUnavailableError(`could not read screenshot dimensions from sips output: ${r.stdout.trim()}`)
    return { height: Number(h), width: Number(w) }
  }

  private async screenInfo(pixels: { readonly height: number; readonly width: number }, signal?: AbortSignal): Promise<ScreenInfo> {
    if (this.screenInfoCache) return this.screenInfoCache
    try {
      const r = await this.cfg.runner([this.cfg.osascript, '-l', 'JavaScript', '-e', JXA_SCREEN_INFO], signal)
      const [w = 0, h = 0, s = 0] = r.stdout.trim().split(',').map(Number)
      if (r.code === 0 && w > 0 && h > 0 && s > 0) return (this.screenInfoCache = { backingScale: s, logicalHeight: h, logicalWidth: w })
    } catch { /* fall back to pixel-derived estimate */ }
    return (this.screenInfoCache = { backingScale: pixels.width >= 3000 ? 2 : 1, logicalHeight: pixels.height, logicalWidth: pixels.width })
  }
}

const scrollLines = (dx: number): number => (dx === 0 ? 0 : Math.sign(dx) * Math.max(1, Math.round(Math.abs(dx) / PIXELS_PER_SCROLL_LINE)))
const permissionHint = (msg: string): string => (PERMISSION_PROBLEM.test(msg) ? `${msg}\n${PERMISSION_HINT}` : msg)

function parseChord(input: string): { readonly alt: boolean; readonly cmd: boolean; readonly ctrl: boolean; readonly keyCode: number; readonly shift: boolean } | undefined {
  const parts = input.split('+').map(p => p.trim().toLowerCase()).filter(Boolean)
  if (!parts.length) return undefined
  const flags = { alt: false, cmd: false, ctrl: false, shift: false }
  for (const part of parts.slice(0, -1)) {
    const mod = MODIFIER_ALIASES[part]
    if (mod === undefined) return undefined
    flags[mod] = true
  }
  const key = parts.at(-1) ?? ''
  const keyCode = KEY_CODES[key.length === 1 ? key : key.replace(/\s+/g, '')]
  return keyCode === undefined ? undefined : { ...flags, keyCode }
}

function boundedOption(value: number, name: string, min: number, max: number): number {
  if (!Number.isInteger(value) || value < min || value > max) throw new ValidationError(name, `must be an integer between ${min} and ${max}`, value)
  return value
}

export function resolveComputerUseCaptureBounds(
  settings: Readonly<Record<string, unknown>>,
  environment: Readonly<Record<string, string | undefined>> = process.env,
): ComputerUseCaptureBounds {
  return {
    jpegQuality: boundedConfig(environment['XERXES_COMPUTER_USE_JPEG_QUALITY'] ?? settings['computer_use_jpeg_quality'], DEFAULT_JPEG_QUALITY, 'computer_use_jpeg_quality', MIN_JPEG_QUALITY, MAX_JPEG_QUALITY),
    maxCaptureEdge: boundedConfig(environment['XERXES_COMPUTER_USE_MAX_EDGE'] ?? settings['computer_use_max_edge'], DEFAULT_MAX_CAPTURE_EDGE, 'computer_use_max_edge', MIN_CAPTURE_EDGE, MAX_CAPTURE_EDGE),
  }
}

function boundedConfig(raw: unknown, fallback: number, key: string, min: number, max: number): number {
  if (raw === undefined || raw === null || raw === '') return fallback
  const value = typeof raw === 'number' ? raw : Number(String(raw).trim())
  if (!Number.isInteger(value) || value < min || value > max) throw new ConfigurationError(key, `must be an integer between ${min} and ${max}; got ${JSON.stringify(raw)}`)
  return value
}
