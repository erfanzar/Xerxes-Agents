// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import { checkUrl, type UrlSafetyOptions } from '../security/urlSafety.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalBoolean, optionalInteger, requireRange, requiredString } from './inputs.js'
import { sBool, sInt, sStr, toolDef } from './schemaKit.js'

const DEFAULT_SCROLL_DELTA = 400, MAX_CONSOLE_MESSAGES = 200, MAX_IMAGES = 200, MAX_SNAPSHOT_ELEMENTS = 200
const MAX_SNAPSHOT_TEXT = 4_000, MAX_VISION_TEXT = 1_000, MAX_SCROLL_DELTA = 100_000

export interface BrowserElement { readonly href?: string; readonly name: string; readonly ref: string; readonly role: string; readonly tag: string }
export interface BrowserImage { readonly alt: string; readonly src: string }
export interface BrowserDocument {
  readonly console: readonly string[]; readonly elements: readonly BrowserElement[]; readonly images: readonly BrowserImage[]
  readonly scrollY: number; readonly text: string; readonly title: string; readonly url: string
}
export interface BrowserActionResult { readonly document?: BrowserDocument; readonly note?: string; readonly ok: boolean; readonly reason?: string }
export interface BrowserScrollResult extends BrowserActionResult { readonly scrollY?: number }
export interface BrowserVisionCapture { readonly format: string; readonly imageB64: string; readonly summary: string; readonly text?: string; readonly url: string }
export interface BrowserImagesResult { readonly images: readonly BrowserImage[]; readonly url: string }
export interface BrowserConsoleResult { readonly console: readonly string[]; readonly url: string }
export interface BrowserSessionOptions { readonly port?: BrowserPort; readonly urlSafety?: UrlSafetyOptions }
export interface BrowserToolsOptions {
  readonly session?: BrowserSession
  readonly resolveSession?: (context: ToolExecutionContext) => BrowserSession | undefined | Promise<BrowserSession | undefined>
}

export interface BrowserPort {
  back?(): Promise<BrowserActionResult>; click?(ref: string): Promise<BrowserActionResult>; consoleLog?(): Promise<BrowserConsoleResult>
  getImages?(): Promise<BrowserImagesResult>; navigate?(url: string): Promise<BrowserDocument>; press?(key: string): Promise<BrowserActionResult>
  scroll?(dy: number): Promise<BrowserScrollResult>; snapshot?(): Promise<BrowserDocument>
  typeText?(ref: string, text: string, options: { readonly submit: boolean }): Promise<BrowserActionResult>
  vision?(): Promise<BrowserVisionCapture>; close?(): Promise<void>
}

/** Session-scoped, serialized browser tool facade around an injected browser port. */
export class BrowserSession {
  private operationTail: Promise<void> = Promise.resolve()
  private port: BrowserPort | undefined
  private readonly urlSafety: UrlSafetyOptions

  constructor(options: BrowserSessionOptions = {}) { this.port = options.port; this.urlSafety = options.urlSafety ?? {} }

  async setPort(port: BrowserPort | undefined): Promise<void> {
    await this.exclusive(async () => { if (this.port === port) return; await this.port?.close?.(); this.port = port })
  }

  navigate(url: string): Promise<BrowserDocument> {
    return this.exclusive(async () => {
      const target = nonBlank(url, 'url')
      const decision = checkUrl(target, this.urlSafety)
      if (!decision.allowed) throw new ValidationError('url', decision.reason, target)
      return normalizeDocument(await this.callOp('navigate', 'navigate', (op, p) => op.call(p, target)), this.urlSafety, true)
    })
  }

  back(): Promise<BrowserActionResult> { return this.exclusive(async () => this.recordAction(await this.callOp('back', 'back', (op, p) => op.call(p)))) }
  snapshot(): Promise<BrowserDocument> { return this.exclusive(async () => normalizeDocument(await this.callOp('snapshot', 'snapshot', (op, p) => op.call(p)), this.urlSafety, false)) }
  vision(): Promise<BrowserVisionCapture> { return this.exclusive(async () => normalizeVision(await this.callOp('vision', 'vision', (op, p) => op.call(p)), this.urlSafety)) }
  getImages(): Promise<BrowserImagesResult> { return this.exclusive(async () => normalizeImages(await this.callOp('getImages', 'get_images', (op, p) => op.call(p)), this.urlSafety)) }
  consoleLog(): Promise<BrowserConsoleResult> { return this.exclusive(async () => normalizeConsole(await this.callOp('consoleLog', 'console', (op, p) => op.call(p)), this.urlSafety)) }
  click(ref: string): Promise<BrowserActionResult> { return this.exclusive(async () => this.recordAction(await this.callOp('click', 'click', (op, p) => op.call(p, nonBlank(ref, 'ref'))))) }
  typeText(ref: string, text: string, submit = false): Promise<BrowserActionResult> {
    return this.exclusive(async () => this.recordAction(await this.callOp('typeText', 'type', (op, p) => op.call(p, nonBlank(ref, 'ref'), nonBlank(text, 'text'), { submit }))))
  }
  press(key: string): Promise<BrowserActionResult> { return this.exclusive(async () => this.recordAction(await this.callOp('press', 'press', (op, p) => op.call(p, nonBlank(key, 'key'))))) }
  async close(): Promise<void> { await this.exclusive(async () => { await this.port?.close?.() }) }

  scroll(dy: number): Promise<BrowserScrollResult> {
    return this.exclusive(async () => {
      if (!Number.isInteger(dy) || dy < -MAX_SCROLL_DELTA || dy > MAX_SCROLL_DELTA) {
        throw new ValidationError('dy', 'must be an integer between -100000 and 100000', dy)
      }
      const action = await this.callOp('scroll', 'scroll', (op, p) => op.call(p, dy))
      const recorded = this.recordAction(action), reported = action.scrollY ?? recorded.document?.scrollY
      return Object.freeze({ ...recorded, ...(reported === undefined ? {} : { scrollY: normalizeScrollY(reported) }) })
    })
  }

  private callOp<K extends keyof BrowserPort, R>(key: K, label: string, run: (op: NonNullable<BrowserPort[K]>, p: BrowserPort) => Promise<R>): Promise<R> {
    if (this.port === undefined) throw browserErr('no browser port is configured; inject a BrowserPort backed by a real browser service')
    const op = this.port[key]
    if (op === undefined) throw browserErr(`configured browser port does not support ${label}`)
    return run(op as NonNullable<BrowserPort[K]>, this.port)
  }

  private recordAction(source: BrowserActionResult): BrowserActionResult {
    if (typeof source?.ok !== 'boolean') throw browserErr('browser port returned an invalid action result')
    const document = source.document === undefined ? undefined : normalizeDocument(source.document, this.urlSafety, false)
    const reason = source.reason === undefined ? undefined : portStr(source.reason, 'action reason')
    const note = source.note === undefined ? undefined : portStr(source.note, 'action note')
    return Object.freeze({ ok: source.ok, ...(reason === undefined ? {} : { reason }), ...(note === undefined ? {} : { note }), ...(document === undefined ? {} : { document }) })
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

export const BROWSER_NAVIGATE_DEFINITION: ToolDefinition = toolDef('browser_navigate', 'Navigate the configured browser to a public HTTP(S) URL.', { url: sStr('Public HTTP(S) URL to open.') }, ['url'])
export const BROWSER_BACK_DEFINITION: ToolDefinition = toolDef('browser_back', 'Navigate back one entry in the configured browser history.', {})
export const BROWSER_SNAPSHOT_DEFINITION: ToolDefinition = toolDef('browser_snapshot', 'Return the current browser page text and interactive element references.', {})
export const BROWSER_VISION_DEFINITION: ToolDefinition = toolDef('browser_vision', 'Capture a browser screenshot through the configured browser port.', {})
export const BROWSER_GET_IMAGES_DEFINITION: ToolDefinition = toolDef('browser_get_images', 'List image metadata from the current browser page.', {})
export const BROWSER_CONSOLE_DEFINITION: ToolDefinition = toolDef('browser_console', 'Return console messages captured by the configured browser port.', {})
export const BROWSER_CLICK_DEFINITION: ToolDefinition = toolDef('browser_click', 'Click an interactive element by its reference from browser_snapshot.', { ref: sStr('Element reference from browser_snapshot.') }, ['ref'])
export const BROWSER_TYPE_DEFINITION: ToolDefinition = toolDef('browser_type', 'Type non-empty text into an interactive element by reference.', {
  ref: sStr('Input or textarea reference from browser_snapshot.'), text: sStr('Non-empty text to type.'), submit: sBool('Press Enter after filling the field.', { default: false }),
}, ['ref', 'text'])
export const BROWSER_PRESS_DEFINITION: ToolDefinition = toolDef('browser_press', 'Press one keyboard key in the configured browser.', { key: sStr('Keyboard key, such as Enter, Escape, or ArrowDown.') }, ['key'])
export const BROWSER_SCROLL_DEFINITION: ToolDefinition = toolDef('browser_scroll', 'Scroll the configured browser viewport vertically.', {
  dy: sInt('Vertical pixel delta. Positive scrolls down.', { default: DEFAULT_SCROLL_DELTA, minimum: -MAX_SCROLL_DELTA, maximum: MAX_SCROLL_DELTA }),
})
export const BROWSER_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  BROWSER_NAVIGATE_DEFINITION, BROWSER_BACK_DEFINITION, BROWSER_SNAPSHOT_DEFINITION, BROWSER_VISION_DEFINITION,
  BROWSER_GET_IMAGES_DEFINITION, BROWSER_CONSOLE_DEFINITION, BROWSER_CLICK_DEFINITION, BROWSER_TYPE_DEFINITION,
  BROWSER_PRESS_DEFINITION, BROWSER_SCROLL_DEFINITION,
]

type BrowserHandler = (inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions) => Promise<JsonObject>
const BROWSER_HANDLERS: readonly (readonly [ToolDefinition, BrowserHandler])[] = [
  [BROWSER_NAVIGATE_DEFINITION, browserNavigate], [BROWSER_BACK_DEFINITION, browserBack], [BROWSER_SNAPSHOT_DEFINITION, browserSnapshot],
  [BROWSER_VISION_DEFINITION, browserVision], [BROWSER_GET_IMAGES_DEFINITION, browserGetImages], [BROWSER_CONSOLE_DEFINITION, browserConsole],
  [BROWSER_CLICK_DEFINITION, browserClick], [BROWSER_TYPE_DEFINITION, browserType], [BROWSER_PRESS_DEFINITION, browserPress], [BROWSER_SCROLL_DEFINITION, browserScroll],
]

/** Register the browser tool family against an explicitly supplied session resolver. */
export function registerBrowserTools(registry: ToolRegistry, options: BrowserToolsOptions, agentId = 'default'): void {
  for (const [def, handler] of BROWSER_HANDLERS) registry.register(def, (inputs, context) => handler(inputs, context, options), agentId)
}

export async function browserNavigate(inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  return navigationWire(await (await resolveSession(context, options)).navigate(nonBlank(requiredString(inputs, 'url'), 'url')))
}
export async function browserBack(_inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const action = await (await resolveSession(context, options)).back()
  return action.ok && action.document !== undefined ? { ...navigationWire(action.document), ...actionWire(action) } : actionWire(action)
}
export async function browserSnapshot(_inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const d = await (await resolveSession(context, options)).snapshot()
  return { url: d.url, title: d.title, text: d.text.slice(0, MAX_SNAPSHOT_TEXT), scroll_y: d.scrollY, elements: d.elements.slice(0, MAX_SNAPSHOT_ELEMENTS).map(e => ({ ref: e.ref, tag: e.tag, role: e.role, name: e.name, href: e.href ?? '' })) }
}
export async function browserVision(_inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const v = await (await resolveSession(context, options)).vision()
  return { url: v.url, image_b64: v.imageB64, format: v.format, summary: v.summary, ...(v.text === undefined ? {} : { text: v.text.slice(0, MAX_VISION_TEXT) }) }
}
export async function browserGetImages(_inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const r = await (await resolveSession(context, options)).getImages()
  return { url: r.url, images: r.images.slice(0, MAX_IMAGES).map(i => ({ src: i.src, alt: i.alt })) }
}
export async function browserConsole(_inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const r = await (await resolveSession(context, options)).consoleLog()
  return { url: r.url, console: r.console.slice(-MAX_CONSOLE_MESSAGES) }
}
export async function browserClick(inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const ref = nonBlank(requiredString(inputs, 'ref'), 'ref')
  return actionWire(await (await resolveSession(context, options)).click(ref), { ref })
}
export async function browserType(inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const ref = nonBlank(requiredString(inputs, 'ref'), 'ref'), text = nonBlank(requiredString(inputs, 'text'), 'text'), submit = optionalBoolean(inputs, 'submit', false)
  const action = await (await resolveSession(context, options)).typeText(ref, text, submit)
  return actionWire(action, action.ok ? { ref, submitted: submit } : {})
}
export async function browserPress(inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const key = nonBlank(requiredString(inputs, 'key'), 'key')
  const action = await (await resolveSession(context, options)).press(key)
  return actionWire(action, action.ok ? { key } : {})
}
export async function browserScroll(inputs: JsonObject, context: ToolExecutionContext, options: BrowserToolsOptions): Promise<JsonObject> {
  const dy = requireRange(optionalInteger(inputs, 'dy', DEFAULT_SCROLL_DELTA), 'dy', -MAX_SCROLL_DELTA, MAX_SCROLL_DELTA)
  const action = await (await resolveSession(context, options)).scroll(dy)
  return action.ok ? { ...actionWire(action), scroll_y: action.scrollY ?? null } : actionWire(action)
}

const browserErr = (msg: string): ClientError => new ClientError('browser', msg)
const navigationWire = (d: BrowserDocument): JsonObject => ({ url: d.url, title: d.title, elements: d.elements.length })
const actionWire = (a: BrowserActionResult, okFields: Record<string, string | boolean> = {}): JsonObject => ({
  ok: a.ok, ...(a.ok ? okFields : { reason: a.reason ?? 'browser adapter reported failure without a reason' }), ...(a.note === undefined ? {} : { note: a.note }),
})

async function resolveSession(context: ToolExecutionContext, options: BrowserToolsOptions): Promise<BrowserSession> {
  const session = (options.resolveSession ? await options.resolveSession(context) : undefined) ?? options.session
  if (session === undefined) throw browserErr('browser tools are unavailable because no BrowserSession is configured for this session')
  return session
}

function normalizeDocument(s: BrowserDocument, urlSafety: UrlSafetyOptions, requireUrl: boolean): BrowserDocument {
  if (!isRecord(s)) throw browserErr('browser port returned an invalid page document')
  if (!Array.isArray(s.elements) || !Array.isArray(s.images) || !Array.isArray(s.console)) {
    throw browserErr('browser port document must include elements, images, and console arrays')
  }
  return Object.freeze({
    url: portUrl(s.url, 'document URL', urlSafety, requireUrl), title: portStr(s.title, 'document title'),
    text: portStr(s.text, 'document text'), scrollY: normalizeScrollY(s.scrollY),
    elements: Object.freeze(s.elements.map(normalizeElement)), images: Object.freeze(s.images.map(normalizeImage)),
    console: Object.freeze(s.console.map((m, i) => portStr(m, `console message ${i}`))),
  })
}

function normalizeVision(s: BrowserVisionCapture, urlSafety: UrlSafetyOptions): BrowserVisionCapture {
  if (!isRecord(s)) throw browserErr('browser port returned an invalid vision result')
  const text = s.text === undefined ? undefined : portStr(s.text, 'vision text')
  return Object.freeze({ url: portUrl(s.url, 'vision URL', urlSafety, false), imageB64: portStr(s.imageB64, 'vision image data'), format: portNonBlank(s.format, 'vision format'), summary: portStr(s.summary, 'vision summary'), ...(text === undefined ? {} : { text }) })
}

function normalizeImages(s: BrowserImagesResult, urlSafety: UrlSafetyOptions): BrowserImagesResult {
  if (!isRecord(s) || !Array.isArray(s.images)) throw browserErr('browser port returned an invalid image result')
  return Object.freeze({ url: portUrl(s.url, 'image result URL', urlSafety, false), images: Object.freeze(s.images.map(normalizeImage)) })
}

function normalizeConsole(s: BrowserConsoleResult, urlSafety: UrlSafetyOptions): BrowserConsoleResult {
  if (!isRecord(s) || !Array.isArray(s.console)) throw browserErr('browser port returned an invalid console result')
  return Object.freeze({ url: portUrl(s.url, 'console result URL', urlSafety, false), console: Object.freeze(s.console.map((m, i) => portStr(m, `console message ${i}`))) })
}

function normalizeElement(s: BrowserElement): BrowserElement {
  if (!isRecord(s)) throw browserErr('browser port returned an invalid page element')
  const href = s.href === undefined ? undefined : portStr(s.href, 'element href')
  return Object.freeze({ ref: portNonBlank(s.ref, 'element ref'), tag: portStr(s.tag, 'element tag'), role: portStr(s.role, 'element role'), name: portStr(s.name, 'element name'), ...(href === undefined ? {} : { href }) })
}

function normalizeImage(s: BrowserImage): BrowserImage {
  if (!isRecord(s)) throw browserErr('browser port returned an invalid image')
  return Object.freeze({ src: portStr(s.src, 'image src'), alt: portStr(s.alt, 'image alt') })
}

function normalizeScrollY(v: unknown): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) throw browserErr('browser port returned an invalid scroll position')
  return v
}

function portUrl(v: unknown, label: string, urlSafety: UrlSafetyOptions, requireUrl: boolean): string {
  const url = portStr(v, label).trim()
  if (!url) { if (requireUrl) throw browserErr(`browser port returned an empty ${label}`); return '' }
  const decision = checkUrl(url, urlSafety)
  if (!decision.allowed) throw browserErr(`browser port returned a disallowed URL: ${decision.reason}`)
  return url
}

function portStr(v: unknown, label: string): string { if (typeof v !== 'string') throw browserErr(`browser port returned an invalid ${label}`); return v }
function portNonBlank(v: unknown, label: string): string { const s = portStr(v, label).trim(); if (!s) throw browserErr(`browser port returned an empty ${label}`); return s }
function nonBlank(v: string, field: string): string { const s = v.trim(); if (!s) throw new ValidationError(field, 'must not be blank', v); return s }
