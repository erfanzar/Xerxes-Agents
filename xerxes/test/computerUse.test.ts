// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'

import { expect, test } from 'bun:test'

import { ClientError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { MCPToolCallResult } from '../src/mcp/types.js'
import {
  ComputerUseSession,
  type ActionResult,
  type CaptureRequest,
  type CaptureResult,
  type ClickRequest,
  type ComputerUsePort,
  type DragRequest,
  type KeyRequest,
  type MouseMoveRequest,
  type ScrollRequest,
  type SetValueRequest,
  type TextRequest,
} from '../src/tools/computerUse/backend.js'
import { CuaBackend, type CuaDriverMcpPort, parseCuaElements, parseCuaWindows } from '../src/tools/computerUse/cuaBackend.js'
import { COMPUTER_USE_SCHEMA } from '../src/tools/computerUse/schema.js'
import { registerComputerUseTool } from '../src/tools/computerUse/tool.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

const cuCall = (args: JsonObject) => toolCall('computer_use', args)
const exec = async (reg: ToolRegistry, args: JsonObject) => JSON.parse(await reg.execute(cuCall(args), { metadata: {} })) as JsonObject
const sampleCapture = (): CaptureResult => ({
  mode: 'som', width: 1280, height: 720, pngB64: 'iVBORw0KGgo=',
  elements: [{ index: 1, role: 'AXTextField', label: 'Search' }, { index: 2, role: 'AXButton', label: 'Submit' }],
})
const actionOk = (action: string, message: string, captureAfter = false): ActionResult => ({ ok: true, action, message, ...(captureAfter ? { capture: sampleCapture() } : {}) })
const png640x480 = (): string => {
  const b = Buffer.alloc(24); Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(b, 0)
  b.writeUInt32BE(640, 16); b.writeUInt32BE(480, 20); return b.toString('base64')
}

class FakeComputerPort implements ComputerUsePort {
  readonly events: string[] = []
  captureResult: CaptureResult = sampleCapture()
  constructor(private readonly available = true) {}
  isAvailable() { this.events.push('available'); return this.available }
  start() { this.events.push('start') }
  capture(r: CaptureRequest) { this.events.push('capture:' + r.mode); return this.captureResult }
  click(r: ClickRequest) { this.events.push('click:' + (r.element ?? r.x ?? 'unknown')); return actionOk('click', 'clicked', r.captureAfter) }
  doubleClick(r: Omit<ClickRequest, 'button' | 'clickCount'>) { this.events.push('double:' + (r.element ?? r.x ?? 'unknown')); return actionOk('double_click', 'double clicked', r.captureAfter) }
  rightClick(r: Omit<ClickRequest, 'button' | 'clickCount'>) { this.events.push('right:' + (r.element ?? r.x ?? 'unknown')); return actionOk('right_click', 'right clicked', r.captureAfter) }
  middleClick(r: Omit<ClickRequest, 'button' | 'clickCount'>) { this.events.push('middle:' + (r.element ?? r.x ?? 'unknown')); return actionOk('middle_click', 'middle clicked', r.captureAfter) }
  tripleClick(r: Omit<ClickRequest, 'button' | 'clickCount'>) { this.events.push('triple:' + (r.element ?? r.x ?? 'unknown')); return actionOk('triple_click', 'triple clicked', r.captureAfter) }
  mouseMove(r: MouseMoveRequest) { this.events.push(`move:${r.x},${r.y}`); return actionOk('mouse_move', 'moved') }
  cursorPosition() { this.events.push('cursor'); return { ...actionOk('cursor_position', 'cursor at 3, 4'), meta: { x: 3, y: 4 } } }
  drag(r: DragRequest) { this.events.push(`drag:${r.startX ?? r.startElement},${r.startY ?? ''}->${r.endElement ?? r.endX}`); return actionOk('drag', 'dragged') }
  scroll(r: ScrollRequest) { this.events.push(`scroll:${r.dx},${r.dy}`); return actionOk('scroll', 'scrolled') }
  type(r: TextRequest) { this.events.push('type:' + r.text); return actionOk('type', 'typed ' + r.text) }
  key(r: KeyRequest) { this.events.push('key:' + r.key); return actionOk('key', 'key ' + r.key) }
  setValue(r: SetValueRequest) { this.events.push(`set:${r.element ?? ''}:${r.value}`); return actionOk('set_value', 'set') }
  wait(ms: number) { this.events.push('wait:' + ms); return actionOk('wait', 'waited ' + ms) }
  listApps() { this.events.push('list_apps'); return actionOk('list_apps', 'one app') }
  focusApp(app: string) { this.events.push('focus:' + app); return actionOk('focus_app', 'focused ' + app) }
}

class FakeCuaDriver implements CuaDriverMcpPort {
  readonly events: string[] = []
  isAvailable() { this.events.push('available'); return true }
  start() { this.events.push('start') }
  callTool(name: string, args: JsonObject): MCPToolCallResult {
    this.events.push(name + ':' + JSON.stringify(args))
    if (name === 'check_permissions') return { content: [], structuredContent: { accessibility: true, screen_recording: true } }
    if (name === 'list_apps') return { content: [], structuredContent: { apps: [{ name: 'Safari', active: true, running: true, pid: 123 }] } }
    if (name === 'list_windows') return { content: [], structuredContent: { windows: [{ pid: 123, window_id: 456, is_on_screen: true, bounds: { width: 640, height: 480 } }] } }
    if (name === 'get_window_state') return { content: [{ type: 'image', mimeType: 'image/png', data: png640x480() }], structuredContent: { snapshot_id: 's00000001', screenshot_width: 640, screenshot_height: 480, elements: [{ element_index: 0, element_token: 's00000001:0', role: 'AXButton', label: 'Save' }] } }
    return { content: [{ type: 'text', text: 'clicked' }] }
  }
}

test.each(['Mail', 'Discord Helper', ''])('modular named capture refuses unverified identity %s before returning pixels or arming input', async app => {
  const port = new FakeComputerPort()
  port.captureResult = { ...sampleCapture(), ...(app ? { app } : {}) }
  const session = new ComputerUseSession({ port, inputActivity: () => 'idle' })
  await expect(session.capture({ mode: 'som', app: 'Discord' })).rejects.toThrow(/Discord.*found.*again/)
  await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow('No current decision')
  expect(port.events).not.toContain('key:Enter')
})

test('computer_use tells agents to recover an unreachable window without defaulting to foreground', () => {
  expect(COMPUTER_USE_SCHEMA.description).toMatch(/background.*foreground/i)
  expect(COMPUTER_USE_SCHEMA.description).toMatch(/focus_app.*capture/i)
  expect(COMPUTER_USE_SCHEMA.parameters.properties.app.description).not.toContain('never to work around')
})

test('computer_use delegates every privileged action only through the injected port', async () => {
  const port = new FakeComputerPort(); const reg = new ToolRegistry()
  registerComputerUseTool(reg, { session: new ComputerUseSession({ port }) })

  const cap = await exec(reg, { action: 'capture', mode: 'som', max_elements: 1 })
  expect(cap._multimodal).toBe(true); expect(cap.text_summary).toContain('Screen capture: 1280x720'); expect(cap.text_summary).toContain('Elements (1 shown+):')
  expect(JSON.stringify(cap)).toContain('data:image/png;base64,iVBORw0KGgo=')

  const action = await exec(reg, { action: 'click', element: 2, capture_after: true })
  expect(action._multimodal).toBe(true); expect(action.text_summary).toContain('Screen capture: 1280x720'); expect(JSON.stringify(action)).toContain('Action: click')

  for (const [args, message] of [
    [{ action: 'drag', start_x: 10, start_y: 20, end_element: 4 }, 'dragged'],
    [{ action: 'scroll', dx: -4, dy: 80 }, 'scrolled'],
    [{ action: 'type', text: 'hello' }, 'typed hello'],
    [{ action: 'key', key: 'Enter' }, 'key Enter'],
    [{ action: 'set_value', element: 2, value: '' }, 'set'],
    [{ action: 'wait', ms: 5 }, 'waited 5'],
    [{ action: 'list_apps' }, 'one app'],
    [{ action: 'focus_app', app: 'Safari' }, 'focused Safari'],
  ] as Array<[JsonObject, string]>) {
    expect(await exec(reg, args)).toEqual({ ok: true, action: String(args.action), message, meta: {} })
  }
  expect(port.events).toEqual([
    'available', 'start', 'capture:som', 'available', 'click:2', 'available', 'drag:10,20->4', 'available', 'scroll:-4,80',
    'available', 'type:hello', 'available', 'key:Enter', 'available', 'set:2:', 'available', 'wait:5', 'available', 'list_apps', 'available', 'focus:Safari',
  ])
})

test('computer_use rejects malformed action targets and never treats a browser as a desktop fallback', async () => {
  const reg = new ToolRegistry(); registerComputerUseTool(reg, { session: new ComputerUseSession({ port: new FakeComputerPort() }) })
  for (const [args, msg] of [
    [{ action: 'click', x: 2 }, 'must provide both x and y coordinates'],
    [{ action: 'click', x: 2, y: 3, delivery_mode: 'foreground' }, "unknown parameter 'delivery_mode'"],
    [{ action: 'drag', start_element: 1, end_x: 2, end_y: 3, app: 'Safari' }, 'is not valid for action=drag'],
    [{ action: 'capture', mode: 'bad' }, 'must be som, vision, or ax'],
    [{ action: 'scroll', dx: 100_001 }, 'must be an integer between -100000 and 100000'],
  ] as Array<[JsonObject, string]>) await expect(reg.execute(cuCall(args), { metadata: {} })).rejects.toThrow(msg)

  const unconf = new ToolRegistry(); registerComputerUseTool(unconf, { session: new ComputerUseSession() })
  await expect(unconf.execute(cuCall({ action: 'capture' }), { metadata: {} })).rejects.toThrow('no ComputerUsePort is configured')
  const unavail = new ToolRegistry(); registerComputerUseTool(unavail, { session: new ComputerUseSession({ port: new FakeComputerPort(false) }) })
  await expect(unavail.execute(cuCall({ action: 'capture' }), { metadata: {} })).rejects.toThrow('configured ComputerUsePort is unavailable')
})

test('computer-use session rejects malformed backend results before model-visible serialization', async () => {
  const port = new FakeComputerPort()
  port.captureResult = { mode: 'som', width: 1, height: 1, elements: [{ index: 1, role: 'AXButton' }, { index: 1, role: 'AXButton' }] }
  const session = new ComputerUseSession({ port })
  await expect(session.capture({ mode: 'som' })).rejects.toBeInstanceOf(ClientError)
  await expect(session.capture({ mode: 'som' })).rejects.toThrow('duplicate element index')
})

test('CuaBackend maps an injected MCP transport without launching or installing anything itself', async () => {
  const driver = new FakeCuaDriver(); const reg = new ToolRegistry()
  registerComputerUseTool(reg, { session: new ComputerUseSession({ port: new CuaBackend(driver) }) })
  const cap = await exec(reg, { action: 'capture', mode: 'som' })
  expect(cap._multimodal).toBe(true); expect(cap.text_summary).toContain('Screen capture: 640x480'); expect(cap.text_summary).toContain('[1] AXButton "Save"')
  expect(await exec(reg, { action: 'right_click', x: 12, y: 8 })).toEqual({ ok: true, action: 'right_click', message: 'CuaDriver: clicked', meta: {} })
  expect(driver.events).toEqual([
    'available', 'available', 'start', 'check_permissions:{"prompt":false,"probe_direct_capture":false}', 'list_apps:{}', 'list_windows:{"pid":123}',
    'get_window_state:{"pid":123,"window_id":456,"include_screenshot":true,"include_accessibility_tree":true,"max_image_dimension":1568,"max_elements":300,"tree_format":"elements"}',
    'available', 'click:{"pid":123,"window_id":456,"scope":"window","x":12,"y":8,"button":"right","count":1,"delivery_mode":"background"}',
  ])
  expect(parseCuaWindows('- Safari (pid 123) "Docs" [window_id: 456]')).toEqual([{ app: 'Safari', pid: 123, window_id: 456 }])
  expect(parseCuaElements('- [7] AXButton "Save"\n[8] AXTextField (2) id=Search')).toEqual([{ index: 7, role: 'AXButton', label: 'Save' }, { index: 8, role: 'AXTextField', label: 'Search' }])
})

test('computer_use routes mouse_move, triple_click, and cursor_position through the session', async () => {
  const port = new FakeComputerPort(); const reg = new ToolRegistry()
  registerComputerUseTool(reg, { session: new ComputerUseSession({ port }) })
  expect(await exec(reg, { action: 'mouse_move', x: 10, y: 20 })).toEqual({ ok: true, action: 'mouse_move', message: 'moved', meta: {} })
  expect(await exec(reg, { action: 'triple_click', element: 2 })).toEqual({ ok: true, action: 'triple_click', message: 'triple clicked', meta: {} })
  expect(await exec(reg, { action: 'cursor_position' })).toEqual({ ok: true, action: 'cursor_position', message: 'cursor at 3, 4', meta: { x: 3, y: 4 } })
  expect(port.events).toEqual(['available', 'start', 'move:10,20', 'available', 'triple:2', 'available', 'cursor'])
  await expect(reg.execute(cuCall({ action: 'mouse_move', element: 3 }), { metadata: {} })).rejects.toThrow('is not valid for action=mouse_move')
  await expect(reg.execute(cuCall({ action: 'cursor_position', x: 1 }), { metadata: {} })).rejects.toThrow('is not valid for action=cursor_position')
})

test('computer_use session fails clearly when a port lacks optional parity methods', async () => {
  const port = new FakeComputerPort()
  Object.assign(port, { cursorPosition: undefined, mouseMove: undefined, tripleClick: undefined })
  const session = new ComputerUseSession({ port })
  await expect(session.tripleClick({ captureAfter: false })).rejects.toThrow('does not support triple_click')
  await expect(session.mouseMove({ captureAfter: false, x: 1, y: 1 })).rejects.toThrow('does not support mouse_move')
  await expect(session.cursorPosition()).rejects.toThrow('does not support cursor_position')
})
