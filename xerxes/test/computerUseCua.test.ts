// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'
import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { MCPToolCallOptions } from '../src/mcp/client.js'
import type { MCPToolCallResult } from '../src/mcp/types.js'
import { ComputerUseGate } from '../src/streaming/permissions.js'
import { ComputerUseSession, ComputerUseUnavailableError } from '../src/tools/computerUse/backend.js'
import { CuaBackend, type CuaDriverMcpPort } from '../src/tools/computerUse/cuaBackend.js'
import { MCPClientCuaDriverPort } from '../src/tools/computerUse/cuaDriverPort.js'
import { DEFAULT_CUA_DRIVER, MacOSComputerUseHost, createMacOSComputerUseToolOptions } from '../src/tools/computerUse/host.js'
import { inputActivityStamp } from '../src/tools/computerUse/inputSafety.js'
import { computerUse, registerComputerUseTool } from '../src/tools/computerUse/tool.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

const png = Buffer.alloc(24); Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]).copy(png); png.writeUInt32BE(1567, 16); png.writeUInt32BE(984, 20)
const PNG = png.toString('base64')
const ok = (data: JsonObject = {}): MCPToolCallResult => ({ content: [], structuredContent: data })
const failed = (text: string): MCPToolCallResult => ({ isError: true, content: [{ type: 'text', text }] })
const click = { button: 'left' as const, clickCount: 1, captureAfter: false }
const backgroundWindow = { pid: 42, window_id: 100, delivery_mode: 'background' }

class FakeDriver implements CuaDriverMcpPort {
  calls: Array<{ name: string; args: JsonObject }> = []; starts = 0; stops = 0; available = true; jpeg = false; snapshots = 0
  permissions = ok({ accessibility: true, screen_recording: true })
  apps = [{ name: 'Xerxes Agents', bundle_id: 'dev.xerxes.agents', pid: 42, running: true, active: true }]
  windows: JsonObject[] = [{ pid: 42, window_id: 99, is_on_screen: false, z_index: 1, bounds: { x: 0, y: 0, width: 1800, height: 39 } }, { pid: 42, window_id: 100, is_on_screen: true, z_index: 19, bounds: { x: 0, y: 39, width: 1800, height: 1130 } }]
  state: JsonObject = {
    app_name: 'Xerxes Agents', window_title: 'Workspace', snapshot_id: 's00000001', screenshot_width: 1567, screenshot_height: 984, screenshot_scale: 2,
    window_bounds: { x: 0, y: 39, width: 1800, height: 1130 },
    elements: [{ element_index: 0, element_token: 's00000001:0', role: 'AXWindow', label: 'Workspace', frame: { x: 0, y: 39, w: 1800, h: 1130 } }, { element_index: 7, element_token: 's00000001:7', role: 'AXTextField', label: 'Search', value: 'hello', frame: { x: 100, y: 139, w: 100, h: 40 } }],
  }
  actionResult: MCPToolCallResult = { content: [{ type: 'text', text: 'driver dispatched action; verify from a fresh state' }] }
  captureError: MCPToolCallResult | undefined
  isAvailable() { return this.available }; start() { this.starts++ }; stop() { this.stops++ }; last() { return this.calls.at(-1) }
  callTool(name: string, args: JsonObject): MCPToolCallResult {
    this.calls.push({ name, args })
    if (name === 'check_permissions') return this.permissions
    if (name === 'list_apps') return ok({ apps: this.apps })
    if (name === 'list_windows') return ok({ windows: this.windows })
    if (name === 'get_window_state' || name === 'get_desktop_state') {
      this.snapshots++; if (this.captureError) return this.captureError
      return { structuredContent: this.state, content: args.include_screenshot === false ? [] : [{ type: 'image', mimeType: this.jpeg ? 'image/jpeg' : 'image/png', data: this.jpeg ? '/9j/2Q==' : PNG }] }
    }
    return name === 'get_cursor_position' ? { content: [{ type: 'text', text: 'cursor at 14, 25 points' }], structuredContent: { x: 14, y: 25 } } : this.actionResult
  }
}

const fixture = async () => { const driver = new FakeDriver(), session = new ComputerUseSession({ port: new CuaBackend(driver) }); await session.start(); return { driver, session } }
const fakeHost = () => {
  const driver = new FakeDriver(), paths: string[] = []
  let activity = 0
  return { host: new MacOSComputerUseHost({ inputActivity: () => String(activity), platform: 'darwin', createDriver: p => { paths.push(p); return driver } }), driver, paths, takeover: () => { activity++ } }
}
function backgroundFixture() {
  const { host, driver, takeover: userInput } = fakeHost()
  const browser = { name: 'Safari', bundle_id: 'com.apple.Safari', pid: 42, running: true, active: false }
  const editor = { name: 'Editor', bundle_id: 'test.editor', pid: 55, running: true, active: true }
  driver.apps = [browser, editor]
  driver.state = { ...driver.state, app_name: 'Safari', pid: 42, window_id: 100, capture_id: 'bound-frame' }
  const inputs = () => driver.calls.filter(c => !['check_permissions', 'list_apps', 'list_windows', 'get_window_state'].includes(c.name))
  const takeFocus = () => { browser.active = true; editor.active = false }
  return { host, driver, session: host.toolOptions({}, {})!.session!, editor, browser, inputs, userInput, takeFocus }
}
class FakeClient {
  connects = 0; disconnects = 0; signals: AbortSignal[] = []; hangConnect = false; hangCall = false
  connect() { this.connects++; return this.hangConnect ? new Promise<void>(() => {}) : Promise.resolve() }
  disconnect() { this.disconnects++; return Promise.resolve() }
  callTool(_n: string, _a: JsonObject, opts: MCPToolCallOptions = {}): Promise<MCPToolCallResult> {
    if (opts.signal) this.signals.push(opts.signal)
    return this.hangCall ? new Promise(() => {}) : Promise.resolve(ok({ elements: [{ element_index: 0, element_token: 's00000001:0' }] }))
  }
}
class EndingClient extends FakeClient {
  calls: { name: string; args: JsonObject }[] = []; ended = true; reviveFails = false
  override callTool(name: string, args: JsonObject): Promise<MCPToolCallResult> {
    this.calls.push({ name, args })
    if (name === 'start_session') { if (this.reviveFails) return Promise.resolve(failed('cannot revive')); this.ended = false; return Promise.resolve({ content: [{ type: 'text', text: `Session '${String(args.session)}' is active.` }] }) }
    return Promise.resolve(this.ended ? failed(`session 'mcp-1-2' has ended; tool call '${name}' was rejected. Call start_session with this id to revive it before issuing further actions, or use a new session id.`) : ok({ done: name }))
  }
}

test('0.84 capture returns an image and our 1-based elements with value, from the exact window', async () => {
  const { driver, session } = await fixture(), reg = new ToolRegistry(); registerComputerUseTool(reg, { session })
  const value: unknown = JSON.parse(await reg.execute(toolCall('computer_use', { action: 'capture', app: 'dev.xerxes.agents' }), { metadata: {} }))
  expect(value).toMatchObject({ _multimodal: true, text_summary: expect.stringContaining('[2] AXTextField "Search — value: hello"') })
  expect(JSON.stringify(value)).toContain('data:image/png;base64,' + PNG); expect(JSON.stringify(value)).toContain('Backend: cua')
  expect(driver.last()).toEqual({ name: 'get_window_state', args: { pid: 42, window_id: 100, include_screenshot: true, include_accessibility_tree: true, max_image_dimension: 1568, max_elements: 300, tree_format: 'elements' } })
  expect(driver.calls[0]).toEqual({ name: 'check_permissions', args: { prompt: false, probe_direct_capture: false } })
  await session.stop(); expect(driver.stops).toBe(1)
})

test('secure Cua fields never expose values or labels, even if the protection is only in the subrole', async () => {
  const { driver, session } = await fixture()
  driver.state.elements = [
    { element_index: 0, role: 'AXTextField', subrole: 'AXSecureTextField', label: 'private label', value: 'private contents' },
    { element_index: 1, role: 'AXTextField', label: 'Password', value: 'private contents' },
  ]
  const capture = await session.capture({ mode: 'ax' })
  expect(capture.elements).toHaveLength(2)
  expect(JSON.stringify(capture.elements)).not.toContain('private')
  await session.stop()
})

test('element click sends the right opaque token, and missing/unknown/stale indices never send input', async () => {
  const { driver, session } = await fixture()
  await expect(session.click({ ...click, element: 1 })).rejects.toThrow('capture again'); expect(driver.calls.some(c => c.name === 'click')).toBe(false)
  await session.capture({ mode: 'som' }); await expect(session.click({ ...click, element: 55 })).rejects.toThrow('capture again')
  expect((await session.click({ ...click, element: 2 })).ok).toBe(true)
  expect(driver.last()).toEqual({ name: 'click', args: { ...backgroundWindow, element_token: 's00000001:7', button: 'left', count: 1 } })
  const n = driver.calls.length; await expect(session.click({ ...click, element: 2 })).rejects.toThrow('stale'); expect(driver.calls.length).toBe(n)
})

test('returned-image pixels are passed unchanged despite 2x backing scale and a 1568 image limit', async () => {
  const { driver, session } = await fixture()
  const cap = await session.capture({ mode: 'som' }); expect([cap.width, cap.height]).toEqual([1567, 984])
  await session.click({ ...click, x: 783, y: 492 }); expect(driver.last()?.args).toEqual({ ...backgroundWindow, scope: 'window', x: 783, y: 492, button: 'left', count: 1 })
  await session.drag({ startX: 100, startY: 200, endX: 800, endY: 600, captureAfter: false })
  expect(driver.last()).toEqual({ name: 'drag', args: { ...backgroundWindow, scope: 'window', from_x: 100, from_y: 200, to_x: 800, to_y: 600 } })
  await expect(session.click({ ...click, x: 1567, y: 0 })).rejects.toThrow('outside')
  await session.scroll({ dx: -80, dy: 120, x: 200, y: 300, captureAfter: false })
  expect(driver.calls.slice(-2)).toEqual([
    { name: 'scroll', args: { ...backgroundWindow, scope: 'window', x: 200, y: 300, direction: 'down', amount: 3, by: 'line' } },
    { name: 'scroll', args: { ...backgroundWindow, scope: 'window', x: 200, y: 300, direction: 'left', amount: 2, by: 'line' } },
  ])
})

test('element drags convert screen-point AX frames into returned-image pixels, not Retina pixels', async () => {
  const { driver, session } = await fixture()
  expect((await session.capture({ mode: 'som' })).elements?.[1]?.bounds).toEqual([87, 87, 87, 35])
  await session.drag({ startElement: 2, endX: 800, endY: 600, captureAfter: false }); expect([driver.last()?.args.from_x, driver.last()?.args.from_y]).toEqual([130.5, 104.5])
})

test.each(['doubleClick', 'rightClick', 'middleClick', 'tripleClick'] as const)('%s uses a driver operation that actually supports its button/count', async method => {
  const { driver, session } = await fixture(); await session.capture({ mode: 'som' }); await session[method]({ element: 2, captureAfter: false })
  expect(driver.last()).toEqual(method === 'doubleClick' ? { name: 'double_click', args: { ...backgroundWindow, element_token: 's00000001:7' } }
    : method === 'tripleClick' ? { name: 'click', args: { ...backgroundWindow, scope: 'window', x: 130.5, y: 104.5, button: 'left', count: 3 } }
    : { name: 'click', args: { ...backgroundWindow, element_token: 's00000001:7', button: method === 'rightClick' ? 'right' : 'middle', count: 1 } })
})

test('AX-only captures keep token addressing; an element without a token is never addressed by bare index', async () => {
  const { driver, session } = await fixture()
  expect((await session.capture({ mode: 'ax' })).pngB64).toBeUndefined(); await session.click({ ...click, element: 2 })
  expect(driver.last()?.args).toEqual({ ...backgroundWindow, element_token: 's00000001:7', button: 'left', count: 1 })
  driver.state.elements = [{ element_index: 7, role: 'AXButton', label: 'Save' }]
  await session.capture({ mode: 'ax' }); const n = driver.calls.length
  await expect(session.click({ ...click, element: 1 })).rejects.toThrow('no snapshot-bound handle'); expect(driver.calls.length).toBe(n)
})

test('the frontmost normal window wins, never a rear window or a menu layer', async () => {
  const { driver, session } = await fixture(), bounds = { x: 0, y: 39, width: 900, height: 700 }
  driver.windows = [
    { pid: 42, window_id: 10, is_on_screen: true, title: 'Rear', layer: 0, z_index: 3, bounds },
    { pid: 42, window_id: 20, is_on_screen: true, title: 'Front', layer: 0, z_index: 9, bounds },
    { pid: 42, window_id: 30, is_on_screen: true, title: 'Menu', layer: 101, z_index: 50, bounds },
  ]
  await session.capture({ mode: 'som' }); expect(driver.last()?.args.window_id).toBe(20)
})

test('a visible untitled front panel outranks a titled rear window and a sharing indicator', async () => {
  const { driver, session } = await fixture(), bounds = { width: 900, height: 700 }
  driver.windows = [
    { pid: 42, window_id: 1, title: 'Rear', is_on_screen: true, layer: 0, z_index: 3, bounds },
    { pid: 42, window_id: 2, title: '', is_on_screen: true, layer: 8, z_index: 8, bounds },
    { pid: 42, window_id: 3, title: 'Sharing', is_on_screen: true, layer: 0, kind: 'window_sharing_indicator', z_index: 10, bounds },
  ]
  await session.capture({ mode: 'ax' }); expect(driver.last()?.args.window_id).toBe(2)
})

test.each([19, null, 2.5] as const)('a named capture never guesses between visible windows with ambiguous stacking: %s', async z_index => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    driver.windows.push({ pid: 42, window_id: 101, title: 'Titled sibling', is_on_screen: true, z_index, bounds: { width: 900, height: 600 } })
    for (let i = 0; i < 2; i++) {
      await expect(session.capture({ mode: 'ax', app: 'Safari' })).rejects.toThrow(/ambiguous/i)
      expect(session.observed).toBe(false)
      driver.windows.reverse()
    }
    expect(driver.snapshots).toBe(0)
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

test('a newly ambiguous stack blocks an otherwise eligible window-local click even while idle', async () => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' })
    driver.windows.push({ pid: 42, window_id: 101, is_on_screen: true, z_index: null, bounds: { width: 900, height: 600 } })
    await expect(session.click({ ...click, element: 2 })).rejects.toThrow(/ambiguous/i)
    expect(session.observed).toBe(false)
    expect(driver.snapshots).toBe(1)
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

function twoWindows(z: readonly [number, number]) {
  const fixture = backgroundFixture(), { driver } = fixture, original = driver.callTool.bind(driver)
  driver.windows = (['front.png', 'home.png'] as const).map((title, i) => ({ pid: 42, window_id: 100 + i, title, layer: 0, is_on_screen: true, z_index: z[i] ?? 0, bounds: { x: 0, y: 39, width: 900, height: 600 } }))
  driver.callTool = (name, args) => {
    const result = original(name, args)
    if (name !== 'get_window_state') return result
    const title = driver.windows.find(w => w.window_id === args.window_id)?.title ?? ''
    return { ...result, structuredContent: { ...driver.state, window_id: args.window_id ?? null, window_title: title } }
  }
  return fixture
}

test('with two windows open, the error lists them and a chosen one is captured without raising it', async () => {
  const { host, session, driver, inputs } = twoWindows([19, 19])
  try {
    const listed = '100 "front.png", 101 "home.png"'
    await expect(session.capture({ mode: 'ax', app: 'Safari' })).rejects.toThrow(listed)
    await expect(session.focusApp('Safari')).rejects.toThrow(listed)
    await expect(session.capture({ mode: 'ax', app: 'Safari', window: 'missing' })).rejects.toThrow('No window matches')
    await expect(session.capture({ mode: 'ax', app: 'Safari', window: 'png' })).rejects.toThrow('Several windows match')
    expect(driver.snapshots).toBe(0)
    for (const window of ['101', 'home.png', 'HOME']) {
      expect(await session.capture({ mode: 'som', app: 'Safari', window })).toMatchObject({ windowId: 101, windowTitle: 'home.png', otherWindows: '100 "front.png"' })
    }
    expect(inputs()).toEqual([])
    await session.click({ ...click, element: 2 })
    expect(inputs()).toEqual([{ name: 'click', args: expect.objectContaining({ window_id: 101, delivery_mode: 'background' }) }])
    expect((await session.focusApp('Safari', undefined, undefined, 'home.png')).ok).toBe(true)
    expect(inputs().at(-1)).toEqual({ name: 'bring_to_front', args: { pid: 42, window_id: 101 } })
  } finally { await host.dispose() }
})

test('a chosen window that closes is refused, never replaced by its sibling', async () => {
  const { host, session, driver, inputs } = twoWindows([19, 5])
  try {
    await session.capture({ mode: 'ax', app: 'Safari', window: '101' })
    driver.windows.pop()
    await expect(session.click({ ...click, element: 2 })).rejects.toThrow('No window matches')
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

test('keys for a chosen window behind another window of the front app are sent only with that window in front', async () => {
  const { host, session, inputs, takeFocus } = twoWindows([19, 5])
  try {
    takeFocus()
    await session.capture({ mode: 'ax', app: 'Safari', window: '101' })
    await session.key({ key: 'tab', captureAfter: false })
    expect(inputs()).toEqual([{ name: 'press_key', args: expect.objectContaining({ window_id: 101, delivery_mode: 'foreground' }) }])
  } finally { await host.dispose() }
})

test('window needs an app and is only valid where a window is picked', async () => {
  const { session } = await fixture(), run = (inputs: JsonObject) => computerUse(inputs, { metadata: {} }, { session })
  await expect(run({ action: 'capture', window: '100' })).rejects.toThrow('needs app')
  await expect(run({ action: 'click', element: 1, window: '100' })).rejects.toThrow('not valid')
})

test('two equally plausible hidden windows cannot be selected by array order', async () => {
  const { host, session, driver } = backgroundFixture()
  try {
    driver.windows = [100, 101].map(window_id => ({ pid: 42, window_id, title: 'Untitled', is_on_screen: false,
      on_current_space: false, z_index: null, bounds: { width: 900, height: 600 } }))
    await expect(session.capture({ mode: 'ax', app: 'Safari' })).rejects.toThrow(/ambiguous/i)
    expect(driver.snapshots).toBe(0)
  } finally { await host.dispose() }
})

test.each(['ax_window_unresolved', 'ax_app_launching'] as const)('a transient %s reads the exact window once more, with no pixels for AX', async reason => {
  const { driver, session } = await fixture(), original = driver.callTool.bind(driver)
  driver.callTool = (name, args) => {
    const r = original(name, args)
    return name === 'get_window_state' && driver.snapshots === 1
      ? ok({ app_name: 'Xerxes Agents', pid: 42, window_id: 100, degraded_reason: `${reason}: still starting`, elements: [] }) : r
  }
  expect((await session.capture({ mode: 'ax', app: 'Xerxes Agents' })).elements).toHaveLength(2)
  expect(driver.calls.filter(c => c.name === 'get_window_state').map(c => [c.args.window_id, c.args.include_screenshot])).toEqual([[100, false], [100, false]])
})

test.each(['ax', 'som'] as const)('named Safari %s recovers a usable off-Space window, pins it and refuses new foreground windows', async mode => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  driver.apps = [{ name: 'Safari', bundle_id: 'com.apple.Safari', pid: 42, running: true, active: false }]
  const hidden = { pid: 42, layer: 0, is_on_screen: false, on_current_space: false, z_index: null }
  driver.windows = [
    { ...hidden, window_id: 10, title: '', bounds: { width: 2064, height: 52 } },
    { ...hidden, window_id: 11, title: 'Intended', bounds: { width: 2064, height: 1293 } },
    { ...hidden, window_id: 12, title: 'Other', on_current_space: true, bounds: { width: 836, height: 527 } },
  ]
  const original = driver.callTool.bind(driver)
  driver.callTool = (name, args) => {
    const r = original(name, args)
    if (name !== 'get_window_state') return r
    const state = { app_name: 'Safari', pid: 42, window_id: args.window_id ?? null }
    return { ...r, structuredContent: args.window_id === 11 ? { ...driver.state, ...state, window_title: 'Intended' }
      : { ...state, elements: [], degraded_reason: 'ax_window_unresolved: no matching AXWindow' } }
  }
  try {
    const cap = await session.capture({ mode, app: 'Safari' })
    expect(cap.elements).toHaveLength(2); expect(cap.warning).toContain('another window'); expect(cap.windowTitle).toBe('Intended')
    expect(Boolean(cap.pngB64)).toBe(mode === 'som')
    expect(driver.calls.some(c => c.args.window_id === 10 || c.name === 'bring_to_front')).toBe(false)
    await session.click({ ...click, element: 2, captureAfter: true })
    expect(driver.calls.find(c => c.name === 'click')?.args.window_id).toBe(11)
    expect(driver.last()?.args.window_id).toBe(11)
    driver.windows.push({ ...hidden, window_id: 13, title: 'New', is_on_screen: true, on_current_space: true, z_index: 7, bounds: { width: 500, height: 400 } })
    await expect(session.click({ ...click, element: 2 })).rejects.toThrow('Window changed')
    expect(driver.calls.filter(c => c.name === 'click')).toHaveLength(1)
    if (mode === 'ax') expect(driver.calls.some(c => c.args.include_screenshot === true)).toBe(false)
  } finally { await host.dispose() }
})

test('an unresolved visible window cannot be replaced with a rear one or arm blind keyboard input', async () => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  driver.windows.push({ pid: 42, window_id: 200, is_on_screen: false, title: 'Rear', bounds: { width: 500, height: 300 } })
  driver.state.degraded_reason = 'ax_window_unresolved: no tree'; driver.state.elements = []
  try {
    await expect(session.capture({ mode: 'ax', app: 'Xerxes Agents' })).rejects.toThrow('ax_window_unresolved')
    expect(session.observed).toBe(false); expect(driver.snapshots).toBe(2)
    expect(driver.calls.some(c => c.args.window_id === 200)).toBe(false)
    const cap = await session.capture({ mode: 'som', app: 'Xerxes Agents' })
    expect(cap.pngB64).toBe(PNG); expect(cap.warning).toContain('ax_window_unresolved')
  } finally { await host.dispose() }
})

test('a stale window ID triggers fresh discovery for an explicit app capture only', async () => {
  const { driver, session } = await fixture(), original = driver.callTool.bind(driver)
  driver.callTool = (name, args) => {
    const r = original(name, args)
    if (name !== 'get_window_state' || args.window_id !== 100) return r
    driver.windows = [{ pid: 42, window_id: 101, bounds: { width: 900, height: 700 } }]
    return failed('window_id_not_found')
  }
  await session.capture({ mode: 'ax', app: 'Xerxes Agents' })
  expect(driver.last()?.args.window_id).toBe(101)
  expect(driver.calls.filter(c => c.name === 'list_windows')).toHaveLength(2)
  expect(driver.calls.some(c => c.name === 'get_desktop_state')).toBe(false)
})

test.each(['ax', 'som', 'vision'] as const)('an empty %s capture cannot authorize blind input, even without a degraded reason', async mode => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  driver.state.screenshot_frame_valid = false
  if (mode !== 'vision') driver.state.elements = [{ role: 'AXButton' }]
  try {
    await expect(session.capture({ mode, app: 'Xerxes Agents' })).rejects.toThrow('no usable controls or pixels')
    expect(session.observed).toBe(false)
    await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow('capture again')
    expect(driver.calls.some(c => c.name === 'press_key')).toBe(false)
  } finally { await host.dispose() }
})

test('a degraded tree cannot expose stale handles alongside valid pixels', async () => {
  const { driver, session } = await fixture()
  driver.state.degraded_reason = 'ax_window_unresolved'
  const capture = await session.capture({ mode: 'som' })
  expect(capture.pngB64).toBe(PNG); expect(capture.elements).toEqual([])
  await expect(session.click({ ...click, element: 2 })).rejects.toThrow('capture again')
  expect(driver.calls.some(c => c.name === 'click')).toBe(false)
})

test.each(['implicit', 'ambiguous', 'wrong identity'] as const)('no hidden sibling observation for %s targeting', async variant => {
  const { driver, session } = await fixture(), hidden = { pid: 42, layer: 0, is_on_screen: false, on_current_space: false, bounds: { width: 900, height: 500 } }
  driver.windows = [{ ...hidden, window_id: 100, title: 'Current', on_current_space: true }, { ...hidden, window_id: 200, title: 'Other' }]
  if (variant === 'ambiguous') driver.windows.push({ ...hidden, window_id: 300, title: 'Second' })
  driver.state = { pid: variant === 'wrong identity' ? 77 : 42, window_id: 100, app_name: 'Xerxes Agents', degraded_reason: 'ax_window_unresolved', elements: [] }
  await expect(session.capture({ mode: 'ax', ...(variant === 'implicit' ? {} : { app: 'Xerxes Agents' }) })).rejects.toThrow(/ax_window_unresolved|ID mismatch/)
  expect(driver.calls.filter(c => c.name === 'get_window_state').every(c => c.args.window_id === 100)).toBe(true)
  expect(driver.snapshots).toBe(variant === 'wrong identity' ? 1 : 2)
})

test('capture_after is the observation for the next input, and still yields to the user', async () => {
  const { host, driver, takeover } = fakeHost(), session = host.toolOptions({}, {})!.session!
  await session.capture({ mode: 'som' })
  expect((await session.click({ ...click, element: 2, captureAfter: true })).capture?.elements).toHaveLength(2)
  expect((await session.key({ key: 'Enter', captureAfter: true })).ok).toBe(true)
  expect(driver.calls.filter(c => ['click', 'press_key'].includes(c.name))).toHaveLength(2)
  takeover(); await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow(/activity/)
  expect(driver.calls.filter(c => c.name === 'press_key')).toHaveLength(1)
  await host.dispose()
})

test.each(['frontmost', 'unknown', 'contradictory'] as const)('explicit background delivery does not depend on concurrent input eligibility: %s', async state => {
  const { host, session, editor, takeFocus, inputs } = backgroundFixture()
  try {
    if (state !== 'unknown') takeFocus()
    editor.active = state === 'contradictory'
    await session.capture({ mode: 'som', app: 'Safari' })
    await session.click({ ...click, element: 2, captureAfter: true })
    await session.scroll({ dx: 40, dy: 80, x: 10, y: 20, captureAfter: true })
    await session.key({ key: 'command+f', captureAfter: true })
    await session.type({ text: 'query', captureAfter: false })
    expect(inputs().map(c => c.name)).toEqual(['click', 'scroll', 'scroll', 'hotkey', 'type_text'])
    for (const { args } of inputs()) expect(args).toMatchObject(backgroundWindow)
  } finally { await host.dispose() }
})

test('a named background window stays targeted while the owner works elsewhere, even during preflight', async () => {
  const { host, session, userInput, driver, inputs } = backgroundFixture()
  try {
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      userInput()
      if (name === 'hotkey') {
        driver.state.window_title = 'README.md'
        driver.windows = driver.windows.map(w => ({ ...w, title: 'README.md' }))
      }
      return original(name, args)
    }
    expect(await session.capture({ mode: 'som', app: 'Safari' })).toMatchObject({ pid: 42, windowId: 100 })
    await session.scroll({ x: 300, y: 200, dy: 120, dx: 0, captureAfter: true })
    await session.key({ key: 'command+f', captureAfter: true })
    await session.type({ text: 'benchmarks', captureAfter: true })
    await session.key({ key: 'Enter', captureAfter: true })
    await session.click({ ...click, element: 2, captureAfter: true })
    await session.type({ text: 'README', element: 2, captureAfter: true })
    await session.click({ ...click, x: 55, y: 125 })
    expect(inputs().map(c => c.name)).toEqual(['scroll', 'hotkey', 'type_text', 'press_key', 'click', 'type_text', 'click'])
    for (const { args } of inputs()) expect(args).toMatchObject({ pid: 42, window_id: 100, delivery_mode: 'background' })
    expect(inputs()[0]?.args).toMatchObject({ scope: 'window', direction: 'down', amount: 3 })
    expect(inputs()[4]?.args.element_token).toBe('s00000001:7')
    expect(inputs().at(-1)?.args.capture_id).toBe('bound-frame')
    await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow('capture again')
  } finally { await host.dispose() }
})

test.each(['active', 'unknown-active', 'two-active', 'missing-pid', 'missing-window', 'implicit', 'changed-window', 'owner-switched', 'during-AX', 'lost-echo'] as const)(
  'concurrent input needs a named, verified background window: %s', async variant => {
    const { host, session, driver, userInput, takeFocus, editor, browser, inputs } = backgroundFixture()
    try {
      if (variant === 'active' || variant === 'implicit') takeFocus()
      if (variant === 'unknown-active') editor.active = false
      if (variant === 'two-active') driver.apps.push({ ...editor, name: 'Second', pid: 77 })
      if (variant === 'missing-pid') delete driver.state.pid
      if (variant === 'missing-window') delete driver.state.window_id
      await session.capture({ mode: 'ax', ...(variant === 'implicit' ? {} : { app: 'Safari' }) })
      if (variant === 'implicit') { browser.active = false; editor.active = true }
      if (variant === 'owner-switched') takeFocus()
      if (variant === 'changed-window') driver.windows = driver.windows.map(w => ({ ...w, window_id: 123 }))
      if (variant === 'lost-echo') delete driver.state.window_id
      const original = driver.callTool.bind(driver)
      driver.callTool = (name, args) => {
        if (variant === 'during-AX' && name === 'get_window_state') takeFocus()
        return original(name, args)
      }
      userInput()
      await expect(session.click({ ...click, element: 2 })).rejects.toThrow(/activity|[Ww]indow|[Tt]arget|changed/)
      expect(inputs()).toEqual([])
      expect(session.observed).toBe(false)
    } finally { await host.dispose() }
  },
)

test('a foreground transition invalidates background authority even without another hardware event', async () => {
  const { host, session, takeFocus, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'som', app: 'Safari' })
    takeFocus()
    await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow(/activity|[Ww]indow|[Tt]arget/)
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

test('concurrency never excuses a changed element, unbound click, shared shortcut, menu or strict observation', async () => {
  const { host, session, driver, userInput, inputs } = backgroundFixture()
  try {
    delete driver.state.capture_id
    for (const key of ['command+v', 'command+c', 'command+tab', 'command+space', 'command+s']) {
      await session.capture({ mode: 'som', app: 'Safari' }); userInput()
      await expect(session.key({ key, captureAfter: false })).rejects.toThrow(/activity/)
    }
    await session.capture({ mode: 'som', app: 'Safari' }); userInput()
    await expect(session.click({ ...click, x: 200, y: 200 })).rejects.toThrow(/activity/)
    const capture = await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    await expect(session.click({ ...click, element: 2 }, undefined, { capture, check() {} })).rejects.toThrow(/activity/)
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    driver.state.elements = [{ element_index: 7, element_token: 's00000001:7', role: 'AXMenuButton', label: 'Options', frame: { x: 10, y: 20, w: 200, h: 20 } }]
    await expect(session.click({ ...click, element: 2 })).rejects.toThrow(/changed/)
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    await expect(session.click({ ...click, element: 1 })).rejects.toThrow(/activity/)
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

test('a background error during concurrent use cannot borrow the relaxed guard to take focus', async () => {
  const { host, session, driver, userInput, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    driver.actionResult = failed('background_unavailable')
    await expect(session.key({ key: 'command+l', captureAfter: true })).rejects.toThrow(/activity/)
    expect(inputs().map(c => [c.name, c.args.delivery_mode])).toEqual([['hotkey', 'background']])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

function localConfirmFixture() {
  const fixture = backgroundFixture()
  const counts = Array<number>(14).fill(1)
  let clicked = 0
  const session = new ComputerUseSession({ port: new CuaBackend(fixture.driver), inputActivity: () => counts.join(':'), lastHidEventAt: type => type === 5 ? clicked + 1 : clicked })
  const gate = new ComputerUseGate(() => ({ enabled: true, autonomous: false, epoch: 1 }))
  const broker = gate.broker({ request: async () => 'approve' }, 'local', () => 'prompt')
  async function run(args: JsonObject) {
    const call = toolCall('computer_use', args)
    counts[0] = counts[1] = counts[0]! + 1
    clicked = performance.now()
    expect(await broker.request({ toolCall: call, inputs: args, requestId: 'req', description: 'fixture' })).toBe('approve')
    return computerUse(call.function.arguments, { sessionId: 'local', metadata: {} }, { session, gate })
  }
  return { ...fixture, session, counts, run }
}

test.each(['click', 'scroll', 'changed pixels', 'extra movement', 'after focus', 'next key', 'next field changed', 'next key after switching back', 'double_click', 'right_click'] as const)('local Confirm with window coordinates: %s', async variant => {
  const { host, driver, inputs, takeFocus, browser, editor, session, counts, run } = localConfirmFixture()
  try {
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      const result = original(name, args)
      if (args.delivery_mode === 'foreground') takeFocus()
      if (args.delivery_mode !== 'background' || name === 'press_key') return result
      if (variant === 'changed pixels') driver.jpeg = true
      if (variant === 'extra movement') counts[4] = 2
      driver.state.capture_id = 'refreshed'
      return failed('background_unavailable')
    }
    if (variant === 'after focus') {
      expect(await run({ action: 'focus_app', app: 'Safari' })).toMatchObject({ ok: true })
      takeFocus()
    }
    await run({ action: 'capture', app: 'Safari', mode: 'vision' })
    const action = variant === 'double_click' || variant === 'right_click' || variant === 'scroll' ? variant : 'click'
    const followUp = variant.startsWith('next ')
    const attempt = run({ action, ...(action === 'scroll' ? { dy: 80 } : {}), x: 60, y: 110, capture_after: followUp })
    if (variant === 'changed pixels' || variant === 'extra movement') {
      await expect(attempt).rejects.toThrow(variant === 'changed pixels' ? /Screenshot changed/ : /activity/)
      expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background'])
    } else {
      expect(await attempt).toMatchObject({ dispatch: 'acknowledged' })
      expect(inputs().map(c => c.args.delivery_mode ?? c.name)).toEqual([variant === 'after focus' ? 'bring_to_front' : 'background', 'foreground'])
      expect(inputs()[1]?.args).toMatchObject({ pid: 42, window_id: 100, x: 60, y: 110,
        ...(action === 'scroll' ? {} : { capture_id: variant === 'after focus' ? 'bound-frame' : 'refreshed' }),
        ...(action === 'right_click' ? { button: 'right' } : {}), ...(action === 'double_click' ? { count: 2 } : {}) })
      if (followUp) {
        expect(session.observed).toBe(true)
        // The confirmation window itself can take focus away from the previous action's target.
        if (variant === 'next key after switching back') { browser.active = false; editor.active = true }
        driver.jpeg = variant === 'next field changed'
        const next = run({ action: 'key', key: 'Tab' })
        if (variant === 'next field changed') {
          await expect(next).rejects.toThrow(/Screenshot changed/)
          expect(inputs()).toHaveLength(2)
        } else {
          expect(await next).toMatchObject({ ok: true })
          expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background', 'foreground', 'background'])
        }
      }
    }
  } finally { await session.stop(); await host.dispose() }
})

test.each(['drag', 'click', 'set_value', 'mouse_move', 'changed target', 'takeover'] as const)('Confirm returns to the controller after explicit focus: %s', async variant => {
  const { host, driver, inputs, takeFocus, browser, editor, session, counts, run } = localConfirmFixture()
  try {
    await run({ action: 'focus_app', app: 'Safari' })
    takeFocus()
    await run({ action: 'capture', app: 'Safari', mode: 'som' })
    browser.active = false; editor.active = true
    if (variant === 'takeover') counts[7] = 2
    if (variant === 'changed target') driver.state.window_id = 101
    const attempt = run(variant === 'click' ? { action: 'click', element: 2 }
      : variant === 'set_value' ? { action: 'set_value', element: 2, value: 'draft' }
      : variant === 'mouse_move' ? { action: 'mouse_move', x: 10, y: 30 }
      : { action: 'drag', start_x: 10, start_y: 30, end_x: 40, end_y: 60 })
    if (variant === 'changed target' || variant === 'takeover') {
      await expect(attempt).rejects.toThrow(variant === 'takeover' ? /activity/ : /mismatch/)
      expect(inputs().map(c => c.name)).toEqual(['bring_to_front'])
    } else {
      expect(await attempt).toMatchObject({ ok: true })
      expect(inputs().map(c => c.name)).toEqual(['bring_to_front', variant === 'mouse_move' ? 'move_cursor' : variant])
      const { args } = inputs()[1]!
      expect(args.target ?? args).toMatchObject({ pid: 42, window_id: 100 })
      expect(args.delivery_mode).toBe(variant === 'drag' || variant === 'click' ? 'foreground' : undefined)
    }
  } finally { await session.stop(); await host.dispose() }
})

test.each(['hotkey', 'press_key', 'type_text', 'click', 'double_click', 'scroll'] as const)('foreground recovery rechecks the exact window and sends %s just once after a definite refusal', async tool => {
  const { host, session, driver, inputs, takeFocus } = backgroundFixture()
  try {
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      const result = original(name, args)
      if (name !== tool || args.key === 'tab') return result
      if (args.delivery_mode === 'foreground') {
        if (tool === 'press_key' || tool === 'type_text') takeFocus()
        return ok({ effect: 'confirmed' })
      }
      driver.state.elements = [
        { element_index: 0, role: 'AXWindow', label: 'Workspace', frame: { x: 0, y: 39, w: 1800, h: 1130 } },
        { element_index: 7, element_token: 's00000002:7', role: 'AXTextField', label: 'Search', value: 'hello', frame: { x: 100, y: 139, w: 100, h: 40 } },
      ]
      driver.state.capture_id = 'new-frame'
      if (tool === 'hotkey') return failed('background_unavailable')
      if (tool === 'press_key') return { ...failed('focus failure'), structuredContent: { error: { code: 'target_focus_unconfirmed' } } }
      return ok({ effect: 'refused', code: tool === 'click' ? 'select_menu_would_raise_window' : 'background_unavailable' })
    }
    await session.capture({ mode: 'som', app: 'Safari' })
    const result = await (tool === 'click' ? session.click({ ...click, x: 60, y: 110, captureAfter: true })
      : tool === 'double_click' ? session.doubleClick({ element: 2, captureAfter: true })
      : tool === 'scroll' ? session.scroll({ element: 2, dx: 0, dy: 80, captureAfter: true })
      : tool === 'type_text' ? session.type({ element: 2, text: 'query', captureAfter: true })
      : session.key({ key: tool === 'hotkey' ? 'command+f' : 'Enter', captureAfter: true }))
    expect(inputs().map(c => [c.name, c.args.delivery_mode])).toEqual([[tool, 'background'], [tool, 'foreground']])
    const first = inputs()[0]!, last = inputs()[1]!
    const between = driver.calls.slice(driver.calls.indexOf(first) + 1, driver.calls.indexOf(last))
    expect(between.some(c => c.name === 'get_window_state' && c.args.window_id === 100)).toBe(true)
    expect(between.some(c => c.name === 'list_windows')).toBe(true)
    expect(last.args).toEqual({ ...first.args, delivery_mode: 'foreground',
      ...(first.args.element_token ? { element_token: 's00000002:7' } : {}), ...(tool === 'click' ? { capture_id: 'new-frame' } : {}) })
    expect(result).toMatchObject({ ok: true, dispatch: 'acknowledged', outcome: 'verified', message: expect.stringMatching(/foreground/i), capture: { pid: 42, windowId: 100 } })
    expect(session.observed).toBe(true)
    await session.key({ key: 'Tab', captureAfter: false })
    expect(inputs().at(-1)?.args.delivery_mode).toBe('background')
  } finally { await host.dispose() }
})

test.each(['user_busy', 'partial', 'unknown', 'sent', 'unverifiable', 'suspected_noop', 'ambiguous text', 'conflicting JSON', 'conflicting code', 'denied', 'drag', 'bound'] as const)('no foreground replay for %s', async variant => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    const capture = await session.capture({ mode: variant === 'drag' ? 'som' : 'ax', app: 'Safari' })
    driver.actionResult = variant === 'ambiguous text' ? failed('background_unavailable: delivery timed out; result unknown')
      : variant === 'conflicting JSON' ? { ...failed('{"dispatched":true,"effect":"partial"}'), structuredContent: { code: 'background_unavailable' } }
      : variant === 'conflicting code' ? { ...failed('{"error":{"code":"user_busy"}}'), structuredContent: { code: 'background_unavailable' } }
      : variant === 'user_busy' || variant === 'denied' ? ok({ effect: 'refused', code: variant })
      : variant === 'sent' ? ok({ effect: 'refused', code: 'background_unavailable', dispatched: true })
      : variant === 'bound' || variant === 'drag' ? ok({ effect: 'refused', code: 'background_unavailable' })
      : ok({ effect: variant, code: 'background_unavailable' })
    if (variant === 'bound') {
      const pending = session.click({ ...click, element: 2 }, undefined, { capture, check() {} })
      await expect(pending).rejects.toThrow(/foreground|focus_app/i)
    } else if (variant === 'drag') await session.drag({ startX: 10, startY: 10, endX: 50, endY: 70, captureAfter: false })
    else await session.key({ key: 'Enter', captureAfter: false })
    expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background'])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test.each(['target', 'control', 'echo', 'activity', 'cancel', 'takeover', 'pixels'] as const)('foreground recovery stops on a change during revalidation: %s', async variant => {
  const { host, session, driver, inputs, userInput, takeFocus } = backgroundFixture()
  try {
    const abort = new AbortController(), original = driver.callTool.bind(driver)
    let refused = false, checked = false
    driver.callTool = (name, args) => {
      if (refused && name === 'get_window_state') {
        checked = true
        if (variant === 'target') driver.windows = driver.windows.map(w => ({ ...w, window_id: 999 }))
        if (variant === 'control') driver.state.elements = []
        if (variant === 'echo') delete driver.state.pid
        if (variant === 'activity') userInput()
        if (variant === 'cancel') abort.abort()
        if (variant === 'takeover') takeFocus()
        if (variant === 'pixels') driver.jpeg = true
      }
      const result = original(name, args)
      if (name !== 'click') return result
      refused = true
      return ok({ effect: 'refused', code: 'background_unavailable' })
    }
    await session.capture({ mode: 'som', app: 'Safari' })
    const attempt = session.click({ ...click, ...(variant === 'pixels' ? { x: 60, y: 110 } : { element: 2 }) }, abort.signal)
    await expect(attempt).rejects.toThrow(/activity|cancel|abort|window|target|element|screen|frame/i)
    expect(checked).toBe(true)
    expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background'])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test.each(['vision', 'som', 'ax'] as const)('a changed recipient inside the same window stops foreground keyboard recovery in %s mode', async mode => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    driver.state.focused_element_index = 7
    await session.capture({ mode, app: 'Safari' })
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      const result = original(name, args)
      if (args.delivery_mode !== 'background') return result
      if (mode === 'ax') driver.state.focused_element_index = 0
      else driver.jpeg = true
      return ok({ effect: 'refused', code: 'target_focus_unconfirmed' })
    }
    const input = mode === 'vision' ? session.key({ key: 'Enter', captureAfter: false }) : session.type({ text: 'query', captureAfter: false })
    await expect(input).rejects.toThrow(/changed/i)
    expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background'])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test.each(['replacement', 'lost echo', 'ambiguous focus'] as const)('a foreground capture_after still rejects a %s', async variant => {
  const { host, session, driver, inputs, takeFocus, editor } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' })
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      const result = original(name, args)
      if (args.delivery_mode === 'background') return failed('background_unavailable')
      if (args.delivery_mode !== 'foreground') return result
      takeFocus()
      if (variant === 'replacement') driver.windows = driver.windows.map(w => ({ ...w, window_id: 999 }))
      if (variant === 'lost echo') delete driver.state.pid
      if (variant === 'ambiguous focus') editor.active = true
      return ok({ effect: 'confirmed' })
    }
    expect(await session.key({ key: 'Tab', captureAfter: true })).toMatchObject({ dispatch: 'acknowledged', message: expect.stringContaining('capture_after failed') })
    expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background', 'foreground'])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test('a second refusal ends foreground recovery without recursion or a new observation', async () => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    driver.actionResult = ok({ effect: 'refused', code: 'background_unavailable' })
    await session.capture({ mode: 'ax', app: 'Safari' })
    expect(await session.key({ key: 'Enter', captureAfter: true })).toMatchObject({ ok: false, outcome: 'unknown' })
    expect(inputs().map(c => c.args.delivery_mode)).toEqual(['background', 'foreground'])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test.each(['key', 'type', 'scroll'] as const)('PID-only background %s is not safe with multiple eligible windows', async action => {
  const { host, session, driver, userInput, inputs } = backgroundFixture()
  try {
    driver.windows.push({ pid: 42, window_id: 101, is_on_screen: true, z_index: 1, bounds: { width: 900, height: 600 } })
    await session.capture({ mode: 'som', app: 'Safari' }); userInput()
    const result = action === 'key' ? session.key({ key: 'Enter', captureAfter: false })
      : action === 'type' ? session.type({ text: 'query', captureAfter: false }) : session.scroll({ dx: 0, dy: 180, captureAfter: false })
    await expect(result).rejects.toThrow(/activity|window/i)
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

test('background hover and drag use only window-local coordinates, never the physical pointer path', async () => {
  const { host, session, userInput, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'som', app: 'Safari' }); userInput()
    await session.mouseMove({ x: 100, y: 200, captureAfter: true }); userInput()
    await session.drag({ startX: 100, startY: 200, endX: 300, endY: 400, captureAfter: false })
    expect(inputs()).toEqual([
      { name: 'move_cursor', args: { target: { kind: 'window', pid: 42, window_id: 100 }, scope: 'window', x: 100, y: 200 } },
      { name: 'drag', args: { pid: 42, window_id: 100, scope: 'window', delivery_mode: 'background', from_x: 100, from_y: 200, to_x: 300, to_y: 400 } },
    ])
  } finally { await host.dispose() }
})

test.each(['takeover', 'during-read', 'lost-echo', 'replacement'] as const)('a background capture_after cannot transfer authority on %s', async variant => {
  const { host, driver, session, userInput, inputs, takeFocus } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      if (name === 'get_window_state' && variant === 'during-read') takeFocus()
      if (name === 'scroll') {
        if (variant === 'takeover') takeFocus()
        if (variant === 'lost-echo') delete driver.state.pid
        if (variant === 'replacement') driver.windows = driver.windows.map(w => ({ ...w, window_id: 123 }))
      }
      return original(name, args)
    }
    expect(await session.scroll({ dx: 0, dy: 80, captureAfter: true })).toMatchObject({ dispatch: 'acknowledged', outcome: 'unknown', message: expect.stringContaining('capture_after failed') })
    expect(session.observed).toBe(false)
    expect(inputs()).toHaveLength(1)
    expect(driver.calls.some(c => c.args.window_id === 123)).toBe(false)
  } finally { await host.dispose() }
})

test('a second window blocks background typing even with a token, not a window-local scroll', async () => {
  const { host, session, driver, userInput, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    driver.windows.push({ pid: 42, window_id: 101, is_on_screen: true, z_index: 1, bounds: { width: 900, height: 600 } })
    await expect(session.type({ text: 'not sent', captureAfter: false })).rejects.toThrow(/target changed/)
    expect(inputs()).toHaveLength(0)
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    await expect(session.type({ element: 2, text: 'not sent', captureAfter: false })).rejects.toThrow(/activity|window/i)
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    await session.scroll({ element: 2, dx: 0, dy: 80, captureAfter: false })
    expect(inputs()).toEqual([{ name: 'scroll', args: expect.objectContaining({ pid: 42, window_id: 100, element_token: 's00000001:7', delivery_mode: 'background' }) }])
  } finally { await host.dispose() }
})

test.each(['idle', 'during-AX'] as const)('multiple windows require a stable exact foreground typing target: %s', async variant => {
  const { host, session, driver, userInput, inputs } = backgroundFixture()
  const secondWindow = () => driver.windows.push({ pid: 42, window_id: 101, is_on_screen: true, z_index: 1, bounds: { width: 900, height: 600 } })
  try {
    if (variant === 'idle') secondWindow()
    await session.capture({ mode: 'ax', app: 'Safari' })
    const original = driver.callTool.bind(driver)
    if (variant === 'during-AX') {
      userInput()
      driver.callTool = (name, args) => {
        if (name === 'get_window_state') secondWindow()
        return original(name, args)
      }
    }
    const attempt = session.type({ element: 2, text: 'query', captureAfter: false })
    if (variant === 'idle') {
      expect((await attempt).ok).toBe(true)
      expect(inputs()).toEqual([{ name: 'type_text', args: { pid: 42, window_id: 100, element_token: 's00000001:7', text: 'query', delivery_mode: 'foreground' } }])
    } else {
      await expect(attempt).rejects.toThrow(/target changed|window/i)
      expect(inputs()).toEqual([])
    }
  } finally { await host.dispose() }
})

test.each(['background', 'unknown', 'contradictory', 'frontmost'] as const)('a menu button uses foreground recovery only for a verified background window: %s', async state => {
  const { host, session, driver, inputs, editor, browser } = backgroundFixture()
  try {
    browser.active = state === 'frontmost' || state === 'contradictory'
    editor.active = state === 'background' || state === 'contradictory'
    driver.state.elements = [{ element_index: 7, element_token: 's00000001:7', role: 'AXMenuButton', label: 'Options', frame: { x: 100, y: 139, w: 100, h: 40 } }]
    for (const target of [{ element: 1 }, { x: 115, y: 105 }]) {
      await session.capture({ mode: 'som', app: 'Safari' })
      const attempt = session.click({ ...click, ...target })
      if (state === 'frontmost' || state === 'background') expect((await attempt).ok).toBe(true)
      else await expect(attempt).rejects.toThrow(/menu/i)
    }
    expect(inputs()).toHaveLength(state === 'frontmost' || state === 'background' ? 2 : 0)
    for (const { args } of inputs()) expect(args).toMatchObject({ ...backgroundWindow, delivery_mode: state === 'background' ? 'foreground' : 'background' })
  } finally { await host.dispose() }
})

test('a menu click cannot raise a window that lost focus during AX revalidation', async () => {
  const { host, session, driver, browser, editor, takeFocus, inputs } = backgroundFixture()
  try {
    takeFocus()
    driver.state.elements = [{ element_index: 7, element_token: 's00000001:7', role: 'AXMenuButton', label: 'Options', frame: { x: 100, y: 139, w: 100, h: 40 } }]
    await session.capture({ mode: 'ax', app: 'Safari' })
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      if (name === 'get_window_state') { browser.active = false; editor.active = true }
      return original(name, args)
    }
    await expect(session.click({ ...click, element: 1 })).rejects.toThrow(/menu/i)
    expect(inputs()).toEqual([])
  } finally { await host.dispose() }
})

test('a failed or contradictory active-app report never grants a background exemption', async () => {
  const { host, session, driver, userInput, inputs, editor } = backgroundFixture()
  try {
    editor.bundle_id = 'com.apple.Safari'
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    await expect(session.key({ key: 'command+l', captureAfter: false })).rejects.toThrow(/activity|target/i)
    editor.bundle_id = 'test.editor'
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => name === 'list_apps' ? ok({ success: false, apps: driver.apps }) : original(name, args)
    await expect(session.key({ key: 'command+l', captureAfter: false })).rejects.toThrow()
    expect(inputs()).toHaveLength(0)
  } finally { await host.dispose() }
})

test.each(['user_busy', 'target_focus_unconfirmed', 'background_unavailable'] as const)('a driver refusal code alone cannot acknowledge input or arm a new decision: %s', async code => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' })
    driver.actionResult = ok({ code })
    const result = await session.key({ key: 'command+f', captureAfter: true })
    expect(result).toMatchObject({ ok: false, outcome: 'unknown', message: expect.stringContaining(code) })
    expect(session.observed).toBe(false)
    expect(inputs().map(c => c.name)).toEqual(['hotkey'])
  } finally { await host.dispose() }
})

test('a structured refusal stops a two-axis scroll and cannot arm another input', async () => {
  const { host, session, driver, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' })
    driver.actionResult = ok({ effect: 'refused', code: 'background_unavailable' })
    expect(await session.scroll({ dx: 80, dy: 80, captureAfter: true })).toMatchObject({ ok: false, outcome: 'unknown' })
    expect(inputs()).toHaveLength(1)
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test('zero scroll cannot be acknowledged as sent or count towards scroll history', async () => {
  const { host, session, inputs } = backgroundFixture()
  try {
    await session.capture({ mode: 'ax', app: 'Safari' })
    await expect(session.scroll({ dx: 0, dy: 0, captureAfter: true })).rejects.toThrow(/nonzero/i)
    expect(inputs()).toEqual([])
    expect(session.observed).toBe(false)
  } finally { await host.dispose() }
})

test.each(['ax', 'som'] as const)('unchanged %s scrolls warn in tool output, then block dispatch even across manual recaptures', async mode => {
  const { host, session, driver, userInput, inputs } = backgroundFixture()
  const run = (args: JsonObject) => computerUse(args, { metadata: {} }, { session })
  const capture = { action: 'capture', app: 'Safari', mode }
  try {
    driver.actionResult = ok({ effect: 'unverifiable' })
    driver.state.elements = [{ role: 'AXStaticText', element_index: 12, label: 'a'.repeat(4100) + 'readable tail' }]
    expect(JSON.stringify(await run(capture))).toContain('text_offset=4096')
    userInput()
    const first = await run({ action: 'scroll', dy: -240, capture_after: true })
    expect(first).toMatchObject({ dispatch: 'acknowledged', outcome: 'unknown' })
    expect(JSON.stringify(first)).toContain('view unchanged')
    await run({ action: 'scroll', dy: -240 })
    expect(JSON.stringify(await run(capture))).toContain('Find')
    await run(capture)
    await expect(run({ action: 'scroll', dy: -160 })).rejects.toThrow(/no progress.*Find/)
    expect(session.observed).toBe(false)
    expect(inputs().map(c => c.args.direction)).toEqual(['up', 'up'])
    expect(JSON.stringify(await run({ ...capture, element: 1, text_offset: 4096 }))).toContain('readable tail')
    await run({ action: 'scroll', dy: 640, capture_after: true })
    expect(inputs().map(c => c.args.direction)).toEqual(['up', 'up', 'down'])
    await run({ action: 'key', key: 'command+f', capture_after: true })
    await run({ action: 'scroll', dy: -920 })
    expect(inputs().at(-1)?.args.direction).toBe('up')
  } finally { await host.dispose() }
})

test('a changing AX view permits forward reading and one backtrack; page keys cannot loop between two views', async () => {
  const { host, session, driver, inputs } = backgroundFixture()
  const page = (n: number) => { driver.state.elements = [{ element_index: 1, role: 'AXStaticText', label: `Page ${n}` }] }
  const scroll = (dy: number) => session.scroll({ dx: 0, dy, captureAfter: true })
  try {
    page(0)
    await session.capture({ mode: 'ax', app: 'Safari' })
    for (let n = 1; n <= 6; n++) { page(n); expect((await scroll(300)).capture?.warning).toBeUndefined() }
    page(5); expect((await scroll(-320)).capture?.warning).toBeUndefined()
    page(6); expect((await session.key({ key: 'PageDown', captureAfter: true })).capture?.warning).toContain('cycle')
    await expect(session.key({ key: 'PageUp', captureAfter: false })).rejects.toThrow('no progress')
    expect(inputs()).toHaveLength(8)
    await session.capture({ mode: 'ax', app: 'Safari' })
    page(7); expect((await scroll(120)).capture?.warning).toBeUndefined()
    expect(inputs()).toHaveLength(9)
  } finally { await host.dispose() }
})

test('private AX checks do not count as attempts, and scroll history never leaks to the next target', async () => {
  const { host, session, driver, inputs } = backgroundFixture()
  const capture = () => session.capture({ mode: 'ax', app: 'Safari' })
  const scroll = () => session.scroll({ element: 2, dx: 0, dy: 100, captureAfter: false })
  try {
    await capture()
    await scroll(); expect((await capture()).warning).toContain('unchanged')
    await scroll(); await capture()
    await expect(scroll()).rejects.toThrow('no progress')
    driver.windows = driver.windows.map(w => ({ ...w, window_id: 123 }))
    driver.state.window_id = 123
    expect((await capture()).warning).toBeUndefined()
    await scroll()
    expect(inputs().map(c => c.args.window_id)).toEqual([100, 100, 123])
  } finally { await host.dispose() }
})

test("the driver's own effect report decides success", async () => {
  for (const [effect, sent, outcome] of [['confirmed', true, 'verified'], ['unverifiable', true, 'unknown'], ['suspected_noop', false, 'unknown'], ['refused', false, 'unknown']] as const) {
    const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
    driver.actionResult = ok({ effect }); await session.capture({ mode: 'ax' })
    expect(await session.click({ ...click, element: 2 })).toMatchObject({ ok: sent, outcome })
    await host.dispose()
  }
})

test.each(['unverifiable', 'partial', 'suspected_noop'] as const)('a background text echo cannot override a driver result of %s', async effect => {
  const { host, session, userInput, driver, inputs } = backgroundFixture()
  try {
    const original = driver.callTool.bind(driver)
    driver.actionResult = ok({ effect })
    driver.callTool = (name, args) => {
      if (name === 'type_text') driver.state.elements = [
        { element_index: 0, role: 'AXWindow' },
        { element_index: 7, element_token: 's00000002:7', role: 'AXTextField', label: 'Search', value: 'hello!', frame: { x: 100, y: 139, w: 100, h: 40 } },
      ]
      return original(name, args)
    }
    await session.capture({ mode: 'ax', app: 'Safari' }); userInput()
    const result = await session.type({ element: 2, captureAfter: true, text: '!' })
    expect(result.capture?.elements?.[1]?.attributes?.value).toBe('hello!')
    expect(result).toMatchObject({ dispatch: 'acknowledged', outcome: 'unknown', ok: effect !== 'suspected_noop' })
    expect(inputs().map(c => c.name)).toEqual(['type_text'])
  } finally { await host.dispose() }
})

test('focus_app needs no earlier capture, and input after it needs a new one', async () => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  expect((await session.focusApp('Xerxes Agents')).ok).toBe(true); expect(driver.last()?.name).toBe('bring_to_front')
  await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow('capture again')
  await host.dispose()
})

test('only native HID event counts enter the decision stamp, not synthetic session events', () => {
  const hid = new Map<number, number>([[1, 1]]); let sessionCount = 0
  const stamp = () => inputActivityStamp((source, type) => source === 1 ? hid.get(type) ?? 0 : sessionCount)
  const before = stamp(); sessionCount++
  expect(stamp()).toBe(before)
  for (const type of [1, 5, 10, 12, 22]) {
    const previous = stamp(); hid.set(type, (hid.get(type) ?? 0) + 1)
    expect(stamp()).not.toBe(previous)
  }
  expect(() => inputActivityStamp(() => 0)).toThrow('unavailable')
})

test('keyboard input without a capture never looks up or types into the frontmost app', async () => {
  const { driver, session } = await fixture(), before = driver.calls.length
  await expect(session.type({ text: 'not sent', captureAfter: false })).rejects.toThrow('capture again')
  await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow('capture again')
  expect(driver.calls).toHaveLength(before)
})

test('typing, chords and keys request background delivery; set_value only accepts the AX target', async () => {
  const { driver, session } = await fixture()
  await session.capture({ mode: 'som' }); await session.type({ text: 'into field', element: 2, captureAfter: false }); expect(driver.last()).toEqual({ name: 'type_text', args: { ...backgroundWindow, element_token: 's00000001:7', text: 'into field' } })
  await session.capture({ mode: 'som' }); await session.setValue({ element: 2, value: '', captureAfter: false }); expect(driver.last()).toEqual({ name: 'set_value', args: { pid: 42, window_id: 100, element_token: 's00000001:7', value: '' } })
  await session.key({ key: 'command+shift+a', captureAfter: false }); expect(driver.last()).toEqual({ name: 'hotkey', args: { ...backgroundWindow, scope: 'window', keys: ['cmd', 'shift', 'a'] } })
  await session.key({ key: 'Enter', captureAfter: false }); expect(driver.last()).toEqual({ name: 'press_key', args: { ...backgroundWindow, scope: 'window', key: 'return' } })
  const n = driver.calls.length; expect((await session.key({ key: 'command+shfit+a', captureAfter: false })).ok).toBe(false); expect(driver.calls.length).toBe(n)
})

test('driver isError and stale-token errors stay ok:false; capture_after is fresh and only after success', async () => {
  const { driver, session } = await fixture(); await session.capture({ mode: 'som' }); driver.actionResult = failed('stale element token')
  const refused = await session.click({ ...click, element: 2, captureAfter: true })
  expect(refused.ok).toBe(false); expect(refused.message).toContain('stale element token'); expect(refused.message).toContain('capture again'); expect(driver.snapshots).toBe(1)
  driver.actionResult = ok({ effect: 'unverifiable' }); const action = await session.click({ ...click, x: 10, y: 20, captureAfter: true })
  expect(action.ok).toBe(true); expect(action.capture?.elements).toHaveLength(2); expect(driver.snapshots).toBe(2)
  expect(driver.last()).toMatchObject({ name: 'get_window_state', args: { pid: 42, window_id: 100 } })
})

test.each(['mismatched type', 'oversized'] as const)('invalid capture_after (%s) cannot erase a delivered click or arm the next input', async variant => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  try {
    await session.capture({ mode: 'som' })
    const data = variant === 'oversized' ? PNG + 'A'.repeat(32 * 1024 * 1024) : PNG
    driver.captureError = { structuredContent: driver.state, content: [{ type: 'image', data, mimeType: variant === 'oversized' ? 'image/png' : 'image/jpeg' }] }
    const result = await session.click({ ...click, x: 10, y: 20, captureAfter: true })
    expect(result).toMatchObject({ ok: true, dispatch: 'acknowledged', outcome: 'unknown', message: expect.stringMatching(/capture_after failed/) })
    expect(result.capture).toBeUndefined(); expect(session.observed).toBe(false)
    await expect(session.click({ ...click, x: 10, y: 20 })).rejects.toThrow('capture again')
    expect(driver.calls.filter(c => c.name === 'click')).toHaveLength(1)
  } finally { await host.dispose() }
})

test('JPEG media type is preserved and failed captures clear the previous snapshot', async () => {
  const { driver, session } = await fixture(); driver.jpeg = true
  expect((await session.capture({ mode: 'som' })).mediaType).toBe('image/jpeg')
  driver.captureError = failed('window_id_not_found'); await expect(session.capture({ mode: 'som' })).rejects.toThrow('window_id_not_found')
  await expect(session.click({ ...click, element: 2 })).rejects.toThrow('capture again')
})

test('desktop captures are inspection-only even without a host activity guard', async () => {
  const { driver, session } = await fixture(); driver.windows = []
  const cap = await session.capture({ mode: 'som' }); expect(driver.last()?.name).toBe('get_desktop_state'); expect(cap.warning).toContain('native pixels')
  const before = driver.calls.length
  await expect(session.click({ ...click, x: 10, y: 20 })).rejects.toThrow('No window-bound capture')
  await expect(session.mouseMove({ x: 10, y: 20, captureAfter: false })).rejects.toThrow('No window-bound capture')
  await expect(session.drag({ startX: 10, startY: 20, endX: 50, endY: 90, captureAfter: false })).rejects.toThrow('No window-bound capture')
  await expect(session.scroll({ dx: 0, dy: 80, x: 10, y: 20, captureAfter: false })).rejects.toThrow('No window-bound capture')
  await expect(session.type({ text: 'not sent', captureAfter: false })).rejects.toThrow('No window-bound capture')
  await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow('No window-bound capture')
  expect(driver.calls).toHaveLength(before)
  await expect(session.capture({ mode: 'som', app: 'Xerxes Agents' })).rejects.toThrow('no usable window'); expect(driver.calls.some(c => c.name === 'launch_app')).toBe(false)
})

test('focus_app explicitly brings a running app forward and clears handles; capture never launches', async () => {
  const { driver, session } = await fixture(); await session.capture({ mode: 'som' }); await session.focusApp('Xerxes Agents')
  expect(driver.last()).toEqual({ name: 'bring_to_front', args: { pid: 42, window_id: 100 } }); await expect(session.click({ ...click, element: 2 })).rejects.toThrow('capture again')
  await expect(session.capture({ mode: 'som', app: 'Not running' })).rejects.toThrow('no usable window'); expect(driver.calls.some(c => c.name === 'launch_app')).toBe(false)
  driver.actionResult = failed('launch refused'); const res = await session.focusApp('Not running')
  expect(driver.last()).toEqual({ name: 'launch_app', args: { name: 'Not running' } }); expect(res.ok).toBe(false)
})

test.each(['running', 'cold', 'never ready', 'replacement', 'cancelled'] as const)('focus_app recovers a missing window with one launch and bounded discovery: %s', async variant => {
  const { host, session, driver, browser, inputs } = backgroundFixture()
  try {
    const windows = driver.windows, abort = new AbortController(), original = driver.callTool.bind(driver)
    if (variant === 'cold') driver.apps = driver.apps.filter(a => a.pid !== browser.pid)
    driver.windows = []
    await expect(session.capture({ mode: 'ax', app: 'Safari.app' })).rejects.toThrow(/focus_app/)
    expect(inputs()).toEqual([])
    let launched = false, checks = 0
    driver.callTool = (name, args) => {
      if (launched && name === 'list_apps') {
        checks++
        if (variant === 'cancelled') abort.abort()
        if (variant === 'replacement') driver.apps = [{ ...browser, pid: 87, bundle_id: 'other.app' }]
        if (checks === 2) {
          if (variant === 'cold') driver.apps.push(browser)
          if (variant !== 'never ready') driver.windows = windows
        }
      }
      const result = original(name, args)
      if (name !== 'launch_app') return result
      launched = true
      return ok({ pid: 42, bundle_id: 'com.apple.Safari', name: 'Safari', windows: [] })
    }
    const attempt = session.focusApp(variant === 'cold' ? 'Safari.app' : 'com.apple.Safari', abort.signal)
    if (variant === 'cancelled') await expect(attempt).rejects.toThrow(/abort|cancel/i)
    else if (variant === 'never ready' || variant === 'replacement') {
      expect(await attempt).toMatchObject({ ok: false, message: expect.stringMatching(/no .*window|identity|running/i) })
    } else {
      expect((await attempt).ok).toBe(true)
      expect(inputs().at(-1)).toEqual({ name: 'bring_to_front', args: { pid: 42, window_id: 100 } })
      expect((await session.capture({ mode: 'ax', app: 'Safari.app' })).app).toBe('Safari')
    }
    expect(checks).toBeLessThanOrEqual(8)
    expect(inputs().filter(c => c.name === 'launch_app')).toEqual([{ name: 'launch_app', args: variant === 'cold' ? { name: 'Safari' } : { bundle_id: 'com.apple.Safari' } }])
    if (variant !== 'cold' && variant !== 'running') {
      expect(inputs().map(c => c.name)).toEqual(['launch_app'])
      expect(session.observed).toBe(false)
    }
  } finally { await host.dispose() }
})

test('focus_app plus a fresh named capture allows one real foreground input after an uncertain result', async () => {
  const { host, session, driver, inputs, takeFocus } = backgroundFixture()
  try {
    driver.actionResult = ok({ effect: 'unverifiable' })
    await session.capture({ mode: 'ax', app: 'Safari' })
    expect(await session.key({ key: 'command+f', captureAfter: false })).toMatchObject({ outcome: 'unknown' })
    expect(inputs()).toHaveLength(1)
    driver.actionResult = ok({ effect: 'confirmed' })
    await session.focusApp('Safari.app')
    await expect(session.key({ key: 'command+f', captureAfter: false })).rejects.toThrow(/capture again/)
    takeFocus()
    await session.capture({ mode: 'ax', app: 'Safari' })
    await session.key({ key: 'command+f', captureAfter: true })
    await session.type({ text: 'query', captureAfter: false })
    expect(inputs().map(c => [c.name, c.args.window_id, c.args.delivery_mode])).toEqual([
      ['hotkey', 100, 'background'], ['bring_to_front', 100, undefined], ['hotkey', 100, 'foreground'], ['type_text', 100, 'background'],
    ])
  } finally { await host.dispose() }
})

test.each(['partial', 'different window', 'lost focus'] as const)('focus_app cannot hand foreground authority to a %s result', async variant => {
  const { host, session, driver, inputs, takeFocus } = backgroundFixture()
  try {
    driver.actionResult = ok({ effect: variant === 'partial' ? 'partial' : 'confirmed' })
    expect((await session.focusApp('Safari')).ok).toBe(variant !== 'partial')
    if (variant !== 'lost focus') takeFocus()
    if (variant === 'different window') {
      driver.windows = driver.windows.map(w => ({ ...w, window_id: 500 })); driver.state.window_id = 500
    }
    await session.capture({ mode: 'ax', app: 'Safari' })
    await session.key({ key: 'Tab', captureAfter: false })
    expect(inputs().map(c => c.args.delivery_mode)).toEqual([undefined, 'background'])
  } finally { await host.dispose() }
})

test('cursor reads preserve logical-point metadata; mouse_move uses an exact screenshot target; wait is abortable', async () => {
  const { driver, session } = await fixture(); expect((await session.cursorPosition()).meta).toEqual({ x: 14, y: 25 })
  await session.capture({ mode: 'som' }); await session.mouseMove({ x: 400, y: 200, captureAfter: false })
  expect(driver.last()).toEqual({ name: 'move_cursor', args: { target: { kind: 'window', pid: 42, window_id: 100 }, scope: 'window', x: 400, y: 200 } })
  const ac = new AbortController(), w = session.wait(10_000, ac.signal); await Bun.sleep(1); ac.abort()
  await expect(w).rejects.toThrow('cancelled'); expect(driver.calls.some(c => c.name === 'wait')).toBe(false)
})

test('missing/unknown permissions fail with an actionable unavailable error, never silently falling back', async () => {
  for (const permissions of [ok({ accessibility: false, screen_recording: true }), ok({ accessibility: true, screen_recording: false }), ok({}), failed('permission denied')]) {
    const driver = new FakeDriver(); driver.permissions = permissions; const session = new ComputerUseSession({ port: new CuaBackend(driver) })
    await expect(session.capture({ mode: 'som' })).rejects.toBeInstanceOf(ComputerUseUnavailableError)
    await expect(session.capture({ mode: 'som' })).rejects.toThrow(permissions.isError || permissions.structuredContent?.accessibility === undefined ? 'Could not verify' : 'xerxes install --cua-driver')
    expect(driver.calls.every(c => c.name === 'check_permissions')).toBe(true); expect(driver.stops).toBe(2)
  }
})

test.each(['auto', 'cua', 'macos', undefined] as const)('CuaDriver is the only backend, even with an old saved choice: %s', async backend => {
  const { host, driver, paths } = fakeHost(), opts = host.toolOptions(backend === undefined ? {} : { computer_use_backend: backend }, {})
  expect(opts).toBeDefined(); expect(driver.starts).toBe(0)
  expect((await opts!.session!.capture({ mode: 'som' })).backend).toBe('cua')
  expect(driver.starts).toBe(1); expect(paths).toEqual([DEFAULT_CUA_DRIVER]); await host.dispose(); expect(driver.stops).toBe(1)
})

test('a missing driver keeps the tool visible and reports why, never another backend', async () => {
  const { host, driver } = fakeHost(); driver.available = false
  await expect(host.toolOptions({}, {})!.session!.capture({ mode: 'som' })).rejects.toThrow('CuaDriver is unavailable'); await host.dispose()
  let attempts = 0
  const failing = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => '1', ensureDriver: async () => { attempts++; throw new Error('download blocked') } })
  const session = failing.toolOptions({}, {})!.session!
  for (let i = 0; i < 2; i++) await expect(session.capture({ mode: 'som' })).rejects.toThrow('Screen control is not ready. download blocked')
  expect(attempts).toBe(2); await failing.dispose()
})

test('cancelling a call stops waiting for the install without waiting it out', async () => {
  const host = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => '1', ensureDriver: () => new Promise(() => {}) })
  const ac = new AbortController(), pending = host.toolOptions({}, {})!.session!.capture({ mode: 'som' }, ac.signal)
  await Bun.sleep(1); ac.abort()
  await expect(pending).rejects.toThrow(/cancelled/i); await host.dispose()
})

test('the managed driver is not started while a permission is off, so its own window never opens', async () => {
  const asked: string[] = []
  const host = new MacOSComputerUseHost({
    platform: 'darwin', inputActivity: () => '1', ensureDriver: async () => {},
    readGrants: async () => ({ accessibility: true, screen: false }), requestSetup: async path => { asked.push(path) },
  })
  await expect(host.toolOptions({}, {})!.session!.capture({ mode: 'som' })).rejects.toThrow('setup window is open')
  expect(asked).toHaveLength(1); await host.dispose()
})

test('an unreadable preflight never starts MCP, even for an installed driver; the next call probes again', async () => {
  let probes = 0, opened = 0
  const host = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => '1', ensureDriver: async () => {},
    fileExists: () => { throw new Error('an unknown probe was cached as ready') },
    readGrants: async () => { probes++; return 'unknown' }, requestSetup: async () => { opened++ },
  })
  const session = host.toolOptions({}, {})!.session!
  try {
    for (let i = 0; i < 2; i++) await expect(session.isAvailable()).rejects.toThrow(/could not (read|verify)/i)
    expect(probes).toBe(2); expect(opened).toBe(0)
  } finally { await host.dispose() }
})

test('missing permissions open the setup and tell the agent to wait for the user', async () => {
  const driver = new FakeDriver(); let opened = 0
  driver.permissions = ok({ accessibility: true, screen_recording: false })
  const session = new ComputerUseSession({ port: new CuaBackend(driver, { requestPermissions: () => { opened++ } }) })
  await expect(session.capture({ mode: 'som' })).rejects.toThrow('setup window is open'); expect(opened).toBe(1)
  driver.permissions = ok({ accessibility: true, screen_recording: true })
  expect((await session.capture({ mode: 'som' })).backend).toBe('cua'); expect(opened).toBe(1)
})

test('MCP transport and incomplete permission replies do not direct users to change macOS settings', async () => {
  for (const reply of [failed('Not connected to MCP server'), ok({ screen_recording: true })]) {
    const driver = new FakeDriver(); driver.permissions = reply
    let guides = 0
    const session = new ComputerUseSession({ port: new CuaBackend(driver, { requestPermissions: () => { guides++ } }) })
    await expect(session.start()).rejects.toThrow(/could not (read|verify)/i)
    expect(guides).toBe(0)
  }
})

test('screen control is on by default on macOS only, with opt-out and force-enable paths', () => {
  expect(new MacOSComputerUseHost({ platform: 'linux' }).toolOptions({}, {})).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({}, {}, () => true)).toBeDefined()
  expect(createMacOSComputerUseToolOptions({}, {}, () => false)).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({ computer_use_enabled: true }, {}, () => false)).toBeDefined()
  expect(createMacOSComputerUseToolOptions({}, { XERXES_COMPUTER_USE: '1' }, () => false)).toBeDefined()
  expect(createMacOSComputerUseToolOptions({ computer_use_enabled: false }, {}, () => true)).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({}, { XERXES_COMPUTER_USE: 'off' }, () => true)).toBeUndefined()
})

test('opt-out wins; configured path uses env precedence; one runtime transport survives rebuilds and callers have separate snapshots', async () => {
  const { host, driver, paths } = fakeHost()
  expect(host.toolOptions({ computer_use_enabled: false, computer_use_max_edge: 'invalid' }, {})).toBeUndefined()
  expect(host.toolOptions({ computer_use_enabled: true }, { XERXES_COMPUTER_USE: 'off' })).toBeUndefined(); expect(paths).toEqual([])
  const settings = { computer_use_backend: 'auto', computer_use_cua_driver: '/settings/driver' }, env = { XERXES_CUA_DRIVER: '/env/driver' }
  const a = host.toolOptions(settings, env), b = host.toolOptions(settings, env)
  expect(a?.session).toBe(b?.session); expect(paths).toEqual(['/env/driver'])
  const first = await a?.resolveSession?.({ sessionId: 'one', metadata: {} }), second = await a?.resolveSession?.({ sessionId: 'two', metadata: {} })
  await first?.capture({ mode: 'som' }); await expect(second?.click({ ...click, element: 1 })).rejects.toThrow('capture again')
  expect(driver.calls.some(c => c.name === 'click')).toBe(false); await host.dispose(); expect(driver.stops).toBe(1)
})

test('window resolution avoids unnamed helper windows even when the app is on another Space', async () => {
  const { driver, session } = await fixture()
  driver.windows = [{ pid: 42, window_id: 99, is_on_screen: false, z_index: 1, title: '', bounds: { width: 500, height: 500 } }, { pid: 42, window_id: 100, is_on_screen: false, z_index: 19, title: 'Workspace', bounds: { width: 1800, height: 1130 } }]
  await session.capture({ mode: 'som', app: 'Xerxes Agents' }); expect(driver.last()?.args.window_id).toBe(100)
})

test('unprovable driver pixel frames never permit pixel input, but remain honest AX captures', async () => {
  const { driver, session } = await fixture(); driver.state.screenshot_frame_valid = false; driver.state.degraded_reason = 'px_frame_mismatch'
  const cap = await session.capture({ mode: 'som' }); expect(cap.pngB64).toBeUndefined(); expect(cap.warning).toContain('px_frame_mismatch')
  driver.state.screenshot_error = { code: 'px_capture_unavailable', reason: 'window 100 capture failed: off-screen' }
  const off = await session.capture({ mode: 'som' }); for (const s of ['px_capture_unavailable', 'off-screen', 'focus_app']) expect(off.warning).toContain(s)
  await expect(session.click({ ...click, x: 10, y: 20 })).rejects.toThrow('no pixel frame'); expect(driver.calls.some(c => c.name === 'click')).toBe(false)
  await session.click({ ...click, element: 2 }); expect(driver.last()?.args.element_token).toBe('s00000001:7')
})

test('invalid CuaDriver path fails explicitly, except opt-out still wins', () => {
  const { host } = fakeHost()
  expect(() => host.toolOptions({ computer_use_cua_driver: 'relative/path' }, {})).toThrow('absolute')
  expect(host.toolOptions({ computer_use_enabled: false, computer_use_cua_driver: 'relative/path' }, {})).toBeUndefined()
})

test('stdio MCP adapter connects lazily once, forwards structured content, and closes once on dispose', async () => {
  const client = new FakeClient(), port = new MCPClientCuaDriverPort(client)
  expect(client.connects).toBe(0); await Promise.all([port.start(), port.start()]); expect(client.connects).toBe(1)
  expect((await port.callTool('get_window_state', {})).structuredContent?.elements).toHaveLength(1); expect(client.signals).toHaveLength(1)
  await port.stop(); await port.stop(); expect(client.disconnects).toBe(1); await expect(port.callTool('click', {})).rejects.toThrow('closed')
})

test('when the idle MCP child exits, the next read reconnects before dispatch, without a failed first call', async () => {
  class IdleClient extends FakeClient {
    connected = false
    override async connect() { await super.connect(); this.connected = true }
    override async callTool(name: string, args: JsonObject, options?: MCPToolCallOptions) {
      if (!this.connected) throw new Error('Not connected to MCP server xerxes-cua-driver')
      return super.callTool(name, args, options)
    }
  }
  const client = new IdleClient(), port = new MCPClientCuaDriverPort(client)
  await port.callTool('list_apps', {}); client.connected = false
  await Promise.all([port.callTool('list_apps', {}), port.callTool('list_windows', {})])
  expect(client.connects).toBe(2); expect(client.signals).toHaveLength(3)
  await port.stop()
})

test('revocation while rechecking permissions prevents starting a fresh driver process', async () => {
  const client = Object.assign(new FakeClient(), { connected: true })
  let live = true, probes = 0
  const port = new MCPClientCuaDriverPort(client, {
    isProvisioned: async () => { if (++probes === 2) live = false; return true },
  })
  try {
    await port.callTool('list_apps', {})
    client.connected = false
    await expect(port.callTool('list_apps', {}, undefined, () => { if (!live) throw new ComputerUseUnavailableError('consent revoked') })).rejects.toThrow('consent revoked')
    expect(probes).toBe(2); expect(client.connects).toBe(1); expect(client.signals).toHaveLength(1)
  } finally { await port.stop() }
})

test('a disconnected driver cannot accept input and must clear its permission preflight before reconnecting', async () => {
  const client = Object.assign(new FakeClient(), { connected: true })
  let allowed = true
  const port = new MCPClientCuaDriverPort(client, {
    onReset: () => { allowed = false }, isProvisioned: () => allowed,
  })
  await port.callTool('list_apps', {})
  client.connected = false
  await expect(port.callTool('press_key', { key: 'return' })).rejects.toThrow('no input sent')
  await expect(port.callTool('list_windows', {})).rejects.toThrow('missing')
  expect(client.connects).toBe(1); expect(client.signals).toHaveLength(1)
  await port.stop()
})

test.each(['connect', 'call'] as const)('stdio adapter bounds %s timeout, drops the transport without retrying, and the next call reconnects', async phase => {
  const client = new FakeClient(); client.hangConnect = phase === 'connect'; client.hangCall = phase === 'call'
  const port = new MCPClientCuaDriverPort(client, { timeoutMs: 10 })
  await expect(port.callTool('click', {})).rejects.toThrow('timed out after 10ms')
  expect([client.connects, client.disconnects, client.signals.every(s => s.aborted)]).toEqual([1, 1, true])
  client.hangConnect = false; client.hangCall = false; const before = client.signals.length
  expect((await port.callTool('get_window_state', {})).structuredContent?.elements).toHaveLength(1)
  expect([client.connects, client.signals.length]).toEqual([2, before + 1])
})

test('a transport failure (e.g. an oversized reply) does not dispose the port; only stop() does', async () => {
  const client = new FakeClient(); let fail = true; const orig = client.callTool.bind(client)
  client.callTool = (n, a, o) => fail ? Promise.reject(new Error('MCP server xerxes-cua-driver exceeded the 1048576 character stdout buffer without a complete line')) : orig(n, a, o)
  const port = new MCPClientCuaDriverPort(client)
  await expect(port.callTool('get_window_state', {})).rejects.toThrow('stdout buffer'); expect(client.disconnects).toBe(1)
  fail = false; expect((await port.callTool('get_window_state', {})).isError).not.toBe(true); expect(client.connects).toBe(2)
  await port.stop(); await expect(port.callTool('get_window_state', {})).rejects.toThrow('closed')
})

test("a second caller can abort while waiting on another caller's shared handshake", async () => {
  const client = new FakeClient(); client.hangConnect = true; const port = new MCPClientCuaDriverPort(client), ac = new AbortController()
  const outcomes = Promise.allSettled([port.start(), port.start(ac.signal)]); await Bun.sleep(1); ac.abort()
  const results = await outcomes
  expect(results[1]).toMatchObject({ status: 'rejected', reason: expect.objectContaining({ message: expect.stringContaining('cancelled') }) })
  expect([results[0].status, client.connects, client.disconnects]).toEqual(['rejected', 1, 1])
})

test('stdio adapter disposal rejects an in-flight call promptly, even if the client never settles it', async () => {
  const client = new FakeClient(); client.hangCall = true; const port = new MCPClientCuaDriverPort(client)
  const pending = port.callTool('click', {}); await Bun.sleep(1); await port.stop()
  await expect(pending).rejects.toThrow('closed'); expect([client.signals[0]?.aborted, client.disconnects]).toEqual([true, 1])
})

test('stdio adapter revives an ended CuaDriver session and repeats the rejected call once', async () => {
  const client = new EndingClient(), res = await new MCPClientCuaDriverPort(client).callTool('list_apps', {})
  expect(res.isError).not.toBe(true); expect(client.calls.map(c => c.name)).toEqual(['list_apps', 'start_session', 'list_apps'])
  expect(client.calls[1]?.args).toEqual({ session: 'mcp-1-2' }); expect(client.disconnects).toBe(0)
})

test.each([0, 1, 2])('consent is rechecked after connection, before revival and before the repeated read: %i completed calls', async allowed => {
  const client = new EndingClient(), port = new MCPClientCuaDriverPort(client)
  const check = () => { if (client.connects && client.calls.length >= allowed) throw new ComputerUseUnavailableError('consent revoked') }
  await expect(port.callTool('list_apps', {}, undefined, check)).rejects.toThrow('consent revoked')
  expect(client.connects).toBe(1)
  expect(client.calls.map(c => c.name)).toEqual(['list_apps', 'start_session'].slice(0, allowed))
  await port.stop()
})

test('a failed revival returns the original rejection without repeating the call', async () => {
  const client = new EndingClient(); client.reviveFails = true
  expect((await new MCPClientCuaDriverPort(client).callTool('click', {})).isError).toBe(true); expect(client.calls.map(c => c.name)).toEqual(['click', 'start_session'])
})

test('other driver errors are never retried', async () => {
  const client = new EndingClient(); client.ended = false
  client.callTool = (name, args) => { client.calls.push({ name, args }); return Promise.resolve(failed('element token is stale')) }
  expect((await new MCPClientCuaDriverPort(client).callTool('click', {})).isError).toBe(true); expect(client.calls).toHaveLength(1)
})

test('reviving the transport never replays input', async () => {
  const client = new EndingClient()
  expect((await new MCPClientCuaDriverPort(client).callTool('click', {})).isError).toBe(true)
  expect(client.calls.filter(c => c.name === 'click')).toHaveLength(1)
})

test('native host consumes the decision on takeover, including pending keyboard input', async () => {
  const { host, driver, takeover } = fakeHost(), session = host.toolOptions({}, {})!.session!
  await session.capture({ mode: 'ax' }); takeover()
  await expect(session.key({ key: 'Enter', captureAfter: false })).rejects.toThrow(/activity/)
  await expect(session.type({ text: 'not sent', captureAfter: false })).rejects.toThrow(/capture again/)
  expect(driver.calls.some(c => ['press_key', 'type_text'].includes(c.name))).toBe(false)
  await host.dispose()
})

test('native AX-only revalidation detects moved elements without pixels', async () => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  await session.capture({ mode: 'ax' })
  driver.state.elements = [{ element_index: 0, role: 'AXWindow' }, { element_index: 7, role: 'AXTextField', label: 'Search', value: 'hello', frame: { x: 101, y: 139, w: 100, h: 40 } }]
  await expect(session.click({ ...click, element: 2 })).rejects.toThrow(/changed/)
  expect(driver.calls.some(c => c.name === 'click' || c.args.include_screenshot === true)).toBe(false)
  await host.dispose()
})

test('AX post-check does not disclose state or fetch pixels without capture_after', async () => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  await session.capture({ mode: 'ax' })
  const result = await session.click({ ...click, element: 2 })
  expect(result).toMatchObject({ dispatch: 'acknowledged', outcome: 'unknown', ok: true })
  expect(result.capture).toBeUndefined()
  expect(driver.last()).toMatchObject({ name: 'get_window_state', args: { include_screenshot: false } })
  await expect(session.click({ ...click, element: 2 })).rejects.toThrow(/capture again/)
  await host.dispose()
})

test('only an exact changed text value with reported window identity verifies', async () => {
  for (const variant of ['same', 'wrong-window', 'missing-window', 'wrong-value', 'changed'] as const) {
    const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
    const row = { element_index: 0, element_token: 'ax:0', role: 'AXTextArea', label: 'Doc', frame: { x: 10, y: 80, w: 300, h: 200 } }
    driver.state = { ...driver.state, pid: 42, window_id: 100, elements: [{ ...row, value: 'start' }] }
    await session.capture({ mode: 'ax' })
    const original = driver.callTool.bind(driver)
    driver.callTool = (name, args) => {
      if (name === 'type_text') {
        if (variant === 'wrong-window') driver.state.window_id = 101
        if (variant === 'missing-window') delete driver.state.window_id
        driver.state.elements = [{ ...row, value: variant === 'same' ? 'start' : variant === 'wrong-value' ? 'other' : 'start!' }]
      }
      return original(name, args)
    }
    const result = await session.type({ element: 1, captureAfter: true, text: '!' })
    expect(result).toMatchObject({ dispatch: 'acknowledged', outcome: variant === 'changed' ? 'verified' : 'unknown', ok: true })
    expect(driver.calls.filter(c => c.name === 'type_text')).toHaveLength(1)
    expect(driver.calls.some(c => c.args.include_screenshot === true)).toBe(false)
    await host.dispose()
  }
})

test('the production input guard refuses a desktop-only image without a window to revalidate', async () => {
  const { host, driver } = fakeHost(), session = host.toolOptions({}, {})!.session!
  try {
    driver.windows = []
    expect((await session.capture({ mode: 'vision' })).pngB64).toBeTruthy()
    await expect(session.click({ ...click, x: 10, y: 20 })).rejects.toThrow('No window-bound capture')
    expect(driver.calls.some(c => c.name === 'click')).toBe(false)
  } finally { await host.dispose() }
})

test('an AX-only capture never falls back to desktop pixels', async () => {
  const { driver, session } = await fixture(); driver.windows = []
  await expect(session.capture({ mode: 'ax' })).rejects.toThrow('AX-only')
  expect(driver.calls.some(c => c.name === 'get_desktop_state')).toBe(false)
})

test('stdio adapter propagates cancellation to MCP, closes, and never retries input', async () => {
  const client = new FakeClient(); client.hangCall = true; const port = new MCPClientCuaDriverPort(client), ac = new AbortController()
  const pending = port.callTool('click', {}, ac.signal); await Bun.sleep(1); ac.abort()
  await expect(pending).rejects.toThrow('cancelled'); expect([client.signals[0]?.aborted, client.disconnects]).toEqual([true, 1])
})
