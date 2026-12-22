// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ComputerUseUnavailableError } from '../src/tools/computerUse/backend.js'
import { MacOSComputerUseHost } from '../src/tools/computerUse/host.js'
import { inputActivityStamp } from '../src/tools/computerUse/inputSafety.js'
import { MacOSComputerUsePort, createMacOSComputerUseToolOptions, type MacOSCommandRunner, type MacOSComputerUsePortOptions } from '../src/tools/computerUse/macosPort.js'
import { JXA_CURSOR_POSITION, JXA_FOCUS_APP, JXA_LIST_APPS, JXA_SCREEN_INFO } from '../src/tools/computerUse/macosScripts.js'
import { formatCaptureResult } from '../src/tools/computerUse/tool.js'

const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47])
const PNG_B64 = 'iVBORw=='

function fakeRunner(ov: { readonly failCode?: number; readonly stdout?: string; readonly stderr?: string } = {}): { readonly calls: string[][]; readonly runner: MacOSCommandRunner } {
  const calls: string[][] = []
  const runner: MacOSCommandRunner = async argv => {
    calls.push([...argv])
    const exe = argv[0] ?? ''; const script = argv[4] ?? ''
    if (ov.failCode !== undefined) return { code: ov.failCode, stderr: ov.stderr ?? 'boom', stdout: '' }
    if (exe.endsWith('osascript') && script.includes('NSScreen')) return { code: 0, stderr: '', stdout: '1800,1169,2\n' }
    if (exe.endsWith('sips') && argv.includes('-g')) return { code: 0, stderr: '', stdout: '/tmp/xerxes-cua-test.png\n  pixelWidth: 3600\n  pixelHeight: 2338\n' }
    if (script.includes('activateWithOptions')) return { code: 0, stderr: '', stdout: ov.stdout ?? 'ok' }
    if (script.includes('runningApplications')) return { code: 0, stderr: '', stdout: ov.stdout ?? 'Finder, Safari, Terminal' }
    if (script.includes('CGEventGetLocation')) return { code: 0, stderr: '', stdout: ov.stdout ?? '1045.5,303.25\n' }
    return { code: 0, stderr: '', stdout: ov.stdout ?? '' }
  }
  return { calls, runner }
}

const makePort = (fake: ReturnType<typeof fakeRunner>, extra: MacOSComputerUsePortOptions = {}) => new MacOSComputerUsePort({
  fileExists: () => true, platform: 'darwin', readFile: async () => PNG_BYTES, removeFile: async () => undefined,
  runner: fake.runner, tmpDir: '/tmp', uniqueId: () => 'test', ...extra,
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

test('the fallback host checks native activity and window identity, with no extra screenshot', async () => {
  const fake = fakeRunner(); let window = 3, activity = 1
  const port = makePort(fake, { readFile: async () => new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
    runner: argv => argv[4]?.includes('CGWindowListCopyWindowInfo') ? Promise.resolve({ code: 0, stdout: `window=${window}`, stderr: '' }) : fake.runner(argv) })
  const host = new MacOSComputerUseHost({ platform: 'darwin', hostAvailable: () => true, fileExists: () => true,
    createMacOSPort: () => port, inputActivity: () => String(activity) })
  const session = host.toolOptions({ computer_use_backend: 'macos' }, {})!.session!
  const key = () => session.key({ key: 'Enter', captureAfter: false })
  await session.capture({ mode: 'vision' }); activity++
  await expect(key()).rejects.toThrow('activity')
  await session.capture({ mode: 'vision' }); window++
  await expect(key()).rejects.toThrow('Window changed')
  await session.capture({ mode: 'vision' })
  expect(await key()).toMatchObject({ dispatch: 'acknowledged', outcome: 'unknown', ok: false })
  expect(fake.calls.filter(c => c[0]?.endsWith('screencapture'))).toHaveLength(3)
  expect(fake.calls.filter(c => c[4]?.includes('CGEventPost'))).toHaveLength(1)
  await host.dispose()
})

test('output-producing JXA scripts use explicit return (bare expressions print nothing)', () => {
  for (const script of [JXA_CURSOR_POSITION, JXA_SCREEN_INFO, JXA_LIST_APPS, JXA_FOCUS_APP]) expect(script).toContain('return')
  expect(JXA_LIST_APPS).toContain('Number(app.activationPolicy)')
})

test('macOS port reports availability only on darwin with all system tools present', () => {
  const fake = fakeRunner()
  expect(makePort(fake).isAvailable()).toBe(true)
  expect(makePort(fake, { platform: 'linux' }).isAvailable()).toBe(false)
  expect(makePort(fake, { fileExists: p => !p.includes('sips') }).isAvailable()).toBe(false)
})

test('capture downscales to logical points capped at the max edge, re-encodes as JPEG, and cleans up', async () => {
  const fake = fakeRunner(); const removed: string[] = []
  const cap = await makePort(fake, { removeFile: async p => { removed.push(p) } }).capture({ mode: 'vision' })
  expect(cap).toMatchObject({ mode: 'vision', width: 1568, height: 1018, mediaType: 'image/jpeg', pngB64: PNG_B64, pngBytesLength: PNG_BYTES.length, elements: [] })
  expect(cap.warning).toBeUndefined()
  const [shot, dims, , convert] = fake.calls
  expect(shot?.[0]).toBe('/usr/sbin/screencapture'); expect(shot).toContain('/tmp/xerxes-cua-test.png'); expect(dims?.[0]).toBe('/usr/bin/sips')
  expect(convert).toEqual(['/usr/bin/sips', '-s', 'format', 'jpeg', '-s', 'formatOptions', '70', '-z', '1018', '1568', '/tmp/xerxes-cua-test.png', '--out', '/tmp/xerxes-cua-test.jpg'])
  expect(removed).toEqual(['/tmp/xerxes-cua-test.png', '/tmp/xerxes-cua-test.jpg'])
})

test('fallback refuses to silently substitute desktop pixels for one app', async () => {
  const fake = fakeRunner()
  await expect(makePort(fake).capture({ app: 'Notes', mode: 'som' })).rejects.toThrow('cannot isolate')
  expect(fake.calls).toEqual([])
})

test('capture mode ax without an app says what to pass instead of returning an empty 0x0 result', async () => {
  const fake = fakeRunner()
  await expect(makePort(fake).capture({ mode: 'ax' })).rejects.toThrow('needs app')
  expect(fake.calls).toEqual([])
})

test('a screenshot result does not claim that it looked for elements', async () => {
  const result = formatCaptureResult(await makePort(fakeRunner()).capture({ mode: 'som' }))
  expect(JSON.stringify(result)).toContain('Screenshot only')
  expect(JSON.stringify(result)).not.toContain('No interactable elements')
})

test('clicks map captured-image pixels back to logical points with button and count', async () => {
  const fake = fakeRunner(); const port = makePort(fake); await port.capture({ mode: 'vision' })
  expect((await port.click({ button: 'left', captureAfter: false, clickCount: 1, x: 784, y: 509 })).ok).toBe(true)
  expect(fake.calls.at(-1)?.slice(0, 4)).toEqual(['/usr/bin/osascript', '-l', 'JavaScript', '-e'])
  expect(fake.calls.at(-1)?.slice(5)).toEqual(['900', '584', 'left', '1'])
  await port.doubleClick({ captureAfter: false, x: 10, y: 20 }); expect(fake.calls.at(-1)?.[8]).toBe('2')
  await port.tripleClick({ captureAfter: false, x: 10, y: 20 }); expect(fake.calls.at(-1)?.[8]).toBe('3')
  await port.rightClick({ captureAfter: false, x: 10, y: 20 }); expect(fake.calls.at(-1)?.[7]).toBe('right')
  await port.middleClick({ captureAfter: false, x: 10, y: 20 }); expect(fake.calls.at(-1)?.[7]).toBe('middle')
})

test('element-only targets fail with an actionable message instead of pretending', async () => {
  const fake = fakeRunner(); const port = makePort(fake)
  const click = await port.click({ button: 'left', captureAfter: false, clickCount: 1, element: 3 })
  expect(click.ok).toBe(false); expect(click.message).toContain('x/y coordinates'); expect(fake.calls).toEqual([])
  expect((await port.drag({ captureAfter: false, startElement: 1, endX: 5, endY: 6 })).ok).toBe(false)
  const val = await port.setValue({ captureAfter: false, element: 2, value: 'x' })
  expect(val.ok).toBe(false); expect(val.message).toContain('accessibility')
})

test('mouse_move and drag emit CoreGraphics events with computed coordinates', async () => {
  const fake = fakeRunner(); const port = makePort(fake); await port.capture({ mode: 'vision' })
  await port.mouseMove({ captureAfter: false, x: 784, y: 509 }); expect(fake.calls.at(-1)?.slice(5)).toEqual(['900', '584'])
  expect((await port.drag({ captureAfter: false, startX: 0, startY: 0, endX: 1568, endY: 1018 })).ok).toBe(true)
  expect(fake.calls.at(-1)?.slice(5)).toEqual(['0', '0', '1800', '1169', '24'])
})

test('scroll converts pixel deltas to signed wheel lines and moves first when x/y given', async () => {
  const fake = fakeRunner(); const port = makePort(fake)
  await port.scroll({ captureAfter: false, dx: -40, dy: 80 }); expect(fake.calls.at(-1)?.slice(5)).toEqual(['-2', '1'])
  await port.scroll({ captureAfter: false, dx: 0, dy: -400, x: 5, y: 5 })
  expect(fake.calls.at(-2)?.[4]).toContain('MouseMoved'); expect(fake.calls.at(-1)?.slice(5)).toEqual(['10', '0'])
})

test('type passes text through argv only, never interpolated into script source', async () => {
  const fake = fakeRunner(); const payload = 'hello "; rm -rf /; echo "'
  expect((await makePort(fake).type({ captureAfter: false, text: payload })).ok).toBe(true)
  const last = fake.calls.at(-1); expect(last?.at(-1)).toBe(payload); expect(last?.[3]).not.toContain(payload)
})

test('key chords resolve modifiers and key codes, unknown keys fail clearly', async () => {
  const fake = fakeRunner(); const port = makePort(fake)
  expect((await port.key({ captureAfter: false, key: 'command+shift+t' })).ok).toBe(true)
  expect(fake.calls.at(-1)?.slice(5)).toEqual(['17', '1', '1', '0', '0'])
  await port.key({ captureAfter: false, key: 'Enter' }); expect(fake.calls.at(-1)?.slice(5)).toEqual(['36', '0', '0', '0', '0'])
  const bad = await port.key({ captureAfter: false, key: 'command+wat' })
  expect(bad.ok).toBe(false); expect(bad.message).toContain('unknown key')
})

test('wait, list_apps, focus_app, and cursor_position report structured results', async () => {
  const port = makePort(fakeRunner(), { sleep: async () => undefined })
  expect((await port.wait(5)).message).toBe('waited 5ms')
  expect((await port.listApps()).ok).toBe(true); expect((await port.focusApp('Safari')).ok).toBe(true); expect((await port.cursorPosition()).ok).toBe(true)
})

test('list_apps parses the CSV output and focus_app reports missing apps', async () => {
  expect((await makePort(fakeRunner({ stdout: 'Finder, Safari, Terminal\n' })).listApps()).meta).toEqual({ apps: ['Finder', 'Safari', 'Terminal'] })
  const missing = await makePort(fakeRunner({ stdout: 'not found' })).focusApp('Nope')
  expect(missing.ok).toBe(false); expect(missing.message).toContain('Nope')
  expect((await makePort(fakeRunner({ stdout: '1045.5,303.25\n' })).cursorPosition()).meta).toEqual({ x: 1046, y: 303 })
})

test('backend failures surface permission hints, and capture failure raises unavailable', async () => {
  const port = makePort(fakeRunner({ failCode: 1, stderr: 'System Events got an error: not allowed assistive access' }))
  const click = await port.click({ button: 'left', captureAfter: false, clickCount: 1, x: 1, y: 1 })
  expect(click.ok).toBe(false)
  for (const s of ['Privacy & Security', 'Xerxes Agents for the desktop app', 'VS Code', 'relaunch that app']) expect(click.message).toContain(s)
  await expect(port.capture({ mode: 'vision' })).rejects.toBeInstanceOf(ComputerUseUnavailableError)
})

test('capture_after attaches a fresh screenshot to a successful action', async () => {
  const fake = fakeRunner()
  const res = await makePort(fake).click({ button: 'left', captureAfter: true, clickCount: 1, x: 1, y: 1 })
  expect(res.ok).toBe(true); expect(res.capture?.pngB64).toBe(PNG_B64)
  expect(fake.calls.some(c => c[0] === '/usr/sbin/screencapture')).toBe(true)
})

test('tool options default on when the backend can run, with explicit opt-out and force-enable paths', () => {
  expect(createMacOSComputerUseToolOptions({}, {}, () => true)).toBeDefined()
  expect(createMacOSComputerUseToolOptions({}, {}, () => false)).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({ computer_use_enabled: true }, {}, () => false)).toBeDefined()
  expect(createMacOSComputerUseToolOptions({}, { XERXES_COMPUTER_USE: '1' }, () => false)).toBeDefined()
  expect(createMacOSComputerUseToolOptions({ computer_use_enabled: false }, {}, () => true)).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({}, { XERXES_COMPUTER_USE: 'off' }, () => true)).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({}, { XERXES_COMPUTER_USE: 'false' }, () => true)).toBeUndefined()
  expect(createMacOSComputerUseToolOptions({ computer_use_backend: 'cua-mcp' }, {}, () => true)).toBeUndefined()
})
