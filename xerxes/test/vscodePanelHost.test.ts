// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { createBridge } from '../src/desktop/bridgeApi.js'
import { PALETTES } from '../src/desktop/renderer/palettes.js'
import { VSCODE_PALETTE_NAMES, type VscodeAppearancePatch } from '../src/desktop/vscodeAppearanceShared.js'
import type { PushFrame, ResultFrame } from '../src/vscode/messages.js'
import { PanelHost, type PanelDaemon, type PanelPorts } from '../src/vscode/panelHost.js'
import { webviewTransport } from '../src/vscode/webviewTransport.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

function fakeDaemon(answer: (method: string, params: Record<string, unknown>) => unknown = () => ({ ok: true })) {
  const handlers = new Set<(type: string, payload: Record<string, unknown>) => void>()
  const calls: Array<{ method: string; params: Record<string, unknown> }> = []
  let disposed = false
  const daemon: PanelDaemon = {
    async call(method, params = {}) { calls.push({ method, params }); return answer(method, params) as Record<string, unknown> },
    onEvent: h => { handlers.add(h) }, offEvent: h => { handlers.delete(h) }, dispose: () => { disposed = true },
  }
  return { daemon, calls, emit: (t: string, p: Record<string, unknown> = {}) => { for (const h of handlers) h(t, p) }, disposed: () => disposed }
}

function ports(overrides: Partial<PanelPorts> = {}) {
  const memory = new Map<string, string>(), opened: string[] = [], panels: Array<{ sessionId?: string; fresh?: boolean }> = [], notes: string[] = [], editor: string[] = []
  let shown = true
  const value: PanelPorts = {
    workspace: '/work/repo', workspaceFolders: () => ['/work/repo'], remoteName: undefined, chooseFolder: async () => '/work/other',
    openFolder: async dir => { opened.push(dir) }, openPanel: o => { panels.push(o) }, revealPath: async () => true, backgroundData: async n => `data:${n}`,
    memory: { get: k => memory.get(k), set: (k, n) => { if (n === undefined) memory.delete(k); else memory.set(k, n) } },
    notify: m => { notes.push(m) }, visible: () => shown,
    openFile: async (p, l) => { editor.push(`open:${p}:${l ?? ''}`); return true }, openDiff: async p => { editor.push(`diff:${p}`); return true },
    pickFiles: async () => { editor.push('pick'); return ['src/a.ts'] }, showSourceControl: async () => { editor.push('scm'); return true },
    setStyle: async s => { editor.push(`style:${s}`); return true }, ...overrides,
  }
  return { value, memory, opened, panels, notes, editor, hide: () => { shown = false } }
}

function wire(env = ports(), daemonFactory: (dir: string) => PanelDaemon = () => fakeDaemon().daemon) {
  const listeners: Array<(event: Event) => void> = []
  const win = { addEventListener: (_t: string, l: (e: Event) => void) => { listeners.push(l) } } as unknown as Pick<Window, 'addEventListener'>
  const panel = new PanelHost(env.value, frame => { for (const l of listeners) l({ data: structuredClone(frame) } as unknown as Event) }, daemonFactory)
  return { bridge: createBridge(webviewTransport({ postMessage: m => { void panel.receive(structuredClone(m)) } }, win, () => {})), panel, env }
}

test("the desktop renderer's bridge runs over the webview channel: calls reach the runtime, events come back", async () => {
  const runtime = fakeDaemon(m => m === 'initialize' ? { ok: true, session: { id: 'a1b2c3' } } : { ok: true, echoed: m })
  let connectedTo = ''
  const { bridge, panel, env } = wire(ports(), dir => { connectedTo = dir; return runtime.daemon })
  const status = await bridge.call('runtime.status')
  expect(status).toEqual({ ok: true, echoed: 'runtime.status' })
  expect(connectedTo).toBe('/work/repo')
  const events: unknown[] = []
  bridge.onEvent((e: unknown) => { events.push(e) })
  runtime.emit('status_update', { model: 'gpt-6.1-sol' })
  await Bun.sleep(0)
  expect(events).toEqual([{ type: 'status_update', payload: { model: 'gpt-6.1-sol' } }])
  await bridge.call('initialize', {})
  expect(env.memory.get('xerxes.resumeSession')).toBe('a1b2c3')
  expect(await bridge.getResumeSession()).toBe('a1b2c3')
  panel.dispose()
  expect(runtime.disposed()).toBe(true)
})

test('the workspace is the VS Code folder; other folders open in a new VS Code window', async () => {
  const { bridge, env } = wire()
  expect(await bridge.getWorkspace()).toBe('/work/repo')
  expect(await bridge.getContextScope()).toBe('local')
  expect(await bridge.useWorkspace('/work/repo', 'abc')).toBe('/work/repo')
  expect(env.opened).toEqual([])
  expect(await bridge.useWorkspace('/elsewhere')).toBeNull()
  expect(await bridge.chooseWorkspace()).toBe('/work/other')
  expect(env.opened).toEqual(['/elsewhere', '/work/other'])
  await bridge.openWorkspaceWindow('/work/repo', 'task-2')
  expect(env.panels).toEqual([{ sessionId: 'task-2' }])
  expect(await bridge.openWorkspaceWindow('/work/repo', 'task-3', { existingOnly: true })).toBeNull()
})

test('a window with no folder says how to start, instead of failing silently', async () => {
  const { bridge } = wire(ports({ workspace: null }))
  expect(await bridge.getWorkspace()).toBeNull()
  await expect(bridge.call('runtime.status')).rejects.toThrow('Open a folder in VS Code to use Xerxes.')
})

test('desktop-only features answer plainly: updates come from VS Code, SSH goes through Remote-SSH, dictation is not here yet', async () => {
  const { bridge } = wire()
  expect(await bridge.appUpdate('check')).toEqual({ phase: 'idle' })
  expect(await bridge.remote('status')).toMatchObject({ ok: true, machine: null })
  await expect(bridge.remote('connect', {})).rejects.toThrow('Remote-SSH')
  await expect(bridge.voice('check')).rejects.toThrow('not available in VS Code')
  expect(await bridge.getLoginItem()).toBe(false)
  expect(await bridge.isOccluded()).toBe(false)
  expect(await bridge.freshPreset()).toBeNull()
  expect(await bridge.accounts('list')).toEqual({ ok: true, accounts: [], can_sync: false, destination: null })
  expect(await bridge.projectIcon('/work/repo')).toBeNull()
  expect(await bridge.testNotification()).toBe(false)
  expect(await bridge.openNotificationSettings()).toBe(false)
})

test('needs-input and finished tasks notify only while the panel is hidden, and only when notifications are on', async () => {
  const runtime = fakeDaemon(), { bridge, env } = wire(ports(), () => runtime.daemon)
  await bridge.call('runtime.status')
  runtime.emit('turn_end', { status: 'completed' })
  expect(env.notes).toEqual([])
  env.hide()
  runtime.emit('turn_end', { status: 'completed' })
  runtime.emit('approval_request', { description: 'Run tests' })
  expect(env.notes).toHaveLength(2)
  expect(env.notes[0]).toContain('Task finished')
  expect(env.notes[1]).toContain('Approval needed')
  await bridge.setNotifications(false)
  runtime.emit('turn_end', { status: 'completed' })
  expect(env.notes).toHaveLength(2)
})

test('a malformed frame is ignored and an unknown channel is answered with an error', async () => {
  const posted: Array<ResultFrame | PushFrame> = []
  const host = new PanelHost(ports().value, f => { posted.push(f) }, () => fakeDaemon().daemon)
  await host.receive({ kind: 'invoke', id: 'x', channel: 'desktop:workspace', args: [] })
  await host.receive('not a frame')
  expect(posted).toEqual([])
  await host.receive({ kind: 'invoke', id: 7, channel: 'desktop:nope', args: [] })
  expect(posted).toEqual([{ kind: 'result', id: 7, ok: false, error: 'Unknown channel desktop:nope' }])
})

test('files, diffs, the file picker and Git go to VS Code through the host channels', async () => {
  const { bridge, env } = wire()
  expect(await bridge.openInEditor('src/a.ts', 12)).toBe(true)
  expect(await bridge.openInEditor('src/b.ts')).toBe(true)
  expect(await bridge.openDiff('src/a.ts')).toBe(true)
  expect(await bridge.pickFiles()).toEqual(['src/a.ts'])
  expect(await bridge.showSourceControl()).toBe(true)
  expect(env.editor).toEqual(['open:src/a.ts:12', 'open:src/b.ts:', 'diff:src/a.ts', 'pick', 'scm'])
})

test('the Style switch saves Vibes or Neo through VS Code settings and rejects anything else', async () => {
  const { bridge, env } = wire()
  expect(await bridge.setStyle('vibes')).toBe(true)
  expect(await bridge.setStyle('neo')).toBe(true)
  for (const bad of ['classic', 'retro']) await expect(bridge.setStyle(bad)).rejects.toThrow('invalid style')
  expect(env.editor).toEqual(['style:vibes', 'style:neo'])
})

test('VS Code view title bar pins only New Task and Settings on navigation; secondary actions live in overflow', async () => {
  const source = await Bun.file(new URL('../scripts/buildVscode.ts', import.meta.url)).text()
  const start = source.indexOf("'view/title': ["), menu = source.slice(start, source.indexOf('\n        ],', start))
  expect([...menu.matchAll(/command:\s*'([^']+)'[^}]*group:\s*'navigation@\d+'/g)].map(m => m[1])).toEqual(['xerxes.newTask', 'xerxes.settings'])
  for (const cmd of ['xerxes.search', 'xerxes.exportTranscript', 'xerxes.palette']) {
    expect(menu).toContain(`command: '${cmd}'`)
    expect(menu).toMatch(new RegExp(`command: '${cmd.replace('.', '\\.')}'[^}]*group: '1_actions@`))
  }
  expect(menu).not.toContain("command: 'xerxes.toggleStyle'")
  expectMarkupContainsAll(source, ["command: 'xerxes.toggleStyle', title: 'Switch Style (Vibes / Neo)'", "artifacts: '$(layers)'", "activity: '$(pulse)'", "usage: '$(graph)'"])
})

test('a failure opening a file in VS Code reaches the view as an error', async () => {
  const { bridge } = wire(ports({ openFile: async () => { throw new Error('File not found: gone.ts') } }))
  await expect(bridge.openInEditor('gone.ts')).rejects.toThrow('File not found: gone.ts')
})

test('Appearance settings bridge validates, persists, and keeps all 22 Desktop colour themes in lockstep', async () => {
  expect<string[]>([...VSCODE_PALETTE_NAMES]).toEqual(['xerxes', 'obsidian', ...PALETTES.map(p => p.name).filter(n => n !== 'xerxes')])
  const saved: VscodeAppearancePatch[] = [], patch = { style: 'neo', theme: 'dark', font: '15', sidebarLayout: 'inbox', uiScale: 110, sessionDensity: 'detailed', terminalFont: 'MesloLGS NF, monospace', palette: 'catppuccin' } as const
  const { bridge } = wire(ports({ setAppearance: async p => { saved.push(p); return true } }))
  expect(await bridge.setAppearance(patch)).toBe(true)
  expect(saved).toEqual([patch])
  for (const [bad, msg] of [[{ palette: 'does-not-exist' }, 'invalid colour theme'], [{ uiScale: 999 }, 'invalid UI scale'], [{ terminalFont: 'bad; color: red' }, 'invalid terminal font'], [{ bogusKey: true }, 'unknown appearance setting']] as const) {
    await expect(bridge.setAppearance(bad)).rejects.toThrow(msg)
  }
})
