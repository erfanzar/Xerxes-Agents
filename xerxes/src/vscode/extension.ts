// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Xerxes Agents VS Code extension host: webview view/panels over the desktop bridge and daemon RPC. */

import { existsSync, statSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { isAbsolute, join } from 'node:path'

import * as vscode from 'vscode'

import { DaemonRpc } from '../desktop/main/daemon.js'
import { APPEARANCE_PUSH_CHANNEL, normalizeVscodeAppearance, type VscodeAppearance, type VscodeAppearancePatch } from '../desktop/vscodeAppearanceShared.js'
import { pickTargetHost, type TargetHostCandidate } from './hostTarget.js'
import type { PushFrame, ResultFrame } from './messages.js'
import { otherCopies } from './otherCopies.js'
import { PanelHost, isAllowedRevealPath, type PanelOptions, type PanelPorts } from './panelHost.js'

const VIEW = 'xerxes.chat'
const PANEL = 'xerxes.panel'
const MENU_FOCUS_MAX_RETRIES = 6
let context: vscode.ExtensionContext
let activeSeq = 0
interface MountedHost extends TargetHostCandidate { readonly host: PanelHost; readonly webview: vscode.Webview; lastActiveAt: number }
const hosts = new Set<MountedHost>()
const pendingTimers = new Set<ReturnType<typeof setTimeout>>()
const SHEETS = ['artifacts', 'activity', 'usage', 'subagents', 'swarm', 'extensions', 'agents', 'schedules', 'outputs', 'snapshots', 'background'] as const
const MENU_COMMANDS: readonly [string, string][] = [
  ['xerxes.newTask', 'new-task'], ['xerxes.history', 'history'], ['xerxes.settings', 'settings'],
  ['xerxes.search', 'search'], ['xerxes.palette', 'palette'], ['xerxes.exportTranscript', 'export'],
]
type VscodeStyle = 'vibes' | 'neo'
const APPEARANCE_FIELDS: readonly [keyof VscodeAppearancePatch, string][] = [
  ['style', 'style'], ['theme', 'theme'], ['font', 'fontSize'], ['sidebarLayout', 'sidebarLayout'],
  ['uiScale', 'uiScale'], ['sessionDensity', 'sessionDensity'], ['terminalFont', 'terminalFont'], ['palette', 'colorTheme'],
]

export function activate(extension: vscode.ExtensionContext): void {
  context = extension
  useBundledRuntime(extension.extensionPath)
  void offerToRemoveOtherCopies(extension.extension.id)
  extension.subscriptions.push(
    vscode.window.registerWebviewViewProvider(VIEW, {
      resolveWebviewView: view => mount(view.webview, () => view.visible, () => view.visible, view.onDidDispose, {}, 'view', cb => view.onDidChangeVisibility(() => { if (view.visible) cb() })),
    }, { webviewOptions: { retainContextWhenHidden: true } }),
    ...MENU_COMMANDS.map(([cmd, action]) => vscode.commands.registerCommand(cmd, () => menu(action))),
    ...SHEETS.map(name => vscode.commands.registerCommand(`xerxes.panel.${name}`, () => menu(`panel:${name}`))),
    vscode.commands.registerCommand('xerxes.sendSelection', sendSelection),
    vscode.commands.registerCommand('xerxes.toggleStyle', () => setStyle(currentStyle() === 'neo' ? 'vibes' : 'neo')),
    vscode.workspace.onDidChangeConfiguration(event => {
      if (event.affectsConfiguration('xerxes.style')) {
        const value = currentStyle()
        for (const entry of hosts) void entry.webview.postMessage({ kind: 'push', channel: 'desktop:style', value } satisfies PushFrame)
      }
      if (APPEARANCE_FIELDS.some(([, k]) => event.affectsConfiguration(`xerxes.${k}`))) {
        const value = currentAppearance()
        for (const entry of hosts) void entry.webview.postMessage({ kind: 'push', channel: APPEARANCE_PUSH_CHANNEL, value } satisfies PushFrame)
      }
    }),
  )
}

const currentStyle = (): VscodeStyle => (vscode.workspace.getConfiguration('xerxes').get<string>('style') === 'neo' ? 'neo' : 'vibes')

function currentAppearance(): VscodeAppearance {
  const cfg = vscode.workspace.getConfiguration('xerxes')
  return normalizeVscodeAppearance({
    style: cfg.get<string>('style'), theme: cfg.get<string>('theme'), font: cfg.get<string>('fontSize'),
    sidebarLayout: cfg.get<string>('sidebarLayout'), uiScale: cfg.get<number>('uiScale'),
    sessionDensity: cfg.get<string>('sessionDensity'), terminalFont: cfg.get<string>('terminalFont'), palette: cfg.get<string>('colorTheme'),
  })
}

async function setStyle(style: VscodeStyle): Promise<boolean> {
  await vscode.workspace.getConfiguration('xerxes').update('style', style, vscode.ConfigurationTarget.Global)
  return true
}

async function setAppearance(patch: VscodeAppearancePatch): Promise<boolean> {
  const cfg = vscode.workspace.getConfiguration('xerxes'), target = vscode.ConfigurationTarget.Global
  for (const [field, key] of APPEARANCE_FIELDS) if (patch[field] !== undefined) await cfg.update(key, patch[field], target)
  return true
}

const escapeHtmlAttr = (v: string): string => v.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

export function deactivate(): void {
  for (const timer of pendingTimers) clearTimeout(timer)
  pendingTimers.clear()
  for (const entry of hosts) entry.host.dispose()
  hosts.clear()
}

async function offerToRemoveOtherCopies(self: string): Promise<void> {
  for (const id of otherCopies(self, VIEW, vscode.extensions.all)) {
    if (await vscode.window.showWarningMessage(`Another copy of Xerxes Agents (${id}) is installed, so its buttons appear twice.`, 'Uninstall it') !== 'Uninstall it') continue
    await vscode.commands.executeCommand('workbench.extensions.uninstallExtension', id)
    await vscode.commands.executeCommand('workbench.action.reloadWindow')
    return
  }
}

function useBundledRuntime(root: string): void {
  const bun = join(root, 'runtime', process.platform === 'win32' ? 'bun.exe' : 'bun')
  const cli = join(root, 'runtime', 'cli.js')
  if (!process.env.XERXES_BUN && !process.env.XERXES_TUI_BUN && existsSync(bun)) process.env.XERXES_BUN = bun
  if (!process.env.XERXES_BUN_DAEMON && !process.env.XERXES_TUI_BUN_DAEMON && existsSync(cli)) process.env.XERXES_BUN_DAEMON = cli
}

function openPanel(options: PanelOptions): void {
  const panel = vscode.window.createWebviewPanel(PANEL, 'Xerxes', vscode.ViewColumn.Beside, { enableScripts: true, retainContextWhenHidden: true, localResourceRoots: [vscode.Uri.joinPath(context.extensionUri, 'media')] })
  panel.iconPath = vscode.Uri.joinPath(context.extensionUri, 'media', 'icon.png')
  mount(panel.webview, () => panel.visible, () => panel.active, panel.onDidDispose, options, 'panel', cb => panel.onDidChangeViewState(() => { if (panel.active || panel.visible) cb() }))
}

const currentFolder = (): string | null => vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? null

function scheduleExtensionTimer(callback: () => void, delayMs: number): void {
  const timer = setTimeout(() => { pendingTimers.delete(timer); callback() }, delayMs)
  timer.unref?.()
  pendingTimers.add(timer)
}

function mount(
  webview: vscode.Webview, visible: () => boolean, active: () => boolean, onDispose: vscode.Event<void>,
  options: PanelOptions = {}, surface: 'view' | 'panel' = 'view', subscribeActivate?: (onActivate: () => void) => vscode.Disposable,
): void {
  webview.options = { enableScripts: true, localResourceRoots: [vscode.Uri.joinPath(context.extensionUri, 'media')] }
  const resolveFileUri = (path: string): vscode.Uri => { const f = currentFolder(); return vscode.Uri.file(isAbsolute(path) || !f ? path : join(f, path)) }
  const ports: PanelPorts = {
    get workspace() { return currentFolder() },
    workspaceFolders: () => (vscode.workspace.workspaceFolders ?? []).map(e => e.uri.fsPath),
    remoteName: vscode.env.remoteName,
    chooseFolder: async () => (await vscode.window.showOpenDialog({ canSelectFolders: true, canSelectFiles: false, canSelectMany: false, openLabel: 'Open with Xerxes' }))?.[0]?.fsPath ?? null,
    openFolder: async dir => { await vscode.commands.executeCommand('vscode.openFolder', vscode.Uri.file(dir), { forceNewWindow: true }) },
    openPanel,
    async revealPath(path) {
      const home = homedir()
      if (!isAllowedRevealPath(path, [currentFolder(), process.env.XERXES_HOME, home ? join(home, '.xerxes') : undefined])) return false
      await vscode.commands.executeCommand('revealInExplorer', vscode.Uri.file(path)).then(undefined, () => vscode.commands.executeCommand('revealFileInOS', vscode.Uri.file(path)))
      return true
    },
    backgroundData: async name => `data:image/jpeg;base64,${(await readFile(join(context.extensionPath, 'media', 'renderer', name))).toString('base64')}`,
    memory: { get: k => context.workspaceState.get<string>(k), set: (k, v) => { void context.workspaceState.update(k, v) } },
    notify: msg => { void vscode.window.showInformationMessage(msg, 'Show').then(c => { if (c) void vscode.commands.executeCommand('xerxes.chat.focus') }) },
    visible,
    async openFile(path, line) {
      const at = typeof line === 'number' && Number.isSafeInteger(line) && line >= 1 ? new vscode.Position(line - 1, 0) : undefined
      await vscode.window.showTextDocument(resolveFileUri(path), { preview: true, ...(at ? { selection: new vscode.Range(at, at) } : {}) })
      return true
    },
    async openDiff(path) {
      const uri = resolveFileUri(path)
      try { await vscode.commands.executeCommand('git.openChange', uri) }
      catch { await vscode.window.showTextDocument(uri, { preview: true }) }
      return true
    },
    async pickFiles() {
      const files = await vscode.workspace.findFiles('**/*', undefined, 20_000)
      const items = files.map(uri => ({ label: vscode.workspace.asRelativePath(uri), uri })).sort((a, b) => a.label.localeCompare(b.label))
      return ((await vscode.window.showQuickPick(items, { canPickMany: true, matchOnDescription: true, placeHolder: 'Add files as context for Xerxes' })) ?? []).map(i => i.label)
    },
    showSourceControl: async () => { await vscode.commands.executeCommand('workbench.view.scm'); return true },
    openExternal: async url => vscode.env.openExternal(vscode.Uri.parse(url, true)),
    openWithSystem: async path => (await vscode.env.openExternal(vscode.Uri.file(path)) ? '' : 'the system did not open it'),
    revealInOS: async path => { await vscode.commands.executeCommand('revealFileInOS', vscode.Uri.file(path)) },
    setStyle,
    setAppearance,
  }
  const host = new PanelHost(ports, (frame: ResultFrame | PushFrame) => { void webview.postMessage(frame) }, projectDir => new DaemonRpc({ projectDir }), options)
  const entry: MountedHost = { host, webview, surface, isVisible: visible, isActive: active, lastActiveAt: ++activeSeq }
  hosts.add(entry)
  const markActive = (): void => { entry.lastActiveAt = ++activeSeq }
  const activationSub = subscribeActivate?.(markActive)
  const received = webview.onDidReceiveMessage(msg => { markActive(); void host.receive(msg) })
  onDispose(() => { activationSub?.dispose(); received.dispose(); host.dispose(); hosts.delete(entry) })
  webview.html = html(webview, surface)
}

function html(webview: vscode.Webview, surface: 'view' | 'panel'): string {
  const media = vscode.Uri.joinPath(context.extensionUri, 'media')
  const asset = (path: string): string => {
    const file = vscode.Uri.joinPath(media, path)
    const stamp = existsSync(file.fsPath) ? Math.round(statSync(file.fsPath).mtimeMs).toString(36) : ''
    return webview.asWebviewUri(file).toString() + (stamp ? `?v=${stamp}` : '')
  }
  const rawBase = webview.asWebviewUri(vscode.Uri.joinPath(media, 'renderer')).toString()
  const base = rawBase.endsWith('/') ? rawBase : `${rawBase}/`
  const source = webview.cspSource
  const a = currentAppearance()
  const explicitTheme = a.theme === 'system' ? '' : ` data-user-theme="${a.theme}" data-theme="${a.theme}"`
  const termFont = a.terminalFont ? ` data-terminal-font-choice="${escapeHtmlAttr(a.terminalFont)}"` : ''
  return `<!doctype html>
<html lang="en" data-layout="claude" data-host="vscode" data-surface="${surface}" data-style-choice="${a.style}" data-style="${a.style}" data-theme-choice="${a.theme}"${explicitTheme} data-font="${a.font}" data-sidebar-layout="${a.sidebarLayout}" data-ui-scale="${a.uiScale}" data-session-density="${a.sessionDensity}"${termFont} data-palette-choice="${a.palette}">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src ${source} data:; style-src ${source} 'unsafe-inline'; font-src ${source}; img-src ${source} data:; frame-src blob:;" />
    <base href="${base}" />
    <title>Xerxes</title>
    <link rel="stylesheet" href="${asset('renderer/theme.css')}" />
    <link rel="stylesheet" href="${asset('renderer/xterm.css')}" />
    <link rel="stylesheet" href="${asset('renderer/app.css')}" />
    <link rel="stylesheet" href="${asset('renderer/atelier.css')}" />
    <link rel="stylesheet" href="${asset('renderer/layout.css')}" />
    <link rel="stylesheet" href="${asset('renderer/vibes.css')}" />
    <link rel="stylesheet" href="${asset('renderer/neo.css')}" />
    <link rel="stylesheet" href="${asset('vscode.css')}" />
    <style>html, body, #root { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; }</style>
  </head>
  <body>
    <div id="root"></div>
    <script src="${asset('webview.js')}"></script>
    <script defer src="${asset('chat.js')}"></script>
  </body>
</html>`
}

function menu(command: string, attempt = 0): void {
  const target = pickTargetHost(hosts)
  if (!target) {
    if (attempt >= MENU_FOCUS_MAX_RETRIES) return
    void vscode.commands.executeCommand(`${VIEW}.focus`).then(() => scheduleExtensionTimer(() => menu(command, attempt + 1), 500), () => undefined)
    return
  }
  void target.webview.postMessage({ kind: 'push', channel: 'desktop:menu', value: command } satisfies PushFrame)
}

async function sendSelection(): Promise<void> {
  const editor = vscode.window.activeTextEditor
  if (!editor) return
  const sel = editor.selection
  const code = editor.document.getText(sel.isEmpty ? undefined : sel)
  const file = vscode.workspace.asRelativePath(editor.document.uri)
  const lines = sel.isEmpty ? '' : `:${sel.start.line + 1}-${sel.end.line + 1}`
  const text = `\n${file}${lines}\n\`\`\`${editor.document.languageId}\n${code}\n\`\`\`\n`
  if (![...hosts].some(e => e.isVisible())) await vscode.commands.executeCommand(`${VIEW}.focus`)
  const deliver = (): void => {
    const target = pickTargetHost(hosts)
    if (target) void target.webview.postMessage({ kind: 'push', channel: 'desktop:compose', value: text } satisfies PushFrame)
  }
  if (hosts.size) deliver()
  else scheduleExtensionTimer(deliver, 800)
}
