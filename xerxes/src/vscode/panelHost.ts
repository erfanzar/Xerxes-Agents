// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** VS Code extension-host bridge handler matching `desktop/bridgeApi.ts`; pure of `vscode` for headless testing. */

import * as nodePath from 'node:path'

import { SUPERAGENT_ALLOWED_METHODS, SUPERAGENT_CALL_CHANNEL, SUPERAGENT_EVENT_CHANNEL } from '../desktop/bridgeApi.js'
import { IMAGE_DATA_CHANNEL, OPEN_EXTERNAL_CHANNEL, PROJECT_ICON_CHANNEL, chatImageRequestOf, externalUrlOf } from '../desktop/chatMediaShared.js'
import { FILE_ACTION_CHANNEL, fileActionRequestOf } from '../desktop/fileActionShared.js'
import { readLocalChatImage } from '../desktop/main/chatMedia.js'
import { performFileAction } from '../desktop/main/fileActions.js'
import { notificationFor } from '../desktop/main/notify.js'
import { isAllowedRendererDaemonMethod } from '../desktop/main/windowRoutes.js'
import { SET_APPEARANCE_CHANNEL, validateVscodeAppearancePatch, type VscodeAppearancePatch } from '../desktop/vscodeAppearanceShared.js'
import { invokeFrame, type PushFrame, type ResultFrame } from './messages.js'

export interface PanelDaemon {
  call(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>>
  onEvent(handler: (type: string, payload: Record<string, unknown>) => void): void
  offEvent(handler: (type: string, payload: Record<string, unknown>) => void): void
  restartRuntime?(allowLegacy?: boolean, force?: boolean): Promise<Record<string, unknown>>
  dispose(): void
}

export interface PanelPorts {
  readonly workspace: string | null
  readonly workspaceFolders: () => readonly string[]
  readonly remoteName: string | undefined
  chooseFolder(): Promise<string | null>
  openFolder(dir: string): Promise<void>
  openPanel(options: { readonly sessionId?: string; readonly fresh?: boolean }): void
  revealPath(path: string): Promise<boolean>
  backgroundData(name: string): Promise<string>
  readonly memory: { get(key: string): string | undefined; set(key: string, value: string | undefined): void }
  notify(message: string): void
  openFile(path: string, line?: number): Promise<boolean>
  openDiff(path: string): Promise<boolean>
  pickFiles(): Promise<string[]>
  showSourceControl(): Promise<boolean>
  setStyle(style: 'vibes' | 'neo'): Promise<boolean>
  setAppearance?(patch: VscodeAppearancePatch): Promise<boolean>
  visible(): boolean
  openExternal?(url: string): Promise<boolean>
  openWithSystem?(path: string): Promise<string>
  revealInOS?(path: string): Promise<void>
}

export interface PanelOptions { readonly sessionId?: string; readonly fresh?: boolean }

const RESUME_KEY = 'xerxes.resumeSession'
const SESSION_ID = /^[a-zA-Z0-9_-]{1,256}$/
// eslint-disable-next-line no-control-regex
const CTRL_RE = /[\u0000-\u001f\u007f]/
const validSessionId = (v: string | undefined): string | null => (typeof v === 'string' && SESSION_ID.test(v) ? v : null)

function checkedEditorPath(value: unknown): string {
  if (typeof value !== 'string' || !value.trim() || value.length > 4096 || CTRL_RE.test(value)) throw new Error('invalid file path')
  return value
}

function checkedEditorLine(value: unknown): number | undefined {
  if (value === undefined || value === null) return undefined
  if (typeof value === 'number' && Number.isSafeInteger(value) && value >= 1) return value
  throw new Error('invalid line number')
}

export type PathContainmentOps = Pick<typeof nodePath, 'isAbsolute' | 'relative' | 'resolve' | 'sep'>

export function isAllowedRevealPath(targetPath: string, roots: readonly (string | null | undefined)[], ops: PathContainmentOps = nodePath): boolean {
  if (!targetPath || CTRL_RE.test(targetPath) || !ops.isAbsolute(targetPath)) return false
  const target = ops.resolve(targetPath)
  for (const rawRoot of roots) {
    if (!rawRoot || !ops.isAbsolute(rawRoot)) continue
    const rel = ops.relative(ops.resolve(rawRoot), target)
    if (rel === '' || (!ops.isAbsolute(rel) && rel !== '..' && !rel.startsWith(`..${ops.sep}`))) return true
  }
  return false
}

const STATIC_ANSWERS: Record<string, unknown> = {
  'desktop:fresh-preset': null, 'desktop:fresh-draft': null, 'desktop:activate-toast': undefined,
  'desktop:context-scope': 'local', 'desktop:context-host': null, 'desktop:contexts': [],
  'desktop:window-chrome': { trafficLights: false }, 'desktop:occluded': false, 'desktop:window-blur': null,
  'native:notifications:test': false, 'native:notifications:open-settings': false,
  'native:login-item:get': false, 'native:login-item:set': false,
  'desktop:app-update': { phase: 'idle' }, [PROJECT_ICON_CHANNEL]: null,
}

export class PanelHost {
  private daemon: PanelDaemon | null = null
  private disposed = false
  private session: string | null
  private fresh: boolean
  private notifications = true
  private readonly forward = (type: string, payload: Record<string, unknown>): void => {
    if (this.disposed) return
    this.post({ kind: 'push', channel: 'daemon:event', value: { type, payload } })
    if (type === 'superagent_event') this.post({ kind: 'push', channel: SUPERAGENT_EVENT_CHANNEL, value: { type, payload } })
    const note = this.notifications && !this.ports.visible() ? notificationFor({ type, payload }) : null
    if (note) this.ports.notify(`Xerxes — ${note.title}: ${note.body}`)
  }

  constructor(
    private readonly ports: PanelPorts,
    private readonly post: (frame: ResultFrame | PushFrame) => void,
    private readonly connect: (projectDir: string) => PanelDaemon,
    options: PanelOptions = {},
  ) {
    this.session = validSessionId(options.sessionId) ?? (options.fresh ? null : validSessionId(ports.memory.get(RESUME_KEY)))
    this.fresh = options.fresh === true
  }

  async receive(value: unknown): Promise<void> {
    if (this.disposed) return
    const frame = invokeFrame(value)
    if (!frame) return
    try {
      const answer = await this.answer(frame.channel, frame.args)
      if (!this.disposed) this.post({ kind: 'result', id: frame.id, ok: true, value: answer })
    } catch (error) {
      if (!this.disposed) this.post({ kind: 'result', id: frame.id, ok: false, error: error instanceof Error ? error.message : String(error) })
    }
  }

  dispose(): void {
    this.disposed = true
    if (this.daemon) { this.daemon.offEvent(this.forward); this.daemon.dispose(); this.daemon = null }
  }

  private runtime(): PanelDaemon {
    if (this.disposed) throw new Error('This Xerxes panel has been closed.')
    if (this.daemon) return this.daemon
    if (!this.ports.workspace) throw new Error('Open a folder in VS Code to use Xerxes.')
    this.daemon = this.connect(this.ports.workspace)
    this.daemon.onEvent(this.forward)
    return this.daemon
  }

  private async answer(channel: string, args: readonly unknown[]): Promise<unknown> {
    if (Object.prototype.hasOwnProperty.call(STATIC_ANSWERS, channel)) return STATIC_ANSWERS[channel]
    switch (channel) {
      case 'daemon:call': return this.call(args[0], args[1])
      case SUPERAGENT_CALL_CHANNEL: {
        const method = args[0]
        if (typeof method !== 'string' || !SUPERAGENT_ALLOWED_METHODS.has(method)) throw new TypeError(`invalid superagent rpc method: ${String(method).slice(0, 32)}`)
        return this.call(method, args[1])
      }
      case 'desktop:workspace': return this.ports.workspace
      case 'desktop:workspaces': case 'desktop:remove-workspace': case 'desktop:restore-workspace': return [...this.ports.workspaceFolders()]
      case 'desktop:resume': return this.session
      case 'desktop:starts-fresh': { const f = this.fresh; this.fresh = false; return f }
      case 'desktop:activate-context': throw new Error('Switch folders with File → Open Folder in VS Code.')
      case 'desktop:choose-folder': return this.ports.chooseFolder()
      case 'desktop:choose-workspace': { const dir = await this.ports.chooseFolder(); if (dir) await this.ports.openFolder(dir); return dir }
      case 'desktop:use-workspace': {
        const dir = typeof args[0] === 'string' ? args[0] : ''
        if (!dir) throw new Error('Choose a folder.')
        if (dir === this.ports.workspace) return dir
        await this.ports.openFolder(dir)
        return null
      }
      case 'desktop:new-window': {
        const [dir, sessionId, fresh, existingOnly, , contextId, draft] = args
        if (contextId != null || draft != null) throw new Error('Choose a project with File → Open Folder in VS Code.')
        if (existingOnly === true) return null
        if (typeof dir === 'string' && dir !== this.ports.workspace) { await this.ports.openFolder(dir); return dir }
        this.ports.openPanel({ ...(typeof sessionId === 'string' && SESSION_ID.test(sessionId) ? { sessionId } : {}), ...(fresh === true ? { fresh: true } : {}) })
        return this.ports.workspace
      }
      case 'desktop:background-data': {
        if (typeof args[0] !== 'string' || !/^backgrounds\/background-\d+\.jpg$/.test(args[0])) throw new Error('invalid background')
        return this.ports.backgroundData(args[0])
      }
      case 'native:notifications:set': this.notifications = args[0] === true; return this.notifications
      case 'native:notifications:status': return { enabled: this.notifications, supported: false, os: { permission: 'unknown', bundleId: 'dev.xerxes.agents' } }
      case 'native:preset:open-path': {
        if (typeof args[0] !== 'string' || !args[0]) throw new Error('invalid preset path')
        return this.ports.revealPath(args[0])
      }
      case 'desktop:voice': throw new Error('Dictation is not available in VS Code yet.')
      case 'desktop:remote': return this.remote(args[0])
      case 'desktop:accounts': {
        if (args[0] === 'list') return { ok: true, accounts: [], can_sync: false, destination: null }
        if (args[0] === 'agy-status') return { ok: true, agyInstalled: false, sources: [], recommendedMode: null, canSync: false, destination: null, syncedDestination: null, syncedMode: null }
        throw new Error('Provider sign-in accounts are managed in Xerxes Desktop or the CLI.')
      }
      case 'host:open-file': return this.ports.openFile(checkedEditorPath(args[0]), checkedEditorLine(args[1]))
      case 'host:open-diff': return this.ports.openDiff(checkedEditorPath(args[0]))
      case 'host:pick-files': return this.ports.pickFiles()
      case 'host:source-control': return this.ports.showSourceControl()
      case OPEN_EXTERNAL_CHANNEL: {
        const url = externalUrlOf(args[0])
        if (!url) throw new Error('Only http, https and mailto links can be opened')
        if (!this.ports.openExternal) throw new Error('This VS Code host cannot open links.')
        return this.ports.openExternal(url)
      }
      case IMAGE_DATA_CHANNEL: {
        const req = chatImageRequestOf(args[0])
        return 'error' in req ? { ok: false, error: req.error } : readLocalChatImage(req.path, req.cwd ?? this.ports.workspace)
      }
      case FILE_ACTION_CHANNEL: {
        const req = fileActionRequestOf(args[0])
        if ('error' in req) return { ok: false, error: req.error }
        const { openWithSystem, revealInOS } = this.ports
        if (this.ports.remoteName || !openWithSystem || !revealInOS) return { ok: false, error: 'This VS Code window cannot open files in another app. Open the file from the Explorer instead.' }
        return performFileAction(req, { openPath: openWithSystem, showItemInFolder: revealInOS })
      }
      case 'host:set-style': {
        const s = args[0]
        if (s === 'classic' || s === 'shading') return this.ports.setStyle('vibes')
        if (s !== 'vibes' && s !== 'neo') throw new Error('Unknown style: choose vibes or neo.')
        return this.ports.setStyle(s)
      }
      case SET_APPEARANCE_CHANNEL: {
        const patch = validateVscodeAppearancePatch(args[0])
        return this.ports.setAppearance ? this.ports.setAppearance(patch) : patch.style !== undefined ? this.ports.setStyle(patch.style) : true
      }
      default: throw new Error(`Unknown channel ${channel}`)
    }
  }

  private async call(method: unknown, params: unknown): Promise<unknown> {
    if (!isAllowedRendererDaemonMethod(method)) throw new Error('invalid rpc method')
    if (params !== undefined && params !== null && (typeof params !== 'object' || Array.isArray(params))) throw new Error('params must be an object')
    const runtime = this.runtime()
    const clean = (params ?? {}) as Record<string, unknown>
    if (method === 'desktop.restartRuntime') {
      if (!runtime.restartRuntime) throw new Error('This runtime connection cannot restart.')
      return runtime.restartRuntime(clean.allow_legacy === true, clean.force === true)
    }
    const result = await runtime.call(method, clean)
    if ((method === 'initialize' || method === 'session.open') && result && typeof result === 'object') {
      const id = (result as { session?: { id?: unknown } }).session?.id
      if (typeof id === 'string' && SESSION_ID.test(id)) { this.session = id; this.ports.memory.set(RESUME_KEY, id) }
    }
    return result
  }

  private remote(action: unknown): unknown {
    if (action === 'status') return { ok: true, machine: null, connected: false, connecting: false, error: '' }
    if (action === 'list') return { ok: true, machines: [] }
    if (action === 'provider-activity') return { ok: true, bound: false }
    throw new Error(this.ports.remoteName
      ? 'This VS Code window already runs on the remote host; Xerxes works there directly.'
      : 'To work on another machine, open its folder with VS Code Remote-SSH; Xerxes runs there.')
  }
}
