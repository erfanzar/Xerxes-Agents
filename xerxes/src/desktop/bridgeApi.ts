// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  COCKPIT_CHANNEL_PREFIX, COCKPIT_PROGRESS_EVENT, COCKPIT_SOCKET_EVENT, asCockpitProgress, asHubSocketEvent, isCockpitAction,
  type CockpitProgress, type HubSocketEvent,
} from './hubShared.js'
import {
  MAC_PERMISSIONS_CHANNEL_PREFIX, MAC_PERMISSIONS_STATE_EVENT, asMacPermissionsState, isMacPermissionAction,
  type MacPermissionsState,
} from './macPermissionsShared.js'
import {
  HUB_HEALTH_CHANNEL_PREFIX, HUB_HEALTH_STATE_EVENT, asHubHealthState, isHubHealthAction,
  type HubHealthState,
} from './hubHealthShared.js'
import {
  IMAGE_DATA_CHANNEL, OPEN_EXTERNAL_CHANNEL, PROJECT_ICON_CHANNEL,
  asChatImageResult, asProjectIconDataUrl, chatImageRequestOf, chatImageWire, externalUrlOf, isAbsolutePath,
  type ChatImageResult,
} from './chatMediaShared.js'
import type { AttachFileResult } from './attachFilesShared.js'
import { FILE_ACTION_CHANNEL, asFileActionResult, fileActionRequestOf, type FileActionResult } from './fileActionShared.js'
import { parseFreshDraft, type FreshDraft } from './freshTask.js'
import { voiceViewOf, type VoiceView } from './voiceView.js'
import { workspaceAction, type WorkspaceAction } from './artemis.js'
import type { AttachmentListener } from './superagentDrop.js'
import {
  APPEARANCE_PUSH_CHANNEL, SET_APPEARANCE_CHANNEL, normalizeVscodeAppearance, validateVscodeAppearancePatch,
  type VscodeAppearance,
} from './vscodeAppearanceShared.js'

export interface BridgeTransport {
  onSuperagentFiles?(listener: AttachmentListener): () => void
  attachFile?(file: File, cwd: string, privateFolders?: readonly string[]): Promise<unknown>
  invoke(channel: string, ...args: unknown[]): Promise<unknown>
  on(channel: string, listener: (value: unknown) => void): () => void
  setZoomFactor(factor: number): void
}

export const SUPERAGENT_CALL_CHANNEL = 'superagent:call'
export const SUPERAGENT_EVENT_CHANNEL = 'superagent:event'
export const SUPERAGENT_ALLOWED_METHODS: ReadonlySet<string> = new Set([
  'superagent.open', 'superagent.send', 'superagent.cancel', 'superagent.respond', 'superagent.config',
  'superagent.preview', 'superagent.discard',
  'superagent.list', 'superagent.control', 'provider_list', 'provider_models', 'provider.list', 'model.catalog',
  'superagent.computer_use',
])

const METHOD = /^[A-Za-z0-9_.]{1,128}$/
const SESSION_RE = /^[a-zA-Z0-9_-]{1,256}$/
const ID_RE = /^[A-Za-z0-9_.:-]{1,200}$/
const VOICE_ACTIONS = new Set([
  'call-prepare', 'call-progress', 'call-view', 'call-synthesize', 'call-phonon', 'call-phonon-stop', 'speaker-check', 'speaker-preview',
  'options', 'check', 'transcribe', 'cancel', 'stream-start', 'stream-audio', 'stream-finish', 'stream-cancel',
  'model-state', 'model-download', 'model-cancel', 'model-remove', 'wake-state', 'wake-recognize', 'screen-look',
  'artemis-local', 'artemis-shortcut', 'artemis-interrupt', 'artemis-ready', 'artemis-voice',
])
const UPDATE_ACTIONS = new Set(['state', 'check', 'install', 'skip', 'dismiss', 'open-release'])
const REMOTE_ACTIONS = new Set([
  'list', 'hosts', 'browse', 'save', 'remove', 'connect', 'cancel', 'status', 'provider-setup', 'provider-activity',
  'provider-use-local', 'provider-use-host', 'provider-review', 'provider-share', 'provider-revoke', 'provider-accounts',
  'provider-bind-review', 'provider-bind', 'provider-activate', 'provider-quota',
])
const ACCOUNT_ACTIONS = new Set([
  'list', 'login', 'relogin', 'create-gemini', 'copy-login-link', 'activate', 'usage',
  'sync-review', 'sync', 'remove', 'agy-status', 'agy-sync-review', 'agy-sync',
])
const BROWSER_ACTIONS = new Set(['state', 'open', 'back', 'forward', 'reload', 'stop', 'bounds', 'external', 'reset', 'ports', 'port-forward', 'unforward'])

interface NavTarget { readonly sessionId?: string; readonly panel?: 'docs' | 'xerxes'; readonly artifactId?: string }
interface ToastPayload {
  readonly id: string; readonly title: string; readonly body: string
  readonly kind?: 'artifact' | 'attention' | 'finished' | 'stopped' | 'failed'
  readonly surfaceId?: number; readonly target?: NavTarget
}
interface NotificationStatus {
  readonly enabled: boolean
  readonly supported: boolean
  readonly os?: {
    readonly permission: 'allowed' | 'disabled' | 'none_style' | 'not_determined' | 'unknown'
    readonly bundleId: string
    readonly alertStyle?: 'banner' | 'alert' | 'none'
    readonly message?: string
  }
}

const isObj = (v: unknown): v is Record<string, unknown> => Boolean(v) && typeof v === 'object' && !Array.isArray(v)
const validId = (v: unknown): string | undefined => typeof v === 'string' && ID_RE.test(v) ? v : undefined
const validPath = (v: unknown): v is string => typeof v === 'string' && v.length > 0 && v.length <= 4096 && !/[\x00-\x1f]/.test(v)
const validResume = (v: unknown): boolean => v === undefined || (typeof v === 'string' && v.length > 0 && v.length <= 256 && !/[\x00-\x1f]/.test(v))

function cleanParams(params: unknown): Record<string, unknown> {
  if (params === undefined || params === null) return {}
  if (!isObj(params)) throw new TypeError('params must be an object')
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(params)) {
    if (!key || key.length > 256) throw new TypeError('invalid param key')
    out[key] = value === undefined ? null : structuredClone(value)
  }
  return out
}

function cleanEvent(frame: unknown): { type: string; payload: Record<string, unknown> } | null {
  if (!frame || typeof frame !== 'object') return null
  const { type, payload } = frame as { type?: unknown; payload?: unknown }
  if (typeof type !== 'string' || !type || type.length > 64) return null
  try {
    return { type, payload: payload && typeof payload === 'object' ? Object.freeze(structuredClone(payload) as Record<string, unknown>) : Object.freeze({}) }
  } catch { return null }
}

function parseNavTarget(raw: unknown): NavTarget | undefined {
  if (!raw || typeof raw !== 'object') return undefined
  const r = raw as Record<string, unknown>
  const sessionId = validId(r.sessionId), artifactId = validId(r.artifactId)
  return { ...(sessionId ? { sessionId } : {}), ...(r.panel === 'docs' ? { panel: 'docs' as const } : r.panel === 'xerxes' ? { panel: 'xerxes' as const } : {}), ...(artifactId ? { artifactId } : {}) }
}

const stripIpcErr = (error: unknown, fallback: string): string =>
  (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '').slice(0, 300) || fallback

function safeOn<T>(transport: BridgeTransport, channel: string, handler: unknown, parse: (v: unknown) => T | undefined, requireFn = true): () => void {
  if (requireFn && typeof handler !== 'function') throw new TypeError('handler must be a function')
  return transport.on(channel, value => {
    const parsed = parse(value)
    if (parsed === undefined) return
    try { (handler as (v: T) => void)(parsed) } catch { /* isolate renderer handler faults */ }
  })
}

function invokePrefixed(transport: BridgeTransport, prefix: string, guard: (a: unknown) => a is string, err: string, action: unknown, params: unknown): Promise<unknown> {
  if (!guard(action)) return Promise.reject(new TypeError(err))
  try { return transport.invoke(prefix + action, cleanParams(params)) }
  catch (error) { return Promise.reject(error instanceof Error ? error : new Error(String(error))) }
}

function invokeAction(transport: BridgeTransport, channel: string, allowed: ReadonlySet<string>, err: string, action: unknown, params: unknown): Promise<unknown> {
  if (typeof action !== 'string' || !allowed.has(action)) return Promise.reject(new Error(err))
  return transport.invoke(channel, action, cleanParams(params))
}

export function createBridge(transport: BridgeTransport) {
  return {
    ...(transport.onSuperagentFiles ? { onSuperagentFiles: transport.onSuperagentFiles } : {}),
    ...(transport.attachFile ? { attachFile: async (file: File, cwd: string, privateFolders?: readonly string[]): Promise<AttachFileResult> => {
      try { return await transport.attachFile!(file, cwd, privateFolders) as AttachFileResult } catch (error) { return { ok: false, error: stripIpcErr(error, 'The file could not be attached.') } }
    } } : {}),
    setZoomFactor(factor: unknown): void {
      if (typeof factor !== 'number' || !Number.isFinite(factor) || factor < 0.5 || factor > 3) throw new TypeError('invalid zoom factor')
      transport.setZoomFactor(factor)
    },
    getWindowChrome: (): Promise<{ trafficLights: boolean }> => transport.invoke('desktop:window-chrome') as Promise<{ trafficLights: boolean }>,
    onWindowChrome: (handler: (state: { trafficLights: boolean }) => void): (() => void) =>
      transport.on('desktop:window-chrome', s => { if (s && typeof s === 'object' && 'trafficLights' in s && typeof s.trafficLights === 'boolean') handler({ trafficLights: s.trafficLights }) }),
    onMenuCommand: (handler: (command: string) => void): (() => void) =>
      transport.on('desktop:menu', c => { if (typeof c === 'string' && c && c.length <= 64) handler(c) }),
    onArtemis: (handler: (command: WorkspaceAction) => void): (() => void) =>
      transport.on('desktop:artemis', value => { const command = workspaceAction(value); if (command) handler(command) }),
    onNavigate: (handler: (target: { sessionId?: string; panel?: 'docs' | 'xerxes'; artifactId?: string }) => void): (() => void) =>
      transport.on('desktop:navigate', v => { const t = parseNavTarget(v); if (t) handler({ ...t }) }),
    onToast: (handler: (toast: ToastPayload) => void): (() => void) =>
      transport.on('desktop:toast', rawToast => {
        if (!rawToast || typeof rawToast !== 'object') return
        const raw = rawToast as Record<string, unknown>
        const id = validId(raw.id), title = typeof raw.title === 'string' ? raw.title.trim().slice(0, 120) : ''
        if (!id || !title) return
        const body = typeof raw.body === 'string' ? raw.body.trim().slice(0, 240) : ''
        const kind = raw.kind === 'artifact' || raw.kind === 'attention' || raw.kind === 'finished' || raw.kind === 'stopped' || raw.kind === 'failed' ? raw.kind : undefined
        const surfaceId = typeof raw.surfaceId === 'number' && Number.isSafeInteger(raw.surfaceId) ? raw.surfaceId : undefined
        const parsed = parseNavTarget(raw.target)
        const target = parsed && (parsed.sessionId || parsed.artifactId || parsed.panel) ? parsed : undefined
        handler({ id, title, body, ...(kind ? { kind } : {}), ...(surfaceId !== undefined ? { surfaceId } : {}), ...(target ? { target } : {}) })
      }),
    activateToast(surfaceId: unknown, target?: unknown): Promise<void> {
      if (surfaceId !== undefined && (!Number.isSafeInteger(surfaceId) || (surfaceId as number) < 0)) return Promise.reject(new TypeError('invalid toast surface id'))
      return transport.invoke('desktop:activate-toast', surfaceId, target && typeof target === 'object' ? cleanParams(target) : undefined) as Promise<void>
    },
    getResumeSession: (): Promise<string | null> => transport.invoke('desktop:resume') as Promise<string | null>,
    getContextScope: (): Promise<string> => transport.invoke('desktop:context-scope') as Promise<string>,
    getContextHost: (): Promise<string | null> => transport.invoke('desktop:context-host') as Promise<string | null>,
    getContexts: (): Promise<unknown[]> => transport.invoke('desktop:contexts') as Promise<unknown[]>,
    activateContext(id: number, sessionId?: string): Promise<void> {
      if (!Number.isSafeInteger(id) || (sessionId !== undefined && (typeof sessionId !== 'string' || !SESSION_RE.test(sessionId)))) {
        return Promise.reject(new Error('Invalid workspace context'))
      }
      return transport.invoke('desktop:activate-context', id, sessionId) as Promise<void>
    },
    voice: (action: string, params: unknown = {}): Promise<unknown> => invokeAction(transport, 'desktop:voice', VOICE_ACTIONS, 'Unknown dictation action', action, params),
    onVoiceView: (handler: (view: VoiceView | null | 'end' | 'show' | 'hands-free' | 'reset-wake') => void) =>
      transport.on('desktop:voice-view', value => handler(value === 'end' || value === 'show' || value === 'hands-free' || value === 'reset-wake' ? value : voiceViewOf(value))),
    appUpdate: (action: string): Promise<unknown> =>
      UPDATE_ACTIONS.has(action) ? transport.invoke('desktop:app-update', action) : Promise.reject(new Error('Unknown update action')),
    onAppUpdate: (handler: unknown): (() => void) => safeOn(transport, 'desktop:app-update-state', handler, v => v),
    onProviderRelay(handler: unknown): () => void {
      if (typeof handler !== 'function') throw new TypeError('handler must be a function')
      return transport.on('desktop:provider-relay', () => { try { (handler as () => void)() } catch { /* isolate */ } })
    },
    remote: (action: string, params: unknown = {}): Promise<unknown> => invokeAction(transport, 'desktop:remote', REMOTE_ACTIONS, 'Unknown remote action', action, params),
    accounts: (action: unknown, params: unknown = {}): Promise<unknown> => invokeAction(transport, 'desktop:accounts', ACCOUNT_ACTIONS, 'Unknown provider account action', action, params),
    browser: (action: unknown, params: unknown = {}): Promise<unknown> => invokeAction(transport, 'desktop:browser', BROWSER_ACTIONS, 'Unknown browser action', action, params),
    onBrowserState: (handler: unknown): (() => void) => safeOn(transport, 'desktop:browser-state', handler, v => (isObj(v) ? v : undefined)),
    onAccountLogin(handler: unknown): () => void {
      if (typeof handler !== 'function') throw new TypeError('handler must be a function')
      return transport.on('desktop:account-login', value => {
        if (!isObj(value) || value.type !== 'authorization_url' || typeof value.login_id !== 'string' || typeof value.url !== 'string') return
        try { if (new URL(value.url).protocol !== 'https:') return } catch { return }
        ;(handler as (event: { type: 'authorization_url'; login_id: string; url: string }) => void)({ type: 'authorization_url', login_id: value.login_id, url: value.url })
      })
    },
    hubCockpit: (action: unknown, params: unknown = {}): Promise<unknown> => invokePrefixed(transport, COCKPIT_CHANNEL_PREFIX, isCockpitAction, 'Unknown Hub action', action, params),
    macPermissions: (action: unknown, params: unknown = {}): Promise<unknown> => invokePrefixed(transport, MAC_PERMISSIONS_CHANNEL_PREFIX, isMacPermissionAction, 'Unknown permissions action', action, params),
    onMacPermissions: (handler: unknown): (() => void) => safeOn<MacPermissionsState>(transport, MAC_PERMISSIONS_STATE_EVENT, handler, asMacPermissionsState),
    hubHealth: (action: unknown, params: unknown = {}): Promise<unknown> => invokePrefixed(transport, HUB_HEALTH_CHANNEL_PREFIX, isHubHealthAction, 'Unknown Hub health action', action, params),
    onHubHealth: (handler: unknown): (() => void) => safeOn<HubHealthState>(transport, HUB_HEALTH_STATE_EVENT, handler, asHubHealthState),
    onHubSocket: (handler: unknown): (() => void) => safeOn<HubSocketEvent>(transport, COCKPIT_SOCKET_EVENT, handler, asHubSocketEvent),
    onHubProgress: (handler: unknown): (() => void) => safeOn<CockpitProgress>(transport, COCKPIT_PROGRESS_EVENT, handler, asCockpitProgress),
    call<T = Record<string, unknown>>(method: unknown, params?: unknown): Promise<T> {
      if (typeof method !== 'string' || !METHOD.test(method)) return Promise.reject(new TypeError(`invalid rpc method: ${String(method).slice(0, 32)}`))
      try { return transport.invoke('daemon:call', method, cleanParams(params)) as Promise<T> }
      catch (error) { return Promise.reject(error instanceof Error ? error : new Error(String(error))) }
    },
    onEvent(handler: unknown): () => void {
      return safeOn(transport, 'daemon:event', handler, f => cleanEvent(f) ?? undefined)
    },
    chooseWorkspace: (): Promise<unknown> => transport.invoke('desktop:choose-workspace'),
    chooseFolder: (): Promise<unknown> => transport.invoke('desktop:choose-folder'),
    getWorkspaceDirectories: (): Promise<string[]> => transport.invoke('desktop:workspaces') as Promise<string[]>,
    removeWorkspace(dir: unknown): Promise<string[]> {
      if (typeof dir !== 'string' || !isAbsolutePath(dir) || /[\x00-\x1f]/.test(dir)) return Promise.reject(new TypeError('invalid workspace dir'))
      return transport.invoke('desktop:remove-workspace', dir) as Promise<string[]>
    },
    restoreWorkspace(dir: unknown): Promise<string[]> {
      if (typeof dir !== 'string' || !isAbsolutePath(dir) || /[\x00-\x1f]/.test(dir)) return Promise.reject(new TypeError('invalid workspace dir'))
      return transport.invoke('desktop:restore-workspace', dir) as Promise<string[]>
    },
    openWorkspaceWindow(dir?: unknown, resumeSessionId?: unknown, options?: unknown): Promise<unknown> {
      if (dir !== undefined && (typeof dir !== 'string' || !dir || /[\x00-\x1f]/.test(dir))) return Promise.reject(new TypeError('invalid workspace dir'))
      if (!validResume(resumeSessionId)) return Promise.reject(new TypeError('invalid session identity'))
      const opt = options !== null && typeof options === 'object' ? (options as Record<string, unknown>) : undefined
      const fresh = opt?.fresh === true, existingOnly = opt?.existingOnly === true, preset = opt?.agentPreset
      if (preset !== undefined && (typeof preset !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(preset) || !fresh)) return Promise.reject(new TypeError('invalid agent preset'))
      const contextId = opt?.contextId
      if (fresh && (resumeSessionId !== undefined || existingOnly)) return Promise.reject(new TypeError('A new task cannot resume a session'))
      if (contextId !== undefined && (!fresh || dir !== undefined || !Number.isSafeInteger(contextId))) return Promise.reject(new TypeError('Invalid workspace context'))
      if (opt?.draft !== undefined && !fresh) return Promise.reject(new TypeError('A draft requires a new task'))
      return transport.invoke('desktop:new-window', dir, resumeSessionId, fresh || undefined, existingOnly || undefined, preset, contextId, opt?.draft)
    },
    setWindowBlur(on: unknown): void {
      if (typeof on !== 'boolean') throw new TypeError('invalid window blur')
      void transport.invoke('desktop:window-blur', on)
    },
    backgroundData(name: unknown): Promise<string> {
      if (typeof name !== 'string' || !/^backgrounds\/background-\d+\.jpg$/.test(name)) return Promise.reject(new TypeError('invalid background'))
      return transport.invoke('desktop:background-data', name) as Promise<string>
    },
    isOccluded: (): Promise<boolean> => transport.invoke('desktop:occluded') as Promise<boolean>,
    onOccluded: (handler: (occluded: boolean) => void): (() => void) => transport.on('desktop:occluded', v => { if (typeof v === 'boolean') handler(v) }),
    startsFresh: (): Promise<boolean> => transport.invoke('desktop:starts-fresh') as Promise<boolean>,
    freshPreset: (): Promise<string | null> => transport.invoke('desktop:fresh-preset') as Promise<string | null>,
    freshDraft: async (): Promise<FreshDraft | null> => {
      const value = await transport.invoke('desktop:fresh-draft')
      return value == null ? null : parseFreshDraft(value)
    },
    useWorkspace(dir: unknown, resumeSessionId?: unknown): Promise<unknown> {
      if (typeof dir !== 'string' || !dir) return Promise.reject(new TypeError('invalid workspace dir'))
      if (!validResume(resumeSessionId)) return Promise.reject(new TypeError('invalid resume session id'))
      return transport.invoke('desktop:use-workspace', dir, resumeSessionId)
    },
    getWorkspace: (): Promise<string | null> => transport.invoke('desktop:workspace') as Promise<string | null>,
    setNotifications(on: unknown): Promise<boolean> {
      if (typeof on !== 'boolean') return Promise.reject(new TypeError('notifications expects a boolean'))
      return transport.invoke('native:notifications:set', on) as Promise<boolean>
    },
    testNotification: (): Promise<boolean> => transport.invoke('native:notifications:test') as Promise<boolean>,
    getNotificationStatus(): Promise<NotificationStatus> { return transport.invoke('native:notifications:status') as Promise<NotificationStatus> },
    openNotificationSettings(): Promise<boolean> { return transport.invoke('native:notifications:open-settings') as Promise<boolean> },
    getLoginItem: (): Promise<boolean> => transport.invoke('native:login-item:get') as Promise<boolean>,
    setLoginItem(on: unknown): Promise<boolean> {
      if (typeof on !== 'boolean') return Promise.reject(new TypeError('login item expects a boolean'))
      return transport.invoke('native:login-item:set', on) as Promise<boolean>
    },
    openInEditor(path: unknown, line?: unknown): Promise<boolean> {
      if (!validPath(path)) return Promise.reject(new TypeError('invalid file path'))
      if (line !== undefined && (!Number.isSafeInteger(line) || (line as number) < 1)) return Promise.reject(new TypeError('invalid line'))
      return transport.invoke('host:open-file', path, line) as Promise<boolean>
    },
    openDiff(path: unknown): Promise<boolean> {
      if (!validPath(path)) return Promise.reject(new TypeError('invalid file path'))
      return transport.invoke('host:open-diff', path) as Promise<boolean>
    },
    pickFiles: (): Promise<string[]> => transport.invoke('host:pick-files') as Promise<string[]>,
    showSourceControl: (): Promise<boolean> => transport.invoke('host:source-control') as Promise<boolean>,
    setStyle(style: unknown): Promise<boolean> {
      if (style !== 'vibes' && style !== 'neo') return Promise.reject(new TypeError('invalid style'))
      return transport.invoke('host:set-style', style) as Promise<boolean>
    },
    onStyle: (handler: (style: 'vibes' | 'neo') => void): (() => void) =>
      transport.on('desktop:style', v => { if (v === 'neo') handler('neo'); else if (v === 'vibes' || v === 'classic' || v === 'shading') handler('vibes') }),
    setAppearance(patch: unknown): Promise<boolean> {
      try { return transport.invoke(SET_APPEARANCE_CHANNEL, validateVscodeAppearancePatch(patch)) as Promise<boolean> }
      catch (error) { return Promise.reject(error instanceof Error ? error : new TypeError('invalid appearance patch')) }
    },
    onAppearance: (handler: (appearance: VscodeAppearance) => void): (() => void) =>
      transport.on(APPEARANCE_PUSH_CHANNEL, v => { if (isObj(v)) handler(normalizeVscodeAppearance(v)) }),
    openExternal(url: unknown): Promise<boolean> {
      const clean = externalUrlOf(url)
      if (!clean) return Promise.reject(new TypeError('Only http, https and mailto links can be opened'))
      return transport.invoke(OPEN_EXTERNAL_CHANNEL, clean) as Promise<boolean>
    },
    async imageData(request: unknown): Promise<ChatImageResult> {
      const checked = chatImageRequestOf(request)
      if ('error' in checked) return { ok: false, error: checked.error }
      try { return asChatImageResult(await transport.invoke(IMAGE_DATA_CHANNEL, chatImageWire(checked))) }
      catch (error) { return { ok: false, error: stripIpcErr(error, 'the image could not be read') } }
    },
    async projectIcon(cwd: unknown): Promise<string | null> {
      if (!validPath(cwd) || /\x7f/.test(cwd) || !isAbsolutePath(cwd)) return null
      try { return asProjectIconDataUrl(await transport.invoke(PROJECT_ICON_CHANNEL, cwd)) } catch { return null }
    },
    async fileAction(action: unknown, path: unknown, cwd: unknown): Promise<FileActionResult> {
      const request = fileActionRequestOf({ action, path, cwd })
      if ('error' in request) return { ok: false, error: request.error }
      try { return asFileActionResult(await transport.invoke(FILE_ACTION_CHANNEL, { action: request.action, path: request.path, cwd: request.cwd })) }
      catch (error) { return { ok: false, error: stripIpcErr(error, 'the file could not be opened') } }
    },
    openPath(path: unknown): Promise<boolean> {
      if (typeof path !== 'string' || !path) return Promise.reject(new TypeError('invalid preset path'))
      return transport.invoke('native:preset:open-path', path) as Promise<boolean>
    },
    superagentCall(method: unknown, params?: unknown): Promise<Record<string, unknown>> {
      if (typeof method !== 'string' || !SUPERAGENT_ALLOWED_METHODS.has(method)) return Promise.reject(new TypeError('invalid superagent rpc method'))
      return transport.invoke(SUPERAGENT_CALL_CHANNEL, method, cleanParams(params)) as Promise<Record<string, unknown>>
    },
    onSuperagentEvent(handler: (event: { type: string; payload: Record<string, unknown> }) => void): () => void {
      if (typeof handler !== 'function') throw new TypeError('handler must be a function')
      return transport.on(SUPERAGENT_EVENT_CHANNEL, frame => { const clean = cleanEvent(frame); if (clean?.type === 'superagent_event') handler(clean) })
    },
  }
}

export type XerxesBridgeApi = ReturnType<typeof createBridge>
