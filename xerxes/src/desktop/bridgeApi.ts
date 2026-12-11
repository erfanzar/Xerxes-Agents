// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The `window.xerxes` bridge, independent of how it reaches its host. The
 * desktop's preload runs it over Electron IPC; the VS Code extension runs the
 * same object over the webview message channel, so both shells expose one
 * API with the same validation. Everything crossing is validated and cloned.
 */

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
import { FILE_ACTION_CHANNEL, asFileActionResult, fileActionRequestOf, type FileActionResult } from './fileActionShared.js'
import {
  APPEARANCE_PUSH_CHANNEL,
  SET_APPEARANCE_CHANNEL,
  normalizeVscodeAppearance,
  validateVscodeAppearancePatch,
  type VscodeAppearance,
} from './vscodeAppearanceShared.js'

/** How the bridge reaches its host: request/response by channel, and pushed events. */
export interface BridgeTransport {
  invoke(channel: string, ...args: unknown[]): Promise<unknown>
  /** Subscribe to pushed values on a channel; returns the unsubscribe function. */
  on(channel: string, listener: (value: unknown) => void): () => void
  setZoomFactor(factor: number): void
}

const METHOD = /^[A-Za-z0-9_.]{1,128}$/

const EVENT_CHANNEL = 'daemon:event'
const CALL_CHANNEL = 'daemon:call'
export const SUPERAGENT_CALL_CHANNEL = 'superagent:call'
export const SUPERAGENT_EVENT_CHANNEL = 'superagent:event'
/** Local Mac-only Superagent RPCs allowed over `superagent:call` (never routed to SSH remote daemons). */
export const SUPERAGENT_ALLOWED_METHODS: ReadonlySet<string> = new Set([
  'superagent.open',
  'superagent.send',
  'superagent.cancel',
  'superagent.respond',
  'superagent.config',
  'superagent.list',
  'superagent.control',
  'provider_list',
  'provider_models',
  'provider.list',
  'model.catalog',
])
const WORKSPACE_CHANNEL = 'desktop:choose-workspace'
const USE_WORKSPACE_CHANNEL = 'desktop:use-workspace'
const WORKSPACE_STATE_CHANNEL = 'desktop:workspace'
const NOTIFICATIONS_CHANNEL = 'native:notifications:set'
const NOTIFICATIONS_TEST_CHANNEL = 'native:notifications:test'
const NOTIFICATIONS_STATUS_CHANNEL = 'native:notifications:status'
const NOTIFICATIONS_OPEN_SETTINGS_CHANNEL = 'native:notifications:open-settings'
const TOAST_EVENT_CHANNEL = 'desktop:toast'
const ACTIVATE_TOAST_CHANNEL = 'desktop:activate-toast'
const LOGIN_ITEM_CHANNEL = 'native:login-item:get'
const LOGIN_ITEM_SET_CHANNEL = 'native:login-item:set'
const OPEN_PRESET_PATH_CHANNEL = 'native:preset:open-path'

function cleanParams(params: unknown): Record<string, unknown> {
  if (params === undefined || params === null) return {}
  if (typeof params !== 'object' || Array.isArray(params)) {
    throw new TypeError('params must be an object')
  }
  const out: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(params as Record<string, unknown>)) {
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
    return {
      type,
      payload:
        payload && typeof payload === 'object'
          ? Object.freeze(structuredClone(payload) as Record<string, unknown>)
          : Object.freeze({}),
    }
  } catch {
    return null
  }
}

export function createBridge(transport: BridgeTransport) {
  return {
  /** UI scale: zoom this window's page (0.5–3). */
  setZoomFactor(factor: unknown): void {
    if (typeof factor !== 'number' || !Number.isFinite(factor) || factor < 0.5 || factor > 3) throw new TypeError('invalid zoom factor')
    transport.setZoomFactor(factor)
  },
  getWindowChrome(): Promise<{ trafficLights: boolean }> { return transport.invoke('desktop:window-chrome') as Promise<{ trafficLights: boolean }> },
  onWindowChrome(handler: (state: { trafficLights: boolean }) => void): () => void {
    const listener = (state: unknown) => {
      if (state && typeof state === 'object' && 'trafficLights' in state && typeof state.trafficLights === 'boolean') handler({ trafficLights: state.trafficLights })
    }
    return transport.on('desktop:window-chrome', listener)
  },
  /** Menu commands the main process can only express through the shell. */
  onMenuCommand(handler: (command: string) => void): () => void {
    const listener = (command: unknown) => {
      if (typeof command === 'string' && command && command.length <= 64) handler(command)
    }
    return transport.on('desktop:menu', listener)
  },
  /** A clicked notification: open its task, and an artifact when it names one. */
  onNavigate(handler: (target: { sessionId?: string; panel?: 'docs'; artifactId?: string }) => void): () => void {
    const id = (value: unknown): string | undefined =>
      typeof value === 'string' && /^[A-Za-z0-9_.:-]{1,200}$/.test(value) ? value : undefined
    const listener = (target: unknown) => {
      if (!target || typeof target !== 'object') return
      const raw = target as Record<string, unknown>
      const sessionId = id(raw.sessionId), artifactId = id(raw.artifactId)
      handler({
        ...(sessionId ? { sessionId } : {}),
        ...(raw.panel === 'docs' ? { panel: 'docs' as const } : {}),
        ...(artifactId ? { artifactId } : {}),
      })
    }
    return transport.on('desktop:navigate', listener)
  },
  /** In-app alert toast mirrored from native notifications (clicks jump to the task/artifact). */
  onToast(
    handler: (toast: {
      readonly id: string
      readonly title: string
      readonly body: string
      readonly kind?: 'artifact' | 'attention' | 'finished' | 'stopped' | 'failed'
      readonly surfaceId?: number
      readonly target?: { readonly sessionId?: string; readonly panel?: 'docs'; readonly artifactId?: string }
    }) => void,
  ): () => void {
    const idStr = (value: unknown): string | undefined =>
      typeof value === 'string' && /^[A-Za-z0-9_.:-]{1,200}$/.test(value) ? value : undefined
    const listener = (rawToast: unknown) => {
      if (!rawToast || typeof rawToast !== 'object') return
      const raw = rawToast as Record<string, unknown>
      const id = idStr(raw.id)
      const title = typeof raw.title === 'string' ? raw.title.trim().slice(0, 120) : ''
      const body = typeof raw.body === 'string' ? raw.body.trim().slice(0, 240) : ''
      if (!id || !title) return
      const kind =
        raw.kind === 'artifact' ||
        raw.kind === 'attention' ||
        raw.kind === 'finished' ||
        raw.kind === 'stopped' ||
        raw.kind === 'failed'
          ? raw.kind
          : undefined
      const surfaceId = typeof raw.surfaceId === 'number' && Number.isSafeInteger(raw.surfaceId) ? raw.surfaceId : undefined
      let target: { readonly sessionId?: string; readonly panel?: 'docs'; readonly artifactId?: string } | undefined
      if (raw.target && typeof raw.target === 'object') {
        const rawTarget = raw.target as Record<string, unknown>
        const sessionId = idStr(rawTarget.sessionId)
        const artifactId = idStr(rawTarget.artifactId)
        if (sessionId || artifactId || rawTarget.panel === 'docs') {
          target = {
            ...(sessionId ? { sessionId } : {}),
            ...(rawTarget.panel === 'docs' ? { panel: 'docs' as const } : {}),
            ...(artifactId ? { artifactId } : {}),
          }
        }
      }
      handler({
        id,
        title,
        body,
        ...(kind ? { kind } : {}),
        ...(surfaceId !== undefined ? { surfaceId } : {}),
        ...(target ? { target } : {}),
      })
    }
    return transport.on(TOAST_EVENT_CHANNEL, listener)
  },
  /** Focus the owning workspace view and navigate to a notification toast's task/artifact. */
  activateToast(surfaceId: unknown, target?: unknown): Promise<void> {
    if (surfaceId !== undefined && (!Number.isSafeInteger(surfaceId) || (surfaceId as number) < 0)) {
      return Promise.reject(new TypeError('invalid toast surface id'))
    }
    const cleanTarget = target && typeof target === 'object' ? cleanParams(target) : undefined
    return transport.invoke(ACTIVATE_TOAST_CHANNEL, surfaceId, cleanTarget) as Promise<void>
  },
  getResumeSession(): Promise<string | null> {
    return transport.invoke('desktop:resume') as Promise<string | null>
  },
  getContextScope(): Promise<string> { return transport.invoke('desktop:context-scope') as Promise<string> },
  getContextHost(): Promise<string | null> { return transport.invoke('desktop:context-host') as Promise<string | null> },
  getContexts(): Promise<unknown[]> { return transport.invoke('desktop:contexts') as Promise<unknown[]> },
  activateContext(id: number, sessionId?: string): Promise<void> {
    if (!Number.isSafeInteger(id) || sessionId !== undefined && (typeof sessionId !== 'string' || !/^[a-zA-Z0-9_-]{1,256}$/.test(sessionId))) return Promise.reject(new Error('Invalid workspace context'))
    return transport.invoke('desktop:activate-context', id, sessionId) as Promise<void>
  },
  voice(action: string, params: unknown = {}): Promise<unknown> {
    if (!['check', 'transcribe', 'cancel'].includes(action))
      return Promise.reject(new Error('Unknown dictation action'))
    return transport.invoke('desktop:voice', action, cleanParams(params))
  },
  /** The app's own update: check, install (after the person agrees), skip, dismiss, open-release, state. */
  appUpdate(action: string): Promise<unknown> {
    if (!['state', 'check', 'install', 'skip', 'dismiss', 'open-release'].includes(action)) return Promise.reject(new Error('Unknown update action'))
    return transport.invoke('desktop:app-update', action)
  },
  onAppUpdate(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (state: unknown): void => {
      try { (handler as (state: unknown) => void)(state) } catch { /* a renderer fault must not break the bridge */ }
    }
    return transport.on('desktop:app-update-state', listener)
  },
  /** Fires when an SSH conversation's prompts start or stop running through this computer. */
  onProviderRelay(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (): void => {
      try { (handler as () => void)() } catch { /* a renderer fault must not break the bridge */ }
    }
    return transport.on('desktop:provider-relay', listener)
  },
  remote(action: string, params: unknown = {}): Promise<unknown> {
    if (
      !['list', 'hosts', 'browse', 'save', 'remove', 'connect', 'cancel', 'status', 'provider-setup', 'provider-activity', 'provider-use-local', 'provider-use-host', 'provider-review', 'provider-share', 'provider-revoke', 'provider-accounts', 'provider-bind-review', 'provider-bind', 'provider-activate', 'provider-quota'].includes(action)
    )
      return Promise.reject(new Error('Unknown remote action'))
    return transport.invoke('desktop:remote', action, cleanParams(params))
  },
  accounts(action: unknown, params: unknown = {}): Promise<unknown> {
    if (typeof action !== 'string' || !['list', 'login', 'relogin', 'create-gemini', 'copy-login-link', 'activate', 'usage', 'sync-review', 'sync', 'remove', 'agy-status', 'agy-sync-review', 'agy-sync'].includes(action)) {
      return Promise.reject(new Error('Unknown provider account action'))
    }
    return transport.invoke('desktop:accounts', action, cleanParams(params))
  },
  /** The right panel's Browser tab and the SSH workspace's port forwards. */
  browser(action: unknown, params: unknown = {}): Promise<unknown> {
    if (typeof action !== 'string' || !['state', 'open', 'back', 'forward', 'reload', 'stop', 'bounds', 'external', 'reset', 'ports', 'port-forward', 'unforward'].includes(action)) {
      return Promise.reject(new Error('Unknown browser action'))
    }
    return transport.invoke('desktop:browser', action, cleanParams(params))
  },
  onBrowserState(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    return transport.on('desktop:browser-state', value => {
      if (!value || typeof value !== 'object' || Array.isArray(value)) return
      try { (handler as (state: unknown) => void)(value) } catch { /* a renderer fault must not break the bridge */ }
    })
  },
  onAccountLogin(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    return transport.on('desktop:account-login', value => {
      if (!value || typeof value !== 'object' || Array.isArray(value)) return
      const event = value as Record<string, unknown>
      if (event.type !== 'authorization_url' || typeof event.login_id !== 'string' || typeof event.url !== 'string') return
      try {
        if (new URL(event.url).protocol !== 'https:') return
      } catch { return }
      ;(handler as (event: { type: 'authorization_url'; login_id: string; url: string }) => void)({ type: 'authorization_url', login_id: event.login_id, url: event.url })
    })
  },
  /**
   * The Hub cockpit (Settings → Hub & phone, and the XERXES tab's sign-in). The
   * action is checked here and again in main; results carry no credential.
   */
  hubCockpit(action: unknown, params: unknown = {}): Promise<unknown> {
    if (!isCockpitAction(action)) return Promise.reject(new TypeError('Unknown Hub action'))
    let clean: Record<string, unknown>
    try {
      clean = cleanParams(params)
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)))
    }
    // One channel per action: hub.cockpit.status, hub.cockpit.link, hub.cockpit.pair, ...
    return transport.invoke(COCKPIT_CHANNEL_PREFIX + action, clean)
  },
  /**
   * macOS privacy permissions (Settings → macOS permissions and the startup
   * notice). Only a permission id crosses; main owns every System Settings URL.
   */
  macPermissions(action: unknown, params: unknown = {}): Promise<unknown> {
    if (!isMacPermissionAction(action)) return Promise.reject(new TypeError('Unknown permissions action'))
    let clean: Record<string, unknown>
    try {
      clean = cleanParams(params)
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)))
    }
    return transport.invoke(MAC_PERMISSIONS_CHANNEL_PREFIX + action, clean)
  },
  /** The permissions state after a change (focus re-check, another window's action). */
  onMacPermissions(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (value: unknown): void => {
      const state = asMacPermissionsState(value)
      if (state === undefined) return
      try { (handler as (state: MacPermissionsState) => void)(state) } catch { /* a renderer fault must not break the bridge */ }
    }
    return transport.on(MAC_PERMISSIONS_STATE_EVENT, listener)
  },
  /** Hub health for the "Hub unreachable / not set up" notice. Only an action name and a notice kind cross. */
  hubHealth(action: unknown, params: unknown = {}): Promise<unknown> {
    if (!isHubHealthAction(action)) return Promise.reject(new TypeError('Unknown Hub health action'))
    let clean: Record<string, unknown>
    try {
      clean = cleanParams(params)
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)))
    }
    return transport.invoke(HUB_HEALTH_CHANNEL_PREFIX + action, clean)
  },
  /** The Hub health state after each check (start, focus, re-check, reminder change). */
  onHubHealth(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (value: unknown): void => {
      const state = asHubHealthState(value)
      if (state === undefined) return
      try { (handler as (state: HubHealthState) => void)(state) } catch { /* a renderer fault must not break the bridge */ }
    }
    return transport.on(HUB_HEALTH_STATE_EVENT, listener)
  },
  /** Frames and state changes of the Hub socket that main bridges for this page. */
  onHubSocket(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (value: unknown): void => {
      const event = asHubSocketEvent(value)
      if (event === undefined) return
      try { (handler as (event: HubSocketEvent) => void)(event) } catch { /* a renderer fault must not break the bridge */ }
    }
    return transport.on(COCKPIT_SOCKET_EVENT, listener)
  },
  /** One line of progress while `Link this Mac` runs. */
  onHubProgress(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (value: unknown): void => {
      const progress = asCockpitProgress(value)
      if (progress === undefined) return
      try { (handler as (progress: CockpitProgress) => void)(progress) } catch { /* a renderer fault must not break the bridge */ }
    }
    return transport.on(COCKPIT_PROGRESS_EVENT, listener)
  },
  call<T = Record<string, unknown>>(method: unknown, params?: unknown): Promise<T> {
    if (typeof method !== 'string' || !METHOD.test(method)) {
      return Promise.reject(new TypeError(`invalid rpc method: ${String(method).slice(0, 32)}`))
    }
    let clean: Record<string, unknown>
    try {
      clean = cleanParams(params)
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)))
    }
    return transport.invoke(CALL_CHANNEL, method, clean) as Promise<T>
  },

  onEvent(handler: unknown): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    const listener = (frame: unknown): void => {
      const clean = cleanEvent(frame)
      if (clean) {
        try {
          ;(handler as (event: unknown) => void)(clean)
        } catch {
          // Renderer handler faults must not break the bridge listener.
        }
      }
    }
    return transport.on(EVENT_CHANNEL, listener)
  },

  /** Open a folder independently, preserving the current workspace connection. */
  chooseWorkspace(): Promise<unknown> {
    return transport.invoke(WORKSPACE_CHANNEL) as Promise<unknown>
  },

  getWorkspaceDirectories(): Promise<string[]> {
    return transport.invoke('desktop:workspaces') as Promise<string[]>
  },

  /** Remove a local workspace folder from the remembered sidebar list (never deletes files on disk). */
  removeWorkspace(dir: unknown): Promise<string[]> {
    if (typeof dir !== 'string' || !isAbsolutePath(dir) || /[\x00-\x1f]/.test(dir)) {
      return Promise.reject(new TypeError('invalid workspace dir'))
    }
    return transport.invoke('desktop:remove-workspace', dir) as Promise<string[]>
  },

  /** Re-add a previously removed local workspace folder to the remembered sidebar list (Undo). */
  restoreWorkspace(dir: unknown): Promise<string[]> {
    if (typeof dir !== 'string' || !isAbsolutePath(dir) || /[\x00-\x1f]/.test(dir)) {
      return Promise.reject(new TypeError('invalid workspace dir'))
    }
    return transport.invoke('desktop:restore-workspace', dir) as Promise<string[]>
  },

  openWorkspaceWindow(dir?: unknown, resumeSessionId?: unknown, options?: unknown): Promise<unknown> {
    if (dir !== undefined && (typeof dir !== 'string' || !dir || /[\x00-\x1f]/.test(dir))) return Promise.reject(new TypeError('invalid workspace dir'))
    if (resumeSessionId !== undefined && (typeof resumeSessionId !== 'string' || !resumeSessionId || resumeSessionId.length > 256 || /[\x00-\x1f]/.test(resumeSessionId))) return Promise.reject(new TypeError('invalid session identity'))
    const fresh = options !== null && typeof options === 'object' && (options as { fresh?: unknown }).fresh === true
    const existingOnly = options !== null && typeof options === 'object' && (options as { existingOnly?: unknown }).existingOnly === true
    const preset = options !== null && typeof options === 'object' ? (options as { agentPreset?: unknown }).agentPreset : undefined
    if (preset !== undefined && (typeof preset !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(preset) || !fresh)) return Promise.reject(new TypeError('invalid agent preset'))
    return transport.invoke('desktop:new-window', dir, resumeSessionId, fresh || undefined, existingOnly || undefined, preset) as Promise<unknown>
  },
  /** macOS: blur what is behind the window (native material) or show it clear. */
  setWindowBlur(on: unknown): void {
    if (typeof on !== 'boolean') throw new TypeError('invalid window blur')
    void transport.invoke('desktop:window-blur', on)
  },
  /** A bundled background as a data URL (so its blur can be baked). */
  backgroundData(name: unknown): Promise<string> {
    if (typeof name !== 'string' || !/^backgrounds\/background-\d+\.jpg$/.test(name)) return Promise.reject(new TypeError('invalid background'))
    return transport.invoke('desktop:background-data', name) as Promise<string>
  },
  /** Asked once as the page starts: is another workspace view covering it? */
  isOccluded(): Promise<boolean> {
    return transport.invoke('desktop:occluded') as Promise<boolean>
  },
  /** Whether another workspace view covers this page (the window's base page only). */
  onOccluded(handler: (occluded: boolean) => void): () => void {
    const listener = (occluded: unknown) => { if (typeof occluded === 'boolean') handler(occluded) }
    return transport.on('desktop:occluded', listener)
  },
  /** True once, for a window opened to start a fresh task. */
  startsFresh(): Promise<boolean> {
    return transport.invoke('desktop:starts-fresh') as Promise<boolean>
  },
  /** The agent preset a fresh-task view was opened with (Creator mode mid-turn), once; else null. */
  freshPreset(): Promise<string | null> {
    return transport.invoke('desktop:fresh-preset') as Promise<string | null>
  },

  /** Enter a workspace by absolute folder path (sidebar header click). */
  useWorkspace(dir: unknown, resumeSessionId?: unknown): Promise<unknown> {
    if (typeof dir !== 'string' || !dir)
      return Promise.reject(new TypeError('invalid workspace dir'))
    if (resumeSessionId !== undefined && (typeof resumeSessionId !== 'string' || !resumeSessionId || resumeSessionId.length > 256 || /[\x00-\x1f]/.test(resumeSessionId)))
      return Promise.reject(new TypeError('invalid resume session id'))
    return transport.invoke(USE_WORKSPACE_CHANNEL, dir, resumeSessionId) as Promise<unknown>
  },

  /** The saved workspace folder, or null while the gate is showing. */
  getWorkspace(): Promise<string | null> {
    return transport.invoke(WORKSPACE_STATE_CHANNEL) as Promise<string | null>
  },

  /** Whether the shell pings for needs-input / task-finished moments. */
  setNotifications(on: unknown): Promise<boolean> {
    if (typeof on !== 'boolean')
      return Promise.reject(new TypeError('notifications expects a boolean'))
    return transport.invoke(NOTIFICATIONS_CHANNEL, on) as Promise<boolean>
  },
  /** Trigger a sample OS notification so the user can verify system alert permissions. */
  testNotification(): Promise<boolean> {
    return transport.invoke(NOTIFICATIONS_TEST_CHANNEL) as Promise<boolean>
  },
  /** Read OS notification permission status (e.g. macOS Notification Center allow/banner flags). */
  getNotificationStatus(): Promise<{
    readonly enabled: boolean
    readonly supported: boolean
    readonly os?: {
      readonly permission: 'allowed' | 'disabled' | 'none_style' | 'not_determined' | 'unknown'
      readonly bundleId: string
      readonly alertStyle?: 'banner' | 'alert' | 'none'
      readonly message?: string
    }
  }> {
    return transport.invoke(NOTIFICATIONS_STATUS_CHANNEL) as Promise<{
      readonly enabled: boolean
      readonly supported: boolean
      readonly os?: {
        readonly permission: 'allowed' | 'disabled' | 'none_style' | 'not_determined' | 'unknown'
        readonly bundleId: string
        readonly alertStyle?: 'banner' | 'alert' | 'none'
        readonly message?: string
      }
    }>
  },
  /** Open the OS notification preferences pane so the user can enable banners for Xerxes Agents. */
  openNotificationSettings(): Promise<boolean> {
    return transport.invoke(NOTIFICATIONS_OPEN_SETTINGS_CHANNEL) as Promise<boolean>
  },

  /** Current launch-at-login registration. */
  getLoginItem(): Promise<boolean> {
    return transport.invoke(LOGIN_ITEM_CHANNEL) as Promise<boolean>
  },

  /** Register or unregister the app as a login item; returns the new state. */
  setLoginItem(on: unknown): Promise<boolean> {
    if (typeof on !== 'boolean')
      return Promise.reject(new TypeError('login item expects a boolean'))
    return transport.invoke(LOGIN_ITEM_SET_CHANNEL, on) as Promise<boolean>
  },

  /** VS Code: open a workspace file in the editor, at a line when given. */
  openInEditor(path: unknown, line?: unknown): Promise<boolean> {
    if (typeof path !== 'string' || !path || path.length > 4096 || /[\x00-\x1f]/.test(path)) return Promise.reject(new TypeError('invalid file path'))
    if (line !== undefined && (!Number.isSafeInteger(line) || (line as number) < 1)) return Promise.reject(new TypeError('invalid line'))
    return transport.invoke('host:open-file', path, line) as Promise<boolean>
  },
  /** VS Code: show a file's uncommitted changes in the diff editor. */
  openDiff(path: unknown): Promise<boolean> {
    if (typeof path !== 'string' || !path || path.length > 4096 || /[\x00-\x1f]/.test(path)) return Promise.reject(new TypeError('invalid file path'))
    return transport.invoke('host:open-diff', path) as Promise<boolean>
  },
  /** VS Code: pick workspace files to add as context; workspace-relative paths. */
  pickFiles(): Promise<string[]> { return transport.invoke('host:pick-files') as Promise<string[]> },
  /** VS Code: show the Source Control view. */
  showSourceControl(): Promise<boolean> { return transport.invoke('host:source-control') as Promise<boolean> },
  /** VS Code: save the Style setting (Vibes or Neo); every Xerxes view follows it. */
  setStyle(style: unknown): Promise<boolean> {
    if (style !== 'vibes' && style !== 'neo') return Promise.reject(new TypeError('invalid style'))
    return transport.invoke('host:set-style', style) as Promise<boolean>
  },
  /** VS Code: the Style setting changed (Settings, the palette, or another view). A retired value arrives as Vibes. */
  onStyle(handler: (style: 'vibes' | 'neo') => void): () => void {
    return transport.on('desktop:style', value => {
      if (value === 'neo') handler('neo')
      else if (value === 'vibes' || value === 'classic' || value === 'shading') handler('vibes')
    })
  },
  /** VS Code: save one or more Appearance settings in VS Code user settings; every Xerxes view follows. */
  setAppearance(patch: unknown): Promise<boolean> {
    let clean
    try { clean = validateVscodeAppearancePatch(patch) } catch (error) {
      return Promise.reject(error instanceof Error ? error : new TypeError('invalid appearance patch'))
    }
    return transport.invoke(SET_APPEARANCE_CHANNEL, clean) as Promise<boolean>
  },
  /** VS Code: any Xerxes Appearance setting changed (Settings UI, settings.json, or another view). */
  onAppearance(handler: (appearance: VscodeAppearance) => void): () => void {
    return transport.on(APPEARANCE_PUSH_CHANNEL, value => {
      if (!value || typeof value !== 'object' || Array.isArray(value)) return
      handler(normalizeVscodeAppearance(value))
    })
  },

  /** Open an http, https or mailto link outside the app. The host checks the scheme again. */
  openExternal(url: unknown): Promise<boolean> {
    const clean = externalUrlOf(url)
    if (!clean) return Promise.reject(new TypeError('Only http, https and mailto links can be opened'))
    return transport.invoke(OPEN_EXTERNAL_CHANNEL, clean) as Promise<boolean>
  },
  /** An image file the chat shows, as a data URL; the host validates and reads it. Never rejects. */
  async imageData(request: unknown): Promise<ChatImageResult> {
    const checked = chatImageRequestOf(request)
    if ('error' in checked) return { ok: false, error: checked.error }
    try {
      return asChatImageResult(await transport.invoke(IMAGE_DATA_CHANNEL, chatImageWire(checked)))
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      return { ok: false, error: message.replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '').slice(0, 300) || 'the image could not be read' }
    }
  },

  /** Real workspace favicon / project logo as a bounded `data:` URL, or null if absent. Never rejects. */
  async projectIcon(cwd: unknown): Promise<string | null> {
    if (typeof cwd !== 'string' || !cwd || cwd.length > 4096 || /[\x00-\x1f\x7f]/.test(cwd) || !isAbsolutePath(cwd)) {
      return null
    }
    try {
      return asProjectIconDataUrl(await transport.invoke(PROJECT_ICON_CHANNEL, cwd))
    } catch {
      return null
    }
  },

  /**
   * Open a workspace file in its default app (`open`) or show it in Finder
   * (`reveal`). The host resolves the path inside `cwd` again. Never rejects.
   */
  async fileAction(action: unknown, path: unknown, cwd: unknown): Promise<FileActionResult> {
    const request = fileActionRequestOf({ action, path, cwd })
    if ('error' in request) return { ok: false, error: request.error }
    try {
      return asFileActionResult(await transport.invoke(FILE_ACTION_CHANNEL, { action: request.action, path: request.path, cwd: request.cwd }))
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      return { ok: false, error: message.replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '').slice(0, 300) || 'the file could not be opened' }
    }
  },

  /** Reveal one daemon-resolved user preset directory. Main re-checks containment. */
  openPath(path: unknown): Promise<boolean> {
    if (typeof path !== 'string' || !path)
      return Promise.reject(new TypeError('invalid preset path'))
    return transport.invoke(OPEN_PRESET_PATH_CHANNEL, path) as Promise<boolean>
  },

  /**
   * Call the local Mac daemon's Superagent RPCs (`superagent.*`, `provider.list`,
   * `model.catalog`), even when the active workspace tab is attached to an SSH
   * remote host.
   */
  superagentCall(method: unknown, params?: unknown): Promise<Record<string, unknown>> {
    if (typeof method !== 'string' || !SUPERAGENT_ALLOWED_METHODS.has(method)) {
      return Promise.reject(new TypeError('invalid superagent rpc method'))
    }
    return transport.invoke(SUPERAGENT_CALL_CHANNEL, method, cleanParams(params)) as Promise<Record<string, unknown>>
  },

  /** Subscribe to live `superagent_event` frames from the local Mac daemon. */
  onSuperagentEvent(handler: (event: { type: string; payload: Record<string, unknown> }) => void): () => void {
    if (typeof handler !== 'function') throw new TypeError('handler must be a function')
    return transport.on(SUPERAGENT_EVENT_CHANNEL, frame => {
      const clean = cleanEvent(frame)
      if (clean && clean.type === 'superagent_event') handler(clean)
    })
  },
  }
}

export type XerxesBridgeApi = ReturnType<typeof createBridge>
