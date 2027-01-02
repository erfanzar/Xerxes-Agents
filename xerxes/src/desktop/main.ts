// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { app, protocol, BrowserWindow, WebContentsView, clipboard, dialog, ipcMain, nativeImage, Notification, powerMonitor, safeStorage, session as electronSession, shell, Menu, screen, systemPreferences, webContents, type IpcMainInvokeEvent } from 'electron'
import { createHash, randomUUID } from 'node:crypto'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { errorMessage, isRecord } from '../core/parse.js'
import { XERXES_VERSION } from '../core/version.js'
import { ATTACH_CHANNEL, type AttachmentResult } from './superagentDrop.js'
import { registerSelection } from './main/superagentSelection.js'
import { artemisIntent, isLookScope } from './artemis.js'
import { collectActivity, type ActivityEndpoint } from './main/artemis.js'
import { installArtemisPanel } from './main/artemisPanel.js'
import { READ_LOOK } from './main/artemisLook.js'
import { createArtemisSession, createVoiceHandoff, type ArtemisPorts } from './main/artemisSession.js'
import { chooseScreenLook } from './main/screenLook.js'
import type { LookScope } from './screenLookShared.js'
import { ProviderAccountRegistry } from '../auth/providerAccountRegistry.js'
import { loadSystemDaemonConfig } from '../daemon/config.js'
import { xerxesHome } from '../daemon/paths.js'
import { isSshTarget, sshDestination } from '../daemon/sshTarget.js'
import { sshFailure } from '../security/sshDiagnostics.js'
import { IMAGE_DATA_CHANNEL, OPEN_EXTERNAL_CHANNEL, PROJECT_ICON_CHANNEL, chatImageRequestOf, externalUrlOf } from './chatMediaShared.js'
import { FILE_ACTION_CHANNEL, fileActionRequestOf } from './fileActionShared.js'
import { HUB_HEALTH_STATE_EVENT } from './hubHealthShared.js'
import { MAC_PERMISSIONS_STATE_EVENT } from './macPermissionsShared.js'
import { voiceCaptionOf, voiceViewOf, type VoiceView } from './voiceView.js'
import { createWakeGate, wakeAllowed } from './main/wakeGate.js'
import { createVoiceOverlay } from './main/voiceOverlay.js'
import { startAppUpdates } from './main/appUpdateController.js'
import { BrowserTab } from './main/browserTab.js'
import { readLocalChatImage, readRemoteChatImage } from './main/chatMedia.js'
import { cleanFolder, contextKey, contextLabel, contextScope, contextSessions, latestSessionIn, sameRemote, sessionsFor, type WorkspaceContext } from './main/contextNavigation.js'
import { DaemonRpc } from './main/daemon.js'
import { performFileAction } from './main/fileActions.js'
import { GlobalProviderAccounts } from './main/globalProviderAccounts.js'
import { createCliRunner } from './main/hubCli.js'
import { createHubCockpit } from './main/hubCockpit.js'
import { registerHubCockpitIpc } from './main/hubCockpitIpc.js'
import { createHubHealth, createNodeHubHealthPort, registerHubHealthIpc } from './main/hubHealth.js'
import { nodeHubHttp } from './main/hubHttp.js'
import { createNodeShareDeps, createShareRegistry, shareRemoteWorkspace, type HubShareDeps, type HubShareHandle } from './main/hubShare.js'
import { connectHubSocket } from './main/hubSocket.js'
import { createHubStorage } from './main/hubStorage.js'
import { detachDaemon, registerDaemonBridge, registerSuperagentBridge } from './main/ipc.js'
import { LiveSpeech } from './main/liveSpeech.js'
import { forkSpeech, LocalSpeech } from './main/localSpeech.js'
import { AGY_TERMS_URL, ensureLocalProviderClis, installLocalAgyCli } from './main/localProviderSetup.js'
import { desktopMachineCommand } from './main/machines.js'
import { macNotificationDelivered, readMacOsNotificationStatus } from './main/macosNotifyStatus.js'
import { createMacPermissions, registerMacPermissionsIpc } from './main/macPermissions.js'
import { electronMacPermissionsPort, startCuaDriverSetup } from './main/macPermissionsPort.js'
import { installPermissionSetup } from './main/permissionSetupWindow.js'
import { autoInstallDisabled } from '../runtime/companionInstall.js'
import { autoSetupCuaDriver, CUA_DRIVER_AUTO_INSTALL_ENV, resolveCuaDriverPath } from '../runtime/cuaDriverConfig.js'
import { notificationDedupKey, shouldNotify, unwrapAttentionEvent, type NotifyDecision, type NotifyTarget } from './main/notify.js'
import { applyChromiumPerformanceSwitches, createIdleCacheTrimmer, pickEvictableBackgroundViews, planStartupSurfaces, setBoundedMapEntry } from './main/perfHygiene.js'
import { localActiveProfile } from './main/profileSync.js'
import { resolveProjectIconDataUrl } from './main/projectFavicon.js'
import { runBunProviderAccountLogin } from './main/providerAccountLogin.js'
import { ProviderAccountDirectory } from './main/providerAccounts.js'
import { DesktopProviderForwarding } from './main/providerForwarding.js'
import { openRemote, remoteTarget, runCaptured, sshOptions, type RemoteConnection, type RemoteTarget } from './main/remote.js'
import { verifyRemoteHost } from './main/remoteHostTrust.js'
import { spawnSecretWriter } from './main/remoteCredentials.js'
import { RemoteNetwork } from './main/remoteNetwork.js'
import { ensureRemoteProviderClis, installRemoteAgyCli } from './main/remoteProviderSetup.js'
import { SharedRemoteTunnelPool } from './main/remoteTunnelPool.js'
import { sanitizeDesktopInheritedEnv, sanitizeTmpdirEnv } from './main/safeTmp.js'
import { SavedHostContexts } from './main/savedHosts.js'
import { SavedLocalContexts } from './main/savedLocal.js'
import { BUILT_IN_ASR, SpeechModelStore, type SpeechModelState } from './main/speechModel.js'
import { NO_CALL_SPEECH, TinyAsr, transcribeCallClip } from './main/tinyAsr.js'
import { SurfaceSession } from './main/surfaceSession.js'
import { appleSpeechRunner, desktopDictation, renderLocalSpeech, voiceOptions } from './main/voice.js'
import { checkSpeaker, desktopPhonon, phononHelperProblem, selectDesktopSpeech } from './main/phonon.js'
import { speakerId, speakerModel } from './main/phononManifest.js'
import { desktopVoiceModels } from './main/voiceModels.js'
import { windowRecovery } from './main/windowRecovery.js'
import { WindowRoutes } from './main/windowRoutes.js'
import { loadWindowLayout, saveWindowLayout, visibleWindowBounds, WindowLayoutRecorder, type SavedWindow } from './main/windowState.js'
import { activateWorkspaceView, freshWorkspaceTarget } from './main/workspaceNavigation.js'
import { packagedBuildId, shouldQuitForUpdate, writeDesktopHealth } from './main/appUpdateQuit.js'
import { parseFreshDraft, type FreshDraft } from './freshTask.js'
import { loadDesktopWorkspace, localDesktopWorkspaces, rememberDesktopWorkspace, removeDesktopWorkspace, saveDesktopWorkspace } from './main/workspaceSettings.js'

sanitizeTmpdirEnv()
sanitizeDesktopInheritedEnv()

const APP_NAME = 'Xerxes Agents', REATTACH_GRACE_MS = 35_000, CONTEXT_READER_TTL_MS = 15_000, NOTIFICATION_DEDUP_MS = 2_500
const MAX_GOAL_PHASE_ENTRIES = 256, MAX_RECENT_NOTIFICATIONS = 128
const here = dirname(fileURLToPath(import.meta.url)), rendererHtml = join(here, 'renderer', 'index.html')
const bundledBun = join(here, '..', 'bun'), bundledRuntime = join(here, '..', 'runtime', 'cli.js')
if (!process.env.XERXES_TUI_BUN_DAEMON && !process.env.XERXES_BUN_DAEMON && existsSync(bundledRuntime)) process.env.XERXES_BUN_DAEMON = bundledRuntime
if (!process.env.XERXES_TUI_BUN && !process.env.XERXES_BUN && existsSync(bundledBun)) process.env.XERXES_BUN = bundledBun
const speechPath = join(here, 'xerxes-speech'), runSpeech = appleSpeechRunner()
const speechHelper = process.platform === 'darwin' && Number.parseInt(process.getSystemVersion(), 10) >= 26 && existsSync(speechPath) ? speechPath : null
const speechWorker = join(here, 'speech', 'worker.js'), tinyAsrPath = join(here, 'xerxes-tinyasr'), builtInAsr = join(here, BUILT_IN_ASR)

protocol.registerSchemesAsPrivileged([{ scheme: 'xerxes-voice', privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true } }])
const callModels = desktopVoiceModels(xerxesHome())

app.setName(APP_NAME); process.title = APP_NAME
if (!app.requestSingleInstanceLock()) app.exit(0)
applyChromiumPerformanceSwitches(app.commandLine)

interface SuperagentRemoteEntry { readonly id: string; readonly label: string; readonly host: string; readonly project_dir: string; readonly socket_path: string }
interface WorkspaceSurface {
  readonly host: BrowserWindow; readonly view: WebContentsView | null; lastActiveAt: number; hasActiveTurn: boolean
  readonly voiceHandoff: ReturnType<typeof createVoiceHandoff>
  readonly remoteActivity: () => ActivityEndpoint | undefined
  readonly isBusy: () => boolean; readonly onHostHidden: (hidden: boolean) => void; readonly suspendBrowser: () => void
}

let localSuperagentDaemon: DaemonRpc | null = null, localContextDaemon: DaemonRpc | null = null, hubShareDeps: HubShareDeps | null = null
let notificationsEnabled = true, unreadNotificationCount = 0, systemSuspendedOrLocked = false, quitting = false
let saveTimer: ReturnType<typeof setTimeout> | undefined, cachedAppIcon: ReturnType<typeof nativeImage.createFromPath> | null | undefined

const superagentRemotesBySurface = new Map<number, SuperagentRemoteEntry>(), goalPhases = new Map<string, string>()
// Reserve the microphone across all desktop windows, including model setup.
let voiceCall: { host: BrowserWindow; owner: number; orb: VoiceView; background: boolean; stop(): void } | undefined
let artemis: ReturnType<typeof installArtemisPanel> | undefined
let permissionSetup: ReturnType<typeof installPermissionSetup> | undefined
let activeLook: AbortController | undefined
let wakeBlockedUntil = 0
let wakeStorageFailed = false
const previewing = new Set<number>()
const activeNotifications = new Set<Electron.Notification>(), recentNotifications = new Map<string, number>(), activeHubShares = new Set<() => void>()
const windowRoutes = new WindowRoutes<IpcMainInvokeEvent>(), registeredChannels = new Set<string>(), cleanupWindows = new Set<() => void>()
const workspaceSurfaces = new Map<number, WorkspaceSurface>(), activeSurfaces = new Map<number, number>()
const contextReaders = new Map<number, () => Promise<WorkspaceContext>>(), surfaceSessions = new Map<number, SurfaceSession>()
/** Moves each open thread of a renamed project to its new folder. */
const projectMovers = new Map<number, (from: string, to: string) => void>()
const viewClosers = new Map<number, () => void>(), occludedSurfaces = new Set<number>(), hiddenWindows = new WeakSet<BrowserWindow>()
const remoteTunnelPool = new SharedRemoteTunnelPool(), verifiedSshTargets = new Set<string>(), remoteProviderSetupStarted = new Set<string>()
const windowStates = new WindowLayoutRecorder()

const micPermission = () => speechHelper ? systemPreferences.getMediaAccessStatus('microphone') : 'denied'
const wakeBlocked = () => quitting || wakeStorageFailed || systemSuspendedOrLocked || !speechHelper || powerMonitor.getSystemIdleState(1) === 'locked'
const wakeGate = createWakeGate(scope => {
  const host = workspaceSurfaces.get(scope.owner)?.host
  if (!host || host.isDestroyed()) return false
  return wakeAllowed(scope, {
    blocked: wakeBlocked() || !!voiceCall || !!previewing.size || Date.now() < wakeBlockedUntil,
    permission: micPermission(), selected: activeSurfaces.get(host.id) === scope.owner,
    foreground: host.isFocused() && host.isVisible() && !isHostWindowHidden(host) ? scope.owner : undefined,
  })
}, owner => webContents.fromId(owner)?.send('desktop:voice-view', 'reset-wake'))
const overlay = createVoiceOverlay(options => new BrowserWindow(options),
  () => screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea,
  join(here, 'orbPreload.js'), join(here, 'renderer', 'orb.html'), () => { if (voiceCall?.background) voiceCall.stop() })
function pauseWake() {
  wakeGate.revoke()
  if (voiceCall?.background) voiceCall.stop()
  overlay.destroy()
}

const workspaceFile = (): string => join(xerxesHome(), 'desktop.json')
const layoutFile = (): string => join(xerxesHome(), 'desktop-windows.json')
const speechModel = new SpeechModelStore({ directory: join(xerxesHome(), 'speech-models') })
const localSpeech = existsSync(speechWorker) ? new LocalSpeech({
  launch: forkSpeech(speechWorker),
  model: async () => {
    if (!await speechModel.ready()) throw new Error('Download the Parakeet speech model in Settings → Voice first.')
    return speechModel.paths[0]!
  },
}) : null
const tinyAsr = existsSync(tinyAsrPath) && existsSync(builtInAsr) ? new TinyAsr({
  helper: tinyAsrPath, builtIn: builtInAsr, directory: join(xerxesHome(), 'speech-models'), systemLanguages: () => app.getPreferredSystemLanguages(),
}) : null
const tinyAsrEngine = tinyAsr ? { tinyasr: (language: string) => tinyAsr.open(language) } : {}
async function speechModelAction(action: string, value: unknown): Promise<SpeechModelState> {
  let model = speechModel
  if (isRecord(value) && value.engine === 'tinyasr') {
    if (!tinyAsr) throw new Error('This build does not include Built-In ASR.')
    const download = tinyAsr.model(value.language)
    if (!download) return tinyAsr.state(value.language)
    model = download
  }
  if (action === 'model-download') model.start()
  else if (action === 'model-cancel') await model.cancel()
  else if (action === 'model-remove') { if (model === speechModel) localSpeech?.stop(); await model.remove() }
  else if (action !== 'model-state') throw new Error('Unknown speech model action')
  return model.state()
}
const loadWorkspace = (): string | null => loadDesktopWorkspace(workspaceFile())
const fetchSessionLists = async (rpc: DaemonRpc) => {
  const [savedRows, liveRows] = await Promise.all([
    rpc.call<Record<string, unknown>>('session.list', { kind: 'main', scope: 'global', limit: 60 }),
    rpc.call<Record<string, unknown>>('session.active_list', { history_limit: 0 }),
  ])
  return { saved: savedRows.sessions, live: liveRows.sessions }
}
const hubShareDepsOf = (): HubShareDeps => (hubShareDeps ??= createNodeShareDeps({ home: xerxesHome(), cli: createCliRunner(process.env, homedir()) }))
const shareWithHub = createShareRegistry(input => shareRemoteWorkspace(hubShareDepsOf(), input))
const savedHostContexts = new SavedHostContexts({ list: () => desktopMachineCommand(join(xerxesHome(), 'machines.json'), 'list') })
const savedLocalContexts = new SavedLocalContexts({
  workspaces: () => localDesktopWorkspaces(workspaceFile()),
  fetchSessions: () => fetchSessionLists((localContextDaemon ??= new DaemonRpc({ projectDir: homedir() }))),
})

const superagentRemoteId = (host: string, projectDir: string): string =>
  `ssh:${host.replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 40) || 'remote'}:${createHash('sha256').update(`${host}:${projectDir}`).digest('hex').slice(0, 12)}`

function syncSuperagentRemotesToLocalDaemon(): void {
  const deduped = new Map<string, SuperagentRemoteEntry>()
  for (const e of superagentRemotesBySurface.values()) deduped.set(e.id, e)
  if (localSuperagentDaemon === null && deduped.size === 0) return
  void getLocalSuperagentDaemon().call('superagent.remotes.sync', { workspaces: [...deduped.values()] }).catch(() => { /* retry on next change */ })
}
function getLocalSuperagentDaemon(): DaemonRpc {
  if (localSuperagentDaemon !== null) return localSuperagentDaemon
  localSuperagentDaemon = new DaemonRpc({ projectDir: homedir(), personalDesktop: true })
  localSuperagentDaemon.onConnection(online => { if (online && superagentRemotesBySurface.size > 0) syncSuperagentRemotesToLocalDaemon() })
  // Owner-confirmed update: quit gracefully only when the journal on disk names this exact transaction.
  localSuperagentDaemon.onEvent((type, payload) => {
    if (type !== 'superagent_event' || payload.kind !== 'app_update' || payload.phase !== 'quitting') return
    // Give renderers a moment to stash drafts (they receive the same event), then quit gracefully.
    void shouldQuitForUpdate(xerxesHome(), payload.transaction).then(ok => { if (ok) setTimeout(() => { persistWindows(); app.quit() }, 1500).unref?.() }).catch(() => undefined)
  })
  if (superagentRemotesBySurface.size > 0) syncSuperagentRemotesToLocalDaemon()
  return localSuperagentDaemon
}
async function followLocalProviders(forwarding: DesktopProviderForwarding): Promise<void> {
  const res = await forwarding.follow()
  if (res.status === 'failed') console.warn(`Could not use this computer's sign-in provider on the SSH host: ${res.reason}`)
}
function appIcon(): ReturnType<typeof nativeImage.createFromPath> | undefined {
  if (cachedAppIcon !== undefined) return cachedAppIcon ?? undefined
  for (const c of [join(here, '..', '..', '..', 'assets', 'logo.png'), join(process.cwd(), 'assets', 'logo.png')]) {
    if (!existsSync(c)) continue
    const img = nativeImage.createFromPath(c)
    if (!img.isEmpty()) return (cachedAppIcon = img)
  }
  return (cachedAppIcon = null) ?? undefined
}
app.on('second-instance', () => {
  void app.whenReady().then(() => {
    const win = BrowserWindow.getFocusedWindow() ?? BrowserWindow.getAllWindows().find(c => !c.isDestroyed() && activeSurfaces.has(c.id)) ?? createWorkspaceWindow(loadWorkspace())
    if (win.isMinimized()) win.restore(); win.show(); win.focus()
  })
})
function clearUnreadNotifications(): void {
  if (unreadNotificationCount === 0) return
  unreadNotificationCount = 0
  if (process.platform === 'darwin') app.dock?.setBadge('')
}
function navigateNotificationTarget(win: BrowserWindow, contents: Electron.WebContents, target: NotifyTarget | undefined, stillBound: () => boolean): void {
  if (win.isDestroyed() || contents.isDestroyed() || !stillBound()) return
  if (win.isMinimized()) win.restore(); win.show(); win.focus(); activateSurface(contents.id)
  if (target && !contents.isDestroyed()) contents.send('desktop:navigate', target)
}
function deliverNotification(win: BrowserWindow, contents: Electron.WebContents, decision: NotifyDecision, stillBound: () => boolean, dedupKey?: string, onResult?: (shown: boolean) => void): boolean {
  if (win.isDestroyed()) return false
  if (dedupKey) {
    const now = Date.now(), prev = recentNotifications.get(dedupKey)
    if (prev !== undefined && now - prev < NOTIFICATION_DEDUP_MS) return false
    setBoundedMapEntry(recentNotifications, dedupKey, now, MAX_RECENT_NOTIFICATIONS)
  }
  if (!win.isFocused()) {
    unreadNotificationCount += 1
    if (process.platform === 'darwin') { app.dock?.setBadge(String(unreadNotificationCount)); app.dock?.bounce(decision.urgent ? 'critical' : 'informational') }
    else win.flashFrame(true)
  }
  let resolved = false
  const finish = (delivered: boolean) => {
    if (resolved) return
    resolved = true
    if (onResult) { onResult(delivered); return }
    if (delivered || !notificationsEnabled || win.isDestroyed() || contents.isDestroyed() || !stillBound()) return
    // Route a missed alert to the visible view. A click returns to the originating task.
    const active = workspaceSurfaces.get(activeSurfaces.get(win.id) ?? -1)
    const visible = active?.view?.webContents ?? win.webContents
    if (!visible.isDestroyed()) visible.send('desktop:toast', {
      id: randomUUID(), title: decision.title, body: decision.body, kind: decision.kind,
      surfaceId: contents.id, target: decision.target,
    })
  }
  if (!Notification.isSupported()) { finish(false); return false }
  try {
    const ping = new Notification({ title: decision.title, body: decision.body, silent: false, ...(process.platform === 'linux' ? { urgency: decision.urgent ? 'critical' : 'normal' } : {}) })
    activeNotifications.add(ping)
    const release = () => { activeNotifications.delete(ping) }
    ping.once('close', release)
    if (process.platform !== 'darwin') ping.once('show', () => finish(true))
    ping.once('failed', (_e, err) => { release(); finish(false); console.warn('[desktop:notify] system notification failed:', err) })
    ping.once('click', () => { release(); finish(true); clearUnreadNotifications(); navigateNotificationTarget(win, contents, decision.target, stillBound) })
    try { ping.show() } catch (error) { release(); throw error }
    // A macOS 'show' event alone does not establish that the alert reached Notification Center.
    if (process.platform === 'darwin') {
      void macNotificationDelivered(ping.id, () => Notification.getHistory()).then(delivered => {
        if (!delivered) release()
        finish(delivered)
      })
    }
    return true
  } catch (error) { finish(false); console.warn('[desktop:notify] could not show notification:', error); return false }
}
function maybeNotify(win: BrowserWindow, contents: Electron.WebContents, type: string, payload: Record<string, unknown>, stillBound: () => boolean, dedupScope = ''): void {
  const unwrapped = unwrapAttentionEvent({ type, payload })
  let previousGoalPhase: string | undefined
  if (unwrapped.type === 'status_update' && typeof unwrapped.payload.goal_phase === 'string') {
    const key = typeof unwrapped.payload.session_id === 'string' ? unwrapped.payload.session_id : ''
    previousGoalPhase = goalPhases.get(key)
    setBoundedMapEntry(goalPhases, key, unwrapped.payload.goal_phase, MAX_GOAL_PHASE_ENTRIES)
  }
  if (win.isDestroyed()) return
  const decision = shouldNotify({ type, payload }, { enabled: notificationsEnabled, anyWindowFocused: win.isFocused() }, previousGoalPhase)
  if (decision) deliverNotification(win, contents, decision, stillBound, `${dedupScope}:${notificationDedupKey({ type, payload }, decision)}`)
}
const pickWorkspace = async (title = 'Choose a workspace folder', defaultPath = homedir()): Promise<string | null> => {
  const res = await dialog.showOpenDialog({ title, message: title, defaultPath, properties: ['openDirectory', 'createDirectory'] })
  return res.canceled || !res.filePaths[0] ? null : res.filePaths[0]
}
const sharedWebPreferences = () => ({
  contextIsolation: true, backgroundThrottling: false, nodeIntegration: false, sandbox: true,
  spellcheck: false, enableWebSQL: false, webviewTag: false, preload: join(here, 'preload.js'),
})
function lockDownContents(contents: Electron.WebContents): void {
  contents.setWindowOpenHandler(({ url }) => { void shell.openExternal(url); return { action: 'deny' } })
  contents.on('will-navigate', event => event.preventDefault())
  // Sandboxed previews may run scripts, but cannot leave the offline frame
  // through links, a meta refresh or an assignment to window.location.
  contents.on('will-frame-navigate', event => {
    if (!event.isMainFrame && !/^(?:blob:|about:(?:blank|srcdoc)$)/i.test(event.url)) event.preventDefault()
  })
}
function createWindow(saved?: SavedWindow): BrowserWindow {
  const windowIcon = process.platform === 'darwin' ? undefined : appIcon()
  const win = new BrowserWindow({
    title: APP_NAME, width: 1560, height: 980, minWidth: 760, minHeight: 560,
    ...(saved ? visibleWindowBounds(saved.bounds, screen.getAllDisplays().map(d => d.workArea)) : {}),
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default', trafficLightPosition: { x: 16, y: 19 },
    ...(windowIcon ? { icon: windowIcon } : {}),
    backgroundColor: process.platform === 'darwin' ? '#00000000' : '#000000',
    ...(process.platform === 'darwin' ? { vibrancy: 'under-window' as const, visualEffectState: 'active' as const } : {}),
    show: false, webPreferences: sharedWebPreferences(),
  })
  win.once('ready-to-show', () => { if (saved?.maximized) win.maximize(); if (saved?.fullscreen) win.setFullScreen(true); win.show() })
  void win.loadFile(rendererHtml).catch(error => console.error('Desktop page load failed:', error))
  lockDownContents(win.webContents)
  win.on('page-title-updated', event => event.preventDefault())
  return win
}
function ensureRemoteProviderClisInBackground(machine: RemoteTarget): void {
  if (remoteProviderSetupStarted.has(machine.target)) return
  remoteProviderSetupStarted.add(machine.target)
  const controller = new AbortController()
  void ensureRemoteProviderClis(machine, controller.signal, undefined, { includeAgy: false }).catch(error => {
    remoteProviderSetupStarted.delete(machine.target)
    console.warn(`Provider CLI setup failed on ${machine.alias}: ${errorMessage(error)}`)
  })
}
function resultHasExternalAcp(result: unknown): boolean {
  if (!isRecord(result)) return false
  const sess = isRecord(result.session) ? result.session : undefined
  const check = (b: unknown): boolean => isRecord(b) && ((b.connected === true && b.transport !== 'native') || (typeof b.agent_id === 'string' && b.agent_id !== '' && b.agent_id !== 'xerxes' && b.transport !== 'native'))
  return check(result.acp_binding) || check(result.saved_acp_binding) || check(sess?.acp_binding) || check(sess?.saved_acp_binding)
}
const openContextRemotes = (host?: BrowserWindow): RemoteTarget[] =>
  [...workspaceSurfaces].flatMap(([id, s]) => (!host || s.host === host) && windowStates.get(id)?.().remote ? [windowStates.get(id)!().remote!] : [])
const isHostWindowHidden = (host: BrowserWindow): boolean => systemSuspendedOrLocked || host.isDestroyed() || host.isMinimized() || hiddenWindows.has(host)
const isAppInteractive = (): boolean => !systemSuspendedOrLocked && BrowserWindow.getAllWindows().some(w => !w.isDestroyed() && activeSurfaces.has(w.id) && !w.isMinimized() && !hiddenWindows.has(w))
const hasFocusedWindow = (): boolean => !systemSuspendedOrLocked && BrowserWindow.getAllWindows().some(w => !w.isDestroyed() && !w.isMinimized() && !hiddenWindows.has(w) && w.isFocused())
const workspaceWebContents = (): Electron.WebContents[] =>
  [...workspaceSurfaces.values()].map(s => s.view?.webContents ?? s.host.webContents).filter(c => !c.isDestroyed())
const cacheTrimmer = createIdleCacheTrimmer({
  trim: async () => { await Promise.allSettled([electronSession.defaultSession.clearCache(), electronSession.defaultSession.clearCodeCaches({})]) },
})
const syncCacheTrimState = (): void => { if (isAppInteractive()) cacheTrimmer.markForeground(); else cacheTrimmer.markBackground() }
function syncWindowVisibility(host: BrowserWindow, forceNotify = false): void {
  if (host.isDestroyed()) return
  const activeId = activeSurfaces.get(host.id), hostHidden = isHostWindowHidden(host)
  const call = voiceCall?.host === host ? voiceCall : undefined
  for (const [otherId, other] of workspaceSurfaces) {
    if (other.host !== host) continue
    const isActive = otherId === activeId, occluded = !isActive, wasOccluded = occludedSurfaces.has(otherId)
    if (occluded) occludedSurfaces.add(otherId); else occludedSurfaces.delete(otherId)
    other.view?.setVisible(isActive)
    const target = other.view?.webContents ?? other.host.webContents
    if (!target.isDestroyed()) {
      target.setBackgroundThrottling(occluded && otherId !== call?.owner)
      if (isActive && otherId !== voiceCall?.owner) target.send('desktop:voice-view', voiceCall?.background ? 'hands-free' : call?.orb ?? null)
      if (forceNotify || occluded !== wasOccluded) target.send('desktop:occluded', occluded)
    }
    other.onHostHidden(hostHidden || occluded)
  }
  syncCacheTrimState()
}
const syncAllWindowVisibility = (): void => { for (const win of BrowserWindow.getAllWindows()) if (!win.isDestroyed()) syncWindowVisibility(win); syncCacheTrimState() }
// Do not touch workspace visibility, selection or focus on a hands-free transition.
function notifyHandsFree(owner: number, active: boolean) {
  for (const id of activeSurfaces.values()) {
    if (id !== owner) webContents.fromId(id)?.send('desktop:voice-view', active ? 'hands-free' : null)
  }
  if (!active && occludedSurfaces.has(owner)) webContents.fromId(owner)?.setBackgroundThrottling(true)
}
function evictBackgroundViews(host?: BrowserWindow): void {
  if (quitting) return
  const now = Date.now()
  for (const win of host ? [host] : BrowserWindow.getAllWindows()) {
    if (win.isDestroyed()) continue
    const activeId = activeSurfaces.get(win.id)
    const candidates = [...workspaceSurfaces].filter(([, s]) => s.host === win).map(([id, s]) => ({
      id, isBasePage: s.view === null, isActive: id === activeId, hasActiveTurn: s.hasActiveTurn, isBusy: s.isBusy(), lastActiveAt: s.lastActiveAt,
    }))
    for (const victimId of pickEvictableBackgroundViews(candidates, now)) viewClosers.get(victimId)?.()
  }
}
function activateSurface(id: number): void {
  const surface = workspaceSurfaces.get(id)
  if (!surface || surface.host.isDestroyed()) return
  surface.lastActiveAt = Date.now(); activeSurfaces.set(surface.host.id, id); windowStates.used(id)
  wakeGate.recheck()
  if (surface.view) surface.host.contentView.addChildView(surface.view)
  syncWindowVisibility(surface.host, true)
  const contents = surface.view?.webContents ?? surface.host.webContents
  if (!contents.isDestroyed()) contents.focus()
  const state = windowStates.get(id)?.()
  surface.host.setTitle(state?.remote ? `${state.remote.alias} · ${basename(state.remote.workspacePath)} — ${APP_NAME}` : state?.workspace ? `${basename(state.workspace)} — ${APP_NAME}` : APP_NAME)
  evictBackgroundViews(surface.host); scheduleWindowSave()
}
function persistWindows(): void {
  if (saveTimer) clearTimeout(saveTimer); saveTimer = undefined
  try { saveWindowLayout(layoutFile(), windowStates.rows()) } catch (error) { console.error('Could not save desktop windows:', error) }
}
function scheduleWindowSave(): void {
  if (quitting) return
  if (saveTimer) clearTimeout(saveTimer)
  saveTimer = setTimeout(persistWindows, 250)
}
function showTask(id: number, sessionId: string): void {
  const surface = workspaceSurfaces.get(id), contents = surface?.view?.webContents ?? surface?.host.webContents
  if (contents && !contents.isDestroyed()) contents.send('desktop:navigate', { sessionId })
}
function openWorkspaceView(host: BrowserWindow, directory: string, sessionId?: string): void {
  const views = [...workspaceSurfaces].flatMap(([id, surface]) => {
    const state = windowStates.get(id)?.()
    return state && surface.host === host ? [{ ...state, cwd: surfaceSessions.get(id)?.cwd ?? null, isDestroyed: () => host.isDestroyed(),
      isMinimized: () => host.isMinimized(), restore: () => host.restore(), show: () => host.show(),
      focus: () => {
        if (!sessionId) {
          try { saveDesktopWorkspace(workspaceFile(), directory) } catch (e) { console.error('Could not update recent workspaces:', errorMessage(e)) }
        }
        host.focus(); activateSurface(id); if (sessionId) showTask(id, sessionId)
      } }] : []
  })
  if (!activateWorkspaceView(views, directory, sessionId)) createWorkspaceWindow(directory, undefined, sessionId, host)
}
function closeActiveSurface(): void {
  const win = BrowserWindow.getFocusedWindow()
  if (!win) return
  const active = activeSurfaces.get(win.id), close = active === undefined ? undefined : viewClosers.get(active)
  if (!close) { win.close(); return }
  close()
  const remaining = [...workspaceSurfaces].filter(([, s]) => s.host === win).map(([id]) => id)
  const next = windowStates.mostRecent(remaining) ?? remaining[0]
  if (next !== undefined) activateSurface(next)
}
function matchesRemoteSurface(id: number, state: ReturnType<NonNullable<ReturnType<typeof windowStates.get>>> | undefined, machine: RemoteTarget): boolean {
  if (!state?.remote) return false
  if (sameRemote(state.remote, machine)) return true
  const resolvedCwd = surfaceSessions.get(id)?.cwd
  return Boolean(state.remote.target === machine.target && resolvedCwd && cleanFolder(resolvedCwd) === cleanFolder(machine.workspacePath))
}
function remoteViewOf(host: BrowserWindow, machine: RemoteTarget, sessionId?: string, options?: { readonly reuseIdle?: boolean }): number | undefined {
  for (const [id, surface] of workspaceSurfaces) {
    const state = windowStates.get(id)?.()
    if (surface.host === host && matchesRemoteSurface(id, state, machine) && (!sessionId || state?.sessionId === sessionId)) return id
  }
  if (options?.reuseIdle && sessionId) {
    let bestIdle: { id: number; lastActiveAt: number } | undefined
    for (const [id, surface] of workspaceSurfaces) {
      if (surface.host !== host || surface.hasActiveTurn || surface.isBusy() || !matchesRemoteSurface(id, windowStates.get(id)?.(), machine)) continue
      if (!bestIdle || surface.lastActiveAt > bestIdle.lastActiveAt) bestIdle = { id, lastActiveAt: surface.lastActiveAt }
    }
    if (bestIdle) return bestIdle.id
  }
  return undefined
}
function openRemoteView(host: BrowserWindow, machine: RemoteTarget, sessionId?: string): void {
  const existing = remoteViewOf(host, machine, sessionId, { reuseIdle: true })
  if (existing !== undefined) { activateSurface(existing); if (sessionId) showTask(existing, sessionId); return }
  createWorkspaceWindow(null, { workspace: null, remote: machine, sessionId: sessionId ?? null, bounds: host.getNormalBounds(), maximized: host.isMaximized(), fullscreen: host.isFullScreen() }, undefined, host)
}

const isValidDir = (v: unknown): v is string => typeof v === 'string' && isAbsolute(v) && !/[\x00-\x1f]/.test(v)
const isValidSession = (v: unknown): boolean => v === undefined || (typeof v === 'string' && v.length > 0 && v.length <= 256 && !/[\x00-\x1f]/.test(v))

const launcherBlocked = () => quitting || systemSuspendedOrLocked || powerMonitor.getSystemIdleState(1) === 'locked'
const liveSessions = async (rpc: DaemonRpc) => (await rpc.call('session.active_list', { history_limit: 0 })).sessions
const discardLook = async (id: string) => { await getLocalSuperagentDaemon().call('superagent.discard', { id }) }

async function captureLook(scope: LookScope, signal: AbortSignal): Promise<string> {
  if (activeLook || launcherBlocked()) throw new Error('Screen sharing is unavailable. Close any open preview first.')
  if (process.platform === 'darwin' && systemPreferences.getMediaAccessStatus('screen') !== 'granted') {
    throw new Error('Allow Screen Recording in macOS settings, then relaunch Xerxes.')
  }
  const controller = activeLook = new AbortController(), abort = () => controller.abort()
  signal.addEventListener('abort', abort, { once: true })
  const check = () => { signal.throwIfAborted(); controller.signal.throwIfAborted(); if (launcherBlocked()) throw new Error('Screen sharing stopped') }
  try {
    check()
    const daemon = getLocalSuperagentDaemon()
    const { config, screen_ticket } = await daemon.call('superagent.open', { summary_only: true, screen_preview: true })
    if (!isRecord(config) || typeof config.profile !== 'string' || typeof config.model !== 'string' || typeof screen_ticket !== 'string') {
      throw new Error('Choose a model in Superagent before sharing a screenshot. Use a matching Desktop and daemon.')
    }
    check()
    const bytes = await chooseScreenLook({ scope, signal: controller.signal, destination: `Superagent · ${config.model} on ${config.profile}`,
      preload: join(here, 'screenLookPreload.js'), html: join(here, 'renderer', 'screenLook.html') })
    check()
    const result = await registerSelection(xerxesHome(), bytes, 'png', path => {
      check()
      return daemon.call<AttachmentResult>('superagent.attach', { path, screen: true, screen_ticket })
    })
    if (!result.ok) throw new Error(result.error)
    try { check(); return result.attachment.id }
    catch (error) { await discardLook(result.attachment.id); throw error }
  } finally { signal.removeEventListener('abort', abort); if (activeLook === controller) activeLook = undefined }
}

function artemisPorts(dismiss: () => void, voiceOwner?: number): ArtemisPorts {
  // Pin to one surface on invocation. A later focus change must not retarget Stop.
  const owner = voiceOwner ?? windowStates.mostRecent([...activeSurfaces.values()])
  const surface = owner === undefined ? undefined : workspaceSurfaces.get(owner)
  const host = surface?.host
  function reveal() {
    if (launcherBlocked() || !host || host.isDestroyed() || owner === undefined || workspaceSurfaces.get(owner) !== surface) throw new Error('Open a Xerxes window and try again')
    dismiss()
    if (host.isMinimized()) host.restore()
    host.show(); host.focus(); activateSurface(owner)
    return host
  }
  const workspace: ArtemisPorts['workspace'] = command => {
    const window = reveal(), target = surface?.view?.webContents ?? window.webContents
    target.send('desktop:artemis', command)
  }
  return {
    activity() {
      const endpoints: ActivityEndpoint[] = [{ scope: 'local', label: 'Local', read: () => liveSessions(localContextDaemon ??= new DaemonRpc({ projectDir: homedir() })) }]
      for (const s of workspaceSurfaces.values()) { const endpoint = s.remoteActivity(); if (endpoint) endpoints.push(endpoint) }
      return collectActivity(endpoints, () => getLocalSuperagentDaemon().call('superagent.open', { summary_only: true }))
    },
    currentTask: () => owner !== undefined && host && !host.isDestroyed() && activeSurfaces.get(host.id) === owner ? surfaceSessions.get(owner)?.current ?? null : null,
    workspace,
    async startVoice(signal) {
      if (!surface || !host || host.isDestroyed() || launcherBlocked()) throw new Error('Open a Xerxes window and try again')
      if (voiceCall) throw new Error('End the other voice call first')
      const target = surface.view?.webContents ?? host.webContents
      await surface.voiceHandoff.request(signal, requestId => target.send('desktop:artemis', { kind: 'voice', requestId }))
      reveal()
    },
    open(task) {
      if (task.scope === 'superagent') { workspace({ kind: 'navigate', page: 'superagent' }); return }
      if (task.scope === 'local') { openWorkspaceView(reveal(), task.cwd, task.id); return }
      const remote = openContextRemotes().find(machine => contextScope(machine) === task.scope)
      if (!remote) throw new Error('SSH connection changed. Refresh the task list.')
      openRemoteView(reveal(), { ...remote, workspacePath: task.cwd }, task.id)
    },
    capture: captureLook, discard: discardLook,
    async send(text, shot, messageId) {
      if (launcherBlocked() || !host || host.isDestroyed()) throw new Error('Open Xerxes before sending a request')
      const result = await getLocalSuperagentDaemon().call('superagent.send', { text, message_id: messageId, ...(shot ? { attachment_ids: [shot] } : {}) })
      if (result.accepted !== true) throw new Error(typeof result.error === 'string' ? result.error : 'Check Superagent before trying again')
    },
    async stop(messageId) {
      if (!messageId) activeLook?.abort()
      return (await getLocalSuperagentDaemon().call('superagent.cancel', messageId ? { message_id: messageId } : {})).cancelled === true
    },
  }
}

function createWorkspaceWindow(initialWorkspace: string | null = null, saved?: SavedWindow, initialSessionId?: string, host?: BrowserWindow, fresh?: { preset: string | undefined; draft: FreshDraft | null }): BrowserWindow {
  let daemon: DaemonRpc | null = null, remote: RemoteConnection | null = null, remoteMachine: RemoteTarget | null = null
  let settingsDaemon: DaemonRpc | undefined
  let remoteAttempt: AbortController | null = null, remoteError = ''
  let hubShare: HubShareHandle | null = null, hubShareRefresher: (() => void) | null = null
  let providerForwarding: DesktopProviderForwarding | null = null, localProviderDaemon: DaemonRpc | null = null
  let accountDirectory: ProviderAccountDirectory | null = null, globalAccounts: GlobalProviderAccounts | null = null
  let globalAccountsTarget: string | undefined, remoteNetwork: RemoteNetwork | null = null, browserTab: BrowserTab | null = null
  let selectedWorkspace: string | null = null, voiceRequest: AbortController | null = null
  let offlineTurnClearTimer: ReturnType<typeof setTimeout> | undefined
  let cachedSessions: WorkspaceContext['sessions'] = [], lastSessionsFetchedAt = 0, pendingSessions: Promise<void> | undefined
  const session = new SurfaceSession(initialSessionId ?? saved?.sessionId ?? null)
  const liveSpeech = new LiveSpeech()

  if (initialWorkspace) { try { saveDesktopWorkspace(workspaceFile(), initialWorkspace) } catch (e) { console.error('Could not record the workspace in recents:', errorMessage(e)) } }
  const window = host ?? createWindow(saved), view = host ? new WebContentsView({ webPreferences: sharedWebPreferences() }) : null
  const contents = view?.webContents ?? window.webContents, id = contents.id
  const localSiblings = () => {
    if (remote || remoteMachine || remoteAttempt || !selectedWorkspace) return []
    return [...surfaceSessions].filter(([other]) => {
      if (other === id || workspaceSurfaces.get(other)?.host !== window) return false
      const state = windowStates.get(other)?.()
      return state?.workspace && !state.remote
    })
  }

  const stopHubShare = () => {
    if (hubShareRefresher) { activeHubShares.delete(hubShareRefresher); hubShareRefresher = null }
    void hubShare?.close(); hubShare = null
    if (superagentRemotesBySurface.delete(id)) syncSuperagentRemotesToLocalDaemon()
  }
  const startHubShare = (label: string, socketPath: string, projectDir?: string) => {
    stopHubShare(); hubShare = shareWithHub({ label, localSocket: socketPath })
    hubShareRefresher = () => startHubShare(label, socketPath, projectDir); activeHubShares.add(hubShareRefresher)
    if (projectDir) {
      superagentRemotesBySurface.set(id, { id: superagentRemoteId(label, projectDir), label: `${basename(projectDir) || projectDir} (ssh: ${label})`, host: label, project_dir: projectDir, socket_path: socketPath })
      syncSuperagentRemotesToLocalDaemon()
    }
  }
  const networkOf = (): RemoteNetwork | null => remoteMachine ? (remoteNetwork ??= new RemoteNetwork(remoteMachine)) : null
  const closeProviderForwarding = () => {
    browserTab?.reset(); remoteNetwork?.close(); remoteNetwork = null; accountDirectory = null; globalAccounts = null; globalAccountsTarget = undefined
    void providerForwarding?.disconnect(); providerForwarding = null; localProviderDaemon?.dispose(); localProviderDaemon = null
  }
  const accountCenter = () => {
    const target = remoteMachine?.target
    if (!globalAccounts || globalAccountsTarget !== target) {
      globalAccountsTarget = target
      globalAccounts = new GlobalProviderAccounts(
        new ProviderAccountRegistry(), remoteMachine ?? undefined,
        (method, args) => { if (!daemon) throw new Error('The workspace is not connected'); return daemon.call(method, args) },
        async (_method, args, onAuthorizationUrl) => {
          const accountId = args?.account_id
          if (typeof accountId !== 'string' || !accountId) throw new Error('An account id is required')
          // Login is a standalone Bun helper: an app relaunch may leave an older
          // daemon running which does not know provider_account.login yet.
          await runBunProviderAccountLogin(accountId, { onAuthorizationUrl })
          return { ok: true }
        },
      )
    }
    return globalAccounts
  }
  if (view) {
    view.setBackgroundColor(process.platform === 'darwin' ? '#00000000' : '#181b23')
    const fit = () => { if (!window.isDestroyed()) { const [width, height] = window.getContentSize(); view.setBounds({ x: 0, y: 0, width: width!, height: height! }) } }
    window.contentView.addChildView(view); fit(); window.on('resize', fit); contents.once('destroyed', () => window.removeListener('resize', fit))
    lockDownContents(contents); void contents.loadFile(rendererHtml).catch(e => console.error('Workspace view failed:', e))
  }
  const recover = windowRecovery({
    closed: () => window.isDestroyed(),
    prompt: async detail => {
      window.show()
      return (await dialog.showMessageBox(window, {
        type: 'error', message: 'The workspace view stopped responding',
        detail: `${detail}\n\nReload this view to reconnect to your session. Running work stays in the daemon.`,
        buttons: ['Reload view', 'Cancel'], defaultId: 0, cancelId: 1,
      })).response === 0
    },
    reload: async () => { await contents.loadFile(rendererHtml); if (!window.isDestroyed()) { window.show(); window.focus(); contents.focus() } },
    report: error => console.error('Desktop recovery failed:', error),
  })
  const phononPath = join(here, 'xerxes-phonon')
  // Re-checked per speaker: a missing, non-file or non-executable helper reports why instead of looking ready.
  const makeSpeaker = (key?: string) => {
    const problem = phononHelperProblem(phononPath)
    return desktopPhonon(problem ? null : phononPath, xerxesHome(), undefined, key, problem)
  }
  let phonon = makeSpeaker(), preview: typeof phonon | undefined, switching: typeof phonon | undefined
  let voiceEpoch = 0, callSpeech = new AbortController()
  let backgroundCheck: ReturnType<typeof setInterval> | undefined
  let renderingSpeech = false
  let voiceCommands: ReturnType<typeof createArtemisSession> | undefined, voiceLook: AbortController | undefined
  const closeVoice = () => {
    voiceLook?.abort(); voiceCommands?.close(); voiceCommands = undefined
    clearInterval(backgroundCheck); wakeGate.release(id)
    callSpeech.abort(); callSpeech = new AbortController()
    voiceEpoch++; callModels.cancel(id); phonon.close(); preview?.close(); switching?.close()
    if (voiceCall?.owner === id) {
      const { background } = voiceCall
      wakeBlockedUntil = Date.now() + 1200
      voiceCall = undefined
      if (background) { overlay.dismiss(); notifyHandsFree(id, false) }
      else syncWindowVisibility(window)
    }
  }
  const voiceHandoff = createVoiceHandoff()
  contents.on('did-start-loading', () => { voiceHandoff.reset(); closeVoice() })
  contents.on('render-process-gone', (_e, d) => { voiceHandoff.reset(); closeVoice(); liveSpeech.cancel(); voiceRequest?.abort(); if (d.reason !== 'clean-exit') void recover(`Renderer exited: ${d.reason} (code ${d.exitCode}).`) })
  contents.on('did-fail-load', (_e, code, desc, _u, mainFrame) => { if (mainFrame && code !== -3) void recover(`Page load failed: ${desc} (${code}).`) })
  const surfaceRecord: WorkspaceSurface = {
    host: window, view, voiceHandoff, lastActiveAt: Date.now(), hasActiveTurn: false,
    remoteActivity: () => {
      const machine = remoteMachine ?? (selectedWorkspace ? null : saved?.remote), rpc = daemon
      if (!machine) return undefined
      return { scope: contextScope(machine), label: machine.alias, async read() {
        if (!rpc?.online || !remote || remoteMachine !== machine) throw new Error('SSH workspace offline')
        const rows = await liveSessions(rpc)
        if (daemon !== rpc || remoteMachine !== machine) throw new Error('SSH workspace changed')
        return rows
      } }
    },
    isBusy: () => Boolean(session.factoryStatus === 'working' || voiceCall?.owner === id || remoteAttempt || voiceRequest || liveSpeech.busy || providerForwarding?.hasActiveGrants()),
    onHostHidden: hidden => { browserTab?.setHostHidden(hidden) }, suspendBrowser: () => { browserTab?.suspend() },
  }
  workspaceSurfaces.set(id, surfaceRecord); surfaceSessions.set(id, session); activateSurface(id)

  const attach = (next?: DaemonRpc) => {
    settingsDaemon?.dispose(); settingsDaemon = undefined
    clearTimeout(offlineTurnClearTimer); surfaceRecord.hasActiveTurn = false
    next?.onConnection(online => { clearTimeout(offlineTurnClearTimer); if (!online) { offlineTurnClearTimer = setTimeout(() => { surfaceRecord.hasActiveTurn = false }, REATTACH_GRACE_MS); offlineTurnClearTimer.unref?.() } })
    registerSuperagentBridge(contents, getLocalSuperagentDaemon, (t, p) => { maybeNotify(window, contents, t, p, () => workspaceSurfaces.has(id), 'local') })
    registerDaemonBridge(contents, next, (type, payload) => {
      session.observeInteraction(type, payload)
      const eventSid = typeof payload.session_id === 'string' ? payload.session_id : ''
      const matches = !eventSid || !session.current || eventSid === session.current
      if (matches && (type === 'turn_begin' || type === 'turn_end')) surfaceRecord.hasActiveTurn = type === 'turn_begin'
      if (type === 'acp_status' && providerForwarding && matches && ((payload.connected === true && payload.transport !== 'native') || (typeof payload.agent_id === 'string' && payload.agent_id !== '' && payload.agent_id !== 'xerxes'))) {
        if (session.current) void providerForwarding.revoke(session.current).catch(() => undefined)
      }
      const cur = session.current
      maybeNotify(window, contents, type, type !== 'session_attention' && cur && payload.session_id === undefined ? { ...payload, session_id: cur } : payload, () => workspaceSurfaces.has(id) && daemon === next, remoteMachine?.alias ? `ssh:${remoteMachine.alias}` : 'local')
      if (type === 'turn_end') { lastSessionsFetchedAt = 0; if (remote && providerForwarding) void followLocalProviders(providerForwarding) }
    }, (method, result) => {
      if (session.observe(method, result)) scheduleWindowSave()
      if (method === 'session.active_list' && Array.isArray(result.sessions)) {
        result.sessions = session.withLocalActivity(result.sessions, localSiblings().map(([, sibling]) => sibling))
      }
      if ((method === 'initialize' || method === 'session.open') && isRecord(result)) {
        lastSessionsFetchedAt = 0
        if (isRecord(result.session)) surfaceRecord.hasActiveTurn = Boolean((typeof result.session.active_turn_id === 'string' && result.session.active_turn_id !== '') || result.session.status === 'working')
        if (remote && providerForwarding && !resultHasExternalAcp(result)) void followLocalProviders(providerForwarding)
      }
    }, () => {
      if (contents.isDestroyed() || remoteMachine || saved?.remote || remoteAttempt || remote) throw new Error('Open Settings in a local window.')
      return settingsDaemon ??= new DaemonRpc({ projectDir: homedir(), personalDesktop: 'settings' })
    }, action => session.beginFactoryMutation(action))
  }
  const handle = <Args extends unknown[], Result>(channel: string, handler: (event: IpcMainInvokeEvent, ...args: Args) => Result): void => {
    windowRoutes.bind(id, channel, handler)
    if (!registeredChannels.has(channel)) { registeredChannels.add(channel); ipcMain.handle(channel, (event, ...args: unknown[]) => windowRoutes.invoke(channel, event, args)) }
  }
  const bindHandlers = (map: Record<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>): void => { for (const [ch, fn] of Object.entries(map)) handle(ch, fn) }
  const chromeState = () => ({ trafficLights: process.platform === 'darwin' && !window.isFullScreen() })
  const sendChrome = () => { if (!contents.isDestroyed()) contents.send('desktop:window-chrome', chromeState()) }
  window.on('enter-full-screen', sendChrome); window.on('leave-full-screen', sendChrome)
  contents.once('destroyed', () => { window.removeListener('enter-full-screen', sendChrome); window.removeListener('leave-full-screen', sendChrome) })
  function useProject(directory: string, sessionId: string | null = null): void {
    if (window.isDestroyed()) throw new Error('Workspace window is closed')
    saveDesktopWorkspace(workspaceFile(), directory); remoteAttempt?.abort(); remoteAttempt = null; closeProviderForwarding(); void remote?.close(); stopHubShare()
    remote = null; remoteMachine = null; remoteError = ''; selectedWorkspace = directory; window.setTitle(`${basename(directory)} — ${APP_NAME}`)
    session.bind(sessionId); scheduleWindowSave()
    const next = new DaemonRpc({ projectDir: directory, personalDesktop: true }), prev = daemon
    daemon = next; attach(next); prev?.dispose()
    if (!window.isDestroyed() && !contents.isDestroyed()) contents.reload()
  }
  projectMovers.set(id, (from, to) => { if (!remote && !remoteMachine && selectedWorkspace === from) useProject(to, session.current) })
  selectedWorkspace = initialWorkspace
  if (initialWorkspace) window.setTitle(`${basename(initialWorkspace)} — ${APP_NAME}`)
  attach()
  if (initialWorkspace) { daemon = new DaemonRpc({ projectDir: initialWorkspace, personalDesktop: true }); attach(daemon); void daemon.call('runtime.status', {}).catch(() => {}) }

  const confirmSshHostKey = async (target: string, prompt: string, signal: AbortSignal): Promise<boolean> => {
    if (window.isDestroyed() || contents.isDestroyed() || signal.aborted) return false
    const result = await dialog.showMessageBox(window, {
      type: 'warning', title: 'Verify SSH server', message: `Trust the SSH host key for ${target}?`,
      detail: `${prompt}\n\nCompare this fingerprint with one from the server administrator or another trusted connection. Trusting it saves the key in your SSH known_hosts file. A changed key is never accepted here.`,
      buttons: ['Cancel', 'Trust and connect'], defaultId: 0, cancelId: 0, noLink: true, signal,
    })
    return result.response === 1 && !signal.aborted && !window.isDestroyed() && !contents.isDestroyed()
  }

  async function connectRemote(params: Record<string, unknown>) {
    if (remoteAttempt) throw new Error('A connection is already being prepared')
    const machine = remoteTarget(params.machine), controller = new AbortController()
    remoteAttempt = controller; remoteError = ''
    try {
      let next = await remoteTunnelPool.acquire(machine, controller.signal, e => { remoteError = e.message },
        (targetMachine, openSignal, onTunnelFailure) => openRemote(targetMachine, openSignal, onTunnelFailure, undefined, {
          ...(verifiedSshTargets.has(targetMachine.target) ? {} : { confirmHostKey: confirmSshHostKey }), providerSetup: false,
        }))
      verifiedSshTargets.add(machine.target)
      ensureRemoteProviderClisInBackground(machine)
      const localProviders = new DaemonRpc({ projectDir: homedir() })
      let forwarding: DesktopProviderForwarding
      const rpc = new DaemonRpc({
        projectDir: next.projectDir, socketPath: next.socketPath,
        providerRelay: (binding, frame, signal) => forwarding.relay(binding, frame, signal),
        remoteUpdate: force => next.update(force), expectedRemoteBuildId: () => next.expectedBuildId,
        reconnectRemote: async signal => {
          const replacement = await next.reconnect(signal, e => { remoteError = e.message })
          if (signal.aborted || replacement.projectDir !== next.projectDir) {
            await replacement.close(); signal.throwIfAborted(); throw new Error('Remote workspace changed during reconnect.')
          }
          const prev = next; next = replacement
          if (remote === prev) remote = replacement
          if (remote === replacement && remoteMachine) startHubShare(remoteMachine.alias, replacement.socketPath, replacement.projectDir)
          remoteError = ''; await prev.close()
          return replacement.socketPath
        },
      })
      forwarding = new DesktopProviderForwarding((m, a) => localProviders.call(m, a), (m, a) => rpc.call(m, a), machine.target, next.projectDir, () => localActiveProfile(join(xerxesHome(), 'profiles.json')))
      let dropped: ReturnType<typeof setTimeout> | undefined
      rpc.onConnection(online => { clearTimeout(dropped); if (!online) { dropped = setTimeout(() => { void forwarding.disconnect() }, REATTACH_GRACE_MS); dropped.unref?.() } })
      forwarding.onChange(() => { if (!contents.isDestroyed()) contents.send('desktop:provider-relay') })
      localProviders.onConnection(online => { if (!online) void forwarding.disconnect() })
      const onCancel = () => { rpc.dispose() }
      controller.signal.addEventListener('abort', onCancel, { once: true })
      try { await rpc.call('runtime.status'); controller.signal.throwIfAborted() }
      catch (error) { void forwarding.disconnect(); localProviders.dispose(); rpc.dispose(); await next.close(); throw error }
      finally { controller.signal.removeEventListener('abort', onCancel) }

      const prevTarget = remoteMachine ?? saved?.remote
      session.bind(prevTarget?.target === machine.target && prevTarget.workspacePath === machine.workspacePath && typeof params.resume_session_id === 'string' && /^[a-zA-Z0-9_-]{1,128}$/.test(params.resume_session_id) ? params.resume_session_id : null)
      const previous = remote
      closeProviderForwarding()
      providerForwarding = forwarding; localProviderDaemon = localProviders
      daemon?.dispose(); daemon = rpc; attach(rpc)
      accountDirectory = new ProviderAccountDirectory(machine, join(xerxesHome(), 'profiles.json'), (m, a) => rpc.call(m, a), (profile, signal) => spawnSecretWriter(machine, profile, signal))
      remote = next; remoteMachine = machine; startHubShare(machine.alias, next.socketPath, next.projectDir)
      selectedWorkspace = next.projectDir; scheduleWindowSave()
      if (activeSurfaces.get(window.id) === id) window.setTitle(`${machine.alias} · ${basename(next.projectDir)} — ${APP_NAME}`)
      await previous?.close()
      if (!window.isDestroyed() && !contents.isDestroyed()) contents.reload()
      return { ok: true }
    } catch (error) { remoteError = errorMessage(error); throw error }
    finally { if (remoteAttempt === controller) remoteAttempt = null }
  }

  let startsFresh = !!fresh, freshPreset = fresh?.preset ?? null, freshDraft = fresh?.draft ?? null
  const mutWorkspaceList = (fn: typeof removeDesktopWorkspace) => (_e: IpcMainInvokeEvent, dir: unknown) => {
    if (!isValidDir(dir)) throw new TypeError('Invalid workspace directory')
    return remoteMachine || saved?.remote ? [] : fn(workspaceFile(), dir)
  }
  handle('desktop:resume', () => session.current)
  handle('native:notifications:status', async () => ({ enabled: notificationsEnabled, supported: Notification.isSupported(), os: await readMacOsNotificationStatus() }))
  handle('native:notifications:open-settings', async () => {
    const url = process.platform === 'darwin' ? 'x-apple.systempreferences:com.apple.Notifications-Settings.extension?id=dev.xerxes.agents' : process.platform === 'win32' ? 'ms-settings:notifications' : null
    if (!url) return false
    await shell.openExternal(url); return true
  })
  handle('native:preset:open-path', async (_e, value: unknown) => {
    if (typeof value !== 'string' || !value) throw new TypeError('invalid preset path')
    const root = resolve(xerxesHome(), 'agents'), candidate = resolve(value), fromRoot = relative(root, candidate)
    if (!fromRoot || fromRoot.startsWith('..') || isAbsolute(fromRoot)) throw new Error('preset path must be a child of the Xerxes user agent directory')
    return (await shell.openPath(candidate)) === ''
  })
  bindHandlers({
    'desktop:window-chrome': () => chromeState(),
    'desktop:workspace': () => selectedWorkspace,
    'desktop:occluded': () => occludedSurfaces.has(id),
    'desktop:starts-fresh': () => { const v = startsFresh; startsFresh = false; return v },
    'desktop:fresh-preset': () => { const v = freshPreset; freshPreset = null; return v },
    'desktop:fresh-draft': () => { const v = freshDraft; freshDraft = null; return v },
    'desktop:workspaces': () => (remoteMachine || saved?.remote ? [] : localDesktopWorkspaces(workspaceFile())),
    'desktop:remove-workspace': mutWorkspaceList(removeDesktopWorkspace),
    'desktop:restore-workspace': mutWorkspaceList(rememberDesktopWorkspace),
    'desktop:context-scope': () => contextScope(remoteMachine ?? saved?.remote),
    'desktop:context-host': () => (remoteMachine ?? saved?.remote)?.alias ?? null,
    'desktop:background-data': async (_e, name) => {
      if (typeof name !== 'string' || !/^backgrounds\/background-\d+\.jpg$/.test(name)) throw new TypeError('Invalid background')
      return `data:image/jpeg;base64,${(await readFile(join(here, 'renderer', name))).toString('base64')}`
    },
    'desktop:window-blur': (_e, on) => {
      if (typeof on !== 'boolean') throw new TypeError('Invalid window blur')
      if (process.platform === 'darwin' && !window.isDestroyed()) window.setVibrancy(on ? 'under-window' : null, { animationDuration: 0 })
    },
    [ATTACH_CHANNEL]: (event, source, extension) => {
      if (event.senderFrame !== contents.mainFrame) throw new Error('Local Desktop required')
      return registerSelection(xerxesHome(), source, extension, path => getLocalSuperagentDaemon().call<AttachmentResult>('superagent.attach', { path }))
    },
    'host:pick-files': async () => {
      if (remote || window.isDestroyed()) throw new Error('Choose a file in a local workspace.')
      const res = await dialog.showOpenDialog(window, { properties: ['openFile'] })
      return res.canceled || window.isDestroyed() || contents.isDestroyed() || remote ? [] : res.filePaths
    },
    'desktop:choose-workspace': async () => {
      const picked = await pickWorkspace()
      if (!picked) return null
      if (selectedWorkspace || remote) openWorkspaceView(window, picked); else useProject(picked)
      return picked
    },
    'desktop:relocate-workspace': async (_e, from) => {
      if (!isValidDir(from)) throw new TypeError('Invalid workspace directory')
      if (remote || remoteMachine || !daemon) throw new Error('Move this folder on the computer it is on.')
      const parent = dirname(from), current = daemon
      const picked = await pickWorkspace(`Where is ${basename(from)} now?`, existsSync(parent) ? parent : homedir())
      if (!picked) return null
      const result = await current.call('workspace.relocate', { from, to: picked }) as { ok?: unknown; error?: unknown; to?: unknown; warnings?: unknown }
      if (result.ok !== true || typeof result.to !== 'string') throw new Error(typeof result.error === 'string' ? result.error : 'Could not move this project')
      const to = result.to
      if (Array.isArray(result.warnings) && result.warnings.length && !window.isDestroyed()) {
        await dialog.showMessageBox(window, { type: 'warning', message: `Moved to ${basename(to)}`, detail: result.warnings.join('\n') })
      }
      removeDesktopWorkspace(workspaceFile(), from)
      for (const move of [...projectMovers.values()]) move(from, to)
      // Found from the workspace menu: the thread on screen belongs to another project.
      if (selectedWorkspace !== to) useProject(to, null)
      return to
    },
    'desktop:missing-folders': (_e, dirs) => remote || remoteMachine || !Array.isArray(dirs) ? [] : dirs.slice(0, 200).filter(dir => typeof dir === 'string' && isAbsolute(dir) && !existsSync(dir)),
    'desktop:use-workspace': (_e, dir, sessionId) => {
      if (!isValidDir(dir)) throw new TypeError('Invalid workspace directory')
      if (!isValidSession(sessionId)) throw new TypeError('Invalid resume session id')
      if (remoteMachine) {
        const target = { ...remoteMachine, workspacePath: dir }
        if (typeof sessionId !== 'string') { const existing = remoteViewOf(window, target); if (existing !== undefined) { activateSurface(existing); return dir } }
        openRemoteView(window, target, typeof sessionId === 'string' ? sessionId : latestSessionIn(cachedSessions, dir))
        return dir
      }
      if (selectedWorkspace || remote) { if (dir !== selectedWorkspace || remote || sessionId) openWorkspaceView(window, dir, typeof sessionId === 'string' ? sessionId : undefined) }
      else useProject(dir, typeof sessionId === 'string' ? sessionId : null)
      return dir
    },
    'desktop:contexts': async () => {
      const currentScope = contextKey(remoteMachine ?? saved?.remote), scopes = new Set([currentScope]), readers: Array<Promise<WorkspaceContext>> = []
      for (const [otherId, surface] of workspaceSurfaces) {
        if (surface.host !== window) continue
        const scope = contextKey(windowStates.get(otherId)?.().remote), read = contextReaders.get(otherId)
        if (!scopes.has(scope) && read) { scopes.add(scope); readers.push(read()) }
      }
      const open = openContextRemotes(window)
      void savedHostContexts.refresh(open)
      const openContexts = await Promise.all(readers)
      let localSaved: WorkspaceContext[] = []
      if (currentScope !== 'local') {
        const openLocal = openContexts.filter(c => !c.remote && Boolean(c.workspace))
        if (openLocal.length > 0) {
          const coveredFolders = new Set<string>()
          for (const ctx of openLocal) { if (ctx.workspace) coveredFolders.add(cleanFolder(ctx.workspace)); for (const r of ctx.sessions) coveredFolders.add(cleanFolder(r.cwd)) }
          localSaved = savedLocalContexts.contexts({ coveredFolders, includeSessions: false })
        } else { await savedLocalContexts.refresh({ awaitInitial: true }); localSaved = savedLocalContexts.contexts() }
      }
      return [...openContexts, ...localSaved, ...savedHostContexts.contexts(open)]
    },
    'desktop:activate-context': async (_e, contextId, sessionId) => {
      if (typeof contextId !== 'number' || !Number.isSafeInteger(contextId) || (sessionId !== undefined && (typeof sessionId !== 'string' || !/^[a-zA-Z0-9_-]{1,256}$/.test(sessionId)))) throw new Error('Invalid workspace context')
      if (savedLocalContexts.has(contextId)) { const s = savedLocalContexts.selection(contextId, sessionId); openWorkspaceView(window, s.directory, s.sessionId); return }
      if (contextId < 0) { const s = savedHostContexts.selection(contextId, sessionId); openRemoteView(window, s.machine, s.sessionId); return }
      if (workspaceSurfaces.get(contextId)?.host !== window) throw new Error('Workspace context is unavailable')
      const state = windowStates.get(contextId)?.()
      if (!state) throw new Error('Workspace context is closed')
      if (sessionId === undefined) { activateSurface(contextId); return }
      const row = (await contextReaders.get(contextId)?.())?.sessions.find(r => r.id === sessionId)
      if (!row) throw new Error('Session is no longer available in this workspace')
      if (state.remote) openRemoteView(window, { ...state.remote, workspacePath: row.cwd }, row.id)
      else openWorkspaceView(window, row.cwd, row.id)
    },
    'desktop:browser': async (_e, action, params = {}) => {
      if (window.isDestroyed()) throw new Error('Workspace window is closed')
      const tab = (browserTab ??= new BrowserTab(window, networkOf, state => { if (!contents.isDestroyed()) contents.send('desktop:browser-state', state) }))
      const args = isRecord(params) ? params : {}
      if (action === 'state') return tab.state()
      if (action === 'open') return tab.open(args.url)
      if (action === 'back' || action === 'forward' || action === 'reload' || action === 'stop') return tab.navigate(action)
      if (action === 'bounds') { tab.setBounds(args.rect, contents.getZoomFactor()); return { ok: true } }
      if (action === 'external') { await tab.openExternal(); return { ok: true } }
      if (action === 'reset') { tab.reset(); return { ok: true } }
      if (action === 'ports') return { via: remoteMachine?.alias ?? null, ports: remoteNetwork?.list() ?? [] }
      if (action === 'port-forward') {
        const net = networkOf()
        if (!net) throw new Error('Port forwarding needs an SSH workspace; local ports are already on this computer')
        const local = await net.forward(args.remote)
        return { ok: true, remote: Number(args.remote), local, url: `http://localhost:${local}/` }
      }
      if (action === 'unforward') { remoteNetwork?.stop(args.remote); return { ok: true } }
      throw new Error('Unknown browser action')
    },
    'desktop:voice': async (_e, action, value) => {
      if (action === 'wake-state' && isRecord(value)) {
        // A failed preference write must not rearm another workspace after spoken mute.
        if (value.muteFailed === true && voiceCall?.background && voiceCall.owner === id) { wakeStorageFailed = true; pauseWake() }
        if (wakeStorageFailed) return 'storage'
        if (typeof value.release === 'number') { wakeGate.release(id, value.release); return false }
        if (liveSpeech.busy || voiceRequest || !speechHelper) return false
        const background = value.background === true
        if (background && micPermission() !== 'granted') return 'permission'
        return wakeGate.acquire({ owner: id, background, name: value.name === 'Xerxes' || value.name === 'both' ? value.name : 'Artemis' })
      }
      if (action === 'wake-recognize') {
        if (liveSpeech.busy || voiceRequest || !isRecord(value) || !(value.bytes instanceof Uint8Array) || value.bytes.length > 16000 * 2 * 4) return ''
        return wakeGate.recognize(id, value.token, signal => desktopDictation('transcribe',
          { engine: 'apple', language: 'en-US', mediaType: 'audio/pcm', bytes: value.bytes }, signal, {}, speechHelper, runSpeech))
      }
      if (action === 'artemis-ready') { voiceHandoff.ready(); return true }
      if (action === 'artemis-voice' && isRecord(value)) {
        return voiceHandoff.answer(value.requestId, value.accept === true && !launcherBlocked() && !voiceCall && !voiceRequest && !liveSpeech.busy && activeSurfaces.get(window.id) === id)
      }
      if (action === 'artemis-shortcut') {
        if (!artemis || !isRecord(value)) throw new Error('Artemis is unavailable')
        if (!Object.hasOwn(value, 'key')) return artemis.shortcut.state()
        if (launcherBlocked() || !window.isFocused() || activeSurfaces.get(window.id) !== id) throw new Error('Focus Xerxes to change the shortcut')
        return artemis.shortcut.change(value.key)
      }
      if (action === 'artemis-interrupt' && voiceCall?.owner === id) { voiceLook?.abort(); voiceCommands?.interrupt(); return true }
      if (action === 'artemis-local') {
        if (voiceCall?.owner !== id || !voiceCommands || launcherBlocked()) throw new Error('Voice call is unavailable')
        const intent = isRecord(value) && typeof value.text === 'string' && artemisIntent(value.text)
        if (!intent) throw new Error('Not a local command')
        try { return (await voiceCommands.local(intent)).message }
        catch (error) { return errorMessage(error) }
      }
      if (action === 'screen-look') {
        if (voiceCall?.owner !== id || voiceLook || !isRecord(value) || !isLookScope(value.scope)) return { ok: false, error: 'Start live voice and choose a sharing scope.' }
        const controller = voiceLook = new AbortController()
        try { return { ok: true, id: await captureLook(value.scope, controller.signal) } }
        catch (error) { return { ok: false, error: errorMessage(error) } }
        finally { if (voiceLook === controller) voiceLook = undefined }
      }
      if (action === 'call-view' && isRecord(value)) {
        const call = voiceCall?.host === window ? voiceCall : undefined
        if (value.current === true) return voiceCall?.background && voiceCall.owner !== id ? 'hands-free' : call?.owner !== id ? call?.orb ?? null : null
        if (value.show === true && call && !call.background && activeSurfaces.get(window.id) === id) {
          activateSurface(call.owner)
          webContents.fromId(call.owner)?.send('desktop:voice-view', 'show')
          return true
        }
        if (value.end === true && call && activeSurfaces.get(window.id) === id) {
          webContents.fromId(call.owner)?.send('desktop:voice-view', 'end')
          return true
        }
        if (value.active === false) { closeVoice(); return true }
        if (voiceCall && voiceCall.owner !== id) return false
        if (call && value.active === true) return false
        const orb = voiceViewOf(value.orb)
        if (!orb || (!call && value.active !== true)) return false
        if (call) {
          call.orb = orb
          if (call.background) { overlay.paint(orb, voiceCaptionOf(value.caption)); return true }
          const active = activeSurfaces.get(window.id)
          if (active !== undefined && active !== id) webContents.fromId(active)?.send('desktop:voice-view', orb)
          return true
        }
        const background = value.background === true
        if (background || value.token !== undefined) {
          if (!wakeGate.claim(id, value.token, background)) { wakeGate.release(id, value.token); return false }
        } else wakeGate.revoke()
        const stop = () => { if (!contents.isDestroyed()) contents.send('desktop:voice-view', 'end'); closeVoice() }
        const reservation = { host: window, owner: id, orb, background, stop }
        voiceCall = reservation
        voiceCommands = createArtemisSession(artemisPorts(() => {}, id))
        if (!background) { syncWindowVisibility(window); return true }
        notifyHandsFree(id, true)
        backgroundCheck = setInterval(() => {
          if (wakeBlocked() || micPermission() !== 'granted') pauseWake()
        }, 750)
        backgroundCheck.unref?.()
        try {
          if (!await overlay.open(orb, value.captions === true) || voiceCall !== reservation) return false
        } catch { if (voiceCall === reservation) stop(); return false }
        return true
      }
      if (action === 'speaker-preview' || action === 'speaker-check') {
        if (preview || !isRecord(value) || !speakerModel(value.id) || (voiceCall && action === 'speaker-preview')) return false
        preview = makeSpeaker(speakerId(value.id))
        if (action === 'speaker-preview') { previewing.add(id); wakeGate.revoke() }
        try {
          const result = await checkSpeaker(preview, action === 'speaker-preview')
          if (result instanceof Float32Array) wakeBlockedUntil = Date.now() + 1500 + result.length / 24
          return result
        } finally { previewing.delete(id); preview = undefined }
      }
      if (action === 'call-prepare') {
        if (!tinyAsr) return { error: NO_CALL_SPEECH }
        const epoch = voiceEpoch
        phonon.close(); phonon = makeSpeaker(speakerId(isRecord(value) ? value.speaker : null))
        const ready = await phonon.prepare()
        if (voiceEpoch !== epoch) throw new Error('Voice cancelled.')
        const selection = await selectDesktopSpeech(ready, speechHelper ? async () => !!(await renderLocalSpeech(speechHelper, 'Ready.')) : null, phonon.failure())
        if (selection.engine !== 'phonon') console.warn(`Live voice is using the ${selection.engine} voice: ${selection.reason ?? 'unknown reason'}`)
        if (voiceEpoch !== epoch) throw new Error('Voice cancelled.')
        await callModels.prepare(id, selection.recognitionOnly)
        if (voiceEpoch !== epoch) throw new Error('Voice cancelled.')
        if (voiceCall?.background && voiceCall.owner === id && (wakeBlocked() || micPermission() !== 'granted')) {
          pauseWake(); throw new Error('Background wake stopped.')
        }
        return selection
      }
      if (action === 'call-phonon' && isRecord(value)) {
        if (value.text && speakerModel(value.speaker) && value.speaker !== phonon.speaker) {
          if (switching || voiceCall?.owner !== id) return null
          const next = switching = makeSpeaker(speakerId(value.speaker))
          try {
            if (await next.prepare() && switching === next) { phonon.close(); phonon = next }
            if (switching !== next) return null
          } finally { if (switching === next) switching = undefined; if (phonon !== next) next.close() }
        }
        return phonon.read(value.id, value.text)
      }
      if (action === 'call-phonon-stop' && isRecord(value)) { switching?.close(); switching = undefined; phonon.cancel(value.id); return true }
      if (action === 'call-transcribe') {
        if (voiceCall?.owner !== id || !isRecord(value)) throw new Error('Voice call is unavailable')
        return transcribeCallClip(tinyAsr, value.bytes, callSpeech.signal)
      }
      if (action === 'call-synthesize') {
        if (renderingSpeech || !isRecord(value)) return null
        renderingSpeech = true
        try { return await renderLocalSpeech(speechHelper, value.text) }
        finally { renderingSpeech = false }
      }
      if (action === 'call-progress') {
        const models = callModels.progress(), speech = phonon.progress()
        return { loaded: models.loaded + speech.loaded, total: models.total + speech.total }
      }
      if (action === 'options') return { ...voiceOptions(process.env, Boolean(speechHelper)), parakeet: Boolean(localSpeech), tinyasr: Boolean(tinyAsr) }
      if (typeof action === 'string' && action.startsWith('model-')) return speechModelAction(action, value)
      if (typeof action === 'string' && action.startsWith('stream-')) {
        if (voiceRequest && action === 'stream-start') throw new Error('Already dictating.')
        return liveSpeech.handle(action, value, speechHelper, { ...tinyAsrEngine, ...(localSpeech ? { parakeet: () => localSpeech.open() } : {}) })
      }
      if (action === 'cancel') { voiceRequest?.abort(); return true }
      if (action !== 'check' && action !== 'transcribe') throw new Error('Unknown dictation action')
      if (voiceRequest || liveSpeech.busy) throw new Error('Dictation is already transcribing')
      const controller = new AbortController(); voiceRequest = controller
      const timeout = setTimeout(() => controller.abort(), action === 'check' ? 240_000 : 120_000)
      try { return await desktopDictation(action, value, controller.signal, process.env, speechHelper, runSpeech, localSpeech, tinyAsr) }
      catch (error) { if (controller.signal.aborted) throw new Error('Voice input timed out. Check your connection and try again.'); throw error }
      finally { clearTimeout(timeout); if (voiceRequest === controller) voiceRequest = null }
    },
    'desktop:remote': async (_e, action, rawParams) => {
      if (!isRecord(rawParams)) throw new Error('Invalid remote parameters')
      const params = rawParams, arg = (v: unknown) => { if (typeof v !== 'string' || /['\x00-\x1f\x7f]/.test(v)) throw new Error('Invalid remote argument'); return `'${v}'` }
      if (action === 'status') return { ok: true, machine: remoteMachine ?? saved?.remote ?? null, connected: Boolean(remote && daemon?.online), connecting: Boolean(remoteAttempt), resume_session_id: session.current, error: remoteError }
      if (action === 'cancel') { remoteAttempt?.abort(); return { ok: true } }
      if (action === 'provider-setup') {
        if (params.target === 'agy') {
          if (params.acceptTerms !== true) throw new Error(`Installing Google Antigravity CLI (agy) requires explicit user opt-in (subject to ${AGY_TERMS_URL}).`)
          return remoteMachine ? { ok: true, scope: 'remote', ...(await installRemoteAgyCli(remoteMachine, new AbortController().signal)) } : { ok: true, scope: 'local', ...(await installLocalAgyCli()) }
        }
        return remoteMachine
          ? { ok: true, scope: 'remote', ...(await ensureRemoteProviderClis(remoteMachine, new AbortController().signal, undefined, { includeAgy: false })) }
          : { ok: true, scope: 'local', ...(await ensureLocalProviderClis({ includeAgy: false })) }
      }
      if (action === 'provider-activity') return !remote || !daemon?.online || !providerForwarding ? { ok: true, bound: false } : providerForwarding.current()
      if (typeof action === 'string' && ['provider-use-local', 'provider-use-host', 'provider-review', 'provider-share', 'provider-revoke'].includes(action)) {
        if (!remote || !daemon?.online || !providerForwarding) {
          throw new Error(`Reconnect the SSH workspace before ${action === 'provider-use-local' ? 'choosing a provider on this computer' : action === 'provider-use-host' ? 'choosing a provider on the host' : 'reviewing local provider access'}.`)
        }
        return action === 'provider-use-local' ? providerForwarding.useLocal(params.profile)
          : action === 'provider-use-host' ? providerForwarding.useHost(params.profile)
          : action === 'provider-review' ? providerForwarding.inspect()
          : action === 'provider-share' ? providerForwarding.authorize(params)
          : providerForwarding.revoke(params.sessionKey)
      }
      if (typeof action === 'string' && ['provider-accounts', 'provider-bind-review', 'provider-bind', 'provider-activate', 'provider-quota'].includes(action)) {
        if (!remote || !daemon?.online || !accountDirectory) throw new Error('Reconnect the SSH workspace before managing provider accounts.')
        if (action === 'provider-accounts') {
          const accounts = await accountDirectory.list()
          try { return { ...accounts, provider_setup: await ensureRemoteProviderClis(remoteMachine!, new AbortController().signal, undefined, { includeAgy: false }) } }
          catch (error) { return { ...accounts, provider_setup_error: errorMessage(error) } }
        }
        return action === 'provider-bind-review' ? accountDirectory.reviewBind(String(params.profile ?? ''))
          : action === 'provider-bind' ? accountDirectory.confirmBind(String(params.review ?? ''), params.confirm === true, new AbortController().signal)
          : action === 'provider-activate' ? accountDirectory.activate(String(params.sessionKey ?? '')) : accountDirectory.quota()
      }
      if (action === 'connect') {
        const machine = remoteTarget(params.machine), bound = remoteMachine ?? saved?.remote
        if ((selectedWorkspace || bound) && !sameRemote(bound, machine)) { openRemoteView(window, machine); return { ok: true } }
        return connectRemote(params)
      }
      let command: string
      if (action === 'hosts' || action === 'list') command = action
      else if (action === 'browse') {
        if (!isSshTarget(params.target)) throw new Error('Choose an SSH alias, user@hostname or user@hostname:port')
        let rejectedByUser = false
        try {
          await verifyRemoteHost(sshDestination(params.target), new AbortController().signal, async (host, prompt, sig) => {
            const ok = await confirmSshHostKey(host, prompt, sig); if (!ok) rejectedByUser = true; return ok
          }, runCaptured, sshOptions)
        } catch (error) {
          if (rejectedByUser) throw new Error('SSH host key was not trusted. Accept the fingerprint prompt to browse this host.')
          throw sshFailure('browse', errorMessage(error))
        }
        command = `browse ${arg(params.target)} ${arg(Buffer.from(typeof params.path === 'string' ? params.path : '').toString('base64url'))}`
      } else if (action === 'save') {
        const m = remoteTarget(params.machine)
        const res = await desktopMachineCommand(join(xerxesHome(), 'machines.json'), `add ${[m.alias, m.target, m.workspacePath].map(arg).join(' ')}`)
        savedHostContexts.invalidate(); return res
      } else if (action === 'remove') {
        const res = await desktopMachineCommand(join(xerxesHome(), 'machines.json'), `remove ${arg(params.alias)}`)
        if (typeof params.alias === 'string' && params.alias) savedHostContexts.dropAlias(params.alias)
        return res
      } else throw new Error('Unknown remote action')
      return desktopMachineCommand(join(xerxesHome(), 'machines.json'), command)
    },
    'desktop:accounts': async (event, action, rawParams) => {
      if (typeof action !== 'string') throw new TypeError('account action is required')
      const params = isRecord(rawParams) ? rawParams : {}, accounts = accountCenter()
      const sendAuth = (loginId: string) => (url: string) => { if (!event.sender.isDestroyed()) event.sender.send('desktop:account-login', { type: 'authorization_url', login_id: loginId, url }) }
      if (action === 'create-gemini') {
        if (typeof params.label !== 'string' || typeof params.apiKey !== 'string' || typeof params.model !== 'string') throw new Error('Gemini account label, API key and model id are required')
        return accounts.createGemini(params.label, params.apiKey, params.model)
      }
      if (action === 'login' || action === 'relogin') {
        const loginId = String(params.loginId ?? '')
        if (!/^[a-f0-9-]{36}$/.test(loginId)) throw new Error('A login id is required')
        if (action === 'relogin') return accounts.relogin(String(params.accountId ?? ''), sendAuth(loginId))
        if (params.kind !== 'claude' && params.kind !== 'codex') throw new Error('Choose Claude or Codex')
        return accounts.login(params.kind, String(params.label ?? ''), sendAuth(loginId))
      }
      if (action === 'copy-login-link') {
        const url = String(params.url ?? '')
        if (new URL(url).protocol !== 'https:') throw new Error('Only an HTTPS sign-in link can be copied')
        clipboard.writeText(url); return { ok: true }
      }
      const simple: Record<string, () => unknown> = {
        list: () => accounts.list(), activate: () => accounts.activate(String(params.accountId ?? ''), String(params.sessionKey ?? '')),
        usage: () => accounts.usage(String(params.accountId ?? '')), 'sync-review': () => accounts.reviewSync(String(params.accountId ?? '')),
        sync: () => accounts.confirmSync(String(params.review ?? ''), params.confirm === true), remove: () => accounts.remove(String(params.accountId ?? '')),
        'agy-status': () => accounts.agyStatus(), 'agy-sync-review': () => accounts.reviewAgySync(params.mode, typeof params.accountId === 'string' ? params.accountId : undefined),
        'agy-sync': () => accounts.confirmAgySync(String(params.review ?? ''), params.confirm === true),
      }
      if (simple[action]) return simple[action]!()
      throw new Error('Unknown provider account action')
    },
    'native:notifications:set': (_e, on) => { if (typeof on !== 'boolean') throw new TypeError('notifications expects a boolean'); return (notificationsEnabled = on) },
    'native:notifications:test': () => new Promise<boolean>(resolve => {
      const timeout = setTimeout(() => resolve(false), 5000)
      const done = (shown: boolean) => { clearTimeout(timeout); resolve(shown) }
      if (!deliverNotification(window, contents, { title: 'Xerxes notifications', body: 'You’ll get alerts for replies, approvals and completed tasks.', kind: 'finished' }, () => workspaceSurfaces.has(id), undefined, done)) done(false)
    }),
    'desktop:activate-toast': (_e, surfaceId, target) => {
      clearUnreadNotifications()
      const targetId = typeof surfaceId === 'number' && Number.isSafeInteger(surfaceId) ? surfaceId : id
      const surface = workspaceSurfaces.get(targetId)
      if (!surface || surface.host !== window) return
      navigateNotificationTarget(window, surface.view?.webContents ?? window.webContents, target && typeof target === 'object' ? (target as NotifyTarget) : undefined, () => workspaceSurfaces.has(targetId))
    },
    'native:login-item:get': () => app.getLoginItemSettings().openAtLogin,
    'native:login-item:set': (_e, on) => { if (typeof on !== 'boolean') throw new TypeError('login item expects a boolean'); app.setLoginItemSettings({ openAtLogin: on }); return app.getLoginItemSettings().openAtLogin },
    [OPEN_EXTERNAL_CHANNEL]: async (_e, value) => {
      const url = externalUrlOf(value)
      if (!url) throw new TypeError('Only http, https and mailto links can be opened')
      await shell.openExternal(url); return true
    },
    [IMAGE_DATA_CHANNEL]: async (_e, value) => {
      const request = chatImageRequestOf(value)
      if ('error' in request) return { ok: false, error: request.error }
      if (remoteMachine) return daemon ? readRemoteChatImage(request, (m, p) => daemon!.call(m, p)) : { ok: false, error: 'the SSH workspace is not connected' }
      return readLocalChatImage(request.path, request.cwd ?? selectedWorkspace)
    },
    [PROJECT_ICON_CHANNEL]: async (_e, cwd) => {
      if (!isValidDir(cwd) || /\x7f/.test(cwd)) return null
      return resolveProjectIconDataUrl(cwd, bytes => { const img = nativeImage.createFromBuffer(bytes); return img.isEmpty() ? null : img.resize({ width: 64, quality: 'good' }).toPNG() })
    },
    [FILE_ACTION_CHANNEL]: async (_e, value) => {
      const request = fileActionRequestOf(value)
      if ('error' in request) return { ok: false, error: request.error }
      if (remoteMachine) return { ok: false, error: 'This file is on the SSH host, so it cannot be opened on this computer.' }
      return performFileAction(request, { openPath: p => shell.openPath(p), showItemInFolder: p => shell.showItemInFolder(p) })
    },
    'desktop:new-window': async (_e, directory, sessionId, fresh, existingOnly, agentPreset, contextId, draft) => {
      if (!isValidSession(sessionId)) throw new TypeError('Invalid session identity')
      if (fresh !== undefined && typeof fresh !== 'boolean') throw new TypeError('Invalid new-window option')
      if (agentPreset !== undefined && (typeof agentPreset !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(agentPreset) || fresh !== true)) throw new TypeError('Invalid agent preset')
      if (fresh === true && (sessionId !== undefined || existingOnly)) throw new TypeError('A fresh task window cannot also resume a session')
      if ((contextId !== undefined || draft !== undefined) && fresh !== true) throw new TypeError('Expected a new task')
      if (contextId !== undefined && typeof contextId !== 'number') throw new TypeError('Invalid workspace context')
      if (directory !== undefined && !isValidDir(directory)) throw new TypeError('Invalid workspace directory')
      if (fresh === true) {
        const start = { preset: typeof agentPreset === 'string' ? agentPreset : undefined, draft: draft === undefined ? null : parseFreshDraft(draft) }
        const target = await freshWorkspaceTarget(directory, contextId, remoteMachine, {
          local: savedLocalContexts, hosts: savedHostContexts, pick: pickWorkspace,
          live: key => workspaceSurfaces.get(key)?.host === window ? windowStates.get(key)?.() : undefined,
        })
        if (!target || window.isDestroyed() || contents.isDestroyed()) return null
        if (target.remote) {
          createWorkspaceWindow(null, { workspace: null, remote: target.remote, sessionId: null, bounds: window.getNormalBounds(), maximized: window.isMaximized(), fullscreen: window.isFullScreen() }, undefined, window, start)
        } else createWorkspaceWindow(target.directory, undefined, undefined, window, start)
        return target.directory
      }
      if (existingOnly === true) {
        if (typeof directory === 'string' && typeof sessionId === 'string') {
          for (const [other, owner] of localSiblings()) {
            if (!session.canReturnToFactory(owner, sessionId, directory)) continue
            activateSurface(other); showTask(other, sessionId); return directory
          }
        }
        if (!remoteMachine && voiceCall?.host === window && voiceCall.owner !== id && typeof sessionId === 'string') {
          const owner = windowStates.get(voiceCall.owner)?.()
          if (owner && !owner.remote && owner.sessionId === sessionId && directory === surfaceSessions.get(voiceCall.owner)?.cwd) {
            activateSurface(voiceCall.owner); showTask(voiceCall.owner, sessionId); return directory
          }
        }
        if (!remoteMachine || typeof directory !== 'string' || directory !== selectedWorkspace || typeof sessionId !== 'string') return null
        const existing = remoteViewOf(window, { ...remoteMachine, workspacePath: directory }, sessionId)
        if (existing === undefined || existing === id) return null
        activateSurface(existing); return directory
      }
      const picked = typeof directory === 'string' ? directory : await pickWorkspace()
      if (!picked || window.isDestroyed()) return null
      if (remoteMachine && typeof sessionId === 'string') openRemoteView(window, { ...remoteMachine, workspacePath: picked }, sessionId)
      else if (remoteMachine && directory !== undefined) {
        const savedWin = windowStates.get(id)?.()
        if (!savedWin) throw new Error('Remote workspace is not ready')
        createWorkspaceWindow(null, { ...savedWin, remote: { ...remoteMachine, workspacePath: picked }, sessionId: null }, undefined, window)
      } else if (sessionId) openWorkspaceView(window, picked, sessionId as string)
      else createWorkspaceWindow(picked)
      return picked
    },
  })

  const onHostHide = () => { hiddenWindows.add(window); wakeGate.recheck(); syncWindowVisibility(window) }
  const onHostShow = () => { hiddenWindows.delete(window); syncWindowVisibility(window) }
  const onHostFocus = () => {
    const selected = activeSurfaces.get(window.id)
    if (selected !== undefined) windowStates.used(selected)
    if (hiddenWindows.delete(window)) syncWindowVisibility(window)
    syncCacheTrimState()
  }
  const onHostBlur = () => { wakeGate.recheck(); syncCacheTrimState() }
  const hostListeners: ReadonlyArray<readonly [string, () => void]> = [
    ...(['move', 'resize', 'maximize', 'unmaximize', 'enter-full-screen', 'leave-full-screen'] as const).map(ev => [ev, scheduleWindowSave] as const),
    ['minimize', onHostHide], ['hide', onHostHide], ['restore', onHostShow], ['show', onHostShow], ['focus', onHostFocus], ['blur', onHostBlur],
  ]
  let cleaned = false
  const cleanup = () => {
    if (cleaned) return
    cleaned = true
    voiceHandoff.reset(); closeVoice()
    occludedSurfaces.delete(id); contextReaders.delete(id); surfaceSessions.delete(id); viewClosers.delete(id); projectMovers.delete(id); workspaceSurfaces.delete(id)
    if (activeSurfaces.get(window.id) === id) activeSurfaces.delete(window.id)
    if (view && !window.isDestroyed()) window.contentView.removeChildView(view)
    else if (!view && !window.isDestroyed()) {
      hiddenWindows.delete(window)
      for (const [ev, fn] of hostListeners) window.removeListener(ev as 'move', fn)
    }
    if (view && !contents.isDestroyed()) contents.close()
    windowStates.delete(id); if (!quitting) scheduleWindowSave()
    windowRoutes.remove(id); clearTimeout(offlineTurnClearTimer); detachDaemon(id)
    settingsDaemon?.dispose()
    closeProviderForwarding(); browserTab?.close(); browserTab = null; daemon?.dispose()
    remoteAttempt?.abort(); voiceRequest?.abort(); liveSpeech.cancel(); void remote?.close(); stopHubShare()
    cleanupWindows.delete(cleanup); syncCacheTrimState()
  }
  cleanupWindows.add(cleanup)
  window.once('closed', cleanup)
  if (view) viewClosers.set(id, () => { window.removeListener('closed', cleanup); cleanup() })
  else window.once('close', () => windowStates.closing(String(window.id)))

  windowStates.set(id, () => ({
    workspace: remoteMachine || (saved?.remote && !selectedWorkspace) ? null : selectedWorkspace,
    remote: remoteMachine ?? (selectedWorkspace ? null : saved?.remote ?? null),
    windowGroup: String(window.id), active: activeSurfaces.get(window.id) === id,
    sessionId: session.current, bounds: window.getNormalBounds(), maximized: window.isMaximized(), fullscreen: window.isFullScreen(),
  }))
  contextReaders.set(id, async () => {
    const stale = cachedSessions.length === 0 || Date.now() - lastSessionsFetchedAt >= CONTEXT_READER_TTL_MS
    if (daemon?.online && stale && !pendingSessions) {
      pendingSessions = fetchSessionLists(daemon).then(({ saved: s, live }) => {
        cachedSessions = contextSessions(s, live); lastSessionsFetchedAt = Date.now()
      }).catch(() => { /* keep last known navigation */ }).finally(() => { pendingSessions = undefined })
    }
    if (cachedSessions.length === 0 && pendingSessions) {
      let timer: ReturnType<typeof setTimeout> | undefined
      await Promise.race([pendingSessions, new Promise<void>(r => { timer = setTimeout(r, 1500); timer.unref?.() })]).finally(() => { if (timer !== undefined) clearTimeout(timer) })
    }
    const machine = remoteMachine ?? saved?.remote
    if (!machine) return { id, label: 'This Mac', workspace: selectedWorkspace ?? '', remote: false, sessions: cachedSessions }
    const scoped = sessionsFor(cachedSessions, machine.workspacePath, savedHostContexts.folders(machine.target, openContextRemotes()))
    return {
      id, label: contextLabel(machine.alias, machine.workspacePath), workspace: selectedWorkspace ?? machine.workspacePath,
      workspacePath: machine.workspacePath, alias: machine.alias, remote: true,
      ...(daemon?.online ? {} : { availability: 'offline' as const }),
      sessions: daemon?.online ? scoped : scoped.map(r => (r.status === 'working' ? { ...r, status: 'idle' as const } : r)),
    }
  })
  if (!view) for (const [ev, fn] of hostListeners) window.on(ev as 'move', fn)
  scheduleWindowSave()
  if (saved?.remote) void connectRemote({ machine: saved.remote, resume_session_id: saved.sessionId }).catch(e => console.error('Could not reopen SSH workspace:', e))
  return window
}

void app.whenReady().then(async () => {
  const readLook = (): Promise<unknown> | undefined => {
    const owner = windowStates.mostRecent([...activeSurfaces.values()])
    const surface = owner === undefined ? undefined : workspaceSurfaces.get(owner)
    if (!surface || surface.host.isDestroyed()) return undefined
    return (surface.view?.webContents ?? surface.host.webContents).executeJavaScript(READ_LOOK)
  }
  artemis = installArtemisPanel(here, xerxesHome(), launcherBlocked, dismiss => {
    if (!workspaceSurfaces.size) createWorkspaceWindow(loadWorkspace())
    return artemisPorts(dismiss)
  }, readLook)
  protocol.handle('xerxes-voice', callModels.serve)
  app.once('before-quit', () => { void callModels.close() })
  app.setAboutPanelOptions({ applicationName: APP_NAME })
  void ensureLocalProviderClis({ includeAgy: false, onProgress: m => console.log(m) })
    .then(s => console.log(`Provider CLIs ready: claude=${s.claude} codex=${s.codex} agy=${s.agy}`))
    .catch(e => console.warn('Provider CLI setup failed:', errorMessage(e)))
  const appUpdates = startAppUpdates({ settingsDirectory: xerxesHome(), version: app.getVersion(), shouldRunBackgroundCheck: isAppInteractive, targets: workspaceWebContents })
  const hubCockpit = createHubCockpit({
    runner: createCliRunner(process.env, homedir()), http: nodeHubHttp, connect: (t, h) => connectHubSocket(t, h),
    storage: createHubStorage(xerxesHome(), {
      available: () => safeStorage.isAsyncEncryptionAvailable(), encrypt: text => safeStorage.encryptStringAsync(text),
      decrypt: async bytes => { const o = await safeStorage.decryptStringAsync(Buffer.from(bytes)); return { text: o.result, stale: o.shouldReEncrypt } },
    }),
    emit: (senderId, channel, payload) => { const c = webContents.fromId(senderId); if (c && !c.isDestroyed()) c.send(channel, payload) },
    log: m => console.warn(m), onHubConfigured: () => { for (const r of [...activeHubShares]) r() },
  })
  registerHubCockpitIpc(ipcMain, hubCockpit, { onDestroyed: (senderId, cb) => { const c = webContents.fromId(senderId); if (c) c.once('destroyed', cb); else cb() } })
  const driverSettings = process.platform === 'darwin' ? loadSystemDaemonConfig().runtime : {}
  const macPermissions = createMacPermissions(electronMacPermissionsPort({
    settingsDirectory: xerxesHome(), appName: APP_NAME, driverSettings,
    openDriverSetup: async () => {
      if (!permissionSetup) throw new Error('Screen-control setup is unavailable. Check your CuaDriver configuration.')
      await permissionSetup.request('user')
    },
  }))
  registerMacPermissionsIpc(ipcMain, macPermissions)
  macPermissions.onChange(state => { for (const c of workspaceWebContents()) c.send(MAC_PERMISSIONS_STATE_EVENT, state) })
  if (process.platform === 'darwin') {
    macPermissions.check()
    app.on('browser-window-focus', () => { if (!systemSuspendedOrLocked) macPermissions.recheckOnFocus() })
    // Before the first workspace starts the runtime, which would otherwise open CuaDriver's own window.
    try {
      permissionSetup = installPermissionSetup({ directory: here, home: xerxesHome(), permissions: macPermissions,
        driver: resolveCuaDriverPath(driverSettings, process.env), startDriver: signal => startCuaDriverSetup(driverSettings, signal), readLook })
    } catch (error) { console.error('Could not prepare screen-control setup:', error) }
  }
  const hubHealth = createHubHealth(createNodeHubHealthPort({ home: xerxesHome() }))
  registerHubHealthIpc(ipcMain, hubHealth)
  hubHealth.onChange(state => { for (const c of workspaceWebContents()) c.send(HUB_HEALTH_STATE_EVENT, state) })
  void hubHealth.check()
  // The Hub outlives the app, so after a computer restart or an app update it can be down or still the old version.
  void packagedBuildId(process.resourcesPath, app.isPackaged)
    .then(id => hubCockpit.keepLocalRunning(XERXES_VERSION, id))
    .then(did => (did === 'unchanged' ? undefined : hubHealth.check()))
    .catch(e => console.warn('Could not keep the local Hub running:', errorMessage(e)))
  app.on('browser-window-focus', () => { clearUnreadNotifications(); if (systemSuspendedOrLocked) return; hubHealth.recheckOnFocus(); void savedHostContexts.refresh(openContextRemotes()) })
  let asleep = false, locked = false
  const updatePower = () => {
    systemSuspendedOrLocked = asleep || locked
    if (systemSuspendedOrLocked) { artemis?.dismiss(); activeLook?.abort(); pauseWake(); for (const s of workspaceSurfaces.values()) s.suspendBrowser(); cacheTrimmer.triggerNow() }
    syncAllWindowVisibility()
  }
  const onSystemPause = () => { asleep = true; updatePower() }, onSystemResume = () => { asleep = false; updatePower() }
  const onLock = () => { locked = true; updatePower() }, onUnlock = () => { locked = false; updatePower() }
  powerMonitor.on('suspend', onSystemPause); powerMonitor.on('lock-screen', onLock)
  powerMonitor.on('resume', onSystemResume); powerMonitor.on('unlock-screen', onUnlock)
  screen.on('display-metrics-changed', overlay.position); screen.on('display-removed', overlay.position)
  app.on('did-become-active', () => { for (const w of BrowserWindow.getAllWindows()) if (!w.isDestroyed() && !w.isMinimized() && w.isVisible()) hiddenWindows.delete(w); syncAllWindowVisibility() })
  app.on('did-resign-active', () => syncCacheTrimState())
  const icon = appIcon()
  if (icon && process.platform === 'darwin') app.dock?.setIcon(icon)
  const toFocused = (command: string) => () => {
    const win = BrowserWindow.getFocusedWindow()
    if (!win) return
    const activeId = activeSurfaces.get(win.id)
    const target = (activeId === undefined ? undefined : workspaceSurfaces.get(activeId))?.view?.webContents ?? win.webContents
    if (!target.isDestroyed()) target.send('desktop:menu', command)
  }
  const sep = { type: 'separator' as const }
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(process.platform === 'darwin' ? [{ label: APP_NAME, submenu: [
      { role: 'about' as const }, { label: 'Check for Updates…', click: () => { void appUpdates.check() } }, sep,
      { label: 'Settings…', accelerator: 'CmdOrCtrl+,', click: toFocused('settings') }, sep, { role: 'services' as const }, sep,
      { role: 'hide' as const }, { role: 'hideOthers' as const }, { role: 'unhide' as const }, sep, { role: 'quit' as const },
    ] }] : []),
    { label: 'File', submenu: [
      { label: 'Ask Artemis…', click: () => artemis?.toggle() }, sep,
      { label: 'New Task', accelerator: 'CmdOrCtrl+N', click: toFocused('new-task') },
      { label: 'New Task from Template…', accelerator: 'CmdOrCtrl+Alt+N', click: toFocused('new-task-wizard') }, sep,
      { label: 'New Window', accelerator: 'CmdOrCtrl+Shift+N', click: () => { createWorkspaceWindow() } },
      { label: 'Open Workspace in New Window…', accelerator: 'CmdOrCtrl+Shift+O', click: () => { void pickWorkspace().then(d => { if (d) createWorkspaceWindow(d) }) } }, sep,
      { label: 'Export Transcript…', accelerator: 'CmdOrCtrl+E', click: toFocused('export') }, sep,
      { label: 'Close', accelerator: 'CmdOrCtrl+W', click: closeActiveSurface },
    ] },
    { label: 'Edit', submenu: [
      { role: 'undo' as const }, { role: 'redo' as const }, sep, { role: 'cut' as const }, { role: 'copy' as const }, { role: 'paste' as const }, { role: 'selectAll' as const }, sep,
      { label: 'Find in Conversation…', accelerator: 'CmdOrCtrl+F', click: toFocused('find') },
      { label: 'Search All Tasks…', accelerator: 'CmdOrCtrl+Shift+F', click: toFocused('search') },
      { label: 'Command Palette…', accelerator: 'CmdOrCtrl+K', click: toFocused('palette') },
    ] },
    { role: 'viewMenu' }, { role: 'windowMenu' },
    { role: 'help', submenu: [{ label: 'Keyboard Shortcuts', accelerator: 'CmdOrCtrl+/', click: toFocused('shortcuts') }] },
  ]))
  const saved = loadWindowLayout(layoutFile())
  if (saved?.length) {
    const plans = planStartupSurfaces(saved)
    for (const { primary } of plans) {
      const win = createWorkspaceWindow(primary.remote ? null : primary.workspace, primary), activeId = activeSurfaces.get(win.id)
      if (activeId !== undefined) activateSurface(activeId)
    }
    if (plans.length > 0 && plans.every(({ primary }) => Boolean(primary.remote))) void savedLocalContexts.refresh()
  } else createWorkspaceWindow(loadWorkspace())
  // A runtime that was already running does not ask again, so the app checks at launch too.
  try {
    if (permissionSetup && autoSetupCuaDriver(driverSettings, process.env) && !autoInstallDisabled(process.env, CUA_DRIVER_AUTO_INSTALL_ENV)) {
      void permissionSetup.request('startup').catch(error => console.error('Could not open screen-control setup:', error))
    }
  } catch (error) { console.error('Could not check the automatic screen-control setup settings:', error) }
  void savedHostContexts.refresh(openContextRemotes())
  const savedHostTimer = setInterval(() => { if (hasFocusedWindow()) void savedHostContexts.refresh(openContextRemotes()) }, 120_000)
  const idleViewTimer = setInterval(() => { if (!systemSuspendedOrLocked) evictBackgroundViews() }, 120_000)
  savedHostTimer.unref(); idleViewTimer.unref()
  // Desktop half of the post-update health check (packaged builds only; no-op in development).
  void packagedBuildId(process.resourcesPath, app.isPackaged).then(id => id ? writeDesktopHealth(xerxesHome(), id, process.pid, Date.now()) : undefined)
    .catch(e => console.warn('Could not record desktop update health:', errorMessage(e)))
  app.once('will-quit', () => {
    clearInterval(savedHostTimer); clearInterval(idleViewTimer); appUpdates.dispose(); hubCockpit.dispose(); cacheTrimmer.dispose()
    localSpeech?.stop(); void speechModel.cancel(); void tinyAsr?.cancelDownloads()
    localSuperagentDaemon?.dispose(); localSuperagentDaemon = null; localContextDaemon?.dispose(); localContextDaemon = null
    powerMonitor.removeListener('suspend', onSystemPause); powerMonitor.removeListener('lock-screen', onLock)
    powerMonitor.removeListener('resume', onSystemResume); powerMonitor.removeListener('unlock-screen', onUnlock)
    screen.removeListener('display-metrics-changed', overlay.position); screen.removeListener('display-removed', overlay.position)
    savedHostContexts.dispose(); savedLocalContexts.dispose(); void remoteTunnelPool.closeAll()
  })
  app.on('activate', () => { if (!workspaceSurfaces.size) createWorkspaceWindow(loadWorkspace()) })
})
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit() })
app.on('before-quit', () => { persistWindows(); quitting = true; artemis?.dispose(); artemis = undefined; permissionSetup?.dispose(); permissionSetup = undefined; activeLook?.abort(); pauseWake() })
app.on('will-quit', () => { for (const cleanup of [...cleanupWindows]) cleanup() })
