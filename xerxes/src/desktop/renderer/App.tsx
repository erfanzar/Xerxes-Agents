// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { factoryThreadStatus, type FactoryRun } from '../../client/factory.js'
import { FactoryModePicker } from './FactoryModePicker.js'
import { AskBox } from './FactoryAskBox.js'
import { FactoryBoard } from './FactoryBoard.js'
import { stageNames } from './FactoryMonitor.js'
import { FactoryWorkbench } from './FactoryWorkbench.js'
import { factoryDisplayTitle } from './factoryView.js'
import { LEGACY_RETRY_LABEL, retryProgressLabel } from '../../client/retryProgress.js'
import { GoalInspectorDisclosure } from './GoalInspector.js'
import { createPortal } from 'react-dom'
import { Fragment, Suspense, createContext, lazy, memo, useCallback, useContext, useLayoutEffect, useEffect, useId, useMemo, useRef, useState, useSyncExternalStore, type ReactElement } from 'react'

import { CommandPalette, PickerLayer, DelegationMenu, ModelMenu, ModelPicker, ReasoningPicker, SettingsModal, bareModelName } from './Overlays.js'
import { SessionSearch } from './SearchPanel.js'
import { captureHistoryScrollAnchor, restoreHistoryScrollAnchor, useTranscriptScroll, type HistoryScrollAnchor } from './transcriptScroll.js'
import {
  SLICE_ALL, SLICE_COMPOSER, SLICE_CONNECTION, SLICE_OVERLAY, SLICE_SIDEBAR, SLICE_SIDE_Q, SLICE_SWARM, SLICE_TELEMETRY, SLICE_TRANSCRIPT,
  ageOf, resolveExternalAcpCatalog, showsImmortalsForSession, store, isPlanReview, isBlankTask, isEmptyConversation, canDraftFactory, canViewFactoryBoard, factoryPeerJobs,
  type CompletionHintItem, type ComposerImage, type Snapshot,
} from './store.js'
import { connectionFailureKind } from './connectionFailure.js'
import { failureView } from './turnFailure.js'
import type { AgentMember, ApprovalResponse, Block } from './types.js'
import { applyCompletion, wantsHints } from './hints.js'
import { SIDEBAR_SECTION_ROWS, THIS_MAC, groupByWorkspace, hostOfScope, parentFolder, recentWorkspaces, workspacesByHost, limitRows, loadCollapsedSections, saveCollapsedSections, sidebarOrder, sidebarSections } from './workspaceGroups.js'
import { CopyButton } from './CopyButton.js'
import { currentSessionDensity, subscribeSessionDensity } from './displayPrefs.js'
import { ChangesTab, LogTab, PlanTab } from './Workspaces.js'
import { Markdown } from './markdown.js'
import { ImmortalsUpdates, immortalsUpdate } from './SwarmToolCard.js'
import { WidgetOpenArtifactContext, WidgetSessionContext } from './WidgetFrame.js'
import { CodeRunContext } from './codeRun.js'
import { DecisionEdge } from './DecisionEdge.js'
import { LiveVoiceButton, LiveVoiceHost, SHOW_VOICE_CHAT, useVoiceTarget, VoiceSurface } from './LiveVoice.js'
import { dismissArtemisGuide, guideNeedsNotice, showArtemisGuide } from './artemisGuide.js'
import { voiceChatTarget } from './voiceSession.js'
import { Dictation, voiceHint, type DictationControl, type VoicePhase } from './Dictation.js'
import { RefineDraft } from './RefineDraft.js'
import { ComposerAttachment, ComposerSend } from './ComposerSend.js'
import { profileAvailable } from './profileClient.js'
import { insertSpeech as commitSpeech } from './promptSpeech.js'
import { draftKey, readDraft, readDraftImages, updateDraftImages, transitionDraft, writeDraft, acceptedDraft, queueDraft, flushDraft } from './drafts.js'
import type { TaskTemplate } from '../freshTask.js'
import { CHAT_MIN_WIDTH, PANEL_SIZES, REVIEW_LIST_SIZE, PanelDivider, panelWidthOf, usePanelLayout, vibesPanelLayout } from './layout.js'
import { handleDialogEscape, useDialogFocus } from './dialogFocus.js'
import { createTranscriptWindow, isDisclosedActivity, type ReplyEnd } from './activityGroups.js'
import { chatTurnLinks, TurnNavigator } from './TurnNavigator.js'
export { replyEnds } from './activityGroups.js'
import { approvalTitle, thinkingHeadingOf } from './activityPhrase.js'
import { ToolCallRow } from './Execution.js'
import { lineDiff } from './FileToolRow.js'
import { trimmedChangedLines } from './blocks.js'
import { ToolTimelineGroup } from './ToolTimeline.js'
import { ArtifactToast, latestArtifactId } from './ArtifactCard.js'
import {
  AcpActiveBanner, AcpExtraConfigPickers, MissingFolderBanner, AcpModePicker, AcpModelPicker, AcpRuntimePicker, AcpThinkingPicker,
  activeAcpModelLabel, activeAcpSummaryParts, isExternalAcpBinding, transportBadgeLabel,
} from './AcpRuntimePicker.js'
import { RuntimeBrandIcon, XerxesLogoMark } from './BrandMark.js'
import { closeTab, openTab, panelOfKey, retitleTab, tabKey, type RailTab } from './railTabs.js'
import { activityFleetRows, agentState, agentKindLabel } from './AgentRoster.js'
import { RailAgents, RailFiles, RailWorkflows } from './RailLists.js'
import { AgentDetailsCard, AgentInspector } from './AgentInspector.js'
import { AgentMenu } from './AgentSwitcher.js'
import { OutputViewer } from './OutputViewer.js'
import { Icon } from './Icon.js'
import { RelayBadge } from './RelayBadge.js'
import { isVscodeHost } from './host.js'
import { pageIsInactive } from './pageVisibility.js'
import { RailJob } from './RailJob.js'
import { RailStatus, currentActionOf, orbStateOf } from './RailStatus.js'
import { AgentOrb } from './AgentOrb.js'
import { AgentsCard } from './AgentsCard.js'
import { SectionsMenu } from './SectionsMenu.js'
import { parseGoal } from './goalText.js'
import { AppUpdatePrompt } from './AppUpdatePrompt.js'
import { HubHealthNotice } from './HubHealthNotice.js'
export { SessionDiagnostics } from './SessionDiagnostics.js'
import { ErrorBoundary } from './ErrorBoundary.js'
import { FindBar } from './FindBar.js'
import { elapsedSecondsAt, useProgressNow } from './ElapsedClock.js'
import { Shortcuts } from './Shortcuts.js'
import { FirstRunSetup } from './Setup.js'
import { ModelSplitChip } from './TaskModels.js'
import { RemoteWorkspaceGate } from './RemoteWorkspaceGate.js'
import { DesktopNavigation, DesktopSheet, DesktopPage, DesktopRail, desktopPageTitle, RAIL_PANELS, useDesktopNavigation, useVibesStyle, WorkViewLinks, workspaceFilePath, type DesktopPageName, type DesktopPanel, type RailPanel } from './DesktopPanels.js'
import { desktopCall } from './desktopRpc.js'
import { ConnectedReflectionCard, LearnedBadge } from './LearnedPanel.js'
import { ANTIGRAVITY_PULL_REQUEST_PROMPT, BranchPicker, isAntigravityAcpSession, prefillComposerPrompt, pullRequestPrompt } from './GitPanel.js'
import { elapsedOf } from './duration.js'
import { swarmMemberCounts } from './swarmState.js'
import type { ScmStatus } from '../../workspace/gitScm.js'
import { useSidebarAutoHide } from './sidebarAutoHide.js'
import { T3Sidebar, brandProviderOf, type T3SidebarRow } from './T3Sidebar.js'
import { ThreadDetailsCard } from './ThreadDetailsCard.js'
import { TerminalDrawer, loadTerminalDrawerHeight } from './TerminalDrawer.js'
import { DeskBar, type DeskDestination } from './DeskBar.js'
import { CONVERSATION_MIN, deskDestinationsInline, deskSplit, deskTabLimit, deskTabs } from './deskTabs.js'
import { T3ModelPicker } from './T3ModelPicker.js'
import { ProjectMonogram } from './ProjectMonogram.js'
import { T3Icon } from './T3Icons.js'
import { ActionDialog } from './ActionDialog.js'
import { holdJob, isSnoozedActive, recordAbandonedJobs, recordThreadProgress, threadProgressStatus, setSnoozedInState, setThreadInboxState, snoozePresets, togglePinInState, useThreadInbox, useThreadMetaCache } from './threadInbox.js'

const LazySupervisorPage = lazy(() => import('./SupervisorPage.js').then(m => ({ default: m.SupervisorPage })))
const ActivityVisible = createContext(false)
const LiveShellContext = createContext(false)
const SLICE_SHELL = SLICE_SIDEBAR | SLICE_OVERLAY | SLICE_CONNECTION | SLICE_SWARM | SLICE_SIDE_Q | SLICE_COMPOSER
const noopSubscribe = () => () => {}

function useLiveSnap(snap: Snapshot, mask: number): Snapshot {
  const live = useContext(LiveShellContext)
  return useSyncExternalStore(
    useCallback((cb: () => void) => (live ? store.subscribeChannels(mask, cb) : noopSubscribe()), [live, mask]),
    () => (live ? store.getSnapshot() : snap),
    () => snap,
  )
}

function useLiveSelector<T>(snap: Snapshot, selector: (s: Snapshot) => T, mask: number): T {
  const live = useContext(LiveShellContext)
  const selRef = useRef(selector), lastRef = useRef<{ value: T } | null>(null)
  selRef.current = selector
  const get = (): T => {
    const next = selRef.current(live ? store.getSnapshot() : snap)
    if (lastRef.current !== null && Object.is(lastRef.current.value, next)) return lastRef.current.value
    lastRef.current = { value: next }; return next
  }
  return useSyncExternalStore(
    useCallback((cb: () => void) => (live ? store.subscribeChannels(mask, () => {
      const next = selRef.current(store.getSnapshot())
      if (lastRef.current === null || !Object.is(lastRef.current.value, next)) { lastRef.current = { value: next }; cb() }
    }) : noopSubscribe()), [live, mask]),
    get,
    () => selector(snap),
  )
}

function SessionStatus({ status }: { status: string }): ReactElement {
  if (status === 'waiting') return <AgentOrb state="needs" size={14} label="Needs input" />
  const background = status === 'working' || status === 'running' ? 'var(--x-activity)' : status === 'failed' || status === 'error' ? 'var(--x-failed)' : 'var(--x-done)'
  return <span className="sess__dot" data-status={status} style={{ background }} />
}
const workspaceLabel = (cwd: string): string => cwd.replaceAll('\\', '/').split('/').filter(Boolean).at(-1) || 'workspace'
const announcerMessageOf = (snap: Snapshot): string =>
  snap.approval ? `Approval required for ${snap.approval.toolName || 'a tool call'}`
  : snap.question?.replyState === 'reviewing' ? 'Superagent is reviewing a question'
  : snap.question ? 'The agent is asking a question'
  : snap.turnActive ? (snap.retryProgress ? retryProgressLabel(snap.retryProgress) : 'Working')
  : snap.submissionPending ? 'Starting'
  : snap.failed ? `Turn failed: ${snap.failed.error}`
  : snap.connection === 'offline' ? 'Disconnected from the workspace runtime'
  : snap.turnCount > 0 ? 'Finished' : ''

function Announcer({ snap }: { snap: Snapshot }): ReactElement {
  const message = useLiveSelector(snap, announcerMessageOf, SLICE_COMPOSER | SLICE_CONNECTION | SLICE_TRANSCRIPT)
  return <p className="sr-only" role="status" aria-live="polite" aria-atomic="true">{message}</p>
}

const RAIL_LABELS: Readonly<Record<RailPanel, string>> = {
  subagents: 'Subagents', swarm: 'Immortals Board', btw: 'Side question', docs: 'Artifacts', files: 'Project files',
  outputs: 'Outputs', review: 'Source control', terminal: 'Terminal', background: 'Background', browser: 'Browser', usage: 'Usage', activity: 'Activity',
}
const railLabel = (rail: RailPanel): string => RAIL_LABELS[rail]
const CARET = <span className="caret" />
const thinkingTailOf = (text: string, max = 110): string => { const clean = (text.split('\n').findLast(l => l.trim()) ?? '').trim(); return clean.length > max ? `…${clean.slice(-(max - 1))}` : clean }
const toolLabelOf = (verb: string): string => { const s = verb.replace(/[_-]+/g, ' ').trim(); return s ? s[0]!.toUpperCase() + s.slice(1) : '' }
function composerPhraseOf(snap: Snapshot, now: number): string {
  if (snap.networkRetrying) return snap.retryProgress ? retryProgressLabel(snap.retryProgress, now) : LEGACY_RETRY_LABEL
  if (snap.question?.replyState === 'reviewing') return 'Superagent is reviewing a question…'
  if (snap.question?.replyState === 'sending') return 'Sending answer…'
  if (snap.question?.replyState === 'checking') return 'Checking reply access…'
  if (snap.question?.replyState === 'stopping') return 'Stopping this turn…'
  if (snap.question?.replyState === 'locked' || snap.question?.replyState === 'unavailable') return 'Reply unavailable in this window'
  if (snap.approval || snap.question) return 'Waiting for you'
  const liveFocus = snap.liveFocus?.trim()
  if (liveFocus) return liveFocus
  const action = currentActionOf(snap)?.verb
  if (action) return action
  const last = snap.blocks.at(-1)
  const heading = last?.kind === 'thinking' && last.streaming ? thinkingHeadingOf(last.text) : undefined
  return heading ? `${heading}…` : 'Thinking…'
}
const ttftOf = (ms: number): string => ms < 1_000 ? `${Math.round(ms)}ms` : `${(ms / 1_000).toFixed(1)}s`
const compactTokensOf = (t: number): string => t < 1_000 ? String(Math.round(t)) : t < 1_000_000 ? `${(t / 1_000).toFixed(t < 10_000 ? 1 : 0)}K` : `${(t / 1_000_000).toFixed(1)}M`

export { parseGoal }
export const CONVERSATION_COLUMN_WIDTH = 728
export const THREAD_DETAILS_MIN_GUTTER = 276

const viewportWidth = (): number => typeof window === 'undefined' ? 1440 : window.innerWidth
function subscribeViewportWidth(notify: () => void): () => void {
  window.addEventListener('resize', notify)
  return () => window.removeEventListener('resize', notify)
}

interface DetailsLayout {
  readonly vibesStyle: boolean; readonly isVscode: boolean; readonly noWorkspace: boolean
  readonly railOpen: boolean; readonly agentOpen: boolean
  readonly focused: boolean; readonly sidebarWidth: number; readonly windowWidth: number
}

function detailsAvailable(params: DetailsLayout): boolean {
  return params.vibesStyle && !params.isVscode && !params.noWorkspace && !params.railOpen && !params.agentOpen
}

export function isDetailsInlineEligible(params: DetailsLayout): boolean {
  return detailsAvailable(params) && params.windowWidth >= (params.focused ? 0 : params.sidebarWidth) + CONVERSATION_COLUMN_WIDTH + 2 * THREAD_DETAILS_MIN_GUTTER
}

export function pruneRailTabsForContext(
  tabs: readonly RailTab[], activeKey: string | null | undefined, opts: { readonly cwdChanged: boolean; readonly sessionChanged: boolean },
): { readonly tabs: readonly RailTab[]; readonly activeKey: string | null | undefined } {
  const nextTabs = tabs.filter(t => !((opts.cwdChanged && t.panel === 'files' && Boolean(t.item)) || (opts.sessionChanged && t.panel === 'docs' && Boolean(t.item))))
  const activeDropped = Boolean(activeKey && ((opts.cwdChanged && activeKey.startsWith('files:')) || (opts.sessionChanged && activeKey.startsWith('docs:'))))
  if (nextTabs.length === tabs.length && !activeDropped) return { tabs, activeKey }
  return { tabs: nextTabs, activeKey: activeDropped ? (nextTabs.length > 0 ? tabKey(nextTabs[nextTabs.length - 1]!) : null) : activeKey }
}

export interface NotificationToastItem {
  readonly id: string; readonly title: string; readonly body: string
  readonly kind?: 'artifact' | 'attention' | 'finished' | 'stopped' | 'failed'
  readonly surfaceId?: number
  readonly target?: { readonly sessionId?: string; readonly panel?: 'docs' | 'xerxes'; readonly artifactId?: string }
}

const toastIconName = (kind: NotificationToastItem['kind']): 'file' | 'warning' | 'check' | 'stop' | 'error' =>
  kind === 'artifact' ? 'file' : kind === 'attention' ? 'warning' : kind === 'failed' ? 'error' : kind === 'stopped' ? 'stop' : 'check'

export function NotificationToastStack({ toasts, onActivate, onDismiss, onPause, onResume }: {
  toasts: readonly NotificationToastItem[]; onActivate: (toast: NotificationToastItem) => void; onDismiss: (id: string) => void
  onPause?: (id: string) => void; onResume?: (toast: NotificationToastItem) => void
}): ReactElement | null {
  if (!toasts.length) return null
  return (
    <div className="notify-stack" role="region" aria-label="Notifications" aria-live="polite">
      {toasts.map(toast => {
        const clickable = Boolean(toast.target?.sessionId || toast.target?.artifactId || toast.surfaceId !== undefined)
        const actionLabel = toast.kind === 'artifact' ? 'Open' : clickable ? 'View' : ''
        return (
          <div key={toast.id} className="notify-toast" data-kind={toast.kind ?? 'finished'} role={toast.kind === 'failed' || toast.kind === 'attention' ? 'alert' : 'status'} onFocus={() => onPause?.(toast.id)} onBlur={() => onResume?.(toast)} onMouseEnter={() => onPause?.(toast.id)} onMouseLeave={() => onResume?.(toast)}>
            <button type="button" className="notify-toast__main" disabled={!clickable} onClick={() => onActivate(toast)}>
              <span className="notify-toast__icon" aria-hidden="true"><Icon name={toastIconName(toast.kind)} size={14} /></span>
              <span className="notify-toast__copy"><strong className="notify-toast__title">{toast.title}</strong>{toast.body && <span className="notify-toast__body">{toast.body}</span>}</span>
              {actionLabel && <span className="notify-toast__action" aria-hidden="true">{actionLabel} →</span>}
            </button>
            <button type="button" className="notify-toast__close" aria-label={`Dismiss ${toast.title}`} onClick={() => onDismiss(toast.id)}><Icon name="close" size={12} /></button>
          </div>
        )
      })}
    </div>
  )
}

function DesktopNotifications(): ReactElement | null {
  const navigate = useDesktopNavigation()
  const [toasts, setToasts] = useState<NotificationToastItem[]>([])
  useEffect(() => {
    if (isVscodeHost()) return
    const notice = (body: string) => setToasts(current => [{ id: 'artemis', title: 'Artemis', body, kind: 'attention' as const }, ...current.filter(t => t.id !== 'artemis')].slice(0, 3))
    return window.xerxes.onArtemis?.(command => {
      dismissArtemisGuide()
      if (command.kind === 'guide') {
        void showArtemisGuide(command.target).then(message => { if (guideNeedsNotice(message)) notice(message) }, () => notice('Could not locate that control in this window.'))
        return
      }
      if (command.kind === 'stop-task') {
        const snapshot = store.getSnapshot(), target = voiceChatTarget(snapshot)
        if (typeof target === 'string' || target.id !== command.sessionId || !snapshot.turnActive) {
          notice('No matching active task. Check the conversation and use its Stop button.'); return
        }
        // Use the daemon's session-checked voice address; never cancel a newly selected task.
        void window.xerxes.call('turn.cancel', { session_key: target.key, voice_chat: { session_id: target.id, runtime: target.runtime } })
          .then(result => { if (result.ok !== true) notice('Stop was not confirmed. Check the conversation.') }, () => notice('Could not stop the task. Check the conversation.'))
        return
      }
      if (command.kind === 'voice') return // LiveVoiceHost acknowledges before opening.
      if (command.page === 'voice' || command.page === 'settings') { store.openSettings(command.page === 'voice' ? 'voice' : undefined); return }
      store.closeSettings()
      if (command.page === 'superagent') { navigate('xerxes'); window.dispatchEvent(new Event(SHOW_VOICE_CHAT)) }
      else if (command.page === 'learned') store.openLearning()
      else { navigate(null); store.newChat() }
    })
  }, [navigate])
  useEffect(() => dismissArtemisGuide, [])
  const [paused, setPaused] = useState(false)
  const [focused, setFocused] = useState(() => typeof document !== 'undefined' && Boolean(document.hasFocus?.()))
  useEffect(() => {
    const focus = () => setFocused(true), blur = () => setFocused(false)
    window.addEventListener('focus', focus)
    window.addEventListener('blur', blur)
    const unsubscribe = window.xerxes?.onToast?.(toast => {
      setToasts(current => [toast, ...current.filter(t => t.id !== toast.id)].slice(0, 3))
    })
    return () => { unsubscribe?.(); window.removeEventListener('focus', focus); window.removeEventListener('blur', blur) }
  }, [])
  useEffect(() => {
    if (!focused || paused || !toasts.length) return
    const timeout = setTimeout(() => setToasts([]), 10_000)
    return () => clearTimeout(timeout)
  }, [focused, paused, toasts])
  const dismiss = (id: string) => { setPaused(false); setToasts(current => current.filter(t => t.id !== id)) }
  return <NotificationToastStack toasts={toasts} onDismiss={dismiss} onPause={() => setPaused(true)} onResume={() => setPaused(false)}
    onActivate={toast => {
      dismiss(toast.id)
      void window.xerxes?.activateToast?.(toast.surfaceId, toast.target).catch(error => console.warn('Could not open notification', error))
    }} />
}

function LiveRailSlot(props: {
  rail: RailPanel; snap: Snapshot; close: () => void; filesExpanded: boolean; fullWidth: boolean
  reviewTarget: { path: string; count: number }; onReviewPreviewChange: (open: boolean) => void
  filesTarget: { path: string; count: number }; artifactTarget: { id: string; count: number }
  tabs: readonly RailTab[]; activeKey: string; onSelectTab: (key: string) => void; onCloseTab: (key: string) => void
  onRetitle: (key: string, title: string) => void; toggleFilesExpanded?: () => void; setExpanded?: (open: boolean) => void; selectedAgent: string
}): ReactElement {
  const mask = props.rail === 'swarm' ? SLICE_SWARM | SLICE_CONNECTION : props.rail === 'btw' ? SLICE_SIDE_Q | SLICE_CONNECTION : props.rail === 'files' ? SLICE_SIDEBAR | SLICE_CONNECTION : SLICE_ALL
  const snap = useLiveSnap(props.snap, mask)
  return (
    <ErrorBoundary label={railLabel(props.rail)}>
      <DesktopRail
        panel={props.rail} snap={snap} close={props.close} filesExpanded={props.filesExpanded} fullWidth={props.fullWidth}
        reviewTarget={props.reviewTarget} onReviewPreviewChange={props.onReviewPreviewChange} filesTarget={props.filesTarget}
        artifactTarget={props.artifactTarget} tabs={props.tabs} activeKey={props.activeKey} onSelectTab={props.onSelectTab}
        onCloseTab={props.onCloseTab} onRetitle={props.onRetitle}
        {...(props.toggleFilesExpanded ? { toggleFilesExpanded: props.toggleFilesExpanded } : {})}
        {...(props.setExpanded ? { setExpanded: props.setExpanded } : {})}
        activityDetails={<ActivityDetails snap={snap} selectedAgent={props.selectedAgent} />}
      />
    </ErrorBoundary>
  )
}

function LiveSheetSlot({ panel, snap: propSnap, close }: { panel: Exclude<DesktopPanel, null>; snap: Snapshot; close: () => void }): ReactElement {
  const snap = useLiveSnap(propSnap, SLICE_ALL)
  return <DesktopSheet panel={panel} snap={snap} close={close} activityDetails={<ActivityDetails snap={snap} />} />
}

export function App(): ReactElement {
  const snap = useSyncExternalStore(
    useCallback((cb: () => void) => store.subscribeChannels(SLICE_SHELL, cb), []),
    store.getSnapshot,
  )
  useEffect(() => { store.start() }, [])
  return <LiveShellContext.Provider value={true}><Shell snap={snap} /></LiveShellContext.Provider>
}

/** Presentational shell — pure over the snapshot, SSR-friendly. */
export function Shell({ snap }: { snap: Snapshot }): ReactElement {
  const [trafficLights, setTrafficLights] = useState(true)
  useEffect(() => {
    let current = true, received = false
    const update = (state: { trafficLights: boolean }) => { if (current) setTrafficLights(state.trafficLights) }
    const unsubscribe = window.xerxes.onWindowChrome?.(state => { received = true; update(state) })
    void window.xerxes.getWindowChrome?.().then(state => { if (!received) update(state) }).catch(() => {})
    try { void window.xerxes.setNotifications?.((typeof localStorage === 'undefined' ? null : localStorage.getItem('xerxes.notifications')) !== '0') } catch {}
    return () => { current = false; unsubscribe?.() }
  }, [])
  const [panel, setPanel] = useState<DesktopPanel>(null)
  const { layout: storedLayout, setLayout } = usePanelLayout()
  const vibesStyle = useVibesStyle()
  const layout = vibesStyle ? vibesPanelLayout(storedLayout) : storedLayout
  const inbox = useThreadInbox()
  const [inlineDetailsHidden, setInlineDetailsHidden] = useState(false)
  const [detailsPopoverOpen, setDetailsPopoverOpen] = useState(false)
  const [terminalDrawerOpen, setTerminalDrawerOpen] = useState(false)
  const [terminalDrawerHeight, setTerminalDrawerHeight] = useState<number>(loadTerminalDrawerHeight)
  const lastRailRef = useRef<RailPanel | null>(null)
  const [narrowNavigation, setNarrowNavigation] = useState(false)
  // Electron may restore/maximize between render and subscription. React rechecks
  // this snapshot on subscription, even if the resize event was already missed.
  const windowWidth = useSyncExternalStore(subscribeViewportWidth, viewportWidth, viewportWidth)
  useEffect(() => {
    if (snap.connection !== 'online' || !snap.cwd) return
    const sync = () => { if (!pageIsInactive()) void store.refreshBranch() }
    const onFocus = () => { void store.refreshBranch() }
    const onVis = () => { if (typeof document !== 'undefined' && document.visibilityState === 'visible') void store.refreshBranch() }
    window.addEventListener('focus', onFocus); document.addEventListener('visibilitychange', onVis)
    const timer = setInterval(sync, 4_000)
    return () => { window.removeEventListener('focus', onFocus); document.removeEventListener('visibilitychange', onVis); clearInterval(timer) }
  }, [snap.connection, snap.cwd, snap.currentId])
  useEffect(() => { if (snap.connection === 'online' && snap.cwd && !snap.turnActive) void store.refreshBranch() }, [snap.connection, snap.cwd, snap.turnActive])
  const narrow = windowWidth < 640
  const focused = narrow ? !narrowNavigation : vibesStyle ? !layout.threadsOpen : layout.sidebarHidden
  const [railChoice, setRailChoice] = useState<string | null | undefined>(undefined)
  const [railTabs, setRailTabs] = useState<readonly RailTab[]>([])
  const [dismissedActiveSwarmId, setDismissedActiveSwarmId] = useState('')
  useEffect(() => { if (!snap.swarm?.active) setDismissedActiveSwarmId('') }, [snap.swarm?.active, snap.currentId])
  const [filesExpanded, setFilesExpanded] = useState(false)
  const [reviewTarget, setReviewTarget] = useState({ path: '', count: 0 })
  const [reviewPreviewOpen, setReviewPreviewOpen] = useState(false)
  const onReviewPreviewChange = useCallback((open: boolean) => { setReviewPreviewOpen(open); if (open) setReviewTarget(t => ({ ...t, path: '' })) }, [])
  const [filesTarget, setFilesTarget] = useState({ path: '', count: 0 })
  const [artifactTarget, setArtifactTarget] = useState({ id: '', count: 0 })
  const [selectedAgent, setSelectedAgent] = useState('')
  const [page, setPage] = useState<DesktopPageName | null>(null)
  // Pages hide the conversation inspector until a link on that page opens it.
  // Keep the page mounted so the draft and scroll position survive the preview.
  const [pageInspector, setPageInspector] = useState(false)
  useEffect(() => { setPageInspector(false) }, [page])
  const shownPanel: RailPanel = railChoice ? panelOfKey(railChoice) : 'activity'
  const listOnly = shownPanel === 'review' && !reviewPreviewOpen
  const panelMin = listOnly ? REVIEW_LIST_SIZE.min : PANEL_SIZES[shownPanel].min
  const preferredWidth = listOnly ? layout.reviewListWidth ?? REVIEW_LIST_SIZE.width : panelWidthOf(layout, shownPanel)
  const split = vibesStyle ? deskSplit(windowWidth, focused ? 0 : layout.sidebarWidth, layout.conversationWidth) : null
  const inspectorMax = Math.max(panelMin, windowWidth - (focused ? 0 : layout.sidebarWidth) - CHAT_MIN_WIDTH)
  const panelWidth = split ? split.sheet : Math.max(panelMin, Math.min(inspectorMax, preferredWidth))
  const contextRequiresFullWidth = split ? split.full : windowWidth < (focused ? 0 : layout.sidebarWidth) + panelWidth + CHAT_MIN_WIDTH
  const railKey = railChoice === undefined ? (vibesStyle ? (!snap.noWorkspace && !contextRequiresFullWidth && !isBlankTask(snap) ? (snap.changes.length > 0 ? 'review' : 'activity') : null) : (!snap.noWorkspace && !contextRequiresFullWidth ? 'activity' : null)) : railChoice
  const rail: RailPanel | null = railKey ? panelOfKey(railKey) : null
  if (rail) lastRailRef.current = rail
  const agentOpen = page === null && Boolean(selectedAgent)
  const detailsLayout = { vibesStyle, isVscode: isVscodeHost(), noWorkspace: Boolean(snap.noWorkspace), railOpen: rail !== null, agentOpen, focused: vibesStyle ? false : focused, sidebarWidth: layout.sidebarWidth, windowWidth }
  const canShowDetails = page === null && detailsAvailable(detailsLayout)
  const detailsMode = isDetailsInlineEligible(detailsLayout) ? 'inline' : 'popover'
  const detailsOpen = canShowDetails && (detailsMode === 'inline' ? !inlineDetailsHidden : detailsPopoverOpen)
  useEffect(() => { if (!canShowDetails || detailsMode === 'inline') setDetailsPopoverOpen(false) }, [canShowDetails, detailsMode])
  const entryTabs = rail && railKey && !railTabs.some(t => tabKey(t) === railKey) ? openTab(railTabs, { panel: rail }, railKey) : railTabs
  const activeSwarmIdentity = snap.swarm?.active ? (snap.swarm.session_id || snap.currentId || 'active') : ''
  const shownTabs = activeSwarmIdentity && dismissedActiveSwarmId !== activeSwarmIdentity && !entryTabs.some(t => t.panel === 'swarm') ? openTab(entryTabs, { panel: 'swarm' }, railKey ?? undefined) : entryTabs
  const railTabsRef = useRef(shownTabs); railTabsRef.current = shownTabs
  const railChoiceRef = useRef(railChoice); railChoiceRef.current = railChoice
  const prevCwdRef = useRef(snap.cwd), prevSessionIdRef = useRef(snap.currentId)
  const setRail = useCallback((next: RailPanel | null, item?: string, title?: string): void => {
    if (next === null) { setPageInspector(false); setFilesExpanded(false); setRailChoice(null); return }
    if (next === 'swarm') setDismissedActiveSwarmId('')
    if (next === 'btw' && !store.getSnapshot().sideQuestionOpen) store.openSideQuestion()
    lastRailRef.current = next
    const tab: RailTab = item ? { panel: next, item, ...(title ? { title } : {}) } : { panel: next }
    const key = tabKey(tab)
    setRailTabs(openTab(railTabsRef.current, tab, key)); setRailChoice(key)
  }, [])
  const toggleRightPanel = (): void => {
    if (rail !== null) { setRail(null); store.closeSwarmBoard(); store.closeSideQuestion() }
    else if (shownTabs.length > 0 || lastRailRef.current !== null) setRail(lastRailRef.current ?? shownTabs[shownTabs.length - 1]!.panel)
    else setRail(vibesStyle && snap.changes.length > 0 ? 'review' : 'activity')
  }
  const toggleTerminalDrawer = () => setTerminalDrawerOpen(v => !v)
  const toggleDetails = () => {
    if (!canShowDetails) return
    if (detailsMode === 'inline') setInlineDetailsHidden(v => !v)
    else setDetailsPopoverOpen(v => !v)
  }
  const toggleSidebar = () => narrow ? setNarrowNavigation(v => !v) : setLayout(vibesStyle ? { threadsOpen: focused } : { sidebarHidden: !focused })
  useEffect(() => { setNarrowNavigation(false) }, [snap.currentId])
  useSidebarAutoHide({ open: !focused, menuOpen: snap.wsMenuOpen || snap.sessionMenu !== null, hide: toggleSidebar })
  type NavEntry = { readonly sessionId: string; readonly page: DesktopPageName | null }
  const [navHistory, setNavHistory] = useState<{ readonly entries: readonly NavEntry[]; readonly index: number }>(() => ({ entries: snap.currentId || page ? [{ sessionId: snap.currentId, page }] : [], index: snap.currentId || page ? 0 : -1 }))
  const navReplaying = useRef(false)
  useEffect(() => {
    if (!snap.currentId && page === null) return
    if (navReplaying.current) { navReplaying.current = false; return }
    setNavHistory(cur => {
      const top = cur.entries[cur.index]
      if (top && top.sessionId === snap.currentId && top.page === page) return cur
      const entries = [...cur.entries.slice(0, cur.index + 1), { sessionId: snap.currentId, page }].slice(-40)
      return { entries, index: entries.length - 1 }
    })
  }, [snap.currentId, page])
  const canGoBack = navHistory.index > 0, canGoForward = navHistory.index >= 0 && navHistory.index < navHistory.entries.length - 1
  const visitNavEntry = useCallback((entry: NavEntry): void => {
    navReplaying.current = true; setPage(entry.page); setPanel(null); setSelectedAgent('')
    if (entry.sessionId && entry.sessionId !== store.getSnapshot().currentId) void store.openSession(entry.sessionId)
  }, [])
  const goBack = useCallback(() => { if (!canGoBack) return; const i = navHistory.index - 1, t = navHistory.entries[i]; if (!t) return; setNavHistory(c => ({ ...c, index: i })); visitNavEntry(t) }, [navHistory, canGoBack, visitNavEntry])
  const goForward = useCallback(() => { if (!canGoForward) return; const i = navHistory.index + 1, t = navHistory.entries[i]; if (!t) return; setNavHistory(c => ({ ...c, index: i })); visitNavEntry(t) }, [navHistory, canGoForward, visitNavEntry])
  const t3ActionRef = useRef({ toggleTerminalDrawer, toggleDetails, toggleRightPanel, inbox }); t3ActionRef.current = { toggleTerminalDrawer, toggleDetails, toggleRightPanel, inbox }
  useEffect(() => {
    const onAction = (e: Event) => {
      const d = (e as CustomEvent<unknown>).detail
      if (d === 'toggle-terminal-drawer') t3ActionRef.current.toggleTerminalDrawer()
      else if (d === 'toggle-thread-details') t3ActionRef.current.toggleDetails()
      else if (d === 'toggle-right-panel') t3ActionRef.current.toggleRightPanel()
      else if (d === 'toggle-sidebar-view') t3ActionRef.current.inbox.setViewMode(t3ActionRef.current.inbox.state.viewMode === 'inbox' ? 'folders' : 'inbox')
    }
    window.addEventListener('xerxes:t3-action', onAction); return () => window.removeEventListener('xerxes:t3-action', onAction)
  }, [])
  const chrome: WindowChromeState = {
    sidebarVisible: !focused, inspectorOpen: rail !== null, toggleSidebar,
    detailsOpen, detailsMode, ...(canShowDetails ? { toggleDetails } : {}), terminalDrawerOpen, terminalDrawerHeight, setTerminalDrawerHeight,
    toggleTerminalDrawer, toggleRightPanel, canGoBack, canGoForward, goBack, goForward, inbox,
  }
  const taskSurface = page === null || (pageInspector && rail !== null)
  const contextFull = taskSurface && Boolean(rail && (filesExpanded || contextRequiresFullWidth))
  const navigate = useCallback((next: DesktopPanel, filePath?: string): void => {
    if (next === 'review') setReviewTarget(t => ({ path: filePath ?? '', count: t.count + 1 }))
    if (next === 'docs' && filePath) { setArtifactTarget(t => ({ id: filePath, count: t.count + 1 })); setFilesExpanded(false) }
    if (next === 'activity' && filePath) { setSelectedAgent(filePath); setPage(null); setPanel(null); return }
    if (next === 'activity') requestAnimationFrame(() => document.querySelector('.desktop-rail .studio-sheet-content')?.scrollTo({ top: 0 }))
    if (next === 'files' && filePath) {
      const p = workspaceFilePath(filePath, snap.cwd)
      setFilesTarget(t => ({ path: filePath, count: t.count + 1 }))
      setPageInspector(page !== null)
      setRail('files', p, p.split('/').filter(Boolean).at(-1) ?? p)
    }
    else if (next !== null && (RAIL_PANELS as readonly string[]).includes(next)) { setPage(null); setRail(next as RailPanel, next === 'docs' ? filePath : undefined) }
    else if (next === 'agents' || next === 'xerxes' || next === 'extensions' || next === 'artifacts' || next === 'schedules') { setPage(next); setPanel(null); setSelectedAgent('') }
    else if (next === null) { if (page && (filesExpanded || contextRequiresFullWidth)) setRail(null); setPage(null); setPanel(null); setSelectedAgent(''); store.closeLearning(); store.closeSwarmBoard() }
    else setPanel(next)
  }, [snap.cwd, page, filesExpanded, contextRequiresFullWidth, setRail])
  const openWidgetArtifact = useCallback((id: string) => navigate('docs', id), [navigate])
  const pendingArtifact = useRef<{ sessionId?: string; artifactId: string } | null>(null)
  const handleExternalNavigate = (target: { sessionId?: string; panel?: 'docs' | 'xerxes'; artifactId?: string }): void => {
    const current = store.getSnapshot().currentId
    if (target.panel === 'xerxes') { navigate('xerxes'); return }
    if (target.artifactId) pendingArtifact.current = { artifactId: target.artifactId, ...(target.sessionId ? { sessionId: target.sessionId } : {}) }
    if (target.sessionId && target.sessionId !== current) { void store.openSession(target.sessionId); return }
    if (target.artifactId) { pendingArtifact.current = null; navigate('docs', target.artifactId); return }
    if (target.sessionId) {
      const owner = store.getSnapshot()
      if (owner.factoryBoard?.open) store.showFactoryBoard(owner, false)
      navigate(null)
    }
  }
  useEffect(() => window.xerxes.onNavigate?.(handleExternalNavigate), [])
  useEffect(() => {
    setPanel(null); setPage(null); setSelectedAgent(''); setFilesExpanded(false)
    const cwdChanged = prevCwdRef.current !== snap.cwd, sessionChanged = prevSessionIdRef.current !== snap.currentId
    prevCwdRef.current = snap.cwd; prevSessionIdRef.current = snap.currentId
    if (cwdChanged || sessionChanged) {
      const pruned = pruneRailTabsForContext(railTabsRef.current, railChoiceRef.current, { cwdChanged, sessionChanged })
      if (pruned.tabs !== railTabsRef.current) setRailTabs(pruned.tabs)
      if (pruned.activeKey !== railChoiceRef.current) { setRailChoice(pruned.activeKey); if (pruned.activeKey === null) lastRailRef.current = null }
      if (cwdChanged) { setFilesTarget({ path: '', count: 0 }); setReviewTarget({ path: '', count: 0 }) }
      if (sessionChanged) setArtifactTarget({ id: '', count: 0 })
    }
    const pending = pendingArtifact.current
    if (pending && (!pending.sessionId || pending.sessionId === snap.currentId)) { pendingArtifact.current = null; navigate('docs', pending.artifactId) }
  }, [snap.cwd, snap.currentId, snap.sessionOpenRevision])
  useEffect(() => { if (snap.learningOpen) { setPage('extensions'); setPanel(null); setFilesExpanded(false); if (contextRequiresFullWidth) setRail(null) } }, [snap.learningOpenRevision])
  useEffect(() => { if (snap.swarmOpen) { setPage(null); setPanel(null); setSelectedAgent(''); setRail('swarm') } }, [snap.swarmOpenRevision])
  useEffect(() => {
    if (snap.sideQuestionOpen) { setPage(null); setPanel(null); setSelectedAgent(''); setRail('btw') }
    else if (rail === 'btw' || railTabsRef.current.some(t => t.panel === 'btw')) {
      const next = closeTab(railTabsRef.current, 'btw', railKey ?? 'btw')
      setRailTabs(next.tabs); setRailChoice(next.active)
      if (next.active === null) { setFilesExpanded(false); lastRailRef.current = null }
    }
  }, [snap.sideQuestionOpen, snap.sideQuestionOpenRevision])
  return (
    <DesktopNavigation.Provider value={navigate}><WidgetSessionContext.Provider value={snap.sessionKey}><WidgetOpenArtifactContext.Provider value={openWidgetArtifact}><ActivityVisible.Provider value={rail === 'activity'}><WindowChrome.Provider value={chrome}>
    <div className={`app atelier${trafficLights ? '' : ' app--no-traffic-lights'}${focused ? ' atelier--focus' : ''}${narrow ? ' app--narrow' : ''}${vibesStyle ? ' desk' : ''}`} style={{ '--sidebar-width': `${layout.sidebarWidth}px`, '--inspector-width': `${panelWidth}px`, ...(split ? { '--conversation-pane': `${split.conversation}px` } : {}) } as React.CSSProperties}>
      <FirstRunSetup snap={snap} />
      {vibesStyle && <DeskHeader snap={snap} page={page} windowWidth={windowWidth} narrow={narrow} />}
      <LiveVoiceHost requests={<InteractionCard snap={snap} />}>
      <div className="app__body" data-context-full={contextFull || undefined} data-review={(rail === 'review' && contextFull) || undefined}>
        <Sidebar snap={snap} page={page} />
        {narrow && narrowNavigation && <div className="side-scrim" aria-hidden="true" onClick={() => setNarrowNavigation(false)} />}
        {!focused && <PanelDivider label="Resize sessions" value={layout.sidebarWidth} min={180} max={360} onChange={sidebarWidth => setLayout({ sidebarWidth })} />}
        {snap.noWorkspace ? snap.storageScope?.startsWith('ssh:') ? <RemoteWorkspaceGate /> : <WorkspaceGate /> : <ErrorBoundary label="This conversation"><Chat snap={snap} page={page} agent={agentOpen ? selectedAgent : ''} openAgent={setSelectedAgent} /></ErrorBoundary>}
        {!rail && !snap.noWorkspace && taskSurface && !vibesStyle && <FloatingRail open={navigate} swarmActive={Boolean(snap.swarm?.active)} externalAcp={isExternalAcpBinding(snap.acpBinding)} showImmortals={showsImmortalsForSession(snap)} />}
        {rail && taskSurface && split && <PanelDivider label="Resize conversation" value={split.conversation} min={CONVERSATION_MIN} max={split.max} onChange={conversationWidth => setLayout({ conversationWidth })} />}
        {rail && taskSurface && !split && <PanelDivider label="Resize inspector" value={panelWidth} min={panelMin} max={inspectorMax} reverse onChange={width => setLayout(listOnly ? { reviewListWidth: width } : { panelWidths: { ...layout.panelWidths, [rail]: width } })} />}
        {rail && taskSurface && (
          <LiveRailSlot
            rail={rail} snap={snap} close={() => { setRail(null); store.closeSwarmBoard(); store.closeSideQuestion() }}
            filesExpanded={filesExpanded} fullWidth={contextFull} reviewTarget={reviewTarget} onReviewPreviewChange={onReviewPreviewChange}
            filesTarget={filesTarget} artifactTarget={artifactTarget} tabs={shownTabs} activeKey={railKey ?? rail}
            onSelectTab={key => setRailChoice(key)}
            onCloseTab={key => {
              if (key === 'swarm') { store.closeSwarmBoard(); if (activeSwarmIdentity) setDismissedActiveSwarmId(activeSwarmIdentity) }
              if (key === 'btw') store.closeSideQuestion()
              const next = closeTab(shownTabs, key, railKey ?? rail)
              setRailTabs(next.tabs); setRailChoice(next.active ?? (vibesStyle && !page ? 'review' : null))
              if (next.active === null) { setPageInspector(false); setFilesExpanded(false); lastRailRef.current = null }
            }}
            onRetitle={(key, title) => setRailTabs(tabs => retitleTab(tabs, key, title))}
            {...(!contextRequiresFullWidth ? { toggleFilesExpanded: () => setFilesExpanded(v => !v), setExpanded: setFilesExpanded } : {})}
            selectedAgent={agentOpen ? selectedAgent : ''}
          />
        )}
        {!snap.noWorkspace && (typeof window === 'undefined' || typeof window.xerxes?.onToast !== 'function') && <ArtifactToast sessionId={snap.currentId} showingArtifacts={rail === 'docs'} />}
      </div>
      <DesktopNotifications />
      <FindBar /><Shortcuts /><Announcer snap={snap} /><SettingsModal snap={snap} /><AppUpdatePrompt update={snap.appUpdate} />
      </LiveVoiceHost>
      <div className="notice-stack"><HubHealthNotice /></div>
      {snap.taskModalOpen && <TaskModal snap={snap} />}
      {snap.paletteOpen && <CommandPalette snap={snap} />}
      {snap.searchOpen && <SessionSearch snap={snap} />}
      {snap.wsMenuOpen && <WorkspaceMenu snap={snap} />}
      {snap.sessionMenu && <SessionMenu menu={snap.sessionMenu} />}
      {panel && <LiveSheetSlot panel={panel} snap={snap} close={() => setPanel(null)} />}
      {(snap.workspaceBusy || snap.workspaceError) && <div className="workspace-notice" role={snap.workspaceError ? 'alert' : 'status'}><span>{snap.workspaceError || 'Opening workspace…'}</span>{snap.workspaceError && <button aria-label="Dismiss workspace error" onClick={() => store.clearWorkspaceError()}><Icon name="close" size={13} /></button>}</div>}
      <GlobalKeys
        snap={snap}
        closeSurface={detailsOpen && detailsMode === 'popover' ? () => setDetailsPopoverOpen(false) : page && pageInspector && rail && !panel ? () => setRail(null) : panel || page ? () => { setPanel(null); setPage(null) } : null}
        toggleTerminalDrawer={toggleTerminalDrawer} toggleRightPanel={toggleRightPanel} undoInbox={inbox.undo ? inbox.applyUndo : null}
        toggleSwarm={() => {
          if (rail === 'swarm') {
            store.closeSwarmBoard(); if (activeSwarmIdentity) setDismissedActiveSwarmId(activeSwarmIdentity)
            const next = closeTab(shownTabs, 'swarm', railKey ?? 'swarm')
            setRailTabs(next.tabs); setRailChoice(next.active); if (next.active === null) setFilesExpanded(false)
          } else store.openSwarmBoard()
        }}
      />
    </div>
    </WindowChrome.Provider></ActivityVisible.Provider></WidgetOpenArtifactContext.Provider></WidgetSessionContext.Provider></DesktopNavigation.Provider>
  )
}

// ── Top bar ─────────────────────────────────────────────────────────────

interface WindowChromeState {
  readonly sidebarVisible: boolean; readonly inspectorOpen: boolean; readonly toggleSidebar: () => void
  readonly detailsOpen?: boolean; readonly detailsMode?: 'inline' | 'popover'; readonly toggleDetails?: () => void
  readonly terminalDrawerOpen?: boolean; readonly terminalDrawerHeight?: number; readonly setTerminalDrawerHeight?: (height: number) => void
  readonly toggleTerminalDrawer?: () => void; readonly toggleRightPanel?: () => void
  readonly canGoBack?: boolean; readonly canGoForward?: boolean; readonly goBack?: () => void; readonly goForward?: () => void
  readonly inbox?: ReturnType<typeof useThreadInbox>
}

const WindowChrome = createContext<WindowChromeState>({ sidebarVisible: true, inspectorOpen: false, toggleSidebar: () => {} })

function SidebarToggle(): ReactElement {
  const chrome = useContext(WindowChrome), vibes = useVibesStyle()
  return <button type="button" className="studio-icon window-toggle" title="Toggle sidebar" aria-label="Toggle sidebar" aria-expanded={chrome.sidebarVisible} aria-controls="session-sidebar" onClick={chrome.toggleSidebar}>{vibes ? <T3Icon name="panelLeft" size={15} /> : <Icon name="sidebar" />}</button>
}

export function FloatingRail({ open, swarmActive = false, externalAcp = false, showImmortals }: { open: (panel: DesktopPanel) => void; swarmActive?: boolean; externalAcp?: boolean; showImmortals?: boolean }): ReactElement {
  const vibes = useVibesStyle()
  const allItems = [
    { panel: 'subagents', icon: 'agents', label: 'Subagents' },
    { panel: 'swarm', icon: 'tree', label: swarmActive ? 'Immortals (active)' : 'Immortals' },
    { panel: 'btw', icon: 'chat', label: 'Side question' },
    { panel: 'docs', icon: 'stack', label: 'Artifacts' },
    { panel: 'review', icon: 'changes', label: 'Changes' },
    { panel: 'files', icon: 'folder', label: 'Files' },
    { panel: 'terminal', icon: 'terminal', label: 'Terminal' },
    { panel: 'activity', icon: vibes ? 'listBullets' : 'activity', label: 'Activity' },
  ] as const
  const items = (showImmortals ?? (!externalAcp || swarmActive)) ? allItems : allItems.filter(i => i.panel !== 'swarm')
  return <nav className="floatrail" aria-label="Open a side panel">
    <button type="button" title="Search sessions" aria-label="Search sessions" onClick={() => store.openSessionSearch()}><Icon name="search" size={16} /></button>
    {items.map(i => <button key={i.panel} type="button" data-live={(i.panel === 'swarm' && swarmActive) || undefined} title={i.label} aria-label={i.label} onClick={() => open(i.panel)}><Icon name={i.icon} size={16} /></button>)}
  </nav>
}

function WorkspaceTools(_props: { snap: Snapshot; inspectorOpen: boolean }): ReactElement {
  return <div className="top__actions" role="group" aria-label="Workspace tools"><button type="button" className="top__search" title="Search sessions" aria-label="Search sessions" onClick={() => store.openSessionSearch()}><Icon name="search" /></button></div>
}

function RuntimeStatus({ snap, compact = false, iconOnly = false }: { snap: Pick<Snapshot, 'appUpdate' | 'connection' | 'daemonWarning' | 'error' | 'noWorkspace' | 'runtimeBlockers' | 'runtimeUpdate' | 'runtimeUpdateMessage' | 'storageScope'>; compact?: boolean; iconOnly?: boolean }): ReactElement {
  const navigate = useDesktopNavigation()
  const [expanded, setExpanded] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null), popup = useRef<HTMLDivElement>(null)
  const busy = snap.runtimeUpdate === 'checking' || snap.runtimeUpdate === 'restarting'
  const label = snap.noWorkspace ? snap.storageScope?.startsWith('ssh:') ? 'SSH connection' : 'Choose workspace' : busy ? 'Updating runtime…' : snap.runtimeUpdate === 'waiting' ? snap.runtimeUpdateMessage?.includes('goal round') ? 'Update after this goal round' : 'Update waiting for idle' : snap.connection === 'offline' ? connectionFailureKind(snap.error) === 'transport' ? 'Runtime offline' : 'Workspace needs attention' : snap.connection === 'connecting' ? 'Connecting…' : snap.daemonWarning ? 'Runtime update available' : 'Connected'
  useLayoutEffect(() => {
    if (!expanded) return
    const place = () => {
      const anchor = trigger.current?.getBoundingClientRect(), panel = popup.current
      if (!anchor || !panel) return
      panel.style.left = Math.max(8, Math.min(anchor.left, window.innerWidth - panel.offsetWidth - 8)) + 'px'
      const top = anchor.top > panel.offsetHeight + 16 ? anchor.top - panel.offsetHeight - 8 : anchor.bottom + 8
      panel.style.top = Math.max(8, Math.min(top, window.innerHeight - panel.offsetHeight - 8)) + 'px'
    }
    place(); popup.current?.focus()
    const dismiss = (e: MouseEvent) => { if (e.target instanceof Node && !popup.current?.contains(e.target) && !trigger.current?.contains(e.target)) setExpanded(false) }
    const escape = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); setExpanded(false); trigger.current?.focus() } }
    window.addEventListener('resize', place); document.addEventListener('mousedown', dismiss); document.addEventListener('keydown', escape)
    return () => { window.removeEventListener('resize', place); document.removeEventListener('mousedown', dismiss); document.removeEventListener('keydown', escape) }
  }, [expanded, label, snap.daemonWarning, snap.runtimeUpdateMessage])
  return <>
    {iconOnly ? (
      <button ref={trigger} type="button" className={`t3-icon-btn t3-runtime-icon${snap.daemonWarning ? ' has-update' : ''}${snap.connection === 'offline' ? ' is-offline' : ''}`} title={label} aria-label={'Workspace runtime: ' + label} aria-expanded={expanded} aria-haspopup="dialog" onClick={() => setExpanded(v => !v)}><T3Icon name="circleArrowUp" size={15} /></button>
    ) : (
      <button ref={trigger} type="button" className={'runtime-status' + (compact ? ' runtime-status--compact' : '')} aria-label={'Workspace runtime: ' + label} aria-expanded={expanded} aria-haspopup="dialog" onClick={() => setExpanded(v => !v)}>
        <span className="runtime-status__dot" data-state={snap.connection} data-warning={Boolean(snap.daemonWarning)} aria-hidden="true" /><span>{label}</span>
      </button>
    )}
    {expanded && createPortal(<div ref={popup} className="runtime-popover" role="dialog" aria-label="Workspace runtime" tabIndex={-1}>
      <header><strong>Workspace runtime</strong><button type="button" aria-label="Close runtime status" onClick={() => { setExpanded(false); trigger.current?.focus() }}><Icon name="close" size={13} /></button></header>
      <p role="status" aria-live="polite">{snap.connection === 'online' ? 'Connected to this workspace' : label}</p>
      {snap.daemonWarning && <><strong>App and runtime versions differ</strong><p>{snap.daemonWarning}</p></>}
      {snap.runtimeUpdateMessage && <p role="status">{snap.runtimeUpdateMessage}</p>}
      {snap.daemonWarning && snap.runtimeUpdate === 'waiting' ? <>
        {(snap.runtimeBlockers?.length ?? 0) > 0 && <><p>Still running:</p><ul className="runtime-popover__blockers">{snap.runtimeBlockers!.map(item => <li key={item}>{item}</li>)}</ul></>}
        <p>Restarting now stops that work. Goals pick up again in the new runtime.</p>
        <div className="runtime-popover__actions"><button type="button" onClick={() => { setExpanded(false); navigate('activity') }}>Review activity</button><button type="button" className="runtime-popover__danger" disabled={busy} onClick={() => void store.restartRuntimeNow()}>Restart now</button></div>
      </> : snap.daemonWarning?.startsWith('The app is older')
        ? <><p>{isVscodeHost() ? 'Update the Xerxes extension, then reload the window. Your tasks keep running meanwhile.' : 'Update this app to match the runtime. Your tasks keep running meanwhile.'}</p>{!isVscodeHost() && <div className="runtime-popover__actions"><button type="button" disabled={snap.appUpdate?.phase === 'checking' || snap.appUpdate?.phase === 'downloading'} onClick={() => { setExpanded(false); void store.appUpdateAction('check') }}>Check for app updates</button></div>}</>
        : snap.daemonWarning && <><p>The current runtime keeps your tasks running. Review activity before restarting.</p><div className="runtime-popover__actions"><button type="button" onClick={() => { setExpanded(false); navigate('activity') }}>Review activity</button><button type="button" disabled={busy} onClick={() => void store.restartDaemon()}>Restart workspace runtime</button></div></>}
      {!snap.daemonWarning && snap.connection !== 'online' && <button type="button" onClick={() => { setExpanded(false); navigate('workspace') }}>Open workspace settings</button>}
    </div>, document.body)}
  </>
}

// ── Workspace switcher menu (mockup 16) ─────────────────────────────────

function WorkspaceTrigger({ snap, className, children, newThread = false, showCaret = true }: { snap: Snapshot; className: string; children: React.ReactNode; newThread?: boolean; showCaret?: boolean }): ReactElement {
  const name = workspaceLabel(snap.cwd) || 'No workspace'
  return <button type="button" className={className} data-workspace-trigger="" aria-expanded={snap.wsMenuOpen} aria-label={`Switch workspace, ${name}`} aria-haspopup="dialog"
    title={newThread ? 'Choose a workspace for this new thread' : snap.cwd ? `${snap.cwd} (switch workspace)` : 'Choose workspace'} disabled={snap.workspaceBusy}
    onClick={e => { e.currentTarget.focus({ preventScroll: true }); store.openWorkspaceMenu(newThread ? 'new-thread' : 'switch') }}>
    {children}{showCaret && <Icon name="caretDown" size={10} />}
  </button>
}

/** Name first. The folder it sits in is cut from the left, so the end that tells two projects apart stays. */
function WorkspaceRowText({ cwd }: { cwd: string }): ReactElement {
  return <><Icon name="folder" size={15} /><span className="wsrow__t">{workspaceLabel(cwd)}</span><span className="wsrow__s"><bdi dir="ltr">{parentFolder(cwd)}</bdi></span></>
}

function WorkspaceMenu({ snap }: { snap: Snapshot }): ReactElement {
  const chrome = useContext(WindowChrome)
  const newThread = snap.wsMenuIntent === 'new-thread'
  const menu = useRef<HTMLDivElement>(null), input = useRef<HTMLInputElement>(null)
  const [query, setQuery] = useState('')
  useLayoutEffect(() => {
    const trigger = document.activeElement, el = menu.current
    if (!el || !trigger?.matches('[data-workspace-trigger]')) return
    const place = () => {
      const rect = trigger.getBoundingClientRect(), below = window.innerHeight - rect.bottom
      const up = rect.top > below
      el.style.transform = 'none'
      el.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - el.offsetWidth - 8))}px`
      el.style.top = up ? 'auto' : `${rect.bottom + 5}px`
      el.style.bottom = up ? `${window.innerHeight - rect.top + 5}px` : 'auto'
      el.style.maxHeight = `${Math.min(420, Math.max(rect.top, below) - 14)}px`
    }
    place()
    window.addEventListener('resize', place)
    return () => window.removeEventListener('resize', place)
  }, [])
  useDialogFocus(input)
  const currentHost = snap.contextHost ?? hostOfScope(snap.storageScope)
  const needle = query.trim().toLowerCase()
  const choices = useMemo(() => recentWorkspaces(
    snap.cwd, currentHost, snap.workspaceDirectories ?? [], sidebarOrder([...snap.live, ...snap.sessions], snap.sessionActivity),
    snap.contexts ?? [], chrome.inbox?.state.hiddenWorkspaces ?? [],
  ), [snap.cwd, currentHost, snap.workspaceDirectories, snap.live, snap.sessions, snap.sessionActivity, snap.contexts, chrome.inbox?.state.hiddenWorkspaces])
  const [missing, setMissing] = useState<readonly string[]>([])
  useEffect(() => {
    if (!store.canLocateFolder()) return
    let open = true
    void window.xerxes.missingFolders?.(choices.filter(item => item.host === THIS_MAC).map(item => item.cwd)).then(gone => { if (open) setMissing(gone) }, () => {})
    return () => { open = false }
  }, [choices])
  const found = (item: { host: string; cwd: string }) => `${item.host} ${item.cwd}`.toLowerCase().includes(needle)
  const isGone = (item: { host: string; cwd: string }) => item.host === THIS_MAC && missing.includes(item.cwd)
  const groups = workspacesByHost(choices.filter(found).sort((a, b) => Number(isGone(a)) - Number(isGone(b))), currentHost)
  const showCurrent = Boolean(snap.cwd) && found({ host: currentHost, cwd: snap.cwd })
  const shown = groups.filter(group => group.rows.length > 0 || group.host === currentHost && showCurrent)
  return <>
    <div className="backdrop backdrop--clear" onClick={() => store.closeWorkspaceMenu()} />
    <div className="wsmenu" ref={menu} role="dialog" aria-label={newThread ? 'Choose workspace for new thread' : 'Switch workspace'} aria-modal="true" onKeyDown={e => {
      if (e.nativeEvent.isComposing) return
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); store.closeWorkspaceMenu(); return }
      if (e.key === 'Enter' && e.target === input.current) { e.preventDefault(); menu.current?.querySelector<HTMLButtonElement>('.wsmenu__list button.wsrow')?.click(); return }
      if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return
      e.preventDefault()
      const fields = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('input,button:not(:disabled)'))
      const index = fields.indexOf(document.activeElement as HTMLElement)
      fields[(index + (e.key === 'ArrowDown' ? 1 : -1) + fields.length) % fields.length]?.focus()
    }}>
      <label className="wsmenu__search"><Icon name="search" size={14} /><input ref={input} aria-label="Search workspaces" placeholder="Search workspaces" value={query} onChange={e => setQuery(e.target.value)} /></label>
      <div className="wsmenu__list">
        {shown.map(group => <section key={group.host} className="wsmenu__group" aria-label={group.host}>
          {(shown.length > 1 || group.host !== THIS_MAC) && <h3 className="wsmenu__host">{group.host}</h3>}
          {group.host === currentHost && showCurrent && <div className="wsrow is-cur" aria-current="true" title={snap.cwd}><WorkspaceRowText cwd={snap.cwd} /><span className="kbd" aria-hidden="true"><Icon name="check" size={13} /></span></div>}
          {group.rows.map(choice => {
            const { cwd, host } = choice
            if (isGone(choice)) return <button key={cwd} type="button" className="wsrow is-missing" title={`${cwd} was renamed, moved or deleted. Choose where it is now.`} onClick={() => void store.locateWorkspace(cwd)}>
              <Icon name="folder" size={15} /><span className="wsrow__t">{workspaceLabel(cwd)}</span><span className="wsrow__gone">Folder not found</span><span className="wsrow__find">Find…</span>
            </button>
            return <button key={cwd} type="button" className="wsrow" title={`${newThread ? 'New thread in' : 'Switch to'} ${cwd} · ${host}`} onClick={() => void store.selectWorkspace(choice)}><WorkspaceRowText cwd={cwd} /></button>
          })}
        </section>)}
        {(needle ? shown.length === 0 : choices.length === 0) && <div className="wsmenu__empty" role="status">{needle ? 'No matching workspaces' : 'No other recent workspaces'}</div>}
      </div>
      <button type="button" className="wsrow wsmenu__new" onClick={() => void store.selectWorkspace()}><Icon name="plus" size={15} /> New workspace…</button>
    </div>
  </>
}

// ── New-task modal (mockup 18) ──────────────────────────────────────────

function TaskModal({ snap }: { snap: Snapshot }): ReactElement | null {
  const [objectiveText, setObjectiveText] = useState(snap.taskTemplate?.objective ?? '')
  const [planFirst, setPlanFirst] = useState(snap.taskTemplate?.planFirst ?? true)
  const [namingWorktree, setNamingWorktree] = useState(false)
  const [worktreeName, setWorktreeName] = useState('')
  const [agentPreset, setAgentPreset] = useState(snap.taskTemplate?.agentPreset ?? '')
  const [model, setModel] = useState(snap.taskTemplate?.model || snap.model)
  const [starting, setStarting] = useState(false)
  const dialogRef = useRef<HTMLDivElement>(null), objectiveField = useRef<HTMLTextAreaElement>(null)
  useDialogFocus(objectiveField)
  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.key !== 'Escape') return
      if (namingWorktree) { event.preventDefault(); event.stopImmediatePropagation(); setNamingWorktree(false); setWorktreeName(''); return }
      if (starting) { event.preventDefault(); event.stopImmediatePropagation(); return }
      const root = dialogRef.current
      handleDialogEscape(event, () => store.closeTaskModal(), !root || root.contains(document.activeElement) || document.activeElement === document.body)
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [namingWorktree, starting])
  const models = [...new Set([snap.model, model, ...snap.models.map(c => c.id)].filter(Boolean))]
  const presets = snap.agentPresets ?? []
  const selectedPreset = agentPreset || presets.find(r => r.isDefault && !r.broken)?.id || 'default'
  const draft: TaskTemplate = { kind: 'template', objective: objectiveText, planFirst, agentPreset: selectedPreset, model }
  const busy = starting || snap.workspaceBusy
  const start = (): void => { if (busy || !objectiveText.trim() || !model) return; setStarting(true); void store.startTask(objectiveText, planFirst, selectedPreset, model).finally(() => setStarting(false)) }
  const submitWorktree = (): void => {
    if (busy || !worktreeName.trim()) return
    setStarting(true)
    void store.createWorktree(worktreeName, draft).finally(() => setStarting(false))
  }
  return (
    <div className="backdrop" onMouseDown={event => { if (event.target === event.currentTarget && !starting) store.closeTaskModal() }}>
      <div ref={dialogRef} className="modal taskmodal" role="dialog" aria-modal="true" aria-label="New task" onKeyDown={e => { if (e.key === 'Escape' && !e.defaultPrevented && !starting) { e.preventDefault(); e.stopPropagation(); store.closeTaskModal() } }}>
        <div className="modal__main">
          <h2 className="modal__title">New task</h2>
          <p className="modal__sub">Choose how you want to work, then describe your task.</p>
          <div className="field">
            <div className="row__t" title={snap.cwd}>Workspace: {workspaceLabel(snap.cwd) || 'No workspace'}</div>
            <div className="taskmodal__workspace-actions">
              <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => void store.chooseTaskFolder(draft)} title="Choose a local folder for this new task">Choose folder…</button>
              <button type="button" className="btn btn--ghost" disabled={busy} aria-expanded={namingWorktree} onClick={() => setNamingWorktree(v => !v)} title="Create an isolated git worktree next to the repo and switch into it">Create worktree…</button>
              {namingWorktree && <>
                <input className="taskmodal__wt" autoFocus spellCheck={false} aria-label="New worktree name" placeholder="Worktree name (branch + folder)" value={worktreeName} onChange={e => setWorktreeName(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); submitWorktree() }; if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setNamingWorktree(false); setWorktreeName('') } }} />
                <button type="button" className="btn" disabled={busy || !worktreeName.trim()} onClick={submitWorktree}>Create worktree</button>
                <button type="button" className="btn btn--ghost" onClick={() => { setNamingWorktree(false); setWorktreeName('') }}>Cancel</button>
              </>}
            </div>
          </div>
          <div className="field">
            <label htmlFor="task-agent">Agent preset</label>
            <select id="task-agent" disabled={starting} value={selectedPreset} onChange={e => setAgentPreset(e.target.value)} title="Fixed after this session starts">
              {presets.filter(r => !r.broken).map(r => <option key={r.id} value={r.id}>{r.name}{r.isDefault && r.name !== 'default' ? ' · default' : ''}</option>)}
              {presets.length === 0 && <option value="default">default</option>}
            </select>
            <div className="row__s" style={{ marginTop: 4 }}>Instructions and tools for this task.</div>
          </div>
          <div className="field">
            <label htmlFor="task-objective">Objective</label>
            <textarea id="task-objective" ref={objectiveField} className="composer__input taskmodal__objective" rows={4} value={objectiveText} placeholder="What would you like to get done?" onChange={e => setObjectiveText(e.target.value)} onKeyDown={e => { if (!e.nativeEvent.isComposing && e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); start() } }} />
          </div>
          <div className="row">
            <div className="row__main"><div className="row__t">Review plan before changes</div><div className="row__s">The agent proposes a checklist; you approve it before anything runs.</div></div>
            <button type="button" className={`switch${planFirst ? ' is-on' : ''}`} role="switch" aria-checked={planFirst} aria-label="Review plan before changes" onClick={() => setPlanFirst(v => !v)} />
          </div>
          <div className="field">
            <label htmlFor="task-model">Model</label>
            <select aria-label="Model" id="task-model" value={model} disabled={starting} onChange={e => setModel(e.target.value)}>
              {!model && <option value="">Choose a model</option>}
              {models.map(id => <option key={id} value={id}>{id}</option>)}
            </select>
          </div>
          <div className="fieldnote" style={{ marginBottom: 16 }}>
            Approvals for this task: {snap.permissionMode || 'daemon policy'} · <button className="linkish" onClick={() => { store.closeTaskModal(); store.openSettings('permissions') }}>change</button>
          </div>
          {(snap.workspaceError || snap.error) && <div role="alert" className="taskmodal__error">{snap.workspaceError || snap.error}</div>}
          <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
            <button type="button" className="btn btn--ghost" disabled={starting} onClick={() => store.closeTaskModal()}>Cancel</button>
            <button type="button" className="btn btn--solid" disabled={busy || !objectiveText.trim() || !model} onClick={start}>{starting ? 'Starting…' : 'Start task'}</button>
          </div>
        </div>
      </div>
    </div>
  )
}

// ── Session context menu (mockup 08) ────────────────────────────────────

function copyText(text: string): void {
  const clipboard = typeof navigator === 'object' ? navigator.clipboard : undefined
  if (clipboard && typeof clipboard.writeText === 'function') { clipboard.writeText(text).catch(() => copyTextFallback(text)); return }
  copyTextFallback(text)
}

function copyTextFallback(text: string): void {
  const ta = document.createElement('textarea')
  ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0'
  document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove()
}

function SessionMenu({ menu }: { menu: Snapshot['sessionMenu'] }): ReactElement | null {
  const chrome = useContext(WindowChrome)
  const [renaming, setRenaming] = useState(menu?.renaming ?? false)
  const [confirmingDelete, setConfirmingDelete] = useState(false)
  const [draft, setDraft] = useState(menu?.title ?? '')
  const menuRef = useRef<HTMLDivElement>(null), inputRef = useRef<HTMLInputElement>(null)
  useLayoutEffect(() => {
    const el = menuRef.current
    if (!el || !menu) return
    const prev = document.activeElement
    el.querySelector<HTMLElement>('button,input')?.focus()
    return () => { if (prev instanceof HTMLElement && prev.isConnected) prev.focus() }
  }, [menu?.key])
  useLayoutEffect(() => {
    const el = menuRef.current
    if (!el || !menu) return
    const place = (): void => {
      const r = el.getBoundingClientRect()
      el.style.left = `${Math.max(8, Math.min(menu.x, window.innerWidth - r.width - 8))}px`
      el.style.top = `${Math.max(8, Math.min(menu.y, window.innerHeight - r.height - 8))}px`
    }
    place()
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    observer?.observe(el); window.addEventListener('resize', place)
    return () => { observer?.disconnect(); window.removeEventListener('resize', place) }
  }, [menu?.key, menu?.x, menu?.y, renaming, confirmingDelete, menu?.pending, menu?.error])
  useEffect(() => { if (renaming) inputRef.current?.select() }, [renaming])
  if (!menu) return null
  const submitRename = () => { void store.renameSession(menu.key, draft) }
  const inboxState = chrome.inbox?.state
  const pinned = inboxState?.pinnedIds.includes(menu.id) ?? false
  const snoozed = inboxState ? isSnoozedActive(inboxState.snoozed, menu.id) : false
  const title = menu.title || 'Thread'
  return <>
    <div className="backdrop backdrop--clear" onClick={() => store.closeSessionMenu()} onContextMenu={e => { e.preventDefault(); store.closeSessionMenu() }} />
    <div ref={menuRef} onKeyDown={e => {
      if (e.nativeEvent.isComposing) return
      if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); store.closeSessionMenu(); return }
      if (renaming) return
      if (!confirmingDelete) return moveMenuFocus(e, e.currentTarget)
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'Home' || e.key === 'End') {
        e.preventDefault()
        const btns = Array.from(menuRef.current?.querySelectorAll<HTMLButtonElement>('button') ?? [])
        const cur = btns.indexOf(document.activeElement as HTMLButtonElement)
        btns[e.key === 'Home' ? 0 : e.key === 'End' ? btns.length - 1 : (cur + (e.key === 'ArrowDown' ? 1 : btns.length - 1)) % btns.length]?.focus()
      }
    }} className={'menu' + (renaming ? ' menu--renaming' : '')} role={renaming ? 'form' : confirmingDelete ? 'dialog' : 'menu'} aria-label={renaming ? 'Rename session' : confirmingDelete ? 'Confirm delete session' : 'Session actions'} style={{ left: menu.x, top: menu.y }}>
      {renaming ? (
        <div className="menu__rename">
          <input ref={inputRef} value={draft} disabled={menu.pending} onChange={e => setDraft(e.target.value)} onKeyDown={e => { if (!e.nativeEvent.isComposing && (e.key === 'Enter' || e.key === 'Escape')) { e.preventDefault(); e.stopPropagation(); if (e.key === 'Enter') submitRename(); else store.closeSessionMenu() } }} aria-label="Session title" spellCheck={false} />
          <button type="button" className="btn btn--solid" onClick={submitRename} disabled={menu.pending || !draft.trim()} aria-label="Save session title">{menu.pending ? 'Saving…' : 'Save'}</button>
        </div>
      ) : <>
        <button type="button" role="menuitem" className="menu__item" onClick={() => { store.closeSessionMenu(); void store.openSession(menu.id) }}><Icon name="arrow" size={13} /> Open <kbd className="kbd">⏎</kbd></button>
        <button type="button" role="menuitem" className="menu__item" onClick={() => setRenaming(true)}><Icon name="note" size={13} /> Rename…</button>
        <div className="menu__sep" />
        <button type="button" role="menuitem" className="menu__item" onClick={() => { if (chrome.inbox) chrome.inbox.togglePin(menu.id, title); else setThreadInboxState(c => togglePinInState(c, menu.id)); store.closeSessionMenu() }}><T3Icon name={pinned ? 'pinOff' : 'pin'} size={13} /> {pinned ? 'Unpin' : 'Pin'}</button>
        <button type="button" role="menuitem" className="menu__item" onClick={() => { const w = snoozed ? null : snoozePresets()[0]!.wakeAt; if (chrome.inbox) chrome.inbox.snooze(menu.id, title, w); else setThreadInboxState(c => setSnoozedInState(c, menu.id, w)); store.closeSessionMenu() }}><T3Icon name="alarmClock" size={13} /> {snoozed ? 'Wake now' : 'Snooze 1 hour'}</button>
        <div className="menu__sep" />
        <button type="button" role="menuitem" className="menu__item" onClick={() => { copyText(menu.id); store.closeSessionMenu() }}><Icon name="copy" size={13} /> Copy ID</button>
        <button type="button" role="menuitem" className="menu__item" onClick={() => { void store.exportSessionTranscript(menu.key) }}><Icon name="download" size={13} /> Export as Markdown</button>
        <div className="menu__sep" />
        {confirmingDelete || menu.pending ? <>
          <p className="session-menu-confirm" role="alert">Delete “{menu.title || 'this chat'}”? Its saved history is removed permanently.</p>
          <button type="button" className="menu__item menu__item--danger" disabled={menu.pending} onClick={() => { void store.deleteSession(menu.id) }}><Icon name="trash" size={13} /> {menu.pending ? 'Deleting…' : 'Delete permanently'}</button>
          <button type="button" className="menu__item" disabled={menu.pending} onClick={() => setConfirmingDelete(false)}>Cancel</button>
        </> : <button type="button" role="menuitem" className="menu__item" onClick={() => setConfirmingDelete(true)}><Icon name="trash" size={13} /> Delete…</button>}
      </>}
      {menu.error && <p className="session-menu-error" role="alert">{menu.error}</p>}
    </div>
  </>
}

// ── Statusline ──────────────────────────────────────────────────────────

// ── Sidebar ─────────────────────────────────────────────────────────────

export function SidebarViews({ page, open }: { page: DesktopPageName | null; open: (panel: DesktopPanel) => void }): ReactElement {
  return <div className="studio-segment" role="group" aria-label="Sidebar view"><button type="button" aria-pressed={page === null} className={page === null ? 'is-selected' : ''} onClick={() => open(null)}>Tasks</button><button type="button" aria-pressed={page === 'agents'} className={page === 'agents' ? 'is-selected' : ''} onClick={() => open('agents')}>Agents</button><button type="button" aria-pressed={page === 'xerxes'} className={page === 'xerxes' ? 'is-selected' : ''} onClick={() => open('xerxes')}>XERXES</button></div>
}

const sidebarFields = [
  'acpBinding', 'savedAcpBinding', 'branch', 'contextHost', 'contexts', 'currentId', 'currentTitle', 'cwd', 'factory', 'factoryHints', 'factoryNames',
  'live', 'sessions', 'sessionKey', 'sessionActivity', 'snippets', 'approval', 'question', 'turnActive', 'turnCount', 'turnFailed',
  'turnSeconds', 'turnStartedAt', 'workspaceDirectories', 'learningCounts', 'swarm', 'appUpdate', 'connection',
  'daemonWarning', 'error', 'noWorkspace', 'runtimeBlockers', 'runtimeUpdate', 'runtimeUpdateMessage', 'storageScope',
] as const satisfies readonly (keyof Snapshot)[]
type SidebarSnapshot = Pick<Snapshot, typeof sidebarFields[number]>

export function Sidebar({ snap, page }: { snap: Snapshot; page: DesktopPageName | null }): ReactElement {
  const { inbox, canGoBack, canGoForward, goBack, goForward } = useContext(WindowChrome)
  const data = useMemo(() => Object.fromEntries(sidebarFields.map(k => [k, snap[k]])) as SidebarSnapshot, sidebarFields.map(k => snap[k]))
  const chrome = useMemo(() => ({ inbox, canGoBack, canGoForward, goBack, goForward }), [inbox, canGoBack, canGoForward, goBack, goForward])
  return <SidebarContents snap={data} page={page} chrome={chrome} />
}

/** Every thread the shell can list, with the open one first-class. The thread list and the top bar share it. */
function sidebarModel(snap: SidebarSnapshot, needle = '') {
  // Keep owner-only labels out of shared session rows, cached thread metadata and snippets.
  const buildTitles = new Map<string, string>()
  const hints = new Map(snap.factory ? snap.factoryHints?.map(h => [h.id, h]) : [])
  const match = (row: { title: string; id: string }): boolean => !needle || Boolean((buildTitles.get(row.id) ?? snap.snippets[row.id])?.toLowerCase().includes(needle)) || row.title.toLowerCase().includes(needle) || row.id.includes(needle)
  const activeExternal = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null
  const activeProvider = activeExternal ? activeExternal.provider : ('xerxes' as const)
  const currentHost = snap.contextHost ?? hostOfScope(snap.storageScope) ?? THIS_MAC
  const factoryStatus = factoryThreadStatus(snap.factory?.run)
  const pinned = snap.turnActive || factoryStatus === 'working' || !!snap.factory?.busy
  const currentRow: Snapshot['live'][number] | null = snap.currentId ? {
    id: snap.currentId, key: snap.sessionKey || snap.currentId, title: snap.currentTitle || (snap.factory?.run ? 'Darius Immortals' : 'New task'),
    status: snap.approval || (snap.question && snap.question.replyState !== 'reviewing') ? 'waiting' : snap.turnActive ? 'working' : snap.turnFailed ? 'failed' : factoryStatus,
    age: snap.turnActive ? elapsedOf(snap.turnSeconds, true) : '',
    ...(snap.turnActive && snap.turnStartedAt != null ? { turnStartedAt: snap.turnStartedAt } : {}),
    ...(snap.sessionActivity?.[snap.currentId] !== undefined ? { activeAt: snap.sessionActivity[snap.currentId]! } : {}),
    provider: activeProvider, ...(snap.branch ? { branch: snap.branch } : {}),
    current: true, kind: 'main', turns: snap.turnCount, messages: 0, cwd: snap.cwd, untitled: false,
  } : null
  if (snap.factory?.run) buildTitles.set(snap.currentId, factoryDisplayTitle(snap.currentTitle, snap.factory.run.title))
  const rows = sidebarOrder([...snap.live.filter(r => r.id !== snap.currentId), ...snap.sessions.filter(r => r.id !== snap.currentId), ...(currentRow ? [currentRow] : [])], snap.sessionActivity ?? {})
    .map(r => {
      const hint = hints.get(r.id), name = r.provider || r.id === snap.currentId ? undefined : snap.factoryNames?.[r.id]
      if (name) buildTitles.set(r.id, factoryDisplayTitle(r.untitled ? '' : r.title, name))
      if (!hint || r.cwd !== hint.cwd || r.provider) return r
      buildTitles.set(r.id, factoryDisplayTitle(r.untitled ? '' : r.title, hint.title ?? name))
      return hint.waiting && r.status !== 'working' ? { ...r, status: 'waiting' } : r
    }).filter(match)
  return { rows, buildTitles, activeProvider, currentHost, pinned }
}

function DeskHeader({ snap, page, windowWidth, narrow }: { snap: Snapshot; page: DesktopPageName | null; windowWidth: number; narrow: boolean }): ReactElement {
  const chrome = useContext(WindowChrome), open = useDesktopNavigation(), online = snap.connection === 'online'
  const { rows: listed, buildTitles } = sidebarModel(snap), threadMeta = useThreadMetaCache()
  // The bar is always on screen, so it is what notices a thread finishing, even with the list closed.
  useEffect(() => {
    if (!online) return
    const note = (): void => {
      recordThreadProgress([
        ...listed.map(r => ({ id: r.id, open: r.current, waiting: r.status === 'waiting',
          busy: r.current ? snap.turnActive ? 'turn' as const : factoryThreadStatus(snap.factory?.run) === 'working' ? 'job' as const : null : r.status === 'working' || r.status === 'running' ? 'turn' as const : null })),
        ...(snap.contexts ?? []).filter(c => c.availability !== 'offline' && c.availability !== 'no-runtime')
          .flatMap(c => c.sessions.map(r => ({ id: r.id, open: false, busy: r.status === 'working' ? 'turn' as const : null }))).filter(r => !listed.some(l => l.id === r.id)),
      ], document.hasFocus())
    }
    // A Darius job pauses when its window closes, and then needs the owner.
    const leave = (): void => {
      if (factoryThreadStatus(snap.factory?.run) === 'working') recordThreadProgress([{ id: snap.currentId, open: true, waiting: true, busy: null }], false)
    }
    note(); window.addEventListener('focus', note); window.addEventListener('pagehide', leave)
    return () => { window.removeEventListener('focus', note); window.removeEventListener('pagehide', leave) }
  })
  const runningJob = online && factoryThreadStatus(snap.factory?.run) === 'working' ? snap.currentId : ''
  useEffect(() => runningJob ? holdJob(runningJob) : undefined, [runningJob])
  useEffect(() => {
    // Give the windows of this launch time to reopen their threads first.
    const timer = setTimeout(() => { void navigator.locks?.query().then(({ held }) => { recordAbandonedJobs((held ?? []).flatMap(l => l.name ?? [])) }) }, 5_000)
    return () => clearTimeout(timer)
  }, [])
  const rows = listed.map(r => {
    const known = r.current || r.status === 'waiting' ? undefined : threadProgressStatus(threadMeta[r.id])
    return known ? { ...r, status: known === 'done' && r.failed ? 'failed' : known } : r
  })
  const tabs = deskTabs(rows, deskTabLimit(windowWidth)), byId = new Map(rows.map(row => [row.id, row]))
  const destinations: readonly DeskDestination[] = [
    { id: 'xerxes', label: 'Superagent' }, { id: 'agents', label: 'Agents' },
    { id: 'extensions', label: desktopPageTitle('extensions', snap), badge: <LearnedBadge snap={snap} /> },
    { id: 'schedules', label: 'Schedules', disabled: !online }, { id: 'artifacts', label: 'Artifacts', disabled: !online },
  ]
  const untabbed = rows.filter(row => !tabs.includes(row))
  return <DeskBar
    hidden={{ waiting: untabbed.filter(row => row.status === 'waiting').length, failed: untabbed.filter(row => row.status === 'failed' || row.status === 'error').length }}
    threads={tabs.map(row => ({ id: row.id, title: buildTitles.get(row.id) ?? snap.snippets[row.id] ?? row.title, status: row.status, current: row.current }))}
    page={page} destinations={destinations} inline={deskDestinationsInline(windowWidth)} threadsOpen={chrome.sidebarVisible} online={online}
    newDisabled={!online && !snap.noWorkspace} runtimeStatus={online && !snap.daemonWarning ? null : <RuntimeStatus snap={snap} compact />}
    onToggleThreads={chrome.toggleSidebar} onHome={() => open(null)} onOpen={id => open(page === id ? null : id)}
    onThread={thread => { if (thread.current) open(null); else void store.openSession(thread.id); if (narrow && chrome.sidebarVisible) chrome.toggleSidebar() }}
    onThreadMenu={(thread, x, y) => { const row = byId.get(thread.id); if (row) store.openSessionMenu({ id: row.id, key: row.key, title: row.title }, x, y) }}
    onSearch={() => store.openSessionSearch()} onSettings={() => store.openSettings()}
    onNew={() => { if (!snap.turnActive) open(null); store.newChat() }}
  />
}

const SidebarContents = memo(function SidebarContents({ snap, page, chrome }: {
  snap: SidebarSnapshot; page: DesktopPageName | null
  chrome: { [K in 'inbox' | 'canGoBack' | 'canGoForward' | 'goBack' | 'goForward']: WindowChromeState[K] }
}): ReactElement {
  const open = useDesktopNavigation()
  const [filter, setFilter] = useState('')
  const needle = filter.trim().toLowerCase()
  const [collapsed, setCollapsed] = useState<ReadonlySet<string>>(loadCollapsedSections)
  const [showAll, setShowAll] = useState<ReadonlySet<string>>(() => new Set())
  const toggleCollapsed = (key: string) => setCollapsed(prev => { const next = new Set(prev); if (!next.delete(key)) next.add(key); saveCollapsedSections(next); return next })
  const toggleShowAll = (key: string) => setShowAll(prev => { const next = new Set(prev); if (!next.delete(key)) next.add(key); return next })
  const { rows, buildTitles, activeProvider, currentHost, pinned } = sidebarModel(snap, needle)
  const groups = groupByWorkspace(rows, '', snap.workspaceDirectories)
  const sections = sidebarSections(groups, snap.contexts ?? [], currentHost)
  const online = snap.connection === 'online', vibes = useVibesStyle()
  const fallbackInbox = useThreadInbox(), inbox = chrome.inbox ?? fallbackInbox

  if (vibes) {
    const t3Rows: T3SidebarRow[] = [
      ...rows.map(r => {
        const parsedProvider = r.current ? activeProvider : brandProviderOf(r.provider)
        const activeAt = r.activeAt ?? snap.sessionActivity?.[r.id]
        const branch = r.branch || (r.cwd === snap.cwd ? snap.branch : '')
        return {
          id: r.id, key: r.key, title: r.title,
          ...(snap.snippets[r.id] !== undefined ? { snippet: snap.snippets[r.id] } : {}),
          status: r.status, age: r.age || (activeAt !== undefined ? ageOf(activeAt) : ''),
          ...(r.turnStartedAt !== undefined ? { turnStartedAt: r.turnStartedAt } : {}),
          ...(activeAt !== undefined ? { activeAt } : {}),
          current: r.current, turns: r.turns, cwd: r.cwd || snap.cwd, host: currentHost, ...(r.failed ? { failed: true } : {}),
          ...(branch ? { branch } : {}), ...(parsedProvider ? { provider: parsedProvider } : {}),
          opensWindow: pinned && r.id !== snap.currentId,
        }
      }),
      ...sections.filter((s): s is Extract<typeof s, { kind: 'context' }> => s.kind === 'context').flatMap(s =>
        s.rows.filter(r => !needle || r.title.toLowerCase().includes(needle) || r.id.toLowerCase().includes(needle)).map(r => {
          const parsedProvider = brandProviderOf(r.provider)
          const offline = s.context.availability === 'offline' || s.context.availability === 'no-runtime'
          return {
            id: r.id, key: r.id, title: r.title, status: r.status, age: r.activeAt !== undefined ? ageOf(r.activeAt) : '',
            ...(r.turnStartedAt !== undefined ? { turnStartedAt: r.turnStartedAt } : {}),
            ...(r.activeAt !== undefined ? { activeAt: r.activeAt } : {}),
            ...(parsedProvider ? { provider: parsedProvider } : {}), ...(r.branch ? { branch: r.branch } : {}),
            ...(offline ? { offline: true } : {}),
            current: false, turns: 0, cwd: r.cwd || s.cwd, host: s.host, contextId: s.context.id,
          }
        }),
      ),
    ]
    return (
      <T3Sidebar
        snap={snap} page={page} sections={sections} allRows={t3Rows} buildTitles={buildTitles} filter={filter} setFilter={setFilter}
        inbox={inbox.state} undo={inbox.undo}
        onUndo={() => { const entry = inbox.undo; inbox.applyUndo(); if (entry?.verb === 'Removed' && entry.threadId) void store.restoreWorkspace(entry.threadId) }}
        onDismissUndo={inbox.dismissUndo} onSetViewMode={inbox.setViewMode} onToggleProjectScope={inbox.toggleProjectScope}
        onClearProjectScope={inbox.clearProjectScope} onTogglePin={inbox.togglePin}
        onSnooze={inbox.snooze} onToggleShelf={inbox.toggleShelf}
        onRemoveWorkspace={(cwd, label) => { inbox.hideWorkspace(cwd, label); void store.removeWorkspace(cwd) }}
        onRemoveRemoteHost={alias => { void store.removeRemoteHost(alias) }}
        canGoBack={chrome.canGoBack ?? false} canGoForward={chrome.canGoForward ?? false}
        onGoBack={chrome.goBack ?? (() => {})} onGoForward={chrome.goForward ?? (() => {})}
        onOpen={open} sidebarToggle={<SidebarToggle />} runtimeStatus={snap.connection === 'online' && !snap.daemonWarning ? <RuntimeStatus snap={snap} /> : null}
      />
    )
  }

  return (
    <aside id="session-sidebar" className="side" aria-label="Sessions">
      <div className="side__head"><SidebarToggle />{vibes && <VibesModeSwitch page={page} />}</div>
      {vibes ? <div className="side__pad vibes-side"><VibesSideNav snap={snap} page={page} filter={filter} setFilter={setFilter} /></div> : <div className="side__pad">
        <div className="sidebar-wordmark" aria-label="Xerxes">XERXES</div>
        <SidebarViews page={page} open={open} />
        <button className="newchat" disabled={!online} onClick={() => { if (!snap.turnActive) open(null); store.newChat() }} title={homeLabel(snap) ? `Start a new task in ${homeLabel(snap)} (⌘N, or ⌥⌘N to choose a preset and worktree)` : 'Start a new task (⌘N)'}><Icon name="plus" /><span>New task</span><kbd>⌘ N</kbd></button>
        <button className={`studio-nav${page === 'extensions' ? ' is-selected' : ''}`} aria-pressed={page === 'extensions'} onClick={() => open('extensions')}><Icon name="tools" /><span>{desktopPageTitle('extensions', snap)}</span><LearnedBadge snap={snap} /></button>
        <button className={`studio-nav${page === 'schedules' ? ' is-selected' : ''}`} aria-pressed={page === 'schedules'} disabled={!online} onClick={() => open('schedules')}><Icon name="clock" /><span>Scheduled jobs</span></button>
        <input className="side__search" value={filter} onChange={e => setFilter(e.target.value)} placeholder="Filter tasks…" disabled={!online} aria-label="Filter tasks in this list" spellCheck={false} />
        <button className="side__find" disabled={!online} title="Full-text search across the messages of every saved task" onClick={() => store.openSessionSearch()}>Search message history <Icon name="arrow" size={12} /></button>
      </div>}
      <nav className="side__list">
        {sections.map(section => {
          const folded = !needle && collapsed.has(section.key), all = Boolean(needle) || showAll.has(section.key)
          const availability = section.kind === 'context' && section.context.availability && section.context.availability !== 'online' ? (section.context.availability === 'no-runtime' ? 'no runtime' : section.context.availability) : ''
          const reason = section.kind === 'context' ? section.context.reason ?? '' : ''
          const head = (
            <div className="wgroup__head">
              <button className="wgroup__cap" aria-expanded={!folded} title={`${[section.cwd, reason].filter(Boolean).join(' · ')} (${folded ? 'show' : 'hide'} tasks)`} onClick={() => toggleCollapsed(section.key)}>
                {section.kind === 'here' && <span className="wgroup__mark" data-here={section.cwd === snap.cwd || undefined} aria-hidden="true" />}
                {section.label}{availability && <span className="sess__s"> · {availability}</span>}
                {section.kind === 'here' && section.cwd === snap.cwd && <span className="wgroup__cur">current</span>}
                <span className="wgroup__caret" aria-hidden="true"><Icon name="caretDown" size={11} /></span>
              </button>
              {section.kind === 'context'
                ? <button className="wgroup__add" title={`Open ${section.label}`} aria-label={`Open ${section.label}`} onClick={() => void store.activateContext(section.context.id)}><Icon name="arrow" size={14} /></button>
                : <button className="wgroup__add" disabled={!online} title={`New task in ${section.label}`} aria-label={`New task in ${section.label}`} onClick={() => store.newChatIn(section.cwd)}><Icon name="plus" size={14} /></button>}
            </div>
          )
          const more = (hidden: number, total: number): ReactElement | null => !needle && (hidden > 0 || all && total > SIDEBAR_SECTION_ROWS) ? <button className="wgroup__more" onClick={() => toggleShowAll(section.key)}>{hidden > 0 ? `Show ${hidden} more` : 'Show less'}</button> : null
          if (section.kind === 'context') {
            const listed = section.rows.filter(r => !needle || r.title.toLowerCase().includes(needle) || r.id.toLowerCase().includes(needle))
            const { shown, hidden } = limitRows(listed, SIDEBAR_SECTION_ROWS, all)
            return (
              <div className="wgroup" key={section.key} data-collapsed={folded || undefined}>
                {head}
                {!folded && <>
                  {reason && <div className="sess__s">{reason}</div>}
                  {shown.map(r => <button className="sess" key={r.id} title={`${section.label} · ${r.cwd}`} onClick={() => void store.activateContext(section.context.id, r.id)}><SessionStatus status={r.status} /><span className="sess__body"><span className="sess__t">{r.title}</span><span className="sess__s">{workspaceLabel(r.cwd)}{r.status === 'working' ? ' · working' : ''}</span></span></button>)}
                  {more(hidden, listed.length)}
                </>}
              </div>
            )
          }
          const { shown, hidden } = limitRows(section.rows, SIDEBAR_SECTION_ROWS, all, snap.currentId)
          return (
            <div key={section.key} className={`wgroup${section.cwd === snap.cwd ? ' is-home' : ''}`} data-collapsed={folded || undefined}>
              {head}
              {!folded && <>
                {shown.map(r => { const snippet = buildTitles.get(r.id) ?? snap.snippets[r.id]; return <SessionCell key={r.id} row={r} {...(snippet !== undefined ? { snippet } : {})} opensWindow={pinned && r.id !== snap.currentId} /> })}
                {more(hidden, section.rows.length)}
              </>}
            </div>
          )
        })}
        {groups.length === 0 && (
          <div className="side__empty">{needle ? <>No task matches “{filter.trim()}”. <button className="linkish" onClick={() => setFilter('')}>Clear filter</button></> : snap.noWorkspace ? snap.storageScope?.startsWith('ssh:') ? 'Remote tasks appear after connecting' : 'Your tasks will appear here' : online ? 'No tasks yet. Tasks are stored inside the workspace folder.' : connectionFailureKind(snap.error) === 'transport' ? 'Connecting to the runtime…' : 'Workspace needs attention'}</div>
        )}
        <button className="addws" onClick={() => store.chooseWorkspace()} title="Choose another folder to open as a workspace"><Icon name="plus" size={12} /> Add folder…</button>
      </nav>
      {vibes
        ? <div className="studio-side-bottom vibes-foot"><RuntimeStatus snap={snap} /><button className="vibes-foot__settings" title="Settings" aria-label="Settings" onClick={() => store.openSettings()}><Icon name="settings" /></button></div>
        : <div className="studio-side-bottom"><RuntimeStatus snap={snap} /><button onClick={() => store.openSettings()}><Icon name="settings" /><span>Settings</span></button><button onClick={() => open('workspace')}><Icon name="folder" /><span>{homeLabel(snap) && snap.cwd ? homeLabel(snap) : 'Choose a folder…'}</span></button></div>}
    </aside>
  )
})

export function VibesModeSwitch({ page }: { page: DesktopPageName | null }): ReactElement {
  const open = useDesktopNavigation(), xerxes = page === 'xerxes'
  return <div className="vibes-mode" role="group" aria-label="Mode">
    <button type="button" aria-pressed={xerxes} className={xerxes ? 'is-selected' : ''} title="Superagent across all workspaces" aria-label="Superagent" onClick={() => open('xerxes')}><Icon name="spark" size={16} /></button>
    <button type="button" aria-pressed={!xerxes} className={xerxes ? '' : 'is-selected'} title="Code: tasks in this workspace" aria-label="Code" onClick={() => open(null)}><Icon name="code" size={16} /></button>
  </div>
}

export function VibesSideNav({ snap, page, filter, setFilter, defaultMoreOpen = false }: {
  snap: SidebarSnapshot; page: DesktopPageName | null; filter: string; setFilter: (value: string) => void; defaultMoreOpen?: boolean
}): ReactElement {
  const open = useDesktopNavigation(), online = snap.connection === 'online'
  const [moreOpen, setMoreOpen] = useState(defaultMoreOpen), [filtering, setFiltering] = useState(false)
  const menu = useRef<HTMLDivElement>(null), trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!moreOpen) return
    menu.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus()
    const dismiss = (e: MouseEvent) => { if (e.target instanceof Node && !menu.current?.contains(e.target) && !trigger.current?.contains(e.target)) setMoreOpen(false) }
    const escape = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); setMoreOpen(false); trigger.current?.focus() } }
    document.addEventListener('mousedown', dismiss); document.addEventListener('keydown', escape)
    return () => { document.removeEventListener('mousedown', dismiss); document.removeEventListener('keydown', escape) }
  }, [moreOpen])
  const pick = (run: () => void) => () => { setMoreOpen(false); run() }
  const row = (sel: boolean) => `vibes-nav__row${sel ? ' is-selected' : ''}`
  return (
    <nav className="vibes-nav" aria-label="Navigation">
      <button className="vibes-nav__row" disabled={!online} onClick={() => { if (!snap.turnActive) open(null); store.newChat() }} title={homeLabel(snap) ? `Start a new task in ${homeLabel(snap)} (⌘N)` : 'Start a new task (⌘N)'}><Icon name="plus" /><span>New</span></button>
      <button className="vibes-nav__row" disabled={!online} title="Search the messages of every saved task" onClick={() => store.openSessionSearch()}><Icon name="search" /><span>Search</span></button>
      <button className={row(page === 'artifacts')} aria-pressed={page === 'artifacts'} disabled={!online} onClick={() => open('artifacts')}><Icon name="stack" /><span>Artifacts</span></button>
      <button className={row(page === 'extensions')} aria-pressed={page === 'extensions'} onClick={() => open('extensions')}><Icon name="tools" /><span>{desktopPageTitle('extensions', snap)}</span><LearnedBadge snap={snap} /></button>
      <div className="vibes-nav__anchor">
        <button ref={trigger} className={row(page === 'agents' || page === 'schedules')} aria-haspopup="menu" aria-expanded={moreOpen} onClick={() => setMoreOpen(v => !v)}><Icon name="dots" /><span>More</span></button>
        {moreOpen && <div ref={menu} className="vibes-nav__menu" role="menu" aria-label="More" onKeyDown={e => moveMenuFocus(e, e.currentTarget)}>
          <button role="menuitem" aria-current={page === null || undefined} onClick={pick(() => open(null))}><Icon name="chat" /><span>Tasks</span></button>
          <button role="menuitem" aria-current={page === 'agents' || undefined} onClick={pick(() => open('agents'))}><Icon name="agents" /><span>Agents</span></button>
          {showsImmortalsForSession(snap) && <button role="menuitem" disabled={!online} onClick={pick(() => open('swarm'))}><Icon name="tree" /><span>Immortals</span></button>}
          <button role="menuitem" disabled={!online} onClick={pick(() => open('btw'))}><Icon name="chat" /><span>Side question</span></button>
          <button role="menuitem" aria-current={page === 'schedules' || undefined} disabled={!online} onClick={pick(() => open('schedules'))}><Icon name="clock" /><span>Scheduled jobs</span></button>
          <hr />
          <button role="menuitem" disabled={!online} onClick={pick(() => setFiltering(true))}><Icon name="search" /><span>Filter tasks…</span></button>
          <button role="menuitem" onClick={pick(() => open('workspace'))}><Icon name="folder" /><span>{homeLabel(snap) && snap.cwd ? `Workspace · ${homeLabel(snap)}` : 'Choose a folder…'}</span></button>
        </div>}
      </div>
      {(filtering || filter) && <input className="side__search" value={filter} autoFocus onChange={e => setFilter(e.target.value)} onKeyDown={e => { if (e.key === 'Escape') { e.preventDefault(); setFilter(''); setFiltering(false) } }} placeholder="Filter tasks…" disabled={!online} aria-label="Filter tasks in this list" spellCheck={false} />}
    </nav>
  )
}

const homeLabel = (snap: Pick<Snapshot, 'cwd'>): string => workspaceLabel(snap.cwd)

function SessionCell({ row, snippet, opensWindow = false }: { row: Snapshot['live'][number]; snippet?: string; opensWindow?: boolean }): ReactElement {
  const density = useSyncExternalStore(subscribeSessionDensity, currentSessionDensity, () => 'comfortable' as const)
  const sub = row.status === 'working' ? 'acting' : row.status === 'failed' ? 'failed' : ''
  return (
    <button
      className={`sess${row.current ? ' is-current' : ''}`}
      title={opensWindow ? 'Open this session while the current task continues' : undefined}
      aria-haspopup="menu" onClick={() => store.openSession(row.id)}
      onKeyDown={e => { if (e.key === 'ContextMenu' || (e.key === 'F10' && e.shiftKey)) { e.preventDefault(); const r = e.currentTarget.getBoundingClientRect(); store.openSessionMenu({ id: row.id, key: row.key, title: row.title }, r.left, r.bottom) } }}
      onContextMenu={e => { e.preventDefault(); store.openSessionMenu({ id: row.id, key: row.key, title: row.title }, e.clientX, e.clientY) }}
    >
      <SessionStatus status={row.status} />
      <span className="sess__body">
        <span className="sess__t">{snippet ?? row.title}</span>
        {sub && <span className="sess__s">{sub}</span>}
        {density === 'detailed' && row.turns > 0 && <span className="sess__detail">{row.turns} turn{row.turns === 1 ? '' : 's'}{row.cwd ? ` · ${workspaceLabel(row.cwd)}` : ''}</span>}
      </span>
      {row.age && <span className="sess__age">{row.age}</span>}
    </button>
  )
}
// ── Chat column ─────────────────────────────────────────────────────────

function InteractionCard({ snap: propSnap }: { snap: Snapshot }): ReactElement | null {
  const snap = useLiveSnap(propSnap, SLICE_TRANSCRIPT | SLICE_COMPOSER | SLICE_OVERLAY)
  if (snap.interactionHidden) return null
  if (snap.approval) return <ApprovalCard key={snap.approval.id} approval={snap.approval} policy={snap.permissionMode} />
  if (snap.question && snap.question.replyState !== 'reviewing') return <QuestionCard key={snap.question.requestId} question={snap.question} plan={snap.plan} />
  return null
}

function FactoryThread({ snap, run }: { snap: Snapshot; run: FactoryRun }): ReactElement {
  const [discuss, setDiscuss] = useState(false), [question, setQuestion] = useState('')
  const conversation = useRef<HTMLDivElement>(null)
  const active = factoryThreadStatus(run) === 'working'
  const jobs = factoryPeerJobs(snap)
  const online = profileAvailable(snap), busy = !online || Boolean(snap.factory?.busy), error = snap.factory?.error ?? ''
  const notice = snap.blocks.at(-1)
  useEffect(() => {
    if (!online) return
    const refresh = () => {
      const current = store.getSnapshot()
      if (current.currentId === run.sessionId && current.factory?.run?.id === run.id) void store.requestFactory(current, { action: 'status' })
    }
    const timer = active ? setInterval(refresh, 1_000) : undefined
    window.addEventListener('focus', refresh)
    return () => { clearInterval(timer); window.removeEventListener('focus', refresh) }
  }, [online, active, run.sessionId, run.id])
  useEffect(() => {
    if (online && !snap.navigating && run.interrupted) void store.resumeInterruptedFactory()
  }, [online, snap.navigating, run.id, run.revision, run.interrupted])
  useLayoutEffect(() => {
    const el = conversation.current
    if (discuss && el) el.scrollTop = el.scrollHeight
  }, [discuss, run.conversation.length])
  useLayoutEffect(() => {
    // Starting a build from a long brief must not strand the owner at the bottom of the next stage.
    if (!discuss && conversation.current) conversation.current.scrollTop = 0
  }, [discuss, run.stage])
  const ask = async () => {
    const text = question.trim()
    if (!busy && !active && text && await store.requestFactory(snap, { action: 'discuss', text })) setQuestion('')
  }
  return <>
    {(snap.approval || snap.question) && !snap.interactionHidden && <div className="stream" style={{ flex: '0 0 auto', maxHeight: '50%', paddingBlock: 12 }}>
      <div className="stream__col"><InteractionCard snap={snap} /></div>
    </div>}
    {notice?.kind === 'notice' && notice.error && <div className="stream__col" role="alert">{notice.text}</div>}
    {discuss && <div className="factory-conversation-head">
      <button type="button" className="btn" onClick={() => setDiscuss(false)}>← Back to build</button>
      <span role="status">{stageNames[run.stage]} · {run.status}</span>
    </div>}
    <div ref={conversation} className="stream factory-stream" data-discuss={discuss} role="region" aria-label={discuss ? 'Build conversation' : 'Darius Immortals build'}>
      <div hidden={discuss}>
        <FactoryWorkbench run={run} title={factoryDisplayTitle(snap.currentTitle, run.title)} busy={busy} error={error} offline={!online}
          waiting={Boolean(snap.approval || snap.question)} {...(jobs === undefined ? {} : { jobs })}
          onAction={input => store.requestFactory(snap, input)} onDiscuss={() => setDiscuss(true)}
          {...(snap.permissionMode === 'manual' ? { onApprovals: () => store.openSettings('permissions') } : {})} />
      </div>
      {discuss && <div className="stream__col factory-conversation">
        <p><strong>Original request</strong>{run.request}</p>
        <div role="log" aria-label="Questions and answers">
          {run.conversation.map((entry, index) => <Fragment key={index}><p><strong>You</strong>{entry.question}</p><p><strong>Darius Immortals</strong>{entry.answer}</p></Fragment>)}
        </div>
        {error && <p role="alert">{error}</p>}
      </div>}
    </div>
    {discuss && <form className="factory-discussion" onSubmit={e => { e.preventDefault(); void ask() }}>
      <AskBox label="Ask about this build" placeholder="Ask about this build" text={question} setText={setQuestion} busy={busy || active} onSend={() => void ask()}>
        <p className="factory-note">{active ? 'You can ask when the build is paused or finished' : 'Darius answers here. Asking never changes the build.'}</p>
        <button className="btn" disabled={busy || active || !question.trim()}>{snap.factory?.busy ? 'Waiting…' : 'Ask'}</button>
      </AskBox>
    </form>}
  </>
}

function Chat({ snap: propSnap, page, agent = '', openAgent = () => {} }: { snap: Snapshot; page: DesktopPageName | null; agent?: string; openAgent?: (id: string) => void }): ReactElement {
  const snap = useLiveSnap(propSnap, SLICE_ALL & ~SLICE_SWARM & ~SLICE_SIDE_Q)
  const open = useDesktopNavigation(), chrome = useContext(WindowChrome), vibes = useVibesStyle()
  const fleet = useMemo(() => activityFleetRows(snap.fleet, snap.blocks), [snap.fleet, snap.blocks])
  const agentRow = agent ? fleet.find(r => r.id === agent || r.agentDetails?.requestKey === agent) : undefined
  const working = useMemo(() => fleet.filter(r => agentState(r.status).priority < 2).length, [fleet])
  const taskTitle = snap.factory?.run ? factoryDisplayTitle(snap.currentTitle, snap.factory.run.title)
    : snap.currentTitle || (snap.connection === 'online' ? 'New thread' : 'Not connected')
  const menuTitle = snap.factory?.run ? snap.currentTitle || 'Darius Immortals' : taskTitle
  const projectLabel = workspaceLabel(snap.cwd)
  const [renamingTitle, setRenamingTitle] = useState(false), [titleDraft, setTitleDraft] = useState(taskTitle)
  useEffect(() => { setRenamingTitle(false) }, [snap.currentId])
  const commitTitleRename = (): void => { const trimmed = titleDraft.trim(); setRenamingTitle(false); if (trimmed && trimmed !== taskTitle && snap.currentId) void store.renameSession(snap.sessionKey || snap.currentId, trimmed) }
  const changes = snap.changes
  const totals = useMemo(() => ({ adds: changes.reduce((s, f) => s + f.adds, 0), dels: changes.reduce((s, f) => s + f.dels, 0) }), [changes])
  const needsInput = snap.approval !== null || (snap.question !== null && snap.question.replyState !== 'reviewing')
  const onPage = page !== null
  const run = snap.factory?.run
  const voice = useVoiceTarget() === 'chat' && !onPage && !agent && snap.tab === 'activity'
  const home = !onPage && !agent && !isVscodeHost() && isBlankTask(snap)
  const codeHome = home && ![snap.acpBinding, snap.savedAcpBinding].some(binding => binding && binding.transport !== 'native')
  const jobsAvailable = !onPage && !agent && !voice && snap.tab === 'activity' && canViewFactoryBoard(snap)
  const jobsOpen = jobsAvailable && Boolean(snap.factoryBoard?.open)
  const jobsTrigger = useRef<HTMLButtonElement>(null), wasOpen = useRef(false)
  useLayoutEffect(() => {
    if (wasOpen.current && !jobsOpen) jobsTrigger.current?.focus({ preventScroll: true })
    wasOpen.current = jobsOpen
  }, [jobsOpen])
  const pageHeading = page === null ? null : desktopPageTitle(page, snap)
  const reviewRequest = (): void => {
    if (jobsOpen) store.showFactoryBoard(snap, false)
    store.showInteraction()
    if (!document.querySelector('.voice-surface')) {
      store.setTab('activity'); if (page) open(null); if (agent) openAgent('')
    }
    requestAnimationFrame(() => {
      const surface = document.querySelector('.voice-surface__requests') ?? document.querySelector('.conversation-surface:not([hidden]) .stream')
      const card = surface?.querySelector<HTMLElement>('.approval, .plancard, .qcard, .vq, .question-access')
      card?.scrollIntoView({ block: 'nearest' }); card?.focus({ preventScroll: true })
    })
  }
  const projectCrumb = snap.cwd ? <>
    <WorkspaceTrigger snap={snap} newThread={home} className="t3-breadcrumb__project"><ProjectMonogram name={projectLabel} seed={snap.cwd} size={16} /><span>{projectLabel}</span></WorkspaceTrigger>
    <span className="t3-breadcrumb__sep" aria-hidden="true">/</span>
  </> : null

  return (
    <main className="chat" data-long-crumb={Boolean(run) || codeHome || undefined}>
      <header className={`chat__head chat__head--minimal${vibes ? ' t3-topbar' : ''}`} data-workspace-header={vibes ? 'true' : undefined}>
        {!vibes && !chrome.sidebarVisible && <SidebarToggle />}
        {pageHeading && vibes ? <>
          <h1 className="desk-page-title">{page === 'schedules' ? 'Schedules' : pageHeading}</h1>
          <button type="button" className="workspace-page-nav__back" title="Back to conversation (Esc)" onClick={() => { store.setTab('activity'); open(null) }}>Back to conversation</button>
        </> : pageHeading ? (
          <div className="workspace-page-nav">
            <button type="button" className="workspace-page-nav__back" aria-label="Back to conversation" title="Back to conversation (Esc)" onClick={() => { store.setTab('activity'); open(null) }}><span aria-hidden="true">←</span> Back to conversation</button>
            <span className="workspace-page-nav__separator" aria-hidden="true">/</span><h1 className="workspace-page-nav__title">{pageHeading}</h1>
          </div>
        ) : vibes ? (
          agent ? (
            <nav className="t3-breadcrumb agent-crumb" aria-label="Sub-agent">
              {projectCrumb}<button type="button" className="agent-crumb__parent" title="Back to the task's conversation" onClick={() => openAgent('')}>{taskTitle}</button>
              <span className="t3-breadcrumb__sep" aria-hidden="true">/</span>
              <AgentMenu rows={fleet} {...(agentRow ? { currentId: agentRow.id } : {})} label={agentRow?.title ?? 'Agent'} title="Switch agent" onPick={openAgent} />
            </nav>
          ) : (
            <nav className="t3-breadcrumb" aria-label="Workspace breadcrumb">
              {projectCrumb}
              {renamingTitle ? (
                <input className="t3-breadcrumb__rename" autoFocus spellCheck={false} aria-label="Rename thread" value={titleDraft} onChange={e => setTitleDraft(e.target.value)} onBlur={commitTitleRename} onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); commitTitleRename() } else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setRenamingTitle(false); setTitleDraft(taskTitle) } }} />
              ) : <>
                <button type="button" className="chat__title t3-breadcrumb__thread" title={snap.currentId ? 'Double-click to rename thread' : undefined} onDoubleClick={() => { if (snap.currentId) { setTitleDraft(taskTitle); setRenamingTitle(true) } }} onContextMenu={e => { if (!snap.currentId) return; e.preventDefault(); store.openSessionMenu({ id: snap.currentId, key: snap.sessionKey || snap.currentId, title: menuTitle }, e.clientX, e.clientY) }}><span className="t3-breadcrumb__thread-text">{taskTitle}</span></button>
                {snap.currentId && <button type="button" className="t3-icon-btn t3-breadcrumb__actions" aria-label="Thread actions" aria-haspopup="menu" title="Thread actions" onClick={e => { const r = e.currentTarget.getBoundingClientRect(); store.openSessionMenu({ id: snap.currentId, key: snap.sessionKey || snap.currentId, title: menuTitle }, r.left, r.bottom + 4) }}><T3Icon name="chevronDown" size={12} /></button>}
              </>}
            </nav>
          )
        ) : (
          agent ? <nav className="agent-crumb" aria-label="Sub-agent">
            <button className="agent-crumb__parent" title="Back to the task's conversation" onClick={() => openAgent('')}>{taskTitle}</button><span className="agent-crumb__sep" aria-hidden="true">/</span>
            <AgentMenu rows={fleet} {...(agentRow ? { currentId: agentRow.id } : {})} label={agentRow?.title ?? 'Agent'} title="Switch agent" onPick={openAgent} />
          </nav> : <span className="chat__title">{taskTitle}</span>
        )}
        {!onPage && !agent && !jobsAvailable && fleet.length > 0 && <AgentMenu variant="count" rows={fleet} label={<>{fleet.length} agent{fleet.length === 1 ? '' : 's'}{working > 0 && <span className="agent-menu__live">{working} working</span>}</>} title="Open a sub-agent" onPick={openAgent} />}
        {!onPage && !agent && (isExternalAcpBinding(snap.acpBinding) ? (() => {
          const summary = activeAcpSummaryParts(snap.acpBinding).join(' · ')
          return <span className="hchip chat__kind chat__acp" data-provider={snap.acpBinding.provider} title={`External runtime: ${snap.acpBinding.name} (${transportBadgeLabel(snap.acpBinding.transport)})${summary ? ` · ${summary}` : ''}`}><RuntimeBrandIcon provider={snap.acpBinding.provider} size={12} /><span>{snap.acpBinding.name} · {transportBadgeLabel(snap.acpBinding.transport)}</span></span>
        })() : (!vibes && <span className="hchip chat__kind" title="Agent preset for this session · fixed after its first turn">{snap.currentAgentPreset === 'creator' ? 'Creator mode' : (snap.currentAgentPreset || 'default')}</span>))}
        <span className="composer__flex" />
        {jobsAvailable && !jobsOpen && <button type="button" ref={jobsTrigger} className="factory-jobs-trigger factory-quiet" disabled={snap.factory?.busy}
          aria-label={run ? 'Back to Jobs' : 'Jobs'} onClick={() => store.showFactoryBoard(snap, true)}>{run ? '← Jobs' : 'Jobs'}</button>}
        {needsInput && <button type="button" className="badge badge--need" title={snap.turnActive ? 'Needs input · acting paused' : 'Needs input'} onClick={reviewRequest}>Review request{snap.waitingInteractions?.length ? ` · ${snap.waitingInteractions.length + 1}` : ''}</button>}
        {page === null && snap.tab !== 'activity' && <button type="button" className="chat__view chat__back" aria-label="Back to conversation" title="Back to conversation (Esc)" onClick={() => store.setTab('activity')}><span aria-hidden="true">←</span> Back to conversation</button>}
        {!onPage && !agent && snap.swarm?.active && (() => {
          const sc = swarmMemberCounts(snap.swarm.members)
          return <button type="button" className="chat__view chat__swarm" data-working={sc.working > 0 ? 'true' : undefined} title="Open the Immortals Board" aria-label="Open Immortals Board" onClick={() => open('swarm')}><Icon name="tree" size={13} /> Immortals <span className="pillcount">{sc.working > 0 ? `${sc.working} working` : `${snap.swarm.members.length}`}</span></button>
        })()}
        {page === null && changes.length > 0 && <button className={`chat__view${snap.tab === 'changes' ? ' is-on' : ''}`} aria-pressed={snap.tab === 'changes'} onClick={() => store.setTab(snap.tab === 'changes' ? 'activity' : 'changes')}>Session edits <span className="pillcount"><span className="add">+{totals.adds}</span> <span className="del">−{totals.dels}</span></span></button>}
        {vibes ? (
          !onPage && !snap.noWorkspace && (
            <div className="t3-panel-controls" data-panel-layout-controls="true" role="group" aria-label="Panel layout controls">
              {!chrome.inspectorOpen && <button type="button" className={`t3-icon-btn${chrome.terminalDrawerOpen ? ' is-selected' : ''}`} aria-pressed={Boolean(chrome.terminalDrawerOpen)} aria-label="Toggle terminal drawer" title="Toggle terminal drawer (⌘J)" onClick={() => chrome.toggleTerminalDrawer?.()}><T3Icon name="panelBottom" size={15} /></button>}
              {chrome.toggleDetails && !jobsOpen && <button type="button" className={`t3-icon-btn${chrome.detailsOpen ? ' is-selected' : ''}`} data-thread-details-toggle="true" aria-pressed={Boolean(chrome.detailsOpen)} aria-label="Toggle thread details" title="Thread details" onClick={chrome.toggleDetails}><T3Icon name="squareMenu" size={15} /></button>}
              {!chrome.inspectorOpen && <WorkViewLinks snap={snap} onPick={panel => open(panel)} />}
            </div>
          )
        ) : <>
          {!onPage && !agent && !snap.noWorkspace && <SectionsMenu snap={snap} />}
          {!chrome.sidebarVisible && <RuntimeStatus snap={snap} compact />}
          {!chrome.inspectorOpen && <WorkspaceTools snap={snap} inspectorOpen={false} />}
        </>}
      </header>

      {!onPage && !agent && snap.connection !== 'online' && (snap.blocks.length > 0 || run) && <ConnectionBanner snap={snap} />}

      <div className={`chat__body${home && !jobsOpen ? ' chat__body--home' : ''}`} data-code-home={codeHome || undefined} data-voice-stage={voice || undefined}>
        {vibes && !onPage && !agent && !jobsOpen && chrome.detailsOpen && <ThreadDetailsCard snap={snap} mode={chrome.detailsMode ?? 'popover'} onClose={() => chrome.toggleDetails?.()} onNavigate={open} onOpenTerminal={() => chrome.toggleTerminalDrawer?.()} />}
        {snap.factoryBoard && <FactoryBoard key={snap.sessionKey} snap={snap} active={jobsOpen} />}
        {page === 'xerxes' && <Suspense fallback={null}><LazySupervisorPage /></Suspense>}
        {page && page !== 'xerxes' && <DesktopPage panel={page} snap={snap} />}
        {agent && !onPage && (agentRow
          ? <AgentInspector key={snap.sessionKey + ':' + agentRow.id} row={agentRow} rows={fleet} sessionKey={snap.sessionKey} online={snap.connection === 'online'} />
          : <section className="agent-inspector agent-pane" aria-label="Agent inspector"><div className="stream"><div className="stream__col"><p role="status">This agent is no longer available in this session.</p><button className="btn" onClick={() => openAgent('')}>Back to the conversation</button></div></div></section>)}
        <div className="conversation-surface" inert={voice} hidden={onPage || Boolean(agent) || home || jobsOpen}>
          {vibes && <div className="t3-topbar-fade" aria-hidden="true" />}
          {run ? <div hidden={snap.tab !== 'activity'} style={snap.tab === 'activity' ? { display: 'contents' } : undefined}>
            <FactoryThread key={`${snap.currentId}:${run.id}`} snap={snap} run={run} />
          </div> : !home && snap.tab === 'activity' && <ConversationStream snap={snap} hidden={onPage || Boolean(agent) || voice} />}
          {snap.tab === 'changes' && <div className="workspace"><ChangesTab snap={snap} /></div>}
          {snap.tab === 'plan' && <div className="workspace"><PlanTab snap={snap} /></div>}
          {snap.tab === 'log' && <div className="workspace workspace--log"><LogTab snap={snap} /></div>}
        </div>
        {home && !jobsOpen && <DesktopWelcomeIntro snap={snap} codeHome={codeHome} />}
        {!run && <div className="chat__composer-host" inert={voice} hidden={onPage || Boolean(agent) || jobsOpen}>
          {snap.factory?.error && <div role="alert" style={{ maxWidth: 'var(--conversation-width)', margin: '0 auto 8px', overflowWrap: 'anywhere' }}>{snap.factory.error}</div>}
          <Composer snap={snap} codeHome={codeHome} />
        </div>}
        {home && !jobsOpen && <WelcomeTasks snap={snap} />}
        {voice && <VoiceSurface />}
      </div>
      {vibes && !onPage && !agent && chrome.terminalDrawerOpen && (
        <TerminalDrawer key={`${snap.cwd}:${snap.sessionKey}`} snap={snap} height={chrome.terminalDrawerHeight ?? 280} onResize={h => chrome.setTerminalDrawerHeight?.(h)} onMoveToRightPanel={() => { chrome.toggleTerminalDrawer?.(); open('terminal') }} onClose={() => chrome.toggleTerminalDrawer?.()} />
      )}
    </main>
  )
}

function ConnectionBanner({ snap }: { snap: Snapshot }): ReactElement {
  const kind = connectionFailureKind(snap.error), retrying = snap.connection === 'connecting' || kind === 'transport'
  return (
    <div className="connection-status" role={retrying ? 'status' : 'alert'} aria-live="polite">
      <strong>{snap.navigating === 'fresh' ? 'Starting a new task…' : snap.navigating === 'session' ? 'Opening that task…' : snap.connection === 'connecting' ? 'Reconnecting…' : kind === 'transport' ? 'Connection lost. Retrying…' : kind === 'session' ? 'This session belongs to another workspace' : 'This workspace needs attention'}</strong>
      {snap.error && !snap.navigating && <span>{snap.error}</span>}
      {snap.navigating ? null : retrying ? <button onClick={() => store.retryConnection()}>Retry now</button> : <button onClick={() => store.openSettings()}>Open settings</button>}
    </div>
  )
}

// ── Activity stream ─────────────────────────────────────────────────────

export const TRANSCRIPT_TAIL_GROUPS = 50

export function attachTranscriptExpandListeners(
  el: Pick<HTMLElement, 'scrollTop' | 'addEventListener' | 'removeEventListener'> | null,
  win: Pick<Window, 'addEventListener' | 'removeEventListener'> | null,
  onExpandMore: () => void,
  onExpandAll: () => void,
): () => void {
  const onScroll = () => { if (el && el.scrollTop < 160) onExpandMore() }
  const onKeyDown = (e: KeyboardEvent) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'f') onExpandAll() }
  el?.addEventListener('scroll', onScroll, { passive: true })
  win?.addEventListener('keydown', onKeyDown)
  win?.addEventListener('xerxes:find', onExpandAll)
  return () => { el?.removeEventListener('scroll', onScroll); win?.removeEventListener('keydown', onKeyDown); win?.removeEventListener('xerxes:find', onExpandAll) }
}

const StreamGroupRow = memo(function StreamGroupRow({ group, disclosed, active, turnActive, inlineApproval, approval, permissionMode, changes, cwd }: {
  readonly group: readonly Block[]; readonly disclosed: boolean; readonly active: boolean; readonly turnActive: boolean
  readonly inlineApproval: boolean; readonly approval: Snapshot['approval']; readonly permissionMode: string; readonly changes: Snapshot['changes']; readonly cwd?: string
}): ReactElement {
  const updates = !disclosed && group[0]?.kind === 'notice' ? group.flatMap(b => b.kind === 'notice' && !b.error ? immortalsUpdate(b.text) ?? [] : []) : []
  return (
    <div className="stream__group" data-history-anchor={group[0]!.id}>
      {disclosed ? <ActivityGroup blocks={group} active={active} turnActive={turnActive} />
        : updates.length > 0 && updates.length === group.length ? <ImmortalsUpdates updates={updates} />
        : group.map(b => <BlockView key={b.id} block={b} />)}
      {inlineApproval && approval && <ApprovalCard key={approval.id} approval={approval} policy={permissionMode} inline />}
      <FilesChangedCard group={group} changes={changes} {...(cwd ? { cwd } : {})} />
    </div>
  )
})

const ConversationStream = memo(function ConversationStream({ snap }: { snap: Snapshot; hidden: boolean }) {
  return <Stream snap={snap} />
}, (prev, next) => prev.hidden === next.hidden && (prev.snap === next.snap || (next.hidden && prev.snap.sessionKey === next.snap.sessionKey && prev.snap.currentId === next.snap.currentId && prev.snap.sessionOpenRevision === next.snap.sessionOpenRevision)))

/** The visible question already represents this tool. Keep its history and all other calls intact. */
export function withoutActiveQuestionTool(blocks: readonly Block[], toolId?: string): readonly Block[] {
  if (!toolId) return blocks
  const index = blocks.findLastIndex(b => b.kind === 'tools' && b.items.some(i => i.id === toolId && i.state === 'working'))
  const group = blocks[index]
  if (group?.kind !== 'tools') return blocks
  const items = group.items.filter(i => i.id !== toolId || i.state !== 'working')
  const result = blocks.slice()
  if (items.length) result[index] = { ...group, items, running: items.some(i => i.state === 'working') }
  else result.splice(index, 1)
  return result
}

function Stream({ snap }: { snap: Snapshot }): ReactElement {
  const sessionScope = `${snap.currentId}:${snap.sessionOpenRevision}`
  const voice = useVoiceTarget() === 'chat'
  const [windowLimit, setWindowLimit] = useState(TRANSCRIPT_TAIL_GROUPS)
  useEffect(() => { setWindowLimit(TRANSCRIPT_TAIL_GROUPS) }, [sessionScope])
  const visible = useMemo(() => (snap.streamThinking ? snap.blocks : snap.blocks.filter(b => b.kind !== 'thinking')), [snap.streamThinking, snap.blocks])
  const question = voice || snap.interactionHidden ? null : snap.question
  const blocks = useMemo(() => {
    const transcript = snap.failed && !snap.turnActive ? withoutDuplicateFailure(visible, snap.failed.error) : visible
    return withoutActiveQuestionTool(transcript, question?.toolCallId)
  }, [visible, snap.failed, snap.turnActive, question?.toolCallId])
  const offline = snap.connection === 'offline', existingWork = Boolean(parseGoal(snap.goal) || snap.fleet.length || snap.todos?.length || snap.plan), empty = isEmptyConversation(snap)
  const turns = useMemo(() => chatTurnLinks(blocks, snap.queue), [blocks, snap.queue])
  // A page can contain nothing but tools from a single long reply. Fill in
  // nearby landmarks without mounting the older rows or moving the reader.
  const warmHistory = useRef({ sessionScope, pages: 0 })
  useEffect(() => {
    if (warmHistory.current.sessionScope !== sessionScope) warmHistory.current = { sessionScope, pages: 0 }
    if (turns.length >= 12 || !snap.historyMore || snap.historyLoading || snap.historyError ||
        snap.turnActive || warmHistory.current.pages >= 12 || isVscodeHost()) return
    const timer = setTimeout(() => {
      warmHistory.current.pages++
      void store.loadOlderHistory()
    }, 100)
    return () => clearTimeout(timer)
  }, [sessionScope, turns.length, snap.historyMore, snap.historyLoading, snap.historyError, snap.turnActive, blocks[0]?.id])
  const approval = voice || snap.interactionHidden ? null : snap.approval
  const approvalIndex = approval?.toolCallId ? blocks.findIndex(b => b.kind === 'tools' && b.items.some(i => i.id === approval.toolCallId)) : -1
  const inlineApproval = approval !== null && approvalIndex !== -1, floatApproval = approval !== null && !inlineApproval
  const failedCard = snap.failed && !snap.turnActive ? <FailedCard key={`${snap.sessionKey}:${snap.failed.turn}`} failed={snap.failed} /> : null
  const selectWindow = useMemo(createTranscriptWindow, [])
  const { ends, shownGroups, groupCount, hiddenGroupCount } = useMemo(() => selectWindow(blocks, snap.turnActive, windowLimit, approval?.toolCallId), [selectWindow, blocks, snap.turnActive, windowLimit, approval?.toolCallId])
  const { ref, loadOlder, showJumpLatest, scrollToLatest, unpin } = useTranscriptScroll(sessionScope, {
    more: Boolean(snap.historyMore), loading: Boolean(snap.historyLoading),
    automatic: !snap.historyError && hiddenGroupCount === 0,
    load: () => store.loadOlderHistory(),
  })
  const lastUserBlockId = useMemo(() => { for (let i = blocks.length - 1; i >= 0; i -= 1) if (blocks[i]?.kind === 'user') return blocks[i]!.id; return null }, [blocks])
  const seenUserScopeRef = useRef({ scope: sessionScope, userId: lastUserBlockId, voice })
  useLayoutEffect(() => {
    const prev = seenUserScopeRef.current; seenUserScopeRef.current = { scope: sessionScope, userId: lastUserBlockId, voice }
    if (voice || prev.scope !== sessionScope) return
    // Restoring an unanswered card must not pull a reader down to the tail.
    if (prev.voice) {
      if (document.activeElement === document.body) ref.current?.focus({ preventScroll: true })
    } else if (lastUserBlockId !== null && lastUserBlockId !== prev.userId) scrollToLatest()
  }, [sessionScope, lastUserBlockId, scrollToLatest, voice, ref])
  const windowExpandAnchorRef = useRef<HistoryScrollAnchor | null>(null)
  const expandWindow = useCallback((nextLimit: (current: number) => number, force = false): void => {
    if (!force && windowExpandAnchorRef.current) return
    const el = ref.current; if (el && !windowExpandAnchorRef.current) windowExpandAnchorRef.current = captureHistoryScrollAnchor(el)
    unpin(); setWindowLimit(nextLimit)
  }, [ref, unpin])
  useLayoutEffect(() => {
    const anchor = windowExpandAnchorRef.current; if (!anchor) return
    windowExpandAnchorRef.current = null; const el = ref.current; if (el) el.scrollTop = restoreHistoryScrollAnchor(el, anchor)
  }, [windowLimit, hiddenGroupCount, ref])
  useEffect(() => {
    if (hiddenGroupCount <= 0) return
    return attachTranscriptExpandListeners(ref.current, typeof window !== 'undefined' ? window : null, () => expandWindow(c => c + TRANSCRIPT_TAIL_GROUPS), () => expandWindow(c => Math.max(c, groupCount), true))
  }, [hiddenGroupCount, groupCount, ref, expandWindow])

  const [rewindRequest, setRewindRequest] = useState<{ target: RewindTarget; sessionKey: string; scope: string } | null>(null)
  const rewindTarget = rewindRequest?.scope === sessionScope && rewindRequest.sessionKey === snap.sessionKey ? rewindRequest.target : null
  const [rewindRestorePrompt, setRewindRestorePrompt] = useState(true), [rewindBusy, setRewindBusy] = useState(false), [rewindError, setRewindError] = useState<string | null>(null)
  const isExternalAcp = Boolean((snap.acpBinding && snap.acpBinding.transport !== 'native') || (snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native'))
  const openRewindDialog = useCallback((target: RewindTarget): void => {
    setRewindRequest({ target, sessionKey: snap.sessionKey, scope: sessionScope }); setRewindError(null)
    const trimmed = target.text.trim(); setRewindRestorePrompt(Boolean(trimmed && trimmed !== 'Continue after the runtime restart'))
  }, [sessionScope, snap.sessionKey])
  const rewindCtx = useMemo(() => ({ disabled: snap.turnActive || snap.connection !== 'online' || snap.navigating !== null, retryable: !isExternalAcp, onRequest: openRewindDialog }), [snap.turnActive, snap.connection, snap.navigating, isExternalAcp, openRewindDialog])

  if (offline && blocks.length === 0 && !question && !approval && !failedCard) return <div className="stream" ref={ref}><Offline cwd={snap.cwd} error={snap.error} /></div>

  const confirmRewind = async (): Promise<void> => {
    const sameSession = () => { const cur = store.getSnapshot(); return cur.navigating === null && cur.sessionKey === snap.sessionKey && `${cur.currentId}:${cur.sessionOpenRevision}` === sessionScope }
    if (!rewindTarget || rewindBusy || !sameSession()) return
    setRewindBusy(true); setRewindError(null)
    try {
      const result = await store.rewindToMessage({ ...(rewindTarget.messageIndex !== undefined ? { messageIndex: rewindTarget.messageIndex } : {}), ...(rewindTarget.text ? { text: rewindTarget.text } : {}), inclusive: true })
      if (result.superseded || !sameSession()) return
      if (!result.ok) { setRewindError(result.error || (rewindTarget.retry ? 'Could not retry this reply.' : 'Could not rewind this conversation.')); return }
      if (rewindTarget.retry) {
        const prompt = rewindPromptToRestore(result, true, rewindTarget.text)
        setRewindRequest(null); if (prompt) void store.submit(prompt)
        return
      }
      const restore = rewindPromptToRestore(result, rewindRestorePrompt, rewindTarget.text)
      setRewindRequest(null); if (restore) prefillComposerPrompt(restore)
    } finally { setRewindBusy(false) }
  }

  return (
    <ReplyEnds.Provider value={ends}><RewindContext.Provider value={rewindCtx}><QueuedFollowUps.Provider value={snap.queue}>
      <div className={`stream${empty && !failedCard && !question && !approval ? ' stream--welcome' : ''}`} ref={ref} tabIndex={0} role="region" aria-label="Conversation">
        {empty && !failedCard && !question && !approval ? <>
          {blocks.length > 0 && <div className="welcome-notices" aria-live="polite">{blocks.map(b => <BlockView key={b.id} block={b} />)}</div>}
          {existingWork ? <TaskContinuation snap={snap} /> : <CompactWelcome snap={snap} />}
        </> : (
          <div className="stream__col">
            {(snap.historyMore || snap.historyError) && hiddenGroupCount === 0 && <div className="history-pager">
              <button type="button" className="btn" disabled={snap.historyLoading} onClick={() => void loadOlder()}>{snap.historyLoading ? 'Loading earlier conversation…' : snap.historyError ? 'Retry loading earlier conversation' : 'Show earlier conversation'}</button>
              {snap.historyError && <p role="alert">{snap.historyError}</p>}
            </div>}
            {hiddenGroupCount > 0 && <div className="history-pager history-pager--window"><button type="button" className="btn" onClick={() => expandWindow(c => c + TRANSCRIPT_TAIL_GROUPS)}>Show earlier messages ({hiddenGroupCount})</button></div>}
            {shownGroups.map(({ key, blocks: group }, index) => {
              const hasInlineApproval = inlineApproval && group.some(b => b === blocks[approvalIndex])
              return <StreamGroupRow key={`${snap.currentId}:${key}`} group={group} disclosed={isDisclosedActivity(group, approval?.toolCallId)} active={snap.turnActive && index === shownGroups.length - 1} turnActive={snap.turnActive} inlineApproval={hasInlineApproval} approval={hasInlineApproval ? approval : null} permissionMode={snap.permissionMode} changes={snap.changes} {...(snap.cwd ? { cwd: snap.cwd } : {})} />
            })}
            {failedCard}
          </div>
        )}
        {floatApproval && <div className="stream__col"><ApprovalCard key={approval.id} approval={approval} policy={snap.permissionMode} /></div>}
        {question && question.replyState !== 'reviewing' && <div className="stream__col"><QuestionCard key={`${snap.currentId}:${question.requestId}`} question={question} plan={snap.plan} /></div>}
        {showJumpLatest && blocks.length > 0 && <div className="jump-latest-dock" data-scroll-ignore="true"><button type="button" className="jump-latest" aria-label="Scroll to end" data-working={snap.turnActive || undefined} title={snap.turnActive ? 'Still working · scroll to end' : 'Scroll to end'} onClick={scrollToLatest}><span className="jump-latest__label">Scroll to end</span> <Icon name="chevron" size={11} /></button></div>}
      </div>
      {!empty && <TurnNavigator scope={JSON.stringify(['chat', snap.storageScope, snap.cwd, snap.currentId || snap.sessionKey])}
        turns={turns} stream={ref} unpin={unpin} expand={() => setWindowLimit(groupCount)} />}
      {rewindTarget && (
        <ActionDialog title={rewindTarget.retry ? 'Retry this reply?' : 'Rewind conversation?'} confirmLabel={rewindTarget.retry ? 'Retry' : 'Rewind'} busyLabel={rewindTarget.retry ? 'Retrying…' : 'Rewinding…'} busy={rewindBusy} disabled={snap.navigating !== null} destructive={!rewindTarget.retry} {...(rewindError ? { error: rewindError } : {})} onCancel={() => { if (!rewindBusy) { setRewindRequest(null); setRewindError(null) } }} onConfirm={() => void confirmRewind()}>
          <p>{rewindTarget.retry ? 'Removes this reply and sends your message again. Changes it made to files stay as they are.' : 'Removes this message and every reply after it from this conversation.'}</p>
          {rewindTarget.text.trim() && <blockquote className="rewind-dialog__preview">{rewindTarget.text.trim().length > 220 ? `${rewindTarget.text.trim().slice(0, 219)}…` : rewindTarget.text.trim()}</blockquote>}
          {!rewindTarget.retry && rewindTarget.text.trim() && rewindTarget.text.trim() !== 'Continue after the runtime restart' && (
            <label className="rewind-dialog__check"><input type="checkbox" checked={rewindRestorePrompt} onChange={e => setRewindRestorePrompt(e.currentTarget.checked)} /><span>Put message back in the composer to edit and resend</span></label>
          )}
          {isExternalAcp && <p className="rewind-dialog__note">For external runtimes, this rewinds the Xerxes transcript and clears local errors.</p>}
        </ActionDialog>
      )}
    </QueuedFollowUps.Provider></RewindContext.Provider></ReplyEnds.Provider>
  )
}

export { AgentsCard }
export { Stream, Composer, ConnectionBanner, Announcer, GlobalKeys, TaskModal }

function TaskContinuation({ snap }: { snap: Snapshot }): ReactElement {
  const open = useDesktopNavigation()
  return <section className="task-continuation"><Icon name="activity" size={24} /><h1>Continue this task</h1><p>This session has saved work. Review its progress or send your next instruction below.</p><div><button type="button" className="btn" onClick={() => open('activity')}>Review activity</button>{(snap.todos?.length || snap.plan) ? <button type="button" className="btn" onClick={() => store.setTab('plan')}>View plan &amp; to-dos</button> : null}</div></section>
}

const workspaceTasks = (snap: Snapshot) => snap.sessions.filter(r => r.kind === 'main' && !r.current && (!snap.cwd || r.cwd === snap.cwd))

function CompactWelcome({ snap }: { snap: Snapshot }): ReactElement {
  const resumable = workspaceTasks(snap).slice(0, 4), dirty = snap.changes.length
  const adds = snap.changes.reduce((s, f) => s + f.adds, 0), dels = snap.changes.reduce((s, f) => s + f.dels, 0), place = workspaceLabel(snap.cwd)
  return <div className="welcome welcome--compact">
    <XerxesLogoMark size={48} className="welcome__logo welcome__logo--compact" alt="Xerxes Agents" />
    <h1 className="welcome__compact-title">What should Xerxes do{place ? <> in <b>{place}</b></> : ''}?</h1>
    {(snap.branch || dirty > 0) && <div className="t3-hero__meta welcome__compact-meta">
      {snap.branch && <span className="t3-hero__chip"><Icon name="branch" size={12} />{snap.branch}</span>}
      {dirty > 0 && <span className="t3-hero__chip"><span className="add">+{adds}</span><span className="del">−{dels}</span><span>{dirty} {dirty === 1 ? 'file' : 'files'}</span></span>}
    </div>}
    {resumable.length > 0 && <section className="welcome__resume" aria-label="Recent tasks here">
      <h2>Recent</h2>
      {resumable.map(r => <button type="button" className="resumerow" key={r.id} onClick={() => void store.openSession(r.id)}><span className="resumerow__dot" data-state={agentState(r.status).tone} aria-hidden="true" /><span className="resumerow__name">{r.title}</span><span className="resumerow__age">{r.age}</span></button>)}
    </section>}
  </div>
}

function DesktopWelcomeIntro({ snap, codeHome }: { snap: Snapshot; codeHome: boolean }): ReactElement | null {
  const notices = snap.blocks.filter(b => b.kind === 'notice'), project = snap.cwd ? workspaceLabel(snap.cwd) : ''
  if (codeHome && !notices.length) return null
  return <div className="welcome welcome--dispatch"><div className="welcome__desk">
    {!codeHome && <h1 className="welcome__wordmark">{project
      ? <>What should we work on in <WorkspaceTrigger snap={snap} newThread showCaret={false} className="welcome__project">{project}</WorkspaceTrigger>?</>
      : 'What are we working on?'}</h1>}
    {!codeHome && !project && <p className="welcome__hint">Choose a project or start a task below</p>}
    {notices.length > 0 && <div className="welcome-notices" aria-live="polite">{notices.map(b => <BlockView key={b.id} block={b} />)}</div>}
  </div></div>
}

function WelcomeTasks({ snap }: { snap: Snapshot }): ReactElement {
  const resumable = workspaceTasks(snap).map(row => ({ row, state: agentState(row.status) })).filter(({ state }) => state.priority < 2).sort((a, b) => b.state.priority - a.state.priority).slice(0, 4)
  return <div className="welcome--dispatch welcome__next">
    <div className="welcome__context" role="group" aria-label="Where this task runs">
      <WorkspaceTrigger snap={snap} newThread className="welcome__ctx welcome__ctx--btn"><Icon name="folder" size={13} /><span>{snap.cwd ? workspaceLabel(snap.cwd) : 'Choose workspace'}</span></WorkspaceTrigger>
      <span className="welcome__ctx-end">
        {snap.branch && <BranchPicker snap={snap} branch={snap.branch} className="welcome__ctx welcome__ctx--btn branch-trigger"><Icon name="branch" size={13} /><span>{snap.branch}</span><Icon name="caretDown" size={10} /></BranchPicker>}
        {snap.permissionMode && !isExternalAcpBinding(snap.acpBinding) && <button type="button" className="welcome__ctx welcome__ctx--btn" title="Approval policy · open settings" onClick={() => store.openSettings('permissions')}><Icon name="shield" size={13} />{permissionLabel(snap.permissionMode)}</button>}
      </span>
    </div>
    {resumable.length > 0 && <section className="welcome__resume" aria-label="In progress">
      <h2>In progress</h2>
      {resumable.map(({ row, state }) => <button type="button" className="resumerow" key={row.id} title={row.age} onClick={() => void store.openSession(row.id)}><span className="resumerow__dot" data-state={state.tone} aria-hidden="true" /><span className="resumerow__name">{row.title}</span><span className="resumerow__age">{state.label}</span><Icon name="chevron" size={12} /></button>)}
    </section>}
  </div>
}

function WorkspaceGate(): ReactElement {
  return <main className="chat"><div className="wsgate"><h1>Open your first workspace</h1><p>Pick the folder where you want Xerxes to work. Your files stay where they are.</p><button type="button" className="btn btn--solid wsgate__btn" onClick={() => store.chooseWorkspace()}>Choose folder…</button><p className="studio-muted">Next: connect a model provider, then start a task</p></div></main>
}

function Offline({ cwd, error }: { cwd: string; error: string | null }): ReactElement {
  const kind = connectionFailureKind(error)
  return <div className="offline">
    <div className="offline__mark"><AgentOrb size={32} state={kind === 'transport' ? 'connecting' : 'breathing'} live={kind === 'transport'} /></div>
    <h1>{kind === 'transport' ? 'Connecting to the shared daemon' : kind === 'session' ? 'Session belongs to another workspace' : 'Could not open this workspace'}</h1>
    {error && <p className="connection-error" role="alert">{error}</p>}
    <p>{kind === 'transport' ? 'Xerxes will reconnect automatically when the shared runtime is available.' : kind === 'session' ? 'Open the workspace that owns this conversation, or retry if you’ve just switched folders.' : 'Check that you can access the folder, then retry.'}</p>
    <button type="button" className="btn" onClick={() => store.retryConnection()}><Icon name="retry" size={13} /> Retry now</button>
    {cwd && <div className="cmd">Workspace: {cwd}</div>}
  </div>
}

export const ActivityGroup = memo(function ActivityGroup({ blocks, active, turnActive }: { blocks: Snapshot['blocks']; active: boolean; turnActive: boolean }): ReactElement {
  return <ToolTimelineGroup blocks={blocks} active={active} turnActive={turnActive} />
})

const ReplyEnds = createContext<ReadonlyMap<number, ReplyEnd>>(new Map())
const QueuedFollowUps = createContext<Snapshot['queue']>([])
export interface RewindTarget { readonly messageIndex?: number; readonly text: string; readonly retry?: boolean }
const RewindContext = createContext<{ readonly disabled: boolean; readonly retryable: boolean; readonly onRequest: (target: RewindTarget) => void } | null>(null)

function ReplyActionRow({ blockId }: { blockId: number }): ReactElement | null {
  const end = useContext(ReplyEnds).get(blockId), rewind = useContext(RewindContext)
  if (!end) return null
  // Retry only on the latest reply: on an older one it would also discard every later turn.
  const prompt = end.latest && rewind?.retryable ? end.prompt : undefined
  return <div className={`msg__actions msg__actions--reply${end.latest ? ' is-latest' : ''}`}>
    <CopyButton icon text={end.text} label="Copy reply" />
    {prompt && rewind && <button type="button" className="copybtn copybtn--icon msg__retry-btn" disabled={rewind.disabled} aria-label="Retry reply" title={rewind.disabled ? 'Stop the active turn before retrying' : 'Send your message again for a new reply'} onClick={e => { e.stopPropagation(); rewind.onRequest({ ...(prompt.messageIndex !== undefined ? { messageIndex: prompt.messageIndex } : {}), text: prompt.text, retry: true }) }}><Icon name="retry" size={14} /></button>}
  </div>
}

function AttachmentImage({ url, number }: { url: string; number: number }): ReactElement {
  return <a href={url} target="_blank" rel="noreferrer" title="Open image"><img src={url} alt={`Attached image ${number}`} /></a>
}

function DeferredAttachment({ imageRef, number }: { imageRef: string; number: number }): ReactElement {
  const placeholder = useRef<HTMLSpanElement>(null)
  const [image, setImage] = useState<{ url: string } | 'loading' | 'failed'>('loading')
  useEffect(() => {
    const node = placeholder.current
    if (!node || image !== 'loading') return
    let active = true
    const load = () => {
      void store.loadTranscriptImage(imageRef).then(
        url => { if (active) setImage({ url }) },
        () => { if (active) setImage('failed') },
      )
    }
    const observer = new IntersectionObserver(entries => {
      if (!active || !entries.some(entry => entry.isIntersecting)) return
      observer.disconnect()
      load()
    }, { rootMargin: '480px' })
    observer.observe(node)
    return () => { active = false; observer.disconnect() }
  }, [imageRef, image])
  if (typeof image === 'object') return <AttachmentImage url={image.url} number={number} />
  if (image === 'failed') return <button type="button" className="msg__image-placeholder" onClick={() => setImage('loading')}>Retry image {number}</button>
  return <span className="msg__image-placeholder" role="status" ref={placeholder}>Loading image {number}…</span>
}

const UserMessage = memo(function UserMessage({ block }: { block: Extract<Block, { kind: 'user' }> }): ReactElement {
  const { text, images = [], messageIndex } = block
  const queued = useContext(QueuedFollowUps).find(item => item.blockId === block.id)
  const [expanded, setExpanded] = useState(false), rewind = useContext(RewindContext)
  const long = !queued && !block.followUp && (text.length > 1600 || text.split('\n').length > 16)
  const command = /^\/(?:swarm|immortals)(?=\s|$)/i.exec(text)?.[0]
  return <div className="msg-turn msg-turn--user" data-turn-anchor={queued || block.unsent || block.contextSummary ? undefined : block.id}>
    {images.length > 0 && <div className="msg__images">{images.map((image, i) => typeof image === 'string'
      ? <AttachmentImage key={i} url={image} number={i + 1} />
      : <DeferredAttachment key={`${i}-${image.ref}`} imageRef={image.ref} number={i + 1} />)}</div>}
    {text && <div className="msg msg--user">
      <div className={`msg__text${long && !expanded ? ' msg__text--preview' : ''}`}>{command ? <><span className="msg__command">{command}</span>{text.slice(command.length)}</> : text}</div>
      {long && <button type="button" className="message-expand" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>{expanded ? 'Show less' : 'Show full message'}</button>}
    </div>}
    <div className="msg__actions">
      {queued
        ? <button type="button" className="copybtn copybtn--icon" title="Interrupt the current step and use this queued message now" aria-label="Interrupt the current step and use this queued message now" onClick={() => void store.promoteQueued(queued.id)}><Icon name="play" size={14} /></button>
        : !block.unsent && rewind && <button type="button" className="copybtn copybtn--icon msg__rewind-btn" disabled={rewind.disabled} aria-label="Rewind to before this message" title={rewind.disabled ? 'Stop the active turn before rewinding' : 'Rewind conversation to before this message'} onClick={e => { e.stopPropagation(); e.preventDefault(); rewind.onRequest({ ...(messageIndex !== undefined ? { messageIndex } : {}), text }) }}><T3Icon name="undo" size={14} /></button>}
      <CopyButton icon text={text} label="Copy message" />
    </div>
    {queued && <span className="msg__delivery" role="status"><Icon name="clock" size={12} />Queued for next step</span>}
    {block.unsent && <span className="msg__delivery" role="alert">Message unsent <button type="button" className="rsec__text" onClick={() => void store.retryFollowUp(block.id)}>Retry</button></span>}
  </div>
})

const RunnableReply = memo(function RunnableReply({ text, streaming }: { text: string; streaming: boolean }): ReactElement {
  const navigate = useDesktopNavigation()
  const run = useCallback(async (command: string) => { await store.runInTerminal(command); navigate('terminal') }, [navigate])
  return <CodeRunContext.Provider value={isVscodeHost() ? undefined : run}><Markdown text={text} className="md--agent" tail={streaming ? CARET : undefined} /></CodeRunContext.Provider>
})

export const BlockView = memo(function BlockView({ block }: { block: Snapshot['blocks'][number] }): ReactElement {
  if (block.kind === 'reflection') return <ConnectedReflectionCard reflection={block.reflection} />
  if (block.kind === 'agents') return <AgentsCard members={block.members} />
  if (block.kind === 'user') return block.contextSummary
    ? <details className="context-summary"><summary>Earlier conversation summary</summary><Markdown text={block.text} /></details>
    : <UserMessage block={block} />
  if (block.kind === 'agent') return <section className="msg msg--agent"><div className="msg__text"><RunnableReply text={block.text} streaming={block.streaming} /></div><ReplyActionRow blockId={block.id} /></section>
  if (block.kind === 'thinking') return <details className="thinkrow"><summary><span className="frow__icon"><Icon name="activity" size={14} /></span><span className="frow__label">Reasoning</span><span className="frow__sep">·</span><span className="frow__excerpt">{thinkingTailOf(block.text)}{block.streaming ? ' …' : ''}</span></summary><div className="thinkrow__body">{block.text}</div></details>
  if (block.kind === 'tools') return <div className="tlist">{block.items.map(item => <ToolCallRow key={item.id} item={item} label={toolLabelOf(item.verb)} />)}</div>
  if (block.kind === 'checkpoint') return <div className="frow frow--sys"><span className="frow__icon"><Icon name="clock" size={13} /></span><span className="frow__label">Checkpoint</span><span className="frow__sep">·</span><span className="frow__excerpt">turn {block.turn} end · <b>+{block.adds} −{block.dels}</b> cumulative</span></div>
  if (block.planDecision === 'continue' || (block.planDecision && !block.text.trim())) return <></>
  const update = !block.error && immortalsUpdate(block.text)
  if (update) return <ImmortalsUpdates updates={[update]} />
  if (block.text.length > 320 || block.text.split('\n').length > 4) return <details className="activity-notice"><summary><Icon name="activity" size={14} /><span>{block.text.split('\n')[0]!.slice(0, 160)}</span><Icon name="chevron" size={12} /></summary><OutputViewer text={block.text} label="Activity details" /></details>
  return <div className={`frow frow--sys${block.error ? ' frow--err' : ''}`}><span className="frow__icon"><Icon name={block.error ? 'warning' : 'info'} size={13} /></span><span className="frow__excerpt frow__excerpt--wrap" title={block.text.length > 160 ? block.text : undefined}>{block.text}</span></div>
})

const COMMAND_KEYS = ['command', 'cmd', 'CommandLine', 'script', 'shell'] as const
const COMMAND_KEY_LOWER = new Set(COMMAND_KEYS.map(k => k.toLowerCase()))
const APPROVAL_PLUMBING_KEYS = new Set(['waitmsbeforeasync', 'toolsummary', 'tool_summary', 'safetoautorun', 'blocking', 'isdaemon'])
const APPROVAL_DIFF_OMIT_KEYS = new Set(['path', 'Path', 'file_path', 'Target', 'Replacement', 'old_string', 'new_string', 'old_text', 'new_text', 'oldText', 'newText', 'content', 'Content'])
const APPROVAL_DIFF_PREVIEW_LINES = 16

const approvalToolSummaryOf = (inputs: Readonly<Record<string, unknown>> | undefined): string | null => {
  const raw = inputs?.toolSummary ?? inputs?.tool_summary
  return typeof raw === 'string' && raw.trim() ? raw.trim() : null
}
export const approvalKeyAction = (key: string, allowPermanent?: boolean): ApprovalResponse | null =>
  key === '1' ? 'allow_once' : key === '2' ? (allowPermanent === false ? 'deny' : 'allow_session') : key === '3' ? 'deny' : null
const approvalOptionDecision = (kind: string): 'approve' | 'approve_for_session' | 'reject' =>
  kind === 'allow_always' ? 'approve_for_session' : (kind === 'reject_once' || kind === 'reject_always') ? 'reject' : 'approve'
const approvalOptionButtonClass = (kind: string, vibes: boolean): string => {
  const isReject = kind === 'reject_once' || kind === 'reject_always', isPrimary = kind === 'allow_once'
  return vibes ? (isPrimary ? 'vq__submit' : isReject ? 'vq__skip vq__skip--danger' : 'vq__skip') : (isPrimary ? 'btn btn--solid' : isReject ? 'btn btn--danger' : 'btn')
}

function normalizeStructuredApprovalDiff(diff: { readonly path: string; readonly oldText?: string; readonly newText?: string }, fallbackPath: string): { readonly path: string; readonly before: string; readonly after: string } | null {
  if (diff.oldText === undefined && diff.newText === undefined) return null
  const rawBefore = diff.oldText ?? '', rawAfter = diff.newText ?? ''
  if (rawBefore && rawAfter) { const span = trimmedChangedLines(rawBefore, rawAfter, 3); return { path: diff.path || fallbackPath, before: span.before.join('\n'), after: span.after.join('\n') } }
  return { path: diff.path || fallbackPath, before: rawBefore, after: rawAfter }
}

function approvalDiffsOf(approval: NonNullable<Snapshot['approval']>): readonly { readonly path: string; readonly before: string; readonly after: string }[] {
  const inputs = approval.inputs
  const inputPath = inputs ? ((typeof inputs.file_path === 'string' && inputs.file_path.trim()) || (typeof inputs.path === 'string' && inputs.path.trim()) || (typeof inputs.Path === 'string' && inputs.Path.trim()) || '') : ''
  if (approval.diffs?.length) {
    const normalized = approval.diffs.map(e => normalizeStructuredApprovalDiff(e, inputPath)).filter((e): e is NonNullable<typeof e> => e !== null)
    if (normalized.length) return normalized
  }
  if (approval.diff) { const single = normalizeStructuredApprovalDiff(approval.diff, inputPath); if (single) return [single] }
  if (!inputs) return []
  const firstStr = (...keys: string[]): string | undefined => { for (const k of keys) if (typeof inputs[k] === 'string') return inputs[k] as string; return undefined }
  const before = firstStr('old_string', 'Target', 'old_text', 'oldText')
  const after = firstStr('new_string', 'Replacement', 'new_text', 'newText', 'content', 'Content')
  return before === undefined && after === undefined ? [] : [{ path: inputPath, before: before ?? '', after: after ?? '' }]
}

function ApprovalDiffPreview({ diff }: { readonly diff: { readonly path: string; readonly before: string; readonly after: string } }): ReactElement {
  const [expanded, setExpanded] = useState(false)
  const lines = useMemo(() => lineDiff(diff.before, diff.after), [diff.before, diff.after])
  const adds = useMemo(() => lines.filter(l => l.kind === 'add').length, [lines])
  const dels = useMemo(() => lines.filter(l => l.kind === 'del').length, [lines])
  const shown = expanded ? lines : lines.slice(0, APPROVAL_DIFF_PREVIEW_LINES), hiddenCount = lines.length - shown.length
  return (
    <div className="approval__diff" role="region" aria-label={diff.path ? `Proposed diff for ${diff.path}` : 'Proposed diff'}>
      <div className="approval__diff-head"><span className="approval__diff-path" title={diff.path || undefined}>{diff.path || 'File changes'}</span><span className="approval__diff-stats"><span className="add">+{adds}</span>{dels > 0 && <span className="del">−{dels}</span>}</span></div>
      <pre className="approval__diff-code">{shown.map((line, i) => <span key={i} className={`approval__diff-line approval__diff-line--${line.kind}`}><span className="approval__diff-sign" aria-hidden="true">{line.kind === 'add' ? '+' : line.kind === 'del' ? '−' : ' '}</span><code>{line.text || ' '}</code></span>)}</pre>
      {lines.length > APPROVAL_DIFF_PREVIEW_LINES && <button type="button" className="approval__diff-more" onClick={() => setExpanded(v => !v)}>{expanded ? 'Show less' : `Show ${hiddenCount} more line${hiddenCount === 1 ? '' : 's'}`}</button>}
    </div>
  )
}

function ApprovalBody({ approval, hideToolSummary = false }: { approval: NonNullable<Snapshot['approval']>; hideToolSummary?: boolean }): ReactElement | null {
  const diffs = approvalDiffsOf(approval), inputs = approval.inputs, toolSummary = approvalToolSummaryOf(inputs)
  const showInlineSummary = Boolean(toolSummary && !hideToolSummary && toolSummary !== approval.reason)
  const entries = inputs ? Object.entries(inputs).filter(([, v]) => v !== null && v !== undefined && v !== '') : []
  if (diffs.length > 0) {
    const rest = entries.filter(([k]) => !APPROVAL_DIFF_OMIT_KEYS.has(k) && !APPROVAL_PLUMBING_KEYS.has(k.toLowerCase()))
    return <>{showInlineSummary && <p className="approval__reason">{toolSummary}</p>}<div className="approval__diffs">{diffs.map((d, i) => <ApprovalDiffPreview key={`${d.path}:${i}`} diff={d} />)}</div>{rest.length > 0 && <ApprovalFields entries={rest} />}</>
  }
  if (!entries.length) return approval.description ? <pre className="approval__desc">{approval.description}</pre> : null
  const command = entries.find(([k]) => COMMAND_KEY_LOWER.has(k.toLowerCase()))
  if (command && typeof command[1] === 'string') {
    const rest = entries.filter(([k]) => !COMMAND_KEY_LOWER.has(k.toLowerCase()) && !APPROVAL_PLUMBING_KEYS.has(k.toLowerCase()))
    return <>{showInlineSummary && <p className="approval__reason">{toolSummary}</p>}<pre className="approval__desc">{command[1]}</pre>{rest.length > 0 && <ApprovalFields entries={rest} />}</>
  }
  const visibleEntries = entries.filter(([k]) => !APPROVAL_PLUMBING_KEYS.has(k.toLowerCase()))
  if (!visibleEntries.length) return showInlineSummary ? <p className="approval__reason">{toolSummary}</p> : approval.description ? <pre className="approval__desc">{approval.description}</pre> : null
  return <>{showInlineSummary && <p className="approval__reason">{toolSummary}</p>}<ApprovalFields entries={visibleEntries} /></>
}

function ApprovalFields({ entries }: { entries: readonly [string, unknown][] }): ReactElement {
  return <dl className="approval__fields">{entries.map(([k, v]) => <div key={k}><dt>{k.replace(/[_-]+/g, ' ')}</dt><dd>{typeof v === 'string' ? v : JSON.stringify(v, null, 1)}</dd></div>)}</dl>
}

export const isPlanExitApproval = (approval: Pick<NonNullable<Snapshot['approval']>, 'toolName' | 'action'>): boolean => /^ExitPlanMode(Tool)?$/.test(approval.toolName || approval.action || '')

export function ApprovalCard(props: { approval: NonNullable<Snapshot['approval']>; policy: string; inline?: boolean; blocks?: readonly Block[] }): ReactElement {
  const { blocks, ...rest } = props
  return isPlanExitApproval(props.approval) ? <PlanApprovalCard approval={props.approval} planId={props.approval.planId ?? latestArtifactId(blocks ?? store.getSnapshot().blocks)} policy={props.policy} external={isExternalAcpBinding(store.getSnapshot().acpBinding)} /> : <ToolApprovalCard {...rest} />
}

/** Matches `.plancard__doc` in layout.css. */
const PLAN_PREVIEW_HEIGHT = 200

type PlanChoice = 'current' | 'accept-all' | 'manual' | 'keep'
export const PLAN_CHOICES: readonly { readonly value: PlanChoice; readonly shortcut: string; readonly label: string; readonly detail: string }[] = [
  { value: 'current', shortcut: '4', label: 'Yes, keep current permissions', detail: 'Continue without changing the approval mode' },
  { value: 'accept-all', shortcut: '1', label: 'Yes, use Accept all', detail: 'Skip ordinary tool approvals; required confirmations still apply' },
  { value: 'manual', shortcut: '2', label: 'Yes, manually approve edits', detail: 'Ask before ordinary tool calls' },
  { value: 'keep', shortcut: '3', label: 'No, keep planning', detail: 'Tell the agent what to change' },
]

type PlanApprovalCardProps = { approval: NonNullable<Snapshot['approval']>; planId?: string | undefined; policy?: string; external?: boolean }
export function PlanApprovalCard(props: PlanApprovalCardProps): ReactElement {
  return <PlanApprovalDecision key={props.approval.id} {...props} />
}

function PlanApprovalDecision({ approval, planId, policy, external = false }: PlanApprovalCardProps): ReactElement {
  const open = useDesktopNavigation()
  const [selected, setChoice] = useState<PlanChoice>('current'), [note, setNote] = useState('')
  const reviewing = approval.reviewingPlan === true, [reviewMessage, setReviewMessage] = useState('')
  const askReview = async (): Promise<void> => {
    setReviewMessage('')
    try {
      if (!await store.askPlanReview(approval.id)) setReviewMessage('XERXES left this decision to you.')
    } catch (error) {
      setReviewMessage(error instanceof Error ? error.message : 'XERXES could not review this plan.')
    }
  }
  const choices = external ? PLAN_CHOICES.filter(opt => opt.value === 'current' || opt.value === 'keep') : PLAN_CHOICES
  const choice = choices.some(opt => opt.value === selected) ? selected : 'current'
  const modeLabel = external ? '' : policy === 'auto' ? 'Auto' : policy === 'manual' ? 'Manual' : policy === 'accept-all' ? 'Accept all' : ''
  const [plan, setPlan] = useState<{ readonly title: string; readonly content: string } | null>(null), [expanded, setExpanded] = useState(false)
  const doc = useRef<HTMLDivElement>(null), [clipped, setClipped] = useState(false)
  // A plan that already fits needs no fade and no "Show all".
  useLayoutEffect(() => { const el = doc.current; if (el) setClipped(el.scrollHeight > PLAN_PREVIEW_HEIGHT) }, [plan])
  const card = useRef<HTMLDivElement>(null)
  useEffect(() => { if (document.activeElement === document.body) card.current?.focus() }, [approval.id])
  useEffect(() => {
    setPlan(null); if (!planId) return
    let live = true
    void desktopCall(window.xerxes, store.getSnapshot().sessionKey, 'artifacts.read', { id: planId }).then(res => {
      const art = res.artifact; if (!live || !art || typeof art !== 'object') return
      const row = art as Record<string, unknown>
      if (typeof row.content === 'string' && row.content.trim()) setPlan({ title: typeof row.title === 'string' ? row.title : 'Plan', content: row.content })
    }).catch(() => {})
    return () => { live = false }
  }, [planId])
  const submit = (): void => {
    if (choice === 'keep') {
      const text = note.trim(); if (!text) return
      store.revisePlan(approval.id, text)
      setNote(''); return
    }
    store.approvePlan(approval.id, choice === 'current' ? undefined : choice)
  }
  const canSubmit = choice !== 'keep' || note.trim() !== ''
  return (
    <div ref={card} tabIndex={-1} className="plancard" role="alertdialog" aria-modal="false" aria-label="Review plan" onKeyDown={e => {
      if (e.defaultPrevented || e.repeat || e.nativeEvent.isComposing) return
      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); submit(); return }
      if (e.target instanceof HTMLTextAreaElement) return
      const option = choices.find(opt => opt.shortcut === e.key); if (option) { e.preventDefault(); setChoice(option.value) }
    }}>
      <DecisionEdge />
      <div className="plancard__head"><AgentOrb size={20} state="needs" /><h2 className="plancard__title">Review plan</h2><button type="button" className="plancard__hide" title="Hide this request without answering" aria-label="Hide this request" onClick={() => store.dismissInteraction()}><Icon name="close" size={13} /></button></div>
      {plan ? (
        <section className="plancard__plan" aria-label={plan.title}>
          <div ref={doc} className={`plancard__doc${expanded || !clipped ? ' is-open' : ''}`}><Markdown text={plan.content} className="md--compact" /></div>
          <div className="plancard__tools">{clipped && <button type="button" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>{expanded ? 'Show less' : 'Show all'}</button>}<button type="button" onClick={() => open('docs', planId)}><Icon name="file" size={12} /> Open beside</button></div>
        </section>
      ) : <button type="button" className="plancard__open" onClick={() => open('docs', planId)}><Icon name="file" size={13} /> Open the plan</button>}
      <div className="plancard__opts" role="radiogroup" aria-label="How to proceed">
        {choices.map(opt => <button key={opt.value} type="button" role="radio" aria-keyshortcuts={opt.shortcut} aria-checked={choice === opt.value} className="plancard__opt" onClick={() => setChoice(opt.value)}><kbd>{opt.shortcut}</kbd><span className="plancard__text"><span className="plancard__label">{opt.label}</span><span className="plancard__detail">{opt.value === 'current' && modeLabel ? `Current approval mode: ${modeLabel}` : opt.detail}</span></span></button>)}
      </div>
      {choice === 'keep' && <textarea className="plancard__note" aria-label="Refine the plan" placeholder="Tell the agent what to change, add or drop" rows={2} value={note} autoFocus onChange={e => setNote(e.target.value)} onKeyDown={e => { if (!e.nativeEvent.isComposing && e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); e.stopPropagation(); submit() } }} />}
      {reviewMessage && <div className="plancard__feedback" role="status">{reviewMessage}</div>}
      <div className="plancard__actions">
        {!external && approval.toolName === 'ExitPlanModeTool' && approval.canDelegatePlan && (
          <button type="button" className="btn" disabled={reviewing} onClick={() => void askReview()} title="XERXES can continue with current permissions or send the plan back. You can still decide first.">
            {reviewing ? 'XERXES is reviewing…' : 'Ask XERXES to review'}
          </button>
        )}
        <button type="button" className="plancard__submit" disabled={!canSubmit} onClick={submit}>{choice === 'keep' ? 'Send feedback' : 'Continue with the plan'} <kbd>⌘</kbd><kbd>↵</kbd></button>
      </div>
    </div>
  )
}

function ToolApprovalCard({ approval, policy, inline }: { approval: NonNullable<Snapshot['approval']>; policy: string; inline?: boolean }): ReactElement {
  const card = useRef<HTMLDivElement>(null), vibes = useVibesStyle()
  const dynamicOptions = approval.options?.length ? approval.options : null
  const canAllowSession = approval.allowPermanent !== false
  const toolSummary = approvalToolSummaryOf(approval.inputs), subtitle = approval.reason || toolSummary
  const hideBodySummary = Boolean(toolSummary && subtitle === toolSummary)
  const optionWarnings = dynamicOptions ? dynamicOptions.filter(o => Boolean(o.warning)).map(o => `${o.name}: ${o.warning}`) : []
  const primaryOption = dynamicOptions?.find(o => o.kind === 'allow_once')
  useEffect(() => {
    const prev = document.activeElement; if (prev === document.body) card.current?.focus()
    return () => { if (prev instanceof HTMLElement && prev.isConnected) prev.focus() }
  }, [approval.id])
  const renderDynamic = (forVibes: boolean) => dynamicOptions!.map((opt, idx) => (
    <button key={opt.optionId} type="button" className={approvalOptionButtonClass(opt.kind, forVibes)} data-option-id={opt.optionId} data-option-kind={opt.kind} title={opt.warning || undefined} onClick={() => store.approveWithOption(approval.id, opt.optionId, approvalOptionDecision(opt.kind))}>{opt.name}{idx < 9 && <> <kbd>{idx + 1}</kbd></>}</button>
  ))
  const label = approval.toolName || approval.action || ''
  if (vibes) {
    return (
      <div ref={card} tabIndex={-1} className="vq vq--approval" role="alertdialog" aria-modal="false" aria-label={`Approve ${label || 'tool call'}`} onKeyDown={e => {
        if (!e.repeat && !e.nativeEvent.isComposing && e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (primaryOption) store.approveWithOption(approval.id, primaryOption.optionId, approvalOptionDecision(primaryOption.kind)); else if (!dynamicOptions) store.approve(approval.id, 'allow_once') }
      }}>
        <span className="vq__pill"><AgentOrb size={20} state="needs" />Needs your input</span>
        <div className="vq__card">
          <DecisionEdge />
          <div className="vq__q vq__q--approval"><span className="vq__qtitle" title={label || undefined}>{approvalTitle(label)}</span><button type="button" className="vq__hide" title="Hide until you decide; the request stays pending" aria-label="Hide this request" onClick={() => store.dismissInteraction()}><Icon name="close" size={13} /></button></div>
          {subtitle && <p className="vq__reason">{subtitle}</p>}
          <div className="vq__body"><ApprovalBody approval={approval} hideToolSummary={hideBodySummary} /></div>
          {approval.cwd && <p className="vq__cwd" title={approval.cwd}>in {approval.cwd}</p>}
          {optionWarnings.map((w, i) => <p key={i} className="vq__reason" role="note">{w}</p>)}
          <div className="vq__actions">
            {dynamicOptions ? renderDynamic(true) : <>
              <button type="button" className="vq__submit" onClick={() => store.approve(approval.id, 'allow_once')}>Allow once <kbd>⌘</kbd><kbd>↵</kbd></button>
              {canAllowSession && <button type="button" className="vq__skip" onClick={() => store.approve(approval.id, 'allow_session')}>Allow for this session <kbd>2</kbd></button>}
              <button type="button" className="vq__skip" onClick={() => store.approve(approval.id, 'deny')}>Deny <kbd>{canAllowSession ? '3' : '2'}</kbd></button>
            </>}
          </div>
        </div>
      </div>
    )
  }
  return (
    <div ref={card} tabIndex={-1} className={`approval${inline ? ' approval--inline' : ''}`} role="alertdialog" aria-modal="false" aria-label={`Approve ${label || 'tool call'}`}>
      <DecisionEdge />
      <div className="approval__head"><AgentOrb size={20} state="needs" /><span className="approval__title" title={label || undefined}>{approvalTitle(label)}</span><button className="approval__dismiss" title="Hide until you decide. The request stays pending." aria-label="Hide this request" onClick={() => store.dismissInteraction()}><Icon name="close" size={13} /></button></div>
      {subtitle && <p className="approval__reason">{subtitle}</p>}
      <ApprovalBody approval={approval} hideToolSummary={hideBodySummary} />
      {optionWarnings.map((w, i) => <p key={i} className="approval__reason" role="note">{w}</p>)}
      <div className="approval__row">
        {dynamicOptions ? renderDynamic(false) : <>
          <button className="btn btn--solid" onClick={() => store.approve(approval.id, 'allow_once')}>Allow once <kbd>1</kbd></button>
          {canAllowSession && <button className="btn" onClick={() => store.approve(approval.id, 'allow_session')}>This session <kbd>2</kbd></button>}
          <button className="btn btn--danger" onClick={() => store.approve(approval.id, 'deny')}>Deny <kbd>{canAllowSession ? '3' : '2'}</kbd></button>
        </>}
      </div>
      <p className="approval__cwd" title={approval.cwd || undefined}><span className="appr-policy">Policy: {(approval.permissionMode ?? policy) || 'runtime default'}</span>{approval.cwd && <> · in {approval.cwd}</>}</p>
    </div>
  )
}

export function withoutDuplicateFailure(blocks: readonly Block[], error: string): readonly Block[] {
  const lastUser = blocks.findLastIndex(b => b.kind === 'user')
  const matches = (text: string) => text === error || (error.startsWith('Automatic context compaction failed:') && text.startsWith('Automatic context compaction failed:'))
  return blocks.filter((b, idx) => idx <= lastUser || !((b.kind === 'notice' && b.error && matches(b.text)) || (b.kind === 'agent' && b.text.trim().startsWith('[Error: ') && b.text.trim().endsWith(']') && matches(b.text.trim().slice(8, -1)))))
}

export function rewindPromptToRestore(result: { readonly ok: boolean; readonly superseded?: boolean; readonly restoredPrompt?: string }, requested: boolean, fallback = ''): string | null {
  if (!result.ok || result.superseded || !requested) return null
  const prompt = result.restoredPrompt ?? fallback.trim()
  return prompt && prompt !== 'Continue after the runtime restart' ? prompt : null
}

export function FailedCard({ failed }: { failed: NonNullable<Snapshot['failed']> }): ReactElement {
  const retryHintId = useId()
  const [compacting, setCompacting] = useState(false), [confirming, setConfirming] = useState(false), [rewinding, setRewinding] = useState(false), [rewindError, setRewindError] = useState<string>()
  const view = failureView(failed.error, Date.now()), compaction = view.kind === 'compaction'
  return (
    <div className="terr" role="alert">
      <div className="terr__head"><Icon name="error" size={14} /> Turn {failed.turn} failed</div>
      <div className="terr__body">{view.summary || failed.error}</div>
      {view.summary && <details><summary>What the provider said</summary><p>{failed.error}</p></details>}
      <div className="terr__row">
        {view.offerProviderSettings && <button className="btn btn--solid" onClick={() => store.openSettings('models')}>{view.kind === 'rate-limit' || view.kind === 'context-length' ? 'Switch model or provider' : 'Provider settings'}</button>}
        {compaction
          ? <button className="btn" disabled={compacting} onClick={async () => { setCompacting(true); try { await store.retryCompaction() } finally { setCompacting(false) } }}>{compacting ? 'Compacting…' : 'Retry compaction'}</button>
          : <button className="btn" {...(view.retryIsFutile ? { 'aria-describedby': retryHintId } : { title: 'Continue from where the turn stopped' })} onClick={() => store.retryFailed()}><Icon name="retry" size={13} /> Retry</button>}
        {view.retryIsFutile && <small className="studio-muted" id={retryHintId}>Retry after resolving the issue above</small>}
        <button type="button" className="btn" title="Remove the failed turn from this conversation" onClick={() => { setRewindError(undefined); setConfirming(true) }}><T3Icon name="undo" size={13} /> Rewind last turn</button>
        <button className="btn btn--ghost" onClick={() => store.resolveFailure()}>Dismiss</button>
      </div>
      {confirming && <ActionDialog title="Rewind the last turn?" confirmLabel="Rewind last turn" busyLabel="Rewinding…" busy={rewinding} destructive {...(rewindError === undefined ? {} : { error: rewindError })} onCancel={() => setConfirming(false)} onConfirm={async () => {
        if (rewinding) return; setRewinding(true); setRewindError(undefined)
        try {
          const res = await store.rewindToMessage({ inclusive: true })
          if (res.superseded) return
          if (!res.ok) { setRewindError(res.error || 'Could not rewind this conversation.'); return }
          setConfirming(false); const restore = rewindPromptToRestore(res, true); if (restore) prefillComposerPrompt(restore)
        } finally { setRewinding(false) }
      }}><p>This removes the last turn from the conversation. It does not undo changes to workspace files.</p></ActionDialog>}
    </div>
  )
}

function optionParts(option: string): { label: string; detail: string; recommended: boolean } {
  const at = option.indexOf(' — '), rawLabel = at > 0 ? option.slice(0, at) : option, detail = at > 0 ? option.slice(at + 3) : ''
  const lead = /^\s*\(recommended\)\s*/i, trail = /\s*\(recommended\)\s*$/i
  return { label: rawLabel.replace(lead, '').replace(trail, '').trim() || rawLabel, detail, recommended: lead.test(rawLabel) || trail.test(rawLabel) }
}

export const toggleQuestionOption = (current: readonly string[], option: string, multiSelect = false): string[] =>
  multiSelect ? (current.includes(option) ? current.filter(i => i !== option) : [...current, option]) : (current.includes(option) ? [] : [option])

export function formatQuestionAnswers(items: NonNullable<Snapshot['question']>['items'], selections: Readonly<Record<string, readonly string[]>>, others: Readonly<Record<string, string>>): Record<string, string> {
  const answers: Record<string, string> = {}
  for (const item of items) {
    const custom = others[item.id]?.trim() ?? '', picked = selections[item.id] ?? []
    if (item.multiSelect) { const combined = custom ? [...picked, custom] : [...picked]; if (combined.length) answers[item.id] = combined.join('\n') }
    else if (custom) answers[item.id] = custom
    else if (picked.length) answers[item.id] = picked.join(', ')
  }
  return answers
}

function QuestionAccess({ question, prompt }: { question: NonNullable<Snapshot['question']>; prompt: string }): ReactElement {
  const [confirm, setConfirm] = useState(false)
  const { requestId, replyState, replyError } = question
  const busy = replyState === 'stopping' || replyState === 'checking'
  const recover = (action: 'stop' | 'ask') => {
    setConfirm(false)
    void store.checkQuestionAccess(requestId, action)
  }
  return <section tabIndex={-1} className="question-access" aria-label="Question awaiting reply access">
    <strong>{prompt}</strong>
    {busy ? <div className="question-access__row" role="status">{replyState === 'stopping' ? 'Stopping this turn…' : 'Checking reply access…'}</div>
      : replyState === 'unavailable' ? <div className="question-access__row">
        <span role="alert">{replyError}</span>
        <button type="button" className="btn" onClick={() => void store.checkQuestionAccess(requestId)}>Try again</button>
      </div> : confirm ? <>
        <div className="question-access__row">Stopping ends this turn only. Asking again sends a new message in this thread. Your earlier answer stays unsent.</div>
        <div className="question-access__actions">
          <button type="button" className="btn btn--ghost" onClick={() => setConfirm(false)}>Keep waiting</button>
          <button type="button" className="btn btn--danger" onClick={() => recover('stop')}>Stop only</button>
          <button type="button" className="btn btn--solid" onClick={() => recover('ask')}>Stop and ask again</button>
        </div>
      </> : <div className="question-access__row">
        <span role={replyError ? 'alert' : 'status'}>{replyError ?? 'Only the original connection can answer. If you lost access, you can restart this question here.'}</span>
        {!question.mode && <button type="button" className="btn" onClick={() => setConfirm(true)}>Recover turn…</button>}
      </div>}
  </section>
}

function QuestionFeedback({ question }: { question: NonNullable<Snapshot['question']> }): ReactElement {
  if (question.replyState === 'sending') return <div role="status" className="question-feedback">Sending answer…</div>
  return <>
    <DecisionEdge />
    {question.needsOwner && <div className="question-feedback">Superagent needs your input</div>}
    {question.replyError && <div role="alert" className="question-feedback">{question.replyError}</div>}
  </>
}

export function UrlConsentCard({ question }: { readonly question: NonNullable<Snapshot['question']> }): ReactElement {
  const vibes = useVibesStyle(), [opened, setOpened] = useState(false)
  const item = question.items[0], consentKey = item?.id || 'url_consent', url = question.url || ''
  const promptText = question.message || item?.question || 'The agent requests opening an external link to continue.'
  const acceptValue = item?.options.find(o => /open|continue|accept|done|yes/i.test(o)) || item?.options[0] || 'accept'
  const declineValue = item?.options.find(o => /decline|reject|cancel|no/i.test(o)) || 'Decline'
  const openLink = (): void => {
    if (!url) return; setOpened(true)
    if (typeof window !== 'undefined' && window.xerxes?.openExternal) void window.xerxes.openExternal(url)
    else if (typeof window !== 'undefined' && typeof window.open === 'function') window.open(url, '_blank', 'noopener,noreferrer')
  }
  const accept = () => store.answerQuestion(question.requestId, { [consentKey]: acceptValue })
  const decline = () => store.answerQuestion(question.requestId, { [consentKey]: declineValue })
  const urlBox = url ? <div className="qcard__url-wrap"><code className="qcard__url" data-elicitation-url={url}>{url}</code></div> : null
  if (vibes) return (
    <div className="vq vq--url" role="alertdialog" aria-modal="false" aria-label="External link confirmation">
      <span className="vq__pill">{!question.replyState && <AgentOrb size={20} state="needs" />}External link requested</span>
      <div className="vq__card">
        <QuestionFeedback question={question} />
        <div className="vq__q"><Markdown text={promptText} className="md--compact" /></div>{urlBox}
        <div className="vq__actions"><button type="button" className="vq__skip vq__skip--danger" onClick={decline}>Decline</button>{url && <button type="button" className="vq__skip" onClick={openLink}>{opened ? 'Open link again' : 'Open link'}</button>}<button type="button" className="vq__submit" onClick={accept}>Continue / Done</button></div>
      </div>
    </div>
  )
  return (
    <div className="qcard qcard--url" role="alertdialog" aria-modal="false" aria-label="External link confirmation">
      <QuestionFeedback question={question} />
      <div className="qcard__head">{!question.replyState && <AgentOrb size={20} state="needs" />}<span className="qcard__title">External link confirmation</span></div>
      <div className="qcard__q"><Markdown text={promptText} className="md--compact" /></div>{urlBox}
      <div className="approval__row">{url && <button type="button" className="btn" onClick={openLink}>{opened ? 'Open link again' : 'Open link'}</button>}<button type="button" className="btn btn--solid" onClick={accept}>Continue / Done</button><button type="button" className="btn btn--danger" onClick={decline}>Decline</button></div>
    </div>
  )
}

function AskSuperagentButton({ requestId, vibes }: { requestId: string; vibes: boolean }): ReactElement {
  const [state, setState] = useState<'ready' | 'sending' | 'sent'>('ready')
  const [error, setError] = useState('')
  const ask = async () => {
    if (state !== 'ready') return
    setState('sending'); setError('')
    try { await store.askSuperagent(requestId); setState('sent') }
    catch (e) { setState('ready'); setError(e instanceof Error ? e.message : 'Superagent is unavailable.') }
  }
  return <>
    <button type="button" className={vibes ? 'vq__skip' : 'btn'} disabled={state !== 'ready'} onClick={() => void ask()}
      title="Ask Superagent to answer this question for you. You can still answer first.">
      <Icon name="spark" size={14} />{state === 'sending' ? 'Asking…' : state === 'sent' ? 'Asked Superagent' : 'Ask Superagent'}
    </button>
    {error && <span role="alert" className="notice is-error">{error}</span>}
  </>
}

export function QuestionCard({ question, plan, initialIndex = 0 }: { question: NonNullable<Snapshot['question']>; plan: Snapshot['plan']; initialIndex?: number }): ReactElement {
  const [selections, setSelections] = useState<Record<string, string[]>>({}), [others, setOthers] = useState<Record<string, string>>({})
  const [stepIndex, setStepIndex] = useState(() => Math.max(0, Math.min(initialIndex, Math.max(0, question.items.length - 1))))
  const cardRef = useRef<HTMLDivElement>(null), autoAdvanceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const isUrlMode = question.mode === 'url', review = !isUrlMode && isPlanReview(question), vibes = useVibesStyle()
  const total = question.items.length, safeIndex = total > 0 ? Math.max(0, Math.min(stepIndex, total - 1)) : 0, activeItem = question.items[safeIndex]
  const cancelAutoAdvance = () => { if (autoAdvanceTimerRef.current !== null) { clearTimeout(autoAdvanceTimerRef.current); autoAdvanceTimerRef.current = null } }
  useEffect(() => { cancelAutoAdvance(); setSelections({}); setOthers({}); setStepIndex(Math.max(0, Math.min(initialIndex, Math.max(0, question.items.length - 1)))) }, [question.requestId, initialIndex, question.items.length])
  useEffect(() => () => cancelAutoAdvance(), [])
  const isItemAnsweredIn = (item: NonNullable<Snapshot['question']>['items'][number], selMap: Record<string, string[]>, othMap: Record<string, string>): boolean =>
    (item.allowFreeform && Boolean(othMap[item.id]?.trim())) || (selMap[item.id]?.length ?? 0) > 0
  const isItemAnswered = (item: NonNullable<Snapshot['question']>['items'][number]) => isItemAnsweredIn(item, selections, others)
  const missingIndices = question.items.map((item, idx) => (isItemAnswered(item) ? -1 : idx)).filter(idx => idx >= 0)
  const answeredCount = total - missingIndices.length, canSubmit = !question.replyState && total > 0 && missingIndices.length === 0
  const nextUnansweredAfter = (fromIndex: number, selMap: Record<string, string[]>, othMap: Record<string, string>): number => {
    for (let i = fromIndex + 1; i < total; i += 1) if (question.items[i] && !isItemAnsweredIn(question.items[i]!, selMap, othMap)) return i
    for (let i = 0; i < fromIndex; i += 1) if (question.items[i] && !isItemAnsweredIn(question.items[i]!, selMap, othMap)) return i
    return -1
  }
  const goToStep = (index: number): void => { cancelAutoAdvance(); if (!total) return; setStepIndex(Math.max(0, Math.min(index, total - 1))); cardRef.current?.focus({ preventScroll: true }) }
  const scheduleAutoAdvance = (targetIndex: number): void => { cancelAutoAdvance(); autoAdvanceTimerRef.current = setTimeout(() => { autoAdvanceTimerRef.current = null; setStepIndex(targetIndex); cardRef.current?.focus({ preventScroll: true }) }, 150) }
  const selectPresetOption = (item: NonNullable<Snapshot['question']>['items'][number], option: string, index: number): void => {
    const multi = item.multiSelect === true
    const nextOptionList = toggleQuestionOption(selections[item.id] ?? [], option, multi)
    const nextSelections = { ...selections, [item.id]: nextOptionList }, nextOthers = multi ? others : { ...others, [item.id]: '' }
    setSelections(nextSelections); if (!multi) setOthers(nextOthers)
    if (!multi && total > 1 && nextOptionList.length > 0) { const nextStep = nextUnansweredAfter(index, nextSelections, nextOthers); if (nextStep >= 0 && nextStep !== index) scheduleAutoAdvance(nextStep) }
  }
  const submit = (): void => { cancelAutoAdvance(); if (!canSubmit) { if (missingIndices[0] !== undefined) goToStep(missingIndices[0]); return }; store.answerQuestion(question.requestId, formatQuestionAnswers(question.items, selections, others)) }
  const advanceOrSubmit = (): void => { cancelAutoAdvance(); if (canSubmit) { submit(); return }; const nextMissing = nextUnansweredAfter(safeIndex, selections, others); if (nextMissing >= 0) { goToStep(nextMissing); return }; if (safeIndex + 1 < total) goToStep(safeIndex + 1) }
  const handleCardKeyDown = (event: React.KeyboardEvent<HTMLDivElement>): void => {
    if (event.defaultPrevented || event.repeat || event.nativeEvent.isComposing || event.key !== 'Enter') return
    if (event.metaKey || event.ctrlKey) {
      if ((event.target as HTMLElement | null)?.closest('.vq__skip') || !canSubmit) return
      event.preventDefault(); event.stopPropagation(); submit()
    }
  }
  useEffect(() => {
    if (review || isUrlMode) return
    const prev = document.activeElement; if (prev === document.body) cardRef.current?.focus()
    return () => { if (prev instanceof HTMLElement && prev.isConnected) prev.focus() }
  }, [question.requestId, review, isUrlMode])
  useEffect(() => {
    if (review || isUrlMode || question.replyState) return
    const onKey = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return
      if (typeof document !== 'undefined' && document.querySelector('[role="dialog"][aria-modal="true"]')) return
      const target = event.target as HTMLElement | null, insideCard = Boolean(target && cardRef.current?.contains(target))
      const isEditable = Boolean(target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable))
      if (!insideCard || event.repeat || event.isComposing || isEditable) return
      if (total > 1 && event.key === 'ArrowLeft' && safeIndex > 0) { event.preventDefault(); goToStep(safeIndex - 1); return }
      if (total > 1 && event.key === 'ArrowRight' && safeIndex < total - 1) { event.preventDefault(); goToStep(safeIndex + 1); return }
      const n = Number.parseInt(event.key, 10); const item = question.items[safeIndex]; const opt = Number.isFinite(n) && n >= 1 ? item?.options[n - 1] : undefined
      if (!item || !opt) return; event.preventDefault(); selectPresetOption(item, opt, safeIndex)
    }
    const onEnter = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || event.key !== 'Enter') return
      if (typeof document !== 'undefined' && document.querySelector('[role="dialog"][aria-modal="true"]')) return
      const target = event.target as HTMLElement | null, modEnter = event.metaKey || event.ctrlKey
      const insideCard = Boolean(target && cardRef.current?.contains(target))
      if (!insideCard || event.repeat || event.isComposing) return
      const isEditable = Boolean(target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable))
      if (modEnter) {
        if (target?.closest('.vq__skip') || !canSubmit) return
        event.preventDefault(); event.stopPropagation(); submit(); return
      }
      if (target && (isEditable || target.tagName === 'BUTTON')) return
      event.preventDefault(); advanceOrSubmit()
    }
    window.addEventListener('keydown', onKey); window.addEventListener('keydown', onEnter)
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('keydown', onEnter) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [question, selections, others, safeIndex, review, isUrlMode])

  if (question.replyState === 'unavailable' || question.replyState === 'checking' || question.replyState === 'locked' || question.replyState === 'stopping') {
    return <QuestionAccess key={question.requestId} question={question} prompt={activeItem?.question ?? 'Waiting for an answer'} />
  }
  if (isUrlMode) return <UrlConsentCard question={question} />
  if (review) return <PlanReviewCard question={question} plan={plan} />
  if (!activeItem) return <></>
  const delegation = question.canDelegate && !question.replyState ? <AskSuperagentButton key={question.requestId} requestId={question.requestId} vibes={vibes} /> : null
  const picked = selections[activeItem.id] ?? [], other = others[activeItem.id] ?? '', multi = activeItem.multiSelect === true
  const onOtherKey = (e: React.KeyboardEvent) => { if (!e.repeat && !e.nativeEvent.isComposing && e.key === 'Enter' && (e.metaKey || e.ctrlKey || !e.shiftKey)) { e.preventDefault(); e.stopPropagation(); if (e.metaKey || e.ctrlKey) submit(); else advanceOrSubmit() } }

  if (vibes) {
    const skippable = question.items.every(i => i.allowFreeform)
    const skip = () => { cancelAutoAdvance(); store.answerQuestion(question.requestId, Object.fromEntries(question.items.map(i => [i.id, 'Skipped']))) }
    const currentAnswered = isItemAnswered(activeItem), isLastStep = safeIndex >= total - 1
    const showNext = total > 1 && !isLastStep, showSubmit = total === 1 || isLastStep || canSubmit
    const compactOptions = !multi && activeItem.options.length >= 2 && activeItem.options.length <= 3 &&
      activeItem.options.every(option => option.length <= 32 && !optionParts(option).detail && !optionParts(option).recommended)
    const progressPct = total > 0 ? Math.round((answeredCount / total) * 100) : 0
    return (
      <div ref={cardRef} tabIndex={-1} className="vq" data-question="" role="form" aria-label="Agent questions" onKeyDown={handleCardKeyDown}>
        <div className="vq__card">
          <QuestionFeedback question={question} />
          {total > 1 && <div className="vq__bar">
            <div className="vq__bar-title">{`Question ${safeIndex + 1} of ${total}`}</div>
            <div className="vq__stepper" role="tablist" aria-label="Question steps">
              <button type="button" className="vq__nav-btn" aria-label="Previous question" disabled={safeIndex <= 0} onClick={() => goToStep(safeIndex - 1)}><T3Icon name="arrowLeft" size={12} /></button>
              <div className="vq__steps">{question.items.map((stepItem, idx) => { const stepDone = isItemAnswered(stepItem), isCurrent = idx === safeIndex; return <button key={stepItem.id} type="button" role="tab" aria-selected={isCurrent} aria-label={`Question ${idx + 1}${stepDone ? ' (answered)' : ''}`} title={stepItem.question} className={`vq__step${isCurrent ? ' is-current' : ''}${stepDone ? ' is-done' : ''}`} onClick={() => goToStep(idx)}>{stepDone ? <Icon name="check" size={10} /> : idx + 1}</button> })}</div>
              <button type="button" className="vq__nav-btn" aria-label="Next question" disabled={safeIndex >= total - 1} onClick={() => goToStep(safeIndex + 1)}><T3Icon name="arrowRight" size={12} /></button>
            </div>
            <span className="vq__progress" aria-hidden="true"><span className="vq__progress-fill" style={{ width: `${progressPct}%` }} /></span>
          </div>}
          <div key={activeItem.id} className="vq__item" data-vq-index={safeIndex} data-answered={currentAnswered ? 'true' : undefined} data-multi={multi ? 'true' : undefined}>
            <div className="vq__q">{!question.replyState && <span className="vq__prompt-icon" aria-hidden="true"><AgentOrb size={20} state="needs" /></span>}<div className="vq__qtext"><Markdown text={activeItem.question} className="md--compact" />{multi && <span className="vq__multi-hint">Select all that apply</span>}</div></div>
            {activeItem.options.length > 0 && <div className="vq__opts" data-compact={compactOptions || undefined} role={multi ? 'group' : 'radiogroup'} aria-label={activeItem.question}>
              {activeItem.options.map((option, oi) => {
                const on = picked.includes(option), { label, detail, recommended } = optionParts(option)
                return <button key={option} type="button" role={multi ? 'checkbox' : 'radio'} aria-checked={on} className="vq__opt" onClick={() => selectPresetOption(activeItem, option, safeIndex)}>
                  {multi ? <span className="vq__check" aria-hidden="true">{on ? <Icon name="check" size={12} /> : null}</span> : <span className="vq__choice" aria-hidden="true">{on ? <Icon name="check" size={14} /> : oi < 9 ? <kbd>{oi + 1}</kbd> : <span className="vq__radio" />}</span>}
                  <span className="vq__text"><span className="vq__label-row"><span className="vq__label">{label}</span>{recommended && <span className="vq__rec">Recommended</span>}</span>{detail && <span className="vq__detail">{detail}</span>}</span>
                  {multi && oi < 9 && <kbd className="vq__key" aria-hidden="true">{oi + 1}</kbd>}
                </button>
              })}
            </div>}
          </div>
          <div className="vq__actions">
            {activeItem.allowFreeform && (
                <div className="vq__reply" data-checked={other.trim() !== '' ? 'true' : 'false'} onClick={e => { if (!(e.target as HTMLElement | null)?.closest('textarea, input, button')) e.currentTarget.querySelector<HTMLElement>('textarea, input')?.focus() }}>
                  <button type="button" role={multi ? 'checkbox' : 'radio'} aria-checked={other.trim() !== ''} aria-label={activeItem.placeholder || 'Other'} className="vq__other-toggle" onClick={e => { cancelAutoAdvance(); e.currentTarget.parentElement?.querySelector<HTMLElement>('textarea, input')?.focus(); if (!multi) setSelections(p => ({ ...p, [activeItem.id]: [] })) }}>
                    {other.trim() ? <Icon name="check" size={15} /> : <T3Icon name="edit" size={14} />}
                  </button>
                  <textarea rows={1} className="vq__other-input" aria-label="Other answer" placeholder={activeItem.placeholder || (activeItem.options.length > 0 ? 'Write your own answer…' : 'Type your answer…')} spellCheck={false} value={other} onChange={e => { cancelAutoAdvance(); const el = e.currentTarget; el.style.height = 'auto'; el.style.height = `${Math.min(el.scrollHeight, 160)}px`; setOthers(p => ({ ...p, [activeItem.id]: el.value })); if (!multi) setSelections(p => ({ ...p, [activeItem.id]: [] })) }} onKeyDown={onOtherKey} />
                </div>
            )}
            {(delegation || total > 1) && <div className="vq__actions-left">
              {delegation}
              {total > 1 && safeIndex > 0 && <button type="button" className="vq__back" onClick={() => goToStep(safeIndex - 1)}><T3Icon name="arrowLeft" size={12} /><span>Back</span></button>}
              {total > 1 && (missingIndices.length > 0 ? <button type="button" className="vq__status vq__status--pending" onClick={() => goToStep(missingIndices[0]!)}>{answeredCount} of {total} answered</button> : <span className="vq__status vq__status--ready"><Icon name="check" size={12} /> All {total} answered</span>)}
            </div>}
            <div className="vq__actions-right">
              {skippable && <button type="button" className="vq__skip" title="Answer “Skipped” and let the agent continue" disabled={Boolean(question.replyState)} onClick={skip}>Skip</button>}
              {showNext && <button type="button" className={`vq__next${!showSubmit && currentAnswered ? ' is-primary' : ''}`} onClick={() => goToStep(safeIndex + 1)}><span>Next</span><T3Icon name="arrowRight" size={12} /></button>}
              {showSubmit && <button type="button" className="vq__submit" disabled={!canSubmit} onClick={submit}>{total === 1 ? 'Send answer' : 'Submit'} <kbd aria-hidden="true">⌘↵</kbd></button>}
            </div>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div ref={cardRef} tabIndex={-1} className="qcard" role="form" aria-label="Agent questions" onKeyDown={handleCardKeyDown}>
      <QuestionFeedback question={question} />
      <div className="qcard__head">{!question.replyState && <AgentOrb size={20} state="needs" />}<span className="qcard__title">{total === 1 ? 'The agent has a question' : `Question ${safeIndex + 1} of ${total}`}</span></div>
      <div key={activeItem.id} style={{ display: 'grid', gap: 6 }}>
        <div className="qcard__q"><Markdown text={activeItem.question} className="md--compact" />{multi && <span className="vq__multi-hint">Select all that apply</span>}</div>
        {activeItem.options.length > 0 && <div className="optlist" role={multi ? 'group' : 'radiogroup'} aria-label={activeItem.question}>
          {activeItem.options.map((option, oi) => { const on = picked.includes(option); return <button key={option} type="button" role={multi ? 'checkbox' : 'radio'} aria-checked={on} className={`opt${on ? ' is-approve' : ''}`} onClick={() => selectPresetOption(activeItem, option, safeIndex)}><span className="opt__label">{option}</span><span className="opt__kbd">{on ? <Icon name="check" size={12} /> : oi < 9 ? <kbd>{oi + 1}</kbd> : null}</span></button> })}
        </div>}
        {activeItem.allowFreeform && <div className="otherbox"><input aria-label="Other answer" placeholder={activeItem.placeholder || (activeItem.options.length ? 'Or type your own answer…' : 'Type your answer…')} spellCheck={false} value={other} onChange={e => { cancelAutoAdvance(); setOthers(p => ({ ...p, [activeItem.id]: e.target.value })); if (!multi) setSelections(p => ({ ...p, [activeItem.id]: [] })) }} onKeyDown={onOtherKey} /></div>}
      </div>
      <div className="approval__row">
        {delegation}
        {total > 1 && safeIndex > 0 && <button type="button" className="btn" onClick={() => goToStep(safeIndex - 1)}>Back</button>}
        {total > 1 && safeIndex < total - 1 && <button type="button" className="btn" onClick={() => goToStep(safeIndex + 1)}>Next</button>}
        {(total === 1 || safeIndex === total - 1 || canSubmit) && <button type="button" className="btn btn--solid" disabled={!canSubmit} onClick={submit}>{total === 1 ? 'Send answer' : 'Send answers'} <kbd>⏎</kbd></button>}
      </div>
    </div>
  )
}

function PlanReviewCard({ question, plan }: { question: NonNullable<Snapshot['question']>; plan: Snapshot['plan'] }): ReactElement {
  const [feedback, setFeedback] = useState(''), [picked, setPicked] = useState<string | null>(null)
  const item = question.items[0]
  const approveOption = item?.options.find(o => /approve|accept|start|proceed|go ahead|yes/i.test(o)) ?? ''
  const otherOptions = item ? item.options.filter(o => o !== approveOption) : [], firstOtherKey = approveOption ? 2 : 1
  const answer = (value: string) => { if (item) store.answerQuestion(question.requestId, { [item.id]: value }) }
  const readyToSend = feedback.trim() || picked
  const onKey = (e: React.KeyboardEvent<HTMLDivElement>): void => {
    if (e.defaultPrevented || e.repeat || e.nativeEvent.isComposing || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey || question.replyState) return
    const target = e.target as HTMLElement
    if (target.closest('input,textarea,[contenteditable="true"]')) return
    if (e.key === '1' && approveOption) { e.preventDefault(); answer(approveOption) }
    else if (/^[1-9]$/.test(e.key) && otherOptions[Number(e.key) - firstOtherKey]) { e.preventDefault(); setPicked(otherOptions[Number(e.key) - firstOtherKey]!) }
    else if (e.key === 'Enter' && readyToSend && !target.closest('button,a')) { e.preventDefault(); answer(readyToSend) }
  }
  if (!item) return <></>
  return (
    <div className="qcard qcard--plan" tabIndex={-1} role="form" aria-label="Plan review" onKeyDown={onKey}>
      <QuestionFeedback question={question} />
      <div className="qcard__head">{!question.replyState && <AgentOrb size={20} state="needs" />}<span className="qcard__header-tag">Plan review</span><span className="appr-policy">Nothing runs until you decide</span></div>
      <div className="qcard__q">{item.question}</div>
      {plan && <Markdown text={plan.markdown} />}
      <div className="optlist">
        {approveOption && <button type="button" className="opt is-approve" onClick={() => answer(approveOption)}><span className="opt__label">{approveOption}</span><span className="opt__kbd"><kbd>1</kbd></span></button>}
        {otherOptions.map((opt, idx) => <button key={opt} type="button" className={`opt${picked === opt ? ' is-approve' : ''}`} onClick={() => setPicked(opt)}><span className="opt__label">{opt}</span>{/revis|edit|change|feedback/i.test(opt) ? <span className="opt__desc">· tell the agent what to revise</span> : null}<span className="opt__kbd">{idx + firstOtherKey < 10 ? <kbd>{idx + firstOtherKey}</kbd> : null}</span></button>)}
      </div>
      <div className="otherbox">
        <span>or</span>
        <input aria-label="Plan revision feedback" placeholder="feedback for the next revision…" value={feedback} onChange={e => setFeedback(e.target.value)} onKeyDown={e => { if (!e.nativeEvent.isComposing && e.key === 'Enter' && readyToSend) { e.preventDefault(); answer(feedback.trim() || picked!) } }} />
        {readyToSend ? <button type="button" className="btn btn--solid" onClick={() => answer(feedback.trim() || picked!)}>Send <kbd>⏎</kbd></button> : null}
      </div>
    </div>
  )
}

// ── Composer ────────────────────────────────────────────────────────────

export const MAX_IMAGE_EDGE = 2000
export const MAX_IMAGE_BYTES = 3_750_000

async function fittedImage(file: File): Promise<Blob> {
  if (typeof createImageBitmap !== 'function' || typeof document === 'undefined') return file
  let bitmap: ImageBitmap
  try { bitmap = await createImageBitmap(file) } catch { return file }
  try {
    const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(bitmap.width, bitmap.height))
    if (scale >= 1 && file.size <= MAX_IMAGE_BYTES) return file
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(bitmap.width * scale)); canvas.height = Math.max(1, Math.round(bitmap.height * scale))
    const ctx = canvas.getContext('2d'); if (!ctx) return file
    ctx.imageSmoothingQuality = 'high'; ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    const encode = (type: string, q?: number) => new Promise<Blob | null>(r => canvas.toBlob(r, type, q))
    const first = await encode(file.type === 'image/jpeg' ? 'image/jpeg' : 'image/png', 0.92)
    if (first && first.size <= MAX_IMAGE_BYTES) return first
    for (const q of [0.9, 0.8, 0.7, 0.6]) { const jpeg = await encode('image/jpeg', q); if (jpeg && jpeg.size <= MAX_IMAGE_BYTES) return jpeg }
    return first ?? file
  } finally { bitmap.close() }
}

export async function composerImages(files: Iterable<File>): Promise<ComposerImage[]> {
  const images: ComposerImage[] = []
  for (const file of files) {
    if (!file.type.startsWith('image/')) continue
    const fitted = await fittedImage(file), bytes = new Uint8Array(await fitted.arrayBuffer())
    let binary = ''
    for (let o = 0; o < bytes.length; o += 0x8000) binary += String.fromCharCode(...bytes.subarray(o, o + 0x8000))
    images.push({ id: crypto.randomUUID(), mediaType: fitted.type || file.type, data: btoa(binary), name: file.name || 'Pasted image' })
  }
  return images
}

export const IMAGE_ONLY_MESSAGE = 'See the attached image.'

function composerSendBlock(snap: Snapshot, sending: boolean): string | undefined {
  if (snap.connection !== 'online') return 'Waiting for workspace runtime…'
  if (snap.factory?.selected && (sending || snap.factory.busy)) return 'Drafting build brief…'
  if (snap.factory?.selected && !canDraftFactory(snap)) return 'Use a new Code thread to draft a build brief'
  if (snap.compacting) return snap.compacting
  if (snap.steeringPending) return 'Steering… waiting for the current step to hand over.'
  if (snap.submissionPending || sending) return 'Sending the previous message…'
  return undefined
}

function ComposerTurnStatus({ snap, steerBlock }: { snap: Snapshot; steerBlock: string | undefined }): ReactElement {
  const retry = !snap.stopArmed && !steerBlock ? snap.retryProgress : null
  const now = useProgressNow(snap.turnStartedAt != null || Boolean(retry?.delayMs), snap.turnStartedAt)
  return <div className={`streamstatus composer-status${snap.stopArmed ? ' streamstatus--armed' : ''}`}>
    <AgentOrb size={20} state={orbStateOf(snap)} />
    <span role="status" aria-live={retry ? 'off' : 'polite'}>{snap.stopArmed
      ? <span className="streamstatus__phrase">Press <kbd>Esc</kbd> again to stop this task and its agents</span>
      : <span className="streamstatus__phrase">{steerBlock ?? composerPhraseOf(snap, now)}</span>}</span>
    <span className="streamstatus__clock">{elapsedOf(elapsedSecondsAt(now, snap.turnStartedAt, snap.turnSeconds))}</span>
  </div>
}

function Composer({ snap, codeHome = false }: { snap: Snapshot; codeHome?: boolean }): ReactElement {
  const open = useDesktopNavigation(), workspace = (snap.storageScope ?? '') + snap.cwd, key = draftKey(workspace, snap.currentId || snap.sessionKey)
  const factory = Boolean(snap.factory?.selected), imagePicker = useRef<HTMLInputElement>(null)
  const [initialDraft] = useState(() => readDraft(key)), [hasText, setHasText] = useState(() => /\S/.test(initialDraft))
  const [hintQuery, setHintQuery] = useState(() => wantsHints(initialDraft) ? initialDraft : ''), [completions, setHints] = useState<{ items: CompletionHintItem[]; index: number } | null>(null)
  const hints = factory ? null : completions
  const [images, showImages] = useState(() => readDraftImages(key))
  const setImages = (update: (prev: ComposerImage[]) => ComposerImage[]) => {
    const updated = updateDraftImages(key, update)
    if (latestDraft.current.identity.key === key) showImages(updated)
  }
  const attach = (files: Iterable<File>) => { void composerImages(files).then(added => { if (added.length) setImages(c => [...c, ...added]) }) }
  const ref = useRef<HTMLTextAreaElement>(null), hintSeq = useRef(0), sendingDraft = useRef(false), dictation = useRef<DictationControl>(null)
  const [sending, setSending] = useState(false)
  const latestDraft = useRef({ identity: { key, workspace, sessionId: snap.currentId }, text: initialDraft, hasText, hintQuery })
  const setDraft = useCallback((update: string | ((prev: string) => string), persist = true): void => {
    const cur = latestDraft.current, text = typeof update === 'string' ? update : update(cur.text)
    if (ref.current && ref.current.value !== text) ref.current.value = text
    cur.text = text; if (persist) queueDraft(cur.identity.key, text)
    const filled = /\S/.test(text); if (filled !== cur.hasText) { cur.hasText = filled; setHasText(filled) }
    const query = /^\s*\//.test(text) && wantsHints(text) ? text : ''
    if (query !== cur.hintQuery) { hintSeq.current += 1; setHints(null); cur.hintQuery = query; setHintQuery(query) }
  }, [])
  const [voicePhase, setVoicePhase] = useState<VoicePhase>('idle')
  const speechPending = voicePhase === 'starting' || voicePhase === 'transcribing'
  const liveImages = useRef(images); useLayoutEffect(() => { liveImages.current = images }, [images])
  const insertSpeech = (text: string): string => {
    const input = ref.current, prev = latestDraft.current.text
    if (!input || latestDraft.current.identity.key !== key) return prev
    commitSpeech(input, text)
    setDraft(input.value); return prev
  }
  useEffect(() => {
    if (factory) return
    const prepareTeam = (e: Event) => {
      const cmd: unknown = (e as CustomEvent<unknown>).detail
      if (e.defaultPrevented || typeof cmd !== 'string' || !cmd.startsWith('/immortals ') || !ref.current || ref.current.disabled || latestDraft.current.text.trim() || images.length || sendingDraft.current) return
      e.preventDefault(); setDraft(cmd); setHints(null); requestAnimationFrame(() => ref.current?.focus())
    }
    window.addEventListener('xerxes:prepare-immortals', prepareTeam); return () => window.removeEventListener('xerxes:prepare-immortals', prepareTeam)
  }, [images.length, factory])
  useLayoutEffect(() => {
    const cur = latestDraft.current, next = { key, workspace, sessionId: snap.currentId }, prev = cur.identity; cur.identity = next
    if (prev.key === key) return
    showImages(readDraftImages(key))
    hintSeq.current += 1; setHints(null); setDraft(transitionDraft(prev, next, cur.text), false); ref.current?.focus()
  }, [key, workspace, snap.currentId, setDraft])
  useLayoutEffect(() => { const flush = () => flushDraft(key); window.addEventListener('pagehide', flush); return () => { window.removeEventListener('pagehide', flush); flush() } }, [key])
  useEffect(() => {
    const add = (e: Event) => { const d = (e as CustomEvent<unknown>).detail; if (typeof d === 'string') { setDraft(v => v ? v + ' ' + d : d); ref.current?.focus() } }
    const insert = (e: Event) => { const d = (e as CustomEvent<unknown>).detail; if (typeof d === 'string') { setDraft(v => applyCompletion(d) + v); setHints(null); ref.current?.focus() } }
    const prefill = (e: Event) => {
      const d = (e as CustomEvent<unknown>).detail
      if (typeof d === 'string') {
        const owner = store.getSnapshot()
        setDraft(d); setHints(null); ref.current?.focus()
        if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => { const el = ref.current; if (el) { el.focus(); el.setSelectionRange(d.length, d.length) } })
      }
    }
    window.addEventListener('xerxes:add-context', add); window.addEventListener('xerxes:insert-command', insert); window.addEventListener('xerxes:prefill-prompt', prefill)
    return () => { window.removeEventListener('xerxes:add-context', add); window.removeEventListener('xerxes:insert-command', insert); window.removeEventListener('xerxes:prefill-prompt', prefill) }
  }, [])
  const send = async (mode: 'default' | 'steer' = 'default', dictated = false): Promise<void> => {
    const live = store.getSnapshot(), draft = latestDraft.current.text, attached = liveImages.current
    if (factory !== Boolean(live.factory?.selected) || (factory && (live.factory !== snap.factory || mode === 'steer'))) return
    if (live.sessionKey !== snap.sessionKey || live.currentId !== snap.currentId || latestDraft.current.identity.key !== key || composerSendBlock(live, sendingDraft.current)) return
    if (mode === 'steer' && (!live.turnActive || (!dictated && speechPending))) return
    if (!dictated && dictation.current?.finishAndSend(prev => { if (prev === draft && latestDraft.current.identity.key === key && images === liveImages.current) void send(mode, true) })) return
    if (mode === 'default' && !dictated && hints && hints.items.length > 0 && wantsHints(draft)) { const item = hints.items[hints.index]; if (item) { pickHint(item); return } }
    if (!draft.trim() && (factory || !attached.length)) return
    open(null)
    const origin = latestDraft.current.identity, sent = draft
    writeDraft(origin.key, sent); sendingDraft.current = true; setSending(true)
    try {
      const payload = sent.trim() || IMAGE_ONLY_MESSAGE
      const inputOrigin = sent.trim() && !live.turnActive && profileAvailable(live) ? 'composer' : undefined
      const delivered = factory ? await store.requestFactory(live, { action: 'draft', text: payload, images: attached })
        : mode === 'steer' ? await store.steerNow(payload, attached) : await store.submit(payload, undefined, attached, inputOrigin)
      if (delivered) {
        setImages(c => c.filter(img => !attached.includes(img)))
        const cur = latestDraft.current, next = acceptedDraft(origin, cur.identity, sent, cur.text)
        if (next !== cur.text) setDraft(next, false)
      }
    } finally { sendingDraft.current = false; setSending(false) }
  }
  useEffect(() => {
    const seq = ++hintSeq.current
    if (factory || !hintQuery || snap.connection !== 'online') { setHints(null); return }
    const timer = setTimeout(() => {
      void store.completeText(hintQuery).then(items => { if (hintSeq.current === seq) setHints({ items, index: 0 }) }).catch(() => { if (hintSeq.current === seq) setHints({ items: [], index: 0 }) })
    }, 90)
    return () => clearTimeout(timer)
  }, [key, factory, hintQuery, snap.connection, snap.acpBinding?.connected, snap.acpBinding?.agent_id, snap.acpBinding?.available_commands, snap.acpBinding?.discovered_skills])
  const pickHint = (item: CompletionHintItem): void => { hintSeq.current += 1; setDraft(applyCompletion(item.value)); setHints(null); ref.current?.focus() }
  const hintsRef = useRef<HTMLDivElement>(null)
  useEffect(() => { hintsRef.current?.querySelector('.hints__row.is-on')?.scrollIntoView({ block: 'nearest' }) }, [hints?.index, hints?.items.length])

  const externalAcp = isExternalAcpBinding(snap.acpBinding)
  const hasExternalAcpSession = externalAcp || Boolean(snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native')
  const acpSupportsImages = !externalAcp || snap.acpBinding?.capabilities?.prompt.image !== false
  const hasAcpPlanMode = externalAcp && Boolean(snap.acpBinding?.modes?.some(m => /^(plan|planning)$/i.test(m.id)))
  const inPlanMode = externalAcp ? /^(plan|planning)$/i.test(snap.acpBinding?.current_mode ?? '') : snap.planMode
  const sendBlock = composerSendBlock(snap, sending)
  const steerBlock = sendBlock ?? (speechPending ? 'Waiting for dictation to finish…' : undefined)
  const liveAntigravitySteer = Boolean(snap.acpBinding?.connected && snap.acpBinding.provider === 'antigravity')
  const placeholder = snap.connection !== 'online' ? 'Waiting for workspace runtime…' : snap.compacting ? 'Compacting the conversation. You can send when it finishes.' : snap.turnActive ? (liveAntigravitySteer ? 'Send a live follow-up…' : 'Add a follow-up…') : inPlanMode ? 'Planning · describe the outcome, or /plan <msg> to steer' : 'Describe what you need'
  const vscode = isVscodeHost(), vibes = useVibesStyle()
  const modePicker = factory || (codeHome && canDraftFactory(snap))
    ? <FactoryModePicker key={key} selected={factory} disabled={Boolean(snap.factory?.busy || sending)} onChange={value => store.selectFactory(snap, value)} />
    : null
  const mic = !vscode && !snap.settingsOpen && <>
    <Dictation key={key} compact control={dictation} input={ref} onPhase={setVoicePhase} onText={insertSpeech} onSettings={() => store.openSettings('voice')} />
    {!factory && hasText && !sendBlock && !hasExternalAcpSession && voicePhase === 'idle' && snap.currentId && snap.sessionKey && snap.model &&
      <RefineDraft key={JSON.stringify([key, snap.sessionKey, snap.model])} input={ref} write={setDraft} target={{ key: snap.sessionKey, id: snap.currentId, model: snap.model }} />}
    {!factory && <LiveVoiceButton disabled={voicePhase !== 'idle'} />}
  </>
  const attachTitle = acpSupportsImages ? 'Add files or folders as context' : `Add files or folders as context · ${snap.acpBinding!.name} does not support image attachments`
  const steerBtn = snap.turnActive && (hasText || images.length > 0) ? <button type="button" className="cchip composer__text composer__steer" disabled={Boolean(steerBlock)} title={steerBlock ?? (liveAntigravitySteer ? 'Send a live follow-up now when supported (⌘⏎)' : 'Stop the running step and send this message now (⌘⏎)')} onClick={() => void send('steer')}>Steer now</button> : null

  return (
    <div className="composer-wrap" data-working={snap.turnActive || snap.compacting || snap.submissionPending || snap.steeringPending || sending ? '' : undefined} onMouseDown={e => { if (!(e.target as HTMLElement).closest('button,a,input,textarea,select,[role="menu"],[role="dialog"],.hints,.composer__images')) { e.preventDefault(); ref.current?.focus() } }}>
      {hints && (
        <div className="hints">
          <div className="hints__header"><strong>{externalAcp ? `${snap.acpBinding!.name} commands & skills` : 'Commands & skills'}</strong><span>{hints.items.length} available</span></div>
          <div id="composer-hints-list" className="hints__list" role="listbox" aria-label="Command and skill hints" ref={hintsRef}>
            {hints.items.length === 0 && <div className="hints__empty">No matches. Try another name or description.</div>}
            {hints.items.map((item, i) => (
              <button key={`${item.runtimeProvider ?? item.kind}:${item.value}`} id={`composer-hint-${i}`} type="button" role="option" aria-selected={i === hints.index} className={`hints__row${i === hints.index ? ' is-on' : ''}`} onMouseEnter={() => setHints({ ...hints, index: i })} onClick={() => pickHint(item)}>
                <span className="hints__label">{item.label}<small className={item.runtimeProvider ? 'hints__badge hints__badge--acp' : undefined} data-provider={item.runtimeProvider}>{item.badge ?? (item.kind === 'skill' ? 'Skill' : 'Command')}</small></span>
                <span className="hints__meta">{item.meta}</span>
              </button>
            ))}
          </div>
          <div className="hints__keys"><span>Type to filter</span><kbd>↵</kbd> / <kbd>Tab</kbd> complete <kbd>↑↓</kbd> pick <kbd>Esc</kbd> dismiss</div>
        </div>
      )}
      {!snap.turnActive && (snap.compacting || snap.submissionPending || snap.steeringPending || sending) && <div className="streamstatus composer-status" role="status" aria-live="polite"><AgentOrb size={20} state={snap.compacting ? 'working' : 'connecting'} /><span className="streamstatus__phrase">{sendBlock}</span></div>}
      {snap.turnActive && <ComposerTurnStatus snap={snap} steerBlock={steerBlock} />}
      {!modePicker && <ComposerTaskSummary snap={snap} />}
      {!factory && !vscode && !vibes && !codeHome && <RepoBar snap={snap} />}
      {snap.cwdMissing ? <MissingFolderBanner cwd={snap.cwd} /> : <AcpActiveBanner snap={snap} />}
      <div className="composer-dock"><div className="composer" onDragOver={e => { if (acpSupportsImages && Array.from(e.dataTransfer.items).some(i => i.type.startsWith('image/'))) e.preventDefault() }} onDrop={e => { if (!acpSupportsImages) return; const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith('image/')); if (files.length) { e.preventDefault(); attach(files) } }}>
        {images.length > 0 && <div className="composer__images" aria-label="Attached images">{images.map(img => <ComposerAttachment key={img.id} name={img.name} src={`data:${img.mediaType};base64,${img.data}`} remove={() => setImages(c => c.filter(i => i.id !== img.id))} />)}</div>}
        <textarea
          ref={ref} className="composer__input" role="combobox" aria-autocomplete="list" aria-expanded={Boolean(hints)}
          {...(hints ? { 'aria-controls': 'composer-hints-list' } : {})}
          {...(hints && hints.items.length > 0 ? { 'aria-activedescendant': `composer-hint-${hints.index}` } : {})}
          aria-label={factory ? 'Build request' : 'Message'} rows={1} defaultValue={initialDraft} readOnly={factory && snap.factory?.busy}
          placeholder={voiceHint(voicePhase) || (factory ? 'What do you want to build or fix?' : placeholder)}
          onChange={e => {
            dictation.current?.edited(); setDraft(e.currentTarget.value)
          }}
          onBlur={() => flushDraft(key)}
          onPaste={e => {
            if (!acpSupportsImages) return
            const files = Array.from(e.clipboardData.files).filter(f => f.type.startsWith('image/'))
            if (!files.length) return
            if (!e.clipboardData.getData('text/plain')) e.preventDefault()
            attach(files)
          }}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing) return
            if (!factory && (!externalAcp || hasAcpPlanMode) && e.key === 'Tab' && e.shiftKey && !e.altKey && !e.metaKey && !e.ctrlKey) { e.preventDefault(); store.togglePlanMode(); return }
            if (e.key === 'Enter' && (e.metaKey || e.ctrlKey) && store.getSnapshot().turnActive) { e.preventDefault(); void send('steer') }
            else if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send('default') }
            else if (hints && hints.items.length > 0 && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) { e.preventDefault(); setHints({ ...hints, index: (hints.index + (e.key === 'ArrowDown' ? 1 : hints.items.length - 1)) % hints.items.length }) }
            else if (e.key === 'Tab' && hints && hints.items[hints.index]) { e.preventDefault(); pickHint(hints.items[hints.index]!) }
            else if (e.key === 'Escape' && hints) { e.preventDefault(); e.stopPropagation(); hintSeq.current += 1; setHints(null) }
          }}
        />
        {!factory && <ComposerSend vibes={vibes} active={snap.turnActive || Boolean(snap.submissionPending)} ready={!sendBlock} hasContent={hasText || images.length > 0} voice={voicePhase} onStop={() => store.cancel()} onSend={() => void send('default')} />}
      </div></div>
      {factory ? (
        <div className="composer__toolbar factory-toolbar">
          <input type="file" hidden multiple accept="image/*" ref={imagePicker} onChange={e => { if (e.currentTarget.files) attach(Array.from(e.currentTarget.files)); e.currentTarget.value = '' }} />
          <button type="button" className="cchip composer__icon" title="Attach images" aria-label="Attach images" onClick={() => imagePicker.current?.click()}><T3Icon name="paperclip" size={16} /></button>
          {modePicker}
          <span className="composer__flex" />
          <T3ModelPicker snap={snap} />{mic}
          <button type="button" className="btn btn--solid" disabled={Boolean(sendBlock) || speechPending || (!hasText && voicePhase === 'idle')} onClick={() => void send('default')}>Draft build brief</button>
        </div>
      ) : vibes ? (
        <div className="composer__toolbar t3-composer-toolbar">
          <button type="button" className="cchip composer__icon t3-attach-btn" data-images-supported={acpSupportsImages ? 'true' : 'false'} title={attachTitle} aria-label="Add context" onClick={() => open('files')}><T3Icon name="paperclip" size={16} /></button>
          {modePicker}
          {!vscode && !externalAcp && snap.permissionMode && !isBlankTask(snap) && <button type="button" className="cchip composer__text composer__perm" title={`Approval policy for this task: ${snap.permissionMode} · open settings`} onClick={() => store.openSettings('permissions')}>{permissionLabel(snap.permissionMode)}</button>}
          {vscode ? <button type="button" className={`cchip composer__icon composer__aside-icon${snap.sideQuestionOpen || snap.sideQuestionStreaming ? ' is-on' : ''}`} disabled={snap.connection !== 'online'} title="Ask an ephemeral side question without interrupting or polluting this chat (⌘; or /btw)" aria-label="Ask side question" onClick={() => open('btw')}><Icon name="chat" size={14} /></button>
            : snap.sideQuestionStreaming ? <button type="button" className="cchip composer__text composer__aside is-on" title="Open side question (⌘;)" onClick={() => open('btw')}>Ask aside</button> : null}
          <span className="composer__flex" />{steerBtn}
          {!hasExternalAcpSession && snap.providerRelay && <RelayBadge relay={snap.providerRelay} />}
          <T3ModelPicker snap={snap} />{mic}
        </div>
      ) : (
        <div className="composer__toolbar">
          <button type="button" className="cchip composer__icon" data-images-supported={acpSupportsImages ? 'true' : 'false'} title={attachTitle} aria-label="Add context" onClick={() => open('files')}><Icon name="plus" size={16} /></button>
          {modePicker}
          {steerBtn}{mic}
          {!externalAcp && <>
            <button type="button" className="cchip composer__text composer__perm" title={`Approval policy for this task: ${snap.permissionMode || 'not configured'} · open settings`} onClick={() => store.openSettings('permissions')}>{permissionLabel(snap.permissionMode)}</button>
            <button type="button" className={`cchip composer__text composer__plan${snap.planMode ? ' is-on' : ''}`} aria-pressed={snap.planMode} title={snap.planMode ? 'Planning first. Switch to work directly.' : 'Plan before making changes.'} onClick={() => store.togglePlanMode()}>{snap.planMode ? 'Plan first' : 'Plan'}</button>
            <div className="chipanchor">
              <button type="button" className={`cchip composer__text delegation-chip${snap.delegationMode === 'auto' ? '' : ' is-on'}`} aria-haspopup="dialog" aria-expanded={snap.delegationMenuOpen} title="Choose how eagerly this task uses agents and workflows" onClick={() => store.toggleDelegationMenu()}>{!vibes && <Icon name="agents" size={14} />}Agents · {snap.delegationMode === 'off' ? 'Off' : snap.delegationMode === 'eager' ? 'Eager' : 'Auto'}</button>
              <PickerLayer>{snap.delegationMenuOpen && <DelegationMenu snap={snap} onClose={() => store.closeDelegationMenu()} />}</PickerLayer>
            </div>
          </>}
          <button type="button" className={`cchip composer__text composer__aside${snap.sideQuestionStreaming ? ' is-on' : ''}`} disabled={snap.connection !== 'online'} title="Ask an ephemeral side question without interrupting or polluting this chat (⌘; or /btw)" onClick={() => open('btw')}>{!vibes && <Icon name="chat" size={14} />}Ask aside</button>
          <span className="composer__flex" />
          {!hasExternalAcpSession && snap.providerRelay && <RelayBadge relay={snap.providerRelay} />}
          <AcpRuntimePicker snap={snap} compact={vscode} />
          {externalAcp ? <><AcpModelPicker snap={snap} compact={vscode} /><AcpThinkingPicker snap={snap} compact={vscode} /><AcpModePicker snap={snap} compact={vscode} /><AcpExtraConfigPickers snap={snap} compact={vscode} /></> : <>
            <div className="chipanchor composer__model">
              <button type="button" data-artemis-guide="model" className={`cchip composer__text${snap.model ? '' : ' is-custom'}`} title="Choose model" onClick={() => store.toggleModelMenu()}>{snap.model ? bareModelName(snap.model) : 'Choose model'}</button>
              <PickerLayer>{snap.modelMenuOpen && <ModelMenu snap={snap} onClose={() => store.closeModelMenu()} />}{snap.pickerOpen && <ModelPicker snap={snap} onClose={() => store.closePicker()} />}{snap.reasoningPickerOpen && <ReasoningPicker snap={snap} onClose={() => store.closeReasoningPicker()} />}</PickerLayer>
            </div>
            {snap.reasoningLevels.length > 0 && <button className="cchip composer__text composer__effort" title="Reasoning effort (click to change)" onClick={() => store.toggleReasoningPicker()}>{capitalizeWord(snap.reasoningEffort || 'default')}</button>}
            <ModelSplitChip snap={snap} onOpen={() => open('usage')} />
          </>}
          <ContextRing snap={snap} onOpen={() => open('usage')} />
        </div>
      )}
    </div>
  )
}

const capitalizeWord = (w: string): string => w ? w[0]!.toUpperCase() + w.slice(1) : w
const PERMISSION_LABELS: Readonly<Record<string, string>> = { 'accept-all': 'Accept all', auto: 'Auto', manual: 'Ask', plan: 'Plan only' }
const permissionLabel = (mode: string): string => !mode ? 'Permissions' : PERMISSION_LABELS[mode] ?? capitalizeWord(mode.replace(/[-_]/g, ' '))

function ContextRing({ snap, onOpen }: { snap: Snapshot; onOpen: () => void }): ReactElement {
  const used = snap.contextTokens ?? 0, max = snap.contextMax ?? 0, share = max > 0 ? Math.min(1, used / max) : 0, r = 7, circ = 2 * Math.PI * r
  const label = max > 0 ? `Context ${Math.round(share * 100)}% · ${used.toLocaleString()} of ${max.toLocaleString()} tokens (open usage)` : 'Context usage (open usage)'
  return <button className={`cchip composer__icon composer__ring${share >= 0.8 ? ' is-high' : ''}`} title={label} aria-label={label} onClick={onOpen}><svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r={r} className="composer__ring-track" /><circle cx="9" cy="9" r={r} className="composer__ring-fill" strokeDasharray={`${circ * share} ${circ}`} transform="rotate(-90 9 9)" /></svg></button>
}

interface RepoSummary { readonly branch: string | null; readonly lines: { readonly added: number; readonly removed: number } | null; readonly files: number }

function RepoBar({ snap }: { snap: Snapshot }): ReactElement | null {
  const open = useDesktopNavigation(), vibes = useVibesStyle()
  const [repo, setRepo] = useState<RepoSummary | null>(null), [hidden, setHidden] = useState(() => hiddenRepoBars.has(snap.cwd))
  const [creatingWorktree, setCreatingWorktree] = useState(false), [worktreeName, setWorktreeName] = useState('')
  const reqRef = useRef(0)
  useEffect(() => { reqRef.current += 1; setHidden(hiddenRepoBars.has(snap.cwd)); setRepo(null); setCreatingWorktree(false) }, [snap.cwd])
  const refresh = useCallback(async () => {
    if (!snap.cwd || snap.connection !== 'online') return
    const req = ++reqRef.current
    try {
      const res = await desktopCall(window.xerxes, snap.sessionKey, 'git.status', {})
      if (req !== reqRef.current) return
      const st = res.repository as ScmStatus | null | undefined
      if (st !== undefined) store.syncBranch(st?.branch ?? '')
      setRepo(st ? { branch: st.branch, lines: st.lines ?? null, files: st.counts.staged + st.counts.unstaged + st.counts.untracked + st.counts.conflicts } : null)
    } catch { if (req === reqRef.current) setRepo(null) }
  }, [snap.cwd, snap.sessionKey, snap.connection])
  useEffect(() => { if (!snap.turnActive) void refresh() }, [refresh, snap.turnActive, snap.changes.length, snap.branch])
  useEffect(() => { const onFocus = () => { void refresh() }; window.addEventListener('focus', onFocus); return () => window.removeEventListener('focus', onFocus) }, [refresh])
  if (hidden || !snap.cwd) return null
  const changed = repo !== null && repo.files > 0, branchName = snap.branch || repo?.branch, folder = homeLabel(snap)
  const lines = repo?.lines && repo.lines.added + repo.lines.removed > 0 ? repo.lines : null
  const submitWorktree = () => { const t = worktreeName.trim(); setCreatingWorktree(false); setWorktreeName(''); if (t) void store.createWorktree(t) }
  return <div className={`repobar${vibes ? ' t3-context-strip' : ''}`} data-context-strip={vibes ? 'true' : undefined}>
    <WorkspaceTrigger snap={snap} newThread={isBlankTask(snap)} className="repobar__where">{vibes && <ProjectMonogram name={folder} seed={snap.cwd} size={14} />}<span className="repobar__folder">{folder}</span></WorkspaceTrigger>
    {branchName && <BranchPicker snap={snap} branch={branchName} className="repobar__branch branch-trigger"><Icon name="branch" size={11} /><span>{branchName}</span><Icon name="caretDown" size={10} /></BranchPicker>}
    {vibes && <div className="t3-wt-anchor">
      <button type="button" className="t3-strip-btn" title="Create a new isolated git worktree" onClick={() => setCreatingWorktree(v => !v)}><T3Icon name="worktree" size={12} /><span>New worktree</span></button>
      {creatingWorktree && <div className="t3-wt-pop" role="dialog" aria-label="New worktree">
        <input type="text" autoFocus spellCheck={false} placeholder="branch / worktree name…" aria-label="Worktree branch name" value={worktreeName} onChange={e => setWorktreeName(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); submitWorktree() } else if (e.key === 'Escape') { e.preventDefault(); setCreatingWorktree(false); setWorktreeName('') } }} />
        <button type="button" className="t3-wt-pop__go" disabled={!worktreeName.trim()} onClick={submitWorktree}>Create</button>
      </div>}
    </div>}
    <span className="composer__flex" />
    {changed && <button type="button" className="repobar__diff" title={`${repo.files} changed file${repo.files === 1 ? '' : 's'} (open Git)`} onClick={() => open('review')}>{lines ? <><span className="repobar__added">+{lines.added}</span><span className="repobar__removed">−{lines.removed}</span></> : <span>{repo.files} file{repo.files === 1 ? '' : 's'}</span>}</button>}
    {repo && <button type="button" className="repobar__action" onClick={() => open('review')}>{changed ? 'Review' : 'Git'}</button>}
    {repo && <button type="button" className="repobar__action repobar__pr" disabled={snap.connection !== 'online' || snap.turnActive || snap.submissionPending} title={snap.turnActive ? 'Available when the current turn finishes' : isAntigravityAcpSession(snap) ? 'Pre-fill a pull request prompt in the composer' : 'Ask the agent to commit, push and open a pull request with gh'} onClick={() => { if (isAntigravityAcpSession(snap)) { prefillComposerPrompt(ANTIGRAVITY_PULL_REQUEST_PROMPT); return }; void store.submit(pullRequestPrompt(repo.branch ?? snap.branch ?? null), 'Create a pull request') }}>{vibes && <T3Icon name="gitPr" size={11} />}Create PR</button>}
    {!vibes && <button type="button" className="repobar__close" aria-label="Hide repository line" title="Hide until restart" onClick={() => { hiddenRepoBars.add(snap.cwd); setHidden(true) }}><Icon name="close" size={14} /></button>}
  </div>
}

const hiddenRepoBars = new Set<string>()
interface ChangedTreeFile { readonly file: Snapshot['changes'][number]; readonly name: string; readonly relPath: string }
interface ChangedTreeDir { readonly key: string; readonly name: string; readonly dirs: readonly ChangedTreeDir[]; readonly files: readonly ChangedTreeFile[]; readonly adds: number; readonly dels: number }
interface MutableChangedDir { readonly key: string; readonly name: string; readonly dirs: Map<string, MutableChangedDir>; readonly files: ChangedTreeFile[] }

export function relativizeChangedPath(rawPath: string, cwd?: string): string {
  let norm = rawPath.replaceAll('\\', '/').replace(/\/{2,}/g, '/').replace(/^\.\//, '')
  if (cwd) {
    const nc = cwd.replaceAll('\\', '/').replace(/\/{2,}/g, '/').replace(/\/+$/, '')
    if (nc) {
      if (norm === nc) { const i = norm.lastIndexOf('/'); return i >= 0 ? norm.slice(i + 1) : norm }
      if (norm.startsWith(`${nc}/`)) norm = norm.slice(nc.length + 1)
    }
  }
  const bm = /(?:^|\/)\.gemini\/antigravity\/brain\/[^/]+\/(.+)$/.exec(norm)
  return bm?.[1] ? `artifacts/${bm[1]}` : (norm.replace(/^\/+/, '').replace(/\/+$/, '') || rawPath)
}

const byNameCi = (a: { name: string }, b: { name: string }) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' })

function finalizeChangedDir(node: MutableChangedDir, depth: number): ChangedTreeDir {
  const dirs = [...node.dirs.values()].map(c => finalizeChangedDir(c, depth + 1)).sort(byNameCi)
  const files = [...node.files].sort(byNameCi)
  if (depth >= 1 && !files.length && dirs.length === 1) { const s = dirs[0]!; return { key: s.key, name: `${node.name}/${s.name}`, dirs: s.dirs, files: s.files, adds: s.adds, dels: s.dels } }
  return { key: node.key, name: node.name, dirs, files, adds: dirs.reduce((s, c) => s + c.adds, 0) + files.reduce((s, e) => s + e.file.adds, 0), dels: dirs.reduce((s, c) => s + c.dels, 0) + files.reduce((s, e) => s + e.file.dels, 0) }
}

function buildChangedFileTree(files: readonly Snapshot['changes'][number][], cwd?: string): { readonly dirs: readonly ChangedTreeDir[]; readonly files: readonly ChangedTreeFile[]; readonly allDirKeys: readonly string[] } {
  const root: MutableChangedDir = { key: '', name: '', dirs: new Map(), files: [] }
  for (const file of files) {
    const relPath = relativizeChangedPath(file.path, cwd), segs = relPath.split('/').filter(Boolean)
    if (segs.length <= 1) { root.files.push({ file, name: segs[0] ?? relPath, relPath }); continue }
    let cur = root, prefix = ''
    for (let i = 0; i < segs.length - 1; i += 1) {
      const seg = segs[i]!; prefix = prefix ? `${prefix}/${seg}` : seg
      let child = cur.dirs.get(seg); if (!child) { child = { key: prefix, name: seg, dirs: new Map(), files: [] }; cur.dirs.set(seg, child) }
      cur = child
    }
    cur.files.push({ file, name: segs[segs.length - 1]!, relPath })
  }
  const dirs = [...root.dirs.values()].map(c => finalizeChangedDir(c, 0)).sort(byNameCi), rootFiles = [...root.files].sort(byNameCi), allDirKeys: string[] = []
  const collect = (list: readonly ChangedTreeDir[]) => { for (const d of list) { allDirKeys.push(d.key); collect(d.dirs) } }
  collect(dirs)
  return { dirs, files: rootFiles, allDirKeys }
}

function ChangedFileIcon({ name }: { readonly name: string }): ReactElement {
  const dot = name.lastIndexOf('.'), ext = dot >= 0 ? name.slice(dot + 1).toLowerCase() : ''
  const icon = ext === 'sh' || ext === 'zsh' || ext === 'bash' ? 'terminal' : ext === 'md' || ext === 'mdx' || ext === 'txt' ? 'fileText' : 'codeEditor'
  return <span className="t3-file-ico" aria-hidden="true"><T3Icon name={icon} size={14} /></span>
}

export function FilesChangedCard({ group, changes, cwd }: { group: readonly Snapshot['blocks'][number][]; changes: Snapshot['changes']; cwd?: string }): ReactElement | null {
  const vibes = useVibesStyle(), open = useDesktopNavigation()
  const [expandedDirs, setExpandedDirs] = useState<ReadonlySet<string>>(() => new Set())
  const checkpoint = group.find(b => b.kind === 'checkpoint')
  if (!checkpoint || checkpoint.kind !== 'checkpoint') return null
  const files = changes.filter(f => f.turn === checkpoint.turn || (f.turns?.includes(checkpoint.turn) ?? false))
  if (!files.length) return null
  const adds = files.reduce((s, f) => s + f.adds, 0), dels = files.reduce((s, f) => s + f.dels, 0)
  if (vibes) {
    const tree = buildChangedFileTree(files, cwd), allOpen = tree.allDirKeys.length > 0 && tree.allDirKeys.every(k => expandedDirs.has(k))
    const fmt = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(1).replace(/\.0$/, '')}k` : String(n))
    const toggleDir = (k: string) => setExpandedDirs(c => { const n = new Set(c); if (!n.delete(k)) n.add(k); return n })
    const renderFileRow = (e: ChangedTreeFile, depth: number): ReactElement => (
      <button key={e.file.path} type="button" className="t3-changed-file__row" style={{ paddingLeft: `${8 + depth * 18 + (depth > 0 ? 18 : 0)}px` }} title={`${e.relPath} (open diff)`} onClick={() => isVscodeHost() ? store.openChange(e.file.path) : open('review', e.file.path)}>
        <ChangedFileIcon name={e.name} /><span className="t3-changed-file__name">{e.name}</span>{e.file.isNew && <span className="fileschanged__new">new</span>}
        <span className="t3-changed-file__stats"><span className="fileschanged__add">+{fmt(e.file.adds)}</span><span className="fileschanged__del">-{fmt(e.file.dels)}</span></span>
      </button>
    )
    const renderDirNode = (d: ChangedTreeDir, depth: number): ReactElement => {
      const isOpen = expandedDirs.has(d.key)
      return <div key={d.key} className="t3-changed-dir">
        <button type="button" className="t3-changed-dir__row" style={{ paddingLeft: `${8 + depth * 18}px` }} aria-expanded={isOpen} onClick={() => toggleDir(d.key)}>
          <T3Icon name={isOpen ? 'chevronDown' : 'chevronRight'} size={12} className="t3-changed-dir__chev" /><T3Icon name="folder" size={14} className="t3-changed-dir__ico" />
          <span className="t3-changed-dir__name">{d.name}</span>
          <span className="t3-changed-dir__stats"><span className="fileschanged__add">+{fmt(d.adds)}</span><span className="fileschanged__del">-{fmt(d.dels)}</span></span>
        </button>
        {isOpen && <div className="t3-changed-tree">{d.dirs.map(c => renderDirNode(c, depth + 1))}{d.files.map(f => renderFileRow(f, depth + 1))}</div>}
      </div>
    }
    return (
      <section className="fileschanged t3-changed-card" aria-label={`Files changed in turn ${checkpoint.turn}`}>
        <header className="t3-changed-card__head">
          <span className="t3-changed-card__title">{files.length} changed {files.length === 1 ? 'file' : 'files'}</span>
          <span className="t3-changed-card__stats"><span className="fileschanged__add">+{fmt(adds)}</span><span className="fileschanged__del">-{fmt(dels)}</span></span>
          <span className="composer__flex" />
          {tree.allDirKeys.length > 0 && <button type="button" className="t3-changed-card__btn t3-changed-card__btn--ico" aria-label={allOpen ? 'Collapse all folders' : 'Expand all folders'} title={allOpen ? 'Collapse all folders' : 'Expand all folders'} onClick={() => setExpandedDirs(allOpen ? new Set() : new Set(tree.allDirKeys))}><T3Icon name="chevronsUpDown" size={13} /></button>}
          <button type="button" className="t3-changed-card__btn t3-changed-card__open" onClick={() => open('review')}><T3Icon name="fileDiff" size={13} /><span>Open diff</span></button>
        </header>
        <div className="t3-changed-card__body">{tree.dirs.map(d => renderDirNode(d, 0))}{tree.files.map(f => renderFileRow(f, 0))}</div>
      </section>
    )
  }
  return <section className="fileschanged" aria-label={`Files changed in turn ${checkpoint.turn}`}>
    <header className="fileschanged__head"><span>Files changed</span><span className="fileschanged__count">{files.length}</span><span className="fileschanged__add">+{adds}</span><span className="fileschanged__del">−{dels}</span></header>
    <ul className="fileschanged__list">{files.map(f => <li key={f.path}><button type="button" className="fileschanged__row" title={`${f.path} (open diff)`} onClick={() => store.openChange(f.path)}><Icon name="file" size={13} /><span className="fileschanged__path">{relativizeChangedPath(f.path, cwd)}</span>{f.isNew && <span className="fileschanged__new">new</span>}<span className="fileschanged__add">+{f.adds}</span><span className="fileschanged__del">−{f.dels}</span></button></li>)}</ul>
  </section>
}

// ── Right rail ──────────────────────────────────────────────────────────

const todosOf = (snap: Snapshot) => snap.todos ?? snap.plan?.items.map((item, i) => ({ id: String(i), content: item.text, status: item.done ? 'completed' : 'pending' })) ?? []

export function ComposerTaskSummary({ snap }: { snap: Snapshot }): ReactElement | null {
  const open = useDesktopNavigation(), goal = parseGoal(snap.goal), activityVisible = useContext(ActivityVisible)
  const visibleGoal = goal && ['active', 'paused', 'blocked'].includes(goal.phase) ? goal : null
  const todos = todosOf(snap), current = todos.find(i => i.status === 'in_progress'), next = current ?? todos.find(i => i.status === 'pending'), viewingPlan = snap.tab === 'plan'
  const [expandedPref, setExpandedPref] = useState<boolean | null>(null)
  useEffect(() => { setExpandedPref(null) }, [snap.sessionKey])
  if (!viewingPlan && !visibleGoal && !todos.length) return null
  const done = todos.filter(i => i.status === 'completed').length, remaining = Math.max(0, todos.length - done)
  const stepsExpanded = !viewingPlan && todos.length > 0 && (expandedPref ?? (!snap.question && !snap.approval && remaining > 0 && todos.length <= 3))
  const statusSummary = remaining > 0 ? `${remaining} left · ${done}/${todos.length}` : `${done}/${todos.length}`
  return <section className="composer-task-summary" aria-label="Current task">
    {visibleGoal && <button onClick={() => open('activity')} title={visibleGoal.objective}><span className="composer-task-summary__label">Goal</span><span className="composer-task-summary__text">{activityVisible ? 'View goal details' : visibleGoal.objective}</span><span className="composer-task-summary__status">{visibleGoal.phase}</span></button>}
    {viewingPlan && <button onClick={() => store.setTab('activity')} title="Return to the latest messages"><Icon name="chat" size={13} /><span className="composer-task-summary__text">Back to conversation</span></button>}
    {!viewingPlan && todos.length > 0 && (
      <div className="composer-task-summary__todos">
        <div className="composer-task-summary__row">
          <button type="button" className="composer-task-summary__main" onClick={() => store.setTab('plan')} title={next?.content ?? 'View completed tasks'}>
            <span className="composer-task-summary__label">{current && <AgentOrb size={12} state={snap.turnActive ? orbStateOf(snap) : 'breathing'} live={snap.turnActive} />}{current ? 'Doing' : next ? 'Next' : 'To-dos'}</span>
            <span className="composer-task-summary__text">{next?.content ?? 'All tasks completed'}</span>
            <span className="composer-task-summary__status">{statusSummary}</span>
          </button>
          <button type="button" className={`composer-task-summary__toggle${stepsExpanded ? ' is-open' : ''}`} aria-expanded={stepsExpanded} aria-label={stepsExpanded ? 'Hide steps' : 'Show steps'} title={stepsExpanded ? 'Hide steps' : 'Show steps'} onClick={() => setExpandedPref(!stepsExpanded)}><T3Icon name="chevronRight" size={12} /></button>
        </div>
        {stepsExpanded && <ol className="composer-task-summary__steps" aria-label="Steps">
          {todos.map((item, i) => <li key={`${item.id}:${i}`} data-state={item.status}><span className="composer-task-summary__mark" aria-hidden="true">{item.status === 'completed' ? <T3Icon name="check" size={11} /> : item.status === 'in_progress' ? <AgentOrb size={16} state={snap.turnActive ? orbStateOf(snap) : 'breathing'} live={snap.turnActive} /> : null}</span><span className="composer-task-summary__step-text">{item.content}</span><span className="sr-only">{item.status === 'completed' ? 'completed' : item.status === 'in_progress' ? 'in progress' : 'pending'}</span></li>)}
        </ol>}
      </div>
    )}
  </section>
}

function RailTodos({ snap }: { snap: Snapshot }): ReactElement | null {
  const todos = todosOf(snap); if (!todos.length) return null
  const done = todos.filter(i => i.status === 'completed').length
  return <section className="railcard railcard--todos" aria-label="To-dos">
    <header className="railcard__head"><span className="railcard__title">To-dos</span><span className="railcard__meta">{done}/{todos.length}</span></header>
    <ol className="railtodos">{todos.map((item, i) => <li key={`${item.id}:${i}`} data-state={item.status}><span className="railtodos__mark" aria-hidden="true">{item.status === 'completed' ? <T3Icon name="check" size={12} /> : item.status === 'in_progress' ? <AgentOrb size={20} state={snap.turnActive ? orbStateOf(snap) : 'breathing'} live={snap.turnActive} /> : null}</span><span className="railtodos__text">{item.content}</span><span className="sr-only">{item.status === 'completed' ? 'completed' : item.status === 'in_progress' ? 'in progress' : 'pending'}</span></li>)}</ol>
    {snap.plan && <button className="railtodos__plan" onClick={() => store.setTab('plan')}>Open the plan</button>}
  </section>
}

function GoalObjective({ text }: { text: string }): ReactElement {
  const [expanded, setExpanded] = useState(false)
  return <><p className={`goal-objective${expanded ? ' is-expanded' : ''}`}>{text}</p>{text.length > 180 && <button className="goal-expand" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>{expanded ? 'Show less' : 'Show full goal'}</button>}</>
}

export function ActivityDetails({ snap, selectedAgent = '' }: { snap: Snapshot; selectedAgent?: string }): ReactElement | null {
  const navigate = useDesktopNavigation(), fleet = activityFleetRows(snap.fleet, snap.blocks), goal = parseGoal(snap.goal)
  const openAgent = selectedAgent ? fleet.find(r => r.id === selectedAgent || r.agentDetails?.requestKey === selectedAgent) : undefined
  const externalBinding = isExternalAcpBinding(snap.acpBinding) ? snap.acpBinding : null
  const displayExternal = externalBinding ?? (snap.savedAcpBinding && snap.savedAcpBinding.transport !== 'native' ? snap.savedAcpBinding : null)
  const railSnap = displayExternal ? { ...snap, model: activeAcpModelLabel(displayExternal) } : snap
  const acpCatalog = externalBinding ? resolveExternalAcpCatalog(externalBinding) : null, acpCaps = externalBinding?.capabilities
  const capabilityBadges = acpCaps ? [acpCaps.prompt.image && 'Images', acpCaps.prompt.embedded_context && 'Context', acpCaps.prompt.audio && 'Audio', acpCaps.session.resume && 'Resume', acpCaps.session.load && 'Load', (acpCaps.mcp.http || acpCaps.mcp.sse) && 'MCP'].filter((l): l is string => Boolean(l)) : []
  return (
    <aside className="activity-details">
      {openAgent && <AgentDetailsCard key={openAgent.id} row={openAgent} rows={fleet} sessionKey={snap.sessionKey} />}
      <RailStatus snap={railSnap} />
      {snap.factory?.run && <RailJob run={snap.factory.run} />}
      <RailTodos snap={snap} />
      {goal ? (
        <section className="railcard railcard--goal" aria-label="Goal">
          <header className="railcard__head"><span className="railcard__title">Goal</span><span className="railcard__meta" data-phase={goal.phase}>{goal.phase}{goal.activation === 'armed' ? ' · armed' : ''}</span></header>
          <div className="goalcard">
            <GoalObjective text={goal.objective} /><GoalInspectorDisclosure snap={snap} />
            {goal.rounds ? <div className="goalcard__rounds">Rounds: {goal.rounds}</div> : null}
            <div className="goalcard__btns">
              {goal.phase === 'active' && <button className="chipbtn" onClick={() => void store.submit('/goal pause')}>pause</button>}
              {(goal.phase === 'paused' || goal.phase === 'blocked') && <button className="chipbtn" onClick={() => void store.submit('/goal resume')}>resume</button>}
              <button className="chipbtn" onClick={() => void store.submit('/goal clear')}>clear</button>
            </div>
          </div>
        </section>
      ) : null}
      {snap.swarm?.active ? (() => {
        const sc = swarmMemberCounts(snap.swarm.members)
        return <section className="railcard railcard--swarm" aria-label="Immortals"><header className="railcard__head"><span className="railcard__title">{snap.swarm.title || 'Immortals'}</span><span className="railcard__meta" data-tone={sc.working > 0 ? 'working' : undefined}>{sc.working} working · {sc.waiting} waiting</span></header><div className="railswarm"><button type="button" className="chipbtn" onClick={() => navigate('swarm')}>Open Immortals Board</button></div></section>
      })() : null}
      <RailFiles files={snap.changes} onOpen={p => store.openChange(p)} />
      {externalBinding && (
        <section className="railcard railcard--environment" aria-label="Environment" data-provider={externalBinding.provider}>
          <header className="railcard__head"><span className="railcard__title">Environment</span><span className="railcard__meta">{transportBadgeLabel(externalBinding.transport)}{externalBinding.agent_version ? ` · ${externalBinding.agent_version.startsWith('v') ? externalBinding.agent_version : `v${externalBinding.agent_version}`}` : ''}</span></header>
          <div className="rail-env">
            <div className="rail-env__row"><RuntimeBrandIcon provider={externalBinding.provider} size={14} /><span className="rail-env__label">{externalBinding.name}</span>{externalBinding.external_session_id && <span className="rail-env__meta" title={externalBinding.external_session_id}>{externalBinding.external_session_id.slice(0, 8)}</span>}</div>
            <button type="button" className="rail-env__row rail-env__row--btn" title={`Inspect ${externalBinding.name} skills, commands and capabilities`} onClick={() => navigate('extensions')}>
              <T3Icon name="wrench" size={14} />
              <span className="rail-env__label">{acpCatalog && (acpCatalog.skills.length > 0 || acpCatalog.commands.length > 0) ? `${acpCatalog.skills.length} ${acpCatalog.skills.length === 1 ? 'skill' : 'skills'} · ${acpCatalog.commands.length} ${acpCatalog.commands.length === 1 ? 'command' : 'commands'}` : 'Runtime features'}</span>
              <span className="rail-env__meta">Customize</span>
            </button>
            {capabilityBadges.length > 0 && <div className="rail-env__caps" aria-label="Runtime capabilities">{capabilityBadges.map(b => <span key={b} className="rail-env__cap">{b}</span>)}</div>}
          </div>
        </section>
      )}
      <RailWorkflows rows={fleet} onInspect={id => navigate('activity', id)} />
      <RailAgents rows={fleet.filter(r => !r.agentDetails?.group)} onInspect={id => navigate('activity', id)} />
    </aside>
  )
}

// ── Global keys ─────────────────────────────────────────────────────────

export const isImmortalsShortcutEvent = (e: Pick<KeyboardEvent, 'altKey' | 'metaKey' | 'ctrlKey' | 'shiftKey' | 'code'>): boolean =>
  e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey && e.code === 'KeyS'

function GlobalKeys({ snap, closeSurface, toggleSwarm, toggleTerminalDrawer, toggleRightPanel, undoInbox }: {
  snap: Snapshot; closeSurface: (() => void) | null; toggleSwarm?: () => void; toggleTerminalDrawer?: () => void; toggleRightPanel?: () => void; undoInbox?: (() => void) | null
}): ReactElement | null {
  const toggleSwarmRef = useRef(toggleSwarm); toggleSwarmRef.current = toggleSwarm
  const t3KeysRef = useRef({ toggleTerminalDrawer, toggleRightPanel, undoInbox }); t3KeysRef.current = { toggleTerminalDrawer, toggleRightPanel, undoInbox }
  useEffect(() => window.xerxes.onMenuCommand?.(cmd => {
    if (cmd === 'settings') { if (store.getSnapshot().settingsOpen) store.closeSettings(); else store.openSettings() }
    else if (cmd === 'new-task') store.newChat()
    else if (cmd === 'new-task-wizard') store.openTaskModal()
    else if (cmd === 'export') void store.exportSessionTranscript(store.getSnapshot().sessionKey)
    else if (cmd === 'find') window.dispatchEvent(new CustomEvent('xerxes:find'))
    else if (cmd === 'search') store.openSessionSearch()
    else if (cmd === 'palette') store.togglePalette()
    else if (cmd === 'shortcuts') window.dispatchEvent(new CustomEvent('xerxes:shortcuts'))
  }), [])
  useEffect(() => {
    const onKey = (event: KeyboardEvent): void => {
      if (event.defaultPrevented || document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]')) return
      if (isImmortalsShortcutEvent(event)) { event.preventDefault(); if (toggleSwarmRef.current) toggleSwarmRef.current(); else store.openSwarmBoard(); return }
      const meta = event.metaKey || event.ctrlKey, lower = event.key.toLowerCase()
      if (meta && event.key === ',') { event.preventDefault(); if (store.getSnapshot().settingsOpen) store.closeSettings(); else store.openSettings(); return }
      if (meta && lower === 'k') { event.preventDefault(); store.togglePalette(); return }
      if (meta && !event.shiftKey && lower === 'n') { event.preventDefault(); if (event.altKey) store.openTaskModal(); else store.newChat(); return }
      if (meta && lower === 'f') { event.preventDefault(); if (event.shiftKey) store.openSessionSearch(); else window.dispatchEvent(new CustomEvent('xerxes:find')); return }
      if (meta && event.key === '/') { event.preventDefault(); window.dispatchEvent(new CustomEvent('xerxes:shortcuts')); return }
      if (meta && event.key === ';') { event.preventDefault(); store.toggleSideQuestion(); return }
      if (((meta && !event.shiftKey && !event.altKey && lower === 'j') || (event.ctrlKey && !event.metaKey && event.key === '`')) && t3KeysRef.current.toggleTerminalDrawer) { event.preventDefault(); t3KeysRef.current.toggleTerminalDrawer(); return }
      if (meta && !event.shiftKey && !event.altKey && event.key === '\\' && t3KeysRef.current.toggleRightPanel) { event.preventDefault(); t3KeysRef.current.toggleRightPanel(); return }
      if (meta && !event.shiftKey && !event.altKey && lower === 'z' && t3KeysRef.current.undoInbox) {
        const t = event.target as HTMLElement | null
        if (!(t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable))) { event.preventDefault(); t3KeysRef.current.undoInbox(); return }
      }
      if (event.key === 'Escape') {
        const escClose: Array<[unknown, () => void]> = [
          [snap.paletteOpen, () => store.closePalette()], [snap.searchOpen, () => store.closeSessionSearch()],
          [snap.taskModalOpen, () => store.closeTaskModal()], [snap.settingsOpen, () => store.closeSettings()],
          [snap.pickerOpen, () => store.closePicker()], [snap.reasoningPickerOpen, () => store.closeReasoningPicker()],
          [snap.delegationMenuOpen, () => store.closeDelegationMenu()], [snap.modelMenuOpen, () => store.closeModelMenu()],
          [snap.contextMenuOpen, () => store.closeContextMenu()], [snap.wsMenuOpen, () => store.closeWorkspaceMenu()],
          [snap.sessionMenu, () => store.closeSessionMenu()], [closeSurface, () => closeSurface!()],
          [snap.tab === 'activity' && store.getSnapshot().factoryBoard?.open, () => store.showFactoryBoard(store.getSnapshot(), false)],
          [snap.tab !== 'activity', () => store.setTab('activity')], [snap.turnActive, () => store.escapeStop()],
        ]
        for (const [cond, fn] of escClose) if (cond) { event.preventDefault(); fn(); return }
        return
      }
      if (!snap.approval || event.repeat || event.isComposing || event.metaKey || event.ctrlKey || event.altKey) return
      const active = document.activeElement
      if (!(active instanceof HTMLElement) || !active.closest('.approval, .vq--approval')) return
      if (snap.approval.options?.length) {
        if (/^[1-9]$/.test(event.key)) { const picked = snap.approval.options[Number(event.key) - 1]; if (picked) { event.preventDefault(); store.approveWithOption(snap.approval.id, picked.optionId, approvalOptionDecision(picked.kind)) } }
        return
      }
      const action = approvalKeyAction(event.key, snap.approval.allowPermanent)
      if (action) { event.preventDefault(); store.approve(snap.approval.id, action) }
    }
    window.addEventListener('keydown', onKey); return () => window.removeEventListener('keydown', onKey)
  }, [snap.approval, snap.paletteOpen, snap.searchOpen, snap.taskModalOpen, snap.settingsOpen, snap.pickerOpen, snap.reasoningPickerOpen, snap.modelMenuOpen, snap.delegationMenuOpen, snap.contextMenuOpen, snap.wsMenuOpen, snap.sessionMenu, snap.tab, snap.turnActive, closeSurface])
  return null
}
