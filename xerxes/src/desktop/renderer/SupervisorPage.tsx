// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactElement } from 'react'
import { AUTOPILOT_COMPOSER_HINT, autopilotStatus, autopilotStatusLabel, autopilotSummary, pendingBadgeLabel } from '../../client/autopilot.js'
import type { ConnectionStatus } from '../../client/bridge.js'
import { HubConnection } from '../../client/hubConnection.js'
import { createHubController, type AutopilotInput, type HubController, type SupervisorConfigInput, type SupervisorOptionsInput, type WatchInput } from '../../client/hubController.js'
import { activeAutopilotRows, autopilotPendingCount, autopilotThreadAvailable, createHubStore, isHubOwner, orderTasks, type HubState, type HubStore, type SupervisorConfigState } from '../../client/hubStore.js'
import { SuperagentControlPanel } from '../../client/SuperagentControlPanel.js'
import { AutonomousComputerControlSetting, ScreenControlSetting } from './ScreenControlSetting.js'
import type { SuperagentControlClient } from '../../client/superagentControl.js'
import { createSupervisorSlackClient, type SupervisorSlackClient } from '../../client/supervisorSlack.js'
import type { NeedItem, NeedsView } from '../../client/needs.js'
import { estimatedTurnStart, liveSteps, stepPhrase } from '../../client/supervisorSteps.js'
import { watchChipText } from '../../client/watch.js'
import { ATTACHMENT_ONLY_TEXT } from '../../client/hubParsers.js'
import { LOCAL_ONLY } from '../superagentDrop.js'
import { ActionConfirmationCard } from './ActionConfirmationCard.js'
import { ActionDialog } from './ActionDialog.js'
import { AgentOrb } from './AgentOrb.js'
import { AutopilotPanel, AutopilotToggle } from './AutopilotPanel.js'
import { AutopilotThreadView } from './AutopilotThreadView.js'
import { XerxesLogoMark } from './BrandMark.js'
import { ComposerAttachment, ComposerSend } from './ComposerSend.js'
import { useDesktopNavigation, useVibesStyle } from './DesktopPanels.js'
import { Dictation, voiceHint, type DictationControl, type VoicePhase } from './Dictation.js'
import { RefineDraft } from './RefineDraft.js'
import { isVscodeHost } from './host.js'
import { HUB_CHANGED_EVENT, cockpitCall, cockpitEnsureSession, createCockpitSockets, windowCockpitApi, type CockpitApi } from './hubClient.js'
import { clearLegacyHubUrl, hubLabelFor } from './hubPrefs.js'
import { Icon } from './Icon.js'
import { createLocalSuperagentSession, type DesktopDotEntry, type DesktopInboxEntry, type DesktopJobEntry, type DesktopMemoryEntry, type DesktopScheduleEntry, type DesktopWatchEntry, type LocalDaemonBridge, type LocalSuperagentSnapshot } from './localSuperagentClient.js'
import { LiveVoiceButton, SHOW_VOICE_CHAT, useVoiceTarget, VoiceSurface } from './LiveVoice.js'
import { ModelChooser } from './ModelChooser.js'
import { useActiveClock } from './pageVisibility.js'
import { panelAttachments, panelDraft, usePanelAttachments, usePanelDraft } from './panelDrafts.js'
import { supervisorTurnLinks, TurnNavigator } from './TurnNavigator.js'
import { insertSpeech } from './promptSpeech.js'
import { store } from './store.js'
import { SuperagentHome, type NeedActions } from './SuperagentHome.js'
import { Lane } from './SuperagentLedger.js'
import { cronInEnglish } from './desktopRpc.js'
import { SuperagentAgentsPanel, SuperagentInboxPanel, SuperagentJobsPanel, SuperagentWatchesPanel } from './SuperagentPanels.js'
import { needsDecision } from './supervisorAction.js'
import { SupervisorControls, type ControlsTab, type ControlsTabEntry } from './SupervisorControls.js'
import { SupervisorSlack } from './SupervisorSlack.js'
import { SuperagentTodos, type SuperagentTodoList } from './SuperagentTodos.js'
import { LiveSteps, ThreadMessages } from './SupervisorThread.js'
import { T3Icon } from './T3Icons.js'
import { useTranscriptScroll } from './transcriptScroll.js'
import { WatchPanel, WatchStrip } from './WatchPanel.js'

export const CONNECT_HUB_TITLE = 'Connect a Hub'
export const SUPERVISOR_OLD_HUB = 'This Hub is too old to run Superagent. Update the Hub, then reopen this tab.'
const DEFAULT_COMPOSER_HINT = 'Private voice requests and background work need Auto to run without Confirm. Open Autopilot to choose a workspace.'
const SUGGESTIONS: readonly string[] = ['What needs me right now?', 'What is every task doing?', 'Did anything fail today?']
const DOT_SUGGESTIONS: readonly string[] = ['What did you find last time?', 'What do you remember about this task?', 'Check now and tell me what changed']
const ConversationMessages = memo(ThreadMessages)
type Pane = 'home' | 'chat' | 'agents' | 'inbox' | 'watches' | 'jobs'
/** The page unmounts when you visit a thread. Coming back returns to the view you left. */
let lastPane: Pane = 'home'

const connectionNote = (s: ConnectionStatus): string | undefined =>
  s.state === 'live' ? undefined : s.state === 'connecting' ? 'Connecting to the Hub…' : s.state === 'replaying' ? 'Catching up…'
    : s.state === 'reconnecting' ? 'Reconnecting. What you see may be outdated.' : s.state === 'revoked' ? s.reason : 'Disconnected from the Hub.'

type PillTone = 'on' | 'off' | 'warn'
const ControlPill = ({ name, value, tone, expanded, disabled = false, title, onClick }: {
  readonly name: string; readonly value: string; readonly tone: PillTone; readonly expanded: boolean; readonly disabled?: boolean; readonly title?: string; readonly onClick: () => void
}): ReactElement => (
  <button type="button" className="xpill" data-tone={tone} aria-haspopup="dialog" aria-expanded={expanded} disabled={disabled} title={title ?? `${name}: ${value}`} onClick={onClick}>
    <span className="xpill__dot" aria-hidden="true" /><span className="xpill__name">{name}</span><span className="xpill__value">{value}</span>
  </button>
)

export function modelChipText(config: SupervisorConfigState): string {
  const c = config.config, label = c === undefined ? undefined : c.effort === null ? c.model : `${c.model} · ${c.effort}`
  if (config.status === 'configured') return label ?? 'Model chosen'
  if (config.status === 'machine_offline') return label === undefined ? 'Machine offline' : `${label} · machine offline`
  if (config.status === 'unconfigured') return 'No model chosen'
  return config.status === 'invalid' || config.phase === 'error' ? 'Model unavailable' : 'Model…'
}

export function ConnectionPanel({ isLocal, live, label, note, onSwitchHost, onOpenSettings }: {
  readonly isLocal: boolean; readonly live: boolean; readonly label: string; readonly note: string | undefined; readonly onSwitchHost: (() => void) | undefined; readonly onOpenSettings: () => void
}): ReactElement {
  return (
    <section className="xconnect" aria-label="Connection">
      <p className="modal__sub">Choose where Superagent runs. Local works on this computer. A Hub also reaches your other machines and your phone.</p>
      <div className="xconnect__row">
        <span className={`supervisor__dot${live ? ' is-live' : ''}`} aria-hidden="true" />
        <span className="xconnect__name">{label}<small>{live ? 'Connected' : note ?? 'Not connected'}</small></span>
        {onSwitchHost && (
          <div className="xseg xmode" role="group" aria-label="Superagent host">
            <button type="button" aria-pressed={isLocal} onClick={isLocal ? undefined : onSwitchHost}>Local</button>
            <button type="button" aria-pressed={!isLocal} onClick={isLocal ? onSwitchHost : undefined}>Hub</button>
          </div>
        )}
      </div>
      <button type="button" className="btn" onClick={onOpenSettings}>Hub &amp; phone settings</button>
    </section>
  )
}

export function ConnectHub({ unavailable = false, onOpenSettings, onUseLocal }: { readonly unavailable?: boolean; readonly onOpenSettings: () => void; readonly onUseLocal?: () => void }): ReactElement {
  return (
    <section className="supervisor supervisor--connect" aria-labelledby="supervisor-connect-title">
      <span className="xempty__mark" aria-hidden="true"><XerxesLogoMark size={52} className="xempty__logo" decorative /></span>
      <h2 id="supervisor-connect-title">{unavailable ? 'Open Xerxes Desktop' : CONNECT_HUB_TITLE}</h2>
      {unavailable ? <p className="studio-muted">Open the desktop app and choose Superagent in the sidebar.</p> : <>
        <p className="studio-muted">Connect a Hub in Settings under Hub &amp; phone.{onUseLocal ? ' You can also continue with Local without a Hub.' : ''}</p>
        <div className="hubphone__row">
          <button type="button" className="btn btn--solid" onClick={onOpenSettings}>Open Hub &amp; phone settings</button>
          {onUseLocal && <button type="button" className="btn" onClick={onUseLocal}>Use Local Superagent</button>}
        </div>
      </>}
    </section>
  )
}

export function SignInFailed({ message, denied, onRetry, onSignInAgain, onOpenSettings, onUseLocal }: {
  readonly message: string; readonly denied: boolean; readonly onRetry: () => void; readonly onSignInAgain: () => void; readonly onOpenSettings: () => void; readonly onUseLocal?: () => void
}): ReactElement {
  return (
    <section className="supervisor supervisor--connect" aria-labelledby="supervisor-signin-title">
      <span className="xempty__mark" aria-hidden="true"><AgentOrb size={40} state="failed" live={false} /></span>
      <h2 id="supervisor-signin-title">Could not sign in to the Hub</h2>
      <p role="alert" className="action-card__error">{message}</p>
      <div className="hubphone__row">
        <button type="button" className="btn btn--solid" onClick={denied ? onSignInAgain : onRetry}>{denied ? 'Pair this desktop again' : 'Try again'}</button>
        <button type="button" className="btn" onClick={onOpenSettings}>Hub &amp; phone settings</button>
        {onUseLocal && <button type="button" className="btn" onClick={onUseLocal}>Use Local Superagent</button>}
      </div>
    </section>
  )
}

export type SuperagentViewTab = 'chat' | 'agents' | 'inbox' | 'watches' | 'jobs' | 'activity' | 'slack'
export interface SuperagentExtras {
  readonly panelErrors?: LocalSuperagentSnapshot['panelErrors']
  readonly dots: readonly DesktopDotEntry[]; readonly dotsLoading?: boolean; readonly activeDotId: string | null; readonly activeDot: DesktopDotEntry | null
  readonly onSelectDot: (dotId: string | null) => void; readonly onControlDot: (dotId: string, action: 'pause' | 'resume' | 'retire' | 'wake_now') => void; readonly onRefreshDots: () => void
  readonly inbox: readonly DesktopInboxEntry[]; readonly inboxLoading?: boolean; readonly inboxUnread: number
  readonly onMarkInboxRead: (target: string) => void; readonly onGenerateBriefing: () => void; readonly onRefreshInbox: () => void
  readonly watches: readonly DesktopWatchEntry[]; readonly watchesLoading?: boolean; readonly memory: readonly DesktopMemoryEntry[]; readonly schedules: readonly DesktopScheduleEntry[]
  readonly onControlWatch: (watchId: string, action: 'toggle' | 'remove' | 'check_now', enabled?: boolean) => void; readonly onRefreshWatches: () => void
  readonly onControlSchedule: (scheduleId: string, action: 'toggle' | 'remove', enabled?: boolean) => void
  readonly jobs: readonly DesktopJobEntry[]; readonly jobsLoading?: boolean; readonly onRefreshJobs: () => void
  readonly todos?: SuperagentTodoList
  /** What needs the owner, kept by the runtime and the same on every device. */
  readonly needs?: NeedsView; readonly onRefreshNeeds?: () => void
  readonly onChangeNeed?: NonNullable<NeedActions['onChangeNeed']>; readonly openTaskOf?: NonNullable<NeedActions['openTaskOf']>
}
export interface SupervisorViewProps {
  readonly voiceBridge?: LocalDaemonBridge
  readonly hubOrigin?: string
  readonly state: HubState; readonly superagent?: SuperagentExtras; readonly onSwitchHost?: () => void
  readonly controlClient?: SuperagentControlClient; readonly slack?: { readonly client: SupervisorSlackClient; readonly openOAuth: (url: string) => Promise<boolean> }
  readonly hubLabel: string; readonly now: number; readonly onSend: (text: string, attachments?: readonly string[]) => Promise<boolean>; readonly onCancel?: () => Promise<boolean>
  readonly onRespond: (confirmationId: string, decision: 'confirm' | 'cancel') => void; readonly onReopen: () => void; readonly onOpenSettings: () => void
  readonly chooserOpen: boolean; readonly onChooserChange: (open: boolean) => void; readonly onChooserShown: () => void
  readonly onOptions: (input: SupervisorOptionsInput) => void; readonly onSaveModel: (input: SupervisorConfigInput) => Promise<boolean>
  readonly autopilotOpen?: boolean; readonly onAutopilotChange?: (open: boolean) => void; readonly onSaveAutopilot?: (input: AutopilotInput) => Promise<boolean>; readonly onRetryAutopilot?: () => void
  readonly autopilotThreadOpen?: boolean; readonly onAutopilotThreadChange?: (open: boolean) => void; readonly onRespondAutopilot?: (confirmationId: string, decision: 'confirm' | 'cancel') => void
  readonly watchOpen?: boolean; readonly onWatchChange?: (open: boolean) => void; readonly onSaveWatch?: (input: WatchInput) => Promise<boolean>; readonly onRetryWatch?: () => void
}

function WorkingSteps({ steps, startedAt, after }: { steps: ReturnType<typeof liveSteps>; startedAt: number | null; after: string }): ReactElement {
  const now = useActiveClock(1_000)
  const [firstSeen] = useState(now)
  return <LiveSteps steps={steps} after={after} seconds={Math.max(0, Math.floor((now - (startedAt ?? firstSeen)) / 1_000))} />
}

export function SupervisorView(props: SupervisorViewProps): ReactElement {
  const { state, hubLabel, now, onSend, onRespond, onReopen, onOpenSettings } = props
  const { supervisor, supervisorConfig: config, autopilot, watch } = state
  const autopilotChip = autopilotSummary(activeAutopilotRows(state), state.autopilot.all)
  const autopilotAvailable = props.onAutopilotChange !== undefined && !autopilot.unsupported
  const quickRow = autopilot.all?.active ? autopilot.all : autopilot.rows.length === 1 ? autopilot.rows[0] : undefined
  const showAutopilot = autopilotAvailable && props.autopilotOpen === true && supervisor.phase !== 'unsupported'
  const threadAvailable = props.onAutopilotThreadChange !== undefined && autopilotThreadAvailable(state)
  const showThread = threadAvailable && props.autopilotThreadOpen === true && supervisor.phase !== 'unsupported'
  const threadPending = autopilotPendingCount(state)
  const watchAvailable = props.onWatchChange !== undefined && !watch.unsupported
  const showWatch = watchAvailable && props.watchOpen === true && supervisor.phase !== 'unsupported'
  const watchChip = watch.unsupported ? undefined : watchChipText(watch.rows)
  const watchTasks = useMemo(() => orderTasks(Object.values(state.tasks), state.workspaces), [state.tasks, state.workspaces])
  const live = state.connection.state === 'live', note = connectionNote(state.connection)

  const [proposed, setProposed] = useState<{ prompt: string; accept(): void } | null>(null)
  const scope = props.superagent ? ['local'] : ['hub', props.hubOrigin ?? hubLabel, state.selfUserId]
  const recipient = JSON.stringify([...scope, props.superagent?.activeDotId ?? null])
  const { text, write: setText, restore } = usePanelDraft(recipient)

  const [ownTab, setOwnTab] = useState<'safety' | 'connection' | null>(null), [slackOpen, setSlackOpen] = useState(false)
  const [pane, showPane] = useState<Pane>(() => lastPane), [openItem, setOpenItem] = useState<string | null>(null)
  const setPane = (next: Pane): void => { lastPane = next; showPane(next) }
  const extras = props.superagent, isLocal = extras !== undefined
  const slack = isHubOwner(state) && supervisor.phase !== 'unsupported' ? props.slack : undefined, showSlack = slackOpen && slack !== undefined
  useEffect(() => { if (slack === undefined) setSlackOpen(false) }, [slack])
  const voiceHere = useVoiceTarget() === 'supervisor' && extras !== undefined && !extras.activeDotId
  const showHome = extras !== undefined && !showThread && !showSlack && pane === 'home' && !extras.activeDotId && !voiceHere && supervisor.phase !== 'error' && supervisor.phase !== 'unsupported'
  const showExtrasPane = extras !== undefined && !showThread && !showSlack && pane !== 'home' && pane !== 'chat'
  const showChat = !showThread && !showSlack && !showExtrasPane && !showHome, activeDot = extras?.activeDot ?? null
  const voice = voiceHere && showChat
  useEffect(() => {
    if (!extras) return
    const show = () => {
      if (extras.activeDotId) extras.onSelectDot(null)
      setSlackOpen(false); if (showThread) props.onAutopilotThreadChange?.(false); setPane('chat')
    }
    window.addEventListener(SHOW_VOICE_CHAT, show)
    return () => window.removeEventListener(SHOW_VOICE_CHAT, show)
  }, [extras, showThread, props.onAutopilotThreadChange])

  const refreshPane = (next: Pane): void => {
    const all = next === 'home'
    if (all) extras?.onRefreshNeeds?.()
    if (all || next === 'agents') extras?.onRefreshDots()
    if (all || next === 'inbox') extras?.onRefreshInbox()
    if (all || next === 'watches') extras?.onRefreshWatches()
    if (all || next === 'jobs') extras?.onRefreshJobs()
  }
  const openPane = (next: Pane, item: string | null = null): void => {
    setSlackOpen(false); if (showThread) props.onAutopilotThreadChange?.(false)
    if (next === 'home' && extras?.activeDotId) extras.onSelectDot(null)
    setOpenItem(item); setPane(next); refreshPane(next)
  }

  const safetyAvailable = props.controlClient !== undefined && isHubOwner(state), unconfigured = config.status === 'unconfigured'
  const controlsTab: ControlsTab | undefined = ownTab === 'connection' ? 'connection' : ownTab === 'safety' && safetyAvailable ? 'safety' : showAutopilot ? 'autopilot' : showWatch ? 'watch'
    : props.chooserOpen && supervisor.phase !== 'unsupported' ? 'model' : undefined
  const controlTabs: ControlsTabEntry[] = [
    ...(autopilotAvailable ? [{ id: 'autopilot' as const, label: 'Autopilot', hint: autopilotChip ?? 'Off' }] : []),
    ...(watchAvailable ? [{ id: 'watch' as const, label: 'Watch', hint: watchChip ?? 'Nothing watched' }] : []),
    ...(supervisor.phase === 'unsupported' ? [] : [{ id: 'model' as const, label: 'Model', hint: modelChipText(config) }]),
    ...(safetyAvailable ? [{ id: 'safety' as const, label: 'Safety', hint: 'Pause and limits' }] : []),
    { id: 'connection', label: 'Connection', hint: hubLabel },
  ]
  const closeControls = (): void => { setOwnTab(null); if (props.autopilotOpen) props.onAutopilotChange?.(false); if (props.watchOpen) props.onWatchChange?.(false); if (props.chooserOpen) props.onChooserChange(false) }
  const openTab = (tab: ControlsTab): void => {
    if (tab === 'model' && supervisor.phase === 'unsupported') return
    setOwnTab(tab === 'safety' || tab === 'connection' ? tab : null)
    if (tab !== 'autopilot' && props.autopilotOpen) props.onAutopilotChange?.(false)
    if (tab !== 'watch' && props.watchOpen) props.onWatchChange?.(false)
    if (tab !== 'model' && props.chooserOpen) props.onChooserChange(false)
    if (tab === 'autopilot' && !props.autopilotOpen) props.onAutopilotChange?.(true)
    if (tab === 'watch' && !props.watchOpen) props.onWatchChange?.(true)
    if (tab === 'model' && !props.chooserOpen) props.onChooserChange(true)
  }

  const ready = supervisor.phase === 'ready', conversing = supervisor.phase !== 'unsupported' && supervisor.phase !== 'error', canType = ready && !unconfigured
  const [sending, setPending] = useState<{ readonly recipient: string; readonly text: string; readonly at: string } | null>(null)
  const pending = sending?.recipient === recipient ? sending : null
  const thinking = supervisor.busy || supervisor.working === true || pending !== null
  const needs = extras?.needs
  const homeErrors = [...Object.values(extras?.panelErrors ?? {}), ...(needs?.phase === 'error' && needs.error !== undefined ? [needs.error] : [])]
  const homeLoading = !ready || needs?.phase === 'idle' || needs?.phase === 'loading' || Boolean(extras?.dotsLoading || extras?.inboxLoading || extras?.jobsLoading || extras?.watchesLoading)
  // Home says "Checking" only until every list has been read once, so later refreshes don't make the headline flicker.
  const [homeChecked, setHomeChecked] = useState(false)
  useEffect(() => { if (homeErrors.length) setHomeChecked(false); else if (!homeLoading) setHomeChecked(true) }, [homeErrors.length, homeLoading])
  // The inbox and Satraps push their changes. Jobs and schedules have to be read again.
  useEffect(() => { if (showHome && ready && !homeErrors.length) { extras?.onRefreshJobs(); extras?.onRefreshWatches(); extras?.onRefreshNeeds?.() } }, [showHome, ready, thinking, now])
  const runningSteps = useMemo(() => liveSteps(supervisor.steps, supervisor.messages), [supervisor.steps, supervisor.messages])
  const media = usePanelAttachments(recipient)
  const picker = useRef<HTMLInputElement>(null)
  const supportsMedia = isLocal && extras.activeDotId === null && !isVscodeHost()
  const [mediaError, setMediaError] = useState('')
  useLayoutEffect(() => {
    setMediaError('')
    let active = true
    const unsubscribe = window.xerxes?.onSuperagentFiles?.(files => {
      void panelAttachments(recipient).attach(files).then(error => { if (active) setMediaError(error) })
    })
    return () => { active = false; unsubscribe?.() }
  }, [recipient])
  const hasContent = Boolean(text.trim() || media.files.length)
  const canSend = canType && live && hasContent && !media.preparing
  const startedAt = useMemo(() => supervisor.workingSince ?? (pending ? Date.parse(pending.at) : estimatedTurnStart(supervisor.messages, runningSteps)),
    [supervisor.workingSince, supervisor.messages, runningSteps, pending])
  const lastUser = supervisor.messages.findLast(m => m.role === 'user')
  const showPending = pending !== null && !(supervisor.messages.at(-1)?.role !== 'xerxes' && lastUser?.text === pending.text)
  const inputRef = useRef<HTMLTextAreaElement>(null), dictation = useRef<DictationControl>(null)
  const vibes = useVibesStyle()
  const [voicePhase, setVoicePhase] = useState<VoicePhase>('idle')
  // Live speech owns the selection until the transcript is final. A status update
  // or timer tick must not overwrite those temporary words with the saved draft.
  useLayoutEffect(() => {
    if (inputRef.current && inputRef.current.value !== text) inputRef.current.value = text
  }, [text, recipient])
  const onSpeech = (words: string): string => {
    const input = inputRef.current
    if (!input) return text
    const previous = insertSpeech(input, words)
    setText(input.value)
    return previous
  }
  const scrollKey = showHome ? 'home' : showSlack ? 'slack' : showThread ? 'autopilot' : showExtrasPane ? pane : activeDot ? `dot:${activeDot.id}` : 'shared'
  const scroll = useTranscriptScroll(scrollKey, { more: false, automatic: false, load: async () => undefined })
  const turns = useMemo(() => supervisorTurnLinks(supervisor.messages), [supervisor.messages])
  const openCards = useMemo(() => supervisor.confirmations.filter(needsDecision), [supervisor.confirmations])
  // A snoozed card leaves Home but stays in the chat, where it can still be answered.
  const putOff = new Set(needs?.hidden.map(n => n.cardId)), homeCards = openCards.filter(c => !putOff.has(c.id))
  const snoozeCard = (id: string): { onSnooze?: () => void } => {
    const need = needs?.items.find(n => n.kind === 'card' && n.cardId === id), change = extras?.onChangeNeed
    return need && change && needs?.busyId === undefined ? { onSnooze: () => change(need, { id: need.id, action: 'snooze', minutes: 60 }) } : {}
  }
  const cardList = (items: typeof openCards, onHome = false) => items.length > 0 && <ul className="supervisor__cards" aria-label="Actions Superagent proposes">{items.map(i => <li key={i.id}><ActionConfirmationCard item={i} canAct={live} onRespond={d => onRespond(i.id, d)} {...(onHome ? snoozeCard(i.id) : {})} /></li>)}</ul>
  const cards = cardList(openCards)
  const records = useMemo(() => supervisor.confirmations.filter(c => !needsDecision(c)), [supervisor.confirmations])

  const reviewInChat = (prompt: string, accepted?: () => void, append = false): void => {
    const key = JSON.stringify([...scope, null]), main = panelDraft(key)
    if (!append && (main.read().trim() || panelAttachments(key).read().length)) {
      setProposed({ prompt, accept: () => reviewInChat(prompt, accepted, true) }); return
    }
    setProposed(null); if (extras?.activeDotId) extras.onSelectDot(null)
    main.write(append && main.read() ? main.read() + '\n\n' + prompt : prompt)
    accepted?.()
    setPane('chat'); requestAnimationFrame(() => inputRef.current?.focus())
  }
  const submit = async (mode: 'queue' | 'steer' = 'queue', dictated?: string): Promise<void> => {
    if (!live || !canType || media.pending()) return
    if (dictated === undefined && dictation.current?.finishAndSend(previous => {
      if (previous === text && inputRef.current) void submit(mode, inputRef.current.value)
    })) return
    const original = dictated ?? text, msg = original.trim()
    if (!msg && !media.read().length) return
    if (media.read().length > 4) { setMediaError('Remove attachments until there are 4 or fewer.'); return }
    const files = media.take()
    setMediaError('')
    const busy = thinking
    if (!busy) setPending({ recipient, text: msg || ATTACHMENT_ONLY_TEXT, at: new Date().toISOString() })
    const input = inputRef.current
    if (input) input.value = ''
    if (showHome) setPane('chat')
    scroll.scrollToLatest(); setText('')
    let sent = false
    try {
      if (busy && mode === 'steer' && props.onCancel && !await props.onCancel()) return
      if (input && input === inputRef.current) sent = await onSend(msg, files.map(file => file.id))
    } finally {
      if (!busy) setPending(p => p?.recipient === recipient ? null : p)
      if (!sent) { restore(original); media.restore(files) }
    }
  }

  return (
    <section className="supervisor" aria-label="Superagent">
      {proposed && (
        <ActionDialog title="Add to your existing draft?" confirmLabel="Append to draft" onCancel={() => setProposed(null)} onConfirm={proposed.accept}>
          <p>Your main chat has an unsent message. Add this request below it for review?</p><p className="super-prose">{proposed.prompt}</p>
        </ActionDialog>
      )}
      <header className="supervisor__bar">
        {(extras !== undefined || threadAvailable || slack !== undefined) && (
          <div className="xseg supervisor__views" role="group" aria-label="Superagent view">
            {extras !== undefined && <button type="button" aria-pressed={showHome} onClick={() => openPane('home')}>Home</button>}
            <button type="button" aria-pressed={showChat} onClick={() => openPane('chat')}>Chat</button>
            {extras !== undefined && (['agents', 'inbox', 'watches', 'jobs'] as const).map(id => (
              <button key={id} type="button" aria-pressed={!showThread && !showSlack && pane === id} onClick={() => openPane(id)}>
                {id === 'agents' ? <>Satraps{extras.dots.length > 0 && <span className="supervisor__count">{extras.dots.length}</span>}</>
                  : id === 'inbox' ? <>Inbox{extras.inboxUnread > 0 && <span className="supervisor__badge" aria-label={`${extras.inboxUnread} unread`}>{extras.inboxUnread}</span>}</>
                    : id === 'watches' ? 'Watches' : 'Jobs'}
              </button>
            ))}
            {threadAvailable && <button type="button" aria-pressed={showThread && !showSlack} onClick={() => { setSlackOpen(false); setPane('chat'); if (!showThread) props.onAutopilotThreadChange?.(true) }}>Activity{threadPending > 0 && <span className="supervisor__badge" aria-label={pendingBadgeLabel(threadPending)}>{threadPending}</span>}</button>}
            {slack !== undefined && <button type="button" aria-pressed={showSlack} onClick={() => { closeControls(); setPane('chat'); setSlackOpen(true) }}>Slack</button>}
          </div>
        )}
        <div className="xpills" role="group" aria-label="Superagent status">
          {autopilotAvailable && <div className="xauto">
            <ControlPill name="Autopilot" value={autopilotChip ?? 'Off'} tone={autopilotChip === undefined ? 'off' : 'on'} expanded={controlsTab === 'autopilot'} onClick={() => openTab('autopilot')} />
            {autopilot.canEdit && quickRow && props.onSaveAutopilot && !showAutopilot && (
              <span className="xauto__switch" title={`${quickRow.label} · ${autopilotStatusLabel(autopilotStatus(quickRow))}`}><AutopilotToggle row={quickRow} label={quickRow.label} disabled={!live || autopilot.phase !== 'ready' || !!autopilot.savingId} onSave={async input => {
                const saved = await props.onSaveAutopilot!(input)
                if (!saved) openTab('autopilot')
                return saved
              }} /></span>
            )}
          </div>}
          {watchAvailable && <ControlPill name="Watch" value={watchChip === undefined ? 'Off' : watchChip.replace(/^Watching · /, '')} tone={watchChip === undefined ? 'off' : watch.rows.some(r => r.active && (r.stats?.anomalies.length ?? 0) > 0) ? 'warn' : 'on'} expanded={controlsTab === 'watch'} onClick={() => openTab('watch')} />}
          {props.voiceBridge && !activeDot && !isVscodeHost() && <LiveVoiceButton bridge={props.voiceBridge} disabled={voicePhase !== 'idle'} />}
          <button type="button" className="xpill" aria-haspopup="dialog" aria-expanded={controlsTab !== undefined && controlsTab !== 'autopilot' && controlsTab !== 'watch'} title="Model, safety and connection" onClick={() => openTab(supervisor.phase === 'unsupported' ? 'connection' : 'model')}><T3Icon name="sliders" size={15} /><span className="xpill__name">Controls</span></button>
        </div>
      </header>
      {controlsTab !== undefined && (
        <SupervisorControls tab={controlsTab} tabs={controlTabs} onTab={openTab} onClose={closeControls}>
          {controlsTab === 'connection' ? (
            <ConnectionPanel isLocal={isLocal} live={live} label={hubLabel} note={note} onSwitchHost={props.onSwitchHost} onOpenSettings={() => { closeControls(); onOpenSettings() }} />
          ) : controlsTab === 'safety' && props.controlClient !== undefined ? <><SuperagentControlPanel client={props.controlClient} online={live} />{isLocal && props.voiceBridge && !isVscodeHost() && <ScreenControlSetting bridge={props.voiceBridge} />}</>
            : controlsTab === 'autopilot' ? <><AutopilotPanel autopilot={autopilot} live={live} onSave={props.onSaveAutopilot ?? (async () => false)} onRetry={props.onRetryAutopilot ?? (() => undefined)} />{isLocal && props.voiceBridge && !isVscodeHost() && <AutonomousComputerControlSetting bridge={props.voiceBridge} />}</>
              : controlsTab === 'watch' ? <WatchPanel watch={watch} tasks={watchTasks} workspaces={state.workspaces} live={live} onSave={props.onSaveWatch ?? (async () => false)} onRetry={props.onRetryWatch ?? (() => undefined)} />
                : <ModelChooser machines={state.machines} config={config} onOptions={props.onOptions} onSave={props.onSaveModel} onOpen={props.onChooserShown} onClose={closeControls} embedded />}
        </SupervisorControls>
      )}
      {!voice && !showSlack && (note || (!watch.unsupported && watch.rows.some(r => r.enabled))) && (
        <div className="supervisor__panel">
          {note && <p role="status" className="notice">{note}</p>}
          {!watch.unsupported && supervisor.phase !== 'unsupported' && <WatchStrip rows={watch.rows} now={now} />}
        </div>
      )}
      {showChat && activeDot !== null && extras !== undefined && (
        <div className="xdotbar" role="region" aria-label={`Active agent ${activeDot.name}`}>
          <button type="button" className="btn xdotbar__back" onClick={() => extras.onSelectDot(null)}><T3Icon name="arrowLeft" size={14} />Main chat</button>
          <span className="xdotbar__name">{activeDot.name}</span><span className="xdotbar__role" title={activeDot.role}>{supervisor.messages.length > 0 && activeDot.role}</span>
          {activeDot.cadenceCron && <span className="xdotbar__cron">{cronInEnglish(activeDot.cadenceCron)}</span>}
        </div>
      )}
      <div className="supervisor__conversation" data-voice-stage={voice || undefined}>
      <div className="supervisor__stage" inert={voice}>
        <div className="t3-topbar-fade" aria-hidden="true" />
        <div key={showHome ? 'home' : showSlack ? 'slack' : showExtrasPane ? pane : activeDot ? `dot:${activeDot.id}` : 'thread'} className="supervisor__stream" tabIndex={-1} data-workspace={showExtrasPane || undefined} ref={showHome || showSlack || showExtrasPane ? undefined : scroll.ref}>
          <div className="supervisor__col" onClickCapture={e => {
            // Let readers expand earlier activity without auto-follow jumping past it.
            if (e.target instanceof Element && e.target.closest('.xevents details:not([open]) > summary')) scroll.unpin()
          }}>
            {showSlack ? (live ? <SupervisorSlack key={state.selfUserId} client={slack.client} openOAuth={slack.openOAuth} /> : <p role="status" className="notice">{note ?? 'Reconnect to the Hub to open Slack.'}</p>)
              : showThread ? <AutopilotThreadView thread={state.autopilotThread} live={live} now={now} onRespond={props.onRespondAutopilot ?? (() => undefined)} />
                : showHome && extras !== undefined ? <SuperagentHome inbox={extras.inbox} jobs={extras.jobs} dots={extras.dots} schedules={extras.schedules} now={now}
                  loading={homeLoading && !homeChecked} errors={homeErrors}
                  activity={thinking ? stepPhrase(runningSteps, lastUser?.at ?? '') ?? 'Thinking…' : null} approvals={homeCards.length} cards={<>{cardList(homeCards, true)}{supervisor.error !== undefined && ready && !unconfigured && <p role="alert" className="xevent" data-tone="error"><Icon name="error" size={13} /><span className="xevent__text">{supervisor.error}</span></p>}</>} needsModel={ready && unconfigured}
                  onChooseModel={() => openTab('model')} onOpen={openPane} onRefresh={() => refreshPane('home')}
                  shownCards={new Set(supervisor.confirmations.map(c => c.id))} onOpenSatrap={id => { extras.onSelectDot(id); setPane('chat') }}
                  {...(needs ? { needs } : {})} {...(extras.onChangeNeed ? { onChangeNeed: extras.onChangeNeed } : {})} {...(extras.openTaskOf ? { openTaskOf: extras.openTaskOf } : {})} />
                : showExtrasPane && extras !== undefined ? (
                  pane === 'agents' ? <SuperagentAgentsPanel error={extras.panelErrors?.dots ?? null} dots={extras.dots} openId={openItem} activeDotId={extras.activeDotId} loading={extras.dotsLoading === true} now={now} onSelectDot={id => { extras.onSelectDot(id); setPane('chat') }} onControlDot={extras.onControlDot} onRefresh={extras.onRefreshDots} onAskSpawn={reviewInChat} />
                    : pane === 'inbox' ? <SuperagentInboxPanel error={extras.panelErrors?.inbox ?? null} items={extras.inbox} openId={openItem} unreadCount={extras.inboxUnread} loading={extras.inboxLoading === true} now={now} onDraft={reviewInChat} onMarkRead={extras.onMarkInboxRead} onGenerateBriefing={() => { extras.onGenerateBriefing(); setPane('chat') }} onRefresh={extras.onRefreshInbox} />
                      : pane === 'watches' ? <SuperagentWatchesPanel error={extras.panelErrors?.watches ?? null} watches={extras.watches} openId={openItem} memory={extras.memory} schedules={extras.schedules} loading={extras.watchesLoading === true} now={now} onControlWatch={extras.onControlWatch} onControlSchedule={extras.onControlSchedule} onRefresh={extras.onRefreshWatches} onDraft={reviewInChat} />
                        : <SuperagentJobsPanel error={extras.panelErrors?.jobs ?? null} jobs={extras.jobs} openId={openItem} loading={extras.jobsLoading === true} now={now} onRefresh={extras.onRefreshJobs} onDraft={reviewInChat} />
                ) : supervisor.phase === 'unsupported' ? <p role="status" className="notice">{SUPERVISOR_OLD_HUB}</p>
                  : supervisor.phase === 'error' ? <div role="alert" className="notice is-error"><p>Could not open Superagent: {supervisor.error ?? 'unknown error'}</p><button type="button" className="btn" onClick={onReopen}>Try again</button></div>
                    : <>
                      {!ready && <p className="xempty xempty--wait" role="status" aria-busy="true"><AgentOrb size={36} state="connecting" live /><span>{live ? 'Opening Superagent…' : 'Waiting for the Hub…'}</span></p>}
                      {ready && !supervisor.messages.length && !supervisor.steps?.length && !supervisor.confirmations.length && !thinking && (
                        <div className="xhome">
                          <header className="xhome__lead">
                          <XerxesLogoMark size={44} className="xempty__logo" decorative />
                          <div><h2>{unconfigured ? 'Choose a model to start' : activeDot ? activeDot.name : 'Ask about your work'}</h2>
                          <p>{unconfigured ? 'Superagent has no model yet. Pick a provider and model to start chatting.' : activeDot ? activeDot.role : `Superagent sees every task ${isLocal ? 'on this computer' : 'on your Hub'}. It can start, steer and stop them, and answer their questions for you.`}</p></div>
                          {unconfigured && <button type="button" className="btn btn--solid" onClick={() => openTab('model')}>Choose model</button>}
                          </header>
                          {!unconfigured && <Lane title="Try asking">{(activeDot ? DOT_SUGGESTIONS : SUGGESTIONS).map(s => <button key={s} type="button" className="xrow" disabled={!canType} onClick={() => { setText(s); inputRef.current?.focus() }}><span className="xrow__title">{s}</span></button>)}</Lane>}
                        </div>
                      )}
                      <ConversationMessages messages={supervisor.messages} {...(showPending && pending ? { pending } : {})} now={now} label="Conversation" assistantLabel={activeDot?.name ?? 'Superagent'} records={records} {...(supervisor.steps ? { steps: supervisor.steps } : {})} />
                      {!voice && cards}
                      {(thinking || runningSteps.length > 0) && <WorkingSteps key={recipient} steps={runningSteps} after={lastUser?.at ?? ''} startedAt={startedAt} />}
                      {supervisor.error !== undefined && ready && !unconfigured && <p role="alert" className="xevent" data-tone="error"><Icon name="error" size={13} /><span className="xevent__text">{supervisor.error}</span></p>}
                    </>}
          </div>
        </div>
        {showChat && ready && <TurnNavigator scope={recipient} turns={turns} stream={scroll.ref} unpin={scroll.unpin} />}
        {!showHome && !showSlack && !showExtrasPane && scroll.showJumpLatest && (
          <div className="jump-latest-dock" data-scroll-ignore="true">
            <button type="button" className="jump-latest" data-working={thinking ? '' : undefined} aria-label="Jump to latest" title="Jump to latest" onClick={scroll.scrollToLatest}><Icon name="arrowDown" size={14} /><span className="jump-latest__label">Jump to latest</span></button>
          </div>
        )}
      </div>
      {conversing && (showChat || showHome) && (
        <form key={recipient} className="supervisor__dock composer-wrap" inert={voice} data-local-media={supportsMedia ? '' : undefined} data-working={thinking ? '' : undefined}
          aria-label={activeDot ? `Message to ${activeDot.name}` : 'Message to Superagent'} onSubmit={e => { e.preventDefault(); void submit() }}
          onMouseDown={e => { if (!(e.target as HTMLElement).closest('button,a,input,textarea,select,[role="menu"],[role="dialog"]')) { e.preventDefault(); inputRef.current?.focus() } }}>
          {extras?.todos && !showHome && <SuperagentTodos list={extras.todos} working={thinking} />}
          <div className="composer-dock"><div className="composer">
            <label className="visually-hidden" htmlFor="supervisor-input">{activeDot ? `Message to ${activeDot.name}` : 'Message to Superagent'}</label>
            {(media.files.length > 0 || media.preparing || mediaError) && <div className="composer__images" aria-label="Attachments">
              {mediaError && <span role="alert">{mediaError}</span>}
              {media.preparing && <span role="status">Preparing media…</span>}
              {media.files.map(file => <ComposerAttachment key={file.id} name={file.name} {...(file.preview ? { src: file.preview } : {})}
                remove={() => { media.remove(file.id); setMediaError('') }} />)}
            </div>}
            <textarea id="supervisor-input" ref={inputRef} className="composer__input" rows={1} defaultValue={text} disabled={!canType} onChange={e => { dictation.current?.edited(); setText(e.currentTarget.value) }}
              placeholder={voiceHint(voicePhase) || (unconfigured ? 'Choose a model first' : thinking ? `Queue a message, or steer ${activeDot?.name ?? 'Superagent'}…` : activeDot ? `Message ${activeDot.name}…` : 'Ask Superagent…')}
              onKeyDown={e => { if (e.key !== 'Enter' || e.shiftKey || e.nativeEvent.isComposing) return; e.preventDefault(); void submit(e.metaKey || e.ctrlKey ? 'steer' : 'queue') }} />
            <ComposerSend vibes={vibes} active={thinking} ready={live && canType && !media.preparing} hasContent={hasContent || media.preparing} voice={voicePhase}
              sendLabel="Send to Superagent" stopLabel="Stop Superagent" stopHint="Stop this turn" onSend={() => void submit()}
              {...(props.onCancel ? { onStop: () => void props.onCancel?.() } : {})} />
          </div></div>
          <div className={vibes ? 'composer__toolbar t3-composer-toolbar' : 'composer__toolbar'}>
            {!isVscodeHost() && <>
              {supportsMedia && <input ref={picker} type="file" data-media-picker="" hidden multiple accept=".png,.jpg,.jpeg,.gif,.webp,.mov,.mp4" />}
              <button type="button" className="cchip composer__icon t3-attach-btn" title={supportsMedia ? 'Attach images or videos' : LOCAL_ONLY}
                aria-label="Attach images or videos" disabled={!canType} onClick={() => {
                  if (!supportsMedia) setMediaError(LOCAL_ONLY)
                  else if (!window.xerxes?.onSuperagentFiles) setMediaError('Update Desktop to attach files.')
                  else picker.current?.click()
                }}><T3Icon name="paperclip" size={16} /></button>
            </>}
            <span className="supervisor__hint" title={autopilotChip === undefined ? DEFAULT_COMPOSER_HINT : AUTOPILOT_COMPOSER_HINT}>{autopilotChip !== undefined ? 'Autopilot is on' : isLocal ? 'Voice and background work ask first' : 'Asks first when others are in the thread'}</span>
            <span className="composer__flex" />
            {thinking && canSend && props.onCancel !== undefined && <button type="button" className="cchip composer__text composer__steer" disabled={voicePhase === 'starting' || voicePhase === 'transcribing'} title="Stop the running turn and answer this message now (⌘⏎)" onClick={() => { void submit('steer') }}>Steer now</button>}
            <button type="button" className={`cchip composer__text supervisor__model-btn${unconfigured ? ' is-custom' : ''}`} title={unconfigured ? 'Choose a model for Superagent' : `Model: ${modelChipText(config)}`} onClick={() => openTab('model')}><span>{modelChipText(config)}</span><Icon name="caretDown" size={10} /></button>
            {canType && !isVscodeHost() && <Dictation compact control={dictation} input={inputRef} onPhase={setVoicePhase} onText={onSpeech} onSettings={() => store.openSettings('voice')} />}
            {canType && !isVscodeHost() && isLocal && !activeDot && !store.getSnapshot().storageScope?.startsWith('ssh:') && config.config && text.trim() && !pending && voicePhase === 'idle' &&
              <RefineDraft key={JSON.stringify([recipient, config.config.profile, config.config.model])} target={config.config} input={inputRef} write={setText} />}
          </div>
        </form>
      )}
      {voice && <VoiceSurface>{cards}</VoiceSurface>}
      </div>
    </section>
  )
}

interface Session { readonly store: HubStore; readonly controller: HubController; readonly slack: SupervisorSlackClient; disposeSockets(): void }
declare const __XERXES_SLACK_BROKER_ORIGIN__: string | undefined
function createSession(api: CockpitApi, wsUrl: string): Session {
  const hubStore = createHubStore(undefined, { coalesceMs: 50 }), sockets = createCockpitSockets(api)
  const connection = new HubConnection({ url: wsUrl, socketFactory: sockets.factory, ensureSession: cockpitEnsureSession(api) })
  const origin = typeof __XERXES_SLACK_BROKER_ORIGIN__ === 'string' ? __XERXES_SLACK_BROKER_ORIGIN__ : undefined
  const slack = createSupervisorSlackClient({ ...(origin === undefined ? {} : { trustedBrokerOrigin: origin }), allowed: () => connection.status().state === 'live' && isHubOwner(hubStore.getSnapshot()), request: (m, p) => connection.request(m, p) })
  return { store: hubStore, controller: createHubController({ connection, store: hubStore }), slack, disposeSockets: sockets.dispose }
}
const openSlackOAuth = async (url: string): Promise<boolean> => (await window.xerxes?.openExternal?.(url)) === true

function LocalConnected({ bridge, onOpenSettings, onSwitchToHub }: { readonly bridge: LocalDaemonBridge; readonly onOpenSettings: () => void; readonly onSwitchToHub?: () => void }): ReactElement {
  const s = useMemo(() => createLocalSuperagentSession(bridge), [bridge]), snap = useSyncExternalStore(s.subscribe, s.getSnapshot, s.getSnapshot)
  const now = useActiveClock(30_000), [chooserOpen, setChooserOpen] = useState(false), [autopilotOpen, setAutopilotOpen] = useState(false)
  useEffect(() => { void s.open(); void s.loadInbox(); void s.loadWatches(); void s.loadJobs(); void s.needsClient.load(); return () => { s.dispose() } }, [s])
  const needs = useSyncExternalStore(s.needsClient.subscribe, s.needsClient.getSnapshot, s.needsClient.getSnapshot), navigate = useDesktopNavigation()
  const openTaskOf = (need: NeedItem): (() => void) | undefined => {
    const { taskId: id, workspaceId } = need, cwd = workspaceId === undefined ? undefined : snap.projectDirs[workspaceId]
    // A window connected to another computer would look for the folder there.
    if (id === undefined || cwd === undefined || store.getSnapshot().storageScope?.startsWith('ssh:')) return undefined
    return () => {
      if (store.getSnapshot().currentId === id) navigate(null)
      else void store.openSession(id, { id, key: id, title: need.title, status: '', age: '', current: false, kind: 'main', turns: 0, messages: 0, cwd, untitled: false })
    }
  }
  const extras: SuperagentExtras = {
    panelErrors: snap.panelErrors,
    dots: snap.dots, dotsLoading: snap.dotsLoading, activeDotId: snap.activeDotId, activeDot: snap.activeDot, onSelectDot: id => { void s.selectDot(id) }, onControlDot: (id, a) => { void s.controlDot(id, a) }, onRefreshDots: () => { void s.loadDots() },
    inbox: snap.inbox, inboxLoading: snap.inboxLoading, inboxUnread: snap.inboxUnread, onMarkInboxRead: t => { void s.markInboxRead(t) }, onGenerateBriefing: () => { void s.generateBriefing() }, onRefreshInbox: () => { void s.loadInbox() },
    watches: snap.watches, watchesLoading: snap.watchesLoading, memory: snap.memory, schedules: snap.schedules, onControlWatch: (id, a, en) => { void s.controlWatch(id, a, en) }, onControlSchedule: (id, a, en) => { void s.controlSchedule(id, a, en) }, onRefreshWatches: () => { void s.loadWatches() },
    jobs: snap.jobs, jobsLoading: snap.jobsLoading, onRefreshJobs: () => { void s.loadJobs() },
    todos: snap.todos,
    needs, onRefreshNeeds: () => { void s.needsClient.load() }, openTaskOf,
    // Dismissing a report marks it read, which the Inbox only learns by reading again.
    onChangeNeed: (need, change) => { void s.needsClient.update(change).then(ok => { if (ok && need.inboxId !== undefined) void s.loadInbox() }) },
  }
  return <SupervisorView voiceBridge={bridge} state={snap.hub} superagent={extras} {...(onSwitchToHub ? { onSwitchHost: onSwitchToHub } : {})} controlClient={s.controlClient} hubLabel={snap.hostname} now={now} onSend={(text, ids) => s.send(text, undefined, ids)} onCancel={() => s.cancel()} onRespond={(id, d) => { void s.respond(id, d) }} onReopen={() => { void s.open() }} onOpenSettings={onOpenSettings} chooserOpen={chooserOpen} onChooserChange={setChooserOpen} onChooserShown={() => { void s.loadModelOptions({ machineId: 'local' }) }} onOptions={i => { void s.loadModelOptions(i) }} onSaveModel={i => s.saveModel(i)} autopilotOpen={autopilotOpen} onAutopilotChange={o => { setAutopilotOpen(o); if (o) void s.open() }} onSaveAutopilot={i => s.saveAutopilot(i)} onRetryAutopilot={() => { void s.open() }} />
}

function Connected({ api, origin, wsUrl, onOpenSettings, onSwitchToLocal }: { readonly api: CockpitApi; readonly origin: string; readonly wsUrl: string; readonly onOpenSettings: () => void; readonly onSwitchToLocal?: () => void }): ReactElement {
  const s = useMemo(() => createSession(api, wsUrl), [api, wsUrl]), state = useSyncExternalStore(s.store.subscribe, s.store.getSnapshot, s.store.getSnapshot)
  const now = useActiveClock(30_000), [chooserOpen, setChooserOpen] = useState(false), [autopilotOpen, setAutopilotOpen] = useState(false), [threadOpen, setThreadOpen] = useState(false), [watchOpen, setWatchOpen] = useState(false)
  useEffect(() => { s.controller.start(); return () => { s.controller.dispose(); s.disposeSockets() } }, [s])
  useEffect(() => { if (state.connection.state === 'live') void s.controller.supervisorOpen() }, [s, state.connection.state])
  const c = s.controller
  return <SupervisorView state={state} hubOrigin={origin} {...(onSwitchToLocal ? { onSwitchHost: onSwitchToLocal } : {})} controlClient={c.superagentControl} slack={{ client: s.slack, openOAuth: openSlackOAuth }} hubLabel={hubLabelFor(origin)} now={now} onSend={t => c.supervisorSend(t, 'text')} onCancel={() => c.supervisorCancel()} onRespond={(id, d) => { void c.supervisorRespond(id, d) }} onReopen={() => { void c.supervisorOpen() }} onOpenSettings={onOpenSettings} chooserOpen={chooserOpen} onChooserChange={setChooserOpen} onChooserShown={() => { void c.machinesList(); void c.supervisorConfigGet() }} onOptions={i => { void c.supervisorConfigOptions(i) }} onSaveModel={i => c.supervisorConfigSet(i)} autopilotOpen={autopilotOpen} onAutopilotChange={o => { setAutopilotOpen(o); if (o) void c.loadAutopilot() }} onSaveAutopilot={i => c.setAutopilot(i)} onRetryAutopilot={() => { void c.loadAutopilot() }} autopilotThreadOpen={threadOpen} onAutopilotThreadChange={o => { setThreadOpen(o); if (o) void c.autopilotThreadOpen() }} onRespondAutopilot={(id, d) => { void c.autopilotThreadRespond(id, d) }} watchOpen={watchOpen} onWatchChange={o => { setWatchOpen(o); if (o) void c.loadWatches() }} onSaveWatch={i => c.setWatch(i)} onRetryWatch={() => { void c.loadWatches() }} />
}

type Gate = { readonly phase: 'unavailable' | 'reading' | 'no_hub' | 'signing_in' } | { readonly phase: 'failed'; readonly message: string; readonly denied: boolean } | { readonly phase: 'ready'; readonly origin: string; readonly wsUrl: string }
function localBridgeFromWindow(): LocalDaemonBridge | undefined {
  const x = typeof window === 'undefined' ? undefined : (window as { xerxes?: { superagentCall?: unknown; onSuperagentEvent?: unknown; call?: unknown; onEvent?: unknown } }).xerxes
  if (!x) return undefined
  if (typeof x.superagentCall === 'function' && typeof x.onSuperagentEvent === 'function') return { call: (m, p) => (x.superagentCall as LocalDaemonBridge['call'])(m, p), onEvent: h => (x.onSuperagentEvent as LocalDaemonBridge['onEvent'])(h) }
  return typeof x.call === 'function' && typeof x.onEvent === 'function' ? { call: (m, p) => (x.call as LocalDaemonBridge['call'])(m, p), onEvent: h => (x.onEvent as LocalDaemonBridge['onEvent'])(h) } : undefined
}

export function SupervisorPage(): ReactElement {
  const api = useMemo(() => windowCockpitApi(), []), localBridge = useMemo(() => localBridgeFromWindow(), [])
  const [hostMode, setHostMode] = useState<'local' | 'hub'>(() => (localBridge !== undefined ? 'local' : 'hub'))
  useEffect(() => {
    const show = () => setHostMode('local')
    window.addEventListener(SHOW_VOICE_CHAT, show)
    return () => window.removeEventListener(SHOW_VOICE_CHAT, show)
  }, [])
  const [gate, setGate] = useState<Gate>(() => (api === undefined ? { phase: 'unavailable' } : { phase: 'reading' }))
  const run = useRef(0), openSettings = useCallback(() => store.openSettings('hub'), [])
  const load = useCallback(async (fresh: boolean): Promise<void> => {
    if (api === undefined) return
    const tok = ++run.current; setGate({ phase: 'reading' })
    const st = await cockpitCall(api, 'status')
    if (tok !== run.current) return
    if (!st.ok) { setGate({ phase: 'failed', message: st.message, denied: false }); return }
    if (st.status.origin === null) { setGate({ phase: 'no_hub' }); return }
    setGate({ phase: 'signing_in' })
    const res = await cockpitCall(api, 'signin', fresh ? { fresh: true } : {})
    if (tok !== run.current) return
    setGate(!res.ok ? (res.code === 'no_target' ? { phase: 'no_hub' } : { phase: 'failed', message: res.message, denied: res.denied === true }) : { phase: 'ready', origin: res.origin, wsUrl: res.wsUrl })
  }, [api])
  useEffect(() => {
    clearLegacyHubUrl(); if (hostMode !== 'hub') return
    void load(false); const changed = (): void => { void load(false) }
    window.addEventListener(HUB_CHANGED_EVENT, changed); return () => { run.current += 1; window.removeEventListener(HUB_CHANGED_EVENT, changed) }
  }, [hostMode, load])
  if (hostMode === 'local' && localBridge !== undefined) return <LocalConnected bridge={localBridge} onOpenSettings={openSettings} {...(api !== undefined ? { onSwitchToHub: () => setHostMode('hub') } : {})} />
  const toLocal = localBridge !== undefined ? { onUseLocal: () => setHostMode('local') } : {}
  if (api === undefined || gate.phase === 'unavailable') return <ConnectHub unavailable onOpenSettings={openSettings} />
  if (gate.phase === 'reading' || gate.phase === 'signing_in') return (
    <section className="supervisor supervisor--connect">
      <p className="xempty xempty--wait" role="status" aria-busy="true"><AgentOrb size={36} state="connecting" live /><span>{gate.phase === 'reading' ? 'Reading the saved Hub…' : 'Signing in to the Hub…'}</span></p>
      {localBridge !== undefined && <button type="button" className="btn" onClick={() => setHostMode('local')}>Use Local Superagent</button>}
    </section>
  )
  if (gate.phase === 'no_hub') return <ConnectHub onOpenSettings={openSettings} {...toLocal} />
  if (gate.phase === 'failed') return <SignInFailed message={gate.message} denied={gate.denied} onRetry={() => { void load(false) }} onSignInAgain={() => { void load(true) }} onOpenSettings={openSettings} {...toLocal} />
  return gate.phase === 'ready' ? <Connected api={api} origin={gate.origin} wsUrl={gate.wsUrl} onOpenSettings={openSettings} {...(localBridge !== undefined ? { onSwitchToLocal: () => setHostMode('local') } : {})} /> : <ConnectHub onOpenSettings={openSettings} {...toLocal} />
}
