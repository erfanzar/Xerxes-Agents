// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement } from 'react'

import { AUTOPILOT_THREAD_NOTE, autoCardNote, autopilotChipText, pendingBadgeLabel } from '../../client/autopilot.js'
import { newCommandId } from '../../client/bridge.js'
import { relativeTime } from '../../client/format.js'
import { watchChipText } from '../../client/watch.js'
import type { ConfirmationState, SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { activeAutopilotRows, autopilotPendingCount, autopilotThreadAvailable, isHubOwner } from '../../client/hubStore.js'
import { SuperagentControlPanel } from '../../client/SuperagentControlPanel.js'
import { Sheet } from './Sheet.js'
import { liveSteps, stepPhrase } from '../../client/supervisorSteps.js'
import { splitCards, withRecords } from '../../client/supervisorRecords.js'
import { useHubState, useNow, useServices } from '../context.js'
import { supervisorHeading } from '../viewModel.js'
import { remainingAfterSend, withTranscript } from './Composer.js'
import { JumpToLatest, useFollowScroll } from './TaskTranscript.js'
import { AutopilotSheet } from './AutopilotSheet.js'
import { WatchCards, WatchSheet } from './WatchSheet.js'
import { ModelChooser, ModelSheet } from './ModelChooser.js'
import { Markdown } from './Markdown.js'
import { TalkButton } from './TalkButton.js'
import { VoiceStatus } from './VoiceStatus.js'
import { CallPill, ComposerVoiceButton } from './CallControls.js'

export const SUPERVISOR_UNAVAILABLE = 'Supervisor not available on this hub'

const QUICK_PROMPTS = [
  'What needs me right now?',
  'Summarize active tasks',
  'Check failed runs',
] as const

const SETTLED: Readonly<Record<ConfirmationState, string | undefined>> = {
  pending: undefined,
  confirming: undefined,
  confirmed: 'Confirmed.',
  cancelled: 'Cancelled.',
  expired: 'Expired. Ask XERXES again if you still want this.',
  failed: undefined,
}

/** Who a thread message is from. Hub notices (Autopilot, Watch, permission answers) are never "You". */
export function supervisorAuthor(message: Pick<SupervisorMessage, 'role' | 'text' | 'author'>): string {
  if (message.role === 'xerxes') return 'XERXES'
  if (message.role === 'system') return /^autopilot\b/i.test(message.text) ? 'Autopilot' : /^watch\b/i.test(message.text) ? 'Watch' : 'Notice'
  return message.author ?? 'You'
}

function blockClass(message: SupervisorMessage): string {
  return message.role === 'user' ? 'block block-user' : message.role === 'system' ? 'block block-system' : 'block block-assistant'
}

/** One thread message; system notices get their own muted row and XERXES replies offer quick copy. */
function ThreadMessage({ message, now }: { message: SupervisorMessage; now: number }): ReactElement {
  const [copied, setCopied] = useState(false)
  const copyTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => { if (copyTimer.current !== undefined) clearTimeout(copyTimer.current) }, [])
  const copy = (): void => {
    void navigator.clipboard?.writeText(message.text).then(() => {
      setCopied(true)
      if (copyTimer.current !== undefined) clearTimeout(copyTimer.current)
      copyTimer.current = setTimeout(() => setCopied(false), 1800)
    }).catch(() => undefined)
  }
  return (
    <li data-block-id={message.id} className={blockClass(message)}>
      <div className="msg-head">
        <p className="block-who">
          {message.role === 'xerxes' ? <span className="msg-avatar" aria-hidden="true" /> : null}
          <span>{supervisorAuthor(message)}</span>
          {message.source === 'voice' ? ' · voice' : ''}
          <span className="block-meta"> · <time dateTime={message.at}>{relativeTime(message.at, now)}</time></span>
        </p>
        {message.role === 'xerxes' ? (
          <button type="button" className="btn btn-quiet msg-copy" aria-label={copied ? 'Copied reply' : 'Copy reply'} onClick={copy}>
            {copied ? 'Copied' : 'Copy'}
          </button>
        ) : null}
      </div>
      {message.role === 'user' ? <p className="block-text">{message.text}</p> : <Markdown text={message.text} className="block-md" />}
    </li>
  )
}

export function ConfirmationCard({ item, canAct, onRespond }: { item: SupervisorConfirmation; canAct: boolean; onRespond: (decision: 'confirm' | 'cancel') => void }): ReactElement {
  const settled = SETTLED[item.state]
  if (item.auto === true) {
    const running = item.state === 'pending' || item.state === 'confirming'
    return (
      <li className="card" data-auto="true">
        <h3 className="card-title">{running ? 'XERXES is doing' : 'XERXES did'}: {item.tool}</h3>
        <p>{item.summary}</p>
        {item.targets.length === 0 ? null : <ul className="notes">{item.targets.map(target => <li key={target}>{target}</li>)}</ul>}
        {item.state === 'failed'
          ? <p role="alert" className="field-error">{item.message ?? 'Autopilot tried this and it did not go through.'}</p>
          : running
            ? <p role="status" className="block-meta">Working…</p>
            : item.state === 'confirmed'
              ? <p role="status" className="block-meta">{autoCardNote(item.confirmedBy)}</p>
              : <p role="status" className="block-meta">{settled}</p>}
      </li>
    )
  }
  return (
    <li className="card card-attention">
      <span className="badge badge-attention">Proposal</span>
      <h3 className="card-title">XERXES proposes: {item.tool}</h3>
      <p>{item.summary}</p>
      {item.targets.length === 0 ? null : <ul className="notes">{item.targets.map(target => <li key={target}>{target}</li>)}</ul>}
      {item.requestedBy === undefined ? null : <p className="block-meta">Requested by {item.requestedBy}. Nothing runs until you confirm.</p>}
      {item.state === 'pending' ? (
        <div className="approval-actions" role="group" aria-label="Confirm or cancel this action">
          <button type="button" className="btn btn-primary" disabled={!canAct} onClick={() => onRespond('confirm')}>Confirm</button>
          <button type="button" className="btn" disabled={!canAct} onClick={() => onRespond('cancel')}>Cancel</button>
        </div>
      ) : null}
      {item.state === 'confirming' ? <p role="status">Sending…</p> : null}
      {settled === undefined ? null : <p role="status">{settled}</p>}
      {item.state === 'failed' ? (
        <>
          <p role="alert" className="field-error">{item.message ?? 'That did not go through.'}</p>
          <div className="approval-actions" role="group" aria-label="Try this action again">
            <button type="button" className="btn" disabled={!canAct} onClick={() => onRespond('confirm')}>Try again</button>
          </div>
        </>
      ) : null}
    </li>
  )
}

const STEP_MARK = { running: '…', done: '✓', error: '✕' } as const

/** What XERXES is doing right now: the current phrase, then every step so far. */
function LiveStepLines({ steps, idle }: { readonly steps: readonly SupervisorStep[]; readonly idle: string }): ReactElement {
  return (
    <div role="status" aria-live="polite" className="live-steps">
      <p className="working-line">{stepPhrase(steps) ?? idle}</p>
      {steps.length === 0 ? null : (
        <ol className="live-steps__list" aria-label="Steps">
          {steps.map(step => (
            <li key={step.id} className={`live-step live-step--${step.kind}`} data-state={step.state}>
              {step.kind === 'tool' ? <span className="live-step__mark" aria-hidden="true">{STEP_MARK[step.state]}</span> : null}
              <span>{step.text}</span>
            </li>
          ))}
        </ol>
      )}
    </div>
  )
}

/** The owner's private Autopilot thread: wake-ups, replies, cards waiting for Confirm, and what XERXES did alone. */
export function AutopilotThreadBody(): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller } = useServices()
  const thread = state.autopilotThread
  const live = state.connection.state === 'live'
  const list = useRef<HTMLDivElement>(null)
  const follow = useFollowScroll(list, thread.phase === 'ready', [thread.messages, thread.confirmations, thread.working, thread.steps])
  const threadCards = splitCards(thread.confirmations)
  return (
    <div ref={list} aria-label="Autopilot thread" role="region">
      <p className="summary">{AUTOPILOT_THREAD_NOTE}</p>
      {thread.phase === 'loading' || thread.phase === 'idle' ? <p role="status" aria-busy="true">Opening the Autopilot thread…</p> : null}
      {thread.phase === 'error' ? (
        <div role="alert" className="notice is-error">
          <p>Could not open the Autopilot thread: {thread.error ?? 'unknown error'}</p>
          <button type="button" className="btn" disabled={!live} onClick={() => { void controller.autopilotThreadOpen() }}>Try again</button>
        </div>
      ) : null}
      {thread.phase === 'ready' && thread.messages.length === 0 && thread.confirmations.length === 0 ? <p className="empty">Nothing yet.</p> : null}
      <ol className="blocks" aria-label="Autopilot conversation">
        {withRecords(thread.messages, threadCards.records).map(message => <ThreadMessage key={message.id} message={message} now={now} />)}
      </ol>
      {threadCards.open.length === 0 ? null : (
        <ul className="pending" aria-label="Autopilot actions">
          {threadCards.open.map(item => (
            <ConfirmationCard key={item.id} item={item} canAct={live} onRespond={decision => { void controller.autopilotThreadRespond(item.id, decision) }} />
          ))}
        </ul>
      )}
      {thread.working === true || liveSteps(thread.steps, thread.messages).length > 0
        ? <LiveStepLines steps={liveSteps(thread.steps, thread.messages)} idle="Autopilot is working…" />
        : null}
      <JumpToLatest visible={follow.away} onJump={follow.toBottom} />
    </div>
  )
}

export function XerxesTab(): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller, drafts, voice } = useServices()
  const supervisor = state.supervisor
  const config = state.supervisorConfig
  const unconfigured = config.status === 'unconfigured'
  const [sheet, setSheet] = useState(false)
  const [autopilotSheet, setAutopilotSheet] = useState(false)
  const [threadView, setThreadView] = useState(false)
  const [watchSheet, setWatchSheet] = useState(false)
  const [safetySheet, setSafetySheet] = useState(false)
  const [stopping, setStopping] = useState(false)
  const autopilotChip = autopilotChipText(activeAutopilotRows(state), state.autopilot.all)
  const watchChip = state.watch.unsupported ? undefined : watchChipText(state.watch.rows)
  const threadAvailable = autopilotThreadAvailable(state)
  const showThread = threadAvailable && threadView
  const threadPending = autopilotPendingCount(state)
  const [text, setText] = useState(() => drafts.get('supervisor'))
  const [fromVoice, setFromVoice] = useState(false)

  useEffect(() => {
    if (state.connection.state === 'live') void controller.supervisorOpen()
  }, [controller, state.connection.state])

  const conversation = useRef<HTMLDivElement>(null)
  const follow = useFollowScroll(conversation, supervisor.phase === 'ready' && !showThread, [supervisor.messages, supervisor.confirmations, supervisor.working, supervisor.steps, showThread])
  const sharedCards = splitCards(supervisor.confirmations)

  const live = state.connection.state === 'live'
  const latest = useRef(text)
  const sending = useRef(false)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const pending = useRef<{ readonly text: string; readonly id: string } | undefined>(undefined)
  const [dismissedError, setDismissedError] = useState<string | undefined>(undefined)
  const errorId = useId()

  useEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 148)}px`
  }, [text])
  const update = (value: string): void => {
    latest.current = value
    setText(value)
    drafts.set('supervisor', value)
    if (pending.current !== undefined && pending.current.text !== value.trim()) pending.current = undefined
    if (supervisor.error !== undefined) setDismissedError(supervisor.error)
  }
  const send = async (overrideText?: string): Promise<void> => {
    const raw = overrideText ?? latest.current
    const sent = raw.trim()
    if (sending.current || sent === '' || supervisor.busy || !live) return
    sending.current = true
    setDismissedError(undefined)
    try {
      const voiceSend = overrideText === undefined && fromVoice
      if (voiceSend) await voice?.armReply?.(true)
      if (pending.current === undefined || pending.current.text !== sent) pending.current = { text: sent, id: newCommandId() }
      const ok = await controller.supervisorSend(sent, voiceSend ? 'voice' : 'text', pending.current.id)
      if (ok) {
        pending.current = undefined
        if (overrideText === undefined) {
          const rest = remainingAfterSend(latest.current, raw)
          latest.current = rest
          setText(rest)
          if (rest === '') drafts.clear('supervisor')
          else drafts.set('supervisor', rest)
          setFromVoice(false)
        }
      } else if (voiceSend) void voice?.armReply?.(false)
    } finally {
      sending.current = false
    }
  }
  const stopSupervisor = async (): Promise<void> => {
    if (stopping || !live) return
    setStopping(true)
    try { await controller.supervisorCancel() }
    finally { setStopping(false) }
  }
  const shownError = supervisor.error !== undefined && supervisor.error !== dismissedError && !supervisor.busy ? supervisor.error : undefined

  return (
    <section className="xerxes-page" aria-labelledby="xerxes-title">
      <CallPill />
      <div className="page-head">
        <div className="page-title-group">
          <h1 id="xerxes-title" className="page-title page-title-compact">{supervisorHeading(config.config)}</h1>
          <p className="xerxes-safety-note">Permissions stay human-only; risky actions always need the owner’s Confirm.</p>
        </div>
        <div className="page-actions">
          {supervisor.working === true ? (
            <span className="chip xerxes-live-badge" role="status">
              <span className="live-pulse" aria-hidden="true" />
              <span>Working</span>
            </span>
          ) : null}
          {isHubOwner(state) ? (
            <button type="button" className="btn" aria-haspopup="dialog" aria-expanded={safetySheet} onClick={() => setSafetySheet(true)}>Safety</button>
          ) : null}
        </div>
      </div>
      {safetySheet && isHubOwner(state) ? <Sheet title="Superagent safety" onClose={() => setSafetySheet(false)}>
        <SuperagentControlPanel client={controller.superagentControl} online={live} />
      </Sheet> : null}
      {supervisor.phase === 'unsupported' ? (
        <div role="status" className="empty-state">
          <h2>{SUPERVISOR_UNAVAILABLE}</h2>
          <p>XERXES watches every workspace for you and proposes actions you confirm. This Hub does not offer it.</p>
          <p className="block-meta">The Inbox, Task and Usage tabs work without it.</p>
        </div>
      ) : supervisor.phase === 'error' ? (
        <div role="alert" className="notice is-error">
          <p>Could not open the supervisor: {supervisor.error ?? 'unknown error'}</p>
          <button type="button" className="btn" onClick={() => { void controller.supervisorOpen() }}>Try again</button>
        </div>
      ) : (
        <>
          <div className="config-row task-pills">
            <button type="button" className="btn" aria-haspopup="dialog" onClick={() => setSheet(true)}>{config.canEdit ? 'Model' : 'Model (view)'}</button>
            {state.autopilot.unsupported ? null : (
              <button type="button" className="btn" aria-haspopup="dialog" onClick={() => setAutopilotSheet(true)}>{state.autopilot.canEdit || state.autopilot.phase !== 'ready' ? 'Autopilot' : 'Autopilot (view)'}</button>
            )}
            {state.watch.unsupported ? null : (
              <button type="button" className="btn" aria-haspopup="dialog" onClick={() => setWatchSheet(true)}>{state.watch.canEdit || state.watch.phase !== 'ready' ? 'Watch' : 'Watch (view)'}</button>
            )}
            {threadAvailable ? (
              <button
                type="button"
                className="btn"
                aria-pressed={showThread}
                onClick={() => { const next = !threadView; setThreadView(next); if (next) void controller.autopilotThreadOpen() }}
              >
                {showThread ? 'Back to chat' : 'Autopilot thread'}
                {threadPending > 0 ? <span className="chip" aria-label={pendingBadgeLabel(threadPending)}> {threadPending}</span> : null}
              </button>
            ) : null}
            {autopilotChip === undefined ? null : <span className="chip" role="status" aria-label="Autopilot status">{autopilotChip}</span>}
            {watchChip === undefined ? null : <span className="chip" role="status" aria-label="Watch status">{watchChip}</span>}
          </div>
          {sheet ? <ModelSheet onClose={() => setSheet(false)} /> : null}
          {autopilotSheet ? <AutopilotSheet onClose={() => setAutopilotSheet(false)} /> : null}
          {watchSheet ? <WatchSheet onClose={() => setWatchSheet(false)} /> : null}
          <WatchCards />
          {unconfigured ? (
            <div className="empty-state" role="status">
              <h2>Choose XERXES's model</h2>
              <p>XERXES needs a model before it can answer. {config.canEdit ? 'Pick a machine, provider profile, model and thinking effort.' : 'The Hub owner chooses it from the Xerxes tab.'}</p>
              <ModelChooser />
            </div>
          ) : null}
          {showThread ? <AutopilotThreadBody /> : null}
          {showThread ? null : <>
            {supervisor.phase === 'loading' || supervisor.phase === 'idle' ? <p role="status" aria-busy="true">{live ? 'Opening…' : 'Waiting for connection…'}</p> : null}
            <div ref={conversation} className="xerxes-body">
              {supervisor.messages.length === 0 && supervisor.phase === 'ready' ? (
                <div className="xerxes-hero">
                  <span className="xerxes-hero-logo" aria-hidden="true" />
                  <h2>Ask XERXES across every workspace</h2>
                  <p>Monitor, steer, or start tasks across connected machines. Risky actions always wait for your Confirm.</p>
                  <div className="prompt-chips" role="group" aria-label="Suggested prompts">
                    {QUICK_PROMPTS.map(prompt => (
                      <button
                        key={prompt}
                        type="button"
                        className="btn prompt-chip"
                        disabled={!live || supervisor.busy || unconfigured}
                        onClick={() => { void send(prompt) }}
                      >
                        <span>{prompt}</span>
                        <span className="prompt-arrow" aria-hidden="true">↗</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
              <ol className="blocks" aria-label="Conversation">
                {withRecords(supervisor.messages, sharedCards.records).map(message => <ThreadMessage key={message.id} message={message} now={now} />)}
              </ol>
              {sharedCards.open.length === 0 ? null : (
                <ul className="pending" aria-label="Waiting for your confirmation">
                  {sharedCards.open.map(item => (
                    <ConfirmationCard key={item.id} item={item} canAct={live} onRespond={decision => { void controller.supervisorRespond(item.id, decision) }} />
                  ))}
                </ul>
              )}
              {(supervisor.working === true || liveSteps(supervisor.steps, supervisor.messages).length > 0) && supervisor.phase === 'ready'
                ? <LiveStepLines steps={liveSteps(supervisor.steps, supervisor.messages)} idle="XERXES is thinking…" />
                : null}
              <JumpToLatest visible={follow.away} onJump={follow.toBottom} />
            </div>
            {shownError !== undefined && supervisor.phase === 'ready' ? <p id={errorId} role="alert" className="field-error">{shownError}</p> : null}
            <VoiceStatus voice={voice} />
            <form className="composer" data-mode="supervisor" aria-label="Message to XERXES" onSubmit={event => { event.preventDefault(); void send() }}>
              <div className="composer-bar">
                <label className="field composer-field">
                  <span className="visually-hidden">Message to XERXES</span>
                  <textarea
                    ref={inputRef}
                    rows={1}
                    value={text}
                    placeholder="Ask XERXES…"
                    disabled={supervisor.phase !== 'ready'}
                    aria-invalid={shownError !== undefined ? true : undefined}
                    aria-describedby={shownError !== undefined ? errorId : undefined}
                    onChange={event => { update(event.target.value); setFromVoice(false) }}
                    onKeyDown={event => {
                      if (event.nativeEvent.isComposing) return
                      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                        event.preventDefault()
                        void send()
                      }
                    }}
                  />
                </label>
                <div className="composer-submit">
                  <TalkButton voice={voice} onTranscript={spoken => { update(withTranscript(latest.current, spoken)); setFromVoice(true) }} />
                  <ComposerVoiceButton />
                  {supervisor.working === true ? (
                    <button type="button" className="btn btn-danger composer-stop" disabled={!live || stopping} onClick={() => { void stopSupervisor() }}>
                      <span className="stop-glyph" aria-hidden="true" />
                      <span>{stopping ? 'Stopping…' : 'Stop'}</span>
                    </button>
                  ) : null}
                  <button type="submit" className="btn btn-primary composer-pill-send" disabled={supervisor.phase !== 'ready' || !live || supervisor.busy || text.trim() === ''}>{supervisor.busy ? 'Sending…' : 'Send'}</button>
                </div>
              </div>
            </form>
          </>}
        </>
      )}
    </section>
  )
}
