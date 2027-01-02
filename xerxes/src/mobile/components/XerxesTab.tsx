// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useRef, useState, type ReactElement } from 'react'

import { AUTOPILOT_THREAD_NOTE, autoCardNote, pendingBadgeLabel } from '../../client/autopilot.js'
import { newCommandId } from '../../client/bridge.js'
import { relativeTime } from '../../client/format.js'
import type { ConfirmationState, SupervisorConfirmation, SupervisorMessage, SupervisorStep } from '../../client/hubParsers.js'
import { autopilotPendingCount, autopilotThreadAvailable } from '../../client/hubStore.js'
import { splitCards, withRecords } from '../../client/supervisorRecords.js'
import { liveSteps, stepPhrase, threadTimeline } from '../../client/supervisorSteps.js'
import { useHubState, useNow, useServices } from '../context.js'
import { AppLink } from './AppLink.js'
import { ComposerVoiceButton } from './CallControls.js'
import { remainingAfterSend, withTranscript } from './Composer.js'
import { Glyph, NeedsTile } from './Glyph.js'
import { Markdown } from './Markdown.js'
import { BackButton } from './Page.js'
import { ErrorBanner, Sheet, onCtrlEnter, useAutoGrow, useCopyText } from './Sheet.js'
import { TalkButton } from './TalkButton.js'
import { JumpToLatest, useFollowScroll } from './TaskTranscript.js'
import { VoiceStatus } from './VoiceStatus.js'
import { XerxesSettingsRows } from './You.js'

export const SUPERVISOR_UNAVAILABLE = 'Supervisor not available on this hub'

const QUICK_PROMPTS = ['What needs me right now?', 'Summarize active tasks', 'Check failed runs'] as const
const STEP_MARK = { running: '…', done: '✓', error: '✕' } as const
const SETTLED: Readonly<Record<ConfirmationState, string | undefined>> = {
  pending: undefined, confirming: undefined, confirmed: 'Confirmed.', cancelled: 'Cancelled.',
  expired: 'Expired. Ask Xerxes again if you still want this.', failed: undefined,
}

export function supervisorAuthor(m: Pick<SupervisorMessage, 'role' | 'text' | 'author'>): string {
  if (m.role === 'xerxes') return 'Xerxes'
  if (m.role === 'system') return /^autopilot\b/i.test(m.text) ? 'Autopilot' : /^watch\b/i.test(m.text) ? 'Watch' : 'Notice'
  return m.author ?? 'You'
}

function ThreadMessage({ message: m, now }: { message: SupervisorMessage; now: number }): ReactElement {
  const [copied, copy] = useCopyText(m.text)
  return (
    <li data-block-id={m.id} className={m.role === 'user' ? 'block block-user' : m.role === 'system' ? 'block block-system' : 'block block-assistant'}>
      <div className="msg-head">
        <p className="block-who">
          {m.role === 'xerxes' ? <span className="msg-avatar" aria-hidden="true" /> : null}
          <span>{supervisorAuthor(m)}</span>{m.source === 'voice' ? ' · voice' : ''}
          <span className="block-meta"> · <time dateTime={m.at}>{relativeTime(m.at, now)}</time></span>
        </p>
        {m.role === 'xerxes' ? <button type="button" className="btn btn-quiet msg-copy" aria-label={copied ? 'Copied reply' : 'Copy reply'} onClick={copy}>{copied ? 'Copied' : 'Copy'}</button> : null}
      </div>
      {m.role === 'user' ? <p className="block-text">{m.text}</p> : <Markdown text={m.text} className="block-md" />}
    </li>
  )
}

export function ConfirmationCard({ item, canAct, onRespond }: { item: SupervisorConfirmation; canAct: boolean; onRespond: (decision: 'confirm' | 'cancel') => void }): ReactElement {
  // Only an answer that failed to send can be sent again. A card that settled as failed needs a new request.
  const settled = SETTLED[item.state], retry = item.failedDecision
  const targets = item.targets.length === 0 ? null : <ul className="notes">{item.targets.map(t => <li key={t}>{t}</li>)}</ul>
  if (item.auto === true) {
    const running = item.state === 'pending' || item.state === 'confirming'
    return (
      <li className="card" data-auto="true">
        <h3 className="card-title">{running ? 'Xerxes is doing' : 'Xerxes did'}: {item.tool}</h3>
        <p>{item.summary}</p>{targets}
        {item.state === 'failed'
          ? <p role="alert" className="field-error">{item.message ?? 'Autopilot tried this and it did not go through.'}</p>
          : <p role="status" className="block-meta">{running ? 'Working…' : item.state === 'confirmed' ? autoCardNote(item.confirmedBy) : settled}</p>}
      </li>
    )
  }
  return (
    <li className="card card-attention">
      <p className="request-from"><NeedsTile name="shield" /><span>Proposal</span></p>
      <h3 className="card-title">Xerxes proposes: {item.tool}</h3>
      <p>{item.summary}</p>{targets}
      {item.detail === undefined ? null : <pre className="request-code" aria-label="Full request">{item.detail}</pre>}
      {item.state !== 'pending' ? null : item.localOnly ? <p role="status">Confirm this one in Xerxes on your computer. You can still cancel it here.</p>
        : item.needsDetail ? <p role="status" aria-busy="true">Loading the full request…</p> : null}
      {item.requestedBy === undefined ? null : <p className="block-meta">Requested by {item.requestedBy}. Nothing runs until you confirm.</p>}
      {item.state === 'pending' ? (
        <div className="actions" role="group" aria-label="Confirm or cancel this action">
          <button type="button" className="btn" disabled={!canAct} onClick={() => onRespond('cancel')}>Cancel</button>
          {item.localOnly ? null : <button type="button" className="btn btn-primary" disabled={!canAct || item.needsDetail === true} onClick={() => onRespond('confirm')}>Confirm</button>}
        </div>
      ) : null}
      {item.state === 'confirming' ? <p role="status">Sending…</p> : null}
      {settled === undefined ? null : <p role="status">{settled}</p>}
      {item.state === 'failed' ? (
        <>
          <p role="alert" className="field-error">{item.message ?? 'That did not go through.'}</p>
          {retry === undefined || (retry === 'confirm' && (item.localOnly || item.needsDetail)) ? null
            : <div className="actions" role="group" aria-label="Try this action again"><button type="button" className="btn" disabled={!canAct} onClick={() => onRespond(retry)}>{retry === 'cancel' ? 'Try cancelling again' : 'Try again'}</button></div>}
        </>
      ) : null}
    </li>
  )
}

function ThreadFeed({ messages, confirmations, working, steps, idle, now, canAct, conversationLabel, pendingLabel, showSteps, onRespond }: {
  messages: readonly SupervisorMessage[]; confirmations: readonly SupervisorConfirmation[]; working: boolean; steps: readonly SupervisorStep[] | undefined
  idle: string; now: number; canAct: boolean; conversationLabel: string; pendingLabel: string; showSteps: boolean; onRespond: (id: string, d: 'confirm' | 'cancel') => void
}): ReactElement {
  const cards = splitCards(confirmations)
  const active = liveSteps(steps, messages)
  const rows: (SupervisorMessage | SupervisorStep[])[] = []
  for (const item of threadTimeline(withRecords(messages, cards.records), showSteps ? steps ?? [] : [])) {
    const last = rows.at(-1)
    if ('role' in item) rows.push(item)
    else if (Array.isArray(last)) last.push(item)
    else rows.push([item])
  }
  return (
    <>
      <ol className="blocks" aria-label={conversationLabel}>{rows.map(row => {
        if (!Array.isArray(row)) return <ThreadMessage key={row.id} message={row} now={now} />
        const failures = row.filter(s => s.state === 'error').length
        return <li key={`steps:${row[0]!.id}`} className="block">
          <details className="thread-progress">
            <summary>{row.length} {row.length === 1 ? 'step' : 'steps'}{failures ? ` · ${failures} failed` : ''}</summary>
            <ol className="live-steps__list" aria-label="Steps">
              {row.map(s => <li key={s.id} className={`live-step live-step--${s.kind}`} data-state={s.state}>{s.kind === 'tool' ? <span className="live-step__mark" aria-hidden="true">{STEP_MARK[s.state]}</span> : null}<span>{s.text}</span></li>)}
            </ol>
          </details>
        </li>
      })}</ol>
      {cards.open.length === 0 ? null : <ul className="pending" aria-label={pendingLabel}>{cards.open.map(i => <ConfirmationCard key={i.id} item={i} canAct={canAct} onRespond={d => onRespond(i.id, d)} />)}</ul>}
      {showSteps && (working || active.length > 0) ? (
        <div role="status" aria-live="polite" className="live-steps">
          <p className="working-line">{stepPhrase(active, messages.findLast(m => m.role === 'user')?.at) ?? idle}</p>
        </div>
      ) : null}
    </>
  )
}

export function AutopilotThreadBody(): ReactElement {
  const { autopilotThread: t, connection } = useHubState()
  const now = useNow()
  const { controller } = useServices()
  const live = connection.state === 'live'
  const list = useRef<HTMLDivElement>(null)
  const follow = useFollowScroll(list, t.phase === 'ready', [t.messages, t.confirmations, t.working, t.steps])
  return (
    <div ref={list} aria-label="Autopilot thread" role="region">
      <p className="summary">{AUTOPILOT_THREAD_NOTE}</p>
      {t.phase === 'loading' || t.phase === 'idle' ? <p role="status" aria-busy="true">Opening the Autopilot thread…</p> : null}
      {t.phase === 'error' ? <ErrorBanner message={`Could not open the Autopilot thread: ${t.error ?? 'unknown error'}`} disabled={!live} onRetry={() => { void controller.autopilotThreadOpen() }} /> : null}
      {t.phase === 'ready' && t.messages.length === 0 && t.confirmations.length === 0 ? <p className="empty">Nothing yet.</p> : null}
      <ThreadFeed messages={t.messages} confirmations={t.confirmations} working={t.working === true} steps={t.steps} idle="Autopilot is working…" now={now} canAct={live} conversationLabel="Autopilot conversation" pendingLabel="Autopilot actions" showSteps onRespond={(id, d) => { void controller.autopilotThreadRespond(id, d) }} />
      <JumpToLatest visible={follow.away} onJump={follow.toBottom} />
    </div>
  )
}

export function XerxesTab(): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller, drafts, voice } = useServices()
  const { supervisor, supervisorConfig: config } = state
  const unconfigured = config.status === 'unconfigured'
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [threadView, setThreadView] = useState(false)
  const [stopping, setStopping] = useState(false)
  const threadAvailable = autopilotThreadAvailable(state)
  const showThread = threadAvailable && threadView
  const threadPending = autopilotPendingCount(state)
  const [text, setText] = useState(() => drafts.get('supervisor'))
  const [fromVoice, setFromVoice] = useState(false)
  const live = state.connection.state === 'live'
  const conversation = useRef<HTMLDivElement>(null)
  const started = supervisor.messages.length > 0 || supervisor.confirmations.length > 0
  const follow = useFollowScroll(conversation, supervisor.phase === 'ready' && !showThread && started, [supervisor.messages, supervisor.confirmations, supervisor.working, supervisor.steps, showThread])
  const latest = useRef(text)
  const sending = useRef(false)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const pending = useRef<{ readonly text: string; readonly id: string } | undefined>(undefined)
  const [dismissedError, setDismissedError] = useState<string | undefined>(undefined)
  const errorId = useId()

  useAutoGrow(inputRef, text)

  const update = (value: string): void => {
    latest.current = value; setText(value); drafts.set('supervisor', value)
    if (pending.current !== undefined && pending.current.text !== value.trim()) pending.current = undefined
    if (supervisor.error !== undefined) setDismissedError(supervisor.error)
  }
  const send = async (overrideText?: string): Promise<void> => {
    const raw = overrideText ?? latest.current
    const sent = raw.trim()
    if (sending.current || sent === '' || supervisor.busy || !live || unconfigured) return
    sending.current = true; setDismissedError(undefined)
    try {
      const voiceSend = overrideText === undefined && fromVoice
      if (voiceSend) await voice?.armReply?.(true)
      if (pending.current === undefined || pending.current.text !== sent) pending.current = { text: sent, id: newCommandId() }
      const ok = await controller.supervisorSend(sent, voiceSend ? 'voice' : 'text', pending.current.id)
      if (ok) {
        pending.current = undefined
        if (overrideText === undefined) {
          const rest = remainingAfterSend(latest.current, raw)
          latest.current = rest; setText(rest)
          if (rest === '') drafts.clear('supervisor'); else drafts.set('supervisor', rest)
          setFromVoice(false)
        }
      } else if (voiceSend) void voice?.armReply?.(false)
    } finally { sending.current = false }
  }
  const stopSupervisor = async (): Promise<void> => {
    if (stopping || !live) return
    setStopping(true); try { await controller.supervisorCancel() } finally { setStopping(false) }
  }
  const shownError = supervisor.error !== undefined && supervisor.error !== dismissedError && !supervisor.busy ? supervisor.error : undefined
  const empty = text.trim() === ''
  const model = config.config === undefined ? '' : `${config.config.model} · ${config.config.effort ?? 'default effort'}`
  const subtitle = showThread ? 'Autopilot thread' : supervisor.working === true ? <span className="shine">Working</span> : model
  const toggleThread = (): void => { const next = !threadView; setThreadView(next); if (next) void controller.autopilotThreadOpen() }

  return (
    <section className="xerxes-page" aria-labelledby="xerxes-title">
      <header className="bar">
        <BackButton fallback={{ name: 'inbox' }} />
        <div className="bar-text">
          <h1 id="xerxes-title" className="bar-title bar-mark">Xerxes</h1>
          {subtitle === '' ? null : <p className="bar-sub" role="status">{subtitle}</p>}
        </div>
        {threadAvailable ? (
          <button type="button" className="icon-btn" aria-pressed={showThread} aria-label={showThread ? 'Back to chat' : threadPending > 0 ? `Autopilot thread, ${pendingBadgeLabel(threadPending)}` : 'Autopilot thread'} onClick={toggleThread}>
            <Glyph name={showThread ? 'chat' : 'auto'} />{threadPending > 0 && !showThread ? <span className="icon-count" aria-hidden="true">{threadPending}</span> : null}
          </button>
        ) : null}
        {supervisor.phase === 'unsupported' ? null : <button type="button" className="icon-btn" aria-haspopup="dialog" aria-label="Xerxes settings" onClick={() => setSettingsOpen(true)}><Glyph name="tune" /></button>}
      </header>
      {settingsOpen ? (
        <Sheet title="Xerxes settings" onClose={() => setSettingsOpen(false)}>
          <XerxesSettingsRows />
        </Sheet>
      ) : null}
      {supervisor.phase === 'unsupported' ? (
        <div role="status" className="empty-state">
          <h2>{SUPERVISOR_UNAVAILABLE}</h2>
          <p>Xerxes watches every workspace for you and proposes actions you confirm. This Hub does not offer it.</p>
          <p className="block-meta">Everything else works without it.</p>
        </div>
      ) : supervisor.phase === 'error' ? (
        <ErrorBanner message={`Could not open the supervisor: ${supervisor.error ?? 'unknown error'}`} onRetry={() => { void controller.supervisorOpen() }} />
      ) : (
        <>
          {showThread ? <AutopilotThreadBody /> : (
            <>
              {supervisor.phase === 'loading' || supervisor.phase === 'idle' ? <p role="status" aria-busy="true">{live ? 'Opening…' : 'Waiting for connection…'}</p> : null}
              <div ref={conversation} className="xerxes-body">
                {supervisor.messages.length === 0 && supervisor.phase === 'ready' && !unconfigured ? (
                  <div className="xerxes-hero">
                    <span className="xerxes-hero-logo" aria-hidden="true" />
                    <h2>Ask Xerxes across every workspace</h2>
                    <p>Monitor, steer, or start tasks across connected machines. Risky actions always wait for your Confirm.</p>
                    <div className="prompt-chips" role="group" aria-label="Suggested prompts">
                      {QUICK_PROMPTS.map(p => <button key={p} type="button" className="btn prompt-chip" disabled={!live || supervisor.busy} onClick={() => { void send(p) }}><span>{p}</span><span className="prompt-arrow" aria-hidden="true">↗</span></button>)}
                    </div>
                  </div>
                ) : null}
                <ThreadFeed messages={supervisor.messages} confirmations={supervisor.confirmations} working={supervisor.working === true} steps={supervisor.steps} idle="Xerxes is thinking…" now={now} canAct={live} conversationLabel="Conversation" pendingLabel="Waiting for your confirmation" showSteps={supervisor.phase === 'ready'} onRespond={(id, d) => { void controller.supervisorRespond(id, d) }} />
                <JumpToLatest visible={follow.away} onJump={follow.toBottom} />
              </div>
              {shownError !== undefined && supervisor.phase === 'ready' ? <p id={errorId} role="alert" className="field-error">{shownError}</p> : null}
              {unconfigured ? null : <VoiceStatus voice={voice} />}
              {unconfigured ? null : <form className="composer" data-mode="supervisor" aria-label="Message to Xerxes" onSubmit={e => { e.preventDefault(); void send() }}>
                <div className="composer-bar">
                  <label className="field composer-field">
                    <span className="visually-hidden">Message to Xerxes</span>
                    <textarea ref={inputRef} rows={1} value={text} placeholder="Ask Xerxes…" disabled={supervisor.phase !== 'ready'} aria-invalid={shownError !== undefined ? true : undefined} aria-describedby={shownError !== undefined ? errorId : undefined} onChange={e => { update(e.target.value); setFromVoice(false) }} onKeyDown={e => onCtrlEnter(e, () => { void send() })} />
                  </label>
                  <div className="composer-submit">
                    {/* Stop keeps its own place, so a second tap on Send can never stop Xerxes. */}
                    {supervisor.working === true ? <button type="button" className="btn composer-disc composer-stop" disabled={!live || stopping} onClick={() => { void stopSupervisor() }}><Glyph name="stop" /><span className="visually-hidden">{stopping ? 'Stopping…' : 'Stop'}</span></button> : null}
                    <TalkButton voice={voice} onTranscript={s => { update(withTranscript(latest.current, s)); setFromVoice(true) }} />
                    {empty ? <ComposerVoiceButton /> : (
                      <button type="submit" className="btn btn-primary composer-disc" disabled={supervisor.phase !== 'ready' || !live || supervisor.busy}><Glyph name="up" /><span className="visually-hidden">{supervisor.busy ? 'Sending…' : 'Send'}</span></button>
                    )}
                  </div>
                </div>
              </form>}
            </>
          )}
          {unconfigured ? (
            <div className="empty-state" role="status">
              <span className="xerxes-hero-logo" aria-hidden="true" />
              <h2>Choose a model to start</h2>
              <p>{config.canEdit ? 'Xerxes needs a model before it can answer you.' : 'Xerxes needs a model before it can answer. The Hub owner chooses it under You, then Model.'}</p>
              {config.canEdit ? <AppLink route={{ name: 'model' }} className="btn btn-primary">Choose a model</AppLink> : null}
            </div>
          ) : null}
        </>
      )}
    </section>
  )
}
