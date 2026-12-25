// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useMemo, useState, type ReactElement } from 'react'
import { showsAgentChoices } from './agentChoices.js'
import { AgentOrb } from './AgentOrb.js'
import { agentKindLabel } from './AgentRoster.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { desktopError } from './desktopRpc.js'
import { elapsedOf } from './duration.js'
import { Icon } from './Icon.js'
import { modelName } from './modelSources.js'
import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'
import { store } from './store.js'
import type { AgentMember } from './types.js'
import { SimurghSprite, XerxesStatusMark, resolveSimurghRole } from './XerxesSprites.js'

type Tone = 'working' | 'done' | 'failed' | 'stopped'
type Row = { readonly member: AgentMember; readonly tone: Tone }
type Phase = { readonly name: string; readonly rows: readonly Row[] }

const ROWS = 8, DENSE_AT = 60, PAGE = 200
const ORDER: Record<Tone, number> = { working: 0, failed: 1, stopped: 2, done: 3 }
const WORD: Record<Tone, string> = { working: 'Working', done: 'Done', failed: 'Failed', stopped: 'Stopped' }
const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`
const uses = (n: number | undefined) => (n ? plural(n, 'tool use') : '')

export const memberTone = (s: string): Tone =>
  /^(working|running|acting|queued|pending|starting)$/.test(s) ? 'working' : /^(failed|error|timeout)$/.test(s) ? 'failed' : /^(cancelled|canceled|stopped|interrupted)$/.test(s) ? 'stopped' : 'done'
export const tokensLabel = (t: number | undefined, unit = 'tokens'): string =>
  !t ? '' : t >= 1_000_000 ? `${(t / 1_000_000).toFixed(1)}M ${unit}` : t >= 1_000 ? `${(t / 1_000).toFixed(1)}K ${unit}` : `${t} ${unit}`

const counts = (rows: readonly Row[]): Record<Tone, number> => rows.reduce((o, r) => { o[r.tone]++; return o }, { working: 0, done: 0, failed: 0, stopped: 0 })

function phasesOf(rows: readonly Row[]): Phase[] {
  const buckets = new Map<string, Row[]>()
  for (const r of rows) { const k = r.member.group?.phase ?? '', b = buckets.get(k); if (b) b.push(r); else buckets.set(k, [r]) }
  return [...buckets.entries()].map(([name, list]) => ({ name, rows: list.slice().sort((a, b) => ORDER[a.tone] - ORDER[b.tone]) }))
}

// The runtime heads a local agent's reply with a note for the cloud model; a person gets the reply and how much of it was sent.
const SENT_NOTE = /^\[(?:Reply of local agent \S+, which read private data: (?:the first )?(\d+)(?: of (\d+))? bytes go to the cloud model[^\]]*|Local agent \S+ read private data and has sent all it may[^\]]*)\]\n?/
export function agentReply(summary: string): { readonly text: string; readonly sent: string } {
  const note = SENT_NOTE.exec(summary)
  if (!note) return { text: summary, sent: '' }
  const [, sent, all] = note
  return { text: summary.slice(note[0].length), sent: sent === undefined ? 'This reply stayed on this computer.' : `Sent to the cloud: ${all === undefined ? 'this reply' : 'the start of this reply'}, ${Number(sent).toLocaleString('en-US')} bytes, and the names of the files it used.` }
}

const shownModel = (id: string): string => (showsAgentChoices() ? id.split('/').pop() || id : modelName(id))

function AgentBranch({ row: { member: m, tone }, now, open }: { row: Row; now: number; open: (id: string) => void }): ReactElement {
  const [opened, setOpened] = useState(false), kind = showsAgentChoices() ? agentKindLabel(m) : m.model ? modelName(m.model) : '', reply = agentReply(m.summary ?? ''), recent = m.recentTools ?? [], id = m.runtimeId || m.key
  const time = m.startedAt === undefined ? '' : elapsedOf(Math.max(0, ((m.finishedAt ?? now) - m.startedAt) / 1_000))
  const stats = [uses(m.toolUses), tokensLabel(m.tokens), time].filter(Boolean).join(' · ')
  const hidden = Math.max(0, (m.toolUses ?? recent.length) - (opened ? recent.length : 1))
  return <li className="acard__node" data-tone={tone}>
    <button type="button" className="acard__row" data-tone={tone} onClick={() => open(id)} aria-label={`Inspect agent: ${m.title}`}>
      <span className="acard__glyph" aria-hidden="true">{tone === 'working' ? <SimurghSprite role={resolveSimurghRole(m.title, m.baseAgent)} state="working" size={16} animate /> : tone === 'done' ? <Icon name="check" size={12} /> : tone === 'failed' ? <Icon name="close" size={11} /> : <span className="acard__dash" />}</span>
      <span className="acard__t">{m.title}</span>{kind && <span className="acard__kind">{kind}</span>}<span className="acard__stats">{stats}</span>
    </button>
    <div className="acard__trail">
      <span className="acard__elbow" aria-hidden="true">⎿</span>
      {tone === 'working' && <span className="acard__act">{m.activity ?? (recent.at(-1) || 'Starting')}</span>}
      {(tone === 'done' || tone === 'stopped') && <span className="acard__outcome">{WORD[tone]}{stats ? ` (${stats})` : ''}</span>}
      {tone === 'failed' && <><span className="acard__outcome acard__outcome--failed">Failed:</span><span className="acard__error" title={m.error}>{m.error?.split('\n')[0] ?? 'the agent ended with an error'}</span></>}
      {!opened && recent.length > 1 && hidden > 0 && <button type="button" className="acard__more-tools" aria-expanded={false} onClick={() => setOpened(true)}>+{hidden} more tool use{hidden === 1 ? '' : 's'}</button>}
      {opened && hidden > 0 && <button type="button" className="acard__more-tools" onClick={() => open(id)}>{hidden} earlier in its activity</button>}
      {opened && <button type="button" className="acard__more-tools" aria-expanded onClick={() => setOpened(false)}>Hide</button>}
    </div>
    {tone === 'done' && reply.text && <p className="acard__summary">{reply.text}</p>}
    {tone === 'done' && reply.sent && <p className="acard__sent">{reply.sent}</p>}
    {opened && <ol className="acard__tools">{recent.map((line, i) => <li key={i}>{line}</li>)}</ol>}
  </li>
}

function PhaseSection({ phase, index, total, now, open, expanded, onExpand }: {
  phase: Phase; index: number; total: number; now: number; open: (id: string) => void; expanded: boolean; onExpand: () => void
}): ReactElement {
  const tally = counts(phase.rows), dense = phase.rows.length >= DENSE_AT, [page, setPage] = useState(1)
  const state: Tone = tally.working ? 'working' : tally.failed ? 'failed' : 'done'
  const listed = expanded ? phase.rows.slice(0, page * PAGE) : dense ? [...phase.rows.filter(r => r.tone === 'working').slice(0, ROWS), ...phase.rows.filter(r => r.tone === 'failed').slice(0, ROWS)] : phase.rows.slice(0, ROWS)
  const hidden = phase.rows.length - listed.length
  return <div className="acard__phase" data-state={state}>
    {(phase.name || total > 1) && <div className="acard__phasehead">
      <span className="acard__phaseicon" aria-hidden="true">{state === 'working' ? <XerxesStatusMark state="working" size={14} live /> : <Icon name={state === 'failed' ? 'close' : 'check'} size={state === 'failed' ? 10 : 11} />}</span>
      <span className="acard__phasename">{phase.name || `Batch ${index + 1}`}</span>
      <span className="acard__phasemeta">{plural(phase.rows.length, 'agent')}{tally.working > 0 && ` · ${tally.working} running`}{tally.done > 0 && ` · ${tally.done} done`}{tally.failed > 0 && ` · ${tally.failed} failed`}</span>
    </div>}
    {dense && !expanded && <div className="acard__grid" role="list" aria-label={`${phase.rows.length} agents`}>{phase.rows.map(({ member: m, tone }) => <span key={m.key} role="listitem" className="acard__dot-item"><button type="button" className="acard__dot" data-tone={tone} title={`${m.title} · ${WORD[tone]}${m.activity && tone === 'working' ? ` · ${m.activity}` : ''}`} aria-label={`${m.title}: ${WORD[tone]}`} onClick={() => open(m.runtimeId || m.key)} /></span>)}</div>}
    {listed.length > 0 && <ul className="acard__tree">{listed.map(r => <AgentBranch key={r.member.key} row={r} now={now} open={open} />)}</ul>}
    {(hidden > 0 || expanded) && <div className="acard__more">
      {!expanded && hidden > 0 && <button type="button" onClick={onExpand}>Show all {phase.rows.length}</button>}
      {expanded && phase.rows.length > page * PAGE && <button type="button" onClick={() => setPage(v => v + 1)}>Show {Math.min(PAGE, phase.rows.length - page * PAGE)} more</button>}
      {expanded && <button type="button" onClick={onExpand}>Show fewer</button>}
    </div>}
  </div>
}

export function AgentsCard({ members }: { members: readonly AgentMember[] }): ReactElement {
  const navigate = useDesktopNavigation()
  const [open, setOpen] = useState(true), [expanded, setExpanded] = useState<ReadonlySet<string>>(() => new Set()), [now, setNow] = useState(() => Date.now())
  const rows = useMemo(() => members.map(member => ({ member, tone: memberTone(member.status) })), [members])
  const tally = counts(rows), phases = useMemo(() => phasesOf(rows), [rows])
  useEffect(() => {
    if (tally.working <= 0) return
    const tick = () => { if (!pageIsInactive()) setNow(Date.now()) }
    const timer = setInterval(tick, 1_000), unsub = subscribePerfPaused(tick)
    return () => { clearInterval(timer); unsub() }
  }, [tally.working > 0])
  const label = members.find(m => m.group?.label)?.group?.label, costed = members.find(m => m.group?.costUsd !== undefined)?.group
  const starts = members.map(m => m.startedAt).filter((v): v is number => v !== undefined), first = starts.length ? Math.min(...starts) : undefined
  const last = tally.working ? now : Math.max(0, ...members.map(m => m.finishedAt ?? 0)), elapsed = first !== undefined && last > first ? elapsedOf((last - first) / 1_000) : ''
  const models = [...new Set(members.map(m => m.model).filter((m): m is string => Boolean(m)))]
  const n = members.length, state: 'working' | 'failed' | 'done' = tally.working ? 'working' : tally.failed ? 'failed' : 'done'
  const sub = [
    label ? plural(n, 'agent') : '', phases.length > 1 ? `${phases.length} phases` : '',
    models.length > 0 && models.length <= 3 ? models.map(shownModel).join(', ') : models.length > 3 ? `${models.length} models` : '',
    uses(members.reduce((s, m) => s + (m.toolUses ?? 0), 0)), tokensLabel(members.reduce((s, m) => s + (m.tokens ?? 0), 0)),
    costed?.costUsd !== undefined ? `${costed.costPartial ? 'at least ' : ''}$${costed.costUsd < 0.01 ? costed.costUsd.toFixed(4) : costed.costUsd.toFixed(2)}` : '',
  ].filter(Boolean).join(' · ')
  return <section className="acard" data-state={state} aria-label={label ? `Workflow: ${label}` : 'Subagents'}>
    <button type="button" className="acard__head" onClick={() => setOpen(v => !v)} aria-expanded={open}>
      <span className="acard__icon"><AgentOrb size={20} state={state} live={state === 'working'} /></span>
      <span className="acard__heading"><span className="acard__title">{label ?? (tally.working ? `Running ${plural(n, 'agent')}…` : `${plural(n, 'agent')} finished`)}</span>{sub && <span className="acard__sub">{sub}</span>}</span>
      <span className="acard__counts">{(['working', 'done', 'failed', 'stopped'] as const).map(t => tally[t] > 0 && <span key={t} data-tone={t}>{tally[t]} {t}</span>)}{elapsed && <span className="acard__clock">{elapsed}</span>}</span>
      <span className={`acard__chev${open ? ' is-open' : ''}`}><Icon name="caretDown" size={12} /></span>
    </button>
    <div className="acard__progress" role="progressbar" aria-label="Subagents finished" aria-valuemin={0} aria-valuemax={n} aria-valuenow={n - tally.working}>{(['done', 'failed', 'stopped', 'working'] as const).map(t => tally[t] > 0 && <span key={t} data-tone={t} style={{ flexGrow: tally[t] }} />)}</div>
    {open && phases.map((phase, i) => <PhaseSection key={phase.name || `batch-${i}`} phase={phase} index={i} total={phases.length} now={now} open={id => navigate('activity', id)} expanded={expanded.has(phase.name)} onExpand={() => setExpanded(cur => { const next = new Set(cur); if (next.has(phase.name)) next.delete(phase.name); else next.add(phase.name); return next })} />)}
    <footer className="acard__foot"><button type="button" onClick={() => navigate('activity')}>Open in Activity</button>{tally.working > 0 && <StopAllAgents />}</footer>
  </section>
}

function StopAllAgents(): ReactElement {
  const [armed, setArmed] = useState(false), [busy, setBusy] = useState(false), [notice, setNotice] = useState('')
  const stop = async () => {
    if (!armed) { setArmed(true); return }
    setBusy(true)
    try { setNotice(await store.stopAllAgents()) } catch (err) { setNotice(desktopError(err)) } finally { setBusy(false); setArmed(false) }
  }
  return <>
    <span className="acard__stopgroup" onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setArmed(false) }}>
      <button type="button" className={`acard__stopall${armed ? ' btn--danger' : ''}`} disabled={busy} onClick={() => void stop()}>{armed ? 'Confirm: stop all agents' : 'Stop all agents'}</button>
      {armed && <button type="button" className="acard__stopcancel" disabled={busy} onClick={() => setArmed(false)}>Cancel</button>}
    </span>
    {notice && <span className="acard__notice" role="status">{notice}</span>}
  </>
}
