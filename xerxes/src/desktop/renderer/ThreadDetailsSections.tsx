// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement, type ReactNode } from 'react'
import type { MachineStats } from '../../runtime/machineStats.js'
import type { ScmComparison } from '../../workspace/gitScm.js'
import type { PullRequest, PullRequestList } from '../../workspace/pullRequests.js'
import { agentState } from './AgentRoster.js'
import { openExternalLink } from './chatLinks.js'
import { desktopCall, desktopError, type RpcRecord } from './desktopRpc.js'
import { pageIsInactive } from './pageVisibility.js'
import { store, type Snapshot } from './store.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import type { SessionRow } from './types.js'

export interface DaemonRead<T> { readonly value?: T; readonly error?: string }

/** Reads one daemon method for the shown thread: after each turn, on window focus, and every `everyMs` when set. */
export function useDaemonRead<T>(snap: Snapshot, method: string, parse: (result: RpcRecord) => T, everyMs?: number): DaemonRead<T> {
  const [read, setRead] = useState<DaemonRead<T>>({})
  const { cwd, sessionKey, connection, branch } = snap, edits = snap.changes.length
  const waiting = snap.turnActive && everyMs === undefined
  useEffect(() => { setRead({}) }, [cwd, sessionKey])
  useEffect(() => {
    if (!cwd || connection !== 'online' || waiting) return
    let live = true, busy = false
    const run = async (): Promise<void> => {
      if (busy) return
      busy = true
      try { const value = parse(await desktopCall(window.xerxes, sessionKey, method, {})); if (live) setRead({ value }) }
      catch (error) {
        const message = desktopError(error)
        // An older daemon simply lacks the section.
        if (live) setRead(/unknown (?:git )?method/i.test(message) ? {} : { error: message })
      } finally { busy = false }
    }
    const refresh = (): void => { if (!pageIsInactive()) void run() }
    void run()
    window.addEventListener('focus', refresh)
    const timer = everyMs === undefined ? undefined : setInterval(refresh, everyMs)
    return () => { live = false; window.removeEventListener('focus', refresh); clearInterval(timer) }
  }, [cwd, sessionKey, connection, branch, edits, waiting, method, parse, everyMs])
  return read
}

export const comparisonOf = (result: RpcRecord): ScmComparison | null => (result.comparison as ScmComparison | null | undefined) ?? null
export const pullsOf = (result: RpcRecord): PullRequestList | null =>
  result.available === true && Array.isArray(result.pulls) ? { pulls: result.pulls as PullRequest[], has_more: result.has_more === true } : null
export const machineOf = (result: RpcRecord): MachineStats | null => (result.memory ? result as unknown as MachineStats : null)

export function NavRow({ icon, label, note, meta, chevron = true, onClick, title, selected, pressed }: {
  icon: T3IconName; label: string; note?: string; meta?: ReactNode; chevron?: boolean; onClick: () => void
  title?: string; selected?: boolean; pressed?: boolean
}): ReactElement {
  return <button type="button" className={`t3-drow${selected ? ' is-selected' : ''}`}
    {...(pressed !== undefined ? { 'aria-pressed': pressed } : {})} {...(title !== undefined ? { title } : {})} onClick={onClick}>
    <T3Icon name={icon} size={14} className="t3-drow__ico" />
    <span className="t3-drow__label">{label}{note && <span className="t3-drow__note"> {note}</span>}</span>
    {meta}
    {chevron && <T3Icon name="chevronRight" size={12} className="t3-drow__chev" />}
  </button>
}

function MoreRow({ open, label, onToggle }: { open: boolean; label: string; onToggle: () => void }): ReactElement {
  return <button type="button" className="t3-drow t3-drow--more" aria-expanded={open} onClick={onToggle}>
    <T3Icon name={open ? 'chevronUp' : 'chevronDown'} size={14} className="t3-drow__ico" /><span className="t3-drow__label">{open ? 'Show less' : label}</span>
  </button>
}

const PULLS_SHOWN = 2
const checksIcon = { passed: 'checkCircle', failed: 'alertCircle', pending: 'timer' } as const
const checksLabel = { passed: 'checks passed', failed: 'checks failed', pending: 'checks running', none: 'no checks' } as const

export function PullRequestRows({ read }: { read: DaemonRead<PullRequestList | null> }): ReactElement | null {
  const [open, setOpen] = useState(false), [failure, setFailure] = useState('')
  const problem = failure || read.error
  if (problem) return <p className="t3-dnote" role="status" title={problem}>{failure ? 'Could not open the pull request' : 'Pull requests unavailable'}</p>
  const pulls = read.value?.pulls ?? []
  if (!pulls.length) return null
  const hidden = pulls.length - PULLS_SHOWN
  return <>
    {(open ? pulls : pulls.slice(0, PULLS_SHOWN)).map(pull => (
      <button key={pull.number} type="button" className="t3-drow t3-drow--pull" title={`${pull.title} · ${pull.state} · ${checksLabel[pull.checks]}`}
        aria-label={`Pull request ${pull.number}: ${pull.title}, ${pull.state}, ${checksLabel[pull.checks]}. Opens in the browser`}
        onClick={() => { openExternalLink(pull.url).catch((error: unknown) => setFailure(desktopError(error))) }}>
        <span className="t3-dpull__ico" data-state={pull.state}><T3Icon name="gitPr" size={14} /></span>
        <span className="t3-dpull__main">
          <span className="t3-dpull__title">{pull.title}</span>
          <span className="t3-dpull__meta">#{pull.number}{pull.checks !== 'none' && <span className="t3-dpull__checks" data-checks={pull.checks}><T3Icon name={checksIcon[pull.checks]} size={13} /></span>}</span>
        </span>
      </button>
    ))}
    {hidden > 0 && <MoreRow open={open} label={`Show ${hidden}${read.value?.has_more ? '+' : ''} more`} onToggle={() => setOpen(v => !v)} />}
  </>
}

/** The thread this one branched from, the threads branched from it, and its agents. */
export function LineageSection({ snap, fleet, onAgents, onOpenThread }: {
  snap: Snapshot; fleet: readonly SessionRow[]; onAgents: () => void; onOpenThread: (row: SessionRow) => void
}): ReactElement | null {
  const [open, setOpen] = useState(false)
  const rows = [...new Map([...snap.sessions, ...snap.live].map(row => [row.id, row])).values()].filter(row => row.kind === 'main')
  const parentId = [...snap.live, ...snap.sessions].find(row => row.id === snap.currentId && row.parentId)?.parentId
  const parent = parentId ? rows.find(row => row.id === parentId) : undefined
  const branches = snap.currentId ? rows.filter(row => row.parentId === snap.currentId) : []
  if (!parent && !branches.length && !fleet.length) return null
  const working = fleet.filter(row => agentState(row.status).priority < 2).length
  const thread = (row: SessionRow, icon: T3IconName, relation: string): ReactElement => {
    const { tone, label } = agentState(row.status), known = tone === 'working' || tone === 'waiting' || tone === 'failed'
    return <button key={row.id} type="button" className="t3-drow" title={`${relation}: ${row.title}${known ? ` · ${label}` : ''}`} onClick={() => onOpenThread(row)}>
      <span className="t3-dthread__ico"><T3Icon name={icon} size={14} className="t3-drow__ico" />{known && <span className="t3-dthread__dot" data-tone={tone} />}</span>
      <span className="t3-drow__label">{row.title}</span>
      {(tone === 'failed' || tone === 'waiting') && <span className="t3-drow__meta">{tone === 'failed' ? 'Failed' : 'Needs input'}</span>}
    </button>
  }
  return <section className="t3-dsec" aria-label="Lineage">
    <div className="t3-dsec__head"><h3>Lineage</h3>
      {fleet.length > 0 && <button type="button" className="t3-drow__trailing" title="Open Subagents" aria-label="Open Subagents" onClick={onAgents}><T3Icon name="panelRight" size={14} /></button>}
    </div>
    {parent && thread(parent, 'cornerLeftUp', 'Branched from')}
    {(open ? branches : branches.slice(0, 2)).map(row => thread(row, 'gitBranch', 'Branch of this thread'))}
    {branches.length > 2 && <MoreRow open={open} label={`Show ${branches.length - 2} more`} onToggle={() => setOpen(v => !v)} />}
    {fleet.length > 0 && <NavRow icon="bot" label={working > 0 ? 'Subagents' : 'Previous agents'} meta={<span className="t3-drow__meta">{working > 0 ? `${working} working` : fleet.length}</span>} onClick={onAgents} />}
  </section>
}

export function compactTokens(value: number): string {
  const short = (n: number, unit: string): string => `${n >= 100 ? Math.round(n) : Math.round(n * 10) / 10}${unit}`
  return value >= 999_500 ? short(value / 1e6, 'm') : value >= 1000 ? short(value / 1000, 'k') : String(Math.round(value))
}

/** Memory is counted in 1024s and disks in 1000s, as macOS shows them. */
export function usageLabel({ used, total }: { used: number; total: number }, base: 1000 | 1024): string {
  const size = (bytes: number): string => {
    const gb = bytes / base ** 3
    return gb >= base ? `${(gb / base).toFixed(2)} TB` : `${gb >= 100 ? Math.round(gb) : Math.round(gb * 10) / 10} GB`
  }
  return `${size(used)} / ${size(total)}`
}

function Meter({ label, share, value }: { label: string; share: number; value: string }): ReactElement {
  const percent = Math.max(0, Math.min(100, Math.round(share * 100)))
  return <div className="t3-dmeter">
    <span className="t3-dmeter__label">{label}</span>
    <span className="t3-dmeter__track" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent} aria-valuetext={value}><span className="t3-dmeter__fill" data-full={percent >= 90 || undefined} style={{ width: `${percent}%` }} /></span>
    <span className="t3-dmeter__value">{value}</span>
  </div>
}

export function UsageSections({ tokens, limit, machine }: { tokens: number | null; limit: number | null; machine: MachineStats | null }): ReactElement {
  return <>
    {limit !== null && limit > 0 && <section className="t3-dsec t3-dsec--meters" aria-label="Context usage">
      <Meter label="Context" share={(tokens ?? 0) / limit} value={`${compactTokens(tokens ?? 0)} / ${compactTokens(limit)}`} />
    </section>}
    {machine && <section className="t3-dsec t3-dsec--meters" aria-label="Machine usage">
      {machine.cpu_percent !== null && <Meter label="CPU" share={machine.cpu_percent / 100} value={`${machine.cpu_percent}%`} />}
      <Meter label="Memory" share={machine.memory.used / machine.memory.total} value={usageLabel(machine.memory, 1024)} />
      {machine.disk && <Meter label="Disk" share={machine.disk.used / machine.disk.total} value={usageLabel(machine.disk, 1000)} />}
    </section>}
  </>
}

export const openThread = (row: SessionRow): void => { void store.openSession(row.id, row) }
