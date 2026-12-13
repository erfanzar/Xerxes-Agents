// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import { agentKindLabel, agentState } from './AgentRoster.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import type { DiffFile, SessionRow } from './types.js'

const VISIBLE = 6, NEEDS_EYES = new Set(['working', 'waiting', 'failed'])
const byUrgency = (a: SessionRow, b: SessionRow): number => agentState(a.status).priority - agentState(b.status).priority
const ROLE_ICONS: readonly [RegExp, T3IconName][] = [
  [/(research|explor|search|investigat|study|read|audit)/, 'compass'],
  [/(verif|test|check|review|lint|qa|guard|security)/, 'shieldCheck'],
  [/(plan|architect|design|strateg)/, 'sparkles'],
  [/(monitor|watch|stall)/, 'activity'],
  [/(swarm|coord|orchestr|immortal)/, 'network'],
]
const railAgentRoleIcon = (row: SessionRow): T3IconName => {
  const s = `${row.title} ${row.agentDetails?.baseAgent ?? ''}`.toLowerCase()
  return ROLE_ICONS.find(([re]) => re.test(s))?.[1] ?? 'bot'
}

function AgentRailRow({ row, onInspect }: { row: SessionRow; onInspect: (id: string) => void }): ReactElement {
  const state = agentState(row.status), kind = agentKindLabel(row.agentDetails)
  return <button className="railrow" data-kind="agent" data-state={state.tone} onClick={() => onInspect(row.id)} title={`Inspect ${row.title}${kind ? ` (${kind})` : ''}`}>
    <span className="railrow__ico" aria-hidden="true"><T3Icon name={railAgentRoleIcon(row)} size={14} /></span>
    <span className="railrow__name agentname agentname--stack"><span className="agentname__t">{row.title}</span>{kind && <span className="agentname__kind">({kind})</span>}</span>
    <span className="railrow__meta">{state.label.toLowerCase()}</span>
  </button>
}

function MoreToggle({ total, shown, expanded, setExpanded }: { total: number; shown: number; expanded: boolean; setExpanded: (v: boolean) => void }): ReactElement {
  return <>
    {total > shown && <button className="raillist__more" aria-expanded={false} onClick={() => setExpanded(true)}>{total - shown} more<T3Icon name="chevronDown" size={12} /></button>}
    {expanded && total > VISIBLE && <button className="raillist__more" aria-expanded onClick={() => setExpanded(false)}>Show fewer</button>}
  </>
}

export function RailAgents({ rows, onInspect }: { rows: readonly SessionRow[]; onInspect: (id: string) => void }): ReactElement | null {
  const [expanded, setExpanded] = useState(false)
  if (rows.length === 0) return null
  const ordered = [...rows].sort(byUrgency), live = ordered.filter(r => NEEDS_EYES.has(agentState(r.status).tone)), finished = ordered.filter(r => !NEEDS_EYES.has(agentState(r.status).tone))
  const shown = expanded ? ordered : [...live, ...finished.slice(0, Math.max(0, VISIBLE - live.length))]
  const working = ordered.filter(r => agentState(r.status).tone === 'working').length, failed = ordered.filter(r => agentState(r.status).tone === 'failed').length
  return <section className="railcard" aria-label="Agents">
    <header className="railcard__head"><span className="railcard__title">Agents</span><span className="railcard__meta">{[working ? `${working} working` : '', failed ? `${failed} failed` : '', rows.length].filter(Boolean).join(' · ')}</span></header>
    {shown.map(row => <AgentRailRow key={row.id} row={row} onInspect={onInspect} />)}
    <MoreToggle total={ordered.length} shown={shown.length} expanded={expanded} setExpanded={setExpanded} />
  </section>
}

interface WorkflowRun { readonly id: string; readonly label: string; readonly phases: readonly { readonly name: string; readonly rows: readonly SessionRow[] }[]; readonly rows: readonly SessionRow[] }

export function workflowRuns(rows: readonly SessionRow[]): WorkflowRun[] {
  const runs = new Map<string, { label: string; phases: Map<string, SessionRow[]>; rows: SessionRow[] }>()
  for (const row of rows) {
    const g = row.agentDetails?.group
    if (!g) continue
    let run = runs.get(g.id)
    if (!run) { run = { label: g.label ?? 'Workflow', phases: new Map(), rows: [] }; runs.set(g.id, run) }
    run.rows.push(row)
    const phase = g.phase ?? '', b = run.phases.get(phase) ?? []
    b.push(row); run.phases.set(phase, b)
  }
  return [...runs.entries()].map(([id, r]) => ({ id, label: r.label, rows: r.rows, phases: [...r.phases.entries()].map(([name, pr]) => ({ name, rows: pr })) })).reverse()
}

export function RailWorkflows({ rows, onInspect }: { rows: readonly SessionRow[]; onInspect: (id: string) => void }): ReactElement | null {
  const runs = workflowRuns(rows), [toggled, setToggled] = useState<ReadonlySet<string>>(() => new Set())
  if (runs.length === 0) return null
  return <section className="railcard" aria-label="Workflows">
    <header className="railcard__head"><span className="railcard__title">Workflows</span><span className="railcard__meta">{runs.length}</span></header>
    {runs.map(run => {
      const tones = run.rows.map(r => agentState(r.status).tone)
      const working = tones.filter(t => t === 'working').length, failed = tones.filter(t => t === 'failed').length, done = tones.filter(t => t === 'done').length
      const open = toggled.has(run.id) ? working === 0 : working > 0
      return <div className="railflow" key={run.id} data-state={working ? 'working' : failed ? 'failed' : 'done'}>
        <button className="railflow__head" aria-expanded={open} onClick={() => setToggled(cur => { const next = new Set(cur); if (next.has(run.id)) next.delete(run.id); else next.add(run.id); return next })}>
          <span className="railflow__text"><span className="railflow__name">{run.label}</span><span className="railrow__meta">{[working ? `${working} working` : '', done ? `${done} done` : '', failed ? `${failed} failed` : ''].filter(Boolean).join(' · ')}</span></span>
          <T3Icon name="chevronRight" size={12} />
        </button>
        {open && run.phases.map(phase => <div className="railflow__phase" key={phase.name || 'agents'}>
          {(phase.name || run.phases.length > 1) && <div className="railflow__phasename">{phase.name || 'Agents'} <span>{phase.rows.length}</span></div>}
          {[...phase.rows].sort(byUrgency).slice(0, 12).map(row => <AgentRailRow key={row.id} row={row} onInspect={onInspect} />)}
          {phase.rows.length > 12 && <div className="railflow__rest">{phase.rows.length - 12} more in this phase</div>}
        </div>)}
      </div>
    })}
  </section>
}

export function RailFiles({ files, onOpen }: { files: readonly DiffFile[]; onOpen: (path: string) => void }): ReactElement | null {
  const [expanded, setExpanded] = useState(false)
  if (files.length === 0) return null
  const ordered = [...files].sort((a, b) => (b.adds + b.dels) - (a.adds + a.dels)), shown = expanded ? ordered : ordered.slice(0, VISIBLE)
  const adds = files.reduce((s, f) => s + f.adds, 0), dels = files.reduce((s, f) => s + f.dels, 0)
  return <section className="railcard" aria-label="Files this task changed">
    <header className="railcard__head"><span className="railcard__title">Touched</span><span className="railcard__meta">{files.length} file{files.length === 1 ? '' : 's'} · +{adds} −{dels}</span></header>
    {shown.map(file => {
      const segs = file.path.split('/'), name = segs.at(-1) ?? file.path, parent = segs.length > 1 ? segs.at(-2) : undefined
      return <button className="railrow" data-kind="file" key={file.path} onClick={() => onOpen(file.path)} title={`${file.path} — show this file's edits`} aria-label={`${file.path}, ${file.adds} added, ${file.dels} removed — show this file's edits`}>
        <span className="railrow__ico" aria-hidden="true"><T3Icon name="fileText" size={13} /></span>
        <span className="railrow__name railrow__name--path">{parent && <span className="railrow__dir">{parent}/</span>}{name}</span>
        <span className="railrow__adds">+{file.adds}</span><span className="railrow__dels">−{file.dels}</span>
      </button>
    })}
    <MoreToggle total={ordered.length} shown={shown.length} expanded={expanded} setExpanded={setExpanded} />
  </section>
}
