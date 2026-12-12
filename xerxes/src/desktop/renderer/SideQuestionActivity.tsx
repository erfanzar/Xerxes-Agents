// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState } from 'react'
import { usePerfPaused } from './pageVisibility.js'
import { T3Icon } from './T3Icons.js'
import { XerxesThinkingMark } from './XerxesSprites.js'
import { formatSideQuestionToolLabel, type SideQuestionToolEvent, type SideQuestionTurn } from './sideQuestionState.js'

type ActivityRow = {
  verb: string
  target: string
  label: string
  status: SideQuestionToolEvent['status']
  count: number
}

/** Preserve the full target and outcome as identity. Distinct paths can share a filename. */
function activityRows(tools: readonly SideQuestionToolEvent[]): ActivityRow[] {
  const groups = new Map<string, ActivityRow>()
  for (const tool of tools) {
    const { verb, target: shortName } = formatSideQuestionToolLabel(tool)
    const target = tool.target?.trim() || ''
    const key = JSON.stringify([tool.name, target, tool.status])
    const row = groups.get(key)
    if (row) row.count++
    else groups.set(key, { verb, target, label: shortName || verb, count: 1, status: tool.status })
  }
  const rows = [...groups.values()]
  const duplicates = rows.filter(row => row.target && rows.some(other =>
    other.target !== row.target && other.label === row.label))
  for (const row of duplicates) row.label = row.target
  return rows
}

function describeActivity(rows: readonly ActivityRow[], total: number): string {
  const failed = rows.reduce((count, row) => count + (row.status === 'error' ? row.count : 0), 0)
  if (failed) return total + (total === 1 ? ' action' : ' actions') + ' · ' + failed + ' failed'
  if (rows.every(row => row.verb === 'Read' && row.target && row.status === 'done')) {
    const files = new Set(rows.map(row => row.target)).size
    return files + (files === 1 ? ' file read' : ' files read') + (total > files ? ' · ' + total + ' reads' : '')
  }
  return total === 1 ? '1 action' : total + ' actions'
}

export function SideQuestionActivity({ turn }: { turn: SideQuestionTurn }) {
  const tools = turn.tools ?? []
  const rows = activityRows(tools)
  const waiting = turn.status === 'streaming' && !turn.answer
  const [expanded, setExpanded] = useState<boolean | null>(null)
  if (!rows.length) return null
  const failed = rows.some(row => row.status === 'error')
  // An explicit choice wins over auto-folding when the first token arrives.
  const open = expanded ?? (waiting || failed)
  return (
    <div className="question-activity" data-failed={failed || undefined}>
      <button type="button" className="question-activity__toggle" aria-expanded={open} onClick={() => setExpanded(!open)}>
        <T3Icon name={failed ? 'alertCircle' : 'layers'} size={15} />
        <span>{describeActivity(rows, tools.length)}</span>
        <T3Icon name={open ? 'chevronUp' : 'chevronDown'} size={14} />
      </button>
      <ul className="question-activity__list" aria-label="Read-only activity" hidden={!open}>
        {rows.map(({ verb, label, target, count, status }, index) => (
          <li key={index} data-status={status} title={target || verb}>
            <T3Icon name={verb === 'Read' ? 'fileText' : verb === 'Grep' || verb === 'Search' ? 'search' : 'wrench'} size={14} />
            <span className="question-activity__name" dir="auto">
              {verb !== 'Read' && label !== verb && <span>{verb} </span>}
              {label}
            </span>
            {count > 1 && <span className="question-activity__count" aria-label={count + ' times'}>×{count}</span>}
            <span className="question-activity__state" role="img" aria-label={status}>
              {status === 'running' ? <XerxesThinkingMark active size={12} /> :
                <T3Icon name={status === 'error' ? 'alertCircle' : 'check'} size={14} />}
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** Keep elapsed updates local to this label, outside the transcript's live region. */
function Elapsed({ start }: { start: number }) {
  const [now, setNow] = useState(Date.now)
  const paused = usePerfPaused()
  useEffect(() => {
    if (paused) return
    setNow(Date.now())
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [paused])
  const seconds = Math.max(0, Math.floor((now - start) / 1000))
  return <span className="question-elapsed" aria-hidden="true">{Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, '0')}</span>
}

export function QuestionProgress({ turn, model, online }: { turn: SideQuestionTurn; model: string; online: boolean }) {
  const active = turn.tools?.findLast(tool => tool.status === 'running')
  const current = active && formatSideQuestionToolLabel(active)
  const action = current?.verb === 'Read' ? 'Reading' :
    current?.verb === 'Find' || current?.verb === 'Grep' || current?.verb === 'Search' ? 'Searching' : 'Checking'
  const label = !online ? 'Connection lost' : turn.answer ? 'Writing reply' : current
    ? action + (current.target ? ' ' + current.target : '…')
    : model ? 'Waiting for ' + model : 'Waiting for a reply'
  return <div className="question-progress">
    {online ? <XerxesThinkingMark size={15} active /> : <T3Icon name="alertCircle" size={15} />}
    <span role="status" title={active?.target || label}>{label}</span>
    {turn.startedAt !== undefined && <Elapsed start={turn.startedAt} />}
  </div>
}
