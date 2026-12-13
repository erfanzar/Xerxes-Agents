// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'
import { usePerfPaused } from './pageVisibility.js'
import { formatSideQuestionToolLabel, type SideQuestionToolEvent, type SideQuestionTurn } from './sideQuestionState.js'
import { T3Icon } from './T3Icons.js'
import { XerxesThinkingMark } from './XerxesSprites.js'

type ActivityRow = { verb: string; target: string; label: string; status: SideQuestionToolEvent['status']; count: number }

function activityRows(tools: readonly SideQuestionToolEvent[]): ActivityRow[] {
  const groups = new Map<string, ActivityRow>()
  for (const tool of tools) {
    const { verb, target: shortName } = formatSideQuestionToolLabel(tool), target = tool.target?.trim() || ''
    const key = JSON.stringify([tool.name, target, tool.status]), row = groups.get(key)
    if (row) row.count++
    else groups.set(key, { verb, target, label: shortName || verb, count: 1, status: tool.status })
  }
  const rows = [...groups.values()], orig = rows.map(r => r.label)
  rows.forEach((r, i) => { if (r.target && rows.some((o, j) => o.target !== r.target && orig[j] === orig[i])) r.label = r.target })
  return rows
}

function describeActivity(rows: readonly ActivityRow[], total: number): string {
  const failed = rows.reduce((c, r) => c + (r.status === 'error' ? r.count : 0), 0)
  if (failed) return total + (total === 1 ? ' action' : ' actions') + ' · ' + failed + ' failed'
  if (rows.every(r => r.verb === 'Read' && r.target && r.status === 'done')) {
    const files = new Set(rows.map(r => r.target)).size
    return files + (files === 1 ? ' file read' : ' files read') + (total > files ? ' · ' + total + ' reads' : '')
  }
  return total === 1 ? '1 action' : total + ' actions'
}

export function SideQuestionActivity({ turn }: { turn: SideQuestionTurn }): ReactElement | null {
  const tools = turn.tools ?? [], rows = activityRows(tools), [expanded, setExpanded] = useState<boolean | null>(null)
  if (!rows.length) return null
  const failed = rows.some(r => r.status === 'error'), open = expanded ?? ((turn.status === 'streaming' && !turn.answer) || failed)
  return (
    <div className="question-activity" data-failed={failed || undefined}>
      <button type="button" className="question-activity__toggle" aria-expanded={open} onClick={() => setExpanded(!open)}>
        <T3Icon name={failed ? 'alertCircle' : 'layers'} size={15} /><span>{describeActivity(rows, tools.length)}</span>
        <T3Icon name={open ? 'chevronUp' : 'chevronDown'} size={14} />
      </button>
      <ul className="question-activity__list" aria-label="Read-only activity" hidden={!open}>
        {rows.map(({ verb, label, target, count, status }, idx) => (
          <li key={idx} data-status={status} title={target || verb}>
            <T3Icon name={verb === 'Read' ? 'fileText' : verb === 'Grep' || verb === 'Search' ? 'search' : 'wrench'} size={14} />
            <span className="question-activity__name" dir="auto">{verb !== 'Read' && label !== verb && <span>{verb} </span>}{label}</span>
            {count > 1 && <span className="question-activity__count" aria-label={count + ' times'}>×{count}</span>}
            <span className="question-activity__state" role="img" aria-label={status}>
              {status === 'running' ? <XerxesThinkingMark active size={12} /> : <T3Icon name={status === 'error' ? 'alertCircle' : 'check'} size={14} />}
            </span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function Elapsed({ start }: { start: number }): ReactElement {
  const [now, setNow] = useState(Date.now)
  const paused = usePerfPaused()
  useEffect(() => {
    if (paused) return
    setNow(Date.now())
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [paused])
  const s = Math.max(0, Math.floor((now - start) / 1000))
  return <span className="question-elapsed" aria-hidden="true">{Math.floor(s / 60)}:{String(s % 60).padStart(2, '0')}</span>
}

export function QuestionProgress({ turn, model, online }: { turn: SideQuestionTurn; model: string; online: boolean }): ReactElement {
  const active = turn.tools?.findLast(t => t.status === 'running'), current = active && formatSideQuestionToolLabel(active)
  const action = current?.verb === 'Read' ? 'Reading' : current?.verb === 'Find' || current?.verb === 'Grep' || current?.verb === 'Search' ? 'Searching' : 'Checking'
  const label = !online ? 'Connection lost' : turn.answer ? 'Writing reply' : current ? action + (current.target ? ' ' + current.target : '…') : model ? 'Waiting for ' + model : 'Waiting for a reply'
  return (
    <div className="question-progress">
      {online ? <XerxesThinkingMark size={15} active /> : <T3Icon name="alertCircle" size={15} />}
      <span role="status" title={active?.target || label}>{label}</span>
      {turn.startedAt !== undefined && <Elapsed start={turn.startedAt} />}
    </div>
  )
}
