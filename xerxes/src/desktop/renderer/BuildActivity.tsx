// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import type { FactoryTool } from '../../client/factoryProgress.js'
import { CopyButton } from './CopyButton.js'

const roles = new Map([
  ['scout', 'Scout'], ['planner', 'Planner'], ['builder', 'Builder'],
  ['verifier', 'Verifier'], ['reviewer', 'Reviewer'], ['discussion', 'Conversation'],
])
const actions = new Map([
  ['ReadFile', { label: 'File reads', last: 'file read' }],
  ['ListDir', { label: 'Directory listings', last: 'directory listing' }],
  ['GlobTool', { label: 'Path searches', last: 'path search' }],
  ['GrepTool', { label: 'Text searches', last: 'text search' }],
  ['FileOutlineTool', { label: 'File outlines', last: 'file outline' }],
  ['WriteFile', { label: 'File writes', last: 'file write' }],
  ['FileEditTool', { label: 'File edits', last: 'file edit' }],
  ['ApplyPatchTool', { label: 'Patches', last: 'patch' }],
  ['exec_command', { label: 'Commands', last: 'command' }],
])

function toolEvent(raw: string) {
  // Match only the coordinator's exact event format, not check receipts or prose.
  const match = /^([a-z]+) · ([A-Za-z_]+)$/.exec(raw)
  const role = match?.[1], tool = match?.[2]
  const action = tool === undefined ? undefined : actions.get(tool)
  if (match?.[0] !== raw || role === undefined || !roles.has(role) || !action) return undefined
  return { role, action }
}

export const isBuildToolEvent = (message: string): boolean => toolEvent(message) !== undefined

/** Keep a short, newest-first timeline. The full log retains the unabridged event order. */
export function RecentActivity({ activity, limit = 3 }: { activity: readonly string[]; limit?: number }): ReactElement {
  const lines = activity.slice(-limit).reverse()
  if (!lines.length) return <p className="factory-note">No activity recorded yet</p>
  return <ol className="factory-events">{lines.map((line, index) => {
    const event = toolEvent(line)
    return <li key={index}>{event ? <><span>{roles.get(event.role)}</span> · {event.action.last}</> : line}</li>
  })}</ol>
}

export const actionLabel = (tool: FactoryTool): string => actions.get(tool)?.last ?? 'tool call'

type Entry = { kind: 'row'; raw: string } | { kind: 'tools'; workers: Map<string, Map<string, number>> }

function entries(activity: readonly string[]): Entry[] {
  const result: Entry[] = []
  for (const raw of activity) {
    const event = toolEvent(raw)
    if (!event) {
      result.push({ kind: 'row', raw })
      continue
    }
    const previous = result.at(-1)
    const workers = previous?.kind === 'tools' ? previous.workers : new Map<string, Map<string, number>>()
    if (previous?.kind !== 'tools') result.push({ kind: 'tools', workers })
    const counts = workers.get(event.role) ?? new Map<string, number>()
    const { label } = event.action
    counts.set(label, (counts.get(label) ?? 0) + 1)
    workers.set(event.role, counts)
  }
  return result
}

/** Only consecutive calls are grouped. The copied log retains their exact order. */
export function BuildActivity({ activity }: { activity: readonly string[] }): ReactElement {
  if (!activity.length) return <p className="build-activity-empty">No activity recorded yet</p>
  return <>
    <ul className="build-activity">
      {entries(activity).map((entry, index) => entry.kind === 'row'
        ? <li className="build-activity-row" key={index}>{entry.raw}</li>
        : <li className="build-activity-group" key={index}>
          {Array.from(roles, ([role, name]) => {
            const counts = entry.workers.get(role)
            if (!counts) return null
            return <div className="build-activity-worker" key={role}>
              <span>{name}</span>
              <dl aria-label={name}>{Array.from(counts, ([label, count]) =>
                <div key={label}><dt>{label}</dt><dd>{count}</dd></div>)}</dl>
            </div>
          })}
        </li>)}
    </ul>
    <CopyButton text={activity.join('\n')} className="factory-quiet build-activity-copy" label="Copy log" />
  </>
}
