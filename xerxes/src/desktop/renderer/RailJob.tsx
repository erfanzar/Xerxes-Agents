// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import type { FactoryRun } from '../../client/factory.js'
import { compactTokens } from '../../auth/usageView.js'
import { RecentActivity } from './BuildActivity.js'
import { elapsedOf } from './duration.js'

const SHOWN = 8

/** The Darius job beside the conversation: what it has cost so far and what happened, newest first. */
export function RailJob({ run }: { run: FactoryRun }): ReactElement {
  const [all, setAll] = useState(false)
  const { stats, activity, repairs } = run
  const facts: readonly (readonly [string, string])[] = [
    ...(stats ? [
      ['Active time', elapsedOf(stats.elapsedMs / 1000)] as const,
      ['Tokens', compactTokens(stats.inputTokens + stats.outputTokens)] as const,
      ...(stats.estimatedUsd === undefined ? [] : [['Cost', `$${stats.estimatedUsd.toFixed(2)}`] as const]),
    ] : []),
    ...(repairs ? [['Repairs', String(repairs)] as const] : []),
  ]
  return <section className="railcard railcard--job" aria-label="Darius job">
    <header className="railcard__head"><span className="railcard__title">Darius</span>
      <span className="railcard__meta">{activity.length} {activity.length === 1 ? 'event' : 'events'}</span></header>
    {facts.length > 0 && <dl className="railjob__facts">{facts.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl>}
    <RecentActivity activity={activity} limit={all ? activity.length : SHOWN} />
    {activity.length > SHOWN && <button type="button" className="factory-quiet" aria-expanded={all} onClick={() => setAll(v => !v)}>{all ? 'Show fewer' : `Show all ${activity.length}`}</button>}
  </section>
}
