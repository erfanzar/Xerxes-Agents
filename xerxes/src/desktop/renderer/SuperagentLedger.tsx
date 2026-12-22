// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { T3Icon } from './T3Icons.js'

/** The one row grammar of the Superagent page: state dot, title, one detail, one time. Cards add a short preview. */
export type RowTone = 'needs' | 'failed' | 'working' | 'new' | 'next' | 'done' | 'off'
export interface RowText { readonly title: string; readonly preview?: string; readonly detail?: string; readonly time?: string; readonly tone: RowTone }

const DAY = 86_400_000
const clock = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit' })
const dayClock = new Intl.DateTimeFormat(undefined, { weekday: 'short', hour: 'numeric', minute: '2-digit' })
const dateClock = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric' })
const fullClock = new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })

export function upcoming(at: number, now: number): string {
  const minutes = Math.round((at - now) / 60_000)
  if (minutes < 1) return 'Now'
  if (minutes < 60) return `In ${minutes} min`
  if (at - now > 6 * DAY) return dateClock.format(at)
  return (new Date(at).toDateString() === new Date(now).toDateString() ? clock : dayClock).format(at)
}
export const exactTime = (iso: string): string => { const at = Date.parse(iso); return Number.isFinite(at) ? fullClock.format(at) : iso }

export const Lane = ({ title, children }: { title: string; children: ReactNode }): ReactElement =>
  <section className="xlane" aria-label={title}><h3>{title}</h3><div className="xlane__rows">{children}</div></section>

export const RowContent = ({ title, preview, detail, time }: RowText): ReactElement => <>
  <span className="xrow__dot" aria-hidden="true" /><span className="xrow__title">{title}</span>
  {preview && <span className="xrow__preview">{preview}</span>}
  {detail && <span className="xrow__detail">{detail}</span>}{time && <span className="xrow__time">{time}</span>}
</>

/** A row that opens in place. `open` is the starting state, used when Home links to one item. */
export function LedgerRow({ open = false, children, preview, ...row }: RowText & { open?: boolean; children: ReactNode }): ReactElement {
  const [expanded, setExpanded] = useState(open), panelId = useId(), root = useRef<HTMLDivElement>(null)
  useEffect(() => { if (open) root.current?.scrollIntoView({ block: 'nearest' }) }, [])
  return (
    <div ref={root} className="xrow-item" data-open={expanded || undefined}>
      <button type="button" className="xrow" data-tone={row.tone} title={row.title} aria-expanded={expanded} {...(expanded ? { 'aria-controls': panelId } : {})} onClick={() => setExpanded(v => !v)}>
        <RowContent {...row} {...(preview && !expanded ? { preview } : {})} /><T3Icon name="chevronRight" size={14} />
      </button>
      {expanded && <div id={panelId} className="xrow__panel">{children}</div>}
    </div>
  )
}

export const Facts = ({ items }: { items: readonly (readonly [string, string | number | undefined])[] }): ReactElement =>
  <dl className="xfacts">{items.map(([label, value]) => value === undefined || value === '' ? null : <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
