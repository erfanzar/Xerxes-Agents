// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useRef, useState, type KeyboardEvent, type ReactElement } from 'react'
import { T3Icon } from './T3Icons.js'

export interface ChoiceOption<T extends string | number> { readonly value: T; readonly label: string; readonly hint?: string; readonly disabled?: boolean }
export const LIST_FILTER_AT = 8

export function cardDestination(key: string, current: number, count: number, columns: number): number | undefined {
  if (current < 0 || current >= count || columns < 1) return
  if (key === 'Home') return 0
  if (key === 'End') return count - 1
  if (key === 'ArrowLeft') return (current + count - 1) % count
  if (key === 'ArrowRight') return (current + 1) % count
  if (key === 'ArrowDown') return current + columns < count ? current + columns : current % columns
  if (key === 'ArrowUp') return current < columns ? current + Math.floor((count - 1 - current) / columns) * columns : current - columns
}

export function moveCardRadio(event: KeyboardEvent<HTMLDivElement>): void {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
  if (!event.key.startsWith('Arrow') && event.key !== 'Home' && event.key !== 'End') return
  const cards = [...event.currentTarget.querySelectorAll<HTMLButtonElement>('button[role="radio"]:enabled')]
  const current = cards.findIndex(c => c === event.target), secondRow = cards.findIndex(c => c.offsetTop !== cards[0]?.offsetTop)
  const next = cardDestination(event.key, current, cards.length, secondRow < 0 ? 1 : secondRow)
  if (next === undefined) return
  event.preventDefault(); event.stopPropagation()
  if (next !== current) { cards[next]?.focus(); cards[next]?.click() }
}

function moveRadio<T extends string | number>(
  e: KeyboardEvent<HTMLElement>, box: HTMLElement | null, opts: readonly ChoiceOption<T>[], val: T, off: boolean, onChange: (v: T) => void,
): void {
  if (off || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
  const k = e.key
  if (k !== 'ArrowRight' && k !== 'ArrowDown' && k !== 'ArrowLeft' && k !== 'ArrowUp' && k !== 'Home' && k !== 'End') return
  const enabled = opts.flatMap((o, i) => (o.disabled === true ? [] : [i]))
  if (!enabled.length) return
  e.preventDefault()
  const pos = enabled.indexOf(opts.findIndex(o => o.value === val))
  const nextPos = k === 'Home' ? 0 : k === 'End' ? enabled.length - 1 : k === 'ArrowRight' || k === 'ArrowDown' ? (pos < 0 ? 0 : (pos + 1) % enabled.length) : (pos <= 0 ? enabled.length - 1 : pos - 1)
  const idx = enabled[nextPos]!, target = opts[idx]!
  if (target.value !== val) onChange(target.value)
  box?.querySelectorAll<HTMLButtonElement>('[role="radio"]')?.[idx]?.focus()
}

const firstTabbable = <T extends string | number>(opts: readonly ChoiceOption<T>[], val: T): number => {
  const checked = opts.findIndex(o => o.value === val && o.disabled !== true)
  return checked >= 0 ? checked : opts.findIndex(o => o.disabled !== true)
}

export function ChipChoice<T extends string | number>({ label, ariaLabelledBy, value, options, disabled = false, onChange, variant = 'chips' }: {
  readonly variant?: 'chips' | 'segments'; readonly label: string; readonly ariaLabelledBy?: string
  readonly value: T; readonly options: readonly ChoiceOption<T>[]; readonly disabled?: boolean; readonly onChange: (value: T) => void
}): ReactElement {
  const ref = useRef<HTMLDivElement>(null), tabbable = firstTabbable(options, value)
  return (
    <div ref={ref} className={variant === 'segments' ? 'seg' : 'xchoice'} role="radiogroup"
      {...(ariaLabelledBy ? { 'aria-labelledby': ariaLabelledBy } : { 'aria-label': label })}
      onKeyDown={e => moveRadio(e, ref.current, options, value, disabled, onChange)}>
      {options.map((opt, idx) => {
        const on = opt.value === value, off = disabled || opt.disabled === true
        return (
          <button key={opt.value} type="button" role="radio" aria-checked={on} tabIndex={off ? -1 : idx === tabbable ? 0 : -1}
            className={variant === 'segments' ? (on ? 'is-on' : '') : `xchip${on ? ' is-on' : ''}`}
            title={opt.hint} disabled={off} onClick={() => { if (!on) onChange(opt.value) }}>{opt.label}</button>
        )
      })}
    </div>
  )
}

export function ListChoice<T extends string>({ label, ariaLabelledBy, value, options, disabled = false, empty, onChange }: {
  readonly label: string; readonly ariaLabelledBy?: string; readonly value: T
  readonly options: readonly ChoiceOption<T>[]; readonly disabled?: boolean; readonly empty?: string; readonly onChange: (value: T) => void
}): ReactElement {
  const [filter, setFilter] = useState(''), ref = useRef<HTMLDivElement>(null), needle = filter.trim().toLowerCase()
  const shown = needle === '' ? options : options.filter(o => `${o.label} ${o.hint ?? ''}`.toLowerCase().includes(needle))
  const tabbable = firstTabbable(shown, value)
  return (
    <div className="xlist">
      {(options.length > LIST_FILTER_AT || filter) && (
        <input type="search" className="xlist__filter" aria-label={`Filter ${label}`} placeholder="Filter…" value={filter} onChange={e => setFilter(e.target.value)} />
      )}
      <div ref={ref} className="xlist__rows" role="radiogroup"
        {...(ariaLabelledBy ? { 'aria-labelledby': ariaLabelledBy } : { 'aria-label': label })}
        onKeyDown={e => moveRadio(e, ref.current, shown, value, disabled, onChange)}>
        {shown.length === 0 ? (
          <p className="xlist__empty" role="status">{options.length === 0 ? empty ?? 'Nothing to choose yet.' : <>No matches. <button className="btn btn--ghost" type="button" onClick={() => setFilter('')}>Clear filter</button></>}</p>
        ) : shown.map((opt, idx) => {
          const on = opt.value === value, off = disabled || opt.disabled === true
          return (
            <button key={opt.value} type="button" role="radio" aria-checked={on} className={`xlist__row${on ? ' is-on' : ''}`}
              tabIndex={off ? -1 : idx === tabbable ? 0 : -1} disabled={off} onClick={() => { if (!on) onChange(opt.value) }}>
              <span className="xlist__label">{opt.label}</span>
              {opt.hint ? <span className="xlist__hint">{opt.hint}</span> : null}
              {on ? <span className="xlist__check" aria-hidden="true"><T3Icon name="check" size={13} /></span> : null}
            </button>
          )
        })}
      </div>
    </div>
  )
}
