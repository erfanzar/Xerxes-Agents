// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createContext, useContext, useEffect, useId, useRef, useState, type KeyboardEvent, type ReactElement, type ReactNode, type RefObject } from 'react'

import type { PresenceChip } from '../../client/hubTypes.js'

const FOCUSABLE = 'button:not([disabled]), [href], input:not([disabled]), textarea:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'

export function useFocusTrap(
  panel: RefObject<HTMLElement | null>, onEscape: () => void, selector = FOCUSABLE, filter?: (el: HTMLElement) => boolean,
): (event: KeyboardEvent<HTMLElement>) => void {
  useEffect(() => {
    const prev = document.activeElement instanceof HTMLElement ? document.activeElement : null
    const overflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    panel.current?.focus()
    return () => { document.body.style.overflow = overflow; if (prev?.isConnected) prev.focus({ preventScroll: true }) }
  }, [panel])

  return (e: KeyboardEvent<HTMLElement>): void => {
    if (e.nativeEvent.isComposing || e.defaultPrevented) return
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); onEscape(); return }
    if (e.key !== 'Tab' || !panel.current) return
    const all = [...panel.current.querySelectorAll<HTMLElement>(selector)]
    const items = filter ? all.filter(filter) : all.filter(el =>
      el.tabIndex >= 0 && !el.matches(':disabled') && !el.closest('[inert]') && el.getClientRects().length > 0 && getComputedStyle(el).visibility === 'visible')
    const first = items[0], last = items.at(-1)
    if (!first || !last) { e.preventDefault(); panel.current.focus(); return }
    if (e.shiftKey && (document.activeElement === first || document.activeElement === panel.current)) { e.preventDefault(); last.focus() }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus() }
  }
}

export function useDismissDetails(ref: RefObject<HTMLDetailsElement | null>, focusSummary = false): () => void {
  const dismiss = (): void => {
    const m = ref.current
    if (!m?.open) return
    m.open = false
    if (focusSummary) m.querySelector('summary')?.focus({ preventScroll: true })
  }
  useEffect(() => {
    const close = (e: Event): void => {
      const m = ref.current
      if (!m?.open) return
      if (e instanceof KeyboardEvent && e.key === 'Escape' && !e.isComposing) { if (focusSummary) e.preventDefault(); dismiss(); return }
      if (e.target instanceof Node && !m.contains(e.target)) m.open = false
    }
    document.addEventListener('pointerdown', close); document.addEventListener('keydown', close)
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', close) }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- ref and focusSummary are stable
  }, [ref, focusSummary])
  return dismiss
}

export function useAutoGrow(ref: RefObject<HTMLTextAreaElement | null>, value: string, max = 148): void {
  useEffect(() => {
    const el = ref.current
    if (el) { el.style.height = 'auto'; el.style.height = `${Math.min(el.scrollHeight, max)}px` }
  }, [ref, value, max])
}

export function useCopyText(text: string): readonly [boolean, () => void] {
  const [copied, setCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => { if (timer.current !== undefined) clearTimeout(timer.current) }, [])
  const copy = (): void => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopied(true); if (timer.current !== undefined) clearTimeout(timer.current)
      timer.current = setTimeout(() => setCopied(false), 1800)
    }).catch(() => undefined)
  }
  return [copied, copy] as const
}

export function useAsyncFeedback() {
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<{ readonly error: boolean; readonly text: string } | undefined>(undefined)
  const run = async (fn: () => Promise<{ readonly ok: boolean; readonly message?: string }>, okText: string | undefined, failText: string, onOk?: () => void): Promise<void> => {
    setBusy(true); setFeedback(undefined)
    try {
      const res = await fn()
      if (res.ok) { onOk?.(); if (okText !== undefined) setFeedback({ error: false, text: okText }) }
      else setFeedback({ error: true, text: res.message ?? failText })
    } finally { setBusy(false) }
  }
  return { busy, feedback, run } as const
}

export function onCtrlEnter(e: KeyboardEvent<HTMLTextAreaElement>, send: () => void): void {
  if (!e.nativeEvent.isComposing && e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); send() }
}

export function Icon({ d, size = 16, viewBox = '0 0 16 16', strokeWidth = 1.6, roundJoin = false, className = 'btn-icon', children }: {
  d?: string; size?: number; viewBox?: string; strokeWidth?: number; roundJoin?: boolean; className?: string; children?: ReactNode
}): ReactElement {
  return (
    <svg className={className} viewBox={viewBox} width={size} height={size} fill="none" stroke="currentColor" strokeWidth={strokeWidth} strokeLinecap="round" {...(roundJoin ? { strokeLinejoin: 'round' as const } : {})} aria-hidden="true">
      {d !== undefined ? <path d={d} /> : null}{children}
    </svg>
  )
}

export function ErrorBanner({ message, onRetry, disabled }: { message: string; onRetry?: (() => void) | undefined; disabled?: boolean | undefined }): ReactElement {
  return (
    <div role="alert" className="notice is-error">
      <p>{message}</p>
      {onRetry !== undefined ? <button type="button" className="btn" disabled={disabled} onClick={onRetry}>Try again</button> : null}
    </div>
  )
}

export function SelectField({ label, value, disabled, onChange, note, children }: {
  label: string; value: string; disabled?: boolean | undefined; onChange: (value: string) => void; note?: string | undefined; children: ReactNode
}): ReactElement {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} disabled={disabled} onChange={e => onChange(e.target.value)}>{children}</select>
      {note === undefined ? null : <span className="block-meta">{note}</span>}
    </label>
  )
}

export function PresenceChips({ chips, showDevices = false }: { chips: readonly PresenceChip[]; showDevices?: boolean }): ReactElement | null {
  if (chips.length === 0) return null
  return (
    <ul className="chips" aria-label="People on this task">
      {chips.map(c => <li key={c.userId} className="chip">{c.name}{c.state === 'typing' ? ' · typing' : ''}{showDevices && c.devices > 1 ? ` · ${c.devices} devices` : ''}</li>)}
    </ul>
  )
}

/** Set around a sheet that was opened from another one, so it can go back there. */
export const SheetBack = createContext<(() => void) | undefined>(undefined)

export function Sheet({ title, onClose, children, tall = false, fullScreen = false }: { title: string; onClose: () => void; children: ReactNode; tall?: boolean; fullScreen?: boolean }): ReactElement {
  const titleId = useId(), back = useContext(SheetBack)
  const panel = useRef<HTMLDivElement>(null)
  const onKeyDown = useFocusTrap(panel, onClose)
  return (
    <div className="sheet-layer">
      <button type="button" className="sheet-backdrop" aria-label="Close" tabIndex={-1} onClick={onClose} />
      <div ref={panel} role="dialog" aria-modal="true" aria-labelledby={titleId} tabIndex={-1} className={`sheet${tall ? ' sheet-tall' : ''}${fullScreen ? ' sheet-fullscreen' : ''}`} onKeyDown={onKeyDown}>
        <header className="sheet-head">
          {back === undefined ? null : <button type="button" className="btn btn-quiet sheet-close sheet-back" aria-label="Back" onClick={back}><Icon d="M10 3.5L5.5 8l4.5 4.5" size={17} strokeWidth={1.7} roundJoin /></button>}
          <h2 id={titleId}>{title}</h2>
          <button type="button" className="btn btn-quiet sheet-close" aria-label="Close dialog" onClick={onClose}>
            <Icon d="M4 4l8 8M12 4l-8 8" size={15} strokeWidth={1.9} /><span className="visually-hidden">Close</span>
          </button>
        </header>
        <div className="sheet-body">{children}</div>
      </div>
    </div>
  )
}
