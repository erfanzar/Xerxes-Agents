// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useId, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactElement, type ReactNode, type RefObject } from 'react'
import { desktopCall, desktopError, type RpcRecord } from './desktopRpc.js'
import { handleDialogEscape, useDialogFocus } from './dialogFocus.js'

export function useAliveRef(): RefObject<boolean> {
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  return alive
}

export function useDesktopRequest(sessionKey: string) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const alive = useAliveRef()
  const tail = useRef(Promise.resolve())
  const pending = useRef(0)
  const run = useCallback((work: () => Promise<void>): Promise<void> => {
    pending.current++
    setBusy(true)
    const next = tail.current.then(async () => {
      if (!alive.current) return
      setError('')
      try { await work() }
      catch (failure) { if (alive.current) setError(desktopError(failure)) }
      finally { pending.current--; if (alive.current) setBusy(pending.current > 0) }
    })
    tail.current = next
    return next
  }, [alive])
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, sessionKey, method, params), [sessionKey])
  return { busy, error, setError, run, call, alive }
}

export { readStorage, writeStorage } from './storage.js'

export function useOutsideDismiss(
  open: boolean,
  rootRef: RefObject<HTMLElement | null>,
  onClose: () => void,
  restoreFocusRef?: RefObject<HTMLElement | null>,
): void {
  useEffect(() => {
    if (!open || typeof document === 'undefined') return
    const away = (e: globalThis.MouseEvent): void => {
      if (e.target instanceof Node && !rootRef.current?.contains(e.target)) onClose()
    }
    const esc = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape') return
      e.preventDefault(); e.stopPropagation(); onClose(); restoreFocusRef?.current?.focus()
    }
    document.addEventListener('mousedown', away)
    window.addEventListener('keydown', esc, true)
    return () => { document.removeEventListener('mousedown', away); window.removeEventListener('keydown', esc, true) }
  }, [open, rootRef, onClose, restoreFocusRef])
}

export function PanelFeedback({ busy, error, busyLabel = 'Working…', errorClass = 'studio-error' }: {
  busy: boolean; error: string; busyLabel?: string; errorClass?: string
}): ReactElement {
  return <>
    {busy && <div className="studio-progress" role="status"><span className="studio-spinner" />{busyLabel}</div>}
    {error && <p className={errorClass} role="alert">{error}</p>}
  </>
}

export function PanelEmpty({ children, className = 'studio-empty' }: { children: ReactNode; className?: string }): ReactElement {
  return <div className={className}>{children}</div>
}

export function SettingsRow({ title, subtitle, control, children, className }: {
  title: ReactNode; subtitle?: ReactNode; control?: ReactNode; children?: ReactNode; className?: string
}): ReactElement {
  return (
    <div className={className ? `row ${className}` : 'row'}>
      <div className="row__main">
        <div className="row__t">{title}</div>
        {subtitle ? <div className="row__s">{subtitle}</div> : null}
      </div>
      {control}
      {children}
    </div>
  )
}

export function SettingsSection({ id, title, description, children }: {
  id?: string; title: ReactNode; description?: ReactNode; children: ReactNode
}): ReactElement {
  const heading = useId()
  return <section className="settings-section-block" aria-labelledby={id ?? heading}>
    <h3 id={id ?? heading} className="row__t settings-section">{title}</h3>
    {description && <p className="settings-section-note">{description}</p>}
    {children}
  </section>
}

/** Settings few people need, folded away under a line that says what is inside. */
export function SettingsFold({ title, note, open, children }: { readonly title: string; readonly note?: string; readonly open?: boolean; readonly children: ReactNode }): ReactElement {
  return <details className="settings-fold" {...(open === undefined ? {} : { open })}><summary><span>{title}</span>{note && <small>{note}</small>}</summary>{children}</details>
}

interface SwitchProps {
  title: string; checked: boolean; busy?: boolean; disabled?: boolean; onChange: (checked: boolean) => void
}

/** Use native button activation for both Space and Enter, never a second key handler. */
export function SettingsSwitch({ title, checked, busy = false, disabled = false, onChange, describedBy }: SwitchProps & { describedBy?: string }): ReactElement {
  return <button type="button" className={`switch${checked ? ' is-on' : ''}`} role="switch" aria-checked={checked}
    aria-label={title} aria-describedby={describedBy} aria-busy={busy} disabled={disabled || busy} onClick={() => onChange(!checked)} />
}

export function SettingsSwitchRow({ description, status, actions, badge, className, ...props }: SwitchProps & {
  description: ReactNode; status?: ReactNode; actions?: ReactNode; badge?: ReactNode; className?: string
}): ReactElement {
  const descriptionId = useId()
  return <SettingsRow className={`settings-switch-row${className ? ' ' + className : ''}`} title={<>{props.title}{badge}</>}
    subtitle={<><span id={descriptionId}>{description}</span>{status && <div role="status">{status}</div>}</>}
    control={<div className="settings-row-actions">{actions}<SettingsSwitch {...props} describedBy={descriptionId} /></div>} />
}

export function SettingsActionRow({ title, source, status, actions }: {
  title: ReactNode; source?: string; status: ReactNode; actions?: ReactNode
}): ReactElement {
  return <SettingsRow className="settings-action-row" title={<>{title}{source && <span className="settings-source">{source}</span>}</>}
    subtitle={status} control={<div className="settings-row-actions">{actions}</div>} />
}

export function SettingsChoices<T extends string>({ label, value, options, onChange, disabled, name }: {
  label: string; value: T; options: readonly { value: T; label: string; disabled?: boolean }[]
  onChange: (value: T) => void; disabled?: boolean; name?: string
}): ReactElement {
  const group = useId()
  return <div className="settings-choices" role="radiogroup" aria-label={label}>
    {options.map(option => <label key={option.value}>
      <input type="radio" name={name ?? group} value={option.value} checked={value === option.value}
        disabled={disabled || option.disabled} onChange={() => onChange(option.value)} />
      <span>{option.label}</span>
    </label>)}
  </div>
}

export function ModalShell({
  open, onClose, label, labelledBy, describedBy, className = 'modal', backdropClass = 'backdrop',
  dialogRef, handleEscape = true, dataActiveTab, children,
}: {
  open: boolean; onClose: () => void; label?: string; labelledBy?: string; describedBy?: string
  className?: string; backdropClass?: string; dialogRef?: RefObject<HTMLDivElement | null>
  handleEscape?: boolean; dataActiveTab?: string; children: ReactNode
}): ReactElement | null {
  const internalRef = useRef<HTMLDivElement>(null)
  const ref = dialogRef ?? internalRef
  useDialogFocus(ref, open)
  useEffect(() => {
    if (!open || !handleEscape || typeof document === 'undefined') return
    const onKey = (e: KeyboardEvent): void => {
      if (e.defaultPrevented || e.isComposing || !ref.current) return
      const dialogs = document.querySelectorAll<HTMLElement>('[role="dialog"][aria-modal="true"]')
      const isTop = dialogs.length === 0 || dialogs[dialogs.length - 1] === ref.current
      const active = document.activeElement
      const owns = isTop && (ref.current.contains(active) || active === document.body || active === null)
      handleDialogEscape(e, onClose, owns)
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [open, handleEscape, onClose, ref])
  if (!open) return null
  const onBackdrop = (e: ReactMouseEvent<HTMLDivElement>): void => { if (e.target === e.currentTarget) onClose() }
  return (
    <div className={backdropClass} onMouseDown={onBackdrop}>
      <div
        className={className}
        ref={ref}
        role="dialog"
        aria-modal="true"
        {...(label !== undefined ? { 'aria-label': label } : {})}
        {...(labelledBy !== undefined ? { 'aria-labelledby': labelledBy } : {})}
        {...(describedBy !== undefined ? { 'aria-describedby': describedBy } : {})}
        {...(dataActiveTab !== undefined ? { 'data-active-tab': dataActiveTab } : {})}
      >
        {children}
      </div>
    </div>
  )
}
