// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import { useServices } from '../context.js'
import type { PushState } from '../pwa/push.js'
import { Glyph } from './Glyph.js'

export function PushOptIn(): ReactElement | null {
  const { push } = useServices()
  const [state, setState] = useState<PushState | 'checking'>('checking')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | undefined>(undefined)

  useEffect(() => {
    if (push === undefined) return undefined
    let live = true
    void push.state().then(next => { if (live) setState(next) })
    return () => { live = false }
  }, [push])

  if (push === undefined || state === 'checking' || state === 'unsupported') return null

  const on = state === 'enabled'
  const toggle = async (): Promise<void> => {
    setBusy(true); setMessage(undefined)
    try {
      const outcome = await (on ? push.disable() : push.enable())
      if (outcome.ok) setState(on ? 'available' : 'enabled'); else setMessage(outcome.message)
    } catch (error) { setMessage(error instanceof Error ? error.message : 'Could not change notifications. Try again.') }
    finally { setBusy(false) }
  }

  return (
    <div className="card card-rows">
      <div className="row">
        <span className="mark mark-dim"><Glyph name="bell" /></span>
        <span className="row-text">
          <span className="row-title">Notifications</span>
          <span className="row-sub">{state === 'blocked' ? 'Blocked in this phone’s settings' : busy ? 'Changing…' : 'When a task needs you or ends'}</span>
        </span>
        {state === 'blocked' ? null : <button type="button" className={`ap-switch${on ? ' is-on' : ''}`} role="switch" aria-checked={on} aria-label="Notifications" disabled={busy} onClick={() => { void toggle() }} />}
      </div>
      {message === undefined ? null : <p role="alert" className="field-error row-error">{message}</p>}
    </div>
  )
}
