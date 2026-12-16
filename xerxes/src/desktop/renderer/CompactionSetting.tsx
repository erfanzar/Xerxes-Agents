// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useState, type ReactElement } from 'react'
import { desktopCall, desktopError, type RpcRecord } from './desktopRpc.js'
import { SettingsSwitchRow } from './panelPrimitives.js'
import type { Snapshot } from './store.js'

export interface CompactionState { readonly threshold: number; readonly label: string; readonly defaultLabel: string; readonly saved: boolean }

export function compactionStateOf(result: RpcRecord): CompactionState {
  return {
    threshold: typeof result.threshold === 'number' && Number.isFinite(result.threshold) && result.threshold >= 0 ? result.threshold : 0,
    label: typeof result.label === 'string' ? result.label : '',
    defaultLabel: typeof result.default_label === 'string' ? result.default_label : '',
    saved: result.saved === true,
  }
}

export function compactionSummary(state: CompactionState): string {
  if (state.threshold <= 0) return 'Off: history is summarized only when you run /compact or a provider refuses a request for its size.'
  if (state.threshold <= 1) return `A task's history is summarized once it fills ${state.label} of the model's context window. The full history is archived first.`
  return `A task's history is summarized once it reaches ${state.label}; a model with a smaller window compacts at ${state.defaultLabel} of it instead. The full history is archived first.`
}

export function CompactionSetting({ snap }: { snap: Snapshot }): ReactElement | null {
  const [state, setState] = useState<CompactionState | null>(null)
  const [draft, setDraft] = useState(''), [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<{ kind: 'error' | 'saved'; text: string } | null>(null)
  const fieldId = useId(), msgId = `${fieldId}-msg`, online = snap.connection === 'online'

  useEffect(() => {
    if (!online) return
    let live = true
    void desktopCall(window.xerxes, snap.sessionKey, 'compaction.settings.get').then(res => {
      if (!live) return
      const next = compactionStateOf(res)
      setState(next); setDraft(next.label)
    }).catch(() => undefined)
    return () => { live = false }
  }, [snap.sessionKey, online])

  if (!state) return null
  const save = async (threshold: string | null): Promise<void> => {
    setMessage(null); setBusy(true)
    try {
      const next = compactionStateOf(await desktopCall(window.xerxes, snap.sessionKey, 'compaction.settings.save', { threshold }))
      setState(next); setDraft(next.label)
      setMessage({ kind: 'saved', text: next.threshold > 0 ? `Saved. Tasks compact at ${next.label}.` : 'Saved. Automatic compaction is off.' })
    } catch (err) { setMessage({ kind: 'error', text: desktopError(err) }) }
    finally { setBusy(false) }
  }

  return (
    <>
      <SettingsSwitchRow title="Auto-compact" description={compactionSummary(state)} checked={state.threshold > 0}
        busy={busy} disabled={!online} onChange={next => void save(next ? null : 'off')}
        status={state.threshold <= 0 ? `Turn on to use the default (${state.defaultLabel}), or save a custom threshold below.` : undefined} />
      <form className="row memguard" onSubmit={e => {
        e.preventDefault()
        const text = draft.trim()
        if (!text) { setMessage({ kind: 'error', text: 'Enter a percentage such as 60%, a token count such as 400k, or off.' }); return }
        void save(text)
      }}>
        <label htmlFor={fieldId} className="memguard__field">
          <span>Compact at</span>
          <input id={fieldId} className="compact-threshold__input" value={draft} spellCheck={false}
            aria-label="Auto-compact threshold" disabled={!online || busy} aria-invalid={message?.kind === 'error' ? true : undefined}
            aria-describedby={message ? `${fieldId}-hint ${msgId}` : `${fieldId}-hint`} onChange={e => { setDraft(e.target.value); setMessage(null) }} />
        </label>
        <button type="submit" className="btn" disabled={!online || busy || draft.trim() === state.label}>{busy ? 'Saving…' : 'Save'}</button>
        {state.saved && <button type="button" className="btn btn--ghost" disabled={!online || busy} onClick={() => void save(null)}>Use default ({state.defaultLabel})</button>}
      </form>
      <p id={`${fieldId}-hint`} className="row__s">Example: 60%, 0.7 or 400k. Enter off to disable.</p>
      {message && <p id={msgId} className={message.kind === 'error' ? 'studio-error' : 'row__s'} role={message.kind === 'error' ? 'alert' : 'status'}>{message.text}</p>}
    </>
  )
}
