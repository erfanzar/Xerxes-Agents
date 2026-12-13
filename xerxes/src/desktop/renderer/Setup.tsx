// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useId, useRef, useState, type ReactElement } from 'react'
import { useDialogFocus } from './dialogFocus.js'
import { Icon } from './Icon.js'
import { readStorage, writeStorage } from './panelPrimitives.js'
import { localMachineLabel } from './runModeView.js'
import { setupReadiness } from './setupReadiness.js'
import { store, type Snapshot } from './store.js'

const SETUP_KEY = 'xerxes.desktop.setup.v1'

export function setupTodo(state: { readonly workspace: boolean; readonly runtime: boolean; readonly model: boolean }): string {
  const left = [!state.workspace && 'a folder', !state.runtime && 'a runtime connection', !state.model && 'how Xerxes runs'].filter(Boolean)
  return left.length ? `Choose ${left.join(' and ')}` : 'Almost there'
}

export const shouldShowSetup = (input: { readonly visible: boolean; readonly manualOpen: boolean; readonly noWorkspace: boolean; readonly settingsOpen: boolean; readonly ready: boolean }): boolean =>
  !input.noWorkspace && !input.settingsOpen && (input.manualOpen || (input.visible && !input.ready))

export function FirstRunSetup({ snap }: { snap: Snapshot }): ReactElement | null {
  const [visible, setVisible] = useState(false), [manualOpen, setManualOpen] = useState(false), dialog = useRef<HTMLElement>(null), titleId = useId(), state = setupReadiness(snap)
  const shown = shouldShowSetup({ visible, manualOpen, noWorkspace: Boolean(snap.noWorkspace), settingsOpen: snap.settingsOpen, ready: state.ready })
  const finish = () => { writeStorage(SETUP_KEY, 'done'); setVisible(false); setManualOpen(false) }

  useEffect(() => {
    setVisible(readStorage(SETUP_KEY) !== 'done')
    const reopen = () => { setVisible(true); setManualOpen(true) }
    window.addEventListener('xerxes:setup', reopen)
    return () => window.removeEventListener('xerxes:setup', reopen)
  }, [])
  useDialogFocus(dialog, shown)
  useEffect(() => {
    if (!shown) return
    const handle = (e: KeyboardEvent): void => { if (e.key !== 'Escape' || e.isComposing || !dialog.current?.contains(document.activeElement)) return; e.preventDefault(); e.stopImmediatePropagation(); finish() }
    document.addEventListener('keydown', handle, true)
    return () => document.removeEventListener('keydown', handle, true)
  }, [shown])

  if (!shown) return null
  const steps = [
    { n: '1', done: state.workspace, title: 'Your workspace', body: snap.cwd || 'Choose a project folder.', action: <button type="button" className="btn" onClick={() => store.chooseWorkspace()}>Change folder</button> },
    { n: '2', done: state.runtime, title: 'Runtime', body: state.runtime ? 'Connected and ready.' : state.runtimeStalled ? (snap.error || 'This workspace needs attention before the runtime can start.') : 'Connecting to the shared runtime…', action: !state.runtime && (state.runtimeStalled ? <button type="button" className="btn" onClick={() => store.openSettings()}>Open settings</button> : <button type="button" className="btn" onClick={() => store.retryConnection()}>Retry connection</button>) },
    { n: '3', done: state.model, title: 'How Xerxes runs', body: snap.model || `Private: a local model on ${localMachineLabel()}. Hybrid: a cloud model leads, a local model does the file work here. Cloud: a cloud model.`, action: <button type="button" className="btn" disabled={!state.runtime} onClick={() => store.openSettings('models')}>{state.model ? 'Change mode' : 'Choose a mode'}</button> },
  ]
  return <div className="setup-backdrop" onMouseDown={e => { if (e.target === e.currentTarget) finish() }}>
    <section ref={dialog} tabIndex={-1} role="dialog" aria-modal="true" className="setup-card" aria-labelledby={titleId}>
      <div className="setup-heading">
        <div><h2 id={titleId}>{state.ready ? 'Setup checklist' : 'Set up Xerxes'}</h2><p>{state.ready ? 'Workspace, runtime, and model are all ready.' : `${setupTodo(state)}, then you can start.`}</p></div>
        {!state.ready && <button type="button" className="btn btn--ghost" onClick={finish}>Later</button>}
      </div>
      <div className="setup-steps">{steps.map(s => <div key={s.n}><span aria-hidden="true">{s.done ? <Icon name="check" size={12} /> : s.n}</span><strong>{s.title}</strong><p>{s.body}</p>{s.action}</div>)}</div>
      <footer>
        <small>Provider credentials are managed in Settings. No test prompt is sent during setup.</small>
        <button type="button" className="btn" disabled={!state.runtime} onClick={() => store.openSettings('permissions')}>Review tool permissions</button>
        <button type="button" className="btn btn--solid studio-primary" disabled={!state.ready} onClick={finish}>{state.ready ? 'Done' : <>Start working <Icon name="arrow" size={12} /></>}</button>
      </footer>
    </section>
  </div>
}
