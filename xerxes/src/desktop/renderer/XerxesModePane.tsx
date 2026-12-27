// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The Xerxes agent's own choices in the model menu: Local, Hybrid or Cloud,
 * who leads Hybrid, and which model each role runs. An external agent (Claude
 * Code, Codex, Antigravity) has no modes: its pane lists its own models. The
 * mode applies to new tasks across the app, as in Settings, so the pane says
 * so rather than suggesting it changes only this thread.
 */

import type { ReactElement } from 'react'

import { T3Icon } from './T3Icons.js'
import { localMachineLabel } from './runModeView.js'
import { store, type Snapshot } from './store.js'
import type { HybridLeadName, RunModeName } from './types.js'

const MODES: ReadonlyArray<{ readonly mode: RunModeName; readonly label: string; readonly detail: string }> = [
  { mode: 'private', label: 'Local', detail: 'The local model does everything; nothing leaves' },
  { mode: 'hybrid', label: 'Hybrid', detail: 'Local and cloud models together' },
  { mode: 'cloud', label: 'Cloud', detail: 'A cloud model does the work' },
]

/** Whether the model list (a cloud model to pick) belongs under the modes: Cloud, Hybrid led from the cloud, or no mode yet. */
export function xerxesListsModels(snap: Pick<Snapshot, 'runMode'>): boolean {
  const view = snap.runMode
  return !view || view.mode === null || view.mode === 'cloud' || (view.mode === 'hybrid' && view.lead === 'cloud')
}

export function XerxesModePane({ snap, localName, cloudName }: {
  readonly snap: Pick<Snapshot, 'runMode' | 'runModeSaving' | 'turnActive'>
  /** The local model's name, e.g. "ternary-bonsai-2.5-27b". */
  readonly localName: string
  /** Hybrid's cloud model by name ("Opus 5.5"), when known. */
  readonly cloudName: string
}): ReactElement | null {
  const view = snap.runMode
  // A runtime without run modes keeps the plain model list.
  if (!view) return null
  const busy = snap.runModeSaving || snap.turnActive
  const machine = localMachineLabel()
  const lead: HybridLeadName = view.lead ?? 'cloud'
  const cloud = cloudName || 'the cloud model'

  // A mode that still needs a step (setting up the local model, choosing a cloud model) goes to Settings.
  const apply = (mode: RunModeName, options: { lead?: HybridLeadName } = {}): void => {
    void store.setRunMode(mode, options).then(result => {
      if (!result.ok && (result.code === 'needs_local_setup' || result.code === 'needs_cloud_profile')) store.openSettings('models')
    })
  }

  const appliesWhen = 'Applies to all chats, once no work is running.'
  return (
    <div className="t3-mpop__xerxes" data-xerxes-modes="true">
      <div className="t3-mpop__col-head">
        <span title={appliesWhen}>Mode for new tasks</span>
        <button type="button" className="t3-mpop__link" title="Privacy and setup for each mode" onClick={() => store.openSettings('models')}>Settings</button>
      </div>
      <div className="t3-mpop__effort-list" role="radiogroup" aria-label="Mode">
        {MODES.map(choice => {
          const active = view.mode === choice.mode
          return (
            <button
              key={choice.mode}
              type="button"
              role="radio"
              aria-checked={active}
              disabled={busy}
              title={appliesWhen}
              className={`t3-mpop__effort-row t3-mpop__mode-row${active ? ' is-active' : ''}`}
              onClick={() => { if (!active) apply(choice.mode, choice.mode === 'hybrid' ? { lead } : {}) }}
            >
              <span className="t3-mpop__mode-text"><span>{choice.label}</span><small>{choice.detail}</small></span>
              {active && <T3Icon name="check" size={13} />}
            </button>
          )
        })}
      </div>

      {view.mode === 'private' && <p className="t3-mpop__mode-note">{localName} on {machine} does all the work.</p>}

      {view.mode === 'hybrid' && (
        <>
          <div className="t3-mpop__col-head"><span>Who leads</span></div>
          <div className="t3-mpop__effort-list" role="radiogroup" aria-label="Who leads">
            {([
              ['local', 'Local model leads', localName],
              ['cloud', 'Cloud model leads', cloudName || 'A cloud model'],
            ] as const).map(([value, label, detail]) => (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={lead === value}
                disabled={busy}
                className={`t3-mpop__effort-row t3-mpop__mode-row${lead === value ? ' is-active' : ''}`}
                onClick={() => { if (lead !== value) apply('hybrid', { lead: value }) }}
              >
                <span className="t3-mpop__mode-text"><span>{label}</span><small>{detail}</small></span>
                {lead === value && <T3Icon name="check" size={13} />}
              </button>
            ))}
          </div>
          <p className="t3-mpop__mode-note">{lead === 'local'
            ? `Asks ${cloud} only when it is stuck, and only with your OK.`
            : view.privacy.allFiles ? `${localName} does the file work on ${machine}; the lead never reads your files.` : `${localName} on ${machine} handles what you keep private.`}</p>
        </>
      )}

      {view.mode === null && <p className="t3-mpop__mode-note">Choose a mode to run new tasks.</p>}
      {xerxesListsModels(snap) && view.mode !== null && <div className="t3-mpop__col-head"><span>{view.mode === 'hybrid' ? 'Cloud lead' : 'Cloud model'}</span></div>}
    </div>
  )
}
