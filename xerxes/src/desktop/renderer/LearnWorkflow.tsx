// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import { validWorkflowName, workflowModes, workflowProposal, type WorkflowDraft } from '../../runtime/workflowLearning.js'
import { desktopError } from './desktopRpc.js'
import { profileAvailable } from './profileClient.js'
import type { Snapshot, Store } from './store.js'

type WorkflowActions = Pick<Store, 'previewWorkflow' | 'proposeWorkflow'>

export function LearnWorkflow({ snap, actions }: { snap: Snapshot; actions: WorkflowActions }): ReactElement | null {
  const [open, setOpen] = useState(false), [name, setName] = useState('')
  const [draft, setDraft] = useState<WorkflowDraft>(), [modes, setModes] = useState('')
  const [busy, setBusy] = useState(false), [error, setError] = useState('')
  if (!profileAvailable(snap)) return null
  const blocked = busy || snap.connection !== 'online' || snap.turnActive || snap.learningReviewBusy
  const preview = draft && validWorkflowName(name) ? workflowProposal(name, draft.steps, modes).skill : undefined
  const cancel = () => { setOpen(false); setDraft(undefined); setName(''); setError('') }
  const submit = async () => {
    if (blocked || !validWorkflowName(name)) return
    setBusy(true); setError('')
    try {
      if (draft) { await actions.proposeWorkflow(name, draft, modes); cancel() }
      else {
        const result = await actions.previewWorkflow(name)
        setModes('0'.repeat(result.steps.length)); setDraft(result)
      }
    } catch (e) { setError(desktopError(e)); setDraft(undefined) }
    finally { setBusy(false) }
  }
  return <section className="learned-card learn-workflow" aria-label="Learn from this task">
    {!open ? <div className="learned-group__head">
      <div className="learned-group__heading"><h3>Turn a task into a skill</h3><p>Preview reusable steps from this chat’s last completed task</p></div>
      <button type="button" className="btn" disabled={blocked} onClick={() => setOpen(true)}>Learn from this task</button>
    </div> : <form onSubmit={event => { event.preventDefault(); void submit() }}>
      <h3>Learn from this task</h3>
      <p>Use a generic name without private details. Steps use placeholders instead of past inputs or results. Nothing runs or becomes active when you save.</p>
      <div className="learning-reason"><label>Skill name<input required autoFocus autoComplete="off" placeholder="update-module" maxLength={64} pattern="[a-z0-9]+(-[a-z0-9]+)*" value={name} disabled={busy} onChange={event => setName(event.currentTarget.value)} /></label></div>
      {name && !validWorkflowName(name) && <p className="studio-error">Use lowercase letters, numbers and single hyphens</p>}
      {draft && <div className="learning-preview">
        <h4>Edit checkpoints</h4>
        <div className="learning-review">{draft.steps.map((step, index) => <label key={index}>{index + 1}. {step} <select className="btn" disabled={busy} value={modes[index]} onChange={e => setModes(modes.slice(0, index) + e.currentTarget.value + modes.slice(index + 1))}>
          {workflowModes.map((label, mode) => <option key={mode} value={mode}>{label}</option>)}
        </select></label>)}</div>
        {preview && <><h4>Skill preview</h4><p>{preview.description}</p><pre className="studio-source">{preview.instructions}</pre></>}
      </div>}
      {error && <p className="studio-error" role="alert">{error}</p>}
      <div className="learning-review">
        <button type="submit" className="btn btn--solid" disabled={blocked || !validWorkflowName(name)}>{busy ? 'Working…' : draft ? 'Save for review' : 'Preview skill'}</button>
        <button type="button" className="btn btn--ghost" disabled={busy} onClick={cancel}>Cancel</button>
      </div>
    </form>}
  </section>
}
