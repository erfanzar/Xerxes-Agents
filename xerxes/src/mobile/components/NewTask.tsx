// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useState, type ReactElement } from 'react'

import { canMutate } from '../../client/hubStore.js'
import { useHubState, useServices } from '../context.js'
import { taskRoute } from '../routes.js'
import { workspaceLabel } from '../viewModel.js'
import { Glyph } from './Glyph.js'
import { SelectField, Sheet } from './Sheet.js'

const DRAFT_KEY = 'new-task'

function NewTaskSheet({ workspaceIds, initialWorkspaceId, onClose }: { readonly workspaceIds: readonly string[]; readonly initialWorkspaceId: string; readonly onClose: () => void }): ReactElement {
  const state = useHubState()
  const { controller, drafts, router } = useServices()
  const [workspaceId, setWorkspaceId] = useState(initialWorkspaceId)
  const [prompt, setPrompt] = useState(() => drafts.get(DRAFT_KEY))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | undefined>(undefined)
  const errorId = useId()
  const submit = async (): Promise<void> => {
    if (busy || !workspaceId || !controller.createTask) return
    setBusy(true); setError(undefined)
    try {
      const result = await controller.createTask(workspaceId, prompt)
      if (!result.ok) { setError(result.message); return }
      drafts.clear(DRAFT_KEY); onClose(); router.navigate(taskRoute(result.workspaceId, result.sessionId))
    } finally { setBusy(false) }
  }
  return (
    <Sheet title="New task" onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); void submit() }}>
        <SelectField label="Workspace" value={workspaceId} disabled={busy} onChange={setWorkspaceId}>
          {workspaceIds.map(id => <option key={id} value={id}>{workspaceLabel(state, id)}</option>)}
        </SelectField>
        <label className="field">
          <span>What should it do?</span>
          <textarea rows={4} value={prompt} disabled={busy} aria-invalid={error !== undefined ? true : undefined} aria-describedby={error !== undefined ? errorId : undefined} placeholder="Describe the work, or leave empty to start blank" onChange={e => { setPrompt(e.target.value); drafts.set(DRAFT_KEY, e.target.value) }} />
        </label>
        {error !== undefined ? <p id={errorId} role="alert" className="field-error">{error}</p> : null}
        <div className="actions"><button type="submit" className="btn btn-primary" disabled={busy || !workspaceId}>{busy ? 'Starting…' : 'Start task'}</button></div>
      </form>
    </Sheet>
  )
}

/** Opens the New task sheet, in the workspace used last. Says so when no workspace can take a task. */
export function NewTaskButton({ workspaceId }: { readonly workspaceId?: string | undefined }): ReactElement | null {
  const state = useHubState()
  const { controller } = useServices()
  const [open, setOpen] = useState(false)
  const writable = state.workspaceOrder.filter(id => canMutate(state, id))
  if (state.workspaceOrder.length === 0 || controller.createTask === undefined) return null
  const latest = Object.values(state.tasks).filter(t => writable.includes(t.workspaceId)).sort((a, b) => Date.parse(b.updatedAt) - Date.parse(a.updatedAt))[0]
  const initial = workspaceId !== undefined && writable.includes(workspaceId) ? workspaceId : latest?.workspaceId ?? writable[0]
  return (
    <>
      <button type="button" className="icon-btn" aria-haspopup="dialog" aria-label="New task" onClick={() => setOpen(true)}><Glyph name="plus" /></button>
      {!open ? null : initial === undefined
        ? <Sheet title="New task" onClose={() => setOpen(false)}><p className="hint">No workspace can take a task right now. Check that the machine is on and running Xerxes, then try again.</p></Sheet>
        : <NewTaskSheet workspaceIds={writable} initialWorkspaceId={initial} onClose={() => setOpen(false)} />}
    </>
  )
}
