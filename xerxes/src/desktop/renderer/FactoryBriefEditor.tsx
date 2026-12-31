// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useId, useRef, useState, type ReactElement } from 'react'
import {
  FACTORY_COMMAND_LENGTH, FACTORY_MAX_CHECKS, validateFactoryBrief,
  type FactoryAction, type FactoryBrief, type FactoryBriefProblem, type FactoryRun,
} from '../../client/factory.js'
import type { FactoryBoardRow } from '../../client/factoryBoard.js'
import { AskBox } from './FactoryAskBox.js'
import { AcceptanceCases } from './FactoryReport.js'
import { factoryInline, FactoryText } from './FactoryText.js'
import { T3Icon } from './T3Icons.js'
import { factoryBriefEdit, rememberFactoryBrief, type FactoryBuildOptions } from './factoryView.js'

interface BriefEditorProps {
  run: FactoryRun
  brief: FactoryBrief
  problemCheck?: number
  jobs?: readonly FactoryBoardRow[]
  busy: boolean
  onAction: (input: FactoryAction) => void | Promise<boolean>
  onStop: () => void
  /** Set when the thread's approval policy asks about every command and edit. Opens the policy. */
  onApprovals?: () => void
}

type PaperField = 'outcome' | 'scope' | 'constraints'
type CheckField = 'description' | 'command'
const fields: readonly PaperField[] = ['outcome', 'scope', 'constraints']
const hints = { outcome: 'What should be different?', scope: 'What should change?', constraints: 'What must stay the same?' }
const title = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1)

type Problem = FactoryBriefProblem | { field: 'dependency'; message: string; index?: never }

function fixLabel({ field, index }: Problem): string {
  if (field === 'add' || field === 'remove') return 'Fix checks'
  if (field === 'edits') return 'Fix unlocked files'
  return index === undefined ? `Fix ${field}` : `Fix check ${index + 1} ${field}`
}

export function BriefEditor({ run, brief, problemCheck, busy, onAction, onStop, jobs, onApprovals }: BriefEditorProps): ReactElement {
  const editor = useRef<HTMLElement>(null)
  const errorId = useId()
  const [restored] = useState(() => factoryBriefEdit(run))
  const [{ draft, options }, displayDraft] = useState(() => ({
    draft: restored?.draft ?? brief,
    options: restored?.options ?? { fullReview: run.workflow?.fullReview ?? false,
      render: run.workflow?.render ?? false, localAccess: run.workflow?.localAccess ?? false, waitingFor: '' },
  }))
  const { fullReview, render, localAccess, waitingFor } = options
  // What is typed, blank lines included. The draft keeps only the paths.
  const [unlocked, setUnlocked] = useState(() => draft.edits?.join('\n') ?? '')
  const [wish, setWish] = useState(restored?.wish ?? '')
  const peers = run.workspaceId ? [] : jobs?.filter(job => job.id !== run.id && job.sessionId !== run.sessionId && job.status !== 'stopped' && job.waitingFor !== run.id)
  const missingPeer = !!waitingFor && !peers?.some(job => job.id === waitingFor)
  const { checks } = draft
  const validated = validateFactoryBrief(draft)
  const problem: Problem | undefined = validated.problem ?? (missingPeer
    ? { message: 'Choose an available job or remove the dependency', field: 'dependency' } : undefined)
  const problemPane = problem?.index !== undefined || problem?.field === 'add' ? 'checks' : 'brief'
  const suggested = problemCheck ?? restored?.failedCheck
  const initialCheck = problem ? problem.index : suggested !== undefined && checks[suggested] ? suggested : undefined
  const [pane, setPane] = useState<'brief' | 'checks'>(initialCheck === undefined ? problemPane : 'checks')
  const [open, setOpen] = useState<number | undefined>(initialCheck)
  const invalid = (field: Problem['field'], index?: number) => problem?.field === field && problem.index === index
    ? { 'aria-invalid': true, 'aria-describedby': errorId } : {}
  const setDraft = (next: FactoryBrief, nextOptions = options): void => {
    if (busy) return
    rememberFactoryBrief(run, next, { options: nextOptions, wish })
    displayDraft({ draft: next, options: nextOptions })
  }
  const ask = (text: string): void => {
    rememberFactoryBrief(run, draft, { options, wish: text, ...(restored?.failedCheck === undefined ? {} : { failedCheck: restored.failedCheck }) })
    setWish(text)
  }
  const setOptions = (change: Partial<FactoryBuildOptions>): void => setDraft(draft, { ...options, ...change })
  const unlock = (text: string): void => {
    if (busy) return
    setUnlocked(text)
    const { edits: _edits, ...rest } = draft, files = [...new Set(text.split('\n').map(line => line.trim()).filter(Boolean))]
    setDraft(files.length ? { ...rest, edits: files } : rest)
  }
  const update = (index: number, field: CheckField, value: string): void => {
    setDraft({ ...draft, checks: checks.map((check, i) => i === index ? { ...check, [field]: value } : check) })
  }
  // Wait for React to mount the selected row and for the narrow layout to reveal its pane.
  const focus = (field: Problem['field'] | `edit-${number}`): void => {
    requestAnimationFrame(() => {
      const control = editor.current?.querySelector<HTMLElement>(`[data-field="${field}"]`)
      const details = control?.closest('details')
      if (details) details.open = true
      control?.focus()
    })
  }
  const fix = (): void => {
    if (busy || !problem) return
    setPane(problemPane)
    if (problem.index !== undefined) setOpen(problem.index)
    focus(problem.field)
  }
  const edit = (index: number): void => {
    if (busy) return
    setPane('checks')
    setOpen(index)
    focus(problem?.index === index ? problem.field : 'description')
  }
  const add = (): void => {
    if (busy || checks.length >= FACTORY_MAX_CHECKS) return
    setDraft({ ...draft, checks: [...checks, { description: '', command: '' }] })
    edit(checks.length)
  }
  const remove = (index: number): void => {
    if (busy || checks.length <= 1) return
    setDraft({ ...draft, checks: checks.filter((_, i) => i !== index) })
    setOpen(undefined)
    focus(`edit-${Math.min(index, checks.length - 2)}`)
  }
  const done = (index: number): void => {
    if (busy) return
    if (problem?.index === index) return fix()
    setOpen(undefined)
    focus(`edit-${index}`)
  }
  const chosen = [fullReview && 'Full review', render && 'Rendered preview', localAccess && 'Local ports and GPU', waitingFor && 'Waits for another job'].filter(Boolean)
  const start = (): void => {
    if (busy || problem || !validated.brief) return
    onAction({ action: 'start', brief: validated.brief, window: 'open',
      ...(waitingFor ? { waitingFor } : {}), ...(fullReview ? { fullReview } : {}), ...(render ? { render } : {}), ...(localAccess ? { localAccess } : {}) })
  }
  // An unsent request comes first. Starting the build would silently skip it.
  const asking = !!wish.trim()
  const send = async (): Promise<void> => {
    if (busy || !asking) return
    if (await onAction({ action: 'revise', text: wish.trim(), ...(validated.brief ? { brief: validated.brief } : {}) })) setWish('')
  }
  const controls = <>
    {problem && !asking ? <div className="factory-problem">
      <p id={errorId} role="status" className="factory-note">{problem.message}</p>
      <button type="button" className="factory-quiet" disabled={busy} onClick={fix}>{fixLabel(problem)}</button>
    </div> : <p className="factory-note">{asking ? validated.brief ? 'Darius rewrites the brief with this. Nothing is built yet' : 'Darius rewrites the brief with this. Your own edits have a problem, so they are left out'
      : onApprovals ? <>This thread asks before every new command and edit, so the build will wait for you. <button type="button" className="linkish" onClick={onApprovals}>Change approvals</button></>
        : 'Runs until every check passes. You can stop it at any time, and nothing is applied without you'}</p>}
    <div className="factory-controls">
      {asking ? <>
        <button type="button" className="factory-quiet" disabled={busy} onClick={() => ask('')}>Discard</button>
        <button type="button" className="btn btn--solid" disabled={busy} onClick={send}>Update brief</button>
      </> : <>
        {run.proposal && <button type="button" className="factory-quiet" disabled={busy} onClick={() => onAction({ action: 'continue' })}>Retry planner</button>}
        <button type="button" className="factory-quiet" disabled={busy} onClick={onStop}>Stop</button>
        <button type="button" className="btn btn--solid" disabled={busy || !!problem} onClick={start}>Start build</button>
      </>}
    </div>
  </>
  return <section ref={editor} className="factory-editor" data-pane={pane} aria-label="Build brief">
    <div className="factory-brief-switch" role="group" aria-label="Editor page">
      <button type="button" aria-pressed={pane === 'brief'} onClick={() => setPane('brief')}>Brief</button>
      <button type="button" aria-pressed={pane === 'checks'} onClick={() => setPane('checks')}>Checks ({checks.length})</button>
    </div>
    <div className="factory-brief-grid">
      {!!run.concerns?.length && <section className="factory-concerns" aria-label="Open questions">
        <h2>{run.concerns.length === 1 ? 'One open question' : `${run.concerns.length} open questions`}</h2>
        <ul>{run.concerns.map((text, i) => <li key={i}><FactoryText text={text} /></li>)}</ul>
        <p className="factory-note">Answer in the box below, or start the build as it is</p>
      </section>}
      <section className="factory-brief-page">
        <h2>Build brief</h2>
        <div className="factory-fields">
          {fields.map(field => <label key={field}>
            <span>{title(field)}{field === 'constraints' && ' (optional)'} <T3Icon name="edit" size={12} /></span>
            <textarea data-field={field} rows={1} maxLength={4000} placeholder={hints[field]} value={draft[field]} disabled={busy}
              {...invalid(field)} onChange={e => setDraft({ ...draft, [field]: e.currentTarget.value })} />
            {/* What the field shows until it is focused. The text field stays the one that is read, tabbed to and edited. */}
            {draft[field].trim() && <div className="factory-field-view" aria-hidden="true" inert><FactoryText text={draft[field]} /></div>}
          </label>)}
          <label>
            <span>Unlocked files (optional) <T3Icon name="edit" size={12} /></span>
            <textarea data-field="edits" className="factory-command" rows={1} maxLength={20_000} spellCheck={false} autoCapitalize="off" value={unlocked} disabled={busy}
              placeholder="Existing tests, manifests and settings are locked. List one path per line to let this build change it" {...invalid('edits')} onChange={e => unlock(e.currentTarget.value)} />
          </label>
        </div>
      </section>
      <section className="factory-check-page" aria-label="Planned checks">
        <div className="factory-line factory-heading">
          <h2>Checks <span>{checks.length}</span></h2>
          <button type="button" className="factory-quiet" data-field="add" disabled={busy || checks.length >= FACTORY_MAX_CHECKS} onClick={add}>Add check</button>
        </div>
        <ol className="factory-check-list">
          {checks.map((check, index) => {
            const label = `Check ${index + 1}`
            const description = check.description.trim() || 'Untitled check'
            return <li key={index}>{open === index ? <div className="factory-check">
              <div className="factory-line">
                <h3>{label}</h3>
                <button type="button" className="factory-quiet" data-field="remove" aria-label={`Remove check ${index + 1}`}
                  disabled={busy || checks.length <= 1} onClick={() => remove(index)}>Remove</button>
              </div>
              <label>What should pass
                <textarea rows={1} data-field="description" aria-label={`${label} description`} maxLength={600} placeholder="Describe the expected result"
                  disabled={busy} value={check.description} {...invalid('description', index)} onChange={e => update(index, 'description', e.currentTarget.value)} />
              </label>
              <label>Command
                <textarea rows={1} data-field="command" className="factory-command" aria-label={`${label} command`} maxLength={FACTORY_COMMAND_LENGTH}
                  placeholder="bun test" spellCheck={false} autoCapitalize="off" disabled={busy} value={check.command}
                  {...invalid('command', index)} onChange={e => update(index, 'command', e.currentTarget.value)} />
              </label>
              <div className="factory-line">
                <small className="factory-note">Runs in the isolated copy</small>
                <button type="button" className="btn" disabled={busy} onClick={() => done(index)}>Done</button>
              </div>
            </div> : <button type="button" className="factory-check-row" data-field={`edit-${index}`}
              aria-label={`Edit check ${index + 1}: ${description}`} disabled={busy} onClick={() => edit(index)}
              aria-describedby={problem?.index === index ? errorId : undefined}>
              <span className="factory-check-number">{index + 1}</span><span>{factoryInline(description)}</span><T3Icon name="edit" size={14} />
            </button>}</li>
          })}
        </ol>
        <p className="factory-note">Select a check to edit its command. Quote paths and test names that contain spaces</p>
      </section>
      {/* Under both columns, so opening one never leaves half the page empty. */}
      <section className="factory-brief-more" aria-label="Options and background">
        <details className="factory-options">
          <summary>Build options{chosen.length > 0 && <span>{chosen.join(' · ')}</span>}</summary>
          <label><input type="checkbox" checked={fullReview} disabled={busy} onChange={e => setOptions({ fullReview: e.currentTarget.checked })} />
            <span>Full review<small>Require Code, Security, UI and UX even when risk or project settings would select fewer reviewers</small></span>
          </label>
          <label><input type="checkbox" checked={render} disabled={busy} onChange={e => setOptions({ render: e.currentTarget.checked })} />
            <span>Require a rendered preview<small>Blocks handoff without a verified layout. Only standalone HTML without scripts or external resources is supported</small></span>
          </label>
          <label><input type="checkbox" checked={localAccess} disabled={busy} onChange={e => setOptions({ localAccess: e.currentTarget.checked })} />
            <span>Local ports and GPU<small>Lets checks start servers on this computer, connect to ones already running here and compile Metal shaders. The internet stays blocked</small></span>
          </label>
          {!run.workspaceId && (peers?.length || waitingFor ? <label className="factory-prerequisite">Wait for another job
            <select data-field="dependency" disabled={busy} value={waitingFor} {...invalid('dependency')} onChange={e => setOptions({ waitingFor: e.currentTarget.value })}>
              <option value="">No dependency</option>
              {missingPeer && <option value={waitingFor} disabled>Job unavailable</option>}
              {peers?.map(job => <option key={job.id} value={job.id}>{job.title}</option>)}
            </select>
            <small>The build starts from a fresh copy after you apply that job</small>
          </label> : !jobs && <p className="factory-note">Open Jobs first to choose a build to wait for</p>)}
        </details>
        {!!run.cases?.length && <details className="factory-context factory-cases">
          <summary>Acceptance cases <span>{run.cases.length}</span></summary>
          <AcceptanceCases run={run} />
        </details>}
        <details className="factory-context"><summary>Original request</summary><FactoryText text={run.request} /></details>
      </section>
    </div>
    <footer className="factory-start">
      {run.brief ? <AskBox label="Ask for a change to this brief" text={wish} setText={ask} busy={busy} onSend={send}
        placeholder={run.concerns?.length ? 'Answer the questions, or ask for a change' : 'Ask for a change to this brief'}>{controls}</AskBox>
        : <div className="factory-line">{controls}</div>}
    </footer>
  </section>
}
