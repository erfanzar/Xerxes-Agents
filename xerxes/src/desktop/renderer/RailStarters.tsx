// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useRef, useState } from 'react'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { WorkspaceGlyph } from './WorkspaceLibrary.js'
import { CopyButton } from './CopyButton.js'

type Suggestion = { title: string; icon: T3IconName; prompt: string }

export const sideStarters: readonly Suggestion[] = [
  { title: 'Summarize changes', icon: 'fileDiff', prompt: 'Summarize what this session has changed so far.' },
  { title: 'Explain the code', icon: 'layers', prompt: 'How do the files in scope fit together? Walk me through the main flow.' },
  { title: 'Check the reasoning', icon: 'messagesSquare', prompt: 'What assumptions does this approach rely on, and how could I check them?' },
]

const teamStarters: readonly Suggestion[] = [
  { title: 'Review a change', icon: 'gitPr', prompt: 'Review the current diff in parallel for regressions, missing tests and compatibility issues. Combine the findings into a single prioritized report. Leave files unchanged.' },
  { title: 'Investigate a failure', icon: 'activity', prompt: 'Investigate the failing tests. Split the work by failure, trace each cause and compare possible fixes. Report the evidence before editing.' },
  { title: 'Plan a feature', icon: 'workflow', prompt: 'Plan a feature across the interface, runtime and tests. Have each worker identify dependencies and risks, then combine the work into one implementation plan for ' },
]

export function RailStarters({ items, draft, choose }: { items: readonly Suggestion[]; draft: string; choose(prompt: string): void }) {
  const append = !!draft.trim() && !items.some(item => item.prompt === draft)
  return <div className="rail-starters" role="group" aria-label="Suggested prompts">
    {items.map(item => <button key={item.title} type="button" className="rail-suggestion" title={item.prompt}
      onClick={() => choose(append ? draft.trimEnd() + '\n' + item.prompt : item.prompt)}>
      <WorkspaceGlyph icon={item.icon} /><span>{item.title}</span><T3Icon name="arrowRight" />
    </button>)}
  </div>
}

export function ImmortalsDraft({ online, onPrepared }: { online: boolean; onPrepared(): void }) {
  const [task, setTask] = useState('')
  const [blocked, setBlocked] = useState(false)
  const input = useRef<HTMLTextAreaElement>(null)
  const command = '/immortals ' + task.trim()
  const change = (value: string) => { setBlocked(false); setTask(value) }
  return <section className="team-draft" aria-label="Prepare an Immortals task">
    <h4>Give the team a task</h4>
    <p>Workers tackle separate parts in parallel and share progress on this board.</p>
    <form className="team-draft__form" onSubmit={event => {
      event.preventDefault()
      if (!online || !task.trim()) return
      // Only a mounted, empty composer can claim this draft. Sending stays with the person.
      const request = new CustomEvent('xerxes:prepare-immortals', { detail: command, cancelable: true })
      if (window.dispatchEvent(request)) { setBlocked(true); return }
      change('')
      onPrepared()
    }}>
      <textarea rows={3} ref={input} aria-label="Immortals objective" placeholder="What should the team work on?"
        value={task} onChange={event => change(event.target.value)} />
      <div>
        <code>/immortals</code>
        <button type="submit" className="btn btn--solid" disabled={!online || !task.trim()}>Review in chat <T3Icon name="arrowRight" /></button>
      </div>
    </form>
    {!online && <p role="status">Reconnect to prepare this request in chat.</p>}
    {blocked && <div className="team-draft__warning">
      <p role="alert">Open an empty chat composer or copy the request. Your existing draft is unchanged.</p>
      <CopyButton text={command} label="Copy request" />
    </div>}
    <h5>Start from a template</h5>
    <RailStarters items={teamStarters} draft={task} choose={prompt => { change(prompt); input.current?.focus() }} />
    <details className="team-draft__help">
      <summary>How the board works</summary>
      <p>Send <code>/immortals &lt;task&gt;</code> in chat. The overview tracks the team, Board shows messages, and Graph maps collaboration.</p>
    </details>
  </section>
}
