// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { desktopCall, desktopError, text, type RpcRecord } from './desktopRpc.js'
import { useDialogFocus } from './dialogFocus.js'
import { Markdown } from './markdown.js'
import { T3Icon, type T3IconName } from './T3Icons.js'

export function WorkspaceHeading({ title, description, children }: {
  title: string; description: string; children?: ReactNode
}) {
  return <div className="workspace-heading">
    <div><h2>{title}</h2><p className="desktop-page__note" id="workspace-page-description">{description}</p></div>
    <div className="workspace-heading__actions">{children}</div>
  </div>
}

interface Starter {
  title: string
  icon: T3IconName
  description: string
  prompt: string
}
export const agentStarters: readonly Starter[] = [
  { title: 'Code reviewer', icon: 'gitPr', description: 'Check a diff for bugs and missed edge cases',
    prompt: 'Review the current diff for regressions and missing edge cases. Cite the file and line for each finding and suggest a focused test. Leave the code unchanged.' },
  { title: 'Test writer', icon: 'checkCircle', description: 'Turn expected behavior into regression tests',
    prompt: 'Study the nearby tests and add small, deterministic tests for the requested behavior. Cover edge cases, run the focused suite and explain what each new test protects.' },
  { title: 'Debugger', icon: 'activity', description: 'Trace a failure to its cause and suggest a fix',
    prompt: 'Reproduce the reported failure, narrow it down to the smallest failing case and explain the root cause. Propose a minimal fix and a way to verify it.' },
  { title: 'Technical writer', icon: 'fileText', description: 'Keep guides and examples in sync with the code',
    prompt: 'Compare the documentation with the current implementation. Update stale instructions and examples in the project’s own style. Verify each command you document.' },
  { title: 'Performance analyst', icon: 'barChart', description: 'Find bottlenecks and measure the tradeoffs',
    prompt: 'Identify the slow path from available traces or local benchmarks. Report a baseline, rank the causes by impact and propose a reproducible measurement for each improvement.' },
  { title: 'UI reviewer', icon: 'layers', description: 'Check layout, keyboard access and interaction states',
    prompt: 'Review the interface at narrow and wide sizes. Check keyboard navigation, contrast, long labels and empty states. List reproducible problems and suggest specific changes.' },
]

export const scheduleStarters: readonly (Starter & { schedule: string })[] = [
  { title: 'Morning briefing', icon: 'inbox', schedule: '0 8 * * 1-5', description: 'Summarize recent commits and open work',
    prompt: 'Summarize local commits from the last working day and current changes. List unfinished work and suggest three priorities for today.' },
  { title: 'Nightly test report', icon: 'checkCircle', schedule: '0 2 * * *', description: 'Flag failing tests and possible causes',
    prompt: 'Run the project’s offline test suite. Summarize failures with the test name, relevant error and likely cause. Leave the code unchanged.' },
  { title: 'Weekly changelog', icon: 'gitBranch', schedule: '0 16 * * 5', description: 'Draft release notes from the week’s changes',
    prompt: 'Read this week’s local git history and draft release notes grouped by features, fixes and breaking changes. Include commit references and leave the draft in this workspace.' },
  { title: 'Documentation check', icon: 'fileText', schedule: '0 9 * * 1', description: 'Spot outdated instructions and missing examples',
    prompt: 'Compare changes from the last seven days with the project documentation. Report outdated examples and missing setup steps with file references. Leave the files unchanged.' },
]

export function WorkspaceStarters<T extends Starter>({ items, busy, onPick, caption }: {
  items: readonly T[]; busy: boolean; onPick: (item: T) => void; caption?: (item: T) => string
}) {
  return <section className="workspace-starters" aria-label="Templates">
    <h3>Start from a template</h3>
    <div className="workspace-starters__list">
      {items.map(item => <button type="button" className="workspace-starter" key={item.title}
        disabled={busy} onClick={() => onPick(item)}>
        <WorkspaceGlyph icon={item.icon} />
        <span className="workspace-starter__text">
          <span>{item.title}</span><small>{item.description}</small>
          {caption && <span className="workspace-starter__time"><T3Icon name="alarmClock" size={13} />{caption(item)}</span>}
        </span>
        <T3Icon name="arrowRight" size={16} />
      </button>)}
    </div>
  </section>
}

export function WorkspaceGlyph({ icon }: { icon: T3IconName }) {
  return <span className="workspace-glyph" data-glyph={icon}><T3Icon name={icon} size={20} /></span>
}

function capabilityIcon(name: string, tools: boolean): T3IconName {
  if (/git|commit|pull.request/i.test(name)) return 'gitBranch'
  if (/image|design|art|video|media|gif|diagram|draw/i.test(name)) return 'image'
  if (/review|check|test|eval/i.test(name)) return 'checkCircle'
  if (/agent|immortal|swarm/i.test(name)) return 'bot'
  if (/web|browser|url|search|research|arxiv/i.test(name)) return 'globe'
  if (/cpu|train|model|inference|kernel/i.test(name)) return 'cpu'
  if (/computer|desktop|screen/i.test(name)) return 'monitor'
  if (/shell|terminal|command|bash/i.test(name)) return 'terminal'
  if (/code|debug|patch|edit|dev/i.test(name)) return 'codeEditor'
  if (/email|inbox|message|slack/i.test(name)) return 'inbox'
  if (/time|schedul|remind/i.test(name)) return 'alarmClock'
  if (/cloud|plugin|server|mcp/i.test(name)) return 'server'
  if (/document|note|file|write|pdf|read/i.test(name)) return 'fileText'
  return tools ? 'wrench' : 'layers'
}

export function CapabilityGrid({ rows, tools, onPick }: {
  rows: readonly RpcRecord[]; tools: boolean; onPick: (row: RpcRecord) => void
}) {
  return <nav className="capability-grid" aria-label="Installed catalog">
    {rows.map(row => {
      const name = text(row.name)
      const description = text(row.description) || text(row.source)
      return <button type="button" key={name} className="capability-entry" aria-haspopup="dialog"
        title={description} onClick={() => onPick(row)}>
        <span className="capability-entry__head">
          <WorkspaceGlyph icon={capabilityIcon(name, tools)} />
          <span>{name}</span><T3Icon name="chevronRight" size={15} />
        </span>
        {description && <span className="capability-entry__description">{description}</span>}
      </button>
    })}
  </nav>
}

/** Keep the catalog mounted behind the reader so closing it restores the exact result and scroll position. */
export function CapabilityReader({ row, sessionKey, onClose, onUse }: {
  row: RpcRecord; sessionKey: string; onClose: () => void; onUse?: () => void
}) {
  const name = text(row.name)
  const skill = !!onUse
  const [detail, setDetail] = useState<{ instructions: string } | { error: string } | null>(null)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (!skill) return
    let current = true
    setDetail(null)
    void desktopCall(window.xerxes, sessionKey, 'capabilities.inspect', { name }).then(result => {
      if (!current) return
      const instructions = text(result.instructions)
      setDetail({ instructions: instructions + (result.truncated === true ? '\n\nPreview truncated. Source: ' + text(result.source) : '') })
    }).catch(error => { if (current) setDetail({ error: desktopError(error) }) })
    return () => { current = false }
  }, [name, sessionKey, skill, retry])
  return <WorkspaceReader name={name} icon={capabilityIcon(name, !skill)} onClose={onClose}
    footer={onUse && <button type="button" className="btn btn--solid" disabled={!detail || 'error' in detail} onClick={onUse}>Use in conversation <T3Icon name="arrowRight" /></button>}>
        {text(row.source) && <p className="studio-muted">{text(row.source)}</p>}
        {text(row.description) && <p>{text(row.description)}</p>}
        {!skill ? <details><summary>Tool definition</summary><pre className="studio-source">{JSON.stringify(row, null, 2)}</pre></details>
          : !detail ? <p role="status">Loading instructions…</p>
          : 'error' in detail ? <div role="alert"><p>{detail.error}</p><button className="btn" type="button" onClick={() => setRetry(value => value + 1)}>Retry</button></div>
          : <Markdown text={detail.instructions} />}
  </WorkspaceReader>
}

export function WorkspaceReader({ name, icon, onClose, children, footer }: {
  name: string; icon: T3IconName; onClose(): void; children: ReactNode; footer?: ReactNode
}) {
  const root = useRef<HTMLDivElement>(null)
  useDialogFocus(root)
  const content = <div className="atelier action-dialog-layer" onKeyDown={event => {
    if (event.key === 'Escape' && !event.nativeEvent.isComposing) {
      event.preventDefault()
      event.stopPropagation()
      onClose()
    }
  }}>
    <div className="action-dialog-scrim" aria-hidden="true" onClick={onClose} />
    <div ref={root} role="dialog" aria-modal="true" aria-label={name} tabIndex={-1} className="action-dialog capability-reader">
      <header>
        <WorkspaceGlyph icon={icon} /><h2>{name}</h2>
        <button className="action-dialog__close" type="button" aria-label="Close details" onClick={onClose}><T3Icon name="close" /></button>
      </header>
      <div className="action-dialog__body">
        {children}
      </div>
      {footer && <footer>{footer}</footer>}
    </div>
  </div>
  return typeof document === 'undefined' ? content : createPortal(content, document.body)
}

export function WorkspaceMessage({ icon, title, children }: {
  icon: T3IconName; title: string; children: ReactNode
}) {
  return <div className="workspace-message" role="status">
    <WorkspaceGlyph icon={icon} />
    <div><h3>{title}</h3><p>{children}</p></div>
  </div>
}
