// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'
import { record, records, text, type RpcRecord } from './desktopRpc.js'
import { PanelFeedback, useDesktopRequest } from './panelPrimitives.js'
import type { Snapshot } from './store.js'
import { T3Icon } from './T3Icons.js'
import { WorkspaceMessage } from './WorkspaceLibrary.js'

const EVENT_LABELS: Readonly<Record<string, string>> = {
  PreToolUse: 'Before a tool runs', PostToolUse: 'After a tool runs', PostToolUseFailure: 'After a tool fails', UserPromptSubmit: 'When you send a message',
  SessionStart: 'When a chat starts', SessionEnd: 'When a chat ends', Stop: 'When the agent finishes', SubagentStart: 'When a helper agent starts',
  SubagentStop: 'When a helper agent finishes', PreCompact: 'Before a chat is summarized', before_tool_call: 'Before a tool runs', after_tool_call: 'After a tool runs',
  after_tool_failure: 'After a tool fails', tool_permission_check: 'When a tool asks for permission', on_turn_start: 'When a turn starts', on_turn_end: 'When a turn ends',
  on_stop: 'When the agent finishes', on_session_start: 'When a chat starts', on_session_end: 'When a chat ends', on_compact: 'Before a chat is summarized',
}

/** `[ ! -f '/a/b/lint' ] || '/a/b/lint' hook` reads as `lint hook`, and `/bin/sh -c 'rex start || true'` as `rex start`. */
export function hookTitle(command: string): string {
  const shell = /^\S*\bsh -l?c (['"])([\s\S]*)\1$/.exec(command.trim())?.[2] ?? command
  const run = shell.replace(/^\s*\[[^\]]*\] \|\| /, '').split(/\|\||&&|[;|<>]|\s\d>/)[0]!.trim(), words = run.match(/'[^']*'|"[^"]*"|\S+/g) ?? []
  const [program = '', ...args] = words.map(word => word.replace(/^(['"])(.*)\1$/, '$2'))
  const name = [program.split('/').at(-1), ...args.filter(arg => !arg.startsWith('-')).slice(0, 2)].join(' ').trim()
  return name.length > 60 ? `${name.slice(0, 59)}…` : name || 'Hook'
}

const hookWhen = (event: string, matcher: string): string => [EVENT_LABELS[event] ?? event, matcher.replaceAll('|', ', ')].filter(Boolean).join(' · ')

export interface HookRow { key: string; title: string; when: string; command: string; result: string; failed: boolean; id: string; from: string }

const titleCase = (name: string): string => name.replace(/(^|[-_ ])(\w)/g, (_, gap: string, letter: string) => (gap ? ' ' : '') + letter.toUpperCase())
const hookFrom = (row: RpcRecord | undefined): string => (!row ? 'From your settings' : row.origin === 'skill' ? `From the ${titleCase(text(row.skill))} skill` : row.origin === 'claude-code' ? 'From Claude Code' : 'Added by you')
const whyOff = (row: RpcRecord): string => text(row.problem) || (row.state === 'other-app' ? 'Meant for another app: it would report this chat as one of theirs' : row.state === 'off' ? 'Turned off' : 'Not turned on')

/** The loaded hooks with their last result. Hooks from a configuration file the app does not change have no ID, so no button. */
export function loadedHooks(inspection: RpcRecord, known: readonly RpcRecord[]): HookRow[] {
  const recent = Array.isArray(inspection.recent) ? records(inspection.recent) : [], seen = new Map<string, number>()
  return records(inspection.hooks).map(hook => {
    const event = text(hook.event), index = (seen.get(event) ?? 0) + 1
    seen.set(event, index)
    const last = recent.filter(run => run.event === event && run.hookIndex === index).at(-1)
    const agentEvent = text(hook.agentEvent), matcher = text(hook.matcher)
    const own = known.find(row => text(row.command) === text(hook.command) && text(row.event) === agentEvent && text(row.matcher).replace(/^\*$/, '') === matcher)
    const failed = last?.status === 'failed'
    const result = !last ? own?.whenUsed === true ? 'Runs in chats that use the skill' : 'Has not run yet' : failed ? last.failureKind === 'timeout' ? 'Took too long last time' : 'Failed last time' : last.status === 'denied' ? 'Blocked the last call' : `Last run took ${Math.max(1, Number(last.durationMs) || 0)} ms`
    return { key: `${event}:${index}`, title: hookTitle(text(hook.command)), when: hookWhen(agentEvent || event, matcher), command: text(hook.command), result, failed, id: text(own?.id), from: hookFrom(own) }
  })
}

export function HooksPanel({ snap, query = '' }: { snap: Snapshot; query?: string }): ReactElement {
  const request = useDesktopRequest(snap.sessionKey)
  const [inspection, setInspection] = useState<RpcRecord | null>(null), [choices, setChoices] = useState<RpcRecord | null>(null)
  const load = async () => {
    const available = await request.call('slash', { command: '/hooks available', quiet: true }), loaded = await request.call('slash', { command: '/hooks list', quiet: true })
    if (!request.alive.current) return
    setChoices(record(available.choices)); setInspection(record(loaded.inspection))
  }
  const change = (command: string) => void request.run(async () => { await request.call('slash', { command, quiet: true }); await load() })
  useEffect(() => { if (snap.connection === 'online') void request.run(load) }, [snap.connection])
  return <HooksView query={query} inspection={inspection} choices={choices} busy={request.busy || snap.connection !== 'online'} feedback={<PanelFeedback busy={request.busy} error={request.error} />} change={change} />
}

export function HooksView({ inspection, choices, busy, feedback, change, query = '' }: {
  inspection: RpcRecord | null; choices: RpcRecord | null; busy: boolean; feedback?: ReactElement; change: (command: string) => void; query?: string
}): ReactElement {
  const available = choices ? records(choices.hooks) : []
  const needle = query.trim().toLowerCase(), matches = (...parts: string[]) => !needle || parts.join(' ').toLowerCase().includes(needle)
  const running = inspection && choices ? loadedHooks(inspection, [...records(choices.saved), ...available.filter(hook => hook.added === true)]) : []
  const hooks = running.filter(hook => matches(hook.when, hook.from, hook.command))
  const resting = available.filter(hook => hook.added !== true && matches(hookWhen(text(hook.event), text(hook.matcher)), hookFrom(hook), text(hook.command)))
  const problems = inspection && Array.isArray(inspection.errors) ? inspection.errors.map(text).filter(Boolean) : []
  return <div className="hooks-panel">
    <p className="hooks-panel__intro">Hooks are commands that run at set moments. They can check a tool call before it runs and tell the agent what to fix. Xerxes turns on the ones your skills need by itself.</p>
    {feedback}
    <section aria-labelledby="hooks-active">
      <div className="history-summary">
        <h3 id="hooks-active">Running{inspection && <span className="catalog-count">{hooks.length}</span>}</h3>
        <button type="button" className="btn btn--ghost" disabled={busy} aria-label="Reload hooks" title="Reload hooks" onClick={() => change('/hooks reload')}><T3Icon name="refresh" /></button>
      </div>
      {problems.map(problem => <p className="studio-error" role="alert" key={problem}>{problem}</p>)}
      {running.length > 0 && !hooks.length && <p className="hooks-panel__intro" role="status">No running hook matches</p>}
      {inspection && !running.length && <WorkspaceMessage icon="activity" title="No hooks running">When you install a skill that has hooks, they start by themselves and show up here.</WorkspaceMessage>}
      {hooks.map(hook => <article className="history-row" key={hook.key}>
        <div className="history-row__body">
          <div className="history-row__title">{hook.when}</div>
          <div className="history-row__meta"><span>{hook.from}</span><span>{hook.title}</span><span data-failed={hook.failed || undefined}>{hook.result}</span></div>
          <code className="hooks-panel__command" title={hook.command}>{hook.command}</code>
        </div>
        {hook.id && <button type="button" className="btn" disabled={busy} aria-label={`Turn off: ${hook.when}, ${hook.title}`} onClick={() => change(`/hooks remove ${hook.id}`)}>Turn off</button>}
      </article>)}
    </section>
    {resting.length > 0 && <section aria-labelledby="hooks-resting">
      <div className="history-summary"><h3 id="hooks-resting">Not running<span className="catalog-count">{resting.length}</span></h3></div>
      {resting.map(hook => <article className="history-row" key={text(hook.id)}>
        <div className="history-row__body">
          <div className="history-row__title">{hookWhen(text(hook.event), text(hook.matcher))}</div>
          <div className="history-row__meta"><span>{hookFrom(hook)}</span><span>{hookTitle(text(hook.command))}</span><span data-failed={text(hook.problem) ? true : undefined}>{whyOff(hook)}</span></div>
          <code className="hooks-panel__command" title={text(hook.command)}>{text(hook.command)}</code>
        </div>
        {!text(hook.problem) && <button type="button" className="btn" disabled={busy} aria-label={`Turn on: ${hookWhen(text(hook.event), text(hook.matcher))}, ${hookTitle(text(hook.command))}`} onClick={() => change(`/hooks add ${text(hook.id)}`)}>Turn on</button>}
      </article>)}
    </section>}
  </div>
}
