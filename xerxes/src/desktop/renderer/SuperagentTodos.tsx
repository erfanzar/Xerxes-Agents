// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import { AgentOrb } from './AgentOrb.js'
import { T3Icon } from './T3Icons.js'
import type { TodoItem } from './todoState.js'

export interface SuperagentTodoList { readonly revision: number; readonly items: readonly TodoItem[] }
export const EMPTY_SUPERAGENT_TODOS: SuperagentTodoList = Object.freeze({ revision: 0, items: Object.freeze([]) as readonly TodoItem[] })

const STATE_TEXT = { completed: 'completed', in_progress: 'in progress', pending: 'pending' } as const

/**
 * XERXES's live checklist, drawn with the native composer task-summary markup.
 * Open while work remains, compact once everything is completed, absent when empty.
 */
export function SuperagentTodos({ list, working }: { readonly list: SuperagentTodoList; readonly working: boolean }): ReactElement | null {
  const [pref, setPref] = useState<boolean | null>(null)
  const todos = list.items
  if (todos.length === 0) return null
  const done = todos.filter(i => i.status === 'completed').length, remaining = todos.length - done
  const current = todos.find(i => i.status === 'in_progress'), next = current ?? todos.find(i => i.status === 'pending')
  const expanded = pref ?? remaining > 0
  const toggle = (): void => setPref(!expanded)
  const orb = (size: number) => <AgentOrb size={size} state={working ? 'working' : 'breathing'} live={working} />
  return (
    <section className="composer-task-summary superagent-todos" aria-label="To-dos" data-complete={remaining === 0 || undefined}>
      <div className="composer-task-summary__todos">
        <div className="composer-task-summary__row">
          <button type="button" className="composer-task-summary__main" aria-expanded={expanded} onClick={toggle} title={next?.content ?? 'All to-dos completed'}>
            <span className="composer-task-summary__label">{current && orb(12)}{current ? 'Doing' : next ? 'Next' : 'To-dos'}</span>
            <span className="composer-task-summary__text">{next?.content ?? 'All to-dos completed'}</span>
            <span className="composer-task-summary__status">{remaining > 0 ? `${remaining} left · ${done}/${todos.length}` : `${done}/${todos.length}`}</span>
          </button>
          <button type="button" className={`composer-task-summary__toggle${expanded ? ' is-open' : ''}`} aria-expanded={expanded}
            aria-label={expanded ? 'Hide to-dos' : 'Show to-dos'} title={expanded ? 'Hide to-dos' : 'Show to-dos'} onClick={toggle}><T3Icon name="chevronRight" size={12} /></button>
        </div>
        {expanded && <ol className="composer-task-summary__steps" aria-label="Steps">
          {todos.map((item, i) => <li key={`${item.id}:${i}`} data-state={item.status}>
            <span className="composer-task-summary__mark" aria-hidden="true">{item.status === 'completed' ? <T3Icon name="check" size={11} /> : item.status === 'in_progress' ? orb(16) : null}</span>
            <span className="composer-task-summary__step-text">{item.content}</span><span className="sr-only">{STATE_TEXT[item.status]}</span>
          </li>)}
        </ol>}
      </div>
    </section>
  )
}
