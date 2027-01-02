// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { SupervisorConfirmation } from '../../client/hubParsers.js'
import { isOpenCard } from '../../client/supervisorRecords.js'

/** Autopilot's own actions never wait for the owner, so even a running one is a line in the thread, not a card. */
export const needsDecision = (item: SupervisorConfirmation): boolean => isOpenCard(item) && item.auto !== true

const LABELS = new Map<string, readonly [string, string]>([
  ['task.start', ['Start a task', 'Task start']], ['task.steer', ['Steer this task', 'Task update']],
  ['task.stop', ['Stop this task', 'Stop request']], ['agent.message', ['Message an agent', 'Agent message']],
  ['goal.set', ['Set the goal', 'Goal change']], ['model.set', ['Change the model', 'Model change']],
  ['workspace.write', ['Write a file', 'File write']], ['workspace.edit', ['Edit a file', 'File edit']],
  ['swarm.launch', ['Launch a worker', 'Worker launch']], ['swarm.post', ['Post to the board', 'Board post']],
  ['risk.execute', ['Allow this high-risk action', 'High-risk action']],
])

/** Use structured tool/state for labels. Never infer approval from user or assistant prose. */
export function supervisorAction(item: SupervisorConfirmation) {
  const run = item.tool === 'workspace.run', preview = item.runPreview
  const script = preview ? preview.kind === 'script' : item.summary.startsWith('Run workspace script')
  const [title, label] = run ? (script ? ['Run workspace script', 'Script'] as const : ['Run workspace command', 'Command'] as const)
    : LABELS.get(item.tool) ?? ['Allow this action', item.tool]
  const detail = preview?.text ?? item.detail ?? (run ? item.summary.replace(/^Run workspace (script|command): /, '')
    : item.tool === 'task.start' ? item.summary.replace(/^Start a new task: /, '') : item.summary)
  const status = item.state === 'confirmed' ? item.auto ? 'sent automatically' : 'approved' : isOpenCard(item) ? 'in progress' : item.state
  return { title, label, status, detail, run, script, shortened: !preview && item.detail === undefined && /…$/.test(item.summary) }
}
