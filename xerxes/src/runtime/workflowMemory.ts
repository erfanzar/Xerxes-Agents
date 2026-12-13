// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import { ValidationError } from '../core/errors.js'
import { AgentMemory, AgentMemoryScope } from '../memory/agentMemory.js'
import { findCredentialPatterns } from '../security/promptScanner.js'

export const WORKFLOW_MEMORY_FILE = 'WORKFLOW.md'
export const WORKFLOW_TOPIC_DIRECTORY = 'topics'
export const MAX_WORKFLOW_MEMORY_CHARACTERS = 2_000
export const EXPLICIT_MEMORY_MARKERS = Object.freeze(['remember', 'keep in memory', 'save this', 'note this', 'note that', 'for your memory', 'my workflow', 'real workflow'])
export const PROJECT_WORKFLOW_MARKERS = Object.freeze(['workflow', 'big project', 'big projects', 'large project', 'large projects', 'large repo', 'large repos', 'codebase', 'codebases', 'project'])
export const PROJECT_MEMORY_INTENTS = Object.freeze(['remember', 'save', 'learn', 'understand', 'use this', 'always know', 'keep track'])

export interface WorkflowMemoryCapture {
  readonly captured: boolean; readonly path?: string; readonly scope?: AgentMemoryScope
  readonly reason?: 'credential_blocked' | 'duplicate' | 'empty' | 'memory_unavailable' | 'no_signal' | 'too_long' | 'write_rejected'
}
export interface CaptureWorkflowMemoryOptions { readonly clock?: () => Date; readonly projectRoot?: string }

export async function captureUserWorkflowMemory(userMessage: string, memory: AgentMemory | undefined, options: CaptureWorkflowMemoryOptions = {}): Promise<WorkflowMemoryCapture> {
  const message = userMessage.trim()
  if (!message) return { captured: false, reason: 'empty' }
  if (!shouldCaptureWorkflowMemory(message)) return { captured: false, reason: 'no_signal' }
  if (!memory) return { captured: false, reason: 'memory_unavailable' }
  if (message.length > MAX_WORKFLOW_MEMORY_CHARACTERS) return { captured: false, reason: 'too_long' }
  if (findCredentialPatterns(message).length > 0) return { captured: false, reason: 'credential_blocked' }

  const scope = memory.hasProjectScope() ? AgentMemoryScope.PROJECT : AgentMemoryScope.GLOBAL
  const path = workflowMemoryTopicPath(message)
  for (const candidate of [path, WORKFLOW_MEMORY_FILE]) {
    try { if ((await memory.read(scope, candidate)).includes(message)) return { captured: false, reason: 'duplicate', scope } }
    catch (error) { if (!(error instanceof ValidationError)) throw error }
  }
  const note = formatWorkflowMemoryNote(message, {
    ...(options.clock === undefined ? {} : { clock: options.clock }),
    ...(options.projectRoot === undefined ? {} : { projectRoot: options.projectRoot }),
  })
  try { return { captured: true, scope, path: (await memory.write(scope, path, note)).path } }
  catch (error) { if (error instanceof ValidationError) return { captured: false, reason: 'write_rejected', scope }; throw error }
}

export function shouldCaptureWorkflowMemory(message: string): boolean {
  const normalized = message.trim().toLowerCase()
  if (!normalized) return false
  if (EXPLICIT_MEMORY_MARKERS.some(m => normalized.includes(m))) return true
  return normalized.includes('want') && PROJECT_WORKFLOW_MARKERS.some(m => normalized.includes(m)) && PROJECT_MEMORY_INTENTS.some(i => normalized.includes(i))
}

export function workflowMemoryTopicPath(message: string): string {
  const normalized = message.trim().toLowerCase()
  const slug = normalized.replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').split('-').filter(Boolean).slice(0, 6).join('-') || 'note'
  const digest = new Bun.CryptoHasher('sha256').update(normalized).digest('hex').slice(0, 8)
  return `${WORKFLOW_TOPIC_DIRECTORY}/workflow-${slug}-${digest}.md`
}

export function formatWorkflowMemoryNote(message: string, options: CaptureWorkflowMemoryOptions = {}): string {
  const instruction = message.trim()
  if (!instruction) throw new ValidationError('message', 'must be a non-empty workflow instruction', message)
  const now = options.clock?.() ?? new Date()
  if (Number.isNaN(now.valueOf())) throw new ValidationError('clock', 'must return a valid date')
  const root = options.projectRoot?.trim()
  const projectLine = root ? `\n- **Project root:** \`${resolve(root)}\`` : ''
  const single = instruction.replace(/\s+/g, ' ').trim()
  const lead = (max: number) => {
    const s = single.split(/(?<=[.!?])\s/)[0] ?? single
    return (s.length <= max ? s : s.slice(0, max - 3).trimEnd() + '...').replace(/[\r\n]+/g, ' ').trim()
  }
  return `---\nname: workflow: ${lead(60)}\ndescription: User workflow instruction: ${lead(160)}\ntype: workflow\n---\n\n# User workflow note\n\n- **Recorded:** ${now.toISOString()}${projectLine}\n\n**Instruction:** ${instruction}\n`
}
