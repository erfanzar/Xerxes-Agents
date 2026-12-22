// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'
import type { ReflectionProposal } from './reflection.js'

// The only vocabulary that can cross from tool execution into a draft. The
// renderer uses the same templates for local edits; the daemon rebuilds them
// from its own evidence, never from instructions or tool calls sent by a client.
const instructions = {
  discover: 'Check which approved tools are available for {task}. Stop if the required capability is unavailable.',
  locate: 'Locate candidate files for {task} within {workspace}. Confirm the intended scope before proceeding.',
  search: 'Search {workspace} for {symbol} and check its callers and related tests.',
  read: 'Read the current {source_file} and identify the behavior relevant to {task}.',
  edit: 'Make the smallest authorized {change} in {source_file}. Preserve unrelated edits and inspect the diff.',
  patch: 'Review the affected files, then apply {change} as one scoped patch. Check the resulting diff.',
  write: 'Prepare {new_file} from the current requirements. Check for an existing file and do not overwrite without permission.',
  test: 'Choose the documented project test runner for {test_target}. Run the focused tests and check the exit status and assertions.',
  check: 'Run the documented project check for {check_target}. Inspect its diagnostics and require a successful exit.',
  apps: 'Identify the intended {application} from the available applications.',
  capture: 'Inspect the current {application} window with permission. Prefer accessibility labels to identify {control}.',
  click: 'Inspect the live window, confirm the purpose of {control}, activate it once and verify the result.',
  fill: 'Locate {field} in the current window and verify focus. Enter the newly supplied non-sensitive {field_value} and check it before continuing.',
}
export type WorkflowStep = keyof typeof instructions
export interface WorkflowDraft { readonly source: string; readonly steps: readonly WorkflowStep[] }
export const workflowModes = ['Standard', 'Confirm first', 'Verify afterwards'] as const
const maxSteps = 32
export const validWorkflowName = (name: string): boolean => name.length <= 64 && /^[a-z0-9]+(?:-[a-z0-9]+)*$/u.test(name)
export const validWorkflowDraft = (value: unknown): value is WorkflowDraft => isRecord(value)
  && typeof value.source === 'string' && /^[a-f0-9-]{36}$/u.test(value.source)
  && Array.isArray(value.steps) && value.steps.length > 0 && value.steps.length <= maxSteps
  && value.steps.every(s => typeof s === 'string' && Object.hasOwn(instructions, s))

export function workflowProposal(target: string, steps: readonly WorkflowStep[], modes = '0'.repeat(steps.length)): ReflectionProposal & { kind: 'skill_create' } {
  if (!validWorkflowName(target)) throw new Error('Choose a lowercase skill name of up to 64 characters, using letters, numbers and single hyphens.')
  if (!steps.length || steps.length > maxSteps || modes.length !== steps.length || !/^[012]+$/u.test(modes)) throw new Error('Invalid workflow edits. Preview the task again.')
  const lines = steps.map((step, i) => {
    const before = modes[i] === '1' ? 'Ask for confirmation before this step. ' : ''
    const after = modes[i] === '2' ? ' Verify against {expected_result} before continuing.' : ''
    return `${i + 1}. ${before}${instructions[step]}${after}`
  })
  const parameters = [...new Set(lines.join('\n').match(/\{[a-z_]+\}/gu))]
  return {
    kind: 'skill_create', target,
    rationale: 'The user selected a completed task. [ACTION] lists the verified operations in order, not their inputs or results.',
    evidence: [`[ACTION] ${steps.join(' → ')}`],
    skill: {
      description: `Use when the user requests ${target.replaceAll('-', ' ')}. Adapt the reviewed procedure to the current task.`,
      instructions: [
        'Confirm the current task, scope and success criteria. Ask for missing inputs and resolve each placeholder for the current step.',
        `Inputs: ${parameters.join(', ')}`,
        'Never replay previous inputs or actions. Recheck current state and permissions at each step. Ask before consequential changes or external actions. Stop on uncertainty or failure.',
        '', ...lines, '', 'Verify the outcome against the requested criteria. Report what was checked and any unresolved issues.',
      ].join('\n'),
    },
  }
}

function parse(text: string): unknown {
  try { return JSON.parse(text) } catch { return undefined }
}

function commandStep(argv: unknown): WorkflowStep | undefined {
  if (!Array.isArray(argv) || !argv.every(v => typeof v === 'string')) return
  const [runner, first, second] = argv
  if (typeof runner !== 'string' || !/^(?:.*\/)?(?:bun|npm|pnpm|yarn)$/u.test(runner)) return
  const script = first === 'run' ? second : first
  if (typeof script !== 'string') return
  if (/^test(?::[a-z0-9-]+)*$/u.test(script)) return 'test'
  if (/^(?:check|typecheck|lint|verify|build)(?::[a-z0-9-]+)*$/u.test(script)) return 'check'
  return
}

function callStep(name: string, args: Record<string, unknown>): WorkflowStep | undefined {
  switch (name) {
    case 'ToolSearchTool': return 'discover'
    case 'ListDir': case 'GlobTool': return 'locate'
    case 'GrepTool': case 'FileOutlineTool': return 'search'
    case 'ReadFile': return typeof args.file_path === 'string' ? 'read' : undefined
    case 'FileEditTool': return typeof args.file_path === 'string' ? 'edit' : undefined
    case 'WriteFile': return typeof args.file_path === 'string' && !args.overwrite ? 'write' : undefined
    case 'ApplyPatchTool': return !args.dry_run ? 'patch' : undefined
    case 'exec_command': return !args.run_in_background && !args.unsandboxed && args.stdin === undefined && Array.isArray(args.args) ? commandStep([args.cmd, ...args.args]) : undefined
    case 'computer_use':
      switch (args.action) {
        case 'capture': return 'capture'
        case 'click': return args.capture_after === true && Number.isSafeInteger(args.element) ? 'click' : undefined
        case 'list_apps': return 'apps'
        case 'type': case 'set_value': return args.capture_after === true && Number.isSafeInteger(args.element) ? 'fill' : undefined
      }
  }
  return
}

interface Call {
  readonly name: string; readonly step: WorkflowStep; readonly action?: string; readonly axOnly: boolean
  phase: 'started' | 'verified' | 'done'
}
function succeeded(call: Call, output: string): boolean {
  const text = output.trim()
  if (!text || /^(?:Tool execution failed|Not run\b|Cancelled\b|Denied\b|Error\b|Failed\b|\[ReadFile\] Offset |\[.*? produced no output\.\]|<persisted-output>)/iu.test(text)) return false
  const data = text.startsWith('{') || text.startsWith('[') ? parse(text) : undefined
  if (isRecord(data) && (data.error !== undefined || data.ok === false || data.success === false || data.timedOut || data.backgrounded || data.cancelled
    || (data.exitCode !== undefined && data.exitCode !== 0) || (data.status !== undefined && (typeof data.status !== 'string' || !/^(?:ok|success|completed|succeeded)$/iu.test(data.status))))) return false
  switch (call.step) {
    case 'read': return true // Native tools return unwrapped text on success and the failure envelopes above on error.
    case 'search': return call.name !== 'FileOutlineTool' || (text.startsWith('# ') && !text.includes(' (skipped: '))
    case 'locate': return Array.isArray(data) && data.every(v => typeof v === 'string')
    case 'discover': return Array.isArray(data) && data.some(v => isRecord(v) && v.loaded === true) && data.every(v => isRecord(v) && !v.unavailable)
    case 'edit': return /^(?:Applied [1-9]\d* (?:replacement\(s\) to |of \d+ edit\(s\) )|Replaced entire file )/u.test(text)
    case 'patch': return /^Applied patch across [1-9]\d* operation\(s\)/u.test(text)
    case 'write': return /^Wrote \d+ characters to .+ \(created\)\.$/u.test(text)
    case 'test': case 'check': return isRecord(data) && data.exitCode === 0 && data.timedOut === false && commandStep(data.command) === call.step
    case 'capture': {
      if (!isRecord(data) || data.warning) return false
      const summary = data._multimodal === true ? data.text_summary : data.result
      if (typeof summary !== 'string' || summary.includes('\nWarning:')) return false
      // AX-only has no pixels. Require an actual indexed element from the
      // native text formatter, not a missing image or an empty observation.
      if (summary.startsWith('Screen capture: 0x0\n')) return call.axOnly && data._multimodal !== true
        && summary.startsWith('Screen capture: 0x0\nMode: ax\n') && !summary.includes('No interactable elements detected.')
        && /\n\nElements \([1-9]\d* shown\+?\):\n  \[[1-9]\d*\] \S/u.test(summary)
      return /^Screen capture: [1-9]\d*x[1-9]\d*\nMode: (?:som|vision|ax)(?:\n|$)/u.test(summary)
    }
    case 'apps': return isRecord(data) && data.ok === true && data.action === 'list_apps'
    case 'click': case 'fill': {
      // Input dispatch is not proof of an effect. Require the host's verified
      // AX postcondition, including when a post-capture uses multimodal content.
      if (!isRecord(data) || data.dispatch !== 'acknowledged' || data.outcome !== 'verified') return false
      if (data._multimodal === true) return typeof data.text_summary === 'string' && data.text_summary.startsWith(`Action: ${call.action}\n`)
      return data.ok === true && data.action === call.action
    }
  }
}

/** Host-only sink. No execution proof is serialized into events or messages. */
export interface WorkflowEvidence {
  executed(id: string, name: string, output: string): void
  invalidate(): void
}

/** One live native turn. Never mine a resumed transcript, display blocks, or
 * client-provided history. Keep IDs only until matching the in-flight pairs. */
export class WorkflowTrace implements WorkflowEvidence {
  private readonly calls = new Map<string, Call>()
  private invalid = false
  private completed = false
  private counted = false

  invalidate(): void { this.invalid = true }

  // The host calls this synchronously with the executor's immutable string,
  // before either result hook. Keep just the verdict, never the raw output.
  executed(id: string, name: string, output: string): void {
    if (this.invalid) return
    const call = this.calls.get(id)
    if (!call || call.phase !== 'started' || call.name !== name || !succeeded(call, output)) return this.invalidate()
    call.phase = 'verified'
  }

  observe({ type, payload: p }: { readonly type: string; readonly payload: Readonly<Record<string, unknown>> }): void {
    if (this.invalid) return
    if (type === 'steer_applied' || type === 'subagent_event' || (type === 'notification' && p.level === 'error')) this.invalid = true
    if (type === 'tool_call') {
      const args = typeof p.arguments === 'string' ? parse(p.arguments) : undefined
      if (!isRecord(args) || typeof p.name !== 'string' || typeof p.id !== 'string' || !p.id || p.id.length > 512 || p.id !== p.tool_call_id || this.calls.has(p.id) || this.calls.size >= maxSteps || this.counted) { this.invalid = true; return }
      const step = callStep(p.name, args)
      if (!step) { this.invalid = true; return }
      this.calls.set(p.id, { step, name: p.name, phase: 'started', axOnly: args.mode === 'ax', ...(p.name === 'computer_use' && typeof args.action === 'string' ? { action: args.action } : {}) })
    } else if (type === 'tool_result') {
      const call = typeof p.tool_call_id === 'string' ? this.calls.get(p.tool_call_id) : undefined
      if (!call || call.phase !== 'verified' || p.name !== call.name || p.permitted !== true || typeof p.result !== 'string'
        || (call.step === 'discover' && !succeeded(call, p.result))) return this.invalidate()
      call.phase = 'done'
    } else if (type === 'status_update' && p.stop_reason !== undefined) {
      if (this.counted || p.tool_calls !== this.calls.size || (p.stop_reason !== 'completed' && p.stop_reason !== 'objective_verified')) this.invalid = true
      this.counted = true
    } else if (type === 'turn_end') {
      if (!this.counted || this.completed || p.cancelled !== false || p.failed || p.error || p.unstarted || (p.stop_reason !== 'completed' && p.stop_reason !== 'objective_verified')) this.invalid = true
      this.completed = true
    }
  }

  finish(): WorkflowDraft | undefined {
    const calls = [...this.calls.values()]
    if (this.invalid || !this.completed || !calls.some(c => c.step !== 'discover') || calls.some(c => c.phase !== 'done')) return
    return { source: crypto.randomUUID(), steps: calls.map(c => c.step) }
  }
}
