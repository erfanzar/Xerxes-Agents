// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, isRecord, stringArray } from '../core/parse.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import type { AgentState, StreamEvent } from '../streaming/events.js'
import { ADVISOR_FAILED_PREFIX, ADVISOR_NOT_CONSULTED_PREFIX } from '../tools/advisorTool.js'
import { runTurn, type TurnDependencies, type TurnRequest } from '../streaming/loop.js'
import { messageText, type MessageContent } from '../types/messages.js'
import {
  extractMutatedToolPaths, formatCascadeRollbackNotice, isReadOnlyInspectionTool, READ_ONLY_INSPECTION_TOOL_NAMES,
  WorkspaceCheckpointManager, type CascadeAttemptSnapshot, type CascadeRollbackResult, type FileStateSnapshot, type WorkspaceCheckpointOptions,
} from './cascadeCheckpoints.js'
import { renderFindings, runResultChecks, type CheckFinding, type ToolRunSummary } from './resultChecks.js'

export {
  extractMutatedToolPaths, formatCascadeRollbackNotice, isReadOnlyInspectionTool, READ_ONLY_INSPECTION_TOOL_NAMES,
  WorkspaceCheckpointManager, type CascadeAttemptSnapshot, type CascadeRollbackResult, type FileStateSnapshot, type WorkspaceCheckpointOptions,
}

export const MUTATING_TOOL_NAMES: ReadonlySet<string> = new Set([
  'AppendFile', 'ApplyPatchTool', 'Edit', 'FileEditTool', 'MultiEdit', 'NotebookEdit', 'NotebookEditTool', 'Write', 'WriteFile',
  'append_file', 'apply_patch', 'apply_patch_tool', 'edit_file', 'file_edit_tool', 'notebook_edit_tool', 'replace_in_file', 'write_file', 'find_and_replace',
])
const CHECKED_OUTPUT_TOOL_NAMES = new Set(['XlsxWriter', 'XlsxConvert', 'PdfWriter', 'PdfEditor', 'DocxWriter', 'SlidesWriter', 'OfficeEditor'])
const CSV_TOOL_NAMES = new Set(['CSVProcessor', 'csv_processor'])
const JSON_TOOL_NAMES = new Set(['JSONProcessor', 'json_processor'])
const SHELL_TOOL_NAMES = new Set(['Bash', 'bash'])
const PROCESS_POLL_TOOL_NAMES = new Set(['check_command', 'write_stdin'])

export const MAX_CASCADE_ROUNDS = 8
export type ResultChecksMode = 'off' | 'warn' | 'enforce'
export interface AdvisorRequest { readonly question: string; readonly context: string }
export interface CascadeEscalation {
  readonly action: 'retry_local' | 'change_model' | 'ask_advisor' | 'stop'; readonly level: 'info' | 'warning'
  readonly message: string; readonly feedback?: string; readonly advisorRequest?: { readonly question: string; readonly context: string }
}
export interface CascadeHooks {
  checks(): ResultChecksMode
  escalate?(findings: readonly CheckFinding[]): CascadeEscalation | undefined
  consultAdvisor?(request: AdvisorRequest, signal: AbortSignal): Promise<string>
  inputFindings?(): Promise<readonly CheckFinding[]>
  readonly baselineFindings?: ReadonlySet<string>; readonly checkpoints?: WorkspaceCheckpointManager; readonly rollbackOnRegression?: boolean
}
export interface CascadeCheck {
  readonly checksMode: ResultChecksMode; readonly findings: readonly CheckFinding[]; readonly changedFiles?: readonly string[]
  readonly checkError?: string; readonly escalation?: CascadeEscalation; readonly escalationError?: string
}
export interface CascadeNext {
  readonly advisor?: { readonly answered: true } | { readonly answered: false; readonly error: string }
  readonly rollback?: CascadeRollbackResult; readonly feedback?: string; readonly enforceMessage?: string
}
export interface CascadeStep extends CascadeCheck, CascadeNext {}
export interface TurnResultFindingsOptions { readonly baselineFindings?: ReadonlySet<string> }
export interface CascadingTurnOptions {
  readonly hooks: CascadeHooks; readonly projectRoot: string; readonly onStep?: (step: CascadeStep) => void
  readonly rollbackOnRegression?: boolean; readonly checkpoints?: WorkspaceCheckpointManager; readonly baselineFindings?: ReadonlySet<string>
}

export function latestAssistantContent(state: AgentState): string {
  const msg = state.messages.slice().reverse().find(c => c.role === 'assistant')
  return !msg ? '' : typeof msg.content === 'string' || Array.isArray(msg.content) ? messageText(msg) : JSON.stringify(msg.content)
}

function structuredExecutionVerdict(raw: string): { readonly ok: boolean; readonly command?: string } | undefined {
  try {
    const parsed: unknown = JSON.parse(raw)
    if (!isRecord(parsed)) return undefined
    const rawCmd = Array.isArray(parsed.command) ? stringArray(parsed.command).join(' ') : parsed.command
    const cmdSlice = typeof rawCmd === 'string' && rawCmd.trim() ? { command: rawCmd.trim() } : {}
    if (
      parsed.running === true || parsed.timedOut === true || parsed.timed_out === true
      || parsed.ok === false || parsed.success === false || parsed.passed === false || parsed.isError === true || parsed.is_error === true
    ) return { ok: false, ...cmdSlice }
    const exitCode = 'exitCode' in parsed ? parsed.exitCode : parsed.exit_code
    return { ok: typeof exitCode === 'number' ? exitCode === 0 : exitCode !== null, ...cmdSlice }
  } catch { return undefined }
}

function collectTurnExecutions(state: AgentState, executionsBefore: number): { readonly changedFiles: string[]; readonly toolRuns: ToolRunSummary[] } {
  const changedFiles: string[] = [], toolRuns: ToolRunSummary[] = []
  for (const exec of state.toolExecutions.slice(executionsBefore)) {
    const trimmedResult = exec.result.trimStart()
    const failed = !exec.permitted || trimmedResult.startsWith('Tool execution failed')
      || trimmedResult.startsWith('Cancelled before execution') || trimmedResult.startsWith('Denied by permission')
    const isCsv = CSV_TOOL_NAMES.has(exec.name), isJson = JSON_TOOL_NAMES.has(exec.name)
    const dataOp = (isCsv || isJson) && typeof exec.inputs.operation === 'string' ? exec.inputs.operation.trim() : ''
    const dataMutates = isCsv ? /^(?:write|convert)$/iu.test(dataOp) : isJson && /^save$/iu.test(dataOp)
    if (!failed && !READ_ONLY_INSPECTION_TOOL_NAMES.has(exec.name) && (MUTATING_TOOL_NAMES.has(exec.name) || CHECKED_OUTPUT_TOOL_NAMES.has(exec.name) || dataMutates)) {
      changedFiles.push(...extractMutatedToolPaths(exec.name, exec.inputs))
    }
    let ok = !failed, command: string | undefined = dataOp || undefined
    if (exec.name === 'exec_command') {
      command = [typeof exec.inputs.cmd === 'string' ? exec.inputs.cmd : '', ...stringArray(exec.inputs.args)].join(' ').trim()
    } else if (SHELL_TOOL_NAMES.has(exec.name) && typeof exec.inputs.command === 'string' && exec.inputs.command.trim()) {
      command = exec.inputs.command.trim()
    }
    if (exec.name === 'exec_command' || SHELL_TOOL_NAMES.has(exec.name) || PROCESS_POLL_TOOL_NAMES.has(exec.name)) {
      const verdict = structuredExecutionVerdict(exec.result)
      if (verdict !== undefined) { ok = ok && verdict.ok; if (!command && verdict.command) command = verdict.command }
    }
    toolRuns.push({ name: exec.name, ok, ...(command ? { command } : {}) })
  }
  return { changedFiles, toolRuns }
}

function runCollectedChecks(
  state: AgentState,
  collected: { readonly changedFiles: string[]; readonly toolRuns: ToolRunSummary[] },
  projectRoot: string,
  baselineFindings?: ReadonlySet<string>,
): Promise<CheckFinding[]> {
  if (!collected.changedFiles.length && !collected.toolRuns.length) return Promise.resolve([])
  return runResultChecks({
    workspaceRoot: projectRoot, changedFiles: collected.changedFiles, finalText: latestAssistantContent(state), toolRuns: collected.toolRuns,
    ...(baselineFindings === undefined ? {} : { baselineFindings }),
  })
}

export function turnResultFindings(state: AgentState, executionsBefore: number, projectRoot: string, options: TurnResultFindingsOptions = {}): Promise<CheckFinding[]> {
  return runCollectedChecks(state, collectTurnExecutions(state, executionsBefore), projectRoot, options.baselineFindings)
}

export function advisorAnswerFeedback(findings: readonly CheckFinding[], answer: string, rollbackNotice?: string): string {
  return [
    ...(rollbackNotice === undefined ? [] : [rollbackNotice, '']),
    'Your result still fails these checks after local retries:', renderFindings(findings), '',
    'A stronger model (the advisor) reviewed the failure and answered:', answer.trim(), '',
    'Apply this advice. Fix exactly these problems, then run a check that proves the fix before you report the task as done.',
  ].join('\n')
}

const mergeBaselines = (a?: ReadonlySet<string>, b?: ReadonlySet<string>): ReadonlySet<string> | undefined =>
  !a?.size ? b : !b?.size ? a : new Set([...a, ...b])

function appendRollbackNotice(text: string, rollback: CascadeRollbackResult | undefined): string {
  if (rollback === undefined) return text
  const rest = rollback.bestFindings.length ? `\nRemaining check failure(s) on the restored workspace:\n${renderFindings(rollback.bestFindings)}` : ''
  return `${text}\n\n${rollback.notice}${rest}`
}

export async function cascadeCheck(state: AgentState, executionsBefore: number, projectRoot: string, hooks: CascadeHooks): Promise<CascadeCheck> {
  let checksMode: ResultChecksMode = 'off', findings: readonly CheckFinding[] = []
  let changedFiles: readonly string[] | undefined, checkError: string | undefined
  try {
    checksMode = hooks.checks()
    if (checksMode !== 'off') {
      const collected = collectTurnExecutions(state, executionsBefore)
      changedFiles = collected.changedFiles
      const baseline = mergeBaselines(hooks.checkpoints?.baselineFindings, hooks.baselineFindings)
      findings = [...await runCollectedChecks(state, collected, projectRoot, baseline), ...(await hooks.inputFindings?.() ?? [])]
    }
  } catch (error) { checkError = errorMessage(error) }
  let escalation: CascadeEscalation | undefined, escalationError: string | undefined
  if (checksMode !== 'off' && hooks.escalate) {
    try { escalation = hooks.escalate(findings) } catch (error) { escalationError = errorMessage(error) }
  }
  return {
    checksMode, findings, ...(changedFiles?.length ? { changedFiles } : {}),
    ...(checkError === undefined ? {} : { checkError }), ...(escalation === undefined ? {} : { escalation }),
    ...(escalationError === undefined ? {} : { escalationError }),
  }
}

export async function cascadeNext(check: CascadeCheck, hooks: CascadeHooks, signal: AbortSignal): Promise<CascadeNext> {
  const { escalation, findings } = check
  let rollback: CascadeRollbackResult | undefined
  if (hooks.checkpoints !== undefined && findings.some(f => f.severity === 'error')) {
    try {
      rollback = await hooks.checkpoints.recordAttemptAndMaybeRollback(findings, {
        ...(check.changedFiles === undefined ? {} : { additionalTouchedPaths: check.changedFiles }),
        ...(escalation?.action === undefined ? {} : { escalationAction: escalation.action }),
        rollbackEnabled: hooks.rollbackOnRegression ?? true,
      })
    } catch { /* Checkpoint I/O failure must never abort escalation. */ }
  }
  const rb = rollback === undefined ? {} : { rollback }
  if (findings.length && escalation?.action === 'ask_advisor' && escalation.advisorRequest && hooks.consultAdvisor) {
    const req: AdvisorRequest = rollback === undefined ? escalation.advisorRequest : { question: escalation.advisorRequest.question, context: `${escalation.advisorRequest.context}\n\n${rollback.notice}` }
    try {
      const answer = await hooks.consultAdvisor(req, signal)
      // Not consulted (the person kept the task local, the boundary refused,
      // the budget is spent) or failed: no advice came back, so the model is
      // told so rather than shown the refusal as a stronger model's answer.
      if (answer.startsWith(ADVISOR_NOT_CONSULTED_PREFIX) || answer.startsWith(ADVISOR_FAILED_PREFIX)) {
        return {
          ...rb, advisor: { answered: false, error: answer.trim() },
          feedback: appendRollbackNotice(`${renderFindings(findings)}\n${answer.trim()}\nFix these problems yourself, then run a check that proves the fix before you report the task as done.`, rollback),
        }
      }
      return { ...rb, advisor: { answered: true }, feedback: advisorAnswerFeedback(findings, answer, rollback?.notice) }
    } catch (error) {
      if (signal.aborted) throw error
      return {
        ...rb, advisor: { answered: false, error: errorMessage(error) },
        feedback: appendRollbackNotice(`${renderFindings(findings)}\nThe advisor could not be reached. Fix these problems yourself, then run a check that proves the fix before you report the task as done.`, rollback),
      }
    }
  }
  const feedback = findings.length ? escalation?.feedback : undefined
  if (feedback !== undefined) return { ...rb, feedback: appendRollbackNotice(feedback, rollback) }
  if (check.checksMode === 'enforce' && escalation === undefined && findings.some(f => f.severity === 'error')) {
    return { ...rb, enforceMessage: appendRollbackNotice(`${renderFindings(findings)}\nFix these before you report the task as done.`, rollback) }
  }
  return { ...rb }
}

export async function cascadeStep(state: AgentState, executionsBefore: number, projectRoot: string, hooks: CascadeHooks, signal: AbortSignal): Promise<CascadeStep> {
  const check = await cascadeCheck(state, executionsBefore, projectRoot, hooks)
  return { ...check, ...await cascadeNext(check, hooks, signal) }
}

function wrapCheckpointToolExecutor(executor: ToolExecutor | undefined, checkpoints: WorkspaceCheckpointManager): ToolExecutor | undefined {
  return executor === undefined ? undefined : {
    async execute(call, context, signal) {
      try { await checkpoints.noteBeforeToolExecution(call.function.name, call.function.arguments) } catch { /* best-effort */ }
      return executor.execute(call, context, signal)
    },
  }
}

export async function* runCascadingTurn(request: TurnRequest, dependencies: TurnDependencies, options: CascadingTurnOptions, signal?: AbortSignal): AsyncGenerator<StreamEvent> {
  const state = request.state, executionsBefore = state.toolExecutions.length, stepSignal = signal ?? new AbortController().signal
  const checkpoints = options.checkpoints ?? options.hooks.checkpoints
    ?? new WorkspaceCheckpointManager(options.projectRoot, request.sessionId === undefined ? {} : { sessionId: request.sessionId })
  try { await checkpoints.beginTurn() } catch { /* non-fatal */ }
  const wrapped = wrapCheckpointToolExecutor(dependencies.toolExecutor, checkpoints)
  const deps: TurnDependencies = wrapped === undefined ? dependencies : { ...dependencies, toolExecutor: wrapped }
  const mergedBaseline = mergeBaselines(options.baselineFindings, options.hooks.baselineFindings)
  const hooks: CascadeHooks = {
    ...options.hooks, checkpoints, rollbackOnRegression: options.rollbackOnRegression ?? options.hooks.rollbackOnRegression ?? true,
    ...(mergedBaseline === undefined ? {} : { baselineFindings: mergedBaseline }),
  }
  const { userDisplayText: _display, userActor: _actor, ...followUp } = request
  let attempt: TurnRequest = request
  for (let round = 0; ; round += 1) {
    let failed = false
    for await (const event of runTurn(attempt, deps, signal)) {
      if (event.type === 'turn_done' && (event.reason === 'provider_failed' || event.reason === 'turn_failed')) failed = true
      yield event
    }
    if (stepSignal.aborted || failed) return
    let step: CascadeStep
    try { step = await cascadeStep(state, executionsBefore, options.projectRoot, hooks, stepSignal) } catch (error) { if (stepSignal.aborted) return; throw error }
    options.onStep?.(step)
    if (step.feedback === undefined) {
      if (!stepSignal.aborted && step.enforceMessage !== undefined) state.messages.push({ role: 'user', content: step.enforceMessage, origin: 'harness' })
      return
    }
    if (stepSignal.aborted || round + 1 >= MAX_CASCADE_ROUNDS) { state.messages.push({ role: 'user', content: step.feedback, origin: 'harness' }); return }
    const next: MessageContent = step.feedback
    attempt = { ...followUp, userMessage: next, userOrigin: 'harness' }
  }
}
