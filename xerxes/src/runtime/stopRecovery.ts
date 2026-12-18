// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { toolSearchLoadedNames } from '../executors/toolRegistry.js'
import { leanDirectRead } from './leanToolGroups.js'
import { editedPaths, isCodeEditTool, isReadOnlyObjectiveTool, isVerificationAttempt, parsedRecord, toolExecutionOutcome, verificationProgram, type ObjectiveToolExecutionEvidence } from './objectiveGuard.js'

const IMPLEMENT = /^(?:please\s+)?(?:fix|implement|edit|refactor|patch|repair|(?:add|update|change|modify|write|create|replace|remove)\b.*(?:\.[a-z]{1,8}\b|\b(?:file|code|function|class|method|tests?|component|feature|support|endpoint|module)))\b/i
const EXCLUSION = /\?|\b(?:plan|review|explain|suggest|propose|describe|outline|analyze|analyse|investigate|summary|list of|read.only|dry.run|without|avoid|do not|don['’]t|no changes|no edits|only inspect|if needed|before (?:changing|editing))\b/i
const SKIP_CHECK = /\b(?:do not|don['’]t|never|avoid|without|skip|no) (?:run(?:ning)? )?(?:any )?(?:tests?|checks?|verification|build|commands?|tools?)\b/i
const BLOCKED = /\b(?:blocked|blocker|permission denied|not authorized|need (?:your |more )?(?:permission|approval|information|context|clarification)|cannot|can't|couldn't|could not|unable to|missing dependency|not installed|not permitted|already (?:fixed|implemented|exists)|no changes (?:are )?(?:needed|required))\b/i
const LIST_RESULT = /^(?:none|empty|nothing running)[.!]?$|\b(?:no|zero|\d+) (?:active |running )?(?:background )?(?:commands|jobs|processes)\b|\bbackground (?:commands|jobs|processes)\b.*(?:\b(?:none|empty|are running|are active)\b|:\s*\d+)|\bproc_id\s*:/i
const INVOKED = /^(?:(?:i|we)(?:'ve| have)?\s+)?(?:successfully )?(?:ran|called|invoked|executed|used)\s+(?:the )?([\w.-]+)/i
const CHANGE = /^(?:(?:i|we)(?:'ve| have)?\s+)?(?:successfully )?(?:fixed|implemented|changed|updated|edited|patched|added|wrote|created|done|completed)\b|\b(?:changes?|patch|fix|edits?) (?:were |was |is |are )?(?:applied|made|complete|implemented)\b/i
const PASS = /\b(tests?|checks?|verification|build|lint|typecheck|benchmarks?|suite|pytest|tsc|vitest)(?:\s*[:–—-])?\s+(?:(?:all|have|has|is|are|now|[1-9]\d*)\s+)*(?:pass(?:ed|ing)?|green|succeeded|successful(?:ly)?|clean|ok)\b/gi

/** Positive statements only. Do not recover from examples, code, predictions or reported history. */
function claims(reply: string): string[] {
  return reply.replace(/```[\s\S]*?(?:```|$)/g, '').replace(/(?:"[^"\n]*"|“[^”\n]*”|'[^'\n]*'|`[^`\n]*\bpass(?:ed|ing)?\b[^`\n]*`)/gi, '')
    .split(/(?<=[.!?])\s+|\n/).map(s => s.replace(/[*`]/g, '').replace(/^\s*[-•✓✅]?\s*/, ''))
    .filter(s => !/^[>]|\?|\b(?:not|no longer|never|cannot|can't|didn't|don't|couldn't|if|unless|when|would|should|might|could|will|expect(?:ed)?|before|previously|earlier|prior|example|says?|said|ensure|once|until|whether|to make|to see|to get)\b/i.test(s))
}

type Check = 'passed' | 'failed' | 'pending' | 'stale' | 'absent'
interface Launch { key: string; edits: number }
function checkKind(text: string): string {
  return text.toLowerCase().match(/typecheck|tsc|lint|build|bench|test|suite|jest|rspec/)?.[0]?.replace(/suite|jest|rspec/, 'test').replace('tsc', 'typecheck') ?? 'check'
}

/** Never persist or render command arguments. Different targets cannot silently erase one another's failures. */
function checkEvidence(exec: ObjectiveToolExecutionEvidence, starts: Map<string, Launch>, edits: number, outcome: ReturnType<typeof toolExecutionOutcome>) {
  const { name, inputs } = exec
  const receipt = parsedRecord(exec.result) ?? {}
  const poll = name === 'check_command' || name === 'write_stdin'
  const id = String(inputs.proc_id ?? receipt.procId ?? receipt.proc_id ?? '')
  const launch = poll ? starts.get(id) : undefined
  const command = poll ? receipt.command : inputs.command ?? inputs.chars ?? [inputs.cmd ?? name, ...(Array.isArray(inputs.args) ? inputs.args : [])]
  const argv = Array.isArray(command) ? command.map(String) : String(command).trim().split(/\s+/)
  const program = verificationProgram(argv).map(s => s.split('/').at(-1)).join(' ')
  const incomplete = /^(?:exec_command|check_command|pty_open|pty_write)$/.test(name) && (receipt.exitCode ?? receipt.exit_code) !== 0
  const status: Check = poll && (launch?.edits ?? 0) < edits ? 'stale' : outcome === 'failure' ? 'failed' : outcome === 'pending' || incomplete ? 'pending' : 'passed'
  const key = launch?.key ?? JSON.stringify([inputs.workdir, argv])
  if (!poll && id) starts.set(id, { key, edits })
  return { key, kind: checkKind(program), status }
}

/** Reduce this turn's execution journal, not assistant prose or compacted history. */
export function inspectStop(user: string, reply: string, executions: readonly ObjectiveToolExecutionEvidence[], visible: readonly string[]) {
  let reads = 0, lookups = 0, edits = 0, denied = false, lookupOnly = true
  const checks = new Map<string, { kind: string; status: Check }>(), starts = new Map<string, Launch>(), failedEdits = new Set<string>()
  const available = new Set(visible), attempted = new Set<string>(), succeeded = new Set<string>()
  for (const exec of executions) {
    const { name, inputs } = exec
    if (!exec.permitted || exec.result.startsWith('Not run.')) denied = true
    else if (!exec.result.startsWith('Tool execution failed: not run.')) attempted.add(name)
    if (isReadOnlyObjectiveTool(name)) {
      if (name === 'ReadFile') reads++; else lookups++
      continue
    }
    const outcome = toolExecutionOutcome(exec)
    if (outcome === 'success') succeeded.add(name)
    if (name === 'ToolSearchTool') {
      if (outcome === 'success') for (const tool of toolSearchLoadedNames(exec.result)) available.add(tool)
      continue
    }
    lookupOnly = false
    if (isCodeEditTool(name)) {
      const paths = editedPaths(inputs)
      for (const p of paths.length ? paths : ['']) {
        if (outcome === 'success') failedEdits.delete(p); else failedEdits.add(p)
      }
      if (outcome === 'success') {
        edits++
        for (const check of checks.values()) check.status = 'stale'
      }
    } else if (isVerificationAttempt(exec)) {
      const check = checkEvidence(exec, starts, edits, outcome)
      checks.set(check.key, check)
    }
  }
  const positive = claims(reply), blocked = denied || BLOCKED.test(reply) || SKIP_CHECK.test(user)
  const results = [...checks.values()]
  const listRequested = leanDirectRead(user) === 'list_commands'
  let issue = ''
  for (const line of positive) {
    for (const match of line.matchAll(PASS)) {
      if (/\b(?:no|0|zero)\s*$/i.test(line.slice(0, match.index))) continue
      const kind = checkKind(match[1]!)
      const relevant = results.filter(c => kind === 'check' || c.kind === kind)
      const status = relevant.find(c => c.status !== 'passed')?.status ?? (relevant.length ? 'passed' : 'absent')
      if (status !== 'passed') { issue = `Passing result unsupported (${kind}: ${status}).`; break }
    }
    const tool = INVOKED.exec(line)?.[1]?.replace(/\.$/, '')
    if (tool && available.has(tool) && !attempted.has(tool)) issue = `${tool} was available but not invoked.`
    if (listRequested && LIST_RESULT.test(line) && available.has('list_commands') && !succeeded.has('list_commands')) {
      issue = 'list_commands was available but no successful invocation was recorded.'
    }
    if (issue) break
  }
  const direct = IMPLEMENT.test(user.trim()) && !EXCLUSION.test(user)
  if (!issue && failedEdits.size && positive.some(s => CHANGE.test(s))) issue = 'An edit failed without a confirmed replacement.'
  const abandoned = !blocked && direct && lookupOnly && reads + lookups > 0 && visible.some(isCodeEditTool)
  if (!issue && abandoned) issue = 'Implementation requested; only lookups recorded, no edit.'
  const summary = new Set(results.map(c => `${c.kind} ${c.status}`))
  const state = `reads: ${reads}, lookups: ${lookups}, edits: ${edits} (${failedEdits.size} unresolved paths), checks: ${[...summary].join(', ') || 'none'}.`
  return {
    blocked, pending: results.some(c => c.status === 'pending'), issue,
    reminder: `[harness] Working state: ${state} ${issue} ` + (abandoned ? 'Continue the requested change if authorized, or explain the blocker.'
      : 'Correct your report using actual results. Only use tools if independently requested or needed for the original task and permitted; otherwise report limitations.'),
    correction: `\n\n[Runtime correction] Partial result. ${issue} ${state}`,
  }
}
