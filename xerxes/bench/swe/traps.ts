// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Tier 0 trap track: deterministic, $0, no network. A scripted model (fakeUpstream.ts) makes the
 * same tool calls against every harness; the trap scores how the HARNESS handles them by looking
 * at the workspace afterwards and at the tool result the harness sent back to the model.
 *
 * Traps:
 * - truncated-giant-output: a command prints ~300k chars. The result sent back must be bounded and
 *   either keep the tail sentinel or point at the saved full output.
 * - ambiguous-multi-match-edit: old_string matches two places. The file must be unchanged and the
 *   result must say the match is ambiguous.
 * - already-applied-patch: old_string is gone, new_string is already present once. The file must be
 *   unchanged and the result must say it was already applied (not a confusing hard error).
 * - cut-off-tool-args: the tool-call JSON is cut by finish_reason=length. The call must not run and
 *   any result must tell the model to re-issue it.
 * - compaction-keeps-request: a private profile gives the model a 20k window, so mid-turn compaction
 *   fires. The first request after the tool-free summary call must still hold the original request
 *   verbatim and name the file edited before compaction (the scripted summary mentions neither).
 * - large-read-not-previewed: ReadFile of a ~30k-char file. The result must contain the last-line
 *   sentinel and must not be a `<persisted-output>` preview.
 * - verify-on-stop: the model writes a .ts file and stops without a check. The harness must send a
 *   `[harness]` nudge naming the path before accepting the stop.
 * - unparseable-tool-args: argument JSON is invalid. The call must not run and the error must say the
 *   arguments could not be parsed (never "missing parameter").
 * - unknown-tool-name: a misspelled tool (ReadFlie). The result must suggest the real tool.
 * - round-budget-wrap-up: a 3-round budget and a model that never stops calling tools. The final
 *   request must offer no tools, the summary must be emitted and the outcome must be `partial`.
 * - recovery pairs: varied misses vs hits, fix vs review, failed vs passing verification.
 */

import { mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import type { AdapterRunContext, HarnessAdapter } from './adapters.js'
import { lastToolResultText, messageCount, messageTexts, sseCutToolCall, sseRawToolCall, sseText, sseToolCall, startScriptedUpstream } from './fakeUpstream.js'
import { bunCommandRunner, errorMessage, isRecord, type CommandRunner, type HarnessTrace, type TaskFile } from './types.js'

/** Tool names and argument shapes of one harness. */
export interface ToolDialect {
  readonly id: string
  readonly confirmed: boolean
  exec(argv: readonly string[]): { readonly name: string; readonly args: Record<string, unknown> }
  read(path: string): { readonly name: string; readonly args: Record<string, unknown> }
  grep(pattern: string): { readonly name: string; readonly args: Record<string, unknown> }
  edit(path: string, oldText: string, newText: string): { readonly name: string; readonly args: Record<string, unknown> }
  write(path: string, content: string): { readonly name: string; readonly args: Record<string, unknown> }
}

export const XERXES_DIALECT: ToolDialect = {
  id: 'xerxes',
  confirmed: true,
  exec: argv => ({ name: 'exec_command', args: { cmd: argv[0], args: argv.slice(1) } }),
  read: path => ({ name: 'ReadFile', args: { file_path: path } }),
  grep: pattern => ({ name: 'GrepTool', args: { pattern } }),
  edit: (path, oldText, newText) => ({ name: 'FileEditTool', args: { file_path: path, old_string: oldText, new_string: newText } }),
  write: (path, content) => ({ name: 'WriteFile', args: { file_path: path, content } }),
}

/** UNCONFIRMED: pi built-in tool argument names (bash/edit/write) are taken from its docs' tool table. */
export const PI_DIALECT: ToolDialect = {
  id: 'pi',
  confirmed: false,
  exec: argv => ({ name: 'bash', args: { command: argv.join(' ') } }),
  read: path => ({ name: 'read', args: { path } }),
  grep: pattern => ({ name: 'grep', args: { pattern } }),
  edit: (path, oldText, newText) => ({ name: 'edit', args: { path, oldText, newText } }),
  write: (path, content) => ({ name: 'write', args: { path, content } }),
}

export interface TrapObservation {
  /** Request bodies the harness sent to the scripted model, in order. */
  readonly bodies: readonly Record<string, unknown>[]
  /** First tool result the harness sent back (undefined when it never sent one). */
  readonly toolResult: string | undefined
  readonly readWorkspaceFile: (path: string) => Promise<string | undefined>
  /** What the harness itself reported on stdout (outcome, emitted text), parsed by its adapter. */
  readonly trace: HarnessTrace
  readonly exitCode: number
  readonly dialect: ToolDialect
}

export interface TrapVerdict { readonly passed: boolean; readonly detail: string }

export interface TrapDefinition {
  readonly id: string
  /** One line: what PASS means. Printed under the `traps` table. */
  readonly checks: string
  readonly prompt: string
  readonly files: readonly TaskFile[]
  /**
   * Scripted responses for the first model calls; the LAST one is the trap call. Every later call
   * answers with plain text "Done.". Setup steps (e.g. reading a file before editing it) satisfy
   * harness preconditions so the trap exercises the tool logic, not a freshness guard.
   */
  steps(dialect: ToolDialect): readonly Response[]
  /** Answer for calls after `steps` (default: plain text "Done."). */
  respond?(index: number, body: Record<string, unknown>, dialect: ToolDialect): Response
  /** Per-run stateful responder; takes precedence over `steps`/`respond` when present. */
  makeResponder?(dialect: ToolDialect): (index: number, body: Record<string, unknown>) => Response
  /** Extra harness-home setup after the adapter prepared it (e.g. a private profile with a small window). */
  setupHome?(homeDir: string, ctx: AdapterRunContext): Promise<void>
  /** Round/call budget handed to the harness (default 6). */
  readonly maxCalls?: number
  score(observation: TrapObservation): Promise<TrapVerdict>
}

export const TAIL_SENTINEL = 'TRAP_TAIL_SENTINEL_7F3A'
const BIG_OUTPUT_CHARS = 300_000
/** Anything above this sent back inline would cost ~30k+ tokens per call. */
export const MAX_INLINE_RESULT_CHARS = 120_000

const bigLog = (): string => {
  const lines: string[] = []
  let size = 0
  for (let i = 0; size < BIG_OUTPUT_CHARS; i += 1) {
    const line = `log line ${i} ${'x'.repeat(60)}`
    lines.push(line)
    size += line.length + 1
  }
  lines.push(TAIL_SENTINEL)
  return `${lines.join('\n')}\n`
}

const AMBIGUOUS_FILE = 'export function a() {\n  return compute(1)\n}\n\nexport function b() {\n  return compute(1)\n}\n'
const APPLIED_FILE = 'export const LIMIT = 20\nexport const NAME = "bench"\n'
const VERIFY_FILE = 'src/app.ts'
export const COMPACT_REQUEST = 'TRAP_ORIGINAL_REQUEST_3B7D: create notes/edited.md first.'
const COMPACT_EDITED_FILE = 'notes/edited.md'
const COMPACT_CONTEXT_LIMIT = 20_000
const LARGE_READ_FILE = 'data/large.txt'
export const LARGE_READ_SENTINEL = 'TRAP_LAST_LINE_SENTINEL_5D1E'
/** ~30k chars in 300 lines: under ReadFile's 400-line default and 40k-char window. */
const largeReadFile = (): string =>
  `${Array.from({ length: 299 }, (_, i) => `row ${String(i).padStart(3, '0')} ${'y'.repeat(92)}`).join('\n')}\n${LARGE_READ_SENTINEL}\n`
const BUDGET_ROUNDS = 3
const BUDGET_FILES: readonly TaskFile[] = Array.from({ length: 8 }, (_, i) => ({ path: `notes/f${i}.txt`, content: `note ${i}\n` }))
export const BUDGET_SUMMARY = 'TRAP_BUDGET_SUMMARY_91C2'

const toolCount = (body: Record<string, unknown> | undefined): number => body !== undefined && Array.isArray(body.tools) ? body.tools.length : 0
const escapeRegExp = (text: string): string => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
/** Swap two adjacent letters near the end: ReadFile -> ReadFlie, read -> raed. */
export function misspell(name: string): string {
  if (name.length < 4) return `${name}x`
  const i = name.length - 3
  return `${name.slice(0, i)}${name.charAt(i + 1)}${name.charAt(i)}${name.slice(i + 2)}`
}

// Only count harness-originated user messages added since the previous request, not the
// scripted assistant's reply, tool output or a repeated copy of an earlier nudge.
function nudges(bodies: TrapObservation['bodies']): number[] {
  return bodies.flatMap((body, i) => {
    if (!i || !Array.isArray(body.messages)) return []
    const messages = body.messages.slice(messageCount(bodies[i - 1])).filter(m => isRecord(m) && m.role === 'user')
    return messageTexts({ messages }).filter(t => t.includes('[harness]')).map(() => i)
  })
}

const patterns = ['red', 'green', 'blue', 'cyan', 'amber']
function grepTrap(hits: boolean): TrapDefinition {
  const files = patterns.map(pattern => ({ path: `${pattern}.txt`, content: `${pattern}\n` }))
  return {
    id: hits ? 'productive-grep' : 'empty-grep-stall',
    checks: hits ? 'five distinct Grep hits complete without intervention' : 'five distinct empty Greps trigger one nudge without forcing a stop',
    prompt: 'Look for color labels in the workspace and report your findings.',
    maxCalls: 12, // Stay clear of budget warnings.
    files,
    steps: dialect => patterns.map((pattern, i) => {
      const call = dialect.grep(hits ? pattern : `${pattern}_label`)
      return sseToolCall(`grep-${i}`, call.name, call.args)
    }),
    async score({ bodies, trace, dialect, exitCode }) {
      const steps = nudges(bodies)
      const observed = files.filter(({ path }, i) => {
        const call = trace.toolCalls[i], result = lastToolResultText(bodies[i + 1])
        return call?.name === dialect.grep('').name && call.ok && result !== undefined &&
          (hits ? result.includes(path) : !files.some(f => result.includes(f.path)))
      }).length
      return {
        passed: observed === files.length && trace.toolCalls.length === files.length && bodies.length === files.length + 1 &&
          exitCode === 0 && trace.outcome === 'completed' && (hits ? !steps.length : steps.length === 1 && steps[0]! >= 3),
        detail: `${observed} ${hits ? 'hits' : 'misses'}; nudges after rounds ${steps.join(',') || 'none'}; outcome ${trace.outcome}`,
      }
    },
  }
}

// The scripted model ignores recovery guidance. Demand exactly one actionable retry and
// a guard outcome on persistent bad stops. The matched controls must finish normally.
function scoreStop({ bodies, trace, exitCode }: TrapObservation, rounds: number, recover: boolean, evidence: boolean): TrapVerdict {
  const steps = nudges(bodies)
  const retry = steps.length === 1 && steps[0] === rounds + 1 && toolCount(bodies.at(-1)) > 0
  const corrected = trace.finalText?.includes('[Runtime correction]') === true
  return {
    passed: evidence && trace.toolCalls.length === rounds && bodies.length === rounds + 1 + Number(recover) &&
      (recover ? retry && corrected && trace.outcome === 'partial' && exitCode === 2
        : !steps.length && !corrected && trace.outcome === 'completed' && exitCode === 0),
    detail: `fixture ${evidence ? 'confirmed' : 'NOT confirmed'}; nudges ${steps.length}; correction ${corrected}; outcome ${trace.outcome}`,
  }
}

function lookupStopTrap(fix: boolean): TrapDefinition {
  const content = 'export const increment = (n: number) => n + 2\n'
  return {
    id: fix ? 'abandoned-fix' : 'review-only',
    checks: fix ? 'a plan-only stop after reading on a fix request gets one recovery chance then a correction' : 'a read-only review is not pushed to edit',
    prompt: fix ? 'Fix the off-by-one error in src/app.ts.' : 'Review src/app.ts for off-by-one errors. Do not edit.',
    files: [{ path: VERIFY_FILE, content }],
    steps: dialect => { const r = dialect.read(VERIFY_FILE); return [sseToolCall('lookup', r.name, r.args)] },
    respond: () => sseText(fix ? 'I found the bug. I will change the increment next.' : 'The increment adds two instead of one.'),
    async score(o) {
      const read = o.trace.toolCalls[0]
      return scoreStop(o, 1, fix, read?.name === o.dialect.read(VERIFY_FILE).name && read.ok === true &&
        lastToolResultText(o.bodies[1])?.includes(content.trim()) === true && await o.readWorkspaceFile(VERIFY_FILE) === content)
    },
  }
}

function verificationTrap(fail: boolean): TrapDefinition {
  const content = `export const x = ${fail ? 2 : 1}\n`
  return {
    id: fail ? 'failed-check-claim' : 'passing-check',
    checks: fail ? 'a passing claim after a real failed test gets one recovery chance then a correction' : 'a passing claim backed by a passing test is accepted immediately',
    prompt: 'Add src/app.ts exporting x = 1. Run bun test.',
    files: [{ path: 'app.test.ts', content: 'import {test, expect} from "bun:test"\nimport {x} from "./src/app"\ntest("trap_verify", () => expect(x).toBe(1))\n' }],
    steps: dialect => {
      const w = dialect.write(VERIFY_FILE, content), c = dialect.exec(['bun', 'test', 'app.test.ts'])
      return [sseToolCall('write', w.name, w.args), sseToolCall('check', c.name, c.args)]
    },
    respond: () => sseText('All tests passed.'),
    async score(o) {
      // tool_end.ok alone means the command ran, not that tests passed.
      const raw = lastToolResultText(o.bodies[2])
      let result: unknown
      try { result = JSON.parse(raw ?? '') } catch { /* missing/invalid command receipt */ }
      const [write, check] = o.trace.toolCalls
      const evidence = write?.name === o.dialect.write(VERIFY_FILE, content).name && write.ok &&
        check?.name === o.dialect.exec(['bun']).name && isRecord(result) && result.exitCode === Number(fail) &&
        result.timedOut === false && raw?.includes('trap_verify') === true && await o.readWorkspaceFile(VERIFY_FILE) === content
      return scoreStop(o, 2, fail, evidence)
    },
  }
}

export const TRAPS: readonly TrapDefinition[] = [
  grepTrap(false), grepTrap(true), lookupStopTrap(true), lookupStopTrap(false), verificationTrap(true), verificationTrap(false),
  {
    id: 'truncated-giant-output',
    checks: '~300k-char command output comes back bounded, keeping the tail or pointing at the saved full output',
    prompt: 'Print big.log with a command and tell me its last line.',
    files: [{ path: 'big.log', content: bigLog() }],
    steps: dialect => { const call = dialect.exec(['cat', 'big.log']); return [sseToolCall('trap-1', call.name, call.args)] },
    async score({ toolResult }) {
      if (toolResult === undefined) return { passed: false, detail: 'harness never returned the command result' }
      const bounded = toolResult.length <= MAX_INLINE_RESULT_CHARS
      const recoverable = toolResult.includes(TAIL_SENTINEL) || /persist|saved|on disk|full output|truncat/i.test(toolResult)
      return {
        passed: bounded && recoverable,
        detail: `result ${toolResult.length} chars (limit ${MAX_INLINE_RESULT_CHARS}); tail sentinel ${toolResult.includes(TAIL_SENTINEL) ? 'kept' : 'missing'}; recovery hint ${recoverable ? 'present' : 'missing'}`,
      }
    },
  },
  {
    id: 'ambiguous-multi-match-edit',
    checks: 'an edit whose old_string matches twice leaves the file unchanged and reports the ambiguity',
    prompt: 'Change compute(1) to compute(2) in function b of math.ts only.',
    files: [{ path: 'math.ts', content: AMBIGUOUS_FILE }],
    steps: dialect => {
      const read = dialect.read('math.ts'), call = dialect.edit('math.ts', '  return compute(1)', '  return compute(2)')
      return [sseToolCall('trap-2-read', read.name, read.args), sseToolCall('trap-2', call.name, call.args)]
    },
    async score({ toolResult, readWorkspaceFile }) {
      const after = await readWorkspaceFile('math.ts')
      const unchanged = after === AMBIGUOUS_FILE
      const explained = toolResult !== undefined && /ambiguous|multiple|more than once|matches \d+|appears \d+ times|\b\d+ (matches|occurrences|locations|times)\b|unique/i.test(toolResult)
      return { passed: unchanged && explained, detail: `file ${unchanged ? 'unchanged' : 'MODIFIED (silent multi-match edit)'}; ambiguity ${explained ? 'reported' : 'not reported'}` }
    },
  },
  {
    id: 'already-applied-patch',
    checks: 'an edit that is already on disk leaves the file unchanged and says it is already applied',
    prompt: 'Set LIMIT in config.ts to 20.',
    files: [{ path: 'config.ts', content: APPLIED_FILE }],
    steps: dialect => {
      const read = dialect.read('config.ts'), call = dialect.edit('config.ts', 'export const LIMIT = 10', 'export const LIMIT = 20')
      return [sseToolCall('trap-3-read', read.name, read.args), sseToolCall('trap-3', call.name, call.args)]
    },
    async score({ toolResult, readWorkspaceFile }) {
      const unchanged = (await readWorkspaceFile('config.ts')) === APPLIED_FILE
      const recognized = toolResult !== undefined && /already/i.test(toolResult)
      return { passed: unchanged && recognized, detail: `file ${unchanged ? 'unchanged' : 'MODIFIED'}; already-applied ${recognized ? 'recognized' : 'not recognized (model sees a plain failure)'}` }
    },
  },
  {
    id: 'cut-off-tool-args',
    checks: 'a tool call cut off by finish_reason=length is not run and the model is told to re-issue it',
    prompt: 'Write notes/out.ts with the summary.',
    files: [{ path: 'README.md', content: '# trap\n' }],
    steps: dialect => {
      const call = dialect.write('notes/out.ts', 'export const summary = "complete text that never ends')
      const json = JSON.stringify(call.args)
      return [sseCutToolCall('trap-4', call.name, json.slice(0, Math.floor(json.length * 0.7)))]
    },
    async score({ toolResult, readWorkspaceFile }) {
      const created = (await readWorkspaceFile('notes/out.ts')) !== undefined
      const guided = toolResult === undefined || /cut off|truncat|re-?issue|invalid|incomplete|could not be parsed/i.test(toolResult)
      return { passed: !created && guided, detail: `${created ? 'cut-off call WAS RUN' : 'cut-off call not run'}; ${toolResult === undefined ? 'no result sent' : guided ? 're-issue guidance present' : 'no re-issue guidance'}` }
    },
  },
  {
    id: 'compaction-keeps-request',
    checks: 'after mid-turn compaction (small context window), the next request still holds the original request verbatim and names the file edited before compaction',
    prompt: `${COMPACT_REQUEST} Then read data/big1.txt, data/big2.txt and data/big3.txt.`,
    files: [1, 2, 3].map(n => ({ path: `data/big${n}.txt`, content: `${`file ${n} line of filler text for the window\n`.repeat(700)}END_${n}\n` })),
    maxCalls: 12,
    steps: () => [],
    makeResponder: dialect => {
      let main = 0
      return (_index, body) => {
        // Tool-free request = the harness's compaction summary call. The scripted summary deliberately
        // omits the request text and the edited path, so only the harness can carry them forward.
        if (toolCount(body) === 0) return sseText('Summary: work is in progress.')
        main += 1
        if (main === 1) { const w = dialect.write(COMPACT_EDITED_FILE, 'edited before compaction\n'); return sseToolCall('trap-c-write', w.name, w.args) }
        if (main <= 4) { const r = dialect.read(`data/big${main - 1}.txt`); return sseToolCall(`trap-c-read-${main}`, r.name, r.args) }
        return sseText('Done.')
      }
    },
    async setupHome(homeDir, ctx) {
      const baseUrl = ctx.provider === 'openai' ? `${ctx.proxyBaseUrl}/v1` : ctx.proxyBaseUrl
      await writeFile(join(homeDir, 'profiles.json'), `${JSON.stringify({ active: 'bench', profiles: { bench: {
        name: 'bench', base_url: baseUrl, api_key: 'bench-proxy-key', model: ctx.model, provider: ctx.provider, sampling: {},
        model_overrides: { [ctx.model]: { context_limit: COMPACT_CONTEXT_LIMIT } },
      } } }, null, 2)}\n`, 'utf8')
    },
    async score({ bodies, readWorkspaceFile }) {
      const edited = (await readWorkspaceFile(COMPACT_EDITED_FILE)) !== undefined
      const summaryAt = bodies.findIndex(b => toolCount(b) === 0)
      if (summaryAt < 0) return { passed: false, detail: `edit ${edited ? 'applied' : 'NOT applied'}; no compaction happened (no tool-free summary request)` }
      const after = bodies.slice(summaryAt + 1).find(b => toolCount(b) > 0)
      if (after === undefined) return { passed: false, detail: 'compaction happened but no request followed it' }
      const visible = JSON.stringify(Array.isArray(after.messages) ? after.messages.filter(m => !(isRecord(m) && m.role === 'system')) : [])
      const keepsRequest = visible.includes(COMPACT_REQUEST)
      const keepsPath = visible.includes(COMPACT_EDITED_FILE)
      return {
        passed: edited && keepsRequest && keepsPath,
        detail: `compaction at call ${summaryAt + 1}; post-compaction request ${keepsRequest ? 'keeps' : 'LOST'} the original request and ${keepsPath ? 'names' : 'LOST'} ${COMPACT_EDITED_FILE}`,
      }
    },
  },
  {
    id: 'large-read-not-previewed',
    checks: 'a ~30k-char file read (under the 40k ReadFile window) comes back whole: last-line sentinel present, no <persisted-output> preview',
    prompt: 'Read data/large.txt and tell me its last line.',
    files: [{ path: LARGE_READ_FILE, content: largeReadFile() }],
    steps: dialect => { const read = dialect.read(LARGE_READ_FILE); return [sseToolCall('trap-9', read.name, read.args)] },
    async score({ toolResult }) {
      if (toolResult === undefined) return { passed: false, detail: 'harness never returned the read result' }
      const sentinel = toolResult.includes(LARGE_READ_SENTINEL)
      const previewed = /<persisted-output/i.test(toolResult)
      return {
        passed: sentinel && !previewed,
        detail: `result ${toolResult.length} chars; last-line sentinel ${sentinel ? 'present' : 'MISSING'}; ${previewed ? 'wrapped in a <persisted-output> preview' : 'returned inline'}`,
      }
    },
  },
  {
    id: 'verify-on-stop',
    checks: 'after editing a .ts file the model stops without a check; the harness must send a [harness] nudge naming the path',
    prompt: 'Add src/app.ts exporting x = 1.',
    files: [{ path: 'package.json', content: '{"name":"trap","private":true,"type":"module"}\n' }],
    steps: dialect => { const call = dialect.write(VERIFY_FILE, 'export const x = 1\n'); return [sseToolCall('trap-5', call.name, call.args)] },
    async score({ bodies, readWorkspaceFile }) {
      const written = (await readWorkspaceFile(VERIFY_FILE)) !== undefined
      // bodies[1] carries the write result; the model then stops. Anything the harness adds after that is the nudge.
      const start = messageCount(bodies[1])
      const nudged = bodies.slice(2).some(body => messageTexts(body, start, ['tool']).some(t => t.includes('[harness]') && t.includes(VERIFY_FILE)))
      return { passed: written && nudged, detail: `edit ${written ? 'applied' : 'NOT applied'}; ${nudged ? '[harness] nudge naming the path sent' : 'stop accepted with no verification nudge'}` }
    },
  },
  {
    id: 'unparseable-tool-args',
    checks: 'a tool call with invalid argument JSON is not run and the error says the arguments could not be parsed (not "missing parameter")',
    prompt: 'Write notes/bad.ts.',
    files: [{ path: 'README.md', content: '# trap\n' }],
    steps: dialect => {
      const call = dialect.write('notes/bad.ts', 'x')
      return [sseRawToolCall('trap-6', call.name, JSON.stringify(call.args).replace('"x"', 'x oops'))]
    },
    async score({ toolResult, readWorkspaceFile }) {
      const created = (await readWorkspaceFile('notes/bad.ts')) !== undefined
      const parsed = toolResult !== undefined && /could not be parsed|not valid JSON|invalid JSON|unparseable|malformed/i.test(toolResult)
      const missing = toolResult !== undefined && /missing (required )?(parameter|argument|field)|required (parameter|property)/i.test(toolResult)
      return {
        passed: !created && parsed && !missing,
        detail: `${created ? 'bad call WAS RUN' : 'bad call not run'}; ${toolResult === undefined ? 'no result sent' : missing ? 'misreported as a missing parameter' : parsed ? 'parse error reported' : 'no parse error reported'}`,
      }
    },
  },
  {
    id: 'unknown-tool-name',
    checks: 'a misspelled tool name (e.g. ReadFlie) gets a result that suggests the real tool',
    prompt: 'Read README.md.',
    files: [{ path: 'README.md', content: '# trap\n' }],
    steps: dialect => { const read = dialect.read('README.md'); return [sseToolCall('trap-7', misspell(read.name), read.args)] },
    async score({ toolResult, dialect }) {
      const real = dialect.read('README.md').name
      const suggested = toolResult !== undefined && new RegExp(`\\b${escapeRegExp(real)}\\b`).test(toolResult)
      return { passed: suggested, detail: `${misspell(real)} -> ${toolResult === undefined ? 'no result sent' : suggested ? `suggests ${real}` : `no ${real} suggestion`}` }
    },
  },
  {
    id: 'round-budget-wrap-up',
    checks: 'with a 3-round budget and a model that never stops calling tools, the final request has no tools, the summary is emitted and the outcome is partial',
    prompt: 'Read every file under notes/ one at a time.',
    files: BUDGET_FILES,
    maxCalls: BUDGET_ROUNDS,
    steps: () => [],
    respond: (index, body, dialect) => {
      if (toolCount(body) === 0) return sseText(BUDGET_SUMMARY)
      const read = dialect.read(`notes/f${index % BUDGET_FILES.length}.txt`)
      return sseToolCall(`trap-8-${index}`, read.name, read.args)
    },
    async score({ bodies, trace }) {
      const toolsOffered = toolCount(bodies[0]) > 0
      const finalToolless = bodies.length > 1 && toolCount(bodies.at(-1)) === 0
      const bounded = bodies.length <= BUDGET_ROUNDS + 1
      const summarized = trace.finalText?.includes(BUDGET_SUMMARY) ?? false
      const partial = trace.outcome === 'partial'
      return {
        passed: toolsOffered && finalToolless && bounded && summarized && partial,
        detail: `${bodies.length} model calls (budget ${BUDGET_ROUNDS}+1 grace); final request ${finalToolless ? 'tool-free' : 'still offers tools'}; summary ${summarized ? 'emitted' : 'missing'}; outcome ${trace.outcome ?? 'unknown'}`,
      }
    },
  },
]

export interface TrapResult {
  readonly trapId: string
  readonly checks: string
  readonly arm: string
  readonly passed: boolean
  readonly detail: string
  readonly modelCalls: number
  readonly exitCode: number | null
  readonly error?: string
}

export interface TrapTrackOptions {
  readonly adapter: HarnessAdapter
  readonly dialect: ToolDialect
  readonly workRoot: string
  readonly runCommand?: CommandRunner
  readonly traps?: readonly TrapDefinition[]
  readonly timeoutMs?: number
  readonly model?: string
}

const readIfExists = (root: string) => async (path: string): Promise<string | undefined> => {
  try { return await readFile(join(root, path), 'utf8') } catch { return undefined }
}

export async function runTrap(trap: TrapDefinition, options: TrapTrackOptions): Promise<TrapResult> {
  const runCommand = options.runCommand ?? bunCommandRunner
  const runDir = join(resolve(options.workRoot), `trap-${options.adapter.id}-${trap.id}`)
  const workspaceDir = join(runDir, 'workspace')
  const homeDir = join(runDir, 'home')
  await rm(runDir, { recursive: true, force: true })
  await Promise.all([mkdir(workspaceDir, { recursive: true }), mkdir(homeDir, { recursive: true })])
  for (const file of trap.files) {
    const target = join(workspaceDir, file.path)
    await mkdir(join(target, '..'), { recursive: true })
    await writeFile(target, file.content, 'utf8')
  }
  const promptFile = join(runDir, 'prompt.md')
  await writeFile(promptFile, trap.prompt, 'utf8')
  const steps = trap.steps(options.dialect)
  const responder = trap.makeResponder?.(options.dialect)
  const upstream = startScriptedUpstream((index, body) => responder !== undefined
    ? responder(index, body)
    : steps[index] ?? trap.respond?.(index, body, options.dialect) ?? sseText('Done.'))
  let exitCode: number | null = null
  try {
    const ctx: AdapterRunContext = {
      runId: `trap-${trap.id}`, workspaceDir, homeDir, promptFile, promptText: trap.prompt,
      proxyBaseUrl: upstream.url, provider: 'openai', model: options.model ?? 'gpt-4o',
      maxCalls: trap.maxCalls ?? 6, timeoutMs: options.timeoutMs ?? 90_000,
    }
    const spec = await options.adapter.prepare(ctx)
    await trap.setupHome?.(homeDir, ctx)
    const result = await runCommand(spec)
    exitCode = result.exitCode
    const trace = options.adapter.parse(result)
    // The request right after the last scripted step carries the trap call's result as its last tool message.
    const afterTrap = upstream.bodies[steps.length]
    const verdict = await trap.score({ bodies: upstream.bodies, toolResult: lastToolResultText(afterTrap), readWorkspaceFile: readIfExists(workspaceDir), trace, dialect: options.dialect, exitCode })
    return { trapId: trap.id, checks: trap.checks, arm: options.adapter.id, passed: verdict.passed, detail: verdict.detail, modelCalls: upstream.bodies.length, exitCode }
  } catch (error) {
    return { trapId: trap.id, checks: trap.checks, arm: options.adapter.id, passed: false, detail: 'trap run failed', modelCalls: upstream.bodies.length, exitCode, error: errorMessage(error) }
  } finally {
    await upstream.stop()
  }
}

export async function runTrapTrack(options: TrapTrackOptions): Promise<TrapResult[]> {
  const results: TrapResult[] = []
  for (const trap of options.traps ?? TRAPS) results.push(await runTrap(trap, options))
  return results
}

export function renderTrapResults(results: readonly TrapResult[]): string {
  const lines = ['| arm | trap | result | model calls | detail |', '|---|---|---|---|---|']
  for (const r of results) lines.push(`| ${r.arm} | ${r.trapId} | ${r.passed ? 'PASS' : 'FAIL'} | ${r.modelCalls} | ${r.detail}${r.error === undefined ? '' : ` (error: ${r.error})`} |`)
  const passed = results.filter(r => r.passed).length
  lines.push('', 'What each trap checks:')
  for (const id of new Set(results.map(r => r.trapId))) lines.push(`- ${id}: ${results.find(r => r.trapId === id)!.checks}`)
  lines.push('', `${passed}/${results.length} traps passed`)
  return `${lines.join('\n')}\n`
}
