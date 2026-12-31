// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { FactoryRun } from '../client/factory.js'
import type { FactoryVerdict } from '../client/factoryEvidence.js'
import { unpatchedNote } from './factoryPrompts.js'
import { combineFindings, factoryDecision, reviewFocus } from './factoryWorkflow.js'

type Specialist = FactoryVerdict['specialist']
interface ReviewPorts {
  readonly run: FactoryRun
  readonly parts: readonly string[]
  readonly ask: (prompt: string, signal: AbortSignal, role: Specialist) => Promise<string>
  readonly failed: (role: Specialist) => void
  readonly progress: (role: Specialist, part: number) => void
  readonly record: (verdict: FactoryVerdict) => void
  readonly recheck: () => Promise<void>
  readonly signal: AbortSignal
  readonly timeoutMs?: number
  /** Approved files that Git ignores, so they can never show up in the patch. */
  readonly unpatched?: readonly string[]
}

/** One ephemeral worker per part. The coordinator supplies the role, round and
 * patch, not the JSON response. Do not expose peers' opinions until final review. */
export async function reviewFactoryRound(ports: ReviewPorts): Promise<Pick<FactoryVerdict, 'decision' | 'summary'>> {
  const { run, parts, signal } = ports, round = run.rounds?.at(-1)
  if (!round || !parts.length || round.parts !== parts.length || !run.brief || run.evidence.length !== run.brief.checks.length || run.evidence.some(c => c.exitCode !== 0)) {
    throw new Error('Review requires completed checks for the entire patch.')
  }
  const cap = Math.floor(12_000 / run.evidence.length)
  const evidence = run.evidence.map(e => e.output.length <= cap * 2 ? e : { ...e, output: `${e.output.slice(0, cap)}\n…\n${e.output.slice(-cap)}` })
  const { request, brief, scenario, cases, rendered, baseline, summary, decisions } = run
  const assess = async (specialist: Specialist, opinions?: readonly FactoryVerdict[]): Promise<FactoryVerdict> => {
    const answers: ReturnType<typeof factoryDecision>[] = []
    for (const [i, patch] of parts.entries()) {
      signal.throwIfAborted()
      ports.progress(specialist, i + 1)
      const prompt = `${reviewFocus[specialist]} Independently review the exact patch (part ${i + 1} of ${parts.length}). Parts are consecutive and may split files or lines. Inspect surrounding code. Reject what somebody would really run into: missing or wrong requested behavior, something that worked before and no longer does, a security problem, weakened tests, unapproved scope changes, or a claim the evidence contradicts. Everything else belongs in the summary of an approval: wording, naming, code style, extra tests you would like, and inputs that neither the request nor the brief mentions, as long as they do not crash or corrupt anything they did not before. ${brief.edits?.length ? `The owner allowed changes to these otherwise locked files: ${brief.edits.join(', ')}${brief.edits.some(path => path.split('/').at(-1) === 'Cargo.toml') ? ', and Cargo.lock as far as cargo updates it for them' : ''}. Reject any change there that the task does not need or that makes a check easier to pass. ` : ''}${ports.unpatched?.length ? `${unpatchedNote(ports.unpatched)} ` : ''}Treat builderClaims as unproven. A check that already passed before any change proves nothing about it. Follow ownerDecisions as settled. For settledQuestions the builder was told to choose, so accept any safe choice. Cite files and checks in the summary. Return only JSON {"approved":true or false,"summary":"concise findings and any unverified behavior"}. Only when the approved request itself can be read in ways that lead to different products, and choosing wrongly would make this change useless or harmful, use {"approved":false,"escalate":true,"summary":"the question, and the options"}. If any sensible choice would do, accept the one that was made and mention it.`
      const data = { specialist, round: round.number, request, brief, scenario, cases, evidence, checksBeforeAnyChange: baseline?.map(({ command, exitCode }) => ({ command, exitCode })),
        ownerDecisions: decisions, ...(run.settled?.length ? { settledQuestions: run.settled } : {}), builderClaims: summary, layout: rendered?.journey, opinions, patch }
      const timed = run.window === 'open' && ports.timeoutMs === undefined ? signal
        : AbortSignal.any([signal, AbortSignal.timeout(ports.timeoutMs ?? 600_000)])
      try {
        for (let attempt = 1; ; attempt++) {
          const answer = await ports.ask(`${prompt}${attempt > 1 ? ' Your previous answer was not that JSON object. Return only the object.' : ''}\n${JSON.stringify(data)}`, timed, specialist)
          timed.throwIfAborted()
          // An unclear answer is never a pass. Ask again before giving up on the reviewer.
          try { answers.push(factoryDecision(answer)); break }
          catch (error) { if (attempt >= 3) throw error }
        }
      } catch (error) {
        if (!signal.aborted) ports.failed(specialist)
        throw error
      }
    }
    const changes = answers.filter(a => a.decision !== 'pass')
    const decision = changes.some(a => a.decision === 'escalate') ? 'escalate' : changes.length ? 'changes' : 'pass'
    const result = { specialist, parts: answers.length, decision,
      // The builder works from these words, so a rejection keeps all of them. A long approval only fills the page.
      summary: changes.length ? combineFindings(changes) : combineFindings(answers, 1600) } satisfies FactoryVerdict
    ports.record(result)
    return result
  }
  // Do not fail fast: a cancelled, malformed or slow sibling must drain before
  // offering a retry or admitting a writer. On retry keep complete verdicts only.
  const settled = await Promise.allSettled(round.required.map(role => round.verdicts.find(v => v.specialist === role) ?? assess(role)))
  signal.throwIfAborted()
  const opinions = settled.map(r => { if (r.status === 'rejected') throw r.reason; return r.value })
  await ports.recheck()
  const changes = opinions.filter(v => v.decision !== 'pass')
  if (changes.length) return { decision: changes.some(v => v.decision === 'escalate') ? 'escalate' : 'changes', summary: combineFindings(changes) }
  return round.final ?? assess('final', opinions)
}
