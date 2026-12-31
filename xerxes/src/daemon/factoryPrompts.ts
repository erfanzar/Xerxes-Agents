// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { FactoryBrief, FactoryEvidence, FactoryRun } from '../client/factory.js'
import type { FactoryRound } from '../client/factoryEvidence.js'
import { isRecord } from '../core/parse.js'
import { redactString } from '../security/redact.js'
import { briefFormat, editsFormat, hostFacts, plannerProposal } from './factoryChecks.js'
import { factoryJson } from './factoryJson.js'
import { factoryDigest, factoryHasScreen } from './factoryWorkflow.js'

/** The same problem this many times in a row means the approach is wrong, not unfinished. */
export const FACTORY_RETHINK_AFTER = 3
/** Far past any honest repair. Only a runaway job gets here. */
export const FACTORY_STUCK_AFTER = 12

const clip = (text: string, limit: number): string => text.length <= limit ? text : `${text.slice(0, limit * 0.4)}\n…\n${text.slice(-limit * 0.6)}`

export function scoutPrompt(request: string, problem = ''): string {
  return `Inspect the project read-only. Identify one concrete end-to-end user scenario and an independent failure case. Return only JSON {"success":"actions and expected behavior","negative":"failure steps and expected recovery"}. Do not edit or implement.${retry(problem)}\n${request}`
}

/** Without this a job with a screen gets every feature and no design. */
const screenPlan = 'If people will see a screen, say in the scope how it should look and work, because the builder makes only what the brief asks for: what each screen is for, what stands out first, what is tucked away until needed, where things go at the normal and the smallest window size, and what shows when it is empty, loading, working and failed. Follow the project\'s own design files and existing screens when it has them.'

const screenBuild = [
  'People will look at this, so the design is part of the work. A plain grid of every control and value is not finished.',
  '- Follow the project\'s design files and existing screens. If there are none, pick one small set of text sizes, spacing steps and colors, and use only those.',
  '- Give each screen one clear main thing and one main action. Group what belongs together and hide rarely changed settings until they are asked for.',
  '- Design the empty, loading, working and failed states. Never fill a screen with repeated placeholders such as "Unavailable": say once what is missing and what to do next.',
  '- Line things up, size columns to their content, and leave no large empty areas or clipped text at the normal and the smallest window size.',
  '- Use the platform\'s own controls and behavior. Support light and dark, keyboard use and readable contrast.',
  '- If the screen can be drawn to an image offline and you can open images, look at it with realistic content in every state and improve it before you finish. If not, say that nobody has seen it yet.',
].join('\n')

export function plannerPrompt(request: string, problem = ''): string {
  return `Inspect the project read-only. Draft a concise implementation brief in the user's language. Do not edit or implement. Each check must fail if the requested behavior is missing. Do not demand something in one field that another field or a check forbids. ${screenPlan} ${briefFormat} ${editsFormat} ${hostFacts()}${retry(problem)}\n${request}`
}

const retry = (problem: string): string => problem ? `\nYour previous answer could not be used: ${problem} Correct this and return the complete JSON object again, with nothing after it.` : ''

export function criticPrompt(run: FactoryRun, brief: FactoryBrief): string {
  return `Another agent wrote this build brief. Read it as a skeptical engineer who has to build from it and will be judged by its checks. Inspect the project read-only. Report only problems that would make the build fail or produce the wrong result: contradictions between the request, scope, constraints and checks; missing requested behavior; a check that would pass without the change, cannot run offline with the project read-only, or names a test that nobody is asked to write; an existing test, manifest or setting that must change but is missing from "edits"; an entry in "edits" that is not needed. The host copies the project's installed dependencies into the build, so do not ask whether they are installed. ${hostFacts()} Do not report style, wording or extra ideas. If only the owner can decide what the product should do, make it a question. Never ask the owner about tools or this computer: the host finds out by itself whether each command can run here. Return only JSON {"problems":["what is wrong and how to correct it"],"questions":["what the owner should decide"]}. Use empty lists when the brief is ready.\n${JSON.stringify({ request: run.request, brief, cases: run.cases })}`
}

export function criticFindings(text: string): { problems: string[]; questions: string[] } | undefined {
  const answer = factoryJson(text)
  const list = (value: unknown): string[] | undefined => value === undefined ? [] : Array.isArray(value) && value.every(v => typeof v === 'string')
    ? value.map(v => redactString(v.replaceAll('\0', '').trim()).slice(0, 1000)).filter(Boolean).slice(0, 12) : undefined
  if (!isRecord(answer)) return
  const problems = list(answer.problems), questions = list(answer.questions)
  return problems && questions ? { problems, questions } : undefined
}

/** A corrected brief, and which of the second reader's questions it leaves open. */
export function correctedBrief(text: string, questions: readonly string[]): { brief?: FactoryBrief; questions: string[] } {
  const answer = factoryJson(text)
  if (!isRecord(answer)) return { questions: [...questions] }
  const { openQuestions, ...rest } = answer
  // Only the reader's own questions count. Anything unclear stays open for the owner.
  const open = Array.isArray(openQuestions) && openQuestions.every(q => typeof q === 'number') ? questions.filter((_q, i) => openQuestions.includes(i + 1)) : [...questions]
  const { brief } = plannerProposal(JSON.stringify(rest))
  return { ...(brief ? { brief } : {}), questions: open }
}

export interface BuilderInput {
  readonly run: FactoryRun
  readonly brief: FactoryBrief
  readonly repairing: boolean
  readonly revision: string
  readonly stuck: number
  /** An earlier version of this change that did not fit the owner's newer files. */
  readonly earlierPatch?: string
  /** Approved files that Git ignores. */
  readonly unpatched?: readonly string[]
}

/** Otherwise a reviewer can ask for something no builder is able to deliver. */
export const unpatchedNote = (paths: readonly string[] | undefined): string => paths?.length
  ? `This project's Git ignores ${paths.join(', ')}, so no change there can be part of the patch, whatever the brief says. That is correct. Never ask for it, and do not change the ignore rules for it.` : ''

export function builderPrompt({ run, brief, repairing, revision, stuck, earlierPatch, unpatched }: BuilderInput, interruption: string): string {
  const failed = run.evidence.filter(check => check.exitCode !== 0)
  const share = Math.floor(24_000 / Math.max(1, failed.length))
  const findings = {
    failedChecks: failed.map(({ command, description, exitCode, output }) => ({ command, description, exitCode, output: clip(output, Math.min(8_000, share)) })),
    ...(run.review === undefined ? {} : { review: run.review }),
  }
  const earlier = (run.rounds ?? []).slice(-6, -1).map(roundSummary).filter(row => row.failed.length || row.requested.length)
  return [
    repairing ? 'Your last version of this change was checked by the host and is not accepted yet. Fix every finding below in this checkout. Look for the cause, not just the symptom.'
      : 'Implement the approved brief completely in this checkout.',
    interruption,
    stuck >= FACTORY_RETHINK_AFTER ? `This is attempt ${stuck + 1} with the same problem, so the current approach does not work. Do not adjust it again. Reread the output, test your assumptions against the code, and solve it a different way, even if that means replacing your earlier change.` : '',
    'How to work:',
    '- Read the relevant code and any edits already in this checkout first. Keep unrelated work as it is.',
    '- Give every path relative to the project root.',
    '- Add tests for the new behavior and for the failure case. Do not leave placeholders, skipped tests or weakened assertions.',
    '- Run the approved checks yourself with exec_command. Read what fails and keep going until they pass. Checks run offline and see the project read-only. They may write only to the temporary folder (TMPDIR, or CARGO_TARGET_TMPDIR in Rust tests). The name localhost may not be found there: use 127.0.0.1.',
    `- ${hostFacts()}`,
    `- Existing tests, manifests and runner settings are locked. ${brief.edits?.length ? `The owner approved changes to: ${brief.edits.join(', ')}. Change them only as far as the task needs, and never to make a check easier to pass.${brief.edits.some(path => path.split('/').at(-1) === 'Cargo.toml') ? ' After changing Cargo.toml, run a cargo command: it updates Cargo.lock for you, which is approved too.' : ''}` : 'None are approved for this build.'}`,
    unpatched?.length ? `- ${unpatchedNote(unpatched)}` : '',
    factoryHasScreen(run) ? screenBuild : '',
    run.settled?.length ? '- The owner has not answered openQuestions. For each one choose the safest option that fits the request, and name your choice in your final answer.' : '',
    '- If a tool call is refused, read the reason and take another way. Do not repeat it.',
    'The host runs the approved checks again and independent reviewers read the patch, so report honestly. When you are done, answer in plain words, at most 120 words: what changed, which checks you ran and how they ended, and anything you could not do.',
    JSON.stringify({ request: run.request, brief, cases: run.cases, ...(run.decisions?.length ? { ownerDecisions: run.decisions } : {}), ...(run.settled?.length ? { openQuestions: run.settled } : {}), ...(revision ? { revision } : {}),
      ...(!repairing && run.baseline?.length ? { checksBeforeAnyChange: run.baseline } : {}), ...(repairing ? { findings } : {}), ...(earlier.length ? { earlierAttempts: earlier } : {}),
      ...(earlierPatch ? { earlierPatch: `These parts of the earlier version were written for older files and no longer apply. Everything else from it is already in this checkout. Bring the intent of these parts over to the current files.\n${earlierPatch}` } : {}) }),
  ].filter(Boolean).join('\n')
}

function roundSummary(round: FactoryRound) {
  return {
    attempt: round.number,
    failed: round.checks.filter(c => c.exitCode !== 0).map(c => ({ command: c.command, output: c.excerpt })),
    requested: round.verdicts.filter(v => v.decision !== 'pass').map(v => v.summary),
  }
}

/** Names the files a builder says it cannot finish without. The coordinator decides whether they were locked at all. */
export function neededFiles(answer: string): string[] {
  return [...answer.matchAll(/^[\s>*-]*NEEDS FILE:\s*(.+?)\s*$/gm)].flatMap(match => match[1]!.split(',')).map(path => path.trim().replace(/^[`"']|[`"'.]$/g, '').replace(/^\.\//, ''))
}

/** Equal keys mean a repair changed nothing that matters. Times, counts and addresses differ on every run. */
export function failureKey(failed: readonly FactoryEvidence[], round: FactoryRound | undefined): string {
  if (failed.length) return factoryDigest(JSON.stringify(failed.map(c => [c.command, c.output.replace(/\x1b\[[\d;]*m/g, '').replace(/(?:\/private)?\/(?:tmp|var\/folders)\/[^\s"'):,]+/g, '#').replace(/0x[\da-f]+|\d+(?:\.\d+)?/gi, '#')])))
  return factoryDigest(JSON.stringify((round?.verdicts ?? []).filter(v => v.decision !== 'pass').map(v => v.summary).concat(round?.final?.summary ?? [])))
}
