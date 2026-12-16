// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isUserQuestionTool } from '../tools/askUserPolicy.js'
import { messageText, type ChatMessage, type HarnessOrigin } from '../types/messages.js'
import { TURN_RESUME_PROMPT } from './turnResume.js'

/**
 * Stops a model from asking a person the same thing over and over. Only the
 * native user-question tools go through here: approvals, plan reviews and
 * consent prompts never do.
 *
 * An answer holds only for the work it was given for. The same words asked later
 * ("Should I push the branch?") can mean something else, so anything that starts
 * new work forgets every earlier answer and the person is asked again.
 */

export const MAX_CONSECUTIVE_QUESTION_CALLS = 2
export const ALREADY_ANSWERED_NOTE = 'Already answered. Do not ask this again; act on it now.'
export const CONTINUE_QUESTION_REFUSED = 'Question not shown: policy forbids asking whether to continue. Continue the approved plan now. If something really blocks you, write the blocker in your report and stop.'
export const QUESTION_LIMIT_REACHED = `Question not shown: more than ${MAX_CONSECUTIVE_QUESTION_CALLS} question calls in a row with no other tool call between them. No more questions are allowed for the rest of this turn. Use the answers you have, choose the safest default for anything still open, and continue. If something really blocks you, write the blocker in your report and stop.`

const MAX_REMEMBERED_ANSWERS = 200

export interface AnsweredQuestion {
  readonly answer: string
  readonly options: readonly string[]
  readonly answeredBy?: string
  readonly auto?: boolean
}

/** Case, whitespace, punctuation and "(Recommended)" do not make a question new. `+` and `#` do: C, C++ and C# differ. */
export function normalizeQuestionText(text: string): string {
  const plain = text.normalize('NFKC').toLowerCase().replace(/\(\s*recommended\s*\)/g, ' ')
  return plain.replace(/['’]/g, '').replace(/[^\p{L}\p{N}\p{M}+#]+/gu, ' ').trim() || plain.trim()
}

const LEAD = '(?:(?:so|ok|okay|and|now) )?(?:(?:should|shall|can|may|could) (?:i|we)(?: now| just)? |(?:do you |would you )?(?:want|like) (?:me|us) to |(?:is it |are you )?(?:ok|okay|fine|alright)(?: for me| with me)? (?:to |if i |if we )|(?:am i |are we )?(?:ready|clear|good|cleared) (?:for me )?to |(?:please )?confirm (?:that )?(?:i|we) (?:should|can|may) )?'
const VERB = '(?:continue|continuing|proceed|proceeding|keep (?:going|working|implementing|coding|building)|carry on|go (?:on|ahead)|move (?:on|forward)|resume)'
// Deliberately a closed list. Any word outside it ("migration", "delete", "or") means there is something to decide.
const FILLER = '(?:with|on|the|this|that|it|my|your|a|as|is|all|rest|of|remaining|current|existing|approved|agreed|planned|same|next|brief|plan|task|tasks|work|working|job|goal|implementation|implementing|coding|step|steps|phase|part|now|from|here|to|until|done|finished|finish|complete|completion|written|described|outlined|please|then|and|by|yourself|autonomously)'
const WITHOUT = 'without (?:(?:any|more|further|additional|asking|me|you) )*(?:questions?|asking|confirmation|confirming|approval|input|interruptions?|stopping|pausing|waiting)(?: again)?'
const CONTINUE_PATTERN = new RegExp(`^${LEAD}${VERB}(?: (?:${WITHOUT}|${FILLER}))*(?: yes no| y n)?$`)
const YES = /^(?:yes|yep|yeah|y|ok|okay|sure)(?: |$)/
const NO = /^(?:no|n|nope|stop|pause|wait|cancel|hold|not (?:now|yet)|later)(?: |$)/

/**
 * True only when the whole question is "may I carry on?". A question that names
 * something to decide, or whose choices are real alternatives, is not one.
 */
export function isContinueQuestion(question: string, options: readonly string[] = []): boolean {
  if (!CONTINUE_PATTERN.test(normalizeQuestionText(question))) return false
  return options.every(option => {
    const text = normalizeQuestionText(option), rest = text.replace(YES, '').trim()
    return rest === '' || NO.test(text) || CONTINUE_PATTERN.test(rest)
  })
}

/** Same words with different choices ("Which one?") is a different question. */
function sameChoices(previous: AnsweredQuestion, options: readonly string[]): boolean {
  if (!previous.options.length || !options.length) return true
  const now = new Set(options.map(normalizeQuestionText))
  if (now.has(normalizeQuestionText(previous.answer))) return true
  const before = new Set(previous.options.map(normalizeQuestionText))
  return before.size === now.size && [...before].every(option => now.has(option))
}

export class SessionQuestionGuard {
  private readonly answers = new Map<string, AnsweredQuestion[]>()
  private consecutive = 0
  private refusing = false
  /** Objective of the goal rounds this work belongs to, if any. */
  private objective: string | undefined
  /** Set when this work created a goal itself, so that goal's first round still belongs to it. */
  private createdObjective: string | undefined

  /** Replays the transcript, so a restarted daemon remembers only what still applies. */
  constructor(messages: readonly ChatMessage[] = []) {
    const asked = new Map<string, unknown>()
    for (const message of messages) {
      if (message.role === 'user') { if (message.xerxes_compaction_summary !== true) this.messageStarts(message.origin, messageText(message)) }
      else if (message.role === 'assistant') {
        for (const call of message.tool_calls ?? []) {
          if (isUserQuestionTool(call.function.name)) asked.set(call.id, call.function.arguments)
          else this.otherToolCalled(call.function.name, call.function.arguments)
        }
      } else if (message.role === 'tool' && asked.has(message.tool_call_id)) {
        for (const { question, answered } of answersInResult(messageText(message), asked.get(message.tool_call_id))) this.remember(question, answered)
      }
    }
  }

  beginTurn(origin: HarnessOrigin | undefined, text: string): void {
    this.consecutive = 0
    this.refusing = false
    this.messageStarts(origin, text)
  }

  /** New work. Also used for a message that reaches a running turn. */
  forgetAnswers(): void {
    this.answers.clear()
    this.objective = undefined
    this.createdObjective = undefined
  }

  otherToolCalled(name: string, input: Readonly<Record<string, unknown>>): void {
    this.consecutive = 0
    if (name === 'create_goal' && typeof input.objective === 'string') this.createdObjective = JSON.stringify(input.objective.trim())
  }

  /** Counts one question call. Returns the refusal once the limit is passed; it then holds until the next turn. */
  questionCalled(): string | undefined {
    this.consecutive += 1
    if (this.consecutive > MAX_CONSECUTIVE_QUESTION_CALLS) this.refusing = true
    return this.refusing ? QUESTION_LIMIT_REACHED : undefined
  }

  answered(question: string, options: readonly string[]): AnsweredQuestion | undefined {
    return this.answers.get(normalizeQuestionText(question))?.findLast(entry => sameChoices(entry, options))
  }

  remember(question: string, answered: AnsweredQuestion): void {
    const key = normalizeQuestionText(question)
    const entries = [...(this.answers.get(key) ?? []), answered].slice(-5)
    this.answers.delete(key)
    this.answers.set(key, entries)
    if (this.answers.size > MAX_REMEMBERED_ANSWERS) this.answers.delete(this.answers.keys().next().value!)
  }

  private messageStarts(origin: HarnessOrigin | undefined, text: string): void {
    // Harness notes and an automatic restart belong to the turn already under way.
    if (origin === 'harness' || (origin === 'agent' && text.trimEnd().endsWith(TURN_RESUME_PROMPT))) return
    if (origin !== 'goal') { this.forgetAnswers(); return }
    const round = goalRoundOf(text)
    const continues = round !== undefined && (round.objective === this.createdObjective || (round.number > 1 && round.objective === this.objective))
    if (!continues) this.forgetAnswers()
    this.createdObjective = undefined
    this.objective = round?.objective
  }
}

/** Reads the header written by `goalRoundPrompt`. */
function goalRoundOf(text: string): { readonly objective: string; readonly number: number } | undefined {
  const match = /<goal_round>\nObjective: (".*")\n[\s\S]*?^Round (\d+)/m.exec(text)
  return match ? { objective: match[1]!, number: Number(match[2]) } : undefined
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)
const parseJson = (text: string): unknown => { try { return JSON.parse(text) } catch { return undefined } }
const optionTexts = (value: unknown): string[] => Array.isArray(value)
  ? value.map(option => typeof option === 'string' ? option.trim() : isRecord(option) && typeof option.label === 'string' ? option.label.trim() : '').filter(Boolean)
  : []

function answersInResult(content: string, input: unknown): { question: string; answered: AnsweredQuestion }[] {
  const result = parseJson(content)
  if (!isRecord(result)) return []
  const asked = isRecord(input) ? Array.isArray(input.questions) ? input.questions : [input] : []
  return (Array.isArray(result.answers) ? result.answers : [result]).flatMap(reply => {
    if (!isRecord(reply) || typeof reply.question !== 'string' || typeof reply.answer !== 'string' || !reply.answer) return []
    const source = asked.find(item => isRecord(item) && [item.question, item.prompt].some(text => typeof text === 'string' && text.trim() === reply.question))
    return [{
      question: reply.question,
      answered: {
        answer: reply.answer, options: isRecord(source) ? optionTexts(source.options) : [],
        ...(typeof reply.answered_by === 'string' ? { answeredBy: reply.answered_by } : {}), ...(reply.auto_answered === true ? { auto: true } : {}),
      },
    }]
  })
}
