// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { GrpoCompletion, GrpoCompletionMessage, GrpoRewardInput, GrpoRewardProgram } from './types.js'

const TAG_RE = /^[A-Za-z][A-Za-z0-9_-]*$/
const ANSWER_RE = /<answer>([\s\S]*?)<\/answer>/
const FORMAT_RE = /<reasoning>.*?<\/reasoning>\s*<answer>.*?<\/answer>/s
const TAGS = ['<reasoning>', '</reasoning>', '<answer>', '</answer>'] as const

export function extractXmlTag(text: string, tag: string): string {
  if (typeof text !== 'string') throw new TypeError('text must be text')
  if (!TAG_RE.test(tag)) throw new TypeError('tag must be an XML-style tag name')
  return (tag === 'answer' ? ANSWER_RE : new RegExp(`<${tag}>([\\s\\S]*?)<\\/${tag}>`)).exec(text)?.[1]?.trim() ?? ''
}

export const extractAnswer = (text: string): string => {
  if (typeof text !== 'string') throw new TypeError('text must be text')
  return ANSWER_RE.exec(text)?.[1]?.trim() ?? ''
}

export function completionContent(completion: GrpoCompletion): string {
  if (typeof completion === 'string') return completion
  if (Array.isArray(completion)) {
    const first = (completion as readonly GrpoCompletionMessage[])[0]
    if (first === undefined || typeof first.content !== 'string') throw new TypeError('completion message arrays must contain a first text content item')
    return first.content
  }
  const msg = completion as GrpoCompletionMessage
  if (typeof msg.content !== 'string') throw new TypeError('completion messages must contain text content')
  return msg.content
}

export function correctnessReward(completions: readonly GrpoCompletion[], answers: readonly (string | null | undefined)[]): readonly number[] {
  const n = Math.min(completions.length, answers.length), out = new Array<number>(n)
  for (let i = 0; i < n; i += 1) {
    const target = answers[i]
    out[i] = typeof target === 'string' && extractAnswer(completionContent(completions[i]!)) === target ? 2 : 0
  }
  return out
}

export const formatReward = (completions: readonly GrpoCompletion[]): readonly number[] =>
  completions.map(c => (FORMAT_RE.test(completionContent(c)) ? 0.5 : 0))

export const incrementalFormatReward = (completions: readonly GrpoCompletion[]): readonly number[] =>
  completions.map(c => {
    const text = completionContent(c)
    let score = 0
    for (const tag of TAGS) if (text.includes(tag)) score += 0.125
    const closing = text.lastIndexOf('</answer>')
    return closing === -1 ? score : score - text.slice(closing + 9).trim().length * 0.001
  })

export const BASIC_GRPO_REWARD_PROGRAMS: readonly GrpoRewardProgram[] = [
  { id: 'incremental-format', description: 'Rewards each reasoning/answer tag and penalizes trailing text after </answer>.', evaluate: i => incrementalFormatReward(i.completions) },
  { id: 'format', description: 'Rewards complete <reasoning> followed by <answer> structure.', evaluate: i => formatReward(i.completions) },
  { id: 'correctness', description: 'Rewards an extracted <answer> that exactly equals the GSM8K target.', evaluate: i => correctnessReward(i.completions, i.answers ?? []) },
]

export const evaluateBasicGrpoRewards = (input: GrpoRewardInput): Readonly<Record<string, readonly number[]>> =>
  Object.fromEntries(BASIC_GRPO_REWARD_PROGRAMS.map(p => [p.id, p.evaluate(input)]))
