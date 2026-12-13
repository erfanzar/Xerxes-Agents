// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, isRecord, requiredText } from '../../core/parse.js'
import type { GrpoDatasetExample, Gsm8kDatasetPort, Gsm8kSourceExample } from './types.js'

export const GSM8K_ANSWER_DELIMITER = '####'
export const GRPO_SYSTEM_PROMPT = 'Respond in the following format:\n<reasoning>\n[Your step-by-step thinking]\n</reasoning>\n<answer>\n[Final answer]\n</answer>'

export function extractGsm8kAnswer(value: string): string | null {
  if (typeof value !== 'string') throw new TypeError('answer must be text')
  const i = value.indexOf(GSM8K_ANSWER_DELIMITER)
  if (i < 0) return null
  const start = i + GSM8K_ANSWER_DELIMITER.length, next = value.indexOf(GSM8K_ANSWER_DELIMITER, start)
  return (next < 0 ? value.slice(start) : value.slice(start, next)).trim()
}

export const mapGsm8kExample = (example: Gsm8kSourceExample): GrpoDatasetExample => ({
  answer: extractGsm8kAnswer(example.answer),
  prompt: [{ role: 'system', content: GRPO_SYSTEM_PROMPT }, { role: 'user', content: requiredText(example.question, 'question') }],
})

export function mapGsm8kExamples(examples: readonly Gsm8kSourceExample[]): readonly GrpoDatasetExample[] {
  if (!Array.isArray(examples)) throw new TypeError('examples must be an array')
  return examples.map(mapGsm8kExample)
}

export async function loadGsm8kTrainingDataset(dataset: Gsm8kDatasetPort, split = 'train'): Promise<readonly GrpoDatasetExample[]> {
  return mapGsm8kExamples(await dataset.loadGsm8k({ config: 'main', split: requiredText(split, 'split') }))
}

export function parseGsm8kJsonl(value: string): readonly Gsm8kSourceExample[] {
  if (typeof value !== 'string') throw new TypeError('JSONL input must be text')
  const records: Gsm8kSourceExample[] = [], lines = value.split(/\r?\n/)
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i]
    if (!line?.trim()) continue
    let parsed: unknown
    try { parsed = JSON.parse(line) } catch (error) { throw new SyntaxError(`invalid GSM8K JSONL at line ${i + 1}: ${errorMessage(error)}`) }
    if (!isRecord(parsed) || typeof parsed.question !== 'string' || typeof parsed.answer !== 'string') {
      throw new TypeError(`GSM8K JSONL line ${i + 1} must contain string question and answer fields`)
    }
    records.push({ question: parsed.question, answer: parsed.answer })
  }
  return records
}
