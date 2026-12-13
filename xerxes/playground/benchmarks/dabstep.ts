// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { BenchmarkDatasetError, type BenchmarkAdapter, type BenchmarkTask, type BenchmarkTaskFile, type LoadResult } from './types.js'
import { applySelection, listFilesRecursive, optionalText, parseJsonl, pathExists, readDatasetText, requiredText, verdict } from './util.js'

const ID = 'dabstep'

export const DABSTEP_EXPECTED_LAYOUT: readonly string[] = [
  'tasks/dev.jsonl (one JSON object per line: task_id, question, answer, optional guidelines and level)',
  'context/ (optional shared data files, copied into every task working directory as context/...)',
]

export function createDabstepAdapter(): BenchmarkAdapter {
  return {
    id: ID,
    async load(datasetDir, opts): Promise<LoadResult> {
      const rel = 'tasks/dev.jsonl'
      const records = parseJsonl(ID, datasetDir, rel, await readDatasetText(ID, datasetDir, rel, DABSTEP_EXPECTED_LAYOUT), DABSTEP_EXPECTED_LAYOUT)
      const fail = (problem: string) => new BenchmarkDatasetError(ID, datasetDir, problem, DABSTEP_EXPECTED_LAYOUT)

      const files: BenchmarkTaskFile[] = []
      const contextDir = join(datasetDir, 'context')
      if (await pathExists(contextDir)) {
        for (const file of await listFilesRecursive(contextDir)) files.push({ path: `context/${file}`, sourcePath: join(contextDir, file) })
      }

      const tasks: BenchmarkTask[] = []
      const excluded: { id: string; reason: string }[] = []
      for (const record of records) {
        const id = `dabstep-${requiredText(record, 'task_id', fail)}`
        const question = requiredText(record, 'question', fail)
        const expected = typeof record.answer === 'number' && Number.isFinite(record.answer) ? String(record.answer) : optionalText(record, 'answer')
        if (expected === undefined) { excluded.push({ id, reason: 'no public answer to grade against' }); continue }
        const guidelines = optionalText(record, 'guidelines')
        const level = optionalText(record, 'level')
        tasks.push({
          id, benchmark: ID, files, grader: { kind: 'answer', expected },
          prompt: `${question}${guidelines === undefined ? '' : `\nGuidelines: ${guidelines}`}\nThe data files are in ./context. End your reply with one line: FINAL ANSWER: <answer>`,
          tags: level === undefined ? ['data-analysis'] : ['data-analysis', `level-${level}`],
        })
      }
      return applySelection({ tasks, excluded }, opts)
    },
    async grade(task, run) {
      if (task.grader.kind !== 'answer') throw new Error(`${task.id}: dabstep adapter cannot grade a ${task.grader.kind} task`)
      const actual = extractFinalAnswer(run.finalText)
      const ok = dabstepAnswersMatch(task.grader.expected, actual)
      return verdict(ok, ok ? 1 : 0, ok ? `answer matched (${actual})` : `expected ${task.grader.expected}, got ${actual || '(no answer)'}`)
    },
  }
}

export function extractFinalAnswer(text: string): string {
  const last = [...text.matchAll(/final\s+answer\s*[:\-]\s*(.+)/gi)].at(-1)?.[1]
  if (last !== undefined) return last.trim()
  return text.split('\n').map(l => l.trim()).filter(Boolean).at(-1) ?? ''
}

const clean = (v: string): string => v.trim().replace(/^[*_`"'\s]+|[*_`"'\s]+$/g, '').replace(/\.$/, '').replace(/\s+/g, ' ').toLowerCase()
const THOUSANDS = /^-?\d{1,3}(,\d{3})+(\.\d+)?$/

function parseNumber(value: string): number | undefined {
  const base = value.replace(/[$€£%\s]/g, '')
  const stripped = THOUSANDS.test(base) ? base.replace(/,/g, '') : base
  if (!/^-?\d+(\.\d+)?$/.test(stripped)) return undefined
  const parsed = Number(stripped)
  return Number.isFinite(parsed) ? parsed : undefined
}

export function dabstepAnswersMatch(expectedRaw: string, actualRaw: string): boolean {
  const expected = clean(expectedRaw), actual = clean(actualRaw)
  if (!expected || !actual) return false
  const expNum = parseNumber(expected)
  if (expNum !== undefined) {
    const actNum = parseNumber(actual)
    if (actNum === undefined) return false
    const stripped = expected.replace(/[$€£%\s,]/g, '')
    const dot = stripped.indexOf('.')
    const scale = 10 ** (dot < 0 ? 0 : stripped.length - dot - 1)
    return Math.round(actNum * scale) / scale === Math.round(expNum * scale) / scale
  }
  if (expected.includes(',')) {
    const toSet = (v: string) => v.split(',').map(clean).filter(Boolean).sort()
    const left = toSet(expected), right = toSet(actual)
    return left.length === right.length && left.every((item, i) => item === right[i])
  }
  return expected === actual
}
