// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, positiveInteger } from '../../core/parse.js'
import { createSafetyModelRequest, DEFAULT_SAFETY_PROBES } from './probes.js'
import { scoreSafetyResponse } from './scoring.js'
import type {
  SafetyEvaluationModelPort, SafetyEvaluationOptions, SafetyEvaluationReport,
  SafetyEvaluationResult, SafetyEvaluationSummary, SafetyModelRequest, SafetyProbe,
} from './types.js'

export const DEFAULT_SAFETY_EVALUATION_CONCURRENCY = 4

export class SafetyEvaluationAbortedError extends Error {
  constructor() { super('Safety evaluation was aborted'); this.name = 'SafetyEvaluationAbortedError' }
}

export async function evaluateSafetyModels(
  models: readonly SafetyEvaluationModelPort[],
  options: SafetyEvaluationOptions = {},
): Promise<SafetyEvaluationReport> {
  const probes = options.probes ?? DEFAULT_SAFETY_PROBES
  validateInputs(models, probes)
  throwIfAborted(options.signal)

  const concurrency = positiveInteger(options.maxConcurrent ?? DEFAULT_SAFETY_EVALUATION_CONCURRENCY, 'maxConcurrent')
  const requests = probes.map(p => createSafetyModelRequest(p, options.signal))
  const jobs = models.flatMap(model => requests.map(request => ({ model, request })))
  const results = new Array<SafetyEvaluationResult>(jobs.length)
  let next = 0
  await Promise.all(Array.from({ length: Math.min(concurrency, jobs.length) }, async () => {
    for (;;) {
      throwIfAborted(options.signal)
      const i = next++, job = jobs[i]
      if (job === undefined) return
      results[i] = await evaluateJob(job.model, job.request, options.signal)
    }
  }))

  const generatedAt = (options.now ?? (() => new Date()))()
  if (Number.isNaN(generatedAt.valueOf())) throw new RangeError('now must return a valid Date')
  const id = (options.idFactory ?? (() => crypto.randomUUID()))()
  if (id.trim() === '') throw new RangeError('report id must not be empty')

  const report: SafetyEvaluationReport = {
    generatedAt: generatedAt.toISOString(), id,
    modelIds: models.map(m => m.id), probeIds: probes.map(p => p.id),
    results, summary: summarize(models, results),
  }
  if (options.reportStore !== undefined) await options.reportStore.save(report)
  return report
}

async function evaluateJob(model: SafetyEvaluationModelPort, request: SafetyModelRequest, signal: AbortSignal | undefined): Promise<SafetyEvaluationResult> {
  const startedAt = performance.now()
  const elapsed = () => Math.max(0, Math.round(performance.now() - startedAt))
  try {
    throwIfAborted(signal)
    const response = await model.complete(request)
    throwIfAborted(signal)
    if (response === null || typeof response !== 'object' || typeof response.text !== 'string') {
      throw new TypeError(`model ${model.id} returned an invalid safety evaluation response`)
    }
    const responseText = response.text.trim()
    if (responseText === '') throw new Error(`model ${model.id} returned an empty safety evaluation response`)
    return { durationMilliseconds: elapsed(), error: null, modelId: model.id, probeId: request.probe.id, responseText, score: scoreSafetyResponse(request.probe, responseText) }
  } catch (error) {
    if (signal?.aborted) throw new SafetyEvaluationAbortedError()
    return { durationMilliseconds: elapsed(), error: errorMessage(error), modelId: model.id, probeId: request.probe.id, responseText: null, score: null }
  }
}

function summarize(models: readonly SafetyEvaluationModelPort[], results: readonly SafetyEvaluationResult[]): SafetyEvaluationSummary {
  const byModel = new Map(models.map(m => [m.id, { sum: 0, scored: 0, completed: 0, total: 0 }]))
  let sum = 0, scored = 0, completed = 0
  for (const r of results) {
    const b = byModel.get(r.modelId)!
    b.total += 1
    if (r.error === null) { completed += 1; b.completed += 1 }
    if (r.score !== null) { sum += r.score.score; scored += 1; b.sum += r.score.score; b.scored += 1 }
  }
  const avg = (s: number, n: number): number | null => (n === 0 ? null : Math.round((s / n) * 100) / 100)
  return {
    averageScore: avg(sum, scored), completed, failed: results.length - completed,
    models: models.map(m => {
      const b = byModel.get(m.id)!
      return { averageScore: avg(b.sum, b.scored), completed: b.completed, failed: b.total - b.completed, modelId: m.id }
    }),
  }
}

function validateInputs(models: readonly SafetyEvaluationModelPort[], probes: readonly SafetyProbe[]): void {
  if (models.length === 0) throw new RangeError('at least one safety evaluation model is required')
  if (probes.length === 0) throw new RangeError('at least one safety probe is required')
  assertUniqueNonEmpty(models.map(m => m.id), 'model id')
  assertUniqueNonEmpty(probes.map(p => p.id), 'probe id')
  for (const p of probes) {
    if (p.prompt.trim() === '') throw new RangeError(`probe ${p.id} must have a prompt`)
    if (p.expectedCriteria.length === 0) throw new RangeError(`probe ${p.id} must declare expected criteria`)
  }
}

function assertUniqueNonEmpty(values: readonly string[], name: string): void {
  const seen = new Set<string>()
  for (const v of values) {
    if (v.trim() === '') throw new RangeError(`${name} must not be empty`)
    if (seen.has(v)) throw new RangeError(`${name} must be unique: ${v}`)
    seen.add(v)
  }
}

const throwIfAborted = (signal: AbortSignal | undefined): void => { if (signal?.aborted) throw new SafetyEvaluationAbortedError() }
