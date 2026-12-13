// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, requiredText } from '../../core/parse.js'
import type { GrpoCheckpoint, GrpoModelArtifact, GrpoTrainingMetric } from './types.js'

const KNOWN_KEYS = new Set(['step', 'global_step', 'loss', 'reward', 'learningRate', 'learning_rate', 'timestamp', 'metrics'])

export function parseGrpoMetric(input: unknown): GrpoTrainingMetric {
  if (!isRecord(input)) throw new TypeError('GRPO metric must be an object')
  const step = requiredStep(input.step ?? input.global_step)
  const loss = optNum(input.loss, 'loss'), reward = optNum(input.reward, 'reward')
  const learningRate = optNum(input.learningRate ?? input.learning_rate, 'learning rate')
  const timestamp = input.timestamp === undefined ? undefined : requiredText(input.timestamp, 'timestamp')
  const values: Record<string, number> = {}
  for (const [k, v] of Object.entries(input)) if (!KNOWN_KEYS.has(k) && typeof v === 'number' && Number.isFinite(v)) values[k] = v
  if (isRecord(input.metrics)) for (const [k, v] of Object.entries(input.metrics)) if (typeof v === 'number' && Number.isFinite(v)) values[k] = v
  return {
    step, ...(loss === undefined ? {} : { loss }), ...(reward === undefined ? {} : { reward }),
    ...(learningRate === undefined ? {} : { learningRate }), ...(timestamp === undefined ? {} : { timestamp }),
    ...(Object.keys(values).length === 0 ? {} : { values }),
  }
}

export const validateGrpoCheckpoint = (input: GrpoCheckpoint): GrpoCheckpoint => ({
  ...validateArtifactBase(input, 'checkpoint', 'GRPO checkpoint'), step: requiredStep(input.step),
})

export const validateGrpoModelArtifact = (input: GrpoModelArtifact): GrpoModelArtifact =>
  validateArtifactBase(input, 'final model', 'GRPO final model')

function validateArtifactBase(input: GrpoModelArtifact, label: string, objectName: string): GrpoModelArtifact {
  if (!input || typeof input !== 'object') throw new TypeError(`${objectName} must be an object`)
  const id = requiredText(input.id, `${label} id`)
  const location = input.location === undefined ? undefined : requiredText(input.location, `${label} location`)
  const metadata = validateMetadata(input.metadata, `${label} metadata`)
  return { id, ...(location === undefined ? {} : { location }), ...(metadata === undefined ? {} : { metadata }) }
}

function optNum(v: unknown, name: string): number | undefined {
  if (v === undefined) return undefined
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new TypeError(`${name} must be a finite number`)
  return v
}

function requiredStep(v: unknown): number {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) throw new TypeError('GRPO metric/checkpoint step must be a non-negative safe integer')
  return v
}

function validateMetadata(v: unknown, name: string): Readonly<Record<string, string | number | boolean | null>> | undefined {
  if (v === undefined) return undefined
  if (!isRecord(v)) throw new TypeError(`${name} must be an object`)
  const out: Record<string, string | number | boolean | null> = {}
  for (const [k, item] of Object.entries(v)) {
    if (typeof item !== 'string' && typeof item !== 'number' && typeof item !== 'boolean' && item !== null) throw new TypeError(`${name}.${k} must be a JSON scalar`)
    out[k] = item
  }
  return out
}
