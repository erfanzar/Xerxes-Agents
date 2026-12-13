// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, requiredText } from '../../core/parse.js'
import { mapGsm8kExamples } from './dataset.js'
import { parseGrpoMetric, validateGrpoCheckpoint, validateGrpoModelArtifact } from './metrics.js'
import { BASIC_GRPO_REWARD_PROGRAMS } from './rewards.js'
import type {
  GrpoDatasetExample, GrpoLoraConfig, GrpoTrainingConfig, GrpoTrainingDependencies,
  GrpoTrainingExecution, GrpoTrainingReportEvent, GrpoTrainingRequest, Gsm8kSourceExample,
} from './types.js'

export const BASIC_GRPO_MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
export const BASIC_GRPO_OUTPUT_DIRECTORY = 'outputs/grpo-model'

export const defaultBasicGrpoTrainingConfig = (): GrpoTrainingConfig => ({
  modelName: BASIC_GRPO_MODEL, outputDirectory: BASIC_GRPO_OUTPUT_DIRECTORY, runName: 'grpo-training',
  learningRate: 5e-6, adamBeta1: 0.9, adamBeta2: 0.99, weightDecay: 0.1, warmupRatio: 0.1, scheduler: 'cosine',
  perDeviceTrainBatchSize: 1, gradientAccumulationSteps: 4, numGenerations: 8, maxPromptLength: 256,
  maxCompletionLength: 512, numTrainEpochs: 1, maxGradNorm: 0.1, loggingSteps: 1, saveSteps: 100, reportTo: 'wandb',
  accelerator: { precision: 'bf16', attentionImplementation: 'flash_attention_2', devicePlacement: 'host-owned', modelLoading: 'host-owned', optimizerExecution: 'host-owned' },
})

export const defaultBasicGrpoLoraConfig = (): GrpoLoraConfig => ({
  rank: 16, alpha: 32, targetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], taskType: 'CAUSAL_LM', dropout: 0.05,
})

export interface BasicGrpoTrainingOptions {
  readonly config?: Partial<Omit<GrpoTrainingConfig, 'accelerator'>> & { readonly accelerator?: Partial<GrpoTrainingConfig['accelerator']> }
  readonly lora?: Partial<GrpoLoraConfig>
}

export class GrpoTrainingRunError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'GrpoTrainingRunError' }
}

export function createBasicGrpoTrainingRequest(dataset: readonly GrpoDatasetExample[], options: BasicGrpoTrainingOptions = {}): GrpoTrainingRequest {
  if (!Array.isArray(dataset)) throw new TypeError('dataset must be an array')
  const base = defaultBasicGrpoTrainingConfig()
  const config: GrpoTrainingConfig = { ...base, ...options.config, accelerator: { ...base.accelerator, ...options.config?.accelerator } }
  const lora: GrpoLoraConfig = { ...defaultBasicGrpoLoraConfig(), ...options.lora }
  validateRequest(config, lora, dataset)
  return {
    config,
    dataset: dataset.map((e: GrpoDatasetExample) => ({ answer: e.answer, prompt: e.prompt.map(m => ({ role: m.role, content: m.content })) })),
    lora: { ...lora, targetModules: [...lora.targetModules] },
    rewardPrograms: BASIC_GRPO_REWARD_PROGRAMS,
  }
}

export const createBasicGrpoTrainingRequestFromGsm8k = (examples: readonly Gsm8kSourceExample[], options: BasicGrpoTrainingOptions = {}): GrpoTrainingRequest =>
  createBasicGrpoTrainingRequest(mapGsm8kExamples(examples), options)

export async function runBasicGrpoTraining(
  request: GrpoTrainingRequest,
  dependencies: GrpoTrainingDependencies,
  options: { readonly clock?: () => Date; readonly signal?: AbortSignal } = {},
): Promise<GrpoTrainingExecution> {
  validateRequest(request.config, request.lora, request.dataset)
  if (!dependencies?.accelerator || !dependencies.storage) throw new TypeError('runBasicGrpoTraining requires explicit accelerator and storage ports')
  const clock = options.clock ?? (() => new Date())
  const emit = async (event: GrpoTrainingReportEvent) => { if (dependencies.reporter !== undefined) await dependencies.reporter.report(event) }
  const handle = await dependencies.accelerator.start(request, options.signal)
  const runId = requiredText(handle?.id, 'host run id'), startedAt = clock().toISOString()
  await dependencies.storage.writeRun({ runId, request, startedAt, status: 'running' })
  await emit({ kind: 'started', runId, startedAt })
  try {
    const result = await handle.wait({
      onMetric: async raw => { const metric = parseGrpoMetric(raw); await dependencies.storage.writeMetric(handle.id, metric); await emit({ kind: 'metric', runId: handle.id, metric }) },
      onCheckpoint: async raw => { const checkpoint = validateGrpoCheckpoint(raw); await dependencies.storage.writeCheckpoint(handle.id, checkpoint); await emit({ kind: 'checkpoint', runId: handle.id, checkpoint }) },
    }, options.signal)
    const finalModel = validateGrpoModelArtifact(result.finalModel), completedAt = clock().toISOString()
    await dependencies.storage.writeFinalModel(runId, finalModel)
    await dependencies.storage.writeRun({ runId, request, startedAt, completedAt, status: 'succeeded' })
    const summary = result.summary === undefined ? {} : { summary: result.summary }
    await emit({ kind: 'succeeded', runId, completedAt, ...summary })
    return { runId, startedAt, completedAt, finalModel, ...summary }
  } catch (error) {
    const completedAt = clock().toISOString(), message = errorMessage(error)
    await dependencies.storage.writeRun({ runId, request, startedAt, completedAt, status: 'failed', error: message })
    await emit({ kind: 'failed', runId, completedAt, error: message })
    throw new GrpoTrainingRunError(`host GRPO run ${runId} failed: ${message}`, { cause: error })
  }
}

export const describeBasicGrpoTrainingRequest = (request: GrpoTrainingRequest): Readonly<Record<string, unknown>> => ({
  kind: 'xerxes.grpo-training-request.v1', datasetExamples: request.dataset.length, config: request.config, lora: request.lora,
  rewards: request.rewardPrograms.map(p => ({ id: p.id, description: p.description })),
  hostBoundary: {
    accelerator: 'A caller-owned Bun/TypeScript provider must load the model and execute optimization.',
    storage: 'A caller-owned storage port must persist checkpoint and final-model references.',
  },
})

function validateRequest(c: GrpoTrainingConfig, l: GrpoLoraConfig, dataset: readonly GrpoDatasetExample[]): void {
  for (const k of ['modelName', 'outputDirectory', 'runName'] as const) requiredText(c[k], k)
  for (const k of ['learningRate', 'numTrainEpochs'] as const) checkFinite(c[k], k, 1)
  for (const k of ['weightDecay', 'maxGradNorm'] as const) checkFinite(c[k], k, 0)
  for (const k of ['adamBeta1', 'adamBeta2', 'warmupRatio'] as const) checkFinite(c[k], k, 2)
  for (const k of ['perDeviceTrainBatchSize', 'gradientAccumulationSteps', 'numGenerations', 'maxPromptLength', 'maxCompletionLength', 'loggingSteps', 'saveSteps'] as const) checkPosInt(c[k], k)
  if (c.reportTo !== 'none' && c.reportTo !== 'wandb') throw new TypeError('reportTo must be "none" or "wandb"')
  if (c.scheduler !== 'cosine' && c.scheduler !== 'linear' && c.scheduler !== 'constant') throw new TypeError('scheduler must be "cosine", "linear", or "constant"')
  const a = c.accelerator
  if (a.devicePlacement !== 'host-owned' || a.modelLoading !== 'host-owned' || a.optimizerExecution !== 'host-owned') {
    throw new TypeError('accelerator model loading, device placement, and optimizer execution must remain host-owned')
  }
  if (a.precision !== 'bf16' && a.precision !== 'fp16' && a.precision !== 'fp32') throw new TypeError('accelerator precision must be bf16, fp16, or fp32')
  requiredText(a.attentionImplementation, 'accelerator attentionImplementation')
  checkPosInt(l.rank, 'lora rank'); checkFinite(l.alpha, 'lora alpha', 1); checkFinite(l.dropout, 'lora dropout', 2)
  if (l.taskType !== 'CAUSAL_LM') throw new TypeError('lora taskType must be CAUSAL_LM')
  if (!Array.isArray(l.targetModules) || l.targetModules.length === 0) throw new TypeError('lora targetModules must contain at least one module')
  for (const t of l.targetModules) requiredText(t, 'lora target module')
  for (let i = 0; i < dataset.length; i += 1) {
    const ex = dataset[i]
    if (!ex || typeof ex !== 'object') throw new TypeError(`dataset example ${i} must be an object`)
    if (ex.answer !== null && typeof ex.answer !== 'string') throw new TypeError(`dataset example ${i} answer must be text or null`)
    if (!Array.isArray(ex.prompt) || ex.prompt.length === 0) throw new TypeError(`dataset example ${i} prompt must contain messages`)
    for (const m of ex.prompt) {
      if (m.role !== 'system' && m.role !== 'user') throw new TypeError(`dataset example ${i} has an unsupported role`)
      requiredText(m.content, `dataset example ${i} message content`)
    }
  }
}

function checkFinite(v: unknown, name: string, mode: 0 | 1 | 2): void {
  const ok = typeof v === 'number' && Number.isFinite(v) && (mode === 1 ? v > 0 : mode === 0 ? v >= 0 : v >= 0 && v <= 1)
  if (!ok) throw new TypeError(`${name} must be ${mode === 1 ? 'a positive finite number' : mode === 0 ? 'a non-negative finite number' : 'a number from 0 through 1'}`)
}

function checkPosInt(v: unknown, name: string): void {
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 1) throw new TypeError(`${name} must be a positive safe integer`)
}
