// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type GrpoMaybePromise<T> = T | Promise<T>
export type GrpoChatRole = 'system' | 'user'
export interface GrpoChatMessage { readonly content: string; readonly role: GrpoChatRole }
export interface Gsm8kSourceExample { readonly answer: string; readonly question: string }
export interface GrpoDatasetExample { readonly answer: string | null; readonly prompt: readonly GrpoChatMessage[] }
export interface GrpoCompletionMessage { readonly content: string }
export type GrpoCompletion = string | GrpoCompletionMessage | readonly GrpoCompletionMessage[]
export interface GrpoRewardInput {
  readonly answers?: readonly (string | null | undefined)[]; readonly completions: readonly GrpoCompletion[]
  readonly prompts?: readonly (readonly GrpoChatMessage[])[]
}
export interface GrpoRewardProgram { readonly description: string; readonly evaluate: (input: GrpoRewardInput) => readonly number[]; readonly id: string }
export interface GrpoLoraConfig {
  readonly alpha: number; readonly dropout: number; readonly rank: number
  readonly targetModules: readonly string[]; readonly taskType: 'CAUSAL_LM'
}
export interface GrpoHostAcceleratorRequirements {
  readonly attentionImplementation: string; readonly devicePlacement: 'host-owned'; readonly modelLoading: 'host-owned'
  readonly optimizerExecution: 'host-owned'; readonly precision: 'bf16' | 'fp16' | 'fp32'
}
export interface GrpoTrainingConfig {
  readonly accelerator: GrpoHostAcceleratorRequirements; readonly adamBeta1: number; readonly adamBeta2: number
  readonly gradientAccumulationSteps: number; readonly learningRate: number; readonly loggingSteps: number
  readonly maxCompletionLength: number; readonly maxGradNorm: number; readonly maxPromptLength: number
  readonly modelName: string; readonly numGenerations: number; readonly numTrainEpochs: number
  readonly outputDirectory: string; readonly perDeviceTrainBatchSize: number; readonly reportTo: 'none' | 'wandb'
  readonly runName: string; readonly saveSteps: number; readonly scheduler: 'cosine' | 'linear' | 'constant'
  readonly warmupRatio: number; readonly weightDecay: number
}
export interface GrpoTrainingRequest {
  readonly config: GrpoTrainingConfig; readonly dataset: readonly GrpoDatasetExample[]
  readonly lora: GrpoLoraConfig; readonly rewardPrograms: readonly GrpoRewardProgram[]
}
export interface GrpoTrainingMetric {
  readonly learningRate?: number; readonly loss?: number; readonly reward?: number
  readonly step: number; readonly timestamp?: string; readonly values?: Readonly<Record<string, number>>
}
type GrpoScalarMeta = Readonly<Record<string, string | number | boolean | null>>
export interface GrpoCheckpoint { readonly id: string; readonly location?: string; readonly metadata?: GrpoScalarMeta; readonly step: number }
export interface GrpoModelArtifact { readonly id: string; readonly location?: string; readonly metadata?: GrpoScalarMeta }
export interface GrpoHostRunResult { readonly finalModel: GrpoModelArtifact; readonly summary?: Readonly<Record<string, number>> }
export interface GrpoHostRunEvents { onCheckpoint(checkpoint: GrpoCheckpoint): GrpoMaybePromise<void>; onMetric(metric: unknown): GrpoMaybePromise<void> }
export interface GrpoHostRunHandle { readonly id: string; cancel?(): GrpoMaybePromise<void>; wait(events: GrpoHostRunEvents, signal?: AbortSignal): GrpoMaybePromise<GrpoHostRunResult> }
export interface GrpoHostAcceleratorProviderPort { start(request: GrpoTrainingRequest, signal?: AbortSignal): GrpoMaybePromise<GrpoHostRunHandle> }
export interface GrpoTrainingRunRecord {
  readonly completedAt?: string; readonly error?: string; readonly request: GrpoTrainingRequest
  readonly runId: string; readonly startedAt: string; readonly status: 'failed' | 'running' | 'succeeded'
}
export interface GrpoTrainingStoragePort {
  writeCheckpoint(runId: string, checkpoint: GrpoCheckpoint): GrpoMaybePromise<void>
  writeFinalModel(runId: string, model: GrpoModelArtifact): GrpoMaybePromise<void>
  writeMetric(runId: string, metric: GrpoTrainingMetric): GrpoMaybePromise<void>
  writeRun(record: GrpoTrainingRunRecord): GrpoMaybePromise<void>
}
export type GrpoTrainingReportEvent =
  | { readonly kind: 'started'; readonly runId: string; readonly startedAt: string }
  | { readonly kind: 'metric'; readonly metric: GrpoTrainingMetric; readonly runId: string }
  | { readonly checkpoint: GrpoCheckpoint; readonly kind: 'checkpoint'; readonly runId: string }
  | { readonly completedAt: string; readonly kind: 'succeeded'; readonly runId: string; readonly summary?: Readonly<Record<string, number>> }
  | { readonly completedAt: string; readonly error: string; readonly kind: 'failed'; readonly runId: string }
export interface GrpoTrainingReporterPort { report(event: GrpoTrainingReportEvent): GrpoMaybePromise<void> }
export interface GrpoTrainingDependencies { readonly accelerator: GrpoHostAcceleratorProviderPort; readonly reporter?: GrpoTrainingReporterPort; readonly storage: GrpoTrainingStoragePort }
export interface GrpoTrainingExecution {
  readonly completedAt: string; readonly finalModel: GrpoModelArtifact; readonly runId: string
  readonly startedAt: string; readonly summary?: Readonly<Record<string, number>>
}
export interface Gsm8kDatasetPort { loadGsm8k(input: { readonly config: 'main'; readonly split: string }): GrpoMaybePromise<readonly Gsm8kSourceExample[]> }
