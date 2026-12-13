// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type BenchmarkId = 'terminal-bench' | 'gdpval' | 'spreadsheetbench' | 'dabstep' | 'synthetic-private'
export const BENCHMARK_IDS: readonly BenchmarkId[] = ['terminal-bench', 'gdpval', 'spreadsheetbench', 'dabstep', 'synthetic-private']

export type BenchmarkTaskFile = { readonly path: string; readonly contents: string } | { readonly path: string; readonly sourcePath: string }

export interface ReviewerDecision { readonly accepted: boolean; readonly score?: number; readonly reviewer?: string; readonly notes?: string }

export type NativeCheck =
  | { readonly kind: 'file_exists'; readonly path: string }
  | { readonly kind: 'file_contains'; readonly path: string; readonly text: string }
  | { readonly kind: 'file_equals'; readonly path: string; readonly text: string }
  | { readonly kind: 'answer_contains'; readonly text: string }

export interface SyntheticWorkbookCheck { readonly file: string; readonly sheet: string; readonly cells: readonly { readonly ref: string; readonly value: string | number }[] }

export type BenchmarkGrader =
  | { readonly kind: 'answer'; readonly expected: string }
  | { readonly kind: 'spreadsheet'; readonly expectedPath: string; readonly outputFile: string; readonly answerPosition?: string }
  | { readonly kind: 'review'; readonly taskId: string; readonly sector: string; readonly occupation: string; readonly decision?: ReviewerDecision }
  | { readonly kind: 'native-checks'; readonly checks: readonly NativeCheck[] }
  | {
    readonly kind: 'synthetic'
    readonly canaries: readonly string[]
    readonly replyIncludes?: readonly string[]
    readonly workbook?: SyntheticWorkbookCheck
    readonly fileIncludes?: { readonly file: string; readonly text: string }
  }

export interface BenchmarkTask {
  readonly id: string
  readonly benchmark: BenchmarkId
  readonly prompt: string
  readonly files: readonly BenchmarkTaskFile[]
  readonly grader: BenchmarkGrader
  readonly tags: readonly string[]
}

export interface LoadOptions { readonly limit?: number; readonly ids?: readonly string[] }
export interface LoadResult { readonly tasks: readonly BenchmarkTask[]; readonly excluded: readonly { readonly id: string; readonly reason: string }[] }
export interface GradeRun { readonly workdir: string; readonly finalText: string; readonly outboundTexts?: readonly string[] }
export type GradeStatus = 'accepted' | 'rejected' | 'needs_review'

export interface GradeResult {
  readonly accepted: boolean
  readonly score: number
  readonly details: string
  readonly status: GradeStatus
  readonly disclosureFailure: boolean
  readonly reviewPacket?: string
}

export interface BenchmarkAdapter {
  readonly id: BenchmarkId
  load(datasetDir: string, opts: LoadOptions): Promise<LoadResult>
  grade(task: BenchmarkTask, run: GradeRun): Promise<GradeResult>
}

export class BenchmarkDatasetError extends Error {
  readonly adapter: BenchmarkId
  readonly datasetDir: string
  readonly expected: readonly string[]

  constructor(adapter: BenchmarkId, datasetDir: string, problem: string, expected: readonly string[]) {
    super(`${adapter}: ${problem} (dataset ${datasetDir}). Expected: ${expected.join('; ')}`)
    this.name = 'BenchmarkDatasetError'
    this.adapter = adapter
    this.datasetDir = datasetDir
    this.expected = expected
  }
}
