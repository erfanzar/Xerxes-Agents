// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { renderTrajectory } from '../context/trajectory.js'
import { isRecord } from '../core/parse.js'
import type { QuerySource } from '../llms/client.js'

export const DEFAULT_AUXILIARY_MODEL = 'claude-haiku-4-5'
export const DEFAULT_AUXILIARY_MAX_TOKENS = 1_000
export const DEFAULT_AUXILIARY_QUERY_SOURCE: QuerySource = 'classification'
export const MAX_RENDERED_TRANSCRIPT_CHARS = 120_000

const EMPTY_METADATA: Readonly<Record<string, unknown>> = Object.freeze({})
const SUMMARY_INSTRUCTION =
  'You are a context-compaction assistant. Summarize the following conversation concisely, '
  + 'preserving facts the model will need later. Capture decisions, user preferences, error states, '
  + 'and partial work. Do NOT continue the conversation. Output plain prose.'
const TITLE_INSTRUCTION = 'Generate a short, descriptive title (max 8 words) for this conversation. Output only the title.'

export interface AuxiliaryMessage { readonly content?: unknown; readonly role?: string; readonly [field: string]: unknown }
export interface AuxiliaryRequest {
  readonly maxTokens?: number; readonly messages: readonly AuxiliaryMessage[]; readonly metadata?: Readonly<Record<string, unknown>>
  readonly purpose: string; readonly querySource?: QuerySource; readonly temperature?: number
}
export interface AuxiliaryBackendRequest {
  readonly maxTokens: number; readonly messages: readonly AuxiliaryMessage[]; readonly metadata: Readonly<Record<string, unknown>>
  readonly model: string; readonly purpose: string; readonly querySource: QuerySource; readonly temperature: number
}
export interface AuxiliaryBackendResponse { readonly requestTokens?: number; readonly responseTokens?: number; readonly text: string }
export type AuxiliaryBackendOutput = AuxiliaryBackendResponse | string
export type AuxiliaryBackend = (request: AuxiliaryBackendRequest) => AuxiliaryBackendOutput | Promise<AuxiliaryBackendOutput>
export interface AuxiliaryResponse {
  readonly durationMs: number; readonly model: string; readonly purpose: string; readonly querySource: QuerySource
  readonly requestTokens: number; readonly responseTokens: number; readonly text: string
}
export interface AuxiliaryClientOptions {
  readonly backend: AuxiliaryBackend; readonly defaultMaxTokens?: number; readonly defaultQuerySource?: QuerySource
  readonly model?: string; readonly monotonicNow?: () => number
}
export interface AuxiliarySummarizeOptions {
  readonly budgetTokens?: number; readonly metadata?: Readonly<Record<string, unknown>>
  readonly querySource?: QuerySource; readonly temperature?: number
}
export interface AuxiliaryExtractOptions {
  readonly instruction: string; readonly maxTokens?: number; readonly metadata?: Readonly<Record<string, unknown>>
  readonly querySource?: QuerySource; readonly temperature?: number
}

export class AuxiliaryClient {
  private readonly backend: AuxiliaryBackend
  private readonly defaultMaxTokens: number
  private readonly monotonicNow: () => number
  readonly model: string
  readonly querySource: QuerySource

  constructor(options: AuxiliaryClientOptions) {
    if (typeof options.backend !== 'function') throw new TypeError('auxiliary backend must be a function')
    this.backend = options.backend
    this.model = nonEmptyStr(options.model ?? DEFAULT_AUXILIARY_MODEL, 'auxiliary model')
    this.defaultMaxTokens = posInt(options.defaultMaxTokens ?? DEFAULT_AUXILIARY_MAX_TOKENS, 'defaultMaxTokens')
    this.querySource = auxSource(options.defaultQuerySource ?? DEFAULT_AUXILIARY_QUERY_SOURCE)
    this.monotonicNow = options.monotonicNow ?? (() => performance.now())
  }

  async call(request: AuxiliaryRequest): Promise<AuxiliaryResponse> {
    const req = normalizeRequest(request, this.model, this.defaultMaxTokens, this.querySource)
    const started = this.monotonicNow()
    const out = await this.backend(req)
    const durationMs = Math.max(0, this.monotonicNow() - started)
    const res = normalizeOutput(out)
    return Object.freeze({
      text: res.text, purpose: req.purpose, querySource: req.querySource, model: this.model,
      durationMs, requestTokens: res.requestTokens, responseTokens: res.responseTokens,
    })
  }

  async summarize(messages: readonly AuxiliaryMessage[], options: AuxiliarySummarizeOptions = {}): Promise<string> {
    return (await this.call({
      purpose: 'summarize', querySource: options.querySource ?? 'compaction',
      messages: [{ role: 'system', content: SUMMARY_INSTRUCTION }, { role: 'user', content: renderMessages(messages) }],
      ...(options.budgetTokens === undefined ? {} : { maxTokens: options.budgetTokens }),
      ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
      ...(options.metadata === undefined ? {} : { metadata: options.metadata }),
    })).text
  }

  async title(firstTurns: readonly AuxiliaryMessage[]): Promise<string> {
    const { text } = await this.call({
      purpose: 'title', querySource: 'session_title', maxTokens: 64,
      messages: [{ role: 'system', content: TITLE_INSTRUCTION }, { role: 'user', content: renderMessages(firstTurns) }],
    })
    return text.trim().replace(/^["'`]+/, '').replace(/["'`]+$/, '').trim()
  }

  async extract(text: string, options: AuxiliaryExtractOptions): Promise<string> {
    const instruction = nonEmptyStr(options.instruction, 'extraction instruction')
    if (typeof text !== 'string') throw new TypeError('extraction text must be a string')
    return (await this.call({
      purpose: 'extract', querySource: options.querySource ?? 'memory_extraction',
      messages: [{ role: 'system', content: instruction }, { role: 'user', content: text }],
      ...(options.maxTokens === undefined ? {} : { maxTokens: options.maxTokens }),
      ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
      ...(options.metadata === undefined ? {} : { metadata: options.metadata }),
    })).text
  }
}

function normalizeRequest(req: AuxiliaryRequest, model: string, defaultMax: number, defaultSource: QuerySource): AuxiliaryBackendRequest {
  if (!isRecord(req)) throw new TypeError('auxiliary request must be an object')
  if (!Array.isArray(req.messages)) throw new TypeError('auxiliary request messages must be an array')
  const metadata = req.metadata === undefined ? EMPTY_METADATA
    : isRecord(req.metadata) ? Object.freeze({ ...req.metadata })
      : (() => { throw new TypeError('auxiliary request metadata must be an object') })()
  return Object.freeze({
    purpose: nonEmptyStr(req.purpose, 'auxiliary request purpose'),
    querySource: auxSource(req.querySource ?? defaultSource),
    messages: Object.freeze(req.messages.map((m, i) => {
      checkMessage(m, i, 'auxiliary request message')
      return Object.freeze({ ...m })
    })),
    maxTokens: req.maxTokens === undefined ? defaultMax : posInt(req.maxTokens, 'auxiliary request maxTokens'),
    temperature: req.temperature === undefined ? 0 : nonNegFinite(req.temperature, 'auxiliary request temperature'),
    metadata, model,
  })
}

function auxSource(value: QuerySource): QuerySource {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError('auxiliary query source must be a non-empty string')
  if (value === 'main') throw new RangeError("auxiliary query source must not be 'main'; auxiliary calls are housekeeping")
  return value
}

function normalizeOutput(output: AuxiliaryBackendOutput): { readonly requestTokens: number; readonly responseTokens: number; readonly text: string } {
  if (typeof output === 'string') return { text: output, requestTokens: 0, responseTokens: 0 }
  if (!isRecord(output) || typeof output.text !== 'string') throw new TypeError('auxiliary backend must return a string or an object with string text')
  return {
    text: output.text,
    requestTokens: optNonNegInt(output.requestTokens, 'auxiliary backend requestTokens'),
    responseTokens: optNonNegInt(output.responseTokens, 'auxiliary backend responseTokens'),
  }
}

function checkMessage(m: unknown, i: number, prefix: string): void {
  if (!isRecord(m)) throw new TypeError(`${prefix} ${i} must be an object`)
  if (m.role !== undefined && typeof m.role !== 'string') throw new TypeError(`${prefix} ${i} role must be a string`)
}

function renderMessages(messages: readonly AuxiliaryMessage[]): string {
  if (!Array.isArray(messages)) throw new TypeError('auxiliary messages must be an array')
  messages.forEach((m, i) => checkMessage(m, i, 'auxiliary message'))
  return renderTrajectory(messages, { maxChars: MAX_RENDERED_TRANSCRIPT_CHARS })
}

const nonEmptyStr = (v: string, label: string): string => { if (typeof v !== 'string' || !v.trim()) throw new TypeError(`${label} must be a non-empty string`); return v.trim() }
const posInt = (v: number, label: string): number => { if (!Number.isSafeInteger(v) || v <= 0) throw new RangeError(`${label} must be a positive safe integer`); return v }
const optNonNegInt = (v: unknown, label: string): number => {
  if (v === undefined) return 0
  if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) throw new RangeError(`${label} must be a non-negative safe integer`)
  return v
}
const nonNegFinite = (v: number, label: string): number => { if (!Number.isFinite(v) || v < 0) throw new RangeError(`${label} must be a finite non-negative number`); return v }
