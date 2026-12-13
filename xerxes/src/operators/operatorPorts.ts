// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { JsonObject, JsonValue } from '../types/toolCalls.js'
import type { ImageInspectionResult } from './types.js'

export const SAFE_PARALLEL_TOOL_NAMES: ReadonlySet<string> = new Set([
  'APIClient', 'CSVProcessor', 'Calculator', 'DateTimeProcessor', 'DuckDuckGoSearch', 'GlobTool', 'GrepTool',
  'JSONProcessor', 'ListDir', 'MathematicalFunctions', 'RSSReader', 'ReadFile', 'StatisticalAnalyzer',
  'SystemInfo', 'TextProcessor', 'URLAnalyzer', 'UnitConverter', 'agent_memory_list', 'agent_memory_read',
  'agent_memory_search', 'agent_memory_status', 'get_memory_statistics', 'search_memory', 'session_search',
  'skill_view', 'skills_list',
])

export interface OperatorPatchRequest { readonly check: boolean; readonly patch: string; readonly workdir?: string }
export interface OperatorPatchResult { readonly applied: boolean; readonly checked: boolean; readonly stdout?: string; readonly workdir?: string }
export interface OperatorPatchApplier { applyPatch(request: OperatorPatchRequest, signal?: AbortSignal): Promise<OperatorPatchResult> }
export interface ParallelReadonlyCall { readonly input: JsonObject; readonly name: string }
export interface ParallelReadonlyToolPort { readonly toolNames: ReadonlySet<string>; execute(call: ParallelReadonlyCall, signal?: AbortSignal): Promise<JsonValue> }
export interface OperatorImageInspection extends ImageInspectionResult { readonly imageDataUrl?: string }
export interface OperatorImageInspector { inspectImage(request: { readonly detail: ImageInspectionResult['detail']; readonly path: string }, signal?: AbortSignal): Promise<OperatorImageInspection> }
export type OperatorWebSearchKind = 'image' | 'text'
export type OperatorWebSearchRecency = 'day' | undefined
export interface OperatorWebSearchRequest { readonly domains: readonly string[]; readonly kind: OperatorWebSearchKind; readonly maxResults: number; readonly query: string; readonly recency: OperatorWebSearchRecency }
export interface OperatorWebSearchResponse { readonly engine?: string; readonly results: readonly JsonObject[] }
export interface OperatorWeatherRequest { readonly location: string }
export interface OperatorFinanceRequest { readonly kind: string; readonly market?: string; readonly ticker: string }
export interface OperatorSportsRequest { readonly dateFrom?: string; readonly dateTo?: string; readonly fn: 'schedule' | 'standings'; readonly league: string; readonly numGames?: number; readonly opponent?: string; readonly team?: string }
export interface OperatorWebPort {
  finance(request: OperatorFinanceRequest, signal?: AbortSignal): Promise<JsonObject>
  search(request: OperatorWebSearchRequest, signal?: AbortSignal): Promise<OperatorWebSearchResponse>
  sports(request: OperatorSportsRequest, signal?: AbortSignal): Promise<JsonObject>
  weather(request: OperatorWeatherRequest, signal?: AbortSignal): Promise<JsonObject>
}
export interface OperatorClock { now(): Date }
export interface ParallelToolCallResult { readonly error?: string; readonly index: number; readonly name?: string; readonly ok: boolean; readonly result?: JsonValue }

export function validateUnifiedPatch(patch: string): string {
  const norm = patch.trim()
  if (!norm) throw new ValidationError('patch', 'must be non-empty', patch)
  if (!(((norm.includes('--- ') && norm.includes('+++ ')) || norm.includes('diff --git ')) && /^@@ /m.test(norm))) {
    throw new ValidationError('patch', 'must be a unified diff with ---/+++ headers and @@ hunks', patch)
  }
  return patch
}

export async function runParallelReadonlyCalls(
  calls: readonly JsonValue[], maxWorkers: number, port: ParallelReadonlyToolPort | undefined, signal?: AbortSignal,
): Promise<{ readonly maxWorkers: number; readonly results: readonly ParallelToolCallResult[] }> {
  if (!Number.isInteger(maxWorkers)) throw new ValidationError('max_workers', 'must be an integer', maxWorkers)
  const workers = Math.max(1, Math.min(maxWorkers, 16))
  if (!port) throw new ConfigurationError('operator.parallelReadonlyToolPort', 'must be injected before parallel_tools can dispatch calls')
  const results = new Array<ParallelToolCallResult>(calls.length)
  let cursor = 0
  const worker = async (): Promise<void> => {
    while (cursor < calls.length) { const i = cursor++; results[i] = await runReadonlyCall(i, calls[i], port, signal) }
  }
  await Promise.all(Array.from({ length: Math.min(workers, calls.length) }, worker))
  return Object.freeze({ maxWorkers: workers, results: Object.freeze(results) })
}

export function offsetTime(utcOffset: string, clock: OperatorClock): Record<string, string> {
  const m = /^([+-])(0\d|1[0-4]):([0-5]\d)$/.exec(utcOffset)
  const hours = m ? Number(m[2]) : -1, mins = m ? Number(m[3]) : -1
  if (!m || (hours === 14 && mins !== 0)) throw new ValidationError('utc_offset', 'must use a UTC offset from -14:00 through +14:00', utcOffset)
  const iso = new Date(clock.now().getTime() + (m[1] === '+' ? 1 : -1) * (hours * 60 + mins) * 60_000).toISOString().replace(/\.\d{3}Z$/, '+00:00')
  return Object.freeze({ utc_offset: utcOffset, iso, time: iso.slice(11, 19), date: iso.slice(0, 10) })
}

function requirePort<T>(value: T | undefined, key: string, msg: string): T {
  if (value === undefined) throw new ConfigurationError(key, msg)
  return value
}

export const requirePatchApplier = (v: OperatorPatchApplier | undefined): OperatorPatchApplier =>
  requirePort(v, 'operator.patchApplier', 'must be injected before apply_patch can modify a workspace')

export const requireImageInspector = (v: OperatorImageInspector | undefined): OperatorImageInspector =>
  requirePort(v, 'operator.imageInspector', 'must be injected before view_image can inspect a local image')

export const requireWebPort = (v: OperatorWebPort | undefined): OperatorWebPort =>
  requirePort(v, 'operator.webPort', 'must be injected before public-web operator tools can make requests')

const failCall = (index: number, name: string | undefined, error: string): ParallelToolCallResult =>
  Object.freeze({ index, ...(name === undefined ? {} : { name }), ok: false, error })

async function runReadonlyCall(index: number, value: JsonValue | undefined, port: ParallelReadonlyToolPort, signal: AbortSignal | undefined): Promise<ParallelToolCallResult> {
  if (!isRecord(value)) return failCall(index, undefined, 'call spec must be an object')
  const name = typeof value.name === 'string' ? value.name.trim() : ''
  const input = value.input ?? value.arguments ?? {}
  if (!isRecord(input)) return failCall(index, name || undefined, 'input must be an object')
  if (!name || !SAFE_PARALLEL_TOOL_NAMES.has(name) || !port.toolNames.has(name)) {
    return failCall(index, name || undefined, `parallel_tools only allows read-only safe tools; rejected ${JSON.stringify(name)}`)
  }
  try { return Object.freeze({ index, name, ok: true, result: await port.execute({ name, input: input as JsonObject }, signal) }) }
  catch (error) { return failCall(index, name, errorMessage(error)) }
}
