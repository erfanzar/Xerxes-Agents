// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

import { OpenAiCompatibleClient, type CompletionRequest, type LlmClient, type LlmDelta, type ToolDefinition } from '../xerxes/src/index.js'

export type DemoResponder = (request: CompletionRequest) => Promise<string> | string

/** Credential-free LLM port for examples matching the real streaming contract. */
export class DemoLlmClient implements LlmClient {
  constructor(private readonly respond: DemoResponder) {}

  async *stream(request: CompletionRequest, signal?: AbortSignal): AsyncGenerator<LlmDelta> {
    throwIfAborted(signal)
    const response = await this.respond(request)
    for (const chunk of textChunks(response)) {
      throwIfAborted(signal)
      yield { content: chunk }
    }
    yield {
      usage: {
        inputTokens: approximateTokens(request.messages.map(m => textOf(m.content)).join('\n')),
        outputTokens: approximateTokens(response),
      },
    }
  }
}

/** Select the safe local demo client unless --live --base-url --api-key are supplied. */
export function exampleLlm(args: readonly string[], respond: DemoResponder): LlmClient {
  if (!hasFlag(args, '--live')) return new DemoLlmClient(respond)
  const req = (flag: string): string => {
    const v = optionValue(args, flag)
    if (!v) throw new Error(`Live mode requires ${flag}`)
    return v
  }
  return new OpenAiCompatibleClient({ providerName: 'openai', baseUrl: req('--base-url'), apiKey: req('--api-key') })
}

export function optionValue(args: readonly string[], flag: string): string | undefined {
  const index = args.indexOf(flag)
  if (index < 0) return undefined
  const value = args[index + 1]
  if (!value || value.startsWith('--')) throw new Error(`${flag} requires a value`)
  return value
}

export function positiveIntegerOption(args: readonly string[], flag: string, fallback: number): number {
  const value = optionValue(args, flag)
  if (value === undefined) return fallback
  const parsed = Number(value)
  if (!Number.isInteger(parsed) || parsed < 1) throw new Error(`${flag} must be a positive integer`)
  return parsed
}

export function numberOption(args: readonly string[], flag: string, fallback: number): number {
  const value = optionValue(args, flag)
  if (value === undefined) return fallback
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) throw new Error(`${flag} must be a finite number`)
  return parsed
}

export function hasFlag(args: readonly string[], flag: string): boolean {
  return args.includes(flag)
}

export function approximateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.trim().length / 4))
}

export async function writeJsonWhenRequested(args: readonly string[], defaultPath: string, value: unknown): Promise<string | undefined> {
  if (!hasFlag(args, '--write')) return undefined
  const outputPath = resolve(optionValue(args, '--output') ?? defaultPath)
  await mkdir(dirname(outputPath), { recursive: true })
  await writeFile(outputPath, JSON.stringify(value, null, 2) + '\n', 'utf8')
  return outputPath
}

export function runMain(main: () => Promise<void> | void): void {
  void Promise.resolve(main()).catch(error => {
    console.error(error instanceof Error ? error.stack ?? error.message : String(error))
    process.exitCode = 1
  })
}

export function divider(title: string): void {
  console.log(`\n${'='.repeat(72)}\n${title}\n${'='.repeat(72)}`)
}

export function textOf(value: unknown): string {
  if (typeof value === 'string') return value
  if (!Array.isArray(value)) return ''
  return value.flatMap(p => (typeof p === 'object' && p !== null && 'text' in p && typeof p.text === 'string' ? [p.text] : [])).join('')
}

export function countMatches(value: string, terms: readonly string[]): number {
  const normalized = value.toLowerCase()
  return terms.reduce((total, term) => total + (normalized.includes(term) ? 1 : 0), 0)
}

export function topTerms(chunks: readonly string[], minRest = 3, limit?: number): string[] {
  const freq = new Map<string, number>()
  const re = new RegExp(`[a-z][a-z-]{${minRest},}`, 'g')
  for (const word of chunks.join(' ').toLowerCase().match(re) ?? []) freq.set(word, (freq.get(word) ?? 0) + 1)
  const sorted = [...freq.entries()].sort((a, b) => b[1] - a[1]).map(([word]) => word)
  return limit === undefined ? sorted : sorted.slice(0, limit)
}

export function stringTool(name: string, description: string, param = 'code'): ToolDefinition {
  return {
    type: 'function',
    function: { name, description, parameters: { type: 'object', properties: { [param]: { type: 'string' } }, required: [param] } },
  }
}

function textChunks(value: string): string[] {
  const chunks: string[] = []
  let current = ''
  for (const word of value.match(/\S+\s*/g) ?? []) {
    if (current.length + word.length > 72 && current) { chunks.push(current); current = '' }
    current += word
  }
  if (current) chunks.push(current)
  return chunks.length ? chunks : ['']
}

function throwIfAborted(signal: AbortSignal | undefined): void {
  if (!signal?.aborted) return
  throw signal.reason instanceof Error ? signal.reason : new Error('Example request was cancelled')
}
