// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, requiredText } from '../core/parse.js'

export type SkillFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
export type SkillJsonObject = Readonly<Record<string, unknown>>

export class SkillHttpError extends Error {
  readonly url: string
  constructor(message: string, url: string, options: { readonly cause?: unknown } = {}) {
    super(message, options)
    this.name = 'SkillHttpError'
    this.url = url
  }
}

export const requireSkillText = (value: string, name: string): string => requiredText(value, name)

export function skillJsonObject(value: unknown, context: string): SkillJsonObject {
  if (!isRecord(value)) throw new TypeError(`${context} must be a JSON object`)
  return value
}

export function skillJsonArray(value: unknown, context: string): readonly unknown[] {
  if (!Array.isArray(value)) throw new TypeError(`${context} must be a JSON array`)
  return value
}

export async function skillFetchText(fetchImplementation: SkillFetch, input: RequestInfo | URL, init?: RequestInit): Promise<string> {
  const url = typeof input === 'string' ? input : input.toString()
  let response: Response
  try { response = await fetchImplementation(input, init) }
  catch (error) { throw new SkillHttpError(`request failed: ${url}`, url, { cause: error }) }
  if (!response.ok) {
    const body = await response.text().catch(() => '')
    throw new SkillHttpError(`request failed (${response.status}${response.statusText ? ` ${response.statusText}` : ''}): ${body.slice(0, 4_096)}`, url)
  }
  return response.text()
}

export async function skillFetchJson(fetchImplementation: SkillFetch, input: RequestInfo | URL, init?: RequestInit): Promise<unknown> {
  const url = typeof input === 'string' ? input : input.toString()
  const text = await skillFetchText(fetchImplementation, input, init)
  try { return JSON.parse(text) as unknown }
  catch (error) { throw new SkillHttpError(`response was not valid JSON: ${url}`, url, { cause: error }) }
}
