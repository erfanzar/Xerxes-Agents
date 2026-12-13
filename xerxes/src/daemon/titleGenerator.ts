// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProviderProfile } from '../bridge/profiles.js'
import type { LlmClient } from '../llms/client.js'

export const TITLE_MAX_CHARS = 60

const SOURCE_MAX = 2_000, MAX_OUTPUT_TOKENS = 512, MAX_ATTEMPTS = 3, PROVISIONAL_MAX = 48
const SCAFFOLD_PREFIXES = ['Please compact this conversation:', 'Write a reusable agent skill called', 'Generate an image matching this brief']
const CHEAP_MODELS: Record<string, readonly string[]> = {
  anthropic: ['claude-haiku-4-5-20251001', 'claude-3-5-haiku-20241022'],
  openai: ['gpt-4o-mini', 'gpt-4.1-mini'],
  gemini: ['gemini-2.0-flash-lite', 'gemini-2.0-flash', 'gemini-1.5-flash'],
}
const attempts = new Map<string, number>()
const inflight = new Set<string>()

export type TitleClientFactory = (model: string, profile: ProviderProfile | undefined) => LlmClient
export interface TitleGenerationOptions {
  readonly userText: string; readonly assistantText: string; readonly sessionModel: string
  readonly profile: ProviderProfile | undefined; readonly signal?: AbortSignal; readonly clientFactory?: TitleClientFactory
}

export function titleModelFor(sessionModel: string, profile: ProviderProfile | undefined): string {
  const provider = profile?.provider?.trim()
  return (provider ? CHEAP_MODELS[provider]?.[0] : undefined) ?? sessionModel
}

export function titlePrompt(userText: string, assistantText: string): string {
  return [
    'Write a very short title (5 words or fewer, plain text, no quotes, no trailing punctuation)',
    'for a chat that begins with this exchange. Reply with the title and nothing else.',
    '', `User: ${userText.slice(0, SOURCE_MAX)}`, `Assistant: ${assistantText.slice(0, SOURCE_MAX)}`,
  ].join('\n')
}

export function sanitizeTitle(raw: string): string | undefined {
  const line = (raw.split('\n').map(l => l.trim()).find(Boolean) ?? '').replace(/^["'`]+|["'`]+$/g, '').replace(/[.!?]+$/, '').trim()
  return !line ? undefined : line.length > TITLE_MAX_CHARS ? `${line.slice(0, TITLE_MAX_CHARS - 1)}…` : line
}

let cachedClientMod: typeof import('../llms/client.js') | undefined
let cachedProfileOptsMod: typeof import('../auth/profileSessionOptions.js') | undefined
const loadClientMod = (): typeof import('../llms/client.js') => (cachedClientMod ??= require('../llms/client.js') as typeof import('../llms/client.js'))
const loadProfileOptsMod = (): typeof import('../auth/profileSessionOptions.js') => (cachedProfileOptsMod ??= require('../auth/profileSessionOptions.js') as typeof import('../auth/profileSessionOptions.js'))

export async function generateSessionTitle(options: TitleGenerationOptions): Promise<string | undefined> {
  const model = titleModelFor(options.sessionModel, options.profile)
  if (!model.trim()) return undefined
  const { closeLlmClient, completeLlm, createLlmClient } = loadClientMod()
  const factory: TitleClientFactory = options.clientFactory ?? ((m, profile) => createLlmClient(m, {
    ...(profile?.api_key ? { api_key: profile.api_key } : {}),
    ...(profile?.base_url ? { base_url: profile.base_url } : {}),
    ...(profile?.provider ? { provider: profile.provider } : {}),
  }, loadProfileOptsMod().profileSessionOptions(profile)))

  const attempt = async (candidate: string): Promise<string | undefined> => {
    let client: LlmClient
    try { client = factory(candidate, options.profile) } catch { return undefined }
    try {
      const res = await completeLlm(client, {
        model: candidate, messages: [{ role: 'user', content: titlePrompt(options.userText, options.assistantText) }],
        maxTokens: MAX_OUTPUT_TOKENS, temperature: 0.2,
      }, options.signal)
      return sanitizeTitle(res.content)
    } catch { return undefined } finally { await closeLlmClient(client).catch(() => undefined) }
  }

  const cheap = await attempt(model)
  if (cheap) return cheap
  const fallback = options.sessionModel.trim()
  return fallback && fallback !== model ? attempt(fallback) : undefined
}

export function attemptSessionTitle(sessionId: string, run: () => Promise<string | undefined>): Promise<string | undefined> | undefined {
  const used = attempts.get(sessionId) ?? 0
  if (inflight.has(sessionId) || used >= MAX_ATTEMPTS) return undefined
  attempts.set(sessionId, used + 1)
  inflight.add(sessionId)
  return run().finally(() => { inflight.delete(sessionId) })
}

export function resetTitleAttempts(): void { attempts.clear(); inflight.clear() }

export function provisionalTitleFrom(userText: string): string | undefined {
  const head = userText.trimStart()
  if ((head.startsWith('[') && /^\[[^\]]{1,64}\]/.test(head)) || SCAFFOLD_PREFIXES.some(p => head.startsWith(p))) return undefined
  const firstLine = userText.split('\n').map(l => l.trim()).find(l => l && !l.startsWith('```'))
  const cleaned = firstLine?.replace(/^\/+/, '').replace(/^["'`]+|["'`]+$/g, '').replace(/\s+/g, ' ').trim()
  if (!cleaned) return undefined
  let capped = cleaned
  if (cleaned.length > PROVISIONAL_MAX) {
    const slice = cleaned.slice(0, PROVISIONAL_MAX)
    const space = slice.lastIndexOf(' ')
    capped = `${(space > PROVISIONAL_MAX * 0.6 ? slice.slice(0, space) : slice).trimEnd()}…`
  }
  return capped.charAt(0).toUpperCase() + capped.slice(1)
}

export function displayTitle(raw: string): string {
  const line = raw.split('\n').map(l => l.trim()).find(Boolean) ?? ''
  return !line ? '' : line.length > TITLE_MAX_CHARS ? `${line.slice(0, TITLE_MAX_CHARS - 1)}…` : line
}
