// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type FailureKind = 'compaction' | 'rate-limit' | 'credentials' | 'provider-outage' | 'context-length' | 'cancelled' | 'unknown'

export interface FailureView {
  readonly kind: FailureKind; readonly summary: string; readonly retryIsFutile: boolean; readonly offerProviderSettings: boolean
}

export function resetTimeOf(error: string, now: number): string {
  const m = /"?resets?_at"?\s*[:=]\s*"?(\d{9,13})/i.exec(error)
  if (!m) return ''
  const raw = Number(m[1])
  if (!Number.isFinite(raw)) return ''
  const stamp = raw > 1e11 ? raw : raw * 1000
  if (stamp < now - 86_400_000 || stamp > now + 45 * 86_400_000) return ''
  try { return new Date(stamp).toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' }) }
  catch { return '' }
}

/** Which connection was turned down, and what fixes it. */
function rejectedBy(error: string): string {
  if (/certificate|self.signed/i.test(error)) return 'Xerxes could not make a secure connection to the model’s server.'
  if (/claude.?code|please run \/login/i.test(error)) return 'You are not signed in to your Claude account, or that sign-in has ended. Sign in again, use an API key, or choose another model.'
  if (/openai.?codex|chatgpt/i.test(error)) return 'You are not signed in to your ChatGPT account, or that sign-in has ended. Sign in again, use an API key, or choose another model.'
  return 'The model’s provider did not accept your key or sign-in. Check it, connect another way, or choose another model.'
}

export function failureView(error: string, now: number): FailureView {
  if (error.startsWith('Automatic context compaction failed:')) {
    return { kind: 'compaction', summary: 'Couldn’t compact the conversation. Original history preserved; this turn has stopped.', retryIsFutile: false, offerProviderSettings: false }
  }
  if (/\bcancell?ed\b|aborted by (the )?(user|operator)/i.test(error)) {
    return { kind: 'cancelled', summary: 'This turn was stopped.', retryIsFutile: false, offerProviderSettings: false }
  }
  if (/usage[ _-]?limit|rate[ _-]?limit|quota|too many requests|\b429\b|insufficient_quota/i.test(error)) {
    const at = resetTimeOf(error, now)
    return { kind: 'rate-limit', summary: `Your provider is out of capacity for now${at ? `. It resets around ${at}` : ''}. Switching model or provider starts working again immediately.`, retryIsFutile: true, offerProviderSettings: true }
  }
  if (/context[ _-]?length|maximum context|too many tokens|context window/i.test(error)) {
    return { kind: 'context-length', summary: 'This conversation is longer than the model can hold. Compact it, or switch to a model with a larger context.', retryIsFutile: true, offerProviderSettings: true }
  }
  if (/openai-codex/i.test(error) && /Incorrect API key provided:\s*sk-/i.test(error)) {
    return { kind: 'provider-outage', summary: 'OpenAI’s Codex service failed on its side: its own internal key was rejected. Your ChatGPT sign-in is fine. Retry in a little while, or switch to another model.', retryIsFutile: false, offerProviderSettings: false }
  }
  if (/authenticat|credential|api[ _-]?key|certificate|self.signed|provider.*config|\b401\b|\b403\b|unauthorized|not logged in|please run \/login/i.test(error)) {
    return { kind: 'credentials', summary: rejectedBy(error), retryIsFutile: true, offerProviderSettings: true }
  }
  return { kind: 'unknown', summary: '', retryIsFutile: false, offerProviderSettings: false }
}
