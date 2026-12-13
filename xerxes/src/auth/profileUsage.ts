// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CodexSession, codexAuthHeaders, type CodexCredential } from './codexAuth.js'
import { awaitWithAbort } from './oauthFlows.js'
import { fetchCodexUsage, fetchKimiUsage, fetchZaiUsage, type UsageProfile, type UsageRequestOptions } from './usage.js'

export type ProfileQuota = {
  status: 'unknown'; remaining_tokens: null; reason: string
} | {
  status: 'available'; remaining_tokens: null; source: 'provider_usage_endpoint'
  scope: 'profile_credentials' | 'shared_codex_login'; provider_profile: string; observed_at: string
  windows: { label: string; used_percent: number; resets_at: string | null; reset_after_seconds: number | null; detail: string | null }[]
}

export const unknownProfileQuota = (reason: string): ProfileQuota => ({ status: 'unknown', remaining_tokens: null, reason })

export async function profileQuota(
  profile: UsageProfile,
  options: UsageRequestOptions & { readonly codexCredential?: (signal?: AbortSignal) => Promise<CodexCredential> } = {},
): Promise<ProfileQuota> {
  options.signal?.throwIfAborted()
  let host = ''
  try { const u = new URL(profile.base_url); host = u.protocol === 'https:' && !u.port ? u.hostname : '' } catch { /* empty */ }
  const codex = profile.name === 'codex' && profile.provider === 'openai-codex' && profile.base_url === 'https://chatgpt.com/backend-api/codex' && !profile.api_key.trim()
  const kimi = ['kimi', 'kimi-code'].includes(profile.provider) && ['api.kimi.com', 'api.moonshot.cn', 'api.moonshot.ai'].includes(host)
  const zai = ['zhipu', 'zai', 'zai-coding', 'zai-coding-cn'].includes(profile.provider) && ['api.z.ai', 'open.bigmodel.cn'].includes(host)
  if (!codex && !kimi && !zai) return unknownProfileQuota('No profile-bound subscription usage adapter for this provider endpoint.')
  if (!codex && !profile.api_key.trim()) return unknownProfileQuota('This profile has no dedicated API key; shared login usage is not attributed to it.')
  try {
    const signal = options.signal ? AbortSignal.any([options.signal, AbortSignal.timeout(10_000)]) : AbortSignal.timeout(10_000)
    const request = { ...options, strictUnits: true, environment: {}, signal }
    const cred = codex ? await awaitWithAbort((options.codexCredential ?? (s => new CodexSession().credential(s)))(signal), signal) : undefined
    signal.throwIfAborted()
    const report = cred ? await fetchCodexUsage(codexAuthHeaders(cred), request)
      : kimi ? await fetchKimiUsage(profile.api_key, request)
      : await fetchZaiUsage(profile.api_key, { ...request, host: host === 'open.bigmodel.cn' ? 'cn' : 'global' })
    options.signal?.throwIfAborted()
    if (!Number.isSafeInteger(report.fetchedAt) || report.fetchedAt < 0 || report.windows.length < 1 || report.windows.length > 32) throw new Error('Invalid usage report')
    const windows = report.windows.map(w => {
      if (!Number.isFinite(w.usedPercent) || w.usedPercent < 0 || w.usedPercent > 100 || w.label.length > 256 || (w.detail?.length ?? 0) > 512
        || (w.resetsAt !== undefined && (!Number.isSafeInteger(w.resetsAt) || w.resetsAt < 0))
        || (w.resetAfterSeconds !== undefined && (!Number.isFinite(w.resetAfterSeconds) || w.resetAfterSeconds < 0))) throw new Error('Invalid usage window')
      return { label: w.label, used_percent: w.usedPercent, resets_at: w.resetsAt === undefined ? null : new Date(w.resetsAt).toISOString(), reset_after_seconds: w.resetAfterSeconds ?? null, detail: w.detail ?? null }
    })
    return { status: 'available', remaining_tokens: null, source: 'provider_usage_endpoint', scope: codex ? 'shared_codex_login' : 'profile_credentials', provider_profile: profile.name, observed_at: new Date(report.fetchedAt).toISOString(), windows }
  } catch {
    options.signal?.throwIfAborted()
    return unknownProfileQuota('Provider usage is unavailable or its response is unsupported; no remaining-token estimate was made.')
  }
}
