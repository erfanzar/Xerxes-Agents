// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { hostname as machineHostname } from 'node:os'
import { profileLabel, signsInPerMachine, type ProfileStore, type ProviderProfile } from '../bridge/profiles.js'
import type { MediaTurn } from '../hub/supervisor/abilities/localMedia.js'
import { JPEG_PREFIX, MEDIA_FRAMES, MEDIA_IMAGE_BYTES, MEDIA_TURN_BYTES } from '../hub/supervisor/abilities/mediaImage.js'
import type { CompletionRequest, LlmClient, ThinkingRequest } from '../llms/client.js'
import type { ReasoningLevelSet } from '../llms/reasoningLevels.js'
import { ModelSilenceError } from '../llms/silenceLimit.js'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import { recordModelCall, recordModelUsage } from '../runtime/modelUsageLedger.js'
import type { ChatMessage, MessageContent } from '../types/messages.js'
import { isJsonObject, parseToolArguments, type JsonObject, type ToolCall, type ToolDefinition } from '../types/toolCalls.js'
import { profileDiscoveryApiKey, sanitizeModelDiscoveryError } from './modelDiscovery.js'
import { profileAcceptsModel } from './sessionProvider.js'

export const HUB_MODEL_MAX_REQUEST_BYTES = 1024 * 1024
export const HUB_MODEL_DEFAULT_MAX_TOKENS = 8192
export const HUB_MODEL_MAX_TOKENS = 8192
export const HUB_MODEL_MAX_CONCURRENT = 2
export const HUB_MODEL_TIMEOUT_MS = Number.POSITIVE_INFINITY
export const HUB_MODEL_MIN_TIMEOUT_MS = 15_000
/** A call may take as long as it needs while the provider keeps sending; this much silence ends it. */
export const HUB_MODEL_SILENT_MS = 180_000

const MAX_MESSAGES = 500, MAX_TOOLS = 128, MAX_LISTED_MODELS = 500, MAX_ERROR_CHARS = 240
const TOOL_NAME = /^[A-Za-z0-9_.-]{1,128}$/, PNG_PREFIX = 'data:image/png;base64,'

export function hubModelTimeoutMs(env: Readonly<Record<string, string | undefined>> = process.env): number {
  const raw = env.XERXES_HUB_MODEL_TIMEOUT_MS?.trim()
  const val = raw && /^\d+$/.test(raw) ? Number(raw) : 0
  return Number.isSafeInteger(val) && val > 0 ? Math.max(HUB_MODEL_MIN_TIMEOUT_MS, val) : HUB_MODEL_TIMEOUT_MS
}

export type HubModelErrorCode = 'unknown_profile' | 'invalid_request' | 'busy' | 'provider_failed' | 'timeout'
export interface HubModelsHost {
  readonly profiles: Pick<ProfileStore, 'get' | 'list'>
  fetchModels(profileName: string): Promise<JsonRpcPayload>
  reasoningLevels(model: string, profile: ProviderProfile, signal?: AbortSignal): Promise<ReasoningLevelSet>
  createClient(model: string, profile: ProviderProfile): LlmClient
}
export interface HubModelsOptions {
  readonly clientFactory?: (model: string, profile: ProviderProfile) => LlmClient
  readonly timeoutMs?: number
  readonly authorizeImages?: (request: CompletionRequest, profile: ProviderProfile, signal?: AbortSignal) => Promise<boolean>
}

class InvalidRequest extends Error {}
const fail = (code: HubModelErrorCode, error: string): JsonRpcPayload => ({ ok: false, code, error })
const req: (ok: unknown, msg: string) => asserts ok = (ok, msg) => { if (!ok) throw new InvalidRequest(msg) }
const text = (v: unknown): string | undefined => typeof v === 'string' && v.trim() ? v.trim() : undefined
const isRec = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

async function parseContent(raw: unknown, where: string, required: boolean, allowImages = false, localMedia = false): Promise<MessageContent> {
  if (raw === undefined && !required) return ''
  if (typeof raw === 'string') return raw
  req(Array.isArray(raw), `${where}.content must be a string or a list of text parts`)
  const out: Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }> = []
  for (let i = 0; i < raw.length; i++) {
    const p = raw[i]
    if (allowImages && isRec(p) && p.type === 'image_url') {
      try {
        if (Object.keys(p).some(k => k !== 'type' && k !== 'image_url') || !isRec(p.image_url)
          || Object.keys(p.image_url).some(k => k !== 'url') || typeof p.image_url.url !== 'string') throw 0
        // Only the in-process turn can present a media admission. It revalidates the
        // complete envelope and binds these exact URLs to the destination before send.
        if (localMedia && p.image_url.url.startsWith(JPEG_PREFIX) && p.image_url.url.length <= JPEG_PREFIX.length + 4 * Math.ceil(MEDIA_IMAGE_BYTES / 3)) {
          out.push({ type: 'image_url', image_url: { url: p.image_url.url } }); continue
        }
        if (!p.image_url.url.startsWith(PNG_PREFIX) || p.image_url.url.length > 349550) throw 0
        const { validateCaptureImage } = await import('../hub/supervisor/abilities/captureImage.js')
        const base64 = p.image_url.url.slice(PNG_PREFIX.length), bytes = Buffer.from(base64, 'base64')
        const img = validateCaptureImage({
          kind: 'xerxes-ui-capture/v1', view_id: '0'.repeat(32), mime: 'image/png',
          width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20), captured_at: 0,
          sha256: new Bun.CryptoHasher('sha256').update(bytes).digest('hex'), png_base64: base64,
        })
        out.push({ type: 'image_url', image_url: { url: img.imageUrl } }); continue
      } catch { throw new InvalidRequest(`${where}.content[${i}] must be a bounded inline workspace PNG`) }
    }
    req(isRec(p) && p.type === 'text' && typeof p.text === 'string', `${where}.content[${i}] must be a text part`)
    out.push({ type: 'text', text: p.text })
  }
  return out
}

function parseToolCalls(raw: unknown, where: string): ToolCall[] {
  req(Array.isArray(raw), `${where}.tool_calls must be a list`)
  return raw.map((c, i): ToolCall => {
    const at = `${where}.tool_calls[${i}]`
    req(isRec(c) && typeof c.id === 'string' && c.id && isRec(c.function), `${at} needs an id and a function`)
    const { name, arguments: args } = c.function
    req(typeof name === 'string' && TOOL_NAME.test(name), `${at}.function.name is not a valid tool name`)
    let parsed: JsonObject
    try { parsed = typeof args === 'string' || args === undefined ? parseToolArguments(args) : isJsonObject(args) ? args : (() => { throw 0 })() }
    catch { throw new InvalidRequest(`${at}.function.arguments must be a JSON object`) }
    return { id: c.id, type: 'function', function: { name, arguments: parsed } }
  })
}

async function parseMessage(raw: unknown, idx: number, localMedia: boolean): Promise<ChatMessage> {
  const w = `messages[${idx}]`
  req(isRec(raw), `${w} must be an object`)
  if (raw.role === 'system' || raw.role === 'user') return { role: raw.role, content: await parseContent(raw.content, w, true, raw.role === 'user', localMedia) }
  if (raw.role === 'assistant') {
    const calls = raw.tool_calls === undefined ? undefined : parseToolCalls(raw.tool_calls, w)
    return { role: 'assistant', content: await parseContent(raw.content, w, calls === undefined), ...(calls?.length ? { tool_calls: calls } : {}) }
  }
  if (raw.role === 'tool') {
    req(typeof raw.content === 'string', `${w}.content must be a string`)
    req(typeof raw.tool_call_id === 'string' && raw.tool_call_id, `${w}.tool_call_id is required`)
    return { role: 'tool', content: raw.content, tool_call_id: raw.tool_call_id, ...(typeof raw.name === 'string' && raw.name ? { name: raw.name } : {}), ...(raw.is_error === true ? { is_error: true } : {}) }
  }
  throw new InvalidRequest(`${w}.role must be system, user, assistant or tool`)
}

function parseTools(raw: unknown): ToolDefinition[] {
  if (raw === undefined || raw === null) return []
  req(Array.isArray(raw) && raw.length <= MAX_TOOLS, `tools must be a list of at most ${MAX_TOOLS} definitions`)
  return raw.map((t, i): ToolDefinition => {
    const w = `tools[${i}]`
    req(isRec(t) && t.type === 'function' && isRec(t.function), `${w} must be a function tool`)
    const { name, description, parameters } = t.function
    req(typeof name === 'string' && TOOL_NAME.test(name), `${w}.function.name is not a valid tool name`)
    req(typeof description === 'string', `${w}.function.description must be a string`)
    req(isRec(parameters), `${w}.function.parameters must be a schema object`)
    return { type: 'function', function: { name, description, parameters } }
  })
}

async function parseCompletion(params: JsonRpcPayload, localMedia: boolean) {
  const profile = text(params.profile), model = text(params.model)
  req(profile && profile.length <= 512, 'profile is required')
  req(model && model.length <= 512, 'model is required')
  const effort = params.effort != null ? text(params.effort) : undefined
  if (params.effort != null) req(effort && effort.length <= 64, 'effort must be a short non-empty string')
  req(typeof params.system === 'string', 'system must be a string')
  req(Array.isArray(params.messages) && params.messages.length > 0 && params.messages.length <= MAX_MESSAGES, `messages must be a list of 1 to ${MAX_MESSAGES} messages`)
  let maxTokens = HUB_MODEL_DEFAULT_MAX_TOKENS
  if (params.max_tokens != null) {
    req(typeof params.max_tokens === 'number' && Number.isInteger(params.max_tokens) && params.max_tokens >= 1 && params.max_tokens <= HUB_MODEL_MAX_TOKENS, `max_tokens must be an integer from 1 to ${HUB_MODEL_MAX_TOKENS}`)
    maxTokens = params.max_tokens
  }
  return { profile, model, effort, system: params.system, messages: await Promise.all(params.messages.map((m, i) => parseMessage(m, i, localMedia))), tools: parseTools(params.tools), maxTokens }
}

export class HubModelService {
  private active = 0
  private answeringVoice = false
  private readonly controllers = new Map<object, Set<AbortController>>()
  private readonly timeoutMs: number
  constructor(private readonly host: HubModelsHost, private readonly settings: HubModelsOptions = {}) { this.timeoutMs = settings.timeoutMs ?? hubModelTimeoutMs() }
  get inFlight(): number { return this.active + Number(this.answeringVoice) }

  catalog(): JsonRpcPayload {
    return {
      ok: true, hostname: machineHostname(),
      profiles: this.host.profiles.list().map(p => ({ name: p.name, label: profileLabel(p.name), provider: p.provider, default_model: p.model, signs_in: signsInPerMachine(p.provider) })),
    }
  }

  async options(params: JsonRpcPayload): Promise<JsonRpcPayload> {
    const name = text(params.profile)
    if (!name || name.length > 512) return fail('invalid_request', 'profile is required')
    const profile = this.host.profiles.get(name)
    if (!profile) return fail('unknown_profile', `No provider profile named ${name}`)
    let model = profile.model.trim()
    if (params.model != null) {
      const requested = text(params.model)
      if (!requested || requested.length > 512) return fail('invalid_request', 'model must be a short non-empty string')
      model = requested
    }
    let found: JsonRpcPayload
    try { found = await this.host.fetchModels(profile.name) } catch (e) { found = { ok: false, error: this.safe(e, profile) } }
    const listed = found.ok === true && Array.isArray(found.models) ? found.models.filter((id): id is string => typeof id === 'string' && id !== '') : []
    const labels = new Map<string, string>()
    if (Array.isArray(found.catalog)) for (const e of found.catalog) if (isRec(e) && typeof e.id === 'string' && typeof e.display_name === 'string' && e.display_name) labels.set(e.id, e.display_name)
    const ids = listed.length ? listed : profile.model.trim() ? [profile.model.trim()] : []
    const reasons = (found.ok === true ? text(found.warning) : text(found.error)) ?? (listed.length ? undefined : 'the provider listed no models')
    const [levels, { REASONING_OFF, selectableEfforts }] = await Promise.all([this.host.reasoningLevels(model, profile), import('../llms/reasoningLevels.js')])
    const efforts = selectableEfforts(levels).map(effort => {
      const desc = effort === REASONING_OFF ? 'No extended reasoning; fastest replies' : levels.levels.find(l => l.effort === effort)?.description
      return { effort, ...(desc === undefined ? {} : { description: desc }) }
    })
    return {
      ok: true, profile: profile.name, provider: profile.provider, model, efforts, default_effort: levels.defaultEffort ?? null,
      models: ids.slice(0, MAX_LISTED_MODELS).map(id => ({ id, ...(labels.has(id) ? { label: labels.get(id) } : {}) })),
      ...(reasons === undefined ? {} : { models_note: this.safe(reasons, profile) }),
    }
  }

  async complete(owner: object, params: JsonRpcPayload, signal?: AbortSignal, media?: Pick<MediaTurn, 'authorizeImages'>, onText?: (text: string) => void): Promise<JsonRpcPayload> {
    if (signal?.aborted) return fail('provider_failed', 'the request was cancelled')
    if (Buffer.byteLength(JSON.stringify(params), 'utf8') > HUB_MODEL_MAX_REQUEST_BYTES) return fail('invalid_request', `the request exceeds ${HUB_MODEL_MAX_REQUEST_BYTES} bytes`)
    let r: Awaited<ReturnType<typeof parseCompletion>>
    try { r = await parseCompletion(params, media !== undefined) } catch (e) { if (e instanceof InvalidRequest) return fail('invalid_request', e.message); throw e }
    const profile = this.host.profiles.get(r.profile)
    if (!profile) return fail('unknown_profile', `No provider profile named ${r.profile}`)
    if (!profileAcceptsModel(profile, r.model)) return fail('invalid_request', `Provider ${profile.name} cannot serve ${r.model}`)
    // Only the embedded supervisor can supply a live callback. Keep one
    // separate, bounded slot for its tool-free spoken follow-up.
    const question = onText !== undefined && r.tools.length === 0
    if (question ? this.answeringVoice : this.active >= HUB_MODEL_MAX_CONCURRENT) return fail('busy', 'Too many model completions are running on this machine; retry shortly')
    const ctrl = new AbortController(), onAbort = () => ctrl.abort(signal?.reason ?? new Error('cancelled'))
    if (signal?.aborted) { onAbort(); return fail('provider_failed', 'the request was cancelled') }
    signal?.addEventListener('abort', onAbort, { once: true })
    if (question) this.answeringVoice = true
    else this.active += 1
    let set = this.controllers.get(owner); if (!set) this.controllers.set(owner, set = new Set()); set.add(ctrl)
    let client: LlmClient | undefined, llm: typeof import('../llms/client.js') | undefined
    try {
      let thinking: ThinkingRequest | undefined
      if (r.effort !== undefined) {
        const [levels, { REASONING_OFF, resolveEffort, selectableEfforts }, { resolveTurnThinking }] = await Promise.all([
          this.host.reasoningLevels(r.model, profile, ctrl.signal), import('../llms/reasoningLevels.js'), import('../runtime/thinkingLevels.js'),
        ])
        const resolved = resolveEffort(levels, r.effort)
        if (resolved === undefined) {
          const offered = selectableEfforts(levels)
          return fail('invalid_request', `Unsupported thinking effort for ${r.model}: ${r.effort}${offered.length ? ` (offered: ${offered.join(', ')})` : ''}`)
        }
        if (resolved === REASONING_OFF) thinking = { effort: 'none' }
        else { const d = resolveTurnThinking({ defaults: { effort: resolved }, prompt: '', ultraMode: false }); if (d) thinking = { ...(d.budgetTokens === undefined ? {} : { budgetTokens: d.budgetTokens }), effort: d.effort } }
      }
      const completionReq: CompletionRequest = {
        model: r.model, messages: [{ role: 'system', content: r.system }, ...r.messages], maxTokens: r.maxTokens, querySource: 'classification',
        ...(r.tools.length ? { tools: r.tools } : {}), ...(thinking === undefined ? {} : { thinking }),
      }
      llm = await import('../llms/client.js')
      const images = completionReq.messages.flatMap(m => Array.isArray(m.content) ? m.content.filter(p => p.type === 'image_url') : [])
      if (images.length > 0) {
        const urls = images.map(p => p.image_url.url)
        const bytes = urls.reduce((t, url) => t + Buffer.from(url.slice(url.indexOf(',') + 1), 'base64').length, 0)
        if (images.length > MEDIA_FRAMES || bytes > MEDIA_TURN_BYTES) return fail('invalid_request', 'Capture image request budget exceeded')
        const local = urls.every(url => url.startsWith(JPEG_PREFIX))
        if (!local && urls.some(url => url.startsWith(JPEG_PREFIX))) return fail('invalid_request', 'Cannot mix capture and media routes')
        // External captures still require the configured gate. Local media always
        // requires its per-turn admission and honors any additional host veto.
        if (this.settings.authorizeImages ? await this.settings.authorizeImages(completionReq, profile, ctrl.signal) !== true : !local) {
          return fail('invalid_request', 'Configured vision support and capture disclosure admission are required')
        }
        if (local && media?.authorizeImages(r.model, profile, urls) !== true) return fail('invalid_request', 'Local media disclosure refused or vision destination changed')
        ctrl.signal.throwIfAborted()
      }
      client = (this.settings.clientFactory ?? ((m, p) => this.host.createClient(m, p)))(r.model, profile)
      const { completeLlm, CompletionDeadlineError } = llm, activeClient = client
      let spoke = false
      const attempt = async () => {
        const at = Date.now(), base = { at, model: r.model, profile: profile.name }
        try {
          const done = await completeLlm(activeClient, completionReq, ctrl.signal, {
            timeoutMs: this.timeoutMs, ...(onText ? { onText: (delta: string) => { spoke = true; onText(delta) } } : {}),
          })
          recordModelCall({ ...base, durationMs: Date.now() - at, outcome: `${done.finishReason ?? 'unreported'}${done.answeredBy === undefined ? '' : ` after refusal, by ${done.answeredBy}`}`, textChars: done.content.length, toolCalls: done.toolCalls.length })
          if (done.usage) recordModelUsage({
            ...base, inputTokens: done.usage.inputTokens, outputTokens: done.usage.outputTokens,
            cacheReadTokens: done.usage.cacheReadTokens, cacheWriteTokens: done.usage.cacheCreationTokens,
          })
          return done
        } catch (e) {
          const outcome = ctrl.signal.aborted ? 'cancelled' : e instanceof ModelSilenceError ? 'silent' : e instanceof CompletionDeadlineError ? 'timeout' : 'failed'
          recordModelCall({ ...base, durationMs: Date.now() - at, outcome })
          throw e
        }
      }
      let c: Awaited<ReturnType<typeof attempt>>
      // No tool has run yet, so one more try is safe unless part of the reply was already spoken.
      try { c = await attempt() } catch (e) {
        if (!(e instanceof ModelSilenceError) || spoke || ctrl.signal.aborted) throw e
        c = await attempt()
      }
      return {
        ok: true, text: c.content ?? '',
        tool_calls: c.toolCalls.map(tc => ({ id: tc.id, name: tc.function.name, arguments: JSON.stringify(tc.function.arguments ?? {}) })),
        // Left out when the provider reported nothing: unknown use must not look free.
        ...(c.usage === undefined ? {} : { usage: {
          input_tokens: c.usage.inputTokens, output_tokens: c.usage.outputTokens,
          ...(c.usage.cacheReadTokens ? { cache_read_tokens: c.usage.cacheReadTokens } : {}),
          ...(c.usage.cacheCreationTokens ? { cache_write_tokens: c.usage.cacheCreationTokens } : {}),
        } }),
        ...(c.finishReason === undefined ? {} : { finish_reason: c.finishReason }),
        ...(c.declined?.explanation === undefined ? {} : { refusal: c.declined.explanation }),
        ...(c.answeredBy === undefined ? {} : { answered_by: c.answeredBy }),
      }
    } catch (e) {
      if (e instanceof ModelSilenceError && !ctrl.signal.aborted) {
        return fail('timeout', `the model ${r.model} on profile ${profile.name} stopped responding (nothing for ${e.silentMs / 1000} s). Try again or choose another model`)
      }
      if (llm && e instanceof llm.CompletionDeadlineError) {
        const limit = Number.isFinite(e.timeoutMs) && e.timeoutMs > 0 ? e.timeoutMs : null
        const duration = limit === null ? '' : limit < 1000 ? ` after ${limit} ms` : ` after ${limit / 1000} s`
        const hint = limit === this.timeoutMs ? 'Increase XERXES_HUB_MODEL_TIMEOUT_MS or choose another model' : 'Try again or choose another model'
        return fail('timeout', `the model ${r.model} on profile ${profile.name} timed out${duration}. ${hint}`)
      }
      return fail('provider_failed', ctrl.signal.aborted ? 'the request was cancelled' : this.safe(e, profile))
    } finally {
      signal?.removeEventListener('abort', onAbort); set.delete(ctrl)
      if (question) this.answeringVoice = false
      else this.active -= 1
      if (set.size === 0 && this.controllers.get(owner) === set) this.controllers.delete(owner)
      if (client && llm) { try { await llm.closeLlmClient(client) } catch { /* Ignore close error. */ } }
    }
  }

  abortConnection(owner: object): void { for (const c of this.controllers.get(owner) ?? []) c.abort(new Error('connection closed')) }
  abortAll(): void { for (const set of this.controllers.values()) for (const c of set) c.abort(new Error('daemon stopping')) }

  private safe(error: unknown, profile: ProviderProfile): string {
    let apiKey = ''; try { apiKey = profileDiscoveryApiKey(profile) } catch { /* No key. */ }
    let msg = sanitizeModelDiscoveryError(error, { apiKey, baseUrl: profile.base_url })
    for (const s of [profile.api_key, profile.base_url]) if (s.trim()) msg = msg.replaceAll(s.trim(), '[redacted]')
    msg = msg.replace(/\s+/g, ' ').trim()
    return msg.length > MAX_ERROR_CHARS ? `${msg.slice(0, MAX_ERROR_CHARS - 1)}…` : msg
  }
}
