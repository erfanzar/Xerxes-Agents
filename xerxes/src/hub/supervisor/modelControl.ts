// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'

import { canonicalJson, paramsHash, type HubAuthClaims } from '../../security/hubAuthEnvelope.js'
import { parseToolArguments, type ToolCall } from '../../types/toolCalls.js'
import { HUB_AUTH_LIFETIME_MS } from '../commandRouter.js'
import type { AuthenticatedContext, HubAuditInput } from '../identityPort.js'
import { HubProtocolError, isRecord, readId, type HubMethod } from '../protocol.js'
import type { PoolCallResult, PoolMachine } from '../runtimePool.js'
import type { HubMethodHandler } from '../server.js'
import type { HubSigner } from '../signer.js'
import { openHubDatabase } from '../sqlite.js'
import { SUPERVISOR_DISPLAY_NAME, SUPERVISOR_PRINCIPAL_ID, clipText, exactKeys, requireSignedInUser, sha256Hex } from './audit.js'
import { ModelUnavailableError } from './modelAvailability.js'
import { estimateRequestTokens, type SupervisorModelPort, type SupervisorModelRequest, type SupervisorModelResponse } from './runner.js'

export const UNCONFIGURED_MESSAGE = "Choose Xerxes's model in Xerxes settings"
const MAX_REQUEST_BYTES = 1024 * 1024, MAX_LIST = 500
const FAILOVER_SKIP_CODES = new Set(['unknown_profile', 'not_found', 'invalid_request', 'unsupported', 'unavailable'])
const REFUSAL_MAP: Readonly<Record<string, 'unsupported' | 'not_found' | 'invalid_request'>> = { unsupported: 'unsupported', unknown_profile: 'not_found', invalid_request: 'invalid_request' }

export type SupervisorConfigStatus = 'configured' | 'unconfigured' | 'machine_offline' | 'invalid'
export interface SupervisorModelChoice { readonly machineId: string; readonly profile: string; readonly model: string; readonly effort: string | null }
export interface StoredSupervisorModel extends SupervisorModelChoice { readonly updatedBy: string; readonly updatedAt: number }
interface Row { machine_id: string; profile: string; model: string; effort: string | null; updated_by: string; updated_at: number }

export class SupervisorModelStore {
  private readonly db: Database
  private readonly qGet: ReturnType<Database['query']>
  private readonly qSet: ReturnType<Database['query']>

  constructor(databasePath: string) {
    this.db = openHubDatabase(databasePath)
    this.db.exec(`CREATE TABLE IF NOT EXISTS hub_supervisor_model (id INTEGER PRIMARY KEY CHECK (id = 1), machine_id TEXT NOT NULL, profile TEXT NOT NULL, model TEXT NOT NULL, effort TEXT, updated_by TEXT NOT NULL, updated_at INTEGER NOT NULL);`)
    this.qGet = this.db.query('SELECT machine_id, profile, model, effort, updated_by, updated_at FROM hub_supervisor_model WHERE id = 1')
    this.qSet = this.db.query(`INSERT INTO hub_supervisor_model (id, machine_id, profile, model, effort, updated_by, updated_at) VALUES (1, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET machine_id = excluded.machine_id, profile = excluded.profile, model = excluded.model, effort = excluded.effort, updated_by = excluded.updated_by, updated_at = excluded.updated_at`)
  }

  get(): StoredSupervisorModel | undefined {
    const r = this.qGet.get() as Row | null
    return r ? { machineId: r.machine_id, profile: r.profile, model: r.model, effort: r.effort, updatedBy: r.updated_by, updatedAt: r.updated_at } : undefined
  }
  set(c: SupervisorModelChoice, updatedBy: string, updatedAt: number): StoredSupervisorModel {
    this.qSet.run(c.machineId, c.profile, c.model, c.effort, updatedBy, updatedAt)
    return { ...c, updatedBy, updatedAt }
  }
  close(): void { this.db.close() }
}

export interface SupervisorMachines {
  machines(): readonly PoolMachine[]
  callModel(machineId: string, method: string, params: Readonly<Record<string, unknown>>, options?: { readonly signal?: AbortSignal }): Promise<PoolCallResult>
}
export interface SupervisorModelControlOptions {
  readonly databasePath: string; readonly signer: Pick<HubSigner, 'hubId' | 'sign'>; readonly machines: SupervisorMachines
  readonly audit: (record: HubAuditInput) => Promise<void>; readonly fallback?: SupervisorModelPort
  readonly broadcast?: (build: (context: AuthenticatedContext) => Readonly<Record<string, unknown>>) => void
  readonly onFailover?: (change: { readonly from: string; readonly to: string | undefined }) => void
  readonly clock?: () => number; readonly onError?: (error: unknown, context: string) => void
}
export interface SupervisorConfigDescription {
  readonly status: SupervisorConfigStatus
  readonly config?: { readonly machineId: string; readonly machineLabel: string; readonly profile: string; readonly model: string; readonly effort: string | null }
  readonly fallback?: { readonly machineId: string; readonly label: string }; readonly message?: string
}

const isOwner = (c: AuthenticatedContext): boolean => c.principal.kind === 'user' && c.principal.hubOwner
const shortText = (v: unknown, max = 200): string | undefined => typeof v === 'string' && v.trim() !== '' && v.length <= max && !/[\x00-\x1f\x7f]/.test(v) ? v : undefined
const field = (v: unknown, name: string, max: number): string => { const s = shortText(v, max); if (s === undefined) throw new HubProtocolError('invalid_request', `${name} must be a non-empty single-line string of at most ${max} characters`); return s }

type Refusal = Extract<PoolCallResult, { readonly state: 'rejected' | 'unknown' }>
function refusalMessage(o: Refusal): string {
  const m = o.error.message
  if (/hub_auth rejected \((?:unknown_hub|hub_not_enrolled[a-z_]*)\)/.test(m)) return 'This machine has not enrolled this Hub. Run `xerxes hub link` on it again.'
  return /hub_auth/.test(m) ? "This machine refused the Hub's signed model request. Update Xerxes on it and link it again." : clipText(m, 300)
}
const refusal = (o: Refusal): HubProtocolError => new HubProtocolError(REFUSAL_MAP[o.error.code] ?? 'unavailable', refusalMessage(o))
const mapRecords = <T>(raw: unknown, max: number, fn: (row: Record<string, unknown>) => T | undefined): T[] =>
  (Array.isArray(raw) ? raw : []).slice(0, max).flatMap(r => { if (!isRecord(r)) return []; const v = fn(r); return v === undefined ? [] : [v] })

export class SupervisorModelControl {
  readonly port: SupervisorModelPort
  readonly handlers: Readonly<Partial<Record<HubMethod, HubMethodHandler>>>
  private readonly store: SupervisorModelStore; private readonly clock: () => number
  private current: StoredSupervisorModel | undefined
  private failover: { readonly machineId: string; readonly label: string } | undefined

  constructor(private readonly options: SupervisorModelControlOptions) {
    this.clock = options.clock ?? Date.now; this.store = new SupervisorModelStore(options.databasePath); this.current = this.store.get()
    const self = this
    this.port = {
      get id() { return self.current?.model ?? options.fallback?.id ?? 'unconfigured' },
      get captures() {
        const cap = options.fallback?.captures, sel = self.current
        return sel !== undefined && (cap?.destination.machine !== sel.machineId || cap.destination.profile !== sel.profile || cap.destination.model !== sel.model) ? undefined : cap
      },
      // Another machine holds the provider profile, so the price stays unknown here and a dollar limit refuses the call.
      quote: request => ({ tokens: estimateRequestTokens(request, self.port.id), estimated: true }),
      reportsCost: false, complete: request => self.complete(request),
    }
    this.handlers = {
      'supervisor.config.get': (ctx, params) => { requireSignedInUser(ctx.context, 'only a signed-in person can use the supervisor settings'); exactKeys(params, []); return this.view(isOwner(ctx.context)) },
      'supervisor.config.options': (ctx, params) => this.optionsHandler(ctx.context, params),
      'supervisor.config.set': (ctx, params) => this.setHandler(ctx.context, params),
    }
  }

  close(): void { this.store.close() }
  stored(): StoredSupervisorModel | undefined { return this.current }

  describe(): SupervisorConfigDescription {
    const stored = this.current
    if (stored === undefined) {
      return this.options.fallback === undefined ? { status: 'unconfigured', message: UNCONFIGURED_MESSAGE }
        : { status: 'configured', message: "Xerxes runs on the model named in this Hub's environment (XERXES_HUB_SUPERVISOR_*). Choose one in Xerxes settings to replace it." }
    }
    const machines = this.options.machines.machines(), m = machines.find(r => r.id === stored.machineId)
    const config = { machineId: stored.machineId, machineLabel: m?.label ?? stored.machineId, profile: stored.profile, model: stored.model, effort: stored.effort }
    if (m === undefined || m.health !== 'online') {
      const fb = this.failover
      if (fb !== undefined && machines.some(r => r.id === fb.machineId && r.health === 'online')) return { status: 'configured', config, fallback: fb, message: `${config.machineLabel} is offline; Xerxes is answering on ${fb.label} with the same model.` }
      if (machines.some(r => r.id !== stored.machineId && r.health === 'online' && r.modelsSupported)) return { status: 'machine_offline', config, message: `${config.machineLabel} is offline; Xerxes will try the same model on another online machine.` }
      return m === undefined ? { status: 'invalid', config, message: 'The machine Xerxes was set to run on is no longer linked to this Hub. Choose another.' } : { status: 'machine_offline', config, message: `${m.label} is offline; Xerxes cannot answer until it is back.` }
    }
    return !m.modelsSupported ? { status: 'invalid', config, message: `${m.label} runs a Xerxes version that cannot run Xerxes's model calls. Update Xerxes there or choose another machine.` } : { status: 'configured', config }
  }

  view(canEdit: boolean): Record<string, unknown> {
    const d = this.describe()
    return {
      status: d.status, can_edit: canEdit,
      ...(d.config === undefined ? {} : { config: { machine_id: d.config.machineId, machine_label: d.config.machineLabel, profile: d.config.profile, model: d.config.model, effort: d.config.effort } }),
      ...(d.fallback === undefined ? {} : { fallback: { machine_id: d.fallback.machineId, machine_label: d.fallback.label } }),
      ...(d.message === undefined ? {} : { message: d.message }),
    }
  }

  private async call(machineId: string, method: string, params: Readonly<Record<string, unknown>>, requestedBy: string | undefined, signal?: AbortSignal): Promise<PoolCallResult> {
    const now = this.clock()
    const claims: HubAuthClaims = {
      hub_id: this.options.signer.hubId, principal_id: SUPERVISOR_PRINCIPAL_ID, principal_kind: 'agent', display_name: SUPERVISOR_DISPLAY_NAME,
      ...(requestedBy === undefined ? {} : { requested_by: requestedBy }), workspace_id: machineId, method, params_hash: paramsHash(params),
      request_id: crypto.randomUUID(), nonce: crypto.randomUUID(), issued_at: now, expires_at: now + HUB_AUTH_LIFETIME_MS, scopes: ['supervisor.model'],
    }
    return this.options.machines.callModel(machineId, method, { ...params, hub_auth: this.options.signer.sign(claims) }, signal === undefined ? {} : { signal })
  }

  private async complete(request: SupervisorModelRequest): Promise<SupervisorModelResponse> {
    request.signal?.throwIfAborted()
    const stored = this.current
    if (stored === undefined) { if (this.options.fallback !== undefined) return this.options.fallback.complete(request); throw new Error(UNCONFIGURED_MESSAGE) }
    const params = { profile: stored.profile, model: stored.model, ...(stored.effort === null ? {} : { effort: stored.effort }), system: request.system, messages: request.messages, tools: request.tools, max_tokens: request.maxTokens }
    if (Buffer.byteLength(JSON.stringify(params)) > MAX_REQUEST_BYTES) throw new Error('the request to the model is too large')
    const machines = this.options.machines.machines(), m = machines.find(r => r.id === stored.machineId), configuredLabel = m?.label ?? stored.machineId
    const tryMachine = async (target: PoolMachine, fallbackTarget: { readonly machineId: string; readonly label: string } | undefined, skipCodes: ReadonlySet<string>): Promise<SupervisorModelResponse | undefined> => {
      request.signal?.throwIfAborted()
      const outcome = await this.call(target.id, 'hub.model.complete', params, undefined, request.signal)
      request.signal?.throwIfAborted()
      if (outcome.state === 'accepted') {
        const res = parseCompletion(outcome.result)
        if (this.current === stored) this.setFailover(configuredLabel, fallbackTarget)
        return res
      }
      if (!skipCodes.has(outcome.error.code)) throw new Error(refusalMessage(outcome))
      return undefined
    }
    if (m?.health === 'online' && m.modelsSupported) { const res = await tryMachine(m, undefined, new Set(['unavailable'])); if (res !== undefined) return res }
    if (request.messages.some(msg => Array.isArray(msg.content) && msg.content.some(p => p.type === 'image_url'))) throw new Error('The configured capture destination is unavailable; image failover is disabled.')
    const preferred = this.failover?.machineId
    const candidates = machines.filter(r => r.id !== stored.machineId && r.health === 'online' && r.modelsSupported)
      .sort((a, b) => Number(b.id === preferred) - Number(a.id === preferred) || a.label.localeCompare(b.label))
    for (const c of candidates) { const res = await tryMachine(c, { machineId: c.id, label: c.label }, FAILOVER_SKIP_CODES); if (res !== undefined) return res }
    throw new ModelUnavailableError(`${configuredLabel} is offline and no other online machine offers ${stored.profile}/${stored.model}.`)
  }

  private setFailover(from: string, next: { readonly machineId: string; readonly label: string } | undefined): void {
    if (this.failover?.machineId === next?.machineId && this.failover?.label === next?.label) return
    this.failover = next
    this.options.broadcast?.(r => this.view(isOwner(r)))
    try { this.options.onFailover?.({ from, to: next?.label }) } catch (e) { this.options.onError?.(e, 'supervisor model failover') }
  }

  private async fetchOptions(machineId: string, profile: string | undefined, model: string | undefined, requestedBy: string) {
    const catalog = await this.call(machineId, 'hub.models.catalog', {}, requestedBy)
    if (catalog.state !== 'accepted') throw refusal(catalog)
    const profiles = mapRecords(catalog.result.profiles, MAX_LIST, r => {
      const name = shortText(r.name), provider = shortText(r.provider)
      return name === undefined || provider === undefined ? undefined : { name, label: shortText(r.label) ?? name, provider, default_model: typeof r.default_model === 'string' ? clipText(r.default_model, 200) : '' }
    })
    if (profile === undefined) return { profiles, models: [] as { readonly id: string; readonly label?: string }[], efforts: [] as { readonly effort: string; readonly description?: string }[], default_effort: null as string | null }
    const detail = await this.call(machineId, 'hub.models.options', { profile, ...(model === undefined ? {} : { model }) }, requestedBy)
    if (detail.state !== 'accepted') throw refusal(detail)
    const models = mapRecords(detail.result.models, MAX_LIST, r => { const id = shortText(r.id), label = shortText(r.label); return id === undefined ? undefined : { id, ...(label === undefined ? {} : { label }) } })
    const efforts = mapRecords(detail.result.efforts, 50, r => { const effort = shortText(r.effort, 64), desc = shortText(r.description, 300); return effort === undefined ? undefined : { effort, ...(desc === undefined ? {} : { description: desc }) } })
    const chosen = shortText(detail.result.model)
    return { profiles, models, ...(chosen === undefined ? {} : { model: chosen }), efforts, default_effort: shortText(detail.result.default_effort, 64) ?? null }
  }

  private async optionsHandler(context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    requireSignedInUser(context, 'only a signed-in person can use the supervisor settings')
    exactKeys(params, ['machine_id', 'profile', 'model'])
    if (!isOwner(context)) throw new HubProtocolError('forbidden', "only the Hub owner can choose Xerxes's model")
    const machineId = readId(params.machine_id, 'machine_id')
    const profile = params.profile === undefined ? undefined : field(params.profile, 'profile', 200)
    const model = params.model === undefined ? undefined : field(params.model, 'model', 200)
    if (model !== undefined && profile === undefined) throw new HubProtocolError('invalid_request', 'model needs a profile')
    this.machine(machineId)
    const found = await this.fetchOptions(machineId, profile, model, context.principal.id)
    return { machine_id: machineId, profiles: found.profiles, ...(profile === undefined ? {} : { profile }), models: found.models, ...('model' in found && found.model !== undefined ? { model: found.model } : {}), efforts: found.efforts, default_effort: found.default_effort }
  }

  private async setHandler(context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): Promise<Record<string, unknown>> {
    requireSignedInUser(context, 'only a signed-in person can use the supervisor settings')
    exactKeys(params, ['machine_id', 'profile', 'model', 'effort'])
    const hash = sha256Hex(canonicalJson({ machine_id: params.machine_id ?? null, profile: params.profile ?? null, model: params.model ?? null, effort: params.effort ?? null }))
    const record = (decision: 'allowed' | 'denied', outcome: HubAuditInput['outcome']): HubAuditInput => ({ actor: context.actor, action: 'supervisor.config.set', requestHash: hash, decision, outcome })
    if (!isOwner(context)) { await this.options.audit(record('denied', 'rejected')).catch(e => this.options.onError?.(e, 'audit denial')); throw new HubProtocolError('forbidden', "only the Hub owner can choose Xerxes's model") }
    const choice: SupervisorModelChoice = { machineId: readId(params.machine_id, 'machine_id'), profile: field(params.profile, 'profile', 200), model: field(params.model, 'model', 200), effort: params.effort === undefined || params.effort === null ? null : field(params.effort, 'effort', 64) }
    this.machine(choice.machineId)
    const offered = await this.fetchOptions(choice.machineId, choice.profile, choice.model, context.principal.id)
    if (!offered.models.some(r => r.id === choice.model)) throw new HubProtocolError('invalid_request', `${choice.profile} does not offer the model ${JSON.stringify(clipText(choice.model, 80))}`)
    if (choice.effort !== null && !offered.efforts.some(r => r.effort === choice.effort)) throw new HubProtocolError('invalid_request', `${JSON.stringify(choice.effort)} is not a thinking effort ${choice.model} offers`)
    try { await this.options.audit(record('allowed', 'n/a')) } catch (e) { this.options.onError?.(e, 'audit supervisor model'); throw new HubProtocolError('unavailable', 'the audit log is unavailable; the model was not changed') }
    this.current = this.store.set(choice, context.principal.id, this.clock())
    await this.options.audit(record('allowed', 'accepted')).catch(e => this.options.onError?.(e, 'audit supervisor model outcome'))
    this.options.broadcast?.(r => this.view(isOwner(r)))
    return this.view(true)
  }

  private machine(id: string): PoolMachine {
    const m = this.options.machines.machines().find(r => r.id === id)
    if (m === undefined) throw new HubProtocolError('not_found', 'unknown machine')
    return m
  }
}

function parseCompletion(result: Readonly<Record<string, unknown>>): SupervisorModelResponse {
  const text = typeof result.text === 'string' ? result.text : '', toolCalls: ToolCall[] = []
  if (Array.isArray(result.tool_calls)) {
    for (const row of result.tool_calls) {
      if (!isRecord(row) || typeof row.id !== 'string' || !row.id || typeof row.name !== 'string' || !row.name) throw new Error('the machine returned a malformed tool call')
      let args
      try { args = parseToolArguments(typeof row.arguments === 'string' ? row.arguments : undefined) } catch { throw new Error('the machine returned tool arguments that are not a JSON object') }
      toolCalls.push({ id: row.id, type: 'function', function: { name: row.name, arguments: args } })
    }
  }
  const u = isRecord(result.usage) ? result.usage : undefined
  const cnt = (v: unknown): number => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0)
  return {
    text, toolCalls, ...(u === undefined ? {} : { usage: { inputTokens: cnt(u.input_tokens), outputTokens: cnt(u.output_tokens) } }),
    ...(typeof result.finish_reason === 'string' ? { finishReason: result.finish_reason } : {}),
    ...(typeof result.refusal === 'string' ? { refusal: result.refusal } : {}),
    ...(typeof result.answered_by === 'string' ? { answeredBy: result.answered_by } : {}),
  }
}
