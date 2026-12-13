// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ClientError, ConfigurationError, ValidationError } from '../core/errors.js'
import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import { isJsonObject, type JsonObject, type JsonValue, type ToolDefinition } from '../types/toolCalls.js'
import { optionalInteger, optionalString, requiredString } from './inputs.js'
import { sInt, sRec, sStr, toolDef } from './schemaKit.js'

const DEFAULT_ENTITY_LIMIT = 200, DEFAULT_TIMEOUT_MS = 15_000, MAX_ENTITY_LIMIT = 1_000, MAX_TIMEOUT_MS = 300_000
const DOMAIN_PATTERN = /^[a-z0-9_]+$/, ENTITY_ID_PATTERN = /^[a-z0-9_]+(?:\.[a-z0-9_]+)+$/

export type HomeAssistantFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
export interface HomeAssistantClientOptions {
  readonly allowUnauthenticated?: boolean; readonly baseUrl: string; readonly fetchImplementation?: HomeAssistantFetch
  readonly timeoutMs?: number; readonly token?: string
}
export interface HomeAssistantToolsOptions {
  readonly client?: HomeAssistantClient; readonly resolveClient?: (context: ToolExecutionContext) => HomeAssistantClient | undefined
}

/** Safe typed error that never includes response bodies or credential values. */
export class HomeAssistantRequestError extends ClientError {
  readonly status: number | undefined
  constructor(message: string, status: number | undefined = undefined, cause: unknown = undefined) {
    super('home_assistant', message, cause, status === undefined ? {} : { status })
    this.status = status
  }
}

/** Small REST client for a single configured Home Assistant installation. */
export class HomeAssistantClient {
  private readonly allowUnauthenticated: boolean
  private readonly baseUrl: URL
  private readonly fetchImplementation: HomeAssistantFetch
  private readonly timeoutMs: number
  private readonly token: string

  constructor(options: HomeAssistantClientOptions) {
    this.allowUnauthenticated = options.allowUnauthenticated ?? false
    this.baseUrl = normalizeBaseUrl(options.baseUrl)
    this.fetchImplementation = options.fetchImplementation ?? fetch
    const timeout = options.timeoutMs ?? DEFAULT_TIMEOUT_MS
    if (!Number.isInteger(timeout) || timeout < 1 || timeout > MAX_TIMEOUT_MS) {
      throw new ConfigurationError('homeAssistant.timeoutMs', `must be an integer between 1 and ${MAX_TIMEOUT_MS}`)
    }
    this.timeoutMs = timeout
    this.token = options.token?.trim() ?? ''
    if (this.token.includes('\n') || this.token.includes('\r')) throw new ConfigurationError('homeAssistant.token', 'must not contain line breaks')
    if (!this.token && !this.allowUnauthenticated) {
      throw new ConfigurationError('homeAssistant.token', 'must be supplied explicitly; set allowUnauthenticated only for an intentionally unauthenticated gateway')
    }
  }

  async listStates(signal?: AbortSignal): Promise<readonly JsonObject[]> { return requiredObjectArray(await this.requestJson('GET', 'api/states', undefined, signal), 'states') }
  async listServices(signal?: AbortSignal): Promise<readonly JsonObject[]> { return requiredObjectArray(await this.requestJson('GET', 'api/services', undefined, signal), 'services') }

  async getState(entityId: string, signal?: AbortSignal): Promise<JsonObject | undefined> {
    try {
      const response = await this.requestJson('GET', `api/states/${encodeURIComponent(homeAssistantEntityId(entityId))}`, undefined, signal)
      if (response === undefined) throw new HomeAssistantRequestError('Home Assistant returned an empty state response')
      if (!isJsonObject(response)) throw new HomeAssistantRequestError('Home Assistant returned a malformed state response')
      return response
    } catch (error) {
      if (error instanceof HomeAssistantRequestError && error.status === 404) return undefined
      throw error
    }
  }

  async callService(domain: string, service: string, data: JsonObject = {}, signal?: AbortSignal): Promise<readonly JsonObject[]> {
    const path = `api/services/${encodeURIComponent(homeAssistantDomain(domain, 'domain'))}/${encodeURIComponent(homeAssistantDomain(service, 'service'))}`
    const response = await this.requestJson('POST', path, data, signal)
    return response === undefined ? [] : requiredObjectArray(response, 'service response')
  }

  private async requestJson(method: 'GET' | 'POST', path: string, body: JsonObject | undefined, signal: AbortSignal | undefined): Promise<JsonValue | undefined> {
    const headers: Record<string, string> = { Accept: 'application/json', ...(body === undefined ? {} : { 'Content-Type': 'application/json' }), ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}) }
    const timeout = AbortSignal.timeout(this.timeoutMs)
    const init: RequestInit = { headers, method, signal: signal === undefined ? timeout : AbortSignal.any([signal, timeout]), ...(body === undefined ? {} : { body: JSON.stringify(body) }) }
    const normalized = path.replace(/^\/+/, '')
    if (!normalized || normalized.includes('?') || normalized.includes('#')) throw new ValidationError('homeAssistant.path', 'must be a non-empty relative API path', path)
    let response: Response
    try { response = await this.fetchImplementation(new URL(normalized, this.baseUrl), init) }
    catch (error) { throw new HomeAssistantRequestError('could not reach the configured Home Assistant instance', undefined, error) }
    if (!response.ok) throw new HomeAssistantRequestError(`Home Assistant request failed with HTTP ${response.status}`, response.status)
    let text: string
    try { text = await response.text() }
    catch (error) { throw new HomeAssistantRequestError('could not read the Home Assistant response', response.status, error) }
    if (!text.trim()) return undefined
    try {
      const parsed: unknown = JSON.parse(text)
      if (!isJsonValue(parsed)) throw new Error('response was not JSON-serializable')
      return parsed
    } catch (error) {
      throw new HomeAssistantRequestError('Home Assistant returned invalid JSON', response.status, error)
    }
  }
}

export const HA_LIST_ENTITIES_DEFINITION: ToolDefinition = toolDef('ha_list_entities', 'List Home Assistant entity states, optionally filtered by domain and area.', {
  area: sStr('Optional Home Assistant area ID or area name.'), domain: sStr('Optional entity domain, such as light or switch.'),
  limit: sInt(undefined, { minimum: 1, maximum: MAX_ENTITY_LIMIT, default: DEFAULT_ENTITY_LIMIT }),
})
export const HA_LIST_SERVICES_DEFINITION: ToolDefinition = toolDef('ha_list_services', 'List Home Assistant service domains, optionally limited to one domain.', { domain: sStr('Optional service domain, such as light.') })
export const HA_GET_STATE_DEFINITION: ToolDefinition = toolDef('ha_get_state', 'Get the current state, attributes, and timestamps for one Home Assistant entity.', { entity_id: sStr('Entity ID, such as light.living_room.') }, ['entity_id'])
export const HA_CALL_SERVICE_DEFINITION: ToolDefinition = toolDef('ha_call_service', 'Call an explicitly configured Home Assistant service.', {
  data: sRec('JSON service data, for example an entity_id.'), domain: sStr('Service domain, such as light.'), service: sStr('Service name, such as turn_on.'),
}, ['domain', 'service'])
export const HOME_ASSISTANT_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  HA_LIST_ENTITIES_DEFINITION, HA_LIST_SERVICES_DEFINITION, HA_GET_STATE_DEFINITION, HA_CALL_SERVICE_DEFINITION,
]

type HaHandler = (inputs: JsonObject, client: HomeAssistantClient, signal?: AbortSignal) => Promise<JsonObject>
const HA_HANDLERS: readonly (readonly [ToolDefinition, HaHandler])[] = [
  [HA_LIST_ENTITIES_DEFINITION, listHomeAssistantEntities], [HA_LIST_SERVICES_DEFINITION, listHomeAssistantServices],
  [HA_GET_STATE_DEFINITION, getHomeAssistantState], [HA_CALL_SERVICE_DEFINITION, callHomeAssistantService],
]

/** Register Home Assistant tools only after the host supplies an explicit client or resolver. */
export function registerHomeAssistantTools(registry: ToolRegistry, options: HomeAssistantToolsOptions): void {
  if (!options.client && !options.resolveClient) throw new ConfigurationError('homeAssistant.client', 'must be supplied when registering Home Assistant tools')
  for (const [def, handler] of HA_HANDLERS) {
    registry.register(def, (inputs, context, signal) => {
      const client = options.resolveClient?.(context) ?? options.client
      if (!client) throw new ConfigurationError('homeAssistant.client', 'is not configured for this tool context')
      return handler(inputs, client, signal)
    })
  }
}

export async function listHomeAssistantEntities(inputs: JsonObject, client: HomeAssistantClient, signal?: AbortSignal): Promise<JsonObject> {
  const domain = optionalDomain(inputs, 'domain'), area = optionalArea(inputs, 'area'), limit = optionalInteger(inputs, 'limit', DEFAULT_ENTITY_LIMIT)
  if (limit < 1 || limit > MAX_ENTITY_LIMIT) throw new ValidationError('limit', `must be between 1 and ${MAX_ENTITY_LIMIT}`, limit)
  try {
    const entities = (await client.listStates(signal)).filter(s => stateMatches(s, domain, area)).slice(0, limit).map(stateSummary)
    return { count: entities.length, entities }
  } catch (error) { return { count: 0, entities: [], error: toolErrorCode(error) } }
}

export async function listHomeAssistantServices(inputs: JsonObject, client: HomeAssistantClient, signal?: AbortSignal): Promise<JsonObject> {
  const domain = optionalDomain(inputs, 'domain')
  try {
    const catalog = await client.listServices(signal)
    return { domains: domain === undefined ? [...catalog] : catalog.filter(entry => entry.domain === domain) }
  } catch (error) { return { domains: [], error: toolErrorCode(error) } }
}

export async function getHomeAssistantState(inputs: JsonObject, client: HomeAssistantClient, signal?: AbortSignal): Promise<JsonObject> {
  const entityId = homeAssistantEntityId(requiredString(inputs, 'entity_id'))
  try {
    const state = await client.getState(entityId, signal)
    if (!state || typeof state.entity_id !== 'string') return { entity_id: entityId, error: 'not_found' }
    return { ...stateSummary(state), last_changed: typeof state.last_changed === 'string' ? state.last_changed : '', last_updated: typeof state.last_updated === 'string' ? state.last_updated : '' }
  } catch (error) { return { entity_id: entityId, error: toolErrorCode(error) } }
}

export async function callHomeAssistantService(inputs: JsonObject, client: HomeAssistantClient, signal?: AbortSignal): Promise<JsonObject> {
  const domain = homeAssistantDomain(requiredString(inputs, 'domain'), 'domain'), service = homeAssistantDomain(requiredString(inputs, 'service'), 'service')
  if (inputs.data !== undefined && !isJsonObject(inputs.data)) throw new ValidationError('data', 'must be a JSON object', inputs.data)
  try { return { changed: [...await client.callService(domain, service, inputs.data ?? {}, signal)], domain, ok: true, service } }
  catch (error) { return { domain, error: toolErrorCode(error), ok: false, service } }
}

export const filterHomeAssistantEntities = (states: readonly JsonObject[], domain: string | undefined = undefined, area: string | undefined = undefined): JsonObject[] =>
  states.filter(state => stateMatches(state, domain, area))

function stateMatches(state: JsonObject, domain: string | undefined, area: string | undefined): boolean {
  const entityId = typeof state.entity_id === 'string' ? state.entity_id : ''
  if (domain !== undefined && !entityId.startsWith(`${domain}.`)) return false
  if (area === undefined) return true
  const attrs = isJsonObject(state.attributes) ? state.attributes : {}
  return attrs.area_id === area || attrs.area === area
}

const stateSummary = (s: JsonObject): JsonObject => ({ attributes: isJsonObject(s.attributes) ? s.attributes : {}, entity_id: typeof s.entity_id === 'string' ? s.entity_id : null, state: typeof s.state === 'string' ? s.state : null })
const optionalDomain = (inputs: JsonObject, field: string): string | undefined => { const v = optionalString(inputs, field); return v === undefined ? undefined : homeAssistantDomain(v, field) }
function optionalArea(inputs: JsonObject, field: string): string | undefined {
  const v = optionalString(inputs, field)
  if (v === undefined) return undefined
  const s = v.trim()
  if (!s) throw new ValidationError(field, 'must be a non-empty string when supplied', v)
  return s
}
function homeAssistantEntityId(v: string): string { const s = v.trim(); if (!ENTITY_ID_PATTERN.test(s)) throw new ValidationError('entity_id', 'must be a valid Home Assistant entity ID', v); return s }
function homeAssistantDomain(v: string, field: string): string { const s = v.trim(); if (!DOMAIN_PATTERN.test(s)) throw new ValidationError(field, 'must contain only lowercase letters, digits, and underscores', v); return s }

function normalizeBaseUrl(value: string): URL {
  let parsed: URL
  try { parsed = new URL(value) } catch (error) { throw new ConfigurationError('homeAssistant.baseUrl', 'must be an absolute HTTP(S) URL', { cause: error }) }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new ConfigurationError('homeAssistant.baseUrl', 'must use HTTP or HTTPS')
  if (parsed.username || parsed.password) throw new ConfigurationError('homeAssistant.baseUrl', 'must not embed credentials')
  if (parsed.search || parsed.hash) throw new ConfigurationError('homeAssistant.baseUrl', 'must not include a query string or fragment')
  if (!parsed.pathname.endsWith('/')) parsed.pathname += '/'
  return parsed
}

function requiredObjectArray(value: JsonValue | undefined, field: string): JsonObject[] {
  if (!Array.isArray(value) || !value.every(isJsonObject)) throw new HomeAssistantRequestError(`Home Assistant returned a malformed ${field} response`)
  return value as JsonObject[]
}

function isJsonValue(v: unknown): v is JsonValue {
  if (v === null || typeof v === 'boolean' || typeof v === 'number' || typeof v === 'string') return true
  if (Array.isArray(v)) return v.every(isJsonValue)
  return isJsonObject(v) && Object.values(v).every(isJsonValue)
}

function toolErrorCode(error: unknown): string {
  if (error instanceof ConfigurationError) return 'not_configured'
  if (error instanceof HomeAssistantRequestError) return error.status === 401 || error.status === 403 ? 'unauthorized' : error.status === 404 ? 'not_found' : 'request_failed'
  return 'request_failed'
}
