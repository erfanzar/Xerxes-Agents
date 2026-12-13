// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CronJob, JobStore, nextFireAt } from '../../cron/index.js'
import { ValidationError } from '../../core/errors.js'
import { ToolRegistry, type ToolExecutionContext } from '../../executors/toolRegistry.js'
import { checkUrl, checkUrlDns, type UrlSafetyOptions } from '../../security/urlSafety.js'
import type { JsonObject, ToolDefinition } from '../../types/toolCalls.js'
import { optionalString, requiredString } from '../inputs.js'
import { sStr, toolDef } from '../schemaKit.js'

const MAX_REMOTE_RESPONSE_CHARS = 8_000
const MAX_CRON_PROMPT_CHARS = 4_000
const CRON_ID_GENERATION_ATTEMPTS = 3

export interface RemoteTriggerEndpoint {
  readonly headers?: Readonly<Record<string, string>>; readonly method?: 'POST' | 'PUT'
  readonly name: string; readonly url: string
}
export interface RemoteTriggerResponse { readonly ok: boolean; readonly status: number; text(): Promise<string> }
export type RemoteTriggerFetch = (url: string, init: RequestInit) => Promise<RemoteTriggerResponse>
export interface RemoteTriggerRegistryOptions { readonly fetcher?: RemoteTriggerFetch; readonly urlSafety?: UrlSafetyOptions }

export class RemoteTriggerRegistry {
  private readonly endpoints = new Map<string, RemoteTriggerEndpoint>()
  private readonly fetcher: RemoteTriggerFetch
  private readonly urlSafety: UrlSafetyOptions

  constructor(options: RemoteTriggerRegistryOptions = {}) {
    this.fetcher = options.fetcher ?? ((url, init) => fetch(url, init))
    this.urlSafety = options.urlSafety ?? {}
  }

  register(endpoint: RemoteTriggerEndpoint): void {
    const name = endpoint.name.trim()
    if (!name) throw new ValidationError('trigger_name', 'must not be empty')
    const safety = checkUrl(endpoint.url, this.urlSafety)
    if (!safety.allowed) throw new ValidationError('url', `is not allowed: ${safety.reason}`, endpoint.url)
    this.endpoints.set(name, Object.freeze({
      name, url: endpoint.url, method: endpoint.method ?? 'POST',
      ...(endpoint.headers === undefined ? {} : { headers: Object.freeze({ ...endpoint.headers }) }),
    }))
  }

  names(): readonly string[] { return Object.freeze([...this.endpoints.keys()].sort()) }

  async trigger(name: string, payload: string, signal?: AbortSignal): Promise<Record<string, unknown>> {
    const endpoint = this.endpoints.get(name)
    if (endpoint === undefined) {
      const known = this.names()
      throw new ValidationError('trigger_name', known.length ? `is not configured; available triggers: ${known.join(', ')}` : 'is not configured and no triggers are attached', name)
    }
    const safety = await checkUrlDns(endpoint.url, this.urlSafety)
    if (!safety.allowed) throw new ValidationError('url', `is not allowed: ${safety.reason}`, endpoint.url)
    const response = await this.fetcher(endpoint.url, {
      method: endpoint.method ?? 'POST',
      headers: { 'content-type': 'text/plain; charset=utf-8', ...endpoint.headers },
      body: payload, redirect: 'error', ...(signal === undefined ? {} : { signal }),
    })
    return { name, status: response.status, ok: response.ok, response: (await response.text()).slice(0, MAX_REMOTE_RESPONSE_CHARS) }
  }
}

export interface ClaudeRemoteToolsOptions { readonly cronStore?: JobStore; readonly remoteTriggers?: RemoteTriggerRegistry }

export const CLAUDE_REMOTE_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  toolDef('RemoteTriggerTool', 'Send a payload to a named, explicitly configured remote trigger endpoint.', {
    trigger_name: sStr('Configured remote trigger name.'), payload: sStr('Payload sent to the endpoint.'),
  }, ['trigger_name']),
  toolDef('ScheduleCronTool', 'Persist a cron-triggered agent prompt in the attached scheduler store. Requires explicit user approval; job ids are generated server-side.', {
    schedule: sStr('Five-field UTC cron schedule.'),
    prompt: sStr(`Agent prompt to run on each occurrence (at most ${MAX_CRON_PROMPT_CHARS} characters).`),
    name: sStr('Optional human-readable label stored as job metadata; the durable job id is always generated server-side.'),
  }, ['schedule', 'prompt']),
]

export function registerClaudeRemoteTools(registry: ToolRegistry, options: ClaudeRemoteToolsOptions, agentId = 'default'): readonly ToolDefinition[] {
  const adapter = new ClaudeRemoteTools(options)
  for (const tool of CLAUDE_REMOTE_TOOL_DEFINITIONS) {
    registry.replace(tool, (inputs, context, signal) => adapter.execute(tool.function.name, inputs, context, signal), agentId)
  }
  return CLAUDE_REMOTE_TOOL_DEFINITIONS
}

export class ClaudeRemoteTools {
  constructor(private readonly options: ClaudeRemoteToolsOptions) {}

  async execute(name: string, inputs: JsonObject, _context: ToolExecutionContext, signal?: AbortSignal): Promise<unknown> {
    if (name === 'RemoteTriggerTool') {
      if (this.options.remoteTriggers === undefined) throw new ValidationError('RemoteTriggerTool', 'requires an attached RemoteTriggerRegistry')
      return this.options.remoteTriggers.trigger(requiredString(inputs, 'trigger_name'), optionalString(inputs, 'payload') ?? '', signal)
    }
    if (name !== 'ScheduleCronTool') throw new ValidationError('tool', 'is not handled by ClaudeRemoteTools', name)
    const store = this.options.cronStore
    if (store === undefined) throw new ValidationError('ScheduleCronTool', 'requires an attached persistent JobStore')
    const schedule = requiredString(inputs, 'schedule')
    const prompt = requiredString(inputs, 'prompt')
    if (prompt.length > MAX_CRON_PROMPT_CHARS) throw new ValidationError('prompt', `must be at most ${MAX_CRON_PROMPT_CHARS} characters`, prompt.slice(0, 80))
    const label = optionalString(inputs, 'name')?.trim()
    let id: string | undefined
    for (let i = 0; i < CRON_ID_GENERATION_ATTEMPTS && id === undefined; i += 1) {
      const candidate = store.newId()
      if (store.get(candidate) === undefined) id = candidate
    }
    if (id === undefined) throw new ValidationError('ScheduleCronTool', 'could not mint a collision-free cron job id')
    const job = new CronJob({ id, prompt, schedule, nextRunAt: nextFireAt(schedule).toISOString(), ...(label === undefined ? {} : { metadata: { name: label } }) })
    store.add(job)
    return { id: job.id, name: label ?? null, schedule: job.schedule, prompt: job.prompt, next_run_at: job.nextRunAt ?? null, paused: job.paused }
  }
}
