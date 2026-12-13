// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ToolRegistry, type ToolExecutionContext } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalString, optionalStringArray, requiredString } from './inputs.js'
import { sArr, sStr, toolDef } from './schemaKit.js'

export interface OutboundMessagePayload { readonly files: readonly string[]; readonly replyTo?: string; readonly text: string }
export type OutboundMessageHandler = (platform: string, recipient: string, payload: OutboundMessagePayload, context?: ToolExecutionContext) => JsonObject | Promise<JsonObject>

export class OutboundMessageRegistry {
  private readonly handlers = new Map<string, OutboundMessageHandler>()
  register(platform: string, handler: OutboundMessageHandler): void { this.handlers.set(normalizePlatform(platform), handler) }
  registeredPlatforms(): string[] { return [...this.handlers.keys()].sort((a, b) => a.localeCompare(b)) }
  async send(platform: string, recipient: string, payload: OutboundMessagePayload, context?: ToolExecutionContext): Promise<JsonObject> {
    const normalized = normalizePlatform(platform), handler = this.handlers.get(normalized)
    return handler ? handler(normalized, recipient, payload, context) : { ok: false, error: 'unknown platform: ' + platform }
  }
}

export const defaultOutboundMessageRegistry = new OutboundMessageRegistry()
export const registerOutboundPlatform = (platform: string, handler: OutboundMessageHandler): void => defaultOutboundMessageRegistry.register(platform, handler)

export async function sendMessage(
  options: { readonly files?: readonly string[]; readonly platform: string; readonly recipient: string; readonly replyTo?: string; readonly text?: string },
  registry: OutboundMessageRegistry = defaultOutboundMessageRegistry, context?: ToolExecutionContext,
): Promise<JsonObject> {
  const platform = options.platform.trim(), recipient = options.recipient.trim(), text = options.text ?? '', files = [...(options.files ?? [])]
  if (!platform) return { ok: false, error: 'platform required' }
  if (!recipient) return { ok: false, error: 'recipient required' }
  if (!text && files.length === 0) return { ok: false, error: 'text or files required' }
  const replyTo = options.replyTo?.trim()
  return registry.send(platform, recipient, { files, text, ...(replyTo ? { replyTo } : {}) }, context)
}

export const SEND_MESSAGE_DEFINITION: ToolDefinition = toolDef('send_message', 'Send a text message and/or attachment path through a configured channel platform.', {
  platform: sStr(), recipient: sStr(), text: sStr(undefined, { default: '' }), files: sArr(sStr()), reply_to: sStr(),
}, ['platform', 'recipient'])

export interface SendMessageToolOptions { readonly registry?: OutboundMessageRegistry }

export function registerSendMessageTool(registry: ToolRegistry, options: SendMessageToolOptions = {}): void {
  const dispatcher = options.registry ?? defaultOutboundMessageRegistry
  registry.register(SEND_MESSAGE_DEFINITION, (inputs, context) => {
    const replyTo = optionalString(inputs, 'reply_to')
    return sendMessage({ platform: requiredString(inputs, 'platform'), recipient: requiredString(inputs, 'recipient'), text: optionalString(inputs, 'text') ?? '', files: optionalStringArray(inputs, 'files'), ...(replyTo === undefined ? {} : { replyTo }) }, dispatcher, context)
  })
}

function normalizePlatform(platform: string): string {
  const normalized = platform.trim().toLowerCase()
  if (!normalized) throw new Error('platform required')
  return normalized
}
