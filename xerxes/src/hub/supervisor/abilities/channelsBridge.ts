// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { redactString } from '../../../security/redact.js'
import { SupervisorDenied } from '../actions.js'
import { clipText, sha256Hex } from './storeUtils.js'

export const SUPPORTED_CHANNEL_TYPES = [
  'telegram', 'discord', 'whatsapp', 'signal', 'email', 'slack', 'imessage', 'webhook',
  'matrix', 'mattermost', 'sms', 'feishu', 'dingtalk', 'wecom', 'bluebubbles', 'homeassistant',
] as const

export type ChannelDeliveryMode = 'auto' | 'draft'
export interface ApprovedChannelDestination {
  readonly id: string; readonly channel: string; readonly label: string; readonly mode: ChannelDeliveryMode; readonly target: string
}
export interface ChannelDispatchResult { readonly state: 'sent' | 'drafted'; readonly deliveryId?: string }
export interface ChannelDispatchPort {
  listApproved(ownerId: string): readonly ApprovedChannelDestination[]
  send(ownerId: string, destId: string, text: string, idempotencyKey: string, signal?: AbortSignal): Promise<ChannelDispatchResult>
}
export interface SanitizedChannelDestination { readonly id: string; readonly channel: string; readonly label: string; readonly mode: ChannelDeliveryMode }
export interface DispatchChannelMessageInput { readonly ownerId: string; readonly destinationId: string; readonly text: string; readonly causalId: string; readonly signal?: AbortSignal }
export interface DispatchChannelMessageResult { readonly state: 'sent' | 'drafted'; readonly destination_id: string; readonly delivery_id?: string }
export interface SupervisorChannelsBridgeOptions { readonly port: ChannelDispatchPort; readonly isOwner?: (ownerId: string) => boolean }

const SAFE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$/
const SAFE_CHANNEL_RE = /^[a-z][a-z0-9_-]{0,31}$/

function reqId(value: string, label: string, max: number): string {
  const t = value.trim()
  if (t === '' || t.length > max || /[\0\r\n]/.test(t)) throw new Error(`${label} must be a non-empty string of at most ${max} characters`)
  return t
}

/** Deterministic SHA-256 idempotency key derived from `[causalId, destinationId, text]`. */
export function computeChannelIdempotencyKey(causalId: string, destinationId: string, text: string): string {
  return sha256Hex(JSON.stringify([causalId, destinationId, text]))
}

/** Returns sanitized approved channel destinations for `ownerId`, omitting raw targets and credentials. */
export function listApprovedChannels(port: ChannelDispatchPort, ownerId: string): readonly SanitizedChannelDestination[] {
  const owner = reqId(ownerId, 'ownerId', 200)
  let raw: readonly ApprovedChannelDestination[]
  try { raw = port.listApproved(owner) } catch { throw new Error('Approved channel destinations are unavailable.') }
  const seen = new Set<string>(), out: SanitizedChannelDestination[] = []
  for (const d of raw) {
    if (out.length >= 100) break
    const ch = d.channel.trim().toLowerCase()
    if (!SAFE_ID_RE.test(d.id) || d.id.length > 128 || !SAFE_CHANNEL_RE.test(ch) || (d.mode !== 'auto' && d.mode !== 'draft')
      || typeof d.target !== 'string' || d.target.trim() === '' || seen.has(d.id)) continue
    seen.add(d.id)
    out.push({ id: d.id, channel: ch, label: clipText(d.label || d.id, 120, true), mode: d.mode })
  }
  return out
}

/** Validates bounds, strips secrets, checks destination approval, and dispatches once without retrying failures. */
export async function dispatchChannelMessage(port: ChannelDispatchPort, input: DispatchChannelMessageInput): Promise<DispatchChannelMessageResult> {
  const ownerId = reqId(input.ownerId, 'ownerId', 200)
  const destinationId = reqId(input.destinationId, 'destinationId', 128)
  const causalId = reqId(input.causalId, 'causalId', 200)
  if (!SAFE_ID_RE.test(destinationId)) throw new Error('destinationId contains invalid characters')
  if (typeof input.text !== 'string') throw new Error('Message text must be a string')
  const trimmed = input.text.trim()
  if (trimmed.length < 1 || trimmed.length > 4000) throw new Error('Message text must contain 1..4000 characters')
  if (input.text.includes('\0')) throw new Error('Message text must not contain null bytes')
  input.signal?.throwIfAborted()
  const dest = listApprovedChannels(port, ownerId).find(item => item.id === destinationId)
  if (dest === undefined) throw new Error(`Destination '${destinationId}' is not an approved channel destination for this owner`)
  const redacted = redactString(input.text).trim()
  if (redacted.length < 1 || redacted.length > 4000) throw new Error('Redacted message text must contain 1..4000 characters')
  const key = computeChannelIdempotencyKey(causalId, dest.id, redacted)
  input.signal?.throwIfAborted()
  let outcome: ChannelDispatchResult
  try { outcome = await port.send(ownerId, dest.id, redacted, key, input.signal) } catch {
    throw new Error('Channel delivery outcome is uncertain. Check the channel panel before trying again; XERXES will not retry automatically.')
  }
  const deliveryId = typeof outcome.deliveryId === 'string'
    ? (redactString(outcome.deliveryId).replace(/[\0\r\n]/g, '').trim().slice(0, 200) || undefined)
    : undefined
  return { state: outcome.state === 'sent' ? 'sent' : 'drafted', destination_id: dest.id, ...(deliveryId === undefined ? {} : { delivery_id: deliveryId }) }
}

/** Fail-closed omnichannel executive dispatch bridge for the Superagent. */
export class SupervisorChannelsBridge {
  constructor(private readonly options: SupervisorChannelsBridgeOptions) {}
  private assertOwner(ownerId: string): void {
    if (this.options.isOwner !== undefined && !this.options.isOwner(ownerId)) throw new SupervisorDenied('Channel dispatch requires the current Hub owner.')
  }
  listApproved(ownerId: string): readonly SanitizedChannelDestination[] { this.assertOwner(ownerId); return listApprovedChannels(this.options.port, ownerId) }
  async dispatch(input: DispatchChannelMessageInput): Promise<DispatchChannelMessageResult> {
    this.assertOwner(input.ownerId); return await dispatchChannelMessage(this.options.port, input)
  }
}
