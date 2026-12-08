// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

import { redactString } from '../../../security/redact.js'
import { SupervisorDenied } from '../actions.js'

export const SUPPORTED_CHANNEL_TYPES = [
  'telegram',
  'discord',
  'whatsapp',
  'signal',
  'email',
  'slack',
  'imessage',
  'webhook',
  'matrix',
  'mattermost',
  'sms',
  'feishu',
  'dingtalk',
  'wecom',
  'bluebubbles',
  'homeassistant',
] as const

export type ChannelDeliveryMode = 'auto' | 'draft'

export interface ApprovedChannelDestination {
  readonly id: string
  readonly channel: string
  readonly label: string
  readonly mode: ChannelDeliveryMode
  readonly target: string
}

export interface ChannelDispatchResult {
  readonly state: 'sent' | 'drafted'
  readonly deliveryId?: string
}

export interface ChannelDispatchPort {
  listApproved(ownerId: string): readonly ApprovedChannelDestination[]
  send(
    ownerId: string,
    destId: string,
    text: string,
    idempotencyKey: string,
    signal?: AbortSignal,
  ): Promise<ChannelDispatchResult>
}

/**
 * Model-visible destination summary.
 * Intentionally omits raw `target`, credentials, tokens, and any incoming channel text.
 */
export interface SanitizedChannelDestination {
  readonly id: string
  readonly channel: string
  readonly label: string
  readonly mode: ChannelDeliveryMode
}

export interface DispatchChannelMessageInput {
  readonly ownerId: string
  readonly destinationId: string
  readonly text: string
  readonly causalId: string
  readonly signal?: AbortSignal
}

export interface DispatchChannelMessageResult {
  readonly state: 'sent' | 'drafted'
  readonly destination_id: string
  readonly delivery_id?: string
}

const MAX_OWNER_ID_LENGTH = 200
const MAX_DEST_ID_LENGTH = 128
const MAX_CAUSAL_ID_LENGTH = 200
const MAX_LABEL_LENGTH = 120
const MAX_DELIVERY_ID_LENGTH = 200
const MAX_MESSAGE_LENGTH = 4000
const MAX_APPROVED_DESTINATIONS = 100

const SAFE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$/
const SAFE_CHANNEL_RE = /^[a-z][a-z0-9_-]{0,31}$/

function requireBoundedId(value: string, label: string, maxLength: number): string {
  const trimmed = value.trim()
  if (trimmed === '' || trimmed.length > maxLength || /[\0\r\n]/.test(trimmed)) {
    throw new Error(`${label} must be a non-empty string of at most ${maxLength} characters`)
  }
  return trimmed
}

function sanitizeLabel(label: string): string {
  const cleaned = redactString(label).replace(/[\0\r\n\t]+/g, ' ').replace(/\s+/g, ' ').trim()
  return cleaned.length <= MAX_LABEL_LENGTH ? cleaned : `${cleaned.slice(0, MAX_LABEL_LENGTH - 1)}…`
}

function sanitizeDeliveryId(value: string | undefined): string | undefined {
  if (typeof value !== 'string') return undefined
  const cleaned = redactString(value).replace(/[\0\r\n]/g, '').trim()
  if (cleaned === '') return undefined
  return cleaned.slice(0, MAX_DELIVERY_ID_LENGTH)
}

function isValidDestination(dest: ApprovedChannelDestination): boolean {
  if (!SAFE_ID_RE.test(dest.id) || dest.id.length > MAX_DEST_ID_LENGTH) return false
  const channel = dest.channel.trim().toLowerCase()
  if (!SAFE_CHANNEL_RE.test(channel)) return false
  if (dest.mode !== 'auto' && dest.mode !== 'draft') return false
  if (typeof dest.target !== 'string' || dest.target.trim() === '') return false
  return true
}

/** Deterministic SHA-256 idempotency key derived from `[causalId, destinationId, text]`. */
export function computeChannelIdempotencyKey(causalId: string, destinationId: string, text: string): string {
  return createHash('sha256').update(JSON.stringify([causalId, destinationId, text])).digest('hex')
}

/**
 * Returns sanitized approved channel destinations for `ownerId`.
 * Never exposes raw targets, credentials, tokens, or incoming channel message text to the model.
 */
export function listApprovedChannels(
  port: ChannelDispatchPort,
  ownerId: string,
): readonly SanitizedChannelDestination[] {
  const normalizedOwner = requireBoundedId(ownerId, 'ownerId', MAX_OWNER_ID_LENGTH)
  let raw: readonly ApprovedChannelDestination[]
  try {
    raw = port.listApproved(normalizedOwner)
  } catch {
    throw new Error('Approved channel destinations are unavailable.')
  }
  const seen = new Set<string>()
  const sanitized: SanitizedChannelDestination[] = []
  for (const dest of raw) {
    if (sanitized.length >= MAX_APPROVED_DESTINATIONS) break
    if (!isValidDestination(dest) || seen.has(dest.id)) continue
    seen.add(dest.id)
    sanitized.push({
      id: dest.id,
      channel: dest.channel.trim().toLowerCase(),
      label: sanitizeLabel(dest.label || dest.id),
      mode: dest.mode,
    })
  }
  return sanitized
}

/**
 * Validates bounds, strips secrets via `redactString`, verifies destination approval,
 * computes a SHA-256 idempotency key, and dispatches once without retrying uncertain failures.
 */
export async function dispatchChannelMessage(
  port: ChannelDispatchPort,
  input: DispatchChannelMessageInput,
): Promise<DispatchChannelMessageResult> {
  const ownerId = requireBoundedId(input.ownerId, 'ownerId', MAX_OWNER_ID_LENGTH)
  const destinationId = requireBoundedId(input.destinationId, 'destinationId', MAX_DEST_ID_LENGTH)
  const causalId = requireBoundedId(input.causalId, 'causalId', MAX_CAUSAL_ID_LENGTH)

  if (!SAFE_ID_RE.test(destinationId)) {
    throw new Error('destinationId contains invalid characters')
  }
  if (typeof input.text !== 'string') {
    throw new Error('Message text must be a string')
  }
  const trimmedRaw = input.text.trim()
  if (trimmedRaw.length < 1 || trimmedRaw.length > MAX_MESSAGE_LENGTH) {
    throw new Error(`Message text must contain 1..${MAX_MESSAGE_LENGTH} characters`)
  }
  if (input.text.includes('\0')) {
    throw new Error('Message text must not contain null bytes')
  }

  input.signal?.throwIfAborted()

  const approved = listApprovedChannels(port, ownerId)
  const destination = approved.find(item => item.id === destinationId)
  if (destination === undefined) {
    throw new Error(`Destination '${destinationId}' is not an approved channel destination for this owner`)
  }

  const redactedText = redactString(input.text).trim()
  if (redactedText.length < 1 || redactedText.length > MAX_MESSAGE_LENGTH) {
    throw new Error(`Redacted message text must contain 1..${MAX_MESSAGE_LENGTH} characters`)
  }

  const idempotencyKey = computeChannelIdempotencyKey(causalId, destination.id, redactedText)
  input.signal?.throwIfAborted()

  let outcome: ChannelDispatchResult
  try {
    outcome = await port.send(ownerId, destination.id, redactedText, idempotencyKey, input.signal)
  } catch {
    // Fail closed and never expose upstream channel exception messages or retry uncertain failures.
    throw new Error(
      'Channel delivery outcome is uncertain. Check the channel panel before trying again; XERXES will not retry automatically.',
    )
  }

  const state: 'sent' | 'drafted' = outcome.state === 'sent' ? 'sent' : 'drafted'
  const deliveryId = sanitizeDeliveryId(outcome.deliveryId)
  return {
    state,
    destination_id: destination.id,
    ...(deliveryId === undefined ? {} : { delivery_id: deliveryId }),
  }
}

export interface SupervisorChannelsBridgeOptions {
  readonly port: ChannelDispatchPort
  /** Live Hub owner predicate; when supplied, non-owners are refused fail-closed. */
  readonly isOwner?: (ownerId: string) => boolean
}

/** Fail-closed omnichannel executive dispatch bridge for the Superagent. */
export class SupervisorChannelsBridge {
  private readonly port: ChannelDispatchPort
  private readonly isOwner: ((ownerId: string) => boolean) | undefined

  constructor(options: SupervisorChannelsBridgeOptions) {
    this.port = options.port
    this.isOwner = options.isOwner
  }

  private assertOwner(ownerId: string): void {
    if (this.isOwner !== undefined && !this.isOwner(ownerId)) {
      throw new SupervisorDenied('Channel dispatch requires the current Hub owner.')
    }
  }

  listApproved(ownerId: string): readonly SanitizedChannelDestination[] {
    this.assertOwner(ownerId)
    return listApprovedChannels(this.port, ownerId)
  }

  async dispatch(input: DispatchChannelMessageInput): Promise<DispatchChannelMessageResult> {
    this.assertOwner(input.ownerId)
    return await dispatchChannelMessage(this.port, input)
  }
}
