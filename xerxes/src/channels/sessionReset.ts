// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { nonNegativeInteger, positiveInteger } from './webhookRelay.js'

export const ResetTrigger = { TIMEOUT: 'timeout', MSG_COUNT: 'msg_count', MESSAGE_COUNT: 'msg_count', MANUAL: 'manual' } as const
export type ResetTrigger = (typeof ResetTrigger)[keyof typeof ResetTrigger]

export interface SessionResetPolicy { readonly messageCount: number; readonly timeoutMinutes: number; readonly trigger: ResetTrigger }
export interface SessionResetPolicyInput {
  readonly messageCount?: number
  readonly msg_count?: number
  readonly timeout_minutes?: number
  readonly timeoutMinutes?: number
  readonly trigger?: ResetTrigger
}
export interface ShouldResetOptions { readonly lastMessageAt?: Date; readonly manualRequest?: boolean; readonly messageCount: number; readonly now?: Date }

export function createSessionResetPolicy(input: SessionResetPolicyInput = {}): SessionResetPolicy {
  const messageCount = positiveInteger(input.messageCount ?? input.msg_count ?? 50, 'messageCount')
  const timeoutMinutes = input.timeoutMinutes ?? input.timeout_minutes ?? 60
  if (!Number.isFinite(timeoutMinutes) || timeoutMinutes < 0) throw new RangeError('timeoutMinutes must be a non-negative finite number')
  const trigger = input.trigger ?? ResetTrigger.MANUAL
  if (!Object.values(ResetTrigger).includes(trigger)) throw new TypeError(`unknown reset trigger: ${String(trigger)}`)
  return { trigger, timeoutMinutes, messageCount }
}

export function shouldReset(policy: SessionResetPolicy | SessionResetPolicyInput, options: ShouldResetOptions): boolean {
  if (options.manualRequest) return true
  const norm = createSessionResetPolicy(policy)
  nonNegativeInteger(options.messageCount, 'messageCount')
  if (norm.trigger === ResetTrigger.MANUAL) return false
  if (norm.trigger === ResetTrigger.MESSAGE_COUNT) return options.messageCount >= norm.messageCount
  if (options.lastMessageAt === undefined) return false
  return validMs(options.lastMessageAt, 'lastMessageAt') < validMs(options.now ?? new Date(), 'now') - norm.timeoutMinutes * 60_000
}

function validMs(value: Date, name: string): number {
  const ms = value.getTime()
  if (!Number.isFinite(ms)) throw new TypeError(`${name} must be a valid Date`)
  return ms
}
