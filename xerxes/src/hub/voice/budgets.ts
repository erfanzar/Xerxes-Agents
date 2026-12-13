// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { VoiceError } from './protocol.js'

export interface VoicePricing { readonly sttUsdPerMinute?: number; readonly ttsUsdPerMillionChars?: number; readonly realtimeUsdPerMinute?: number }
export type VoiceMeter = 'stt' | 'tts' | 'realtime'
export interface BudgetLimits { readonly maxSessionUsd?: number; readonly maxDailyUserUsd?: number }
export interface BudgetUsage { readonly sessionUsd: number; readonly dailyUsd: number; readonly unknownCost: boolean; readonly maxSessionUsd?: number; readonly maxDailyUsd?: number }
export interface Reservation { readonly id: number; readonly userId: string; readonly sessionId: string; readonly meter: VoiceMeter; readonly estimateUsd: number | undefined }
export interface VoiceBudgetOptions { readonly limits?: BudgetLimits; readonly clock?: () => number; readonly maxUsers?: number }

interface Ledger { spent: number; reserved: number; unknown: boolean }
interface DailyLedger extends Ledger { day: number }

export function estimateUsd(pricing: VoicePricing, meter: VoiceMeter, quantity: number): number | undefined {
  if (!Number.isFinite(quantity) || quantity < 0) return undefined
  if (meter === 'tts') return pricing.ttsUsdPerMillionChars === undefined ? undefined : (pricing.ttsUsdPerMillionChars * quantity) / 1_000_000
  const rate = meter === 'stt' ? pricing.sttUsdPerMinute : pricing.realtimeUsdPerMinute
  return rate === undefined ? undefined : rate * quantity
}

const round = (v: number): number => Math.round(v * 1_000_000) / 1_000_000

/** Spend control: reserve before provider call, settle after; unknown prices fail closed under limits. */
export class VoiceBudget {
  private readonly limits: BudgetLimits; private readonly clock: () => number; private readonly maxUsers: number
  private readonly sessions = new Map<string, Ledger>(); private readonly daily = new Map<string, DailyLedger>()
  private readonly open = new Map<number, Reservation>(); private sequence = 0

  constructor(options: VoiceBudgetOptions = {}) {
    this.limits = options.limits ?? {}; this.clock = options.clock ?? Date.now; this.maxUsers = options.maxUsers ?? 10_000
    for (const [name, v] of Object.entries(this.limits)) if (v !== undefined && (!Number.isFinite(v) || v < 0)) throw new RangeError(`${name} must be a non-negative number`)
  }

  get limited(): boolean { return this.limits.maxSessionUsd !== undefined || this.limits.maxDailyUserUsd !== undefined }

  reserve(userId: string, sessionId: string, meter: VoiceMeter, estimate: number | undefined): Reservation {
    const s = this.session(sessionId), d = this.day(userId)
    if (estimate === undefined) {
      if (this.limited) throw new VoiceError('VOICE_BUDGET', `the ${meter} price is unknown, so the call cannot be checked against the spend limit`)
      s.unknown = d.unknown = true
    } else {
      if (this.limits.maxSessionUsd !== undefined && s.spent + s.reserved + estimate > this.limits.maxSessionUsd) throw new VoiceError('VOICE_BUDGET', 'this voice session reached its spend limit')
      if (this.limits.maxDailyUserUsd !== undefined && d.spent + d.reserved + estimate > this.limits.maxDailyUserUsd) throw new VoiceError('VOICE_BUDGET', 'your daily voice spend limit was reached')
      s.reserved += estimate; d.reserved += estimate
    }
    const res: Reservation = { id: ++this.sequence, userId, sessionId, meter, estimateUsd: estimate }
    this.open.set(res.id, res); return res
  }

  settle(res: Reservation, actualUsd?: number): void {
    const pair = this.unreserve(res); if (pair === undefined) return
    const final = actualUsd ?? res.estimateUsd
    if (final === undefined) { pair[0].unknown = pair[1].unknown = true; return }
    pair[0].spent += final; pair[1].spent += final
  }

  release(res: Reservation): void { this.unreserve(res) }
  addExternalSpend(userId: string, sessionId: string, usd: number | undefined): void {
    const s = this.session(sessionId), d = this.day(userId)
    if (usd === undefined) { s.unknown = d.unknown = true; return }
    s.spent += usd; d.spent += usd
  }

  usage(userId: string, sessionId: string): BudgetUsage {
    const s = this.session(sessionId), d = this.day(userId)
    return {
      sessionUsd: round(s.spent), dailyUsd: round(d.spent), unknownCost: s.unknown || d.unknown,
      ...(this.limits.maxSessionUsd === undefined ? {} : { maxSessionUsd: this.limits.maxSessionUsd }),
      ...(this.limits.maxDailyUserUsd === undefined ? {} : { maxDailyUsd: this.limits.maxDailyUserUsd }),
    }
  }

  endSession(sessionId: string): void {
    this.sessions.delete(sessionId)
    for (const [id, r] of this.open) if (r.sessionId === sessionId) this.open.delete(id)
  }

  private unreserve(res: Reservation): readonly [Ledger, DailyLedger] | undefined {
    if (!this.open.delete(res.id)) return undefined
    const s = this.session(res.sessionId), d = this.day(res.userId), amt = res.estimateUsd ?? 0
    s.reserved = Math.max(0, s.reserved - amt); d.reserved = Math.max(0, d.reserved - amt)
    return [s, d]
  }

  private session(sessionId: string): Ledger {
    let l = this.sessions.get(sessionId)
    if (l === undefined) { l = { spent: 0, reserved: 0, unknown: false }; this.sessions.set(sessionId, l) }
    return l
  }

  private day(userId: string): DailyLedger {
    const today = Math.floor(this.clock() / 86_400_000)
    let l = this.daily.get(userId)
    if (l === undefined || l.day !== today) {
      l = { day: today, spent: 0, reserved: l?.reserved ?? 0, unknown: false }; this.daily.set(userId, l)
      if (this.daily.size > this.maxUsers) {
        for (const [id, row] of this.daily) { if (row.day !== today && row.reserved === 0) this.daily.delete(id); if (this.daily.size <= this.maxUsers) break }
      }
    }
    return l
  }
}
