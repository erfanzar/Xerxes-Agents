// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from './shared.js'
import type { MemoryStorage } from './storage.js'

export const PROFILE_KEY_PREFIX = '_profile_'

export interface ConfidentValueOptions { readonly confidence?: number; readonly evidenceCount?: number; readonly lastUpdated?: Date }
export interface ConfidentValueRecord extends Record<string, unknown> { readonly confidence: number; readonly evidence_count: number; readonly last_updated: string; readonly value: unknown }
export interface ProfileFeedback extends Record<string, unknown> { readonly delta: number; readonly signal: string; readonly target: string; readonly timestamp: string }
export interface UserProfileRenderOptions { readonly maxLines?: number; readonly minConfidence?: number }
export interface ProfileDecayOptions { readonly halfLifeDays?: number; readonly pruneThreshold?: number }
export interface UserProfileOptions {
  readonly domains?: readonly string[]; readonly explicitPreferences?: ReadonlyMap<string, ConfidentValue>; readonly expertise?: ReadonlyMap<string, ConfidentValue>
  readonly feedbackHistory?: readonly ProfileFeedback[]; readonly implicitPreferences?: ReadonlyMap<string, ConfidentValue>; readonly lastSeen?: Date
  readonly notes?: readonly string[]; readonly recurringGoals?: readonly string[]; readonly tone?: ConfidentValue; readonly userId: string
}
export interface UserProfileRecord extends Record<string, unknown> {
  readonly domains: readonly string[]; readonly explicit_preferences: Record<string, ConfidentValueRecord>; readonly expertise: Record<string, ConfidentValueRecord>
  readonly feedback_history: readonly ProfileFeedback[]; readonly implicit_preferences: Record<string, ConfidentValueRecord>; readonly last_seen: string
  readonly notes: readonly string[]; readonly recurring_goals: readonly string[]; readonly tone: ConfidentValueRecord | null; readonly user_id: string
}

/** A profile fact paired with evidence count, confidence, and recency. */
export class ConfidentValue {
  confidence: number; evidenceCount: number; lastUpdated: Date
  constructor(readonly value: unknown, options: ConfidentValueOptions = {}) {
    this.confidence = Math.max(0, Math.min(1, options.confidence ?? 0)); this.evidenceCount = toInt(options.evidenceCount ?? 0); this.lastUpdated = options.lastUpdated ?? new Date()
  }
  demote(weight = 0.5): void { this.confidence = Math.max(0, this.confidence - weight); this.lastUpdated = new Date() }
  reinforce(weight = 1): void { this.confidence = Math.min(1, this.confidence + weight); this.evidenceCount++; this.lastUpdated = new Date() }
  toRecord(): ConfidentValueRecord { return { value: this.value, confidence: this.confidence, last_updated: this.lastUpdated.toISOString(), evidence_count: this.evidenceCount } }
  static fromRecord(d: Record<string, unknown>): ConfidentValue { return new ConfidentValue(d.value, { confidence: toNum(d.confidence, 0), lastUpdated: parseDate(d.last_updated), evidenceCount: toInt(d.evidence_count) }) }
}

/** Long-lived user facts and preferences with confidence-weighted rendering. */
export class UserProfile {
  readonly domains: string[]; readonly explicitPreferences: Map<string, ConfidentValue>; readonly expertise: Map<string, ConfidentValue>
  readonly feedbackHistory: ProfileFeedback[]; readonly implicitPreferences: Map<string, ConfidentValue>; lastSeen: Date
  readonly notes: string[]; readonly recurringGoals: string[]; tone: ConfidentValue | undefined; readonly userId: string

  constructor(o: UserProfileOptions) {
    this.userId = o.userId; this.expertise = new Map(o.expertise); this.domains = [...(o.domains ?? [])]; this.tone = o.tone
    this.recurringGoals = [...(o.recurringGoals ?? [])]; this.explicitPreferences = new Map(o.explicitPreferences)
    this.implicitPreferences = new Map(o.implicitPreferences); this.notes = [...(o.notes ?? [])]; this.lastSeen = o.lastSeen ?? new Date()
    this.feedbackHistory = [...(o.feedbackHistory ?? [])]
  }

  recordFeedback(signal: string, o: { readonly delta?: number; readonly target?: string } = {}): void {
    this.feedbackHistory.push({ signal, target: o.target ?? '', delta: o.delta ?? 1, timestamp: new Date().toISOString() })
    if (this.feedbackHistory.length > 256) this.feedbackHistory.splice(0, this.feedbackHistory.length - 128)
  }

  render(o: UserProfileRenderOptions = {}): string {
    const maxLines = Math.max(0, toInt(o.maxLines ?? 12)), min = o.minConfidence ?? 0.3, lines: string[] = []
    const add = (l: string) => { if (lines.length < maxLines) lines.push(l) }
    if (this.domains.length) add(`- Active domains: ${this.domains.slice(0, 5).join(', ')}`)
    if (this.tone && this.tone.confidence >= min) add(`- Preferred tone: ${disp(this.tone.value)} (confidence ${this.tone.confidence.toFixed(2)})`)
    for (const [t, v] of this.expertise) if (v.confidence >= min) add(`- Expertise in ${t}: ${disp(v.value)} (confidence ${v.confidence.toFixed(2)})`)
    for (const [p, v] of this.explicitPreferences) if (v.confidence >= min) add(`- Prefers ${p}: ${disp(v.value)}`)
    for (const [p, v] of this.implicitPreferences) if (v.confidence >= min) add(`- Likely prefers ${p}: ${disp(v.value)} (inferred)`)
    if (this.recurringGoals.length) add(`- Recurring goals: ${this.recurringGoals.slice(0, 3).join('; ')}`)
    for (const note of this.notes) add(`- Note: ${note}`)
    return lines.join('\n')
  }

  toRecord(): UserProfileRecord {
    return {
      user_id: this.userId, domains: [...this.domains], recurring_goals: [...this.recurringGoals], notes: [...this.notes],
      last_seen: this.lastSeen.toISOString(), feedback_history: this.feedbackHistory.map(f => ({ ...f })),
      tone: this.tone?.toRecord() ?? null, expertise: cvToRec(this.expertise), explicit_preferences: cvToRec(this.explicitPreferences), implicit_preferences: cvToRec(this.implicitPreferences),
    }
  }

  static fromRecord(d: Record<string, unknown>): UserProfile {
    const userId = typeof d.user_id === 'string' && d.user_id ? d.user_id : undefined
    if (!userId) throw new Error('UserProfile record requires a user_id')
    const tone = isRecord(d.tone) ? ConfidentValue.fromRecord(d.tone) : undefined
    return new UserProfile({
      userId, domains: strList(d.domains), recurringGoals: strList(d.recurring_goals), notes: strList(d.notes),
      lastSeen: parseDate(d.last_seen), feedbackHistory: parseFeedback(d.feedback_history), ...(tone ? { tone } : {}),
      expertise: cvFromRec(d.expertise), explicitPreferences: cvFromRec(d.explicit_preferences), implicitPreferences: cvFromRec(d.implicit_preferences),
    })
  }
}

/** In-process profile registry backed by an optional MemoryStorage. */
export class UserProfileStore {
  private readonly profiles = new Map<string, UserProfile>()

  constructor(readonly storage?: MemoryStorage) {
    if (!this.storage) return
    let keys: string[]
    try { keys = this.storage.listKeys(PROFILE_KEY_PREFIX) } catch { return }
    for (const k of keys) {
      if (!k.startsWith(PROFILE_KEY_PREFIX)) continue
      try { const d = this.storage.load(k); if (isRecord(d)) { const p = UserProfile.fromRecord(d); this.profiles.set(p.userId, p) } } catch { /* skip */ }
    }
  }

  allUserIds(): string[] { return [...this.profiles.keys()] }
  get(userId: string): UserProfile | undefined { return this.profiles.get(userId) }
  renderFor(userId: string, o: UserProfileRenderOptions = {}): string { return this.profiles.get(userId)?.render(o) ?? '' }

  decayAll(o: ProfileDecayOptions = {}): Record<string, number> {
    const now = Date.now(), half = Math.max(o.halfLifeDays ?? 30, 0.001), min = o.pruneThreshold ?? 0.05, prunes: Record<string, number> = {}
    const decay = (v: ConfidentValue) => { v.confidence = Math.max(0, v.confidence * 0.5 ** (Math.max(0, (now - v.lastUpdated.valueOf()) / 86_400_000) / half)) }
    for (const [id, p] of this.profiles) {
      let pruned = 0
      if (p.tone) { decay(p.tone); if (p.tone.confidence < min) { p.tone = undefined; pruned++ } }
      for (const m of [p.expertise, p.explicitPreferences, p.implicitPreferences]) {
        for (const [k, v] of m) { decay(v); if (v.confidence < min) { m.delete(k); pruned++ } }
      }
      prunes[id] = pruned
      if (pruned > 0) this.save(p)
    }
    return prunes
  }

  delete(userId: string): boolean { const r = this.profiles.delete(userId); try { this.storage?.delete(PROFILE_KEY_PREFIX + userId) } catch { /* ignore */ }; return r }
  getOrCreate(userId: string): UserProfile { const p = this.profiles.get(userId) ?? new UserProfile({ userId }); if (!this.profiles.has(userId)) this.save(p); return p }
  save(p: UserProfile): void { p.lastSeen = new Date(); this.profiles.set(p.userId, p); try { this.storage?.save(PROFILE_KEY_PREFIX + p.userId, p.toRecord()) } catch { /* ignore */ } }
}

function cvFromRec(v: unknown): Map<string, ConfidentValue> { return isRecord(v) ? new Map(Object.entries(v).flatMap(([k, r]) => isRecord(r) ? [[k, ConfidentValue.fromRecord(r)] as const] : [])) : new Map() }
function cvToRec(m: ReadonlyMap<string, ConfidentValue>): Record<string, ConfidentValueRecord> { return Object.fromEntries([...m.entries()].map(([k, v]) => [k, v.toRecord()])) }
function disp(v: unknown): string { return typeof v === 'string' ? v : JSON.stringify(v) }
function toInt(v: unknown): number { return typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : 0 }
function toNum(v: unknown, fb: number): number { return typeof v === 'number' && Number.isFinite(v) ? v : fb }
function parseDate(v: unknown): Date { if (v instanceof Date) return v; if (typeof v === 'string') { const d = new Date(v); if (!Number.isNaN(d.valueOf())) return d }; return new Date() }
function strList(v: unknown): string[] { return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : [] }
function parseFeedback(v: unknown): ProfileFeedback[] {
  return Array.isArray(v) ? v.flatMap(i => isRecord(i) && typeof i.signal === 'string' ? [{ ...i, signal: i.signal, target: typeof i.target === 'string' ? i.target : '', delta: toNum(i.delta, 1), timestamp: typeof i.timestamp === 'string' ? i.timestamp : new Date().toISOString() }] : []) : []
}
