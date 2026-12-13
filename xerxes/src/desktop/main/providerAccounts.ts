// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'

import { localKeyedProfiles } from './profileSync.js'
import type { RemoteTarget } from './remote.js'
import type { RemoteProfileInput } from './remoteCredentials.js'

export type ProviderAccountCall = (method: string, params: Record<string, unknown>) => Promise<Record<string, unknown>>
export type ProviderAccountWriter = (profile: RemoteProfileInput, signal: AbortSignal) => Promise<string>
export interface ProviderAccountSummary { readonly name: string; readonly provider?: string; readonly model: string; readonly bound: boolean }

/** Main-process-owned account binding; the renderer never receives the key. */
export class ProviderAccountDirectory {
  private review: { readonly id: string; readonly profile: string; readonly target: string; readonly expiresAt: number } | undefined
  private boundProfile: string | undefined

  constructor(
    private readonly target: RemoteTarget, private readonly profilesFile: string,
    private readonly call: ProviderAccountCall, private readonly write: ProviderAccountWriter,
    private readonly now: () => number = Date.now,
  ) {}

  async list(): Promise<{ profiles: readonly ProviderAccountSummary[]; bound_profile?: string; destination: string }> {
    const profiles = await localKeyedProfiles(this.profilesFile)
    return {
      destination: this.target.target,
      profiles: profiles.map(p => ({ name: String(p.name), model: String(p.model), bound: p.name === this.boundProfile, ...(typeof p.provider === 'string' ? { provider: p.provider } : {}) })),
      ...(this.boundProfile ? { bound_profile: this.boundProfile } : {}),
    }
  }

  async reviewBind(name: string): Promise<{ review: string; profile: string; destination: string; expires_at: number }> {
    if (!(await localKeyedProfiles(this.profilesFile)).some(p => p.name === name)) throw new Error('Choose a saved provider account')
    const id = randomUUID(), expiresAt = this.now() + 300_000
    this.review = { id, profile: name, target: this.target.target, expiresAt }
    return { review: id, profile: name, destination: this.target.target, expires_at: expiresAt }
  }

  async confirmBind(reviewId: string, confirm: boolean, signal: AbortSignal): Promise<{ profile: string }> {
    const review = this.review
    if (!confirm || !review || review.id !== reviewId || review.target !== this.target.target || review.expiresAt < this.now()) {
      throw new Error('Provider binding review expired; review it again')
    }
    this.review = undefined
    const p = (await localKeyedProfiles(this.profilesFile)).find(r => r.name === review.profile)
    if (!p) throw new Error('The saved provider account changed; review it again')
    const input: RemoteProfileInput = {
      name: String(p.name), base_url: String(p.base_url), api_key: String(p.api_key), model: String(p.model),
      ...(typeof p.provider === 'string' ? { provider: p.provider } : {}),
      ...(p.sampling && typeof p.sampling === 'object' ? { sampling: p.sampling as Record<string, unknown> } : {}),
    }
    if ((await this.write(input, signal)) !== review.profile) throw new Error('Remote credential receiver acknowledged a different profile')
    this.boundProfile = review.profile
    await this.call('runtime.reload', {})
    return { profile: review.profile }
  }

  async activate(sessionKey: string): Promise<Record<string, unknown>> {
    if (!this.boundProfile) throw new Error('Bind a provider account to this host first')
    if (!sessionKey.trim()) throw new Error('An idle conversation is required')
    return this.call('provider_select', { name: this.boundProfile, session_key: sessionKey })
  }

  quota(): Promise<Record<string, unknown>> { return this.call('usage.report', { refresh: false }) }
}
