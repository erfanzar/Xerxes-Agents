// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { MemoryStorage } from '../memory/storage.js'
import { isRecord } from './webhookRelay.js'

export const IDENTITY_KEY_PREFIX = '_identity_'

export interface IdentityRecord {
  readonly channel: string
  readonly channelUserId: string
  readonly displayName: string
  readonly firstSeen: string
  readonly userId: string
}

export interface IdentityResolverOptions {
  readonly clock?: () => Date
  readonly storage?: MemoryStorage
  readonly userIdFactory?: () => string
}

/** Resolves platform-local identities into stable global Xerxes user IDs. */
export class IdentityResolver {
  private readonly clock: () => Date
  private readonly records = new Map<string, IdentityRecord>()
  private readonly storage: MemoryStorage | undefined
  private readonly userIdFactory: () => string

  constructor(options: IdentityResolverOptions = {}) {
    this.clock = options.clock ?? (() => new Date())
    this.storage = options.storage
    this.userIdFactory = options.userIdFactory ?? (() => crypto.randomUUID())
    this.hydrate()
  }

  channelsFor(userId: string): IdentityRecord[] { return [...this.records.values()].filter(r => r.userId === userId).map(r => ({ ...r })) }
  all(): IdentityRecord[] { return [...this.records.values()].map(r => ({ ...r })) }
  get(channel: string, channelUserId: string): IdentityRecord | undefined {
    const rec = this.records.get(identityKey(channel, channelUserId))
    return rec ? { ...rec } : undefined
  }

  link(userId: string, channel: string, channelUserId: string): IdentityRecord {
    const uid = reqBlank(userId, 'userId'), ch = reqBlank(channel, 'channel'), chUid = reqBlank(channelUserId, 'channelUserId')
    const key = identityKey(ch, chUid), existing = this.records.get(key)
    if (existing?.userId === uid) return { ...existing }
    return this.store(key, existing
      ? { ...existing, userId: uid }
      : { userId: uid, channel: ch, channelUserId: chUid, displayName: '', firstSeen: validIso(this.clock()) })
  }

  resolve(channel: string, channelUserId: string, displayName = ''): IdentityRecord {
    const ch = reqBlank(channel, 'channel'), chUid = reqBlank(channelUserId, 'channelUserId')
    const key = identityKey(ch, chUid), existing = this.records.get(key)
    if (existing) return !existing.displayName && displayName ? this.store(key, { ...existing, displayName }) : { ...existing }
    return this.store(key, {
      userId: reqBlank(this.userIdFactory(), 'userIdFactory result'),
      channel: ch, channelUserId: chUid, displayName, firstSeen: validIso(this.clock()),
    })
  }

  private store(key: string, r: IdentityRecord): IdentityRecord {
    this.records.set(key, r)
    try {
      this.storage?.save(key, { user_id: r.userId, channel: r.channel, channel_user_id: r.channelUserId, display_name: r.displayName, first_seen: r.firstSeen })
    } catch { /* best-effort persistence */ }
    return { ...r }
  }

  private hydrate(): void {
    if (!this.storage) return
    let keys: string[]
    try { keys = this.storage.listKeys(IDENTITY_KEY_PREFIX) } catch { return }
    for (const key of keys) {
      if (!key.startsWith(IDENTITY_KEY_PREFIX)) continue
      try {
        const v = this.storage.load(key)
        if (!isRecord(v)) continue
        const userId = str(v.user_id) ?? str(v.userId), channel = str(v.channel), channelUserId = str(v.channel_user_id) ?? str(v.channelUserId)
        if (userId && channel && channelUserId) {
          this.records.set(key, { userId, channel, channelUserId, displayName: str(v.display_name) ?? str(v.displayName) ?? '', firstSeen: str(v.first_seen) ?? str(v.firstSeen) ?? '' })
        }
      } catch { /* ignore malformed historical record */ }
    }
  }
}

export const identityKey = (channel: string, channelUserId: string): string =>
  `${IDENTITY_KEY_PREFIX}${reqBlank(channel, 'channel')}::${reqBlank(channelUserId, 'channelUserId')}`

function reqBlank(value: string, name: string): string {
  const n = value.trim()
  if (!n) throw new TypeError(`${name} must not be blank`)
  return n
}

function validIso(value: Date): string {
  if (!Number.isFinite(value.getTime())) throw new TypeError('clock returned an invalid date')
  return value.toISOString()
}

const str = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined)
