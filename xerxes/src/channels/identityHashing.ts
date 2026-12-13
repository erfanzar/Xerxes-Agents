// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'

import { constantTimeEqualStrings } from './webhookSignatures.js'

export const DEFAULT_IDENTITY_SALT = 'xerxes-default-identity-salt'
const WARN = 'XERXES_IDENTITY_SALT is not set; using the public default identity salt. Identity hashes are not irreversible in this configuration.'
let warned = false

export interface IdentityHashOptions { readonly onDefaultSalt?: (message: string) => void; readonly salt?: string }

export const hashUser = (platform: string, rawUserId: string | number, options: IdentityHashOptions = {}): string =>
  `user_${digest(`${platform}|${rawUserId}`, options)}`

export const hashChat = (platform: string, rawChatId: string | number, options: IdentityHashOptions = {}): string =>
  `${platform}:${digest(`${platform}|chat|${rawChatId}`, options)}`

export const matchesUser = (platform: string, rawUserId: string | number, candidate: string, options: IdentityHashOptions = {}): boolean =>
  constantTimeEqualStrings(hashUser(platform, rawUserId, options), candidate)

function digest(value: string, options: IdentityHashOptions): string {
  let salt = options.salt ?? process.env.XERXES_IDENTITY_SALT
  if (salt === undefined) {
    if (!warned) { warned = true; (options.onDefaultSalt ?? console.warn)(WARN) }
    salt = DEFAULT_IDENTITY_SALT
  }
  return createHmac('sha256', salt).update(value).digest('hex').slice(0, 16)
}
