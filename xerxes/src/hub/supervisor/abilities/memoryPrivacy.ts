// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { sha256Hex } from './storeUtils.js'

// System-generated delegation in older databases has role=user and the local
// owner's ID. Also decline ambiguous pasted sources instead of attributing them.
export function indexableWords(text: string): boolean {
  return !/^\s*Answer just this waiting question on my behalf\. Use pending_interactions/i.test(text) &&
    !/(?:\x60{3}|~~~|<[/!]?(?:UNTRUSTED_DATA|file|attachments?|system|developer|tool|assistant|turn-context)\b|^\s*(?:>|(?:assistant|system|developer|user|tool|file|web|task output|transcript|quoted text)\s*:))/im.test(text) &&
    !/(?:^\s*["“]|\b(?:said|wrote|says|reported|replied|sent)\s*[:“"]|\b(?:don['’]t|do not|never)\s+(?:save|store|remember|memorize|record)\b)/im.test(text)
}

export function normalizedMemory(text: string): string {
  return text.normalize('NFKC').toLowerCase().replace(/[‘’]/g, "'").replace(/\s+/g, ' ').trim()
    .replace(/^(?:(?:please|hey|actually|correction|update|remember(?: that)?|note that|keep in mind(?: that)?)[,:\s]+)+/, '')
    .replace(/[.!?;]+$/, '').trim()
}

export const memoryDigest = (text: string): string => sha256Hex(normalizedMemory(text))

export function memoryTopic(text: string): string | undefined {
  const t = normalizedMemory(text).replace(/^i now /, 'i ')
  if (/^i (?:live in|am based in)|^i'm based in/.test(t)) return 'home'
  if (/^my name is /.test(t)) return 'name'
  if (/^my birthday is /.test(t)) return 'birthday'
  const favorite = /^my favou?rite ([\p{L} ]{1,40}) is /u.exec(t)
  if (favorite) return 'favorite-' + sha256Hex(favorite[1]!.trim()).slice(0, 12)
  return undefined
}
