// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceLink } from '../../client/voiceLink.js'
import type { VoiceCapabilities } from '../../hub/voice/protocol.js'

export async function probeVoiceCapabilities(createLink: () => VoiceLink, timeoutMs = 4000): Promise<VoiceCapabilities | undefined> {
  const link = createLink()
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await new Promise<VoiceCapabilities | undefined>(resolve => {
      const off = link.onEvent(e => {
        if (e.kind === 'control' && e.message.type === 'capabilities') resolve(e.message.capabilities)
        else if (e.kind === 'closed') resolve(undefined)
      })
      timer = setTimeout(() => resolve(undefined), timeoutMs)
      link.connect().then(() => { if (!link.sendControl({ type: 'capabilities' })) resolve(undefined) }, () => resolve(undefined)).finally(() => { void off })
    })
  } finally {
    if (timer !== undefined) clearTimeout(timer)
    link.close(1000, 'probe done')
  }
}

export const supportsPushToTalk = (c: VoiceCapabilities | undefined): c is VoiceCapabilities =>
  c !== undefined && c.enabled && c.modes.includes('push_to_talk') && c.stt.available

export const supportsLive = (c: VoiceCapabilities | undefined): c is VoiceCapabilities =>
  c !== undefined && c.enabled && c.modes.includes('live') && c.realtime.available
