// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { externalUrlOf } from '../chatMediaShared.js'
import { openExternalLink } from './chatLinks.js'
import type { XerxesBridge } from './types.js'

export async function openTerminalLink(uri: string, confirm: (message: string) => boolean, bridge: Pick<XerxesBridge, 'openExternal'>): Promise<string | null> {
  const url = externalUrlOf(uri)
  if (!url || !/^https?:/i.test(url)) return 'Only valid HTTP and HTTPS terminal links can be opened.'
  try {
    if (!confirm(`Open this link in your default browser?\n\n${url}\n\nOnly continue if you trust this destination.`)) return null
    await openExternalLink(url, bridge)
    return null
  } catch {
    return 'Could not open the link in your default browser. Copy the link and open it manually.'
  }
}
