// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { AgentBrandGlyph, type AgentBrandProvider } from './XerxesSprites.js'

export const RASTER_BRAND_MIN_SIZE = 0

export function XerxesLogoMark({ size = 20, className, alt = 'Xerxes Agents', decorative = false }: {
  readonly size?: number; readonly className?: string; readonly alt?: string; readonly decorative?: boolean
}): ReactElement {
  return (
    <img src="./logo-128.png" alt={decorative ? '' : alt} aria-hidden={decorative ? true : undefined} width={size} height={size}
      className={['xerxes-logo-mark', 'xerxes-brand-emblem', className ?? ''].filter(Boolean).join(' ')}
      data-brand-provider="xerxes" decoding="async" draggable={false} />
  )
}

export function RuntimeBrandIcon({ provider, size = 16, className }: { readonly provider: AgentBrandProvider; readonly size?: number; readonly className?: string }): ReactElement {
  return provider === 'xerxes'
    ? <XerxesLogoMark size={size} {...(className ? { className } : {})} />
    : <AgentBrandGlyph provider={provider} size={size} animate={false} {...(className ? { className } : {})} />
}
