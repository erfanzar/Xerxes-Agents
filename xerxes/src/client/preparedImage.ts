// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * One prepared image attachment. Kept apart from `imagePrep.ts` (which uses
 * canvas APIs) so DOM-free hosts such as the terminal can type the shared Hub
 * controller without a DOM lib. Browser-safe.
 */
export interface PreparedImage {
  readonly id: string
  readonly media_type: 'image/jpeg'
  /** Base64, no data-URL prefix. */
  readonly data: string
  readonly width: number
  readonly height: number
  /** Raw JPEG size. */
  readonly bytes: number
  /** Data URL for the preview thumbnail (blob: URLs are blocked by the Hub's CSP). */
  readonly previewUrl: string
}
