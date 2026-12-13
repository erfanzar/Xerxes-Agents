// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** DOM-free prepared image attachment contract. Browser-safe. */
export interface PreparedImage {
  readonly id: string
  readonly media_type: 'image/jpeg'
  readonly data: string
  readonly width: number
  readonly height: number
  readonly bytes: number
  readonly previewUrl: string
}
