// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface InstalledExtension { readonly id: string; readonly packageJSON: unknown }

export function otherCopies(self: string, view: string, installed: readonly InstalledExtension[]): string[] {
  const selfLow = self.toLowerCase()
  return installed.filter(e => e.id.toLowerCase() !== selfLow && contributesView(e.packageJSON, view)).map(e => e.id)
}

function contributesView(manifest: unknown, view: string): boolean {
  if (!manifest || typeof manifest !== 'object') return false
  const views = (manifest as { contributes?: { views?: unknown } }).contributes?.views
  return Boolean(views && typeof views === 'object' && Object.values(views).some(list => Array.isArray(list) && list.some(e => Boolean(e) && typeof e === 'object' && (e as { id?: unknown }).id === view)))
}
