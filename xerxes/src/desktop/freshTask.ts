// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface ComposerImage { readonly id: string; readonly mediaType: string; readonly data: string; readonly name: string }
export interface TaskTemplate { kind: 'template'; objective: string; agentPreset: string; planFirst: boolean; model: string }
export type FreshDraft = TaskTemplate | { kind: 'composer'; text: string; images: ComposerImage[] } | { kind: 'factory'; text: string }
export type FreshTaskOptions = { contextId?: number; agentPreset?: string; draft?: FreshDraft }
export type WorkspaceWindowOptions =
  | (FreshTaskOptions & { fresh: true; existingOnly?: never })
  | { existingOnly?: boolean; fresh?: false }

const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value)

/** Unsent UI state only. Never pass this to a daemon, save it in the window layout, or auto-submit it. */
export function parseFreshDraft(value: unknown): FreshDraft {
  if (!record(value)) throw new TypeError('Invalid task draft')
  if (value.kind === 'factory' && typeof value.text === 'string' && value.text.length <= 16_000) {
    return { kind: 'factory', text: value.text }
  }
  if (value.kind === 'template' && typeof value.objective === 'string' && value.objective.length <= 1_000_000 &&
      typeof value.planFirst === 'boolean' && typeof value.agentPreset === 'string' && /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(value.agentPreset) &&
      typeof value.model === 'string' && value.model.length <= 512 && !/[\x00-\x1f]/.test(value.model)) {
    return { kind: 'template', objective: value.objective, planFirst: value.planFirst, agentPreset: value.agentPreset, model: value.model }
  }
  if (value.kind !== 'composer' || typeof value.text !== 'string' || value.text.length > 1_000_000 || !Array.isArray(value.images) || value.images.length > 32) {
    throw new TypeError('Invalid or oversized task draft')
  }
  let remaining = 32 * 1024 * 1024
  const images = value.images.map((image: unknown) => {
    if (!record(image) || typeof image.name !== 'string' || image.name.length > 1024 || typeof image.id !== 'string' || image.id.length > 128 ||
        typeof image.mediaType !== 'string' || !/^image\/[a-z0-9.+-]{1,64}$/i.test(image.mediaType) ||
        typeof image.data !== 'string' || (remaining -= image.data.length) < 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(image.data)) {
      throw new TypeError('Invalid or oversized draft attachment')
    }
    return { name: image.name, id: image.id, mediaType: image.mediaType, data: image.data }
  })
  return { kind: 'composer', text: value.text, images }
}
