// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom } from 'nanostores'

export interface ThinkingVisibility { allExpanded: boolean; overrides: Record<string, boolean> }

const buildState = (): ThinkingVisibility => ({ allExpanded: false, overrides: {} })
export const $thinkingVisibility = atom<ThinkingVisibility>(buildState())
export const getThinkingVisibility = () => $thinkingVisibility.get()
export const thinkingRowExpanded = (v: ThinkingVisibility, rowId: string): boolean => v.overrides[rowId] ?? v.allExpanded

export const toggleThinkingRow = (rowId: string) => {
  const current = $thinkingVisibility.get()
  $thinkingVisibility.set({ ...current, overrides: { ...current.overrides, [rowId]: !thinkingRowExpanded(current, rowId) } })
}

export const toggleAllThinking = () => {
  const current = $thinkingVisibility.get()
  $thinkingVisibility.set({ ...current, allExpanded: !current.allExpanded })
}

export const resetThinkingVisibility = () => $thinkingVisibility.set(buildState())
