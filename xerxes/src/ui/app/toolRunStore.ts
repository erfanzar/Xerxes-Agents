// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom } from 'nanostores'

export interface ToolRunVisibility { allExpanded?: boolean; overrides: Record<string, boolean> }

const buildState = (): ToolRunVisibility => ({ overrides: {} })
export const $toolRunVisibility = atom<ToolRunVisibility>(buildState())
export const getToolRunVisibility = () => $toolRunVisibility.get()
export const toolRunExpanded = (v: ToolRunVisibility, runId: string): boolean => v.overrides[runId] ?? v.allExpanded ?? false

export const toggleToolRun = (runId: string) => {
  const current = $toolRunVisibility.get()
  $toolRunVisibility.set({ ...current, overrides: { ...current.overrides, [runId]: !toolRunExpanded(current, runId) } })
}

export const toggleAllToolRuns = () => $toolRunVisibility.set({ allExpanded: !$toolRunVisibility.get().allExpanded, overrides: {} })
export const resetToolRunVisibility = () => $toolRunVisibility.set(buildState())
