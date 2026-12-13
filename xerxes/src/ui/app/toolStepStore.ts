// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { atom } from 'nanostores'

export interface ToolStepVisibility { overrides: Record<string, boolean> }

const buildState = (): ToolStepVisibility => ({ overrides: {} })
export const $toolStepVisibility = atom<ToolStepVisibility>(buildState())
export const getToolStepVisibility = () => $toolStepVisibility.get()
export const toolStepExpanded = (v: ToolStepVisibility, stepId: string): boolean => v.overrides[stepId] ?? false

export const toggleToolStep = (stepId: string) => {
  const current = $toolStepVisibility.get()
  $toolStepVisibility.set({ overrides: { ...current.overrides, [stepId]: !toolStepExpanded(current, stepId) } })
}

export const resetToolStepVisibility = () => $toolStepVisibility.set(buildState())
