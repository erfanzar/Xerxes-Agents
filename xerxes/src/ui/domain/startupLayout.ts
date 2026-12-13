// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface StartupLayoutState { busy: boolean; hasLiveTurn: boolean; pendingInteraction: boolean; transcriptEmpty: boolean }

export const shouldShowStartupWelcome = ({ busy, hasLiveTurn, pendingInteraction, transcriptEmpty }: StartupLayoutState): boolean =>
  transcriptEmpty && !busy && !hasLiveTurn && !pendingInteraction
export const contentColumnWidth = (columns: number): number => Math.max(1, Math.floor(columns) - 4)
export const welcomeColumnWidth = (columns: number): number => Math.min(120, contentColumnWidth(columns))
