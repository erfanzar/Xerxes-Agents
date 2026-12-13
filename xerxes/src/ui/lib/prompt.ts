// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export function composerPromptText(prompt: string, profileName?: null | string, shellMode = false, termuxMode = false, totalCols?: number): string {
  if (shellMode) return '$'
  const named = profileName && profileName !== 'default' && profileName !== 'custom' ? profileName : ''
  if (termuxMode) return (typeof totalCols === 'number' && totalCols >= 90 && named) ? `${named} >` : '>'
  return named ? `${named} ${prompt}` : prompt
}
