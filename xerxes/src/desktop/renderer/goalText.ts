// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export function parseGoal(text: string): { objective: string; phase: string; rounds: string; activation: string } | null {
  if (!text || text.startsWith('No goal')) return null
  const lines = text.split('\n').map(l => l.trim())
  const pick = (prefix: string): string => lines.find(l => l.startsWith(prefix))?.slice(prefix.length).trim() ?? ''
  const objective = pick('Objective:')
  return objective ? { objective, phase: pick('Status:'), rounds: pick('Rounds:'), activation: pick('Activation:') } : null
}
