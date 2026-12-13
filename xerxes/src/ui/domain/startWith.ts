// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { diffLabel, type RepoPulse } from '../lib/repoPulse.js'
import type { NocturneState } from './nocturne.js'

export interface StartChip { command?: string; consequence: string; id: string; label: string; prompt: string; tone: NocturneState }
export interface StartWithInput { agentsNeedingInput: number; agentsWorking: number; hasModel: boolean; pulse: RepoPulse }

export function startWithChips({ agentsNeedingInput, agentsWorking, hasModel, pulse }: StartWithInput): StartChip[] {
  const chips: StartChip[] = []
  if (!hasModel) {
    chips.push({ id: 'provider', command: '/provider', label: 'choose a model', prompt: '/provider', consequence: 'nothing is configured yet', tone: 'needsInput' })
  }
  if (agentsNeedingInput > 0 || agentsWorking > 0) {
    const consequence = [agentsWorking ? `${agentsWorking} working` : '', agentsNeedingInput ? `${agentsNeedingInput} need you` : ''].filter(Boolean).join(' · ')
    chips.push({ id: 'agents', command: '/agents', label: 'check the fleet', prompt: '/agents', consequence, tone: agentsNeedingInput > 0 ? 'needsInput' : 'working' })
  }
  const diff = diffLabel(pulse)
  if (diff) {
    chips.push({ id: 'diff', command: '/diff', label: 'review the working tree', prompt: '/diff', consequence: diff, tone: 'working' })
  } else if (pulse.ahead > 0) {
    chips.push({
      id: 'unpushed', label: 'summarize what is unpushed',
      prompt: 'Summarize the commits on this branch that are not yet on upstream, grouped by intent.',
      consequence: `${pulse.ahead} commit${pulse.ahead === 1 ? '' : 's'} ahead of upstream`, tone: 'working'
    })
  }
  chips.push({
    id: 'map', label: 'map this repo',
    prompt: 'Map this repository: entry points, the hot paths through it, and anything that looks dead.',
    consequence: 'entry points, hot paths, dead code', tone: 'working'
  })
  return chips
}

export const chipKey = (index: number): string => (index < 9 ? String(index + 1) : '')
