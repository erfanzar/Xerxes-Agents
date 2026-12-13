// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { busyInputLabels } from '../domain/busyInputLabels.js'

it.each([
  ['promises steering in the default mode rather than queueing', 'steer', 'steer', 'Steer', 'Queue'],
  ['still says queue when queueing is what is configured', 'queue', 'queue', 'Queue a follow-up', null],
  ['says interrupt in interrupt mode', 'interrupt', 'interrupt', 'Interrupt', null],
] as const)('%s', (_n, mode, enter, has, lacks) => {
  const labels = busyInputLabels(mode)
  expect(labels.enter).toBe(enter); expect(labels.placeholder).toContain(has)
  if (lacks) expect(labels.placeholder).not.toContain(lacks)
})
it('describes what Escape actually does, which depends on whether text is held', () => {
  for (const [mode, held, editing, want] of [['steer', 0, undefined, 'interrupt'], ['steer', 2, undefined, 'interrupt + clear queue'], ['queue', 1, undefined, 'interrupt + clear queue'], ['queue', 1, true, 'cancel edit']] as const) {
    expect(busyInputLabels(mode, held, editing).escape).toBe(want)
  }
})
