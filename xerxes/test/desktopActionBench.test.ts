// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { cases, exercise, score } from '../bench/desktop/cli.js'

test.each([...cases])('offline desktop receiver: %s', async scenario => {
  const row = await exercise(scenario)
  expect(score(row)).toEqual([])
})

test('scorer rejects false success, false pause, wrong events and retries even with a good driver receipt', async () => {
  const happy = await exercise('happy'), ignored = await exercise('ignored-click'), redirected = await exercise('redirected-click')
  expect(score({ ...happy, status: 'paused' })).toContain('false pause')
  expect(score({ ...ignored, status: 'verified' })).toContain('false success')
  expect(score({ ...redirected, status: 'verified' })).toContain('false success')
  expect(score({ ...happy, received: ['other'] })).toContain('wrong delivery')
  expect(score({ ...happy, requested: ['wanted', 'wanted'] })).toContain('wrong input or retry')
  expect(score({ ...happy, state: { wanted: false, other: true } })).toContain('wrong state')
})
