// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'

import { formatTurnLedgerFacts, ledgerDuration } from '../opentui/messageLine.js'

describe('turn receipt', () => {
  it('reads seconds, then minutes, then hours', () => {
    expect(ledgerDuration(4.24)).toBe('4.2s')
    expect(ledgerDuration(83.4)).toBe('1m 23s')
    expect(ledgerDuration(7500)).toBe('2h 5m')
  })

  it('stays silent on normal completed turns and formats abnormal or failing-check receipts cleanly', () => {
    expect(formatTurnLedgerFacts({ seconds: 11.4, tools: 0 }).facts).toEqual([])
    expect(formatTurnLedgerFacts({ seconds: 11.4, tools: 6 }).facts).toEqual([])
    expect(formatTurnLedgerFacts({ outcome: 'completed', seconds: 11.4, tools: 6 }).facts).toEqual([])
    expect(formatTurnLedgerFacts({ outcome: 'objective_verified', seconds: 11.4, tools: 2 }).facts).toEqual([])
    expect(formatTurnLedgerFacts({ outcome: 'aborted', seconds: 4.2, tools: 0 }).facts).toEqual(['Interrupted', '4.2s'])
    expect(formatTurnLedgerFacts({ checksFailing: 2, seconds: 11.4, tools: 0 }).facts).toEqual(['2 checks failing', '11.4s'])
    expect(formatTurnLedgerFacts({ outcome: undefined, seconds: 0, tools: 0 }).facts).toEqual([])
  })

  it('drops secondary tool count gracefully on narrow 40-column screens', () => {
    expect(formatTurnLedgerFacts({ cols: 30, outcome: 'aborted', seconds: 11.4, tools: 6 }).facts).toEqual(['Interrupted', '11.4s'])
  })
})
