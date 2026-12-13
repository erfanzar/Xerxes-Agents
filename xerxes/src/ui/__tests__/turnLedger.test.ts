// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { formatTurnLedgerFacts, ledgerDuration } from '../opentui/messageLine.js'

it('reads seconds, then minutes, then hours', () => {
  for (const [sec, want] of [[4.24, '4.2s'], [83.4, '1m 23s'], [7500, '2h 5m']] as const) expect(ledgerDuration(sec)).toBe(want)
})
it('stays silent on normal completed turns and formats abnormal or failing-check receipts cleanly', () => {
  for (const [input, want] of [
    [{ seconds: 11.4, tools: 0 }, []], [{ seconds: 11.4, tools: 6 }, []], [{ outcome: 'completed', seconds: 11.4, tools: 6 }, []],
    [{ outcome: 'objective_verified', seconds: 11.4, tools: 2 }, []], [{ outcome: 'aborted', seconds: 4.2, tools: 0 }, ['Interrupted', '4.2s']],
    [{ checksFailing: 2, seconds: 11.4, tools: 0 }, ['2 checks failing', '11.4s']], [{ outcome: undefined, seconds: 0, tools: 0 }, []],
  ] as Array<[Parameters<typeof formatTurnLedgerFacts>[0], string[]]>) expect(formatTurnLedgerFacts(input).facts).toEqual(want)
})
it('drops secondary tool count gracefully on narrow 40-column screens', () => {
  expect(formatTurnLedgerFacts({ cols: 30, outcome: 'aborted', seconds: 11.4, tools: 6 }).facts).toEqual(['Interrupted', '11.4s'])
})
