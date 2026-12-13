// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { detectSensitive, prepareOutboundContext, restorePseudonyms, type OutboundSegment, type SensitiveKind } from '../src/security/contextPrep.js'

const CANARY = 'CANARY-7f3a91-do-not-leak'
const kindsOf = (text: string): SensitiveKind[] => detectSensitive(text).map(s => s.kind)
const slice = (text: string, i = 0): string => {
  const s = detectSensitive(text)[i]
  if (!s) throw new Error(`no span ${i} in ${JSON.stringify(text)}`)
  return text.slice(s.start, s.end)
}

describe('detectSensitive', () => {
  test('email', () => {
    const t = 'write to alice@example.com today'
    expect(kindsOf(t)).toEqual(['email'])
    expect(slice(t)).toBe('alice@example.com')
  })

  test('phone numbers', () => {
    expect(slice('call (415) 555-0132 now')).toBe('(415) 555-0132')
    expect(slice('call +1 415-555-0132 now')).toBe('+1 415-555-0132')
    expect(slice('call +44 20 7946 0958 now')).toBe('+44 20 7946 0958')
    const bare = detectSensitive('number 4155550132 end')
    expect(bare).toHaveLength(1)
    expect(bare[0]).toMatchObject({ kind: 'phone', confidence: 'medium' })
  })

  test('ssn', () => {
    const t = 'ssn 123-45-6789 on file'
    expect(kindsOf(t)).toEqual(['ssn'])
    expect(slice(t)).toBe('123-45-6789')
  })

  test('credit card passes Luhn, a near miss is rejected', () => {
    expect(kindsOf('card 4111 1111 1111 1111 end')).toEqual(['credit_card'])
    expect(slice('card 4111-1111-1111-1111 end')).toBe('4111-1111-1111-1111')
    expect(kindsOf('card 4111 1111 1111 1112 end')).toEqual([])
    expect(kindsOf('order 1234567890123456 shipped')).toEqual([])
  })

  test('iban is checksum-validated', () => {
    const t = 'pay GB82 WEST 1234 5698 7654 32 please'
    expect(kindsOf(t)).toEqual(['iban'])
    expect(slice(t)).toBe('GB82 WEST 1234 5698 7654 32')
    expect(kindsOf('pay GB82 WEST 1234 5698 7654 33 please')).toEqual([])
  })

  test('ip addresses', () => {
    expect(slice('host 192.168.1.10 up')).toBe('192.168.1.10')
    expect(kindsOf('host 2001:0db8:85a3:0000:0000:8a2e:0370:7334 up')).toEqual(['ip_address'])
    expect(kindsOf('version 999.1.1.1 shipped')).toEqual([])
  })

  test('api keys reuse the credential rules and cover only the secret', () => {
    const t = 'api_key=sk-abcdefghijklmnopqrstuv'
    const spans = detectSensitive(t)
    expect(spans).toHaveLength(1)
    expect(spans[0]?.kind).toBe('api_key')
    expect(slice(t)).toBe('sk-abcdefghijklmnopqrstuv')
    expect(slice('key AKIAABCDEFGHIJKLMNOP here')).toBe('AKIAABCDEFGHIJKLMNOP')
    expect(slice('Authorization: Bearer abcdef0123456789abcdef')).toBe('abcdef0123456789abcdef')
  })

  test('person name hints are medium confidence', () => {
    expect(detectSensitive('ask Dr. Alice Smith about it')[0]).toMatchObject({ kind: 'person_name_hint', confidence: 'medium' })
    expect(slice('hello, My name is Bob Jones and I')).toBe('Bob Jones')
  })

  test('clean text yields nothing', () => {
    expect(detectSensitive('refactor the parser and add a test for empty input')).toEqual([])
  })

  test('spans are sorted and overlaps merged', () => {
    const spans = detectSensitive('b@example.com then 123-45-6789 then a@example.com')
    expect(spans.map(s => s.kind)).toEqual(['email', 'ssn', 'email'])
    for (let i = 1; i < spans.length; i++) expect(spans[i]!.start).toBeGreaterThanOrEqual(spans[i - 1]!.end)
  })

  test('custom patterns are detected as custom', () => {
    const t = 'see PROJ-1234 and PROJ-99', spans = detectSensitive(t, [{ name: 'ticket', pattern: 'PROJ-\\d{4}' }])
    expect(spans).toHaveLength(1)
    expect(spans[0]?.kind).toBe('custom')
    expect(t.slice(spans[0]?.start, spans[0]?.end)).toBe('PROJ-1234')
  })

  test('invalid custom patterns throw a ValidationError', () => {
    for (const p of [{ name: 'bad', pattern: '(' }, { name: 'empty', pattern: 'x*' }, { name: 'long', pattern: 'a'.repeat(257) }]) {
      expect(() => detectSensitive('x', [p])).toThrow(ValidationError)
    }
    const many = Array.from({ length: 65 }, (_, i) => ({ name: `p${i}`, pattern: `z${i}` }))
    expect(() => detectSensitive('x', many)).toThrow(ValidationError)
    expect(() => detectSensitive('x', many.slice(0, 64))).not.toThrow()
  })
})

describe('prepareOutboundContext', () => {
  const shareable = (id: string, text: string): OutboundSegment => ({ id, text, sensitivity: 'shareable' })

  test('off mode is byte-identical and does no detection', () => {
    const segments: OutboundSegment[] = [shareable('a', 'mail alice@example.com ssn 123-45-6789'), { id: 'b', text: `private ${CANARY}`, sensitivity: 'private' }]
    const p = prepareOutboundContext({ segments, mode: 'off' })
    expect(p).toMatchObject({ text: segments.map(s => s.text).join('\n\n'), findings: 0, withheld: [], needsApproval: false })
    expect(p.pseudonyms.size).toBe(0)
    expect(p.segments.map(s => s.action)).toEqual(['kept', 'kept'])
  })

  test('a private segment is withheld even when it is clean', () => {
    const p = prepareOutboundContext({ segments: [{ id: 'notes', text: `nothing sensitive here ${CANARY}`, sensitivity: 'private', source: `/private/${CANARY}.txt` }], mode: 'auto' })
    expect(p).toMatchObject({ text: '[withheld: private segment notes]', withheld: ['notes'], segments: [{ id: 'notes', action: 'withheld', findings: 0 }] })
    expect(p.text).not.toContain(CANARY)
    expect(p.summary).not.toContain(CANARY)
  })

  test('a canary inside a private segment never reaches text, summary or pseudonyms', () => {
    const p = prepareOutboundContext({ segments: [{ id: 'secret', text: `${CANARY} carol@example.com 123-45-6789`, sensitivity: 'private' }, shareable('pub', 'public bob@example.com')], mode: 'suggest' })
    expect(p.text).not.toContain(CANARY)
    expect(p.summary).not.toContain(CANARY)
    expect(p.text).not.toContain('carol')
    expect([...p.pseudonyms.values()]).toEqual(['bob@example.com'])
    expect(p.findings).toBe(1)
    expect(JSON.stringify(p.segments)).not.toContain(CANARY)
  })

  test('default rules mask high-confidence kinds and pseudonymize email', () => {
    const p = prepareOutboundContext({ segments: [shareable('a', 'ssn 123-45-6789 mail alice@example.com ip 10.0.0.1')], mode: 'auto' })
    expect(p).toMatchObject({ text: 'ssn [redacted:ssn] mail <EMAIL_1> ip [redacted:ip_address]', findings: 3, segments: [{ id: 'a', action: 'redacted', findings: 3 }] })
    expect(p.pseudonyms.get('<EMAIL_1>')).toBe('alice@example.com')
  })

  test('person name hints are pseudonymized by default', () => {
    const p = prepareOutboundContext({ segments: [shareable('a', 'ask Dr. Alice Smith')], mode: 'auto' })
    expect(p.text).toBe('ask <PERSON_1>')
    expect(p.pseudonyms.get('<PERSON_1>')).toBe('Dr. Alice Smith')
  })

  test('suggest requires approval when something changed, auto does not', () => {
    const s = [shareable('a', 'mail alice@example.com')], clean = [shareable('a', 'plain text')], priv: OutboundSegment[] = [{ id: 'p', text: 'x', sensitivity: 'private' }]
    expect(prepareOutboundContext({ segments: s, mode: 'suggest' }).needsApproval).toBe(true)
    expect(prepareOutboundContext({ segments: s, mode: 'auto' }).needsApproval).toBe(false)
    expect(prepareOutboundContext({ segments: clean, mode: 'suggest' }).needsApproval).toBe(false)
    expect(prepareOutboundContext({ segments: priv, mode: 'suggest' }).needsApproval).toBe(true)
    expect(prepareOutboundContext({ segments: priv, mode: 'auto' }).needsApproval).toBe(false)
  })

  test('pseudonyms are stable within a call, across segments, and restorable', () => {
    const orig = [shareable('a', 'alice@example.com wrote to bob@example.com'), shareable('b', 'then alice@example.com replied')]
    const p = prepareOutboundContext({ segments: orig, mode: 'auto' })
    expect(p.text).toBe('<EMAIL_1> wrote to <EMAIL_2>\n\nthen <EMAIL_1> replied')
    expect(p.pseudonyms.size).toBe(2)
    expect(restorePseudonyms(p.text, p.pseudonyms)).toBe(orig.map(s => s.text).join('\n\n'))
    expect(restorePseudonyms('Tell <EMAIL_2> and <EMAIL_9>', p.pseudonyms)).toBe('Tell bob@example.com and <EMAIL_9>')
  })

  test('a placeholder already present in the source is never reused', () => {
    const p = prepareOutboundContext({ segments: [shareable('a', 'literal <EMAIL_1> and bob@example.com')], mode: 'auto' })
    expect(p.text).toBe('literal <EMAIL_1> and <EMAIL_2>')
    expect(restorePseudonyms(p.text, p.pseudonyms)).toBe('literal <EMAIL_1> and bob@example.com')
  })

  test('release rules can drop, allow and override the defaults', () => {
    const p = prepareOutboundContext({
      segments: [shareable('a', 'mail alice@example.com ssn 123-45-6789 ip 10.0.0.1')], mode: 'auto',
      rules: [{ kind: 'email', action: 'allow' }, { kind: 'ssn', action: 'drop' }, { kind: 'ip_address', action: 'pseudonymize' }],
    })
    expect(p.text).toBe('mail alice@example.com ssn  ip <IP_1>')
    expect(p.pseudonyms.get('<IP_1>')).toBe('10.0.0.1')
  })

  test('credentials can never be allowed through and bad rules are rejected', () => {
    const segments = [shareable('a', 'x')]
    expect(() => prepareOutboundContext({ segments, mode: 'auto', rules: [{ kind: 'api_key', action: 'allow' }] })).toThrow(ValidationError)
    expect(() => prepareOutboundContext({ segments, mode: 'auto', rules: [{ kind: 'email', action: 'delete' as never }] })).toThrow(ValidationError)
  })

  test('api keys are masked and the secret value is gone', () => {
    const p = prepareOutboundContext({ segments: [shareable('a', 'use api_key=sk-abcdefghijklmnopqrstuv for it')], mode: 'auto' })
    expect(p.text).toBe('use api_key=[redacted:api_key] for it')
    expect(p.text).not.toContain('sk-abcdefghijkl')
  })

  test('custom patterns are applied with the release rules', () => {
    const segments = [shareable('a', 'ticket PROJ-1234 is open')], customPatterns = [{ name: 'ticket', pattern: 'PROJ-\\d{4}' }]
    expect(prepareOutboundContext({ segments, mode: 'auto', customPatterns }).text).toBe('ticket [redacted:custom] is open')
    const abs = prepareOutboundContext({ segments, mode: 'auto', customPatterns, rules: [{ kind: 'custom', action: 'pseudonymize' }] })
    expect(abs.text).toBe('ticket <CUSTOM_1> is open')
    expect(abs.pseudonyms.get('<CUSTOM_1>')).toBe('PROJ-1234')
  })

  test('an invalid custom pattern throws before anything is prepared', () => {
    expect(() => prepareOutboundContext({ segments: [shareable('a', 'x')], mode: 'auto', customPatterns: [{ name: 'bad', pattern: '[' }] })).toThrow(ValidationError)
  })

  test('maxChars drops later shareable segments first and says so', () => {
    const p = prepareOutboundContext({ segments: [shareable('a', 'A'.repeat(10)), shareable('b', 'B'.repeat(10)), shareable('c', 'C'.repeat(10))], mode: 'auto', maxChars: 22 })
    expect(p).toMatchObject({ text: `${'A'.repeat(10)}\n\n${'B'.repeat(10)}`, withheld: ['c'], needsApproval: false })
    expect(p.segments.map(s => s.action)).toEqual(['kept', 'kept', 'withheld'])
    expect(p.summary).toContain('maxChars=22')
  })

  test('maxChars never drops a pseudonym the kept text still uses', () => {
    const p = prepareOutboundContext({ segments: [shareable('a', 'hi alice@example.com'), shareable('b', 'bob@example.com '.repeat(5))], mode: 'auto', maxChars: 25 })
    expect(p.withheld).toEqual(['b'])
    expect([...p.pseudonyms.keys()]).toEqual(['<EMAIL_1>'])
  })

  test('an invalid maxChars is rejected', () => {
    expect(() => prepareOutboundContext({ segments: [], mode: 'auto', maxChars: 0 })).toThrow(ValidationError)
  })
})
