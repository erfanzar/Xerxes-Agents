// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { TurnEffort } from '../src/streaming/turnEffort.js'
import type { ToolCall } from '../src/types/toolCalls.js'

const call = (name: string, inputs: Record<string, string> = {}): ToolCall => ({ id: 'c', type: 'function', function: { name, arguments: inputs } })

test('after ten web lookups the model is told to answer, and at twenty to stop', () => {
  const effort = new TurnEffort(), notes: (string | undefined)[] = []
  for (let i = 0; i < 20; i++) { effort.ran(call(i % 3 ? 'WebScraper' : 'DuckDuckGoSearch', { url: `https://a/${i}` }), false); notes.push(effort.endRound()) }
  expect(notes.flatMap((n, i) => n ? [i + 1] : [])).toEqual([10, 20])
  expect(notes[9]).toContain('[harness] You have made 10 web lookups')
  expect(notes[9]).toContain('one lookup for each item in a list')
  expect(notes[19]).toContain('stop looking and finish')
})

test('several lookups in one step count each, and give one note', () => {
  const effort = new TurnEffort()
  for (let i = 0; i < 12; i++) effort.ran(call('WebScraper'), i % 2 === 0)
  expect(effort.endRound()?.split('\n')).toHaveLength(1)
  expect(effort.endRound()).toBeUndefined()
})

test('the third version of one document asks for the rest in one go, the fifth says to finish', () => {
  const effort = new TurnEffort(), make = (): string | undefined => { effort.ran(call('PdfWriter', { path: '.work/check.pdf' }), false); return effort.endRound() }
  expect([make(), make()]).toEqual([undefined, undefined])
  expect(make()).toContain('".work/check.pdf" 3 times. List everything that is still wrong')
  expect(make()).toBeUndefined()
  expect(make()).toContain('Stop adjusting it')
})

test('other files, failed attempts, code and reading do not count; new words from the person start over', () => {
  const effort = new TurnEffort()
  for (const path of ['a.docx', 'b.docx', 'c.docx']) effort.ran(call('DocxWriter', { path }), false)
  for (let i = 0; i < 5; i++) { effort.ran(call('XlsxWriter', { path: 'x.xlsx' }), true); effort.ran(call('WriteFile', { file_path: 'a.ts' }), false); effort.ran(call('ReadFile', { file_path: 'a.docx' }), false) }
  expect(effort.endRound()).toBeUndefined()
  for (let i = 0; i < 2; i++) effort.ran(call('OfficeEditor', { path: 'a.docx', output_path: 'a.docx' }), false)
  expect(effort.endRound()).toContain('"a.docx" 3 times')
  effort.reset()
  for (let i = 0; i < 2; i++) effort.ran(call('OfficeEditor', { path: 'a.docx', output_path: 'a.docx' }), false)
  expect(effort.endRound()).toBeUndefined()
})
