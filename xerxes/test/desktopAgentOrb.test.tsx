// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { OrbEngine, wake } from '../src/desktop/renderer/AgentOrb.js'
import { orbStateOf } from '../src/desktop/renderer/RailStatus.js'
import { toolOrbState } from '../src/desktop/renderer/activityPhrase.js'
import type { Snapshot } from '../src/desktop/renderer/store.js'

const fakeCanvas = () => ({ width: 0, height: 0, getContext: () => null }) as unknown as HTMLCanvasElement

test('the canvas is sized in device pixels, capped at 2x', () => {
  const canvas = fakeCanvas()
  new OrbEngine(canvas, 20, { state: 'working', live: true }, 3)
  expect(canvas.width).toBe(40); expect(canvas.height).toBe(40)
})

test('a live orb settles into a still frame after its settle time', () => {
  const engine = new OrbEngine(fakeCanvas(), 64, { state: 'breathing', live: true, settleMs: 100 })
  expect(engine.wantsFrames()).toBe(true)
  engine.step(0.05); expect(engine.wantsFrames()).toBe(true)
  engine.step(0.06); expect(engine.wantsFrames()).toBe(false)
  engine.update({ state: 'solving', live: true, settleMs: 100 }); expect(engine.wantsFrames()).toBe(true)
})

test('a still or off-screen orb never asks for frames', () => {
  expect(new OrbEngine(fakeCanvas(), 20, { state: 'working', live: false }).wantsFrames()).toBe(false)
  const hidden = new OrbEngine(fakeCanvas(), 20, { state: 'working', live: true })
  hidden.visible = false; expect(hidden.wantsFrames()).toBe(false)
})

test("changing state switches to that state's tuned drawing", () => {
  const engine = new OrbEngine(fakeCanvas(), 20, { state: 'searching', live: true })
  expect(engine.mode).toBe('globe')
  engine.update({ state: 'shaping', live: true }); expect(engine.mode).toBe('morph')
})

test('the ticker does not arm without a visible document', () => { expect(() => wake()).not.toThrow() })

test('each kind of running tool picks a matching animation', () => {
  for (const [name, verb, state] of [['GrepTool', 'grep', 'searching'], ['ReadFile', 'read', 'searching'], ['FileEditTool', 'edit', 'shaping'], ['exec_command', 'run', 'working'], ['AgentTool', 'agent', 'connecting']] as const) {
    expect(toolOrbState({ name, verb })).toBe(state)
  }
})

test('the orb follows the turn: tools, streaming reply, reasoning, waiting', () => {
  const base = { turnActive: true, blocks: [] } as unknown as Snapshot
  expect(orbStateOf({ ...base, blocks: [{ kind: 'tools', id: 1, running: true, items: [{ id: 't', name: 'GrepTool', verb: 'grep', arg: 'x', dur: '', state: 'working' }] }] } as unknown as Snapshot)).toBe('searching')
  expect(orbStateOf({ ...base, blocks: [{ kind: 'agent', id: 1, text: 'hi', streaming: true }] } as unknown as Snapshot)).toBe('composing')
  expect(orbStateOf(base)).toBe('solving')
  expect(orbStateOf({ ...base, approval: {} } as unknown as Snapshot)).toBe('needs')
  expect(orbStateOf({ ...base, question: {} } as unknown as Snapshot)).toBe('needs')
  expect(orbStateOf({ ...base, turnActive: false })).toBe('breathing')
  expect(orbStateOf({ ...base, turnActive: false, submissionPending: true } as unknown as Snapshot)).toBe('connecting')
})

test('an orb with no settle time keeps moving (the welcome mark used to stop after nine seconds)', () => {
  const engine = new OrbEngine(fakeCanvas(), 64, { state: 'breathing', live: true })
  for (let s = 0; s < 600; s++) engine.step(1)
  expect(engine.wantsFrames()).toBe(true)
})
