// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, describe, expect, it } from 'vitest'
import {
  COMPOSER_DOUBLE_SPACE_MS, focusComposer, focusComposerOnPrintableInput, isComposerFocused,
  refocusComposerOnDoubleSpace, registerComposerFocusTarget, resetComposerFocusTracking
} from '../app/composerFocus.js'

function fakeTarget(focused = false) {
  const state = { focusCalls: 0, focused }
  return { state, get focused() { return state.focused }, focus() { state.focusCalls += 1; state.focused = true } }
}
const mount = (focused = false) => { const t = fakeTarget(focused); registerComposerFocusTarget(t); return t }

afterEach(() => { registerComposerFocusTarget(null); resetComposerFocusTracking() })

describe('composer automatic typing focus', () => {
  it('focuses an unfocused composer on the first printable character', () => {
    const target = mount(false)
    expect(focusComposerOnPrintableInput('h')).toBe(true); expect(target.state.focusCalls).toBe(1); expect(isComposerFocused()).toBe(true)
  })
  it('leaves shortcuts and navigation keys unfocused', () => {
    const target = mount(false)
    expect(focusComposerOnPrintableInput('h', { ctrl: true })).toBe(false)
    expect(focusComposerOnPrintableInput('left')).toBe(false); expect(target.state.focusCalls).toBe(0)
  })
  it('does not consume printable input when the composer is already focused', () => {
    const target = mount(true)
    expect(focusComposerOnPrintableInput('h')).toBe(false); expect(target.state.focusCalls).toBe(0)
  })
})

describe('composer double-space refocus', () => {
  it('stays inert on a single unfocused space and refocuses on the second within the window', () => {
    const target = mount(false)
    expect(refocusComposerOnDoubleSpace(1_000)).toBe(false); expect(target.state.focusCalls).toBe(0); expect(isComposerFocused()).toBe(false)
    expect(refocusComposerOnDoubleSpace(1_000 + COMPOSER_DOUBLE_SPACE_MS)).toBe(true); expect(target.state.focusCalls).toBe(1); expect(isComposerFocused()).toBe(true)
  })
  it('does not refocus when the two presses land outside the window', () => {
    const target = mount(false)
    expect(refocusComposerOnDoubleSpace(1_000)).toBe(false)
    expect(refocusComposerOnDoubleSpace(1_000 + COMPOSER_DOUBLE_SPACE_MS + 1)).toBe(false); expect(target.state.focusCalls).toBe(0)
  })
  it('stays inert while the composer is already focused and re-arms after a blur', () => {
    const target = mount(true)
    expect(refocusComposerOnDoubleSpace(1_000)).toBe(false); expect(refocusComposerOnDoubleSpace(1_050)).toBe(false); expect(target.state.focusCalls).toBe(0)
    target.state.focused = false
    expect(refocusComposerOnDoubleSpace(1_100)).toBe(false); expect(refocusComposerOnDoubleSpace(1_150)).toBe(true); expect(target.state.focusCalls).toBe(1)
  })
  it('is a no-op when no composer is registered', () => {
    expect([refocusComposerOnDoubleSpace(1_000), refocusComposerOnDoubleSpace(1_050), focusComposer()]).toEqual([false, false, false])
  })
  it('focusComposer refuses to steal focus from an already focused composer', () => {
    const target = mount(true)
    expect(focusComposer()).toBe(false); expect(target.state.focusCalls).toBe(0)
  })
  it('resets the gesture clock when the registered target changes (remount safety)', () => {
    mount(false); const second = fakeTarget(false)
    expect(refocusComposerOnDoubleSpace(1_000)).toBe(false)
    registerComposerFocusTarget(second)
    expect(refocusComposerOnDoubleSpace(1_050)).toBe(false); expect(second.state.focusCalls).toBe(0)
    expect(refocusComposerOnDoubleSpace(1_100)).toBe(true); expect(second.state.focusCalls).toBe(1)
  })
})
