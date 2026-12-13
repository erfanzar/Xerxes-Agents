// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
interface PageKeyEvent { ctrl?: boolean; meta?: boolean; name?: string; shift?: boolean; super?: boolean }

const isChord = (e: PageKeyEvent, letter: string): boolean =>
  e.name === letter && e.ctrl === true && !e.meta && !e.super && !e.shift

export const isPageUpKey = (e: PageKeyEvent): boolean => e.name === 'pageup' || isChord(e, 'b')
export const isPageDownKey = (e: PageKeyEvent): boolean => e.name === 'pagedown' || isChord(e, 'f')
export const PAGE_KEY_HINT = '⌃b/⌃f page'
