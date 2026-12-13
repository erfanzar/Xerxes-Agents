// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { EventEmitter } from 'node:events'
import { useEffect } from 'react'

import type { KeyEvent } from '@opentui/core'
import { useKeyboard } from '@opentui/react'

import { applyMouseTracking, destroyActiveRenderer, forceRendererRepaint, getActiveRenderer } from '../opentui/rendererSingleton.js'

export { applyMouseTracking }

export const stringWidth: (s: string) => number =
  typeof Bun !== 'undefined' && typeof Bun.stringWidth === 'function' ? Bun.stringWidth : s => s.length

const naiveWrap = (input: string, columns: number): string =>
  input.split('\n').map(line => {
    const out: string[] = []
    for (let i = 0; i < line.length; i += columns) out.push(line.slice(i, i + columns))
    return out.join('\n') || line
  }).join('\n')

export const wrapAnsi: (input: string, columns: number, options?: { hard?: boolean; wordWrap?: boolean; trim?: boolean }) => string =
  typeof Bun !== 'undefined' && typeof Bun.wrapAnsi === 'function' ? Bun.wrapAnsi : naiveWrap

export const isXtermJs = (): boolean => process.env.TERM_PROGRAM === 'vscode' || Boolean(process.env.VSCODE_PID)
export const scrollFastPathStats = { captured: 0, taken: 0, declined: { noPrevScreen: 0, heightDeltaMismatch: 0, other: 0 } }
export const forceRedraw = (_stdout?: NodeJS.WriteStream): boolean => forceRendererRepaint()
export const releaseTerminalCaches = (_level?: 'all' | 'half') => ({ lineWidth: 0, slice: 0, width: 0, wrap: 0 })

interface SuspendableRenderer { requestRender: () => void; resume: () => void; suspend: () => void }
let terminalSuspensionDepth = 0
let suspendedRenderer: SuspendableRenderer | null = null

export async function runWithTerminalSuspended(renderer: SuspendableRenderer | null, run: () => Promise<void>): Promise<void> {
  const owns = terminalSuspensionDepth === 0
  terminalSuspensionDepth++
  if (owns) {
    suspendedRenderer = renderer
    try { renderer?.suspend() } catch (err) { terminalSuspensionDepth--; suspendedRenderer = null; throw err }
  }
  let runFailed = false
  try { await run() } catch (err) { runFailed = true; throw err } finally {
    terminalSuspensionDepth--
    if (terminalSuspensionDepth === 0) {
      const target = suspendedRenderer
      let restoreError: unknown, restoreFailed = false
      suspendedRenderer = null
      try { target?.resume() } catch (err) { restoreError = err; restoreFailed = true }
      try { target?.requestRender() } catch (err) { if (!restoreFailed) { restoreError = err; restoreFailed = true } }
      if (restoreFailed && !runFailed) throw restoreError
    }
  }
}

export const withTerminalSuspended = async (run: () => Promise<void>): Promise<void> =>
  runWithTerminalSuspended(getActiveRenderer(), run)

export const useApp = (): { readonly exit: (error?: Error) => void } => ({
  exit: (error?: Error) => { destroyActiveRenderer(); process.exit(error ? 1 : 0) },
})

const guardedStdout = new Proxy(process.stdout, {
  get(target, prop, receiver) {
    if (prop === 'write') return () => true
    const value = Reflect.get(target, prop, receiver)
    return typeof value === 'function' ? value.bind(target) : value
  },
}) as NodeJS.WriteStream

export const useStdout = (): { readonly stdout?: NodeJS.WriteStream } => ({ stdout: guardedStdout })
export const useTerminalFocus = (): boolean => true

export function useTerminalTitle(title: string | null): void {
  useEffect(() => { if (title) getActiveRenderer()?.setTerminalTitle(title) }, [title])
}

interface SelectionService {
  captureScrolledRows: (firstRow: number, lastRow: number, side: 'above' | 'below') => void
  clearSelection: () => void
  copySelection: () => Promise<string>
  copySelectionNoClear: () => Promise<string>
  getState: () => unknown
  hasSelection: () => boolean
  moveFocus: (move: unknown) => void
  setSelectionBgColor: (color: string) => void
  shiftAnchor: (deltaRows: number, minRow: number, maxRow: number) => void
  shiftSelection: (deltaRows: number, minRow: number, maxRow: number) => void
  subscribe: (listener: () => void) => () => void
  version: () => number
}

const noop = () => {}
const NOOP_SELECTION: SelectionService = {
  copySelection: async () => '', copySelectionNoClear: async () => '', clearSelection: noop,
  hasSelection: () => false, getState: () => null, version: () => 0, subscribe: () => noop,
  shiftAnchor: noop, shiftSelection: noop, moveFocus: noop, captureScrolledRows: noop, setSelectionBgColor: noop,
}

export const useSelection = (): SelectionService => NOOP_SELECTION
export const useHasSelection = (): boolean => false

const stdinEmitter = new EventEmitter()
export const useStdin = () => ({ stdin: process.stdin, setRawMode: noop, isRawModeSupported: true, exitOnCtrlC: false, inputEmitter: stdinEmitter, querier: null })

interface ControllerKey {
  alt: boolean; backspace: boolean; ctrl: boolean; delete: boolean; downArrow: boolean; end: boolean
  escape: boolean; fn: boolean; home: boolean; leftArrow: boolean; meta: boolean; pageDown: boolean
  pageUp: boolean; return: boolean; rightArrow: boolean; shift: boolean; super: boolean; tab: boolean
  upArrow: boolean; wheelDown: boolean; wheelUp: boolean
}

const ENTER_NAMES = new Set(['enter', 'kpenter', 'linefeed', 'return'])
const NON_PRINTABLE_NAMES = new Set(['backspace', 'delete', 'down', 'end', 'escape', 'home', 'left', 'pagedown', 'pageup', 'right', 'tab', 'up', 'wheeldown', 'wheelup', ...ENTER_NAMES])

function controllerInputFromKeyEvent(event: KeyEvent): string {
  const name = event.name ?? ''
  if (NON_PRINTABLE_NAMES.has(name)) return ''
  if (name === 'space') return ' '
  if (event.ctrl || event.meta || event.option || event.super) return name
  const seq = event.sequence ?? ''
  return seq && seq[0] !== '\x1b' && seq.codePointAt(0)! >= 0x20 ? seq : ''
}

function controllerKeyFromKeyEvent(event: KeyEvent): ControllerKey {
  const name = event.name ?? '', superKey = Boolean(event.super), optionKey = Boolean(event.option)
  return {
    alt: optionKey || (Boolean(event.meta) && !superKey),
    backspace: name === 'backspace', ctrl: Boolean(event.ctrl), delete: name === 'delete',
    downArrow: name === 'down', end: name === 'end', escape: name === 'escape',
    fn: Boolean((event as KeyEvent & { fn?: boolean }).fn), home: name === 'home', leftArrow: name === 'left',
    meta: Boolean(event.meta) || optionKey || name === 'escape', pageDown: name === 'pagedown',
    pageUp: name === 'pageup', return: ENTER_NAMES.has(name), rightArrow: name === 'right',
    shift: Boolean(event.shift), super: superKey, tab: name === 'tab', upArrow: name === 'up',
    wheelDown: name === 'wheeldown', wheelUp: name === 'wheelup',
  }
}

function controllerOwnsTextareaKey(input: string, key: ControllerKey): boolean {
  if (key.tab || key.pageUp || key.pageDown || key.wheelUp || key.wheelDown) return true
  if (key.shift && (key.upArrow || key.downArrow)) return true
  const ch = input.toLowerCase(), actionMod = process.platform === 'darwin' ? key.meta || key.super : key.ctrl
  if (ch === 'c' && (key.ctrl || key.meta || key.super)) return true
  if (key.ctrl && (ch === 'x' || ch === 'o' || ch === 't' || ch === 'v')) return true
  if ((ch === 'd' || ch === 'l') && actionMod) return true
  return ch === 'g' && (actionMod || key.meta)
}

export function useInput(handler: (input: string, key: ControllerKey, event: unknown) => void, options?: { readonly isActive?: boolean }): void {
  const isActive = options?.isActive ?? true
  useKeyboard(event => {
    if (!isActive) return
    const input = controllerInputFromKeyEvent(event), key = controllerKeyFromKeyEvent(event)
    if (controllerOwnsTextareaKey(input, key)) event.preventDefault()
    handler(input, key, event)
  })
}
