// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { spawnSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { useStore } from '@nanostores/react'
import { useCallback, useMemo, useState } from 'react'

import { useCompletion } from '../hooks/useCompletion.js'
import { useInputHistory } from '../hooks/useInputHistory.js'
import { useQueue } from '../hooks/useQueue.js'
import { isUsableClipboardText, readClipboardText } from '../lib/clipboard.js'
import { takeEarlyInputText } from '../lib/earlyInput.js'
import { resolveEditor } from '../lib/editor.js'
import { readOsc52Clipboard } from '../lib/osc52.js'
import { storePasteSnippet, tagPasteToken } from '../lib/pasteStore.js'
import { useStdin, withTerminalSuspended } from '../lib/terminalRuntime.opentui.js'
import { isRemoteShellSession } from '../lib/terminalSetup.js'
import { pasteTokenLabel, stripTrailingPasteNewlines } from '../lib/text.js'
import type { PasteEvent } from '../protocol/paste.js'
import type { MaybePromise, PasteSnippet, UseComposerStateOptions, UseComposerStateResult } from './interfaces.js'
import { $isBlocked } from './overlayStore.js'
import { getUiState } from './uiStore.js'

const PASTE_SNIP_MAX_COUNT = 32
const PASTE_SNIP_MAX_TOTAL_BYTES = 4 * 1024 * 1024
const DROPPED_PATH_PREFIX_RE = /^(?:file:\/\/|~\/|\.\.?\/|["'](?:\/|~|[A-Za-z]:[/\\])|[A-Za-z]:[/\\])/

export async function readHotkeyClipboardText(
  querier: Parameters<typeof readOsc52Clipboard>[0],
  env: NodeJS.ProcessEnv = process.env,
  readText: typeof readClipboardText = readClipboardText,
  readOsc52: typeof readOsc52Clipboard = readOsc52Clipboard
): Promise<null | string> {
  const [first, second] = isRemoteShellSession(env)
    ? [() => readOsc52(querier), readText]
    : [readText, () => readOsc52(querier)]
  const a = await first()
  if (isUsableClipboardText(a)) return a
  const b = await second()
  return isUsableClipboardText(b) ? b : null
}

const trimSnips = (snips: PasteSnippet[]): PasteSnippet[] => {
  let total = 0
  const out: PasteSnippet[] = []
  for (let i = snips.length - 1; i >= 0; i--) {
    const snip = snips[i]!
    if (out.length >= PASTE_SNIP_MAX_COUNT || total + snip.text.length > PASTE_SNIP_MAX_TOTAL_BYTES) break
    total += snip.text.length
    out.unshift(snip)
  }
  return out.length === snips.length ? snips : out
}

function insertAtCursor(value: string, cursor: number, text: string): { cursor: number; value: string } {
  const lead = cursor > 0 && !/\s/.test(value[cursor - 1] ?? '') ? ' ' : ''
  const tail = cursor < value.length && !/\s/.test(value[cursor] ?? '') ? ' ' : ''
  const insert = `${lead}${text}${tail}`
  return { cursor: cursor + insert.length, value: value.slice(0, cursor) + insert + value.slice(cursor) }
}

export function looksLikeDroppedPath(text: string): boolean {
  const trimmed = text.trim()
  if (!trimmed || trimmed.includes('\n')) return false
  if (DROPPED_PATH_PREFIX_RE.test(trimmed)) return true
  if (trimmed.startsWith('/')) {
    const rest = trimmed.slice(1).split(/\s/, 1)[0] ?? ''
    return rest.includes('/') || rest.includes('.')
  }
  return false
}

export function useComposerState({
  catalog, gw, onClipboardPaste, onDroppedPath, submitRef
}: UseComposerStateOptions): UseComposerStateResult {
  const [input, setInput] = useState(takeEarlyInputText)
  const [inputBuf, setInputBuf] = useState<string[]>([])
  const [pasteSnips, setPasteSnips] = useState<PasteSnippet[]>([])
  const isBlocked = useStore($isBlocked)
  const { querier } = useStdin() as { querier: Parameters<typeof readOsc52Clipboard>[0] }

  const {
    activateSessionQueue, queueRef, queueEditRef, queuedDisplay, queueEditIdx,
    enqueue, dequeue, holdForSwitch, releaseSwitchHold, removeQ, replaceQ, setQueueEdit, syncQueue
  } = useQueue()
  const { historyRef, historyIdx, setHistoryIdx, historyDraftRef, pushHistory } = useInputHistory()
  const { completions, compIdx, setCompIdx, compReplace, dismissCompletions } = useCompletion(input, isBlocked, gw, catalog)

  const clearIn = useCallback(() => {
    setInput(''); setInputBuf([]); setPasteSnips([]); setQueueEdit(null); setHistoryIdx(null)
    historyDraftRef.current = ''
  }, [historyDraftRef, setQueueEdit, setHistoryIdx])

  const handleResolvedPaste = useCallback(
    async ({ bracketed, cursor, text, value }: Omit<PasteEvent, 'hotkey'>): Promise<null | { cursor: number; value: string }> => {
      const cleaned = stripTrailingPasteNewlines(text)
      if (!cleaned || !/[^\n]/.test(cleaned)) {
        if (bracketed) void onClipboardPaste(true)
        return null
      }
      const maybeDropped =
        looksLikeDroppedPath(cleaned) ||
        (cleaned.includes('\n') && cleaned.split(/\r?\n/).every(line => !line.trim() || looksLikeDroppedPath(line)))
      if (maybeDropped && await onDroppedPath?.(cleaned)) return null

      const lineCount = cleaned.split('\n').length
      const { pasteCollapseLines, pasteCollapseChars } = getUiState()
      const collapse =
        (pasteCollapseLines > 0 && lineCount >= pasteCollapseLines) ||
        (pasteCollapseChars > 0 && cleaned.length >= pasteCollapseChars)
      if (!collapse) {
        return { cursor: cursor + cleaned.length, value: value.slice(0, cursor) + cleaned + value.slice(cursor) }
      }
      const hash = storePasteSnippet(cleaned)
      const label = pasteTokenLabel(cleaned, lineCount)
      const token = hash ? tagPasteToken(label, hash) : label
      setPasteSnips(prev => trimSnips([...prev, { label: token, text: cleaned }]))
      return insertAtCursor(value, cursor, token)
    },
    [onClipboardPaste, onDroppedPath]
  )

  const handleTextPaste = useCallback(
    ({ bracketed, cursor, hotkey, text, value }: PasteEvent): MaybePromise<null | { cursor: number; value: string }> => {
      if (!hotkey) return handleResolvedPaste({ bracketed: !!bracketed, cursor, text, value })
      return readHotkeyClipboardText(querier).then(async preferred => {
        if (isUsableClipboardText(preferred)) {
          void onClipboardPaste(true)
          return handleResolvedPaste({ bracketed: false, cursor, text: preferred, value })
        }
        void onClipboardPaste(false)
        return null
      })
    },
    [handleResolvedPaste, onClipboardPaste, querier]
  )

  const openEditor = useCallback(async () => {
    const dir = mkdtempSync(join(tmpdir(), 'xerxes-'))
    const file = join(dir, 'prompt.md')
    const [cmd, ...args] = resolveEditor()
    let exitCode: null | number = null
    try {
      writeFileSync(file, [...inputBuf, input].join('\n'))
      await withTerminalSuspended(async () => {
        exitCode = spawnSync(cmd!, [...args, file], { stdio: 'inherit' }).status
      })
      if (exitCode !== 0) return
      const text = readFileSync(file, 'utf8').trimEnd()
      if (!text) return
      setInput(''); setInputBuf([])
      submitRef.current(text)
    } finally {
      rmSync(dir, { force: true, recursive: true })
    }
  }, [input, inputBuf, submitRef])

  const actions = useMemo(
    () => ({
      activateSessionQueue, clearIn, dequeue, dismissCompletions, enqueue, handleTextPaste, holdForSwitch,
      openEditor, pushHistory, releaseSwitchHold, removeQueue: removeQ, replaceQueue: replaceQ,
      setCompIdx, setHistoryIdx, setInput, setInputBuf, setPasteSnips, setQueueEdit, syncQueue
    }),
    [
      activateSessionQueue, clearIn, dequeue, dismissCompletions, enqueue, handleTextPaste, holdForSwitch,
      openEditor, pushHistory, releaseSwitchHold, removeQ, replaceQ, setCompIdx, setHistoryIdx, setQueueEdit, syncQueue
    ]
  )

  const refs = useMemo(
    () => ({ historyDraftRef, historyRef, queueEditRef, queueRef, submitRef }),
    [historyDraftRef, historyRef, queueEditRef, queueRef, submitRef]
  )

  const state = useMemo(
    () => ({ compIdx, compReplace, completions, historyIdx, input, inputBuf, pasteSnips, queueEditIdx, queuedDisplay }),
    [compIdx, compReplace, completions, historyIdx, input, inputBuf, pasteSnips, queueEditIdx, queuedDisplay]
  )

  return { actions, refs, state }
}
