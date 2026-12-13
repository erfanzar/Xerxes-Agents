// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { TYPING_IDLE_MS } from '../config/timing.js'
import { providerPromptCancelAnswer } from '../domain/providerPrompt.js'
import type { ApprovalRespondResponse, ConfigSetResponse, SecretRespondResponse, SudoRespondResponse, VoiceRecordResponse } from '../gatewayTypes.js'
import { isCompletionMenuVisible } from '../lib/completion.js'
import { copyLatestAssistantMessage } from '../lib/copyText.js'
import { isAction, isCopyShortcut, isMac, isVoiceToggleKey } from '../lib/platform.js'
import { computePrecisionWheelStep, initPrecisionWheel } from '../lib/precisionWheel.js'
import { forceRedraw, useInput } from '../lib/terminalRuntime.opentui.js'
import { computeWheelStep, initWheelAccelForHost } from '../lib/wheelAccel.js'
import { focusComposerOnPrintableInput } from './composerFocus.js'
import { getInputSelection } from './inputSelectionStore.js'
import type { InputHandlerContext, InputHandlerResult, OverlayState } from './interfaces.js'
import { $isBlocked, $overlayState, clearApprovalOverlay, dismissOpenOverlayPatch, getOverlayState, patchOverlayState } from './overlayStore.js'
import { toggleAllThinking } from './thinkingVisibilityStore.js'
import { turnController } from './turnController.js'
import { patchTurnState } from './turnStore.js'
import { getUiState, patchUiState } from './uiStore.js'

const isCtrl = (key: { ctrl: boolean }, ch: string, target: string) => key.ctrl && ch.toLowerCase() === target
const MODE_CYCLE = ['code', 'researcher', 'plan', 'objective'] as const
export const CTRL_C_EXIT_WINDOW_MS = 2_000

export function ctrlCConfirmsExit(armedAt: number | null, now: number): boolean {
  return armedAt !== null && now - armedAt < CTRL_C_EXIT_WINDOW_MS
}

const nextInteractionMode = (current: string | undefined): string => {
  const idx = MODE_CYCLE.indexOf((current || 'code') as (typeof MODE_CYCLE)[number])
  return MODE_CYCLE[(idx + 1) % MODE_CYCLE.length] ?? 'code'
}

export function shouldFallThroughForScroll(
  key: { downArrow: boolean; pageDown: boolean; pageUp: boolean; shift: boolean; upArrow: boolean; wheelDown: boolean; wheelUp: boolean },
  options?: { readonly approvalActive?: boolean }
): boolean {
  return (
    key.wheelUp || key.wheelDown ||
    ((key.pageUp || key.pageDown) && (!options?.approvalActive || key.shift)) ||
    (key.shift && (key.upArrow || key.downArrow))
  )
}

export interface OverlayCtrlCHandlers {
  readonly answerClarify: (answer: string) => unknown
  readonly denyApproval: (requestId: string) => unknown
  readonly cancelSudo: (requestId: string) => unknown
  readonly cancelSecret: (requestId: string) => unknown
  readonly patchOverlay: (patch: Partial<OverlayState>) => unknown
}

export function dismissOverlayForCtrlC(state: OverlayState, handlers: OverlayCtrlCHandlers): boolean {
  if (state.clarify) { handlers.answerClarify(providerPromptCancelAnswer(state.clarify)); return true }
  if (state.approval) { handlers.denyApproval(state.approval.requestId); return true }
  if (state.sudo) { handlers.cancelSudo(state.sudo.requestId); return true }
  if (state.secret) { handlers.cancelSecret(state.secret.requestId); return true }
  const patch = dismissOpenOverlayPatch(state)
  if (!patch) return false
  handlers.patchOverlay(patch)
  return true
}

export function applyVoiceRecordResponse(
  response: null | VoiceRecordResponse,
  starting: boolean,
  voice: Pick<InputHandlerContext['voice'], 'setProcessing' | 'setRecording'>,
  sys: (text: string) => void
) {
  if (!starting || response?.status === 'recording') return
  voice.setRecording(false)
  if (response?.status === 'busy') {
    voice.setProcessing(true)
    sys('voice: still transcribing; try again shortly')
  } else {
    voice.setProcessing(false)
  }
}

export function useInputHandlers(ctx: InputHandlerContext): InputHandlerResult {
  const { actions, composer, gateway, terminal, voice, wheelStep } = ctx
  const { actions: cActions, refs: cRefs, state: cState } = composer
  const overlay = useStore($overlayState)
  const isBlocked = useStore($isBlocked)
  const pagerPageSize = Math.max(5, (terminal.stdout?.rows ?? 24) - 10)
  const scrollIdleTimer = useRef<null | ReturnType<typeof setTimeout>>(null)
  const ctrlCExitArmedAt = useRef<null | number>(null)
  const wheelAccelRef = useRef(initWheelAccelForHost())
  const precisionWheelRef = useRef(initPrecisionWheel())

  useEffect(() => () => clearTimeout(scrollIdleTimer.current ?? undefined), [])

  const onRpcErr = (err: unknown) => actions.sys(`error: ${err instanceof Error ? err.message : String(err)}`)

  const scrollTranscript = (delta: number) => {
    if (getUiState().busy) {
      turnController.boostStreamingForScroll()
      clearTimeout(scrollIdleTimer.current ?? undefined)
      scrollIdleTimer.current = setTimeout(() => { scrollIdleTimer.current = null; turnController.relaxStreaming() }, TYPING_IDLE_MS)
    }
    terminal.scrollWithSelection(delta)
  }

  const cancelOverlayFromCtrlC = () =>
    dismissOverlayForCtrlC(getOverlayState(), {
      answerClarify: answer => actions.answerClarify(answer),
      denyApproval: requestId =>
        gateway.rpc<ApprovalRespondResponse>('approval.respond', { choice: 'deny', request_id: requestId, session_id: getUiState().sid })
          .then(r => r && (clearApprovalOverlay(requestId), patchTurnState({ outcome: 'denied' })))
          .catch(onRpcErr),
      cancelSudo: requestId =>
        gateway.rpc<SudoRespondResponse>('sudo.respond', { password: '', request_id: requestId })
          .then(r => r && (patchOverlayState({ sudo: null }), actions.sys('sudo cancelled')))
          .catch(onRpcErr),
      cancelSecret: requestId =>
        gateway.rpc<SecretRespondResponse>('secret.respond', { request_id: requestId, value: '' })
          .then(r => r && (patchOverlayState({ secret: null }), actions.sys('secret entry cancelled')))
          .catch(onRpcErr),
      patchOverlay: patch => patchOverlayState(patch)
    })

  const cycleQueue = (dir: 1 | -1) => {
    const len = cRefs.queueRef.current.length
    if (!len) return false
    const index = cState.queueEditIdx === null ? (dir > 0 ? 0 : len - 1) : (cState.queueEditIdx + dir + len) % len
    cActions.setQueueEdit(index)
    cActions.setHistoryIdx(null)
    cActions.setInput(cRefs.queueRef.current[index]?.displayText ?? '')
    return true
  }

  const cycleHistory = (dir: 1 | -1) => {
    const h = cRefs.historyRef.current, cur = cState.historyIdx
    if (dir < 0) {
      if (!h.length) return
      if (cur === null) cRefs.historyDraftRef.current = cState.input
      const index = cur === null ? h.length - 1 : Math.max(0, cur - 1)
      cActions.setHistoryIdx(index); cActions.setQueueEdit(null); cActions.setInput(h[index] ?? '')
      return
    }
    if (cur === null) return
    const next = cur + 1
    if (next >= h.length) { cActions.setHistoryIdx(null); cActions.setInput(cRefs.historyDraftRef.current) }
    else { cActions.setHistoryIdx(next); cActions.setInput(h[next] ?? '') }
  }

  const voiceRecordToggle = () =>
    actions.sys('voice capture is unavailable in this native Bun TUI; recording shortcuts are disabled.')

  useInput((ch, key) => {
    const live = getUiState()

    if (isBlocked) {
      const promptOverlay = overlay.approval || overlay.clarify || overlay.confirm
      const fallThroughForScroll = Boolean(promptOverlay && shouldFallThroughForScroll(key, { approvalActive: Boolean(overlay.approval) }))
      if (promptOverlay && !fallThroughForScroll) {
        if (isCtrl(key, ch, 'c')) cancelOverlayFromCtrlC()
        return
      }
      if (overlay.pager) {
        if (key.escape || isCtrl(key, ch, 'c') || ch === 'q') return patchOverlayState({ pager: null })
        const move = (delta: number | 'top' | 'bottom', closeAtEnd = false) =>
          patchOverlayState(prev => {
            if (!prev.pager) return prev
            const { lines, offset } = prev.pager
            const max = Math.max(0, lines.length - pagerPageSize)
            if (closeAtEnd && offset >= max) return { ...prev, pager: null }
            const step = delta === 'top' ? -lines.length : delta === 'bottom' ? lines.length : delta
            const next = Math.max(0, Math.min(offset + step, max))
            return next === offset ? prev : { ...prev, pager: { ...prev.pager, offset: next } }
          })
        if (key.upArrow || ch === 'k') return move(-1)
        if (key.downArrow || ch === 'j') return move(1)
        if (key.pageUp || ch === 'b' || isCtrl(key, ch, 'b')) return move(-pagerPageSize)
        if (ch === 'g') return move('top')
        if (ch === 'G') return move('bottom')
        if (key.return || ch === ' ' || key.pageDown || isCtrl(key, ch, 'f')) move(pagerPageSize, true)
        return
      }
      if (isCtrl(key, ch, 'c')) cancelOverlayFromCtrlC()
      else if (key.escape && overlay.sessions) patchOverlayState({ sessions: false })
      else if (key.escape && overlay.copyPicker) patchOverlayState({ copyPicker: null })
      if (!fallThroughForScroll) return
    }

    focusComposerOnPrintableInput(ch, key)

    const completionVisible = cState.completions.length > 0 && isCompletionMenuVisible(terminal.stdout?.rows ?? 24)
    if (completionVisible && cState.input && cState.historyIdx === null && (key.upArrow || key.downArrow)) {
      const len = cState.completions.length
      return cActions.setCompIdx(i => (key.upArrow ? (i - 1 + len) % len : (i + 1) % len))
    }

    if (key.wheelUp || key.wheelDown) {
      const dir: -1 | 1 = key.wheelUp ? -1 : 1, now = Date.now()
      const precision = computePrecisionWheelStep(precisionWheelRef.current, dir, key.meta || key.ctrl, now)
      if (precision.active) {
        if (precision.entered) wheelAccelRef.current = initWheelAccelForHost()
        return precision.rows ? scrollTranscript(dir * wheelStep) : undefined
      }
      const rows = computeWheelStep(wheelAccelRef.current, dir, now)
      return rows ? scrollTranscript(dir * rows * wheelStep) : undefined
    }

    if (key.shift && (key.upArrow || key.downArrow)) return scrollTranscript(key.upArrow ? -1 : 1)
    if (key.pageUp || key.pageDown) {
      const vp = terminal.scrollRef.current?.getViewportHeight() ?? Math.max(6, (terminal.stdout?.rows ?? 24) - 8)
      const step = Math.max(4, Math.floor(vp / 2))
      return scrollTranscript(key.pageUp ? -step : step)
    }

    if (key.escape) {
      if (isVoiceToggleKey(key, ch, voice.recordKey)) return voiceRecordToggle()
      if (cState.queueEditIdx !== null) return cActions.clearIn()
      if (terminal.hasSelection) return terminal.selection.clearSelection()
      if (completionVisible) return cActions.dismissCompletions()
      if (live.busy && live.sid) {
        if (cRefs.queueRef.current.length) {
          cRefs.queueRef.current.splice(0); cActions.syncQueue(); cActions.setQueueEdit(null); cActions.setInput('')
        }
        return turnController.interruptTurn({ gw: gateway.gw, sid: live.sid, sys: actions.sys })
      }
    }

    if ((key.upArrow || key.downArrow) && !cState.inputBuf.length) {
      const inputSel = getInputSelection()
      const cursor = inputSel && inputSel.start === inputSel.end ? inputSel.start : null
      if (key.upArrow && (!cState.input || (cursor !== null && cState.input.lastIndexOf('\n', Math.max(0, cursor - 1)) < 0))) {
        cycleQueue(1) || cycleHistory(-1); return
      }
      if (key.downArrow && (!cState.input || (cursor !== null && cState.input.indexOf('\n', cursor) < 0) || cState.historyIdx !== null)) {
        cycleQueue(-1) || cycleHistory(1); return
      }
    }

    if (isCopyShortcut(key, ch)) {
      if (terminal.hasSelection) return void terminal.selection.copySelection()
      const inputSel = getInputSelection()
      if (inputSel && inputSel.end > inputSel.start) { inputSel.clear(); return }
      if (isMac) return
    }

    if (isCtrl(key, ch, 'x')) {
      if (cState.queueEditIdx !== null) { cActions.removeQueue(cState.queueEditIdx); return cActions.clearIn() }
      return patchOverlayState({ sessions: true })
    }
    if (isCtrl(key, ch, 'o')) return void copyLatestAssistantMessage(actions.getHistoryItems()).then(actions.sys)
    if (isCtrl(key, ch, 't')) return toggleAllThinking()

    if (isCtrl(key, ch, 'c')) {
      if (live.busy && live.sid) {
        ctrlCExitArmedAt.current = null
        return turnController.interruptTurn({ gw: gateway.gw, sid: live.sid, sys: actions.sys })
      }
      if (cState.input || cState.inputBuf.length) { ctrlCExitArmedAt.current = null; return cActions.clearIn() }
      const now = Date.now()
      if (ctrlCConfirmsExit(ctrlCExitArmedAt.current, now)) { ctrlCExitArmedAt.current = null; return actions.die() }
      ctrlCExitArmedAt.current = now
      return actions.sys('Press Ctrl+C again to exit')
    }

    if (isAction(key, ch, 'd')) return actions.die()
    if (isAction(key, ch, 'l')) { terminal.selection.clearSelection(); forceRedraw(terminal.stdout ?? process.stdout); return }
    if (isVoiceToggleKey(key, ch, voice.recordKey)) return voiceRecordToggle()
    if (ch.toLowerCase() === 'g' && (isAction(key, ch, 'g') || key.meta)) {
      return void cActions.openEditor().catch((err: unknown) =>
        actions.sys(err instanceof Error ? `failed to open editor: ${err.message}` : 'failed to open editor')
      )
    }

    if (key.tab) {
      if (!completionVisible) {
        if (!live.sid) return void actions.sys('mode switch needs an active session')
        const target = nextInteractionMode(getUiState().info?.mode)
        return void gateway.rpc<ConfigSetResponse>('config.set', { key: 'mode', session_id: live.sid, value: target })
          .then(r => r && patchUiState(s => ({ ...s, info: s.info ? { ...s.info, mode: r.value || target } : s.info })))
          .catch(onRpcErr)
      }
      const row = cState.completions[cState.compIdx]
      if (row?.text) {
        const text = cState.input.startsWith('/') && row.text.startsWith('/') && cState.compReplace > 0 ? row.text.slice(1) : row.text
        cActions.setInput(cState.input.slice(0, cState.compReplace) + text)
      }
      return
    }

    if (isAction(key, ch, 'k') && cRefs.queueRef.current.length && live.sid) {
      const next = cActions.dequeue()
      if (next) { cActions.setQueueEdit(null); actions.dispatchQueuedSubmission(next) }
    }
  })

  return { pagerPageSize }
}
