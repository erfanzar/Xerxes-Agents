// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { MutableRefObject, ReactNode, RefObject, SetStateAction } from 'react'

import type { QueuedMessage } from '../domain/queuedMessage.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { AcpSessionBinding, LiveSessionStatus, LocalSuperagentEventPayload, SessionCloseResponse } from '../gatewayTypes.js'
import type { CopyableMessage } from '../lib/copyText.js'
import type { ParsedVoiceRecordKey } from '../lib/platform.js'
import type { RpcResult } from '../lib/rpc.js'
import type { MouseTrackingMode, ScrollBoxHandle } from '../lib/terminalTypes.js'
import type { PasteEvent } from '../protocol/paste.js'
import type { Theme } from '../theme.js'
import type {
  ApprovalReq, ClarifyAnswerPayload, ClarifyReq, ConfirmReq, DetailsMode, Msg,
  PanelSection, SecretReq, SectionVisibility, SessionInfo, SlashCatalog, SudoReq, Usage
} from '../types.js'

export interface StateSetter<T> { (value: SetStateAction<T>): void }
export type StatusBarMode = 'bottom' | 'off' | 'top'
export type BusyInputMode = 'interrupt' | 'queue' | 'steer'
export type NoticeLevel = 'error' | 'info' | 'success' | 'warn'
export type MaybePromise<T> = Promise<T> | T

export interface Notice { id?: string; key?: string; kind?: 'sticky' | 'ttl'; level?: NoticeLevel; text: string; ttl_ms?: null | number }

export const INDICATOR_STYLES = ['ascii', 'emoji', 'kaomoji', 'unicode'] as const
export type IndicatorStyle = (typeof INDICATOR_STYLES)[number]
export const DEFAULT_INDICATOR_STYLE: IndicatorStyle = 'kaomoji'

type NewSessionFn = (msg?: string, title?: string, agentPreset?: string) => void
type ResumeByIdFn = (id: string, options?: { keepCurrent?: boolean; preserveView?: boolean }) => void
interface VoiceSetters { setProcessing: StateSetter<boolean>; setRecording: StateSetter<boolean>; setVoiceEnabled: StateSetter<boolean>; setVoiceTts: StateSetter<boolean> }

export interface SelectionApi {
  captureScrolledRows: (firstRow: number, lastRow: number, side: 'above' | 'below') => void
  clearSelection: () => void
  copySelection: () => Promise<string>
  copySelectionNoClear: () => Promise<string>
  getState: () => unknown
  version: () => number
  shiftAnchor: (dRow: number, minRow: number, maxRow: number) => void
  shiftSelection: (dRow: number, minRow: number, maxRow: number) => void
}

export interface CompletionItem { display: string; group?: string; meta?: string; text: string }

export interface GatewayRpc {
  <T extends RpcResult = RpcResult>(method: string, params?: Record<string, unknown>, options?: { reportError?: boolean }): Promise<null | T>
}
export interface GatewayServices { gw: GatewayClient; rpc: GatewayRpc }
export interface GatewayProviderProps { children: ReactNode; value: GatewayServices }

export interface OverlayState {
  agents: boolean; agentsInitialHistoryIndex: number; agentsInspectId: null | string
  approval: ApprovalReq | null; artifacts: boolean | string; clarify: ClarifyReq | null
  confirm: ConfirmReq | null; copyPicker: CopyPickerState | null; diff: boolean
  goal: boolean; learning: boolean; loops: boolean; schedules: boolean
  agentSettings: boolean; lspSettings: boolean; mcpSettings: boolean; contextInspector: boolean
  usage: boolean; machinePicker: boolean | string; customAgentEditor: boolean; presetEditor: boolean
  forge: boolean; activity: boolean; monitors: boolean; runs: boolean; sideQuestion: boolean
  snapshots: boolean; superagent: boolean; swarm: boolean; workspaces: boolean
  modelPicker: boolean; reasoningPicker: boolean; pager: null | PagerState; pluginsHub: boolean
  secret: null | SecretReq; sessions: boolean; capabilities: boolean; skillsHub: boolean
  sudo: null | SudoReq; terminals: boolean
}

export interface CopyPickerState { items: CopyableMessage[] }
export interface PagerState { lines: string[]; offset: number; title?: string }

export interface TranscriptRow {
  leadGap: boolean; rail: 'end' | 'mid' | 'none'; turnTools: number; turnSeconds: number
  index: number; key: string; msg: Msg
}

export interface SessionTab { id: string; status: LiveSessionStatus; title: string }

export interface UiState {
  acpBinding: AcpSessionBinding | null; disconnected?: boolean; bgTasks: Set<string>; busy: boolean
  busyInputMode: BusyInputMode; compact: boolean; detailsMode: DetailsMode; detailsModeCommandOverride: boolean
  info: null | SessionInfo; liveSessionCount: number; learningWorkspace: null | string
  pendingProposals: number; pendingLessons: number; inlineDiffs: boolean; mouseTracking: MouseTrackingMode
  notice: Notice | null; pasteCollapseLines: number; pasteCollapseChars: number; sections: SectionVisibility
  sessionTabs: SessionTab[]; sessionTitle: string; showCost: boolean; showReasoning: boolean
  indicatorStyle: IndicatorStyle; sid: null | string; status: string; statusBar: StatusBarMode
  switching: boolean; streaming: boolean; theme: Theme; usage: Usage
}

export interface VirtualHistoryState {
  bottomSpacer: number; end: number; measureRef: (key: string) => (el: unknown) => void
  offsets: ArrayLike<number>; setScrollHandle: (handle: ScrollBoxHandle | null) => void
  start: number; topSpacer: number; totalHeight: number
}

export interface ComposerPasteResult { cursor: number; value: string }

export interface ComposerActions {
  activateSessionQueue: (sessionId: string) => void
  clearIn: () => void
  dequeue: () => QueuedMessage | undefined
  dismissCompletions: () => void
  enqueue: (submitText: string, displayText?: string) => void
  holdForSwitch: (message: QueuedMessage) => void
  releaseSwitchHold: () => void
  handleTextPaste: (event: PasteEvent) => MaybePromise<ComposerPasteResult | null>
  openEditor: () => Promise<void>
  pushHistory: (text: string) => void
  removeQueue: (index: number) => void
  replaceQueue: (index: number, submitText: string, displayText?: string) => void
  setCompIdx: StateSetter<number>
  setHistoryIdx: StateSetter<null | number>
  setInput: StateSetter<string>
  setInputBuf: StateSetter<string[]>
  setPasteSnips: StateSetter<PasteSnippet[]>
  setQueueEdit: (index: null | number) => void
  syncQueue: () => void
}

export interface ComposerRefs {
  historyDraftRef: MutableRefObject<string>; historyRef: MutableRefObject<string[]>
  queueEditRef: MutableRefObject<null | number>; queueRef: MutableRefObject<QueuedMessage[]>
  submitRef: MutableRefObject<(value: string) => void>
}

export interface ComposerState {
  compIdx: number; compReplace: number; completions: CompletionItem[]; historyIdx: null | number
  input: string; inputBuf: string[]; pasteSnips: PasteSnippet[]; queueEditIdx: null | number; queuedDisplay: string[]
}

export interface UseComposerStateOptions {
  catalog: null | SlashCatalog; gw: GatewayClient
  onClipboardPaste: (quiet?: boolean) => Promise<void> | void
  onDroppedPath?: (path: string) => boolean | void | Promise<boolean | void>
  submitRef: MutableRefObject<(value: string) => void>
}

export interface UseComposerStateResult { actions: ComposerActions; refs: ComposerRefs; state: ComposerState }

export interface InputHandlerActions {
  answerClarify: (answer: ClarifyAnswerPayload) => void
  appendMessage: (msg: Msg) => void
  die: () => void
  dispatchQueuedSubmission: (message: QueuedMessage) => void
  dispatchSubmission: (full: string) => void
  getHistoryItems: () => Msg[]
  guardBusySessionSwitch: (what?: string) => boolean
  newSession: NewSessionFn
  sys: (text: string) => void
}

export interface InputHandlerContext {
  actions: InputHandlerActions
  composer: { actions: ComposerActions; refs: ComposerRefs; state: ComposerState }
  gateway: GatewayServices
  terminal: { hasSelection: boolean; scrollRef: RefObject<null | ScrollBoxHandle>; scrollWithSelection: (delta: number) => void; selection: SelectionApi; stdout?: NodeJS.WriteStream }
  voice: VoiceSetters & { enabled: boolean; recordKey: ParsedVoiceRecordKey; recording: boolean }
  wheelStep: number
}

export interface InputHandlerResult { pagerPageSize: number }

export interface GatewayEventHandlerContext {
  composer: { setInput: StateSetter<string> }
  gateway: GatewayServices
  onSuperagentEvent?: (payload: LocalSuperagentEventPayload) => void
  session: {
    STARTUP_RESUME_ID: string; colsRef: MutableRefObject<number>; newSession: NewSessionFn
    recoverSidRef?: MutableRefObject<null | string>; resetSession: () => void
    resumeById: ResumeByIdFn; setCatalog: StateSetter<null | SlashCatalog>
  }
  submission: { submitRef: MutableRefObject<(value: string) => void> }
  system: { bellOnComplete: boolean; stdout?: NodeJS.WriteStream; sys: (text: string) => void }
  transcript: { appendMessage: (msg: Msg) => void; panel: (title: string, sections: PanelSection[]) => void; setHistoryItems: StateSetter<Msg[]> }
  voice: VoiceSetters
}

export interface SlashHandlerContext {
  composer: { enqueue: (submitText: string, displayText?: string) => void; hasSelection: boolean; paste: (quiet?: boolean) => void; queueRef: MutableRefObject<QueuedMessage[]>; selection: SelectionApi; setInput: StateSetter<string> }
  gateway: GatewayServices
  local: {
    bellOnComplete?: boolean; catalog: null | SlashCatalog; getHistoryItems: () => Msg[]
    getLastUserMsg: () => string; maybeWarn: (value: unknown) => void
    setBellOnComplete?: StateSetter<boolean>; setCatalog: StateSetter<null | SlashCatalog>
  }
  session: {
    closeSession: (targetSid?: null | string) => Promise<unknown>; die: () => void; dieWithCode: (code: number) => void
    guardBusySessionSwitch: (what?: string) => boolean; newLiveSession: (msg?: string, title?: string) => void
    newSession: NewSessionFn; resetVisibleHistory: (info?: null | SessionInfo) => void
    resumeById: ResumeByIdFn; setSessionStartedAt: StateSetter<number>
  }
  slashFlightRef: MutableRefObject<number>
  transcript: {
    config: (text: string) => void; dispatch: (text: string) => void; page: (text: string, title?: string) => void
    panel: (title: string, sections: PanelSection[]) => void; send: (text: string) => void
    setHistoryItems: StateSetter<Msg[]>; sys: (text: string) => void; trimLastExchange: (items: Msg[]) => Msg[]
  }
  voice: { setVoiceEnabled: StateSetter<boolean>; setVoiceRecordKey: (v: ParsedVoiceRecordKey) => void; setVoiceTts: StateSetter<boolean> }
}

export interface AppLayoutActions {
  answerApproval: (choice: string, optionId?: string) => void
  answerClarify: (answer: ClarifyAnswerPayload) => void
  answerSecret: (value: string) => void
  answerSudo: (pw: string) => void
  clearSelection: () => void
  activateLiveSession: (id: string) => void
  closeLiveSession: (id: string) => Promise<null | SessionCloseResponse>
  newLiveSession: () => void
  newPromptSession: (prompt: string, modelArg?: string) => void
  onModelSelect: (value: string) => void
  onReasoningSelect: (value: string) => void
  resumeById: ResumeByIdFn
  setStickyPrompt: (value: string) => void
  sys: (text: string) => void
}

export interface AppLayoutComposerProps {
  cols: number; compIdx: number; compReplace: number; completions: CompletionItem[]; empty: boolean
  handleTextPaste: (event: PasteEvent) => MaybePromise<ComposerPasteResult | null>
  input: string; inputBuf: string[]; pagerPageSize: number; queueEditIdx: null | number
  queuedDisplay: string[]; submit: (value: string) => void; updateInput: StateSetter<string>
  voiceRecordKey: ParsedVoiceRecordKey
}

export interface AppLayoutProgressProps { showProgressArea: boolean }

export interface AppLayoutStatusProps {
  cwdLabel: string; goodVibesTick: number; lastTurnDurationMs: null | number; lastTurnEndedAt: null | number
  sessionStartedAt: null | number; showStickyPrompt: boolean; statusColor: string; stickyPrompt: string
  turnStartedAt: null | number; voiceLabel: string
}

export interface AppLayoutTranscriptProps {
  historyItems: Msg[]; scrollRef: RefObject<null | ScrollBoxHandle>
  virtualHistory: VirtualHistoryState; virtualRows: TranscriptRow[]
}

export interface AppLayoutProps {
  actions: AppLayoutActions; composer: AppLayoutComposerProps; mouseTracking: MouseTrackingMode
  progress: AppLayoutProgressProps; status: AppLayoutStatusProps; transcript: AppLayoutTranscriptProps
}

export interface AppOverlaysProps {
  cols: number; compIdx: number; completions: CompletionItem[]
  onApprovalChoice: (choice: string) => void; onClarifyAnswer: (value: string) => void
  onActiveSessionSelect: (sessionId: string) => void
  onActiveSessionClose: (sessionId: string) => Promise<null | SessionCloseResponse>
  onModelSelect: (value: string) => void; onReasoningSelect: (value: string) => void
  onNewLiveSession: () => void; onNewPromptSession: (prompt: string, modelArg?: string) => void
  onResumeSelect: (sessionId: string) => void; onSecretSubmit: (value: string) => void
  onSudoSubmit: (pw: string) => void; pagerPageSize: number
}

export interface PasteSnippet { label: string; path?: string; text: string }
