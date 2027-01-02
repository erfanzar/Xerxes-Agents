// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs';
import { readdir, readFile, stat } from 'node:fs/promises';
import type { Server } from 'node:net';
import { homedir } from 'node:os';
import { basename, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { AcpClientPermissionResponse, AcpPermissionOption } from '../acp/client.js';
import type { AcpBridgeStreamEvent, AcpDiscoveredSkill, AcpExternalAgentInfo, AcpExternalCommandOption, AcpSessionBinding } from '../acp/externalAgents.js';
import type { AgentDefinition } from '../agents/definitions.js';
import type { AgentPresetEntry } from '../agents/presets.js';
import type { ProviderProfile } from '../bridge/profiles.js';
import type { ManagedChannelStatus } from '../channels/manager.js';
import type { CronJob } from '../cron/jobs.js';
import type { CreatorTraceRow, DeclarativeForgePackage } from '../extensions/declarativeForge.js';
import type { LlmClient } from '../llms/client.js';
import type { modelsDev as modelsDevType } from '../llms/modelsDev.js';
import type { ProviderName } from '../llms/providerRegistry.js';
import type { JsonRpcPayload } from '../protocol/jsonRpc.js';
import type { LocalProviderCapabilities } from '../protocol/localProviderCapabilities.js';
import type { RunRecord } from '../runtime/runHistory.js';
import type { Artifact, ArtifactSummary } from '../session/artifacts.js';
import type { SnapshotRecord } from '../session/snapshots.js';
import type { TranscriptSearchHit, TranscriptSearchIndex } from '../session/transcriptSearch.js';
import type { PermissionMode } from '../streaming/permissions.js';
import type { SwarmMemberActivitySnapshot } from '../swarm/index.js';
import type { ChatMessage } from '../types/messages.js';
import type { JsonObject } from '../types/toolCalls.js';
import { readTurnOutcome } from '../types/turnOutcome.js';
import type { AcpPromptResourceInput } from './acpBridgeHost.js';
import type { LocalProviderSelection } from './remoteProviderBindings.js';
import type { DaemonSession, DaemonTranscriptMessage, SavedDaemonSession } from './runtime.js';
import type { DaemonTransportConnection } from './transport.js';

const lazyMod = <T>(load: () => T): (() => T) => { let mod: T | undefined; return () => (mod ??= load()); };
const lazyDelegationMode = lazyMod(() => require('../agents/delegationMode.js') as typeof import('../agents/delegationMode.js'));
const lazySubagentPersistence = lazyMod(() => require('../agents/subagentPersistence.js') as typeof import('../agents/subagentPersistence.js'));
const lazyProfiles = lazyMod(() => require('../bridge/profiles.js') as typeof import('../bridge/profiles.js'));
const lazyContextAssembly = lazyMod(() => require('../context/assembly.js') as typeof import('../context/assembly.js'));
const lazyWindowUsage = lazyMod(() => require('../context/windowUsage.js') as typeof import('../context/windowUsage.js'));
const lazySearchHistory = lazyMod(() => require('../streaming/toolSearchHistory.js') as typeof import('../streaming/toolSearchHistory.js'));
const lazyCronTime = lazyMod(() => require('../cron/time.js') as typeof import('../cron/time.js'));
const lazyCronTokenUsage = lazyMod(() => require('../cron/tokenUsage.js') as typeof import('../cron/tokenUsage.js'));
const lazyModelsDev = lazyMod(() => require('../llms/modelsDev.js') as typeof import('../llms/modelsDev.js'));
const lazyOutputTokens = lazyMod(() => require('../llms/outputTokens.js') as typeof import('../llms/outputTokens.js'));
const lazyErrors = lazyMod(() => require('../core/errors.js') as typeof import('../core/errors.js'));
const lazyProviderRegistry = lazyMod(() => require('../llms/providerRegistry.js') as typeof import('../llms/providerRegistry.js'));
const lazySamplingDefaults = lazyMod(() => require('../llms/samplingDefaults.js') as typeof import('../llms/samplingDefaults.js'));
const lazyLocalProviderCaps = lazyMod(() => require('../protocol/localProviderCapabilities.js') as typeof import('../protocol/localProviderCapabilities.js'));
const lazyGoalDomain = lazyMod(() => require('../runtime/goalDomain.js') as typeof import('../runtime/goalDomain.js'));
const lazyTodoSnapshot = lazyMod(() => require('../runtime/todoSnapshot.js') as typeof import('../runtime/todoSnapshot.js'));
const lazyArtifacts = lazyMod(() => require('../session/artifacts.js') as typeof import('../session/artifacts.js'));
const lazyDaemonTranscript = lazyMod(() => require('../session/daemonTranscript.js') as typeof import('../session/daemonTranscript.js'));
const lazyPermissions = lazyMod(() => require('../streaming/permissions.js') as typeof import('../streaming/permissions.js'));
const lazyAcpUsage = lazyMod(() => require('./acpUsage.js') as typeof import('./acpUsage.js'));
const lazyHistoryPage = lazyMod(() => require('./historyPage.js') as typeof import('./historyPage.js'));
const lazyImages = lazyMod(() => require('./images.js') as typeof import('./images.js'));
const lazyPaths = lazyMod(() => require('./paths.js') as typeof import('./paths.js'));
const lazyRuntime = lazyMod(() => require('./runtime.js') as typeof import('./runtime.js'));
const lazyRuntimeConnection = lazyMod(() => require('./runtimeConnection.js') as typeof import('./runtimeConnection.js'));
const lazySwarmCommand = lazyMod(() => require('./swarmCommand.js') as typeof import('./swarmCommand.js'));
const lazyTitleGenerator = lazyMod(() => require('./titleGenerator.js') as typeof import('./titleGenerator.js'));
export const LOCAL_PROVIDER_BINDING = 'local_provider_binding';
export const looksLikeSessionId = (value: string): boolean => /^[0-9a-fA-F]{8,32}$/.test(value);
export const isCompactionSummaryMessage = (message: Record<string, unknown> | undefined): boolean =>
  Boolean(message && (message.xerxes_compaction_summary === true || (message.role === 'user' && typeof message.content === 'string' && message.content.startsWith('[CONTEXT COMPACTION — REFERENCE ONLY]'))));
function subagentGroupOf(value: unknown): { readonly id: string; readonly label?: string; readonly phase?: string; readonly key?: string } | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined;
  const r = value as Record<string, unknown>, text = (f: unknown, lim: number) => typeof f === 'string' && f.trim() ? f.trim().slice(0, lim) : undefined, id = text(r.id, 128);
  if (!id) return undefined;
  const label = text(r.label, 200), phase = text(r.phase, 200), key = text(r.key, 64);
  return Object.freeze({ id, ...(label ? { label } : {}), ...(phase ? { phase } : {}), ...(key ? { key } : {}) });
}
export const MAX_INLINE_EVENT_IMAGE_BYTES = 768 * 1024;
export const WIRE_MEMBER_ACTIVITY_MAX_RECENT_TOOLS = 6;
export const WIRE_MEMBER_ACTIVITY_MAX_LIVE_CHARS = 240;
export const WIRE_MEMBER_ACTIVITY_MAX_PREVIEW_CHARS = 120;
export const REPLAY_ARGUMENTS_PREVIEW_CHARS = 200;
export const REPLAY_RESULT_PREVIEW_CHARS = 160;
export const NATIVE_SAMPLING_KEYS: readonly string[] = Object.freeze([
  'temperature', 'top_p', 'top_k', 'max_tokens', 'frequency_penalty', 'presence_penalty', 'repetition_penalty', 'min_p',
  'thinking', 'reasoning_effort', 'thinking_budget', 'service_tier',
]);
export type NativeSamplingKey = (typeof NATIVE_SAMPLING_KEYS)[number];
export type DaemonUiAction = 'paste' | 'queue' | 'skin' | 'statusbar' | 'voice';
export interface ChannelStatusData { readonly available: boolean; readonly channels: JsonRpcPayload[]; readonly configured: boolean }
export interface CronAddArguments { readonly timezone?: string; readonly at?: string; readonly deliver?: string; readonly prompt: string; readonly recipient?: string; readonly schedule?: string; readonly workspaceId?: string }
export type ParsedCronAddArguments = CronAddArguments | { readonly error: string };
export interface AcpOutOfTurnWakeupState { readonly sessionId: string; readonly turnId: string; readonly startedAt: number;
  readonly recorder: AcpTurnTranscriptRecorder; readonly toolStartTimes: Map<string, number>;
  readonly toolInputsById: Map<string, JsonObject>; readonly pendingToolCallIds: Set<string>;
  lastPlanTodoText: string | undefined; settleTimer: ReturnType<typeof setTimeout> | undefined; }
export const RUNTIME_OVERRIDE_KEYS = new Set(['api_key', 'auto_title', 'base_url', 'context_limit', 'frequency_penalty', 'max_context',
  'max_context_tokens', 'max_tokens', 'min_p', 'model', 'permission_mode', 'presence_penalty',
  'provider', 'reasoning_effort', 'reflection', 'repetition_penalty', 'responses_api', 'service_tier', 'temperature', 'thinking', 'thinking_budget', 'top_k', 'top_p']);
export const DISPLAYED_RUNTIME_CONFIG_KEYS = ['base_url', 'max_tokens', 'model', 'permission_mode', 'provider', 'reflection', 'responses_api', 'temperature', 'top_k', 'top_p',
] as const;
export const ANTIGRAVITY_GOAL_REFUSAL = 'Xerxes goal mode is off for Antigravity sessions. Antigravity has its own goal mode: ask for it in the chat.';
export const ANTIGRAVITY_COMPOSED_TURN_REFUSAL = 'Antigravity only receives messages you type. This turn was started by Xerxes, not typed by you (goal round, scheduled run or /loop, restart resume, board wake, or /init), so it was not sent. Disconnect Antigravity (/acp disconnect) to run it on a Xerxes provider.';
export const ANTIGRAVITY_REMOTE_REFUSAL = "This session runs on Antigravity with the owner's Google sign-in, so only the owner can drive it (locally or from their paired phone). Other Hub users and automated agents cannot drive it.";
export const AGY_BOARD_ACTION_REFUSAL = 'This Antigravity control is not available from Xerxes: it would send agy instructions written by Xerxes rather than you. Ask Antigravity directly in the chat instead.';
let loadedClaudeCodeCatalog: { find(model: string): { readonly resolvedModel?: string; readonly displayName?: string; readonly description?: string } | undefined } | undefined;
export function registerLoadedClaudeCodeCatalog(catalog: NonNullable<typeof loadedClaudeCodeCatalog>): void { loadedClaudeCodeCatalog = catalog; }
export function localProviderLabel(metadata: Record<string, unknown>): string { if (!Object.hasOwn(metadata, LOCAL_PROVIDER_BINDING)) return '';
  const marker = metadata[LOCAL_PROVIDER_BINDING]; const profile = typeof metadata.local_provider_profile === 'string' ? metadata.local_provider_profile
    : isRecord(marker) ? marker.profile : undefined; return typeof profile === 'string' && profile.length <= 512 && !/[\x00-\x1f\x7f]/.test(profile)
    ? `Local provider: ${profile} · requires local access` : 'Local provider required · review access'; }
export function localProviderSelections(metadata: Record<string, unknown>): readonly LocalProviderSelection[] { const raw = metadata[LOCAL_PROVIDER_BINDING];
  if (!isRecord(raw)) return []; const values = [raw, ...(Array.isArray(raw.alternatives) ? raw.alternatives.slice(0, 31) : [])]; const out: LocalProviderSelection[] = [];
  for (const value of values) { if (!isRecord(value) || typeof value.source !== 'string' || typeof value.profile !== 'string' || typeof value.model !== 'string') continue; try {
      const capabilities = lazyLocalProviderCaps().parseLocalProviderCapabilities(value.capabilities, value.model);
      out.push({ source: value.source, profile: value.profile, model: value.model, ...(capabilities ? { capabilities } : {}) }); } catch { /* skip damaged */ }
  } return out; }
export function localProviderCapabilities(metadata: Record<string, unknown>, model: string): LocalProviderCapabilities | undefined {
  const marker = localProviderSelections(metadata).find(r => r.model === model && (!metadata.local_provider_profile || r.profile === metadata.local_provider_profile));
  if (!marker) return undefined; try { return lazyLocalProviderCaps().parseLocalProviderCapabilities('capabilities' in marker ? marker.capabilities : undefined, model); } catch { return undefined; } }
export function isLocalProfileFast(profile: Pick<ProviderProfile, 'provider' | 'base_url'>): boolean { const p = profile.provider.trim().toLowerCase();
  if (p === 'ollama' || p === 'lmstudio' || p === 'llamacpp' || p === 'llama-cpp' || p === 'vllm' || p === 'local') return true; const raw = profile.base_url.trim();
  if (!raw) return false; try { const h = new URL(raw).hostname.toLowerCase();
    return h === 'localhost' || h === '127.0.0.1' || h === '::1' || h === '[::1]' || h.startsWith('127.'); } catch { return false; } }
export function isCodexSubscriptionBaseUrlFast(baseUrl: string | undefined): boolean { if (!baseUrl) return false;
  try { const u = new URL(baseUrl); return u.hostname.toLowerCase() === 'chatgpt.com' && u.pathname.startsWith('/backend-api/codex'); } catch { return false; } }
export function packInlineEventImages(urls: readonly string[] | undefined, maxBytes = MAX_INLINE_EVENT_IMAGE_BYTES): string[] | undefined { if (!urls?.length) return undefined;
  const kept: string[] = []; let bytes = 0; for (const url of urls) { const size = Buffer.byteLength(url, 'utf8'); if (bytes + size > maxBytes) continue; kept.push(url);
    bytes += size; } return kept.length > 0 ? kept : undefined; }
export function isVanishedEphemeralTempDir(cwd: string | undefined): boolean { if (!cwd) return false;
  if (!/^\/(?:private\/)?(?:tmp|var\/folders)\//.test(cwd) && !/^[A-Za-z]:\\Users\\[^\\]+\\AppData\\Local\\Temp\\/.test(cwd)) return false;
  try { return !existsSync(cwd); } catch { return false; } }
export async function raceWithTimeout(work: Promise<unknown>, timeoutMs: number): Promise<void> { let timer: ReturnType<typeof setTimeout> | undefined; try { await Promise.race([
      work.then(() => undefined, () => undefined), new Promise<void>(resolve => { timer = setTimeout(resolve, timeoutMs); timer.unref?.(); })]);
  } finally { if (timer !== undefined) clearTimeout(timer); } }
type AcpRecordedToolCall = { readonly id: string; readonly type: 'function'; function: { readonly name: string; arguments: string } };
type AcpRecordedToolResult = { readonly role: 'tool'; readonly tool_call_id: string; readonly name: string; content: string; readonly duration_ms: number; readonly is_error?: boolean };
export class AcpTurnTranscriptRecorder { private readonly messages: Array<DaemonSession['messages'][number]> = [];
  private readonly toolExecutions: Array<Record<string, unknown>> = []; private readonly thinkingEntries: string[] = [];
  private readonly toolCallById = new Map<string, AcpRecordedToolCall>(); private readonly toolResultById = new Map<string, AcpRecordedToolResult>();
  private readonly toolExecutionById = new Map<string, Record<string, unknown>>(); private stepThinking = ''; private stepText = '';
  private stepToolCalls: AcpRecordedToolCall[] = []; private stepToolResults: AcpRecordedToolResult[] = []; private stepHasToolResults = false; private sawAssistantText = false;
  private sawThinkingText = false; private committed = false; get isCommitted(): boolean { return this.committed; }
  get hasAssistantText(): boolean { return this.sawAssistantText; }
  get hasThinkingText(): boolean { return this.sawThinkingText; }
  private buildAssistantStep(): DaemonSession['messages'][number] | undefined {
    if (!this.stepThinking && !this.stepText && !this.stepToolCalls.length) return undefined;
    return { role: 'assistant', content: this.stepText, ...(this.stepThinking ? { thinking: this.stepThinking } : {}), ...(this.stepToolCalls.length ? { tool_calls: [...this.stepToolCalls] } : {}) };
  }
  private flushStep(): void {
    const step = this.buildAssistantStep();
    if (!step && !this.stepToolResults.length) return;
    if (step) { this.messages.push(step); if (this.stepThinking.trim()) this.thinkingEntries.push(this.stepThinking); }
    this.messages.push(...this.stepToolResults);
    this.stepThinking = ''; this.stepText = ''; this.stepToolCalls = []; this.stepToolResults = []; this.stepHasToolResults = false;
  }
  addUser(content: unknown, displayText?: string): void { this.flushStep(); this.messages.push({ role: 'user', content, ...(displayText !== undefined ? { displayText } : {}) }); }
  addThought(text: string): void { if (!text) return; this.sawThinkingText = true;
    if (this.stepToolCalls.length || this.stepHasToolResults || this.stepText.length) this.flushStep(); this.stepThinking += text; } addText(text: string): void {
    if (!text) return; this.sawAssistantText = true; if (this.stepToolCalls.length || this.stepHasToolResults) this.flushStep(); this.stepText += text; }
  addToolCall(id: string, name: string, argumentsText: string): void { if (this.stepHasToolResults) this.flushStep(); const existing = this.toolCallById.get(id); if (existing) {
      if (argumentsText && (!existing.function.arguments || existing.function.arguments === '{}')) existing.function.arguments = argumentsText; return; }
    const call: AcpRecordedToolCall = { id, type: 'function', function: { name, arguments: argumentsText } }; this.toolCallById.set(id, call); this.stepToolCalls.push(call); }
  private insertToolResultAfterCall(msg: AcpRecordedToolResult): boolean { if (!msg.tool_call_id) return false; let assistantIdx = -1;
    for (let i = this.messages.length - 1; i >= 0; i--) { const c = this.messages[i];
      if (c?.role === 'assistant' && Array.isArray(c.tool_calls) && c.tool_calls.some(tc => isRecord(tc) && tc.id === msg.tool_call_id)) { assistantIdx = i; break; } }
    if (assistantIdx < 0) return false; let insertIdx = assistantIdx + 1; while (insertIdx < this.messages.length && this.messages[insertIdx]?.role === 'tool') insertIdx++;
    this.messages.splice(insertIdx, 0, msg); return true; } addToolResult(msg: AcpRecordedToolResult, exec: Record<string, unknown>): void { const id = msg.tool_call_id;
    const existingMsg = id ? this.toolResultById.get(id) : undefined; const existingExec = id ? this.toolExecutionById.get(id) : undefined; if (existingMsg && existingExec) {
      if (msg.content && msg.content !== existingMsg.content) {
        existingMsg.content = existingMsg.content ? (msg.content.includes(existingMsg.content) ? msg.content : `${existingMsg.content}\n${msg.content}`) : msg.content;
        existingExec.result = existingMsg.content; } for (const k of ['title', 'kind', 'diff', 'diffs', 'content_blocks', 'locations', 'artifact_id', 'error'] as const) {
        if (exec[k] !== undefined) existingExec[k] = exec[k]; } return; } if (id) { this.toolResultById.set(id, msg); this.toolExecutionById.set(id, exec); }
    this.toolExecutions.push(exec); if (!(id && this.stepToolCalls.some(c => c.id === id)) && this.insertToolResultAfterCall(msg)) return; this.stepHasToolResults = true;
    this.stepToolResults.push(msg); }
  updateTool(id: string, patch: { readonly argumentsText?: string; readonly artifactId?: string; readonly contentBlocks?: readonly unknown[]; readonly diff?: Record<string, unknown>; readonly diffs?: readonly Record<string, unknown>[]; readonly inputs?: JsonObject; readonly kind?: string; readonly locations?: readonly unknown[]; readonly output?: string; readonly title?: string }): void {
    const existingCall = this.toolCallById.get(id);
    if (existingCall && patch.argumentsText && (!existingCall.function.arguments || existingCall.function.arguments === '{}' || patch.argumentsText.length > existingCall.function.arguments.length)) {
      existingCall.function.arguments = patch.argumentsText; } const existingMsg = this.toolResultById.get(id), existingExec = this.toolExecutionById.get(id);
    if (existingMsg && patch.output) { if (!existingMsg.content) existingMsg.content = patch.output;
      else if (patch.output !== existingMsg.content && !existingMsg.content.includes(patch.output)) {
        existingMsg.content = patch.output.includes(existingMsg.content) ? patch.output : `${existingMsg.content}\n${patch.output}`; } } if (existingExec) {
      if (patch.inputs && Object.keys(patch.inputs).length) existingExec.inputs = { ...(isRecord(existingExec.inputs) ? existingExec.inputs : {}), ...patch.inputs };
      if (existingMsg) existingExec.result = existingMsg.content; else if (patch.output) existingExec.result = patch.output; if (patch.title) existingExec.title = patch.title;
      if (patch.kind) existingExec.kind = patch.kind; if (patch.diff) existingExec.diff = patch.diff; if (patch.diffs?.length) existingExec.diffs = patch.diffs;
      if (patch.contentBlocks?.length) existingExec.content_blocks = patch.contentBlocks; if (patch.locations?.length) existingExec.locations = patch.locations;
      if (patch.artifactId) existingExec.artifact_id = patch.artifactId; } }
  findImage(ref: string): string | undefined { return findTranscriptImage(this.messages, ref); }
  snapshot(maxMessages = 80): { readonly messages: Array<DaemonSession['messages'][number]>; readonly toolExecutions: Array<Record<string, unknown>> } {
    const messages: Array<DaemonSession['messages'][number]> = [...this.messages], step = this.buildAssistantStep();
    if (step) messages.push(step);
    for (const toolMsg of this.stepToolResults) messages.push({ ...toolMsg });
    return {
      messages: messages.slice(-maxMessages).map(m => m.role === 'tool' && typeof m.content === 'string' && m.content.length > 8_000 ? { ...m, content: `${m.content.slice(0, 8_000)}…` } : m),
      toolExecutions: this.toolExecutions.slice(-maxMessages).map(e => ({ ...e })),
    };
  } commitTo(session: DaemonSession): boolean { if (this.committed) return false;
    this.committed = true; this.flushStep(); if (this.messages.length) session.messages.push(...this.messages); if (this.toolExecutions.length) {
      session.toolExecutions.push(...this.toolExecutions.map(e => lazyDaemonTranscript().compactPersistedToolExecution(e) as Record<string, unknown>));
      if (session.toolExecutions.length > 200) session.toolExecutions.splice(0, session.toolExecutions.length - 200); } if (this.thinkingEntries.length) {
      session.thinkingContent.push(...this.thinkingEntries); if (session.thinkingContent.length > 32) session.thinkingContent.splice(0, session.thinkingContent.length - 32); }
    return this.messages.length > 0 || this.toolExecutions.length > 0; } }
export function summarizeAcpContentBlocksForText(blocks: readonly unknown[] | undefined): string { if (!blocks?.length) return ''; const lines: string[] = [];
  for (const raw of blocks) { if (!isRecord(raw)) continue; const t = typeof raw.type === 'string' ? raw.type : '';
    if ((t === 'text' || t === 'resource') && typeof raw.text === 'string' && raw.text) lines.push(raw.text);
    else if (t === 'resource_link' && typeof raw.uri === 'string' && raw.uri) lines.push(`[${typeof raw.name === 'string' && raw.name ? raw.name : raw.uri}](${raw.uri})`);
    else if (t === 'image' && typeof raw.uri === 'string' && raw.uri) lines.push(`![image](${raw.uri})`); } return lines.join('\n'); }
export function lastUserTurnIndex(messages: readonly DaemonSession['messages'][number][]): number { for (let i = messages.length - 1; i >= 0; i--) { const m = messages[i];
    if (m?.role.toLowerCase() !== 'user' || m.origin === 'harness') continue; return isCompactionSummaryMessage(m) ? -1 : i; } return messages.length ? 0 : -1; }
export function lastUserMessage(messages: readonly DaemonSession['messages'][number][]): string { const i = lastUserTurnIndex(messages); const m = i < 0 ? undefined : messages[i];
  return m?.role.toLowerCase() === 'user' ? messageText(m).trim() : ''; }
export function discardLastUserTurn(messages: DaemonSession['messages']): number { const i = lastUserTurnIndex(messages); return i < 0 ? 0 : messages.splice(i).length; }
function comparableUserTexts(m: DaemonSession['messages'][number]): string[] { const out: string[] = []; const d = optionalString(m.text)?.trim(), r = messageText(m).trim();
  if (d) out.push(d); if (r && !out.includes(r)) out.push(r); return out; }
export function resolveRewindTargetIndex(messages: readonly DaemonSession['messages'][number][], requestedIndex: number | undefined, matchText: string | undefined): number {
  const ok = (m: DaemonSession['messages'][number] | undefined): boolean => Boolean(m && m.role.toLowerCase() === 'user' && m.origin !== 'harness' && !isCompactionSummaryMessage(m));
  if (requestedIndex !== undefined && requestedIndex >= 0 && requestedIndex < messages.length && ok(messages[requestedIndex]) && (!matchText || comparableUserTexts(messages[requestedIndex]!).includes(matchText))) return requestedIndex;
  if (matchText) { for (let i = messages.length - 1; i >= 0; i--) if (ok(messages[i]) && comparableUserTexts(messages[i]!).includes(matchText)) return i; }
  return requestedIndex === undefined && !matchText ? lastUserTurnIndex(messages) : -1; }
export function pruneRewoundToolExecutions(session: DaemonSession, removed: readonly DaemonSession['messages'][number][]): void { if (!session.toolExecutions.length) return;
  const dropped = new Set<string>(); for (const m of removed) { const d = optionalString(m.tool_call_id); if (d) dropped.add(d);
    if (Array.isArray(m.tool_calls)) for (const c of m.tool_calls) if (isRecord(c) && optionalString(c.id)) dropped.add(optionalString(c.id)!); }
  if (!session.messages.some(m => m.role.toLowerCase() === 'tool' || (Array.isArray(m.tool_calls) && m.tool_calls.length > 0))) { session.toolExecutions.length = 0; return; }
  if (!dropped.size) return; const kept = session.toolExecutions.filter(e => !isRecord(e) || !toolExecutionCallId(e) || !dropped.has(toolExecutionCallId(e)));
  session.toolExecutions.splice(0, session.toolExecutions.length, ...kept); }
export const toolExecutionName = (v: unknown): string => !isRecord(v) ? '' : optionalString(v.name) ?? (isRecord(v.function) ? optionalString(v.function.name) ?? '' : '');
export const toolExecutionCallId = (v: Record<string, unknown>): string => optionalString(v.tool_call_id) ?? optionalString(v.toolCallId) ?? '';
export const toolExecutionDurationMs = (v: Record<string, unknown>): number | undefined => { const r = v.duration_ms ?? v.durationMs; return typeof r === 'number' && Number.isFinite(r) ? r : undefined; };
export const safeJsonStringify = (v: unknown): string => { try { return JSON.stringify(v) ?? ''; } catch { return ''; } };
export function replayPreviewText(value: unknown, limit: number): string {
  const raw = typeof value === 'string' ? value : value === undefined || value === null ? '' : safeJsonStringify(value); const compact = raw.replace(/\s+/g, ' ').trim();
  return compact.length > limit ? `${compact.slice(0, limit - 1)}…` : compact; }
export function tokenizeSlashArguments(input: string): string[] | undefined { const tokens: string[] = []; let token = '', quote = '', escaped = false;
  for (const ch of input.trim()) { if (escaped) { token += ch; escaped = false; continue; } if (ch === '\\') { escaped = true; continue; }
    if (quote) { if (ch === quote) quote = ''; else token += ch; continue; } if (ch === "'" || ch === '"') { quote = ch; continue; }
    if (/\s/u.test(ch)) { if (token) { tokens.push(token); token = ''; } continue; } token += ch; } if (quote) return undefined; if (escaped) token += '\\';
  if (token) tokens.push(token); return tokens; }
const CRON_ADD_ALLOWED = new Set(['at', 'deliver', 'prompt', 'recipient', 'schedule', 'workspace', 'timezone']);
export function parseCronAddArguments(tokens: readonly string[]): ParsedCronAddArguments { const values: Record<string, string> = {}; for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i] ?? ''; if (!token.startsWith('--')) return { error: `Unexpected cron argument: \`${token}\`.` };
    const opt = token.slice(2), eq = opt.indexOf('='), name = (eq < 0 ? opt : opt.slice(0, eq)).trim();
    if (!CRON_ADD_ALLOWED.has(name)) return { error: `Unknown cron option: \`--${name}\`.` };
    if (values[name] !== undefined) return { error: `Cron option \`--${name}\` was provided more than once.` }; const value = eq < 0 ? tokens[++i] : opt.slice(eq + 1);
    if (!value?.trim()) return { error: `Cron option \`--${name}\` requires a value.` }; values[name] = value.trim(); }
  const { schedule, at: rawAt, prompt, timezone, deliver, recipient, workspace } = values;
  if (Boolean(schedule) === Boolean(rawAt)) return { error: 'Provide exactly one of `--schedule <five-field-cron>` or `--at <ISO-8601-time>`.' };
  if (!prompt) return { error: 'Cron jobs require `--prompt <text>`.' }; let at: string | undefined; if (rawAt) {
    try { const d = lazyCronTime().parseScheduleTime(rawAt); if (d.getTime() <= Date.now()) throw new Error('One-shot time must be in the future'); at = d.toISOString(); }
    catch (error) { return { error: errorMessage(error) }; } } return { prompt, ...(schedule ? { schedule } : {}), ...(at ? { at } : {}), ...(timezone ? { timezone } : {}),
    ...(deliver ? { deliver } : {}), ...(recipient ? { recipient } : {}), ...(workspace ? { workspaceId: workspace } : {}) }; }
export const singleCronJobId = (tokens: readonly string[]): string | undefined => tokens.length === 1 ? optionalString(tokens[0]) : undefined;
export const cronUsage = (): string => ['Usage:', '  `/cron list`', '  Add `--timezone America/New_York` to recurring cron schedules (default UTC).',
  '  `/schedules legacy` — preview legacy triggers', '  `/schedules migrate <trigger-id>` — import paused into this workspace',
  '  `/cron add --schedule "0 9 * * 1" --prompt "Summarize my PRs"`', '  `/cron add --at "2026-07-15T09:00:00Z" --prompt "Send the report"`',
  '  `/cron pause|resume|remove|run <job-id>`'].join('\n');
export const requestedSessionKey = (params: JsonRpcPayload, fallback: string): string => optionalString(params.session_key) || optionalString(params.key) || fallback;
export const sessionKey = (connection: DaemonTransportConnection, params: JsonRpcPayload): string => requestedSessionKey(params, connection.activeSessionKey);
interface InlineImagePart { readonly image_url: { readonly url: string }; readonly type: 'image_url' }
const isInlineImagePart = (p: unknown): p is InlineImagePart & Record<string, unknown> => isRecord(p) && p.type === 'image_url' && isRecord(p.image_url) && typeof p.image_url.url === 'string';
const transcriptImagePlaceholder = (bytes: number): string => `[image omitted: ${Math.max(1, Math.round(bytes / 1024))} KB]`;
// Content references survive paging and compaction. The length lets a lookup
// skip hashing unrelated images. Only original, bounded user data URLs qualify.
function transcriptImageRef(url: string): string | undefined {
  if (url.length > Math.ceil(lazyImages().MAX_TURN_IMAGE_BYTES / 3) * 4 + 32 ||
      !/^data:image\/(?:png|jpeg|jpg|webp|gif);base64,[A-Za-z0-9+/]+={0,2}$/.test(url)) return undefined;
  return `${url.length}-${Bun.SHA256.hash(url, 'hex')}`;
}
export function findTranscriptImage(messages: readonly DaemonTranscriptMessage[], ref: string): string | undefined {
  const length = Number(ref.split('-', 1)[0]);
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message?.role !== 'user' || !Array.isArray(message.content)) continue;
    for (const part of message.content) {
      if (!isInlineImagePart(part)) continue;
      const url = part.image_url.url;
      if (url.length === length && transcriptImageRef(url) === ref) return url;
    }
  }
  return undefined;
}
interface TranscriptImageSlot { readonly part: InlineImagePart & Record<string, unknown>; readonly urlBytes: number; inline: boolean }
type TranscriptSlot = { readonly kind: 'part'; readonly part: Record<string, unknown> } | { readonly kind: 'image'; readonly image: TranscriptImageSlot };
export function projectTranscriptForPayload(messages: readonly DaemonTranscriptMessage[]): { readonly imagesOmitted: number; readonly messages: DaemonTranscriptMessage[] } {
  const { MAX_TRANSCRIPT_INLINE_IMAGE_BYTES, MAX_TRANSCRIPT_TOTAL_INLINE_IMAGE_BYTES } = lazyImages();
  let imagesOmitted = 0; const messageSlots: Array<TranscriptSlot[] | undefined> = []; const candidates: TranscriptImageSlot[] = []; for (const message of messages) {
    if (!Array.isArray(message.content)) { messageSlots.push(undefined); continue; } let inlineBytes = 0; const slots: TranscriptSlot[] = []; for (const part of message.content) {
      if (isInlineImagePart(part) && part.image_url.url.startsWith('data:')) { const urlBytes = Buffer.byteLength(part.image_url.url, 'utf8');
        if (inlineBytes + urlBytes > MAX_TRANSCRIPT_INLINE_IMAGE_BYTES) { slots.push({ kind: 'image', image: { part, urlBytes, inline: false } }); continue; }
        const image: TranscriptImageSlot = { part, urlBytes, inline: true }; slots.push({ kind: 'image', image }); candidates.push(image); inlineBytes += urlBytes; continue; }
      slots.push({ kind: 'part', part }); } messageSlots.push(slots); } let totalInline = 0; for (let i = candidates.length - 1; i >= 0; i--) { const img = candidates[i]!;
    if (totalInline + img.urlBytes > MAX_TRANSCRIPT_TOTAL_INLINE_IMAGE_BYTES) img.inline = false; else totalInline += img.urlBytes; }
  const projected = messages.map((message, idx) => { const slots = messageSlots[idx]; if (!slots) return projectUserMessageForClient(structuredClone(message));
    const { content: _c, ...rest } = message; const parts = slots.map(slot => { if (slot.kind === 'image') {
        if (!slot.image.inline) {
          imagesOmitted++;
          const ref = message.role === 'user' ? transcriptImageRef(slot.image.part.image_url.url) : undefined;
          return { type: 'text' as const, text: transcriptImagePlaceholder(slot.image.urlBytes), ...(ref ? { xerxes_image_ref: ref } : {}) };
        }
        return structuredClone(slot.image.part); } return structuredClone(slot.part); }); return projectUserMessageForClient({ ...structuredClone(rest), content: parts }); });
  return { imagesOmitted, messages: projected }; }
function projectUserMessageForClient(message: DaemonTranscriptMessage): DaemonTranscriptMessage { if (message.role.toLowerCase() !== 'user') return message;
  const { stripTurnContext } = lazyContextAssembly();
  let nextContent = message.content; if (typeof nextContent === 'string') nextContent = stripTurnContext(nextContent); else if (Array.isArray(nextContent)) {
    nextContent = nextContent.map(part => { if (typeof part === 'string') return stripTurnContext(part); if (isRecord(part)) {
        if (typeof part.text === 'string') return { ...part, text: stripTurnContext(part.text) };
        if (typeof part.content === 'string') return { ...part, content: stripTurnContext(part.content) }; } return part; }); } return { ...message, content: nextContent,
    ...(typeof message.text === 'string' ? { text: stripTurnContext(message.text) } : {}),
    ...(typeof message.displayText === 'string' ? { displayText: stripTurnContext(message.displayText) } : {}) }; }
const MAX_REPLAY_EXEC_STRING_BYTES = 16 * 1024;
const MAX_REPLAY_EXEC_DIFF_TEXT_BYTES = 32 * 1024;
const MAX_REPLAY_EXEC_INPUTS_BYTES = 64 * 1024;
const MAX_HISTORY_TOOL_RESULT_WIRE_BYTES = 64 * 1024;
const MAX_HISTORY_TOOL_ARGS_WIRE_BYTES = 64 * 1024;
const MAX_HISTORY_TEXT_WIRE_BYTES = 256 * 1024;
const MAX_HISTORY_THINKING_WIRE_BYTES = 64 * 1024;
const MAX_HISTORY_PAGE_WIRE_BYTES = 4 * 1024 * 1024;
const MAX_INFLIGHT_CHRONOLOGY_WIRE_BYTES = 2 * 1024 * 1024;
function truncateHistoryWireText(text: string, maxBytes: number): string { const totalBytes = Buffer.byteLength(text, 'utf8'); if (totalBytes <= maxBytes) return text;
  const omittedKb = Math.max(1, Math.round((totalBytes - maxBytes) / 1024));
  const head = Math.max(256, Math.floor(maxBytes * 0.6)), tail = Math.max(256, Math.floor(maxBytes * 0.25));
  return text.length <= head + tail + 64 ? text : `${text.slice(0, head)}\n… [truncated ${omittedKb} KB in history preview] …\n${text.slice(-tail)}`; }
function compactReplayValue(value: unknown, maxBytes: number, depth = 0): unknown {
  if (typeof value === 'string') return truncateHistoryWireText(value, maxBytes);
  if (depth >= 4 || value === null || typeof value !== 'object') return value;
  if (Array.isArray(value)) return value.slice(0, 32).map(i => compactReplayValue(i, maxBytes, depth + 1)); const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = compactReplayValue(v, maxBytes, depth + 1); return out; }
function compactReplayFields(obj: unknown, fields: readonly string[], allowDataUrlPlaceholder = false): unknown { if (!isRecord(obj)) return obj;
  const next: Record<string, unknown> = { ...obj }; for (const f of fields) { const raw = next[f];
    if (typeof raw === 'string' && Buffer.byteLength(raw, 'utf8') > MAX_REPLAY_EXEC_DIFF_TEXT_BYTES) {
      next[f] = allowDataUrlPlaceholder && raw.startsWith('data:') ? transcriptImagePlaceholder(Buffer.byteLength(raw, 'utf8')) : truncateHistoryWireText(raw, MAX_REPLAY_EXEC_DIFF_TEXT_BYTES);
    } } if (allowDataUrlPlaceholder && isRecord(next.resource)) next.resource = compactReplayFields(next.resource, fields, true); return next; }
const DIFF_FIELDS = ['old_text', 'new_text', 'before', 'after', 'patch', 'unified'] as const;
const BLOCK_FIELDS = ['text', 'content', 'uri', 'data'] as const;
export function replayExecutionPayload(exec: unknown, minimal = false): unknown { if (!isRecord(exec)) return exec; const { result: _r, permitted: _p, ...rest } = exec;
  if (minimal) { delete rest.diff; delete rest.diffs; delete rest.content_blocks; if (rest.inputs !== undefined) rest.inputs = compactReplayValue(rest.inputs, 1024); return rest; }
  if (rest.inputs !== undefined) { const compacted = compactReplayValue(rest.inputs, MAX_REPLAY_EXEC_STRING_BYTES);
    const bytes = Buffer.byteLength(JSON.stringify(compacted), 'utf8');
    rest.inputs = bytes > MAX_REPLAY_EXEC_INPUTS_BYTES ? { _truncated: `${Math.max(1, Math.round(bytes / 1024))} KB` } : compacted; }
  if (rest.diff !== undefined) rest.diff = compactReplayFields(rest.diff, DIFF_FIELDS); if (Array.isArray(rest.diffs)) {
    const diffs = rest.diffs.slice(0, 8).map(d => compactReplayFields(d, DIFF_FIELDS)); rest.diffs = diffs; if (rest.diff === undefined && diffs.length) rest.diff = diffs[0]; }
  if (Array.isArray(rest.content_blocks)) rest.content_blocks = rest.content_blocks.slice(0, 16).map(b => compactReplayFields(b, BLOCK_FIELDS, true)); return rest; }
export async function gitBranch(dir: string): Promise<string | null> { const parseHead = (raw: string): string | null | undefined => { const t = raw.trim();
    if (t.startsWith('ref: refs/heads/')) return t.slice(16).trim() || null; return /^[0-9a-f]{40,64}$/i.test(t) ? null : undefined; }; try {
    const dotGit = join(dir, '.git'), info = await stat(dotGit);
    if (info.isDirectory()) { const p = parseHead(await readFile(join(dotGit, 'HEAD'), 'utf8')); if (p !== undefined) return p; } else if (info.isFile()) {
      const ptr = (await readFile(dotGit, 'utf8')).trim();
      if (ptr.startsWith('gitdir:')) { const p = parseHead(await readFile(join(resolve(dir, ptr.slice(7).trim()), 'HEAD'), 'utf8')); if (p !== undefined) return p; } }
  } catch { /* fall through */ }
  try { const proc = Bun.spawn(['git', '-C', dir, 'rev-parse', '--abbrev-ref', 'HEAD'], { stdout: 'pipe', stderr: 'pipe', stdin: 'ignore' });
    const timer = setTimeout(() => proc.kill(), 2000); timer.unref?.();
    try { const out = (await new Response(proc.stdout).text()).trim(); await proc.exited; return proc.exitCode === 0 && out && out !== 'HEAD' ? out : null; }
    finally { clearTimeout(timer); } } catch { return null; } }
function compactHistoryWireMessage(message: DaemonTranscriptMessage, textLimit = MAX_HISTORY_TEXT_WIRE_BYTES): DaemonTranscriptMessage {
  const contentLimit = message.role === 'tool' ? Math.min(textLimit, MAX_HISTORY_TOOL_RESULT_WIRE_BYTES) : textLimit;
  const nextContent = typeof message.content === 'string' ? truncateHistoryWireText(message.content, contentLimit)
    : Array.isArray(message.content) ? message.content.map(p => isRecord(p) && p.type === 'text' && typeof p.text === 'string' && Buffer.byteLength(p.text, 'utf8') > contentLimit ? { ...p, text: truncateHistoryWireText(p.text, contentLimit) } : p)
    : message.content;
  const nextThinking = typeof message.thinking === 'string' ? truncateHistoryWireText(message.thinking, MAX_HISTORY_THINKING_WIRE_BYTES) : message.thinking;
  const nextToolCalls = Array.isArray(message.tool_calls) ? message.tool_calls.map(call => {
    if (!isRecord(call) || !isRecord(call.function) || call.function.arguments === undefined) return call;
    const raw = typeof call.function.arguments === 'string' ? call.function.arguments : JSON.stringify(call.function.arguments);
    return Buffer.byteLength(raw, 'utf8') > MAX_HISTORY_TOOL_ARGS_WIRE_BYTES ? { ...call, function: { ...call.function, arguments: truncateHistoryWireText(raw, MAX_HISTORY_TOOL_ARGS_WIRE_BYTES) } } : call;
  }) : message.tool_calls;
  if (nextContent === message.content && nextThinking === message.thinking && nextToolCalls === message.tool_calls) return message;
  return { ...message, content: nextContent, ...(nextThinking !== undefined ? { thinking: nextThinking } : {}), ...(nextToolCalls !== undefined ? { tool_calls: nextToolCalls } : {}) };
}
export function projectedHistoryPage(session: DaemonSession, limit: number, before?: unknown) { const hp = lazyHistoryPage(); const page = hp.sessionHistoryPage(session, limit, before);
  const projection = projectTranscriptForPayload(page.actions.flatMap(a => a.messages)); let offset = 0; const projectedActions = page.actions.map(action => {
    const messages = projection.messages.slice(offset, offset + action.messages.length).map(m => compactHistoryWireMessage(m)); offset += action.messages.length;
    const thinking = Array.isArray(action.thinking) ? action.thinking.map(i => typeof i === 'string' && Buffer.byteLength(i, 'utf8') > MAX_HISTORY_THINKING_WIRE_BYTES ? truncateHistoryWireText(i, MAX_HISTORY_THINKING_WIRE_BYTES) : i) : action.thinking;
    return { ...action, messages, thinking, executions: action.executions.map(e => replayExecutionPayload(e)) }; }); let keptStart = 0, totalWireBytes = 0;
  for (let i = projectedActions.length - 1; i >= 0; i--) { const actionBytes = Buffer.byteLength(JSON.stringify(projectedActions[i]), 'utf8');
    if (totalWireBytes + actionBytes > MAX_HISTORY_PAGE_WIRE_BYTES && i < projectedActions.length - 1) { keptStart = i + 1; break; } totalWireBytes += actionBytes; }
  const finalStart = page.start + keptStart; let finalActions = keptStart > 0 ? projectedActions.slice(keptStart) : projectedActions;
  if (finalActions.length === 1 && totalWireBytes > MAX_HISTORY_PAGE_WIRE_BYTES) { const only = finalActions[0]!;
    finalActions = [{ ...only, messages: only.messages.map(m => compactHistoryWireMessage(m, 32 * 1024)), executions: only.executions.map(e => replayExecutionPayload(e, true)) }];
  } const finalHasMore = finalStart > 0;
  return { actions: finalActions, has_more: finalHasMore, before: finalHasMore ? (keptStart > 0 ? hp.encodeHistoryCursor(session.id, finalStart, page.actions[keptStart]!) : page.before) : null, total_actions: page.total_actions };
}
function keepTailWithinBytes<T>(items: readonly T[], maxBytes: number): T[] { const kept: T[] = []; let total = 0; for (let i = items.length - 1; i >= 0; i--) {
    const bytes = Buffer.byteLength(JSON.stringify(items[i]), 'utf8'); if (total + bytes > maxBytes && kept.length) break; kept.push(items[i]!); total += bytes; }
  return kept.reverse(); }
function compactInflightChronology(chronology: { readonly messages: Array<DaemonSession['messages'][number]>; readonly toolExecutions: Array<Record<string, unknown>> } | undefined) {
  if (!chronology) return undefined; return {
    messages: keepTailWithinBytes(projectTranscriptForPayload(chronology.messages).messages.map(m => compactHistoryWireMessage(m, 64 * 1024)), MAX_INFLIGHT_CHRONOLOGY_WIRE_BYTES),
    toolExecutions: keepTailWithinBytes(chronology.toolExecutions.slice(-60).map(e => replayExecutionPayload(e)), MAX_INFLIGHT_CHRONOLOGY_WIRE_BYTES) }; }
export function sessionPayload(session: DaemonSession, contextLimit: number, costUsd: number | undefined, mcpStatus: Record<string, unknown> = {},
  requestedHistory?: number, historySession: DaemonSession = session, resolvedTodos?: readonly Record<string, unknown>[],
  inflightChronology?: { readonly messages: Array<DaemonSession['messages'][number]>; readonly toolExecutions: Array<Record<string, unknown>> }): JsonRpcPayload {
  const title = lazyTitleGenerator().displayTitle(optionalString(session.metadata.title) ?? '') || undefined;
  const lastOutcome = readTurnOutcome(session.messages.at(-1)?.turn_outcome), lastStop = lastOutcome?.reason;
  const subagentSnapshots = subagentSnapshotPanelPayloads(session.metadata);
  const transcript = projectTranscriptForPayload(requestedHistory === undefined ? historySession.messages : []); const goal = lazyGoalDomain().getGoal(session.metadata, session.id);
  const firstUser = session.messages.find(m => m.role === 'user'); return { id: session.id, key: session.sessionKey, ...sessionHierarchyPayload(session.metadata),
    ...(title ? { title } : {}), ...(subagentSnapshots.length ? { subagent_snapshots: subagentSnapshots } : {}), ...(goal ? { goal: goal.objective, goal_phase: goal.phase } : {}),
    agent_id: session.agentId, local_provider_label: localProviderLabel(session.metadata), ...localProviderRoutePayload(session.metadata),
    workspace: session.workspace, cwd: session.cwd, active_turn_id: session.activeTurnId, mode: session.interactionMode, plan_mode: session.planMode, model: session.model,
    ...(session.reasoningEffort ? { reasoning_effort: session.reasoningEffort } : {}), messages: session.messages.length, message_count: session.messages.length,
    preview: firstUser ? messageText(firstUser).slice(0, 160) : '',
    ...(requestedHistory === undefined ? { transcript: transcript.messages, tool_executions: session.toolExecutions.slice(-200).map(e => replayExecutionPayload(e)), thinking_content: session.thinkingContent.slice(-32) } : requestedHistory > 0 ? { history: projectedHistoryPage(historySession, requestedHistory) } : {}),
    todos: resolvedTodos ?? (session.inflightTodoResult === undefined ? lazyTodoSnapshot().todosFromExecutions(session.toolExecutions) : lazyTodoSnapshot().parseTodoList(session.inflightTodoResult)),
    ...(transcript.imagesOmitted > 0 ? { transcript_images_omitted: transcript.imagesOmitted } : {}), ...(session.activeTurnId ? (() => {
      const compact = compactInflightChronology(inflightChronology);
      const tools = session.inflightTools?.length ? session.inflightTools.slice(requestedHistory === 0 ? -12 : -60).map(t => ({ ...t })) : []; return { inflight: {
          user: session.inflightUser ?? '', assistant: session.inflightAssistant ? truncateHistoryWireText(session.inflightAssistant, MAX_HISTORY_TEXT_WIRE_BYTES) : '', streaming: true,
          ...(session.inflightSteers?.length ? { steers: session.inflightSteers.map(e => e.text).filter(Boolean) } : {}),
          ...(session.inflightStartedAt ? { started_at: session.inflightStartedAt / 1000 } : {}), ...(session.inflightThinking ? { thinking: session.inflightThinking } : {}),
          ...(tools.length ? { tools } : {}), ...(compact?.messages.length ? { messages: compact.messages } : {}),
          ...(compact?.toolExecutions.length ? { executions: compact.toolExecutions } : {}) } }; })() : {}),
    turn_count: session.turnCount, input_tokens: session.totalInputTokens, output_tokens: session.totalOutputTokens,
    total_tokens: session.totalInputTokens + session.totalOutputTokens, ...sessionRuntimeTelemetryPayload(session.extra.runtime_telemetry),
    ...(costUsd === undefined ? {} : { cost_usd: costUsd }), mcp_status: mcpStatus,
    context_tokens: sessionContextTokens(session, session.model), context_limit: contextLimit, max_context: contextLimit, ...sessionCallsPayload(session),
    ...(lastStop ? { last_stop_reason: lastStop } : {}), ...(lastOutcome?.turn_id ? { last_turn_id: lastOutcome.turn_id } : {}),
    cancel_requested: session.cancelRequested, last_active: session.lastActive / 1000, status: session.status }; }
const nonNegMetric = (r: Record<string, unknown>, k: string): number => typeof r[k] === 'number' && Number.isFinite(r[k]) && r[k] >= 0 ? r[k] : 0;
export function sessionCacheTokens(session: DaemonSession): { readonly read: number; readonly write: number } {
  const r = isRecord(session.extra.runtime_telemetry) ? session.extra.runtime_telemetry : undefined;
  return r ? { read: nonNegMetric(r, 'cacheReadTokens'), write: nonNegMetric(r, 'cacheWriteTokens') } : { read: 0, write: 0 }; }
export function sessionRuntimeTelemetryPayload(value: unknown): JsonRpcPayload { if (!isRecord(value)) return {};
  const cachePrompt = nonNegMetric(value, 'inputTokens') + nonNegMetric(value, 'cacheReadTokens') + nonNegMetric(value, 'cacheWriteTokens');
  const cacheHitRate = value.cacheTelemetryKnown !== true ? null : cachePrompt > 0 ? nonNegMetric(value, 'cacheReadTokens') / cachePrompt : Math.min(1, nonNegMetric(value, 'cacheHitRate'));
  const tps = nonNegMetric(value, 'tokensPerSecond'), ttftSamples = Math.trunc(nonNegMetric(value, 'ttftSamples')), ttftTotal = nonNegMetric(value, 'ttftTotalMs'); return {
    ...(cacheHitRate === null ? {} : { cache_hit_rate: cacheHitRate }),
    ...(value.cacheTelemetryKnown === true ? { cache_read_tokens: nonNegMetric(value, 'cacheReadTokens'), cache_write_tokens: nonNegMetric(value, 'cacheWriteTokens') } : {}),
    llm_duration_ms: nonNegMetric(value, 'llmDurationMs'), llm_steps: Math.trunc(nonNegMetric(value, 'llmSteps')),
    tool_duration_ms: nonNegMetric(value, 'toolDurationMs'), tool_steps: Math.trunc(nonNegMetric(value, 'toolSteps')),
    tokens_per_second: tps <= 100_000 ? tps : 0, ttft_samples: ttftSamples, ttft_total_ms: ttftTotal, ...(ttftSamples > 0 ? { ttft_avg_ms: ttftTotal / ttftSamples } : {}) }; }
export function sessionHierarchyPayload(metadata: Readonly<Record<string, unknown>>): JsonRpcPayload {
  const parent = optionalString(metadata.parent_session_id), sub = optionalString(metadata.subagent_id);
  const kind = optionalString(metadata.session_kind)?.toLowerCase() === 'subagent' || sub ? 'subagent' : 'main'; const root = optionalString(metadata.root_session_id) || parent;
  return { kind, session_kind: kind, ...(parent ? { parent_session_id: parent } : {}), ...(root ? { root_session_id: root } : {}), ...(sub ? { subagent_id: sub } : {}) }; }
export function withSubagentRevision(payload: JsonRpcPayload, known: string | undefined): JsonRpcPayload {
  const rows = Array.isArray(payload.subagent_snapshots) ? payload.subagent_snapshots : []; const revision = Bun.hash(JSON.stringify(rows)).toString(16);
  if (known !== undefined && known === revision) { const { subagent_snapshots: _rows, ...rest } = payload;
    return { ...rest, subagent_revision: revision, subagent_snapshots_unchanged: true }; } return { ...payload, subagent_revision: revision }; }
const SUBAGENT_DETAIL_LISTS = ['files_read', 'files_written', 'toolsets', 'rules'] as const;
export function withSummarySubagentRows(payload: JsonRpcPayload): JsonRpcPayload { if (!Array.isArray(payload.subagent_snapshots)) return payload;
  return { ...payload, subagent_snapshots: payload.subagent_snapshots.map(row => { if (!isRecord(row)) return row; const s: JsonRpcPayload = { ...row }; for (const k of SUBAGENT_DETAIL_LISTS) delete s[k]; return s; }) };
}
const SUBAGENT_STR_KEYS = ['name', 'title', 'agent_id', 'creator_id', 'parent_id', 'source_agent_id', 'model', 'prompt_profile', 'provider_profile', 'reasoning_effort', 'summary', 'error', 'history_session_id', 'created_at', 'updated_at'] as const;
const SUBAGENT_NUM_KEYS = ['api_calls', 'tool_count', 'input_tokens', 'output_tokens', 'reasoning_tokens', 'queue_size'] as const;
export function subagentSnapshotPanelPayloads(metadata: Readonly<Record<string, unknown>>): JsonRpcPayload[] { const rows: JsonRpcPayload[] = [];
  for (const v of lazySubagentPersistence().persistedSubagentSnapshotValues(metadata)) { const id = optionalString(v.id), status = optionalString(v.status); if (!id || !status) continue;
    const row: JsonRpcPayload = { id, status }; for (const k of SUBAGENT_STR_KEYS) { if (typeof v[k] === 'string' && v[k]) row[k] = v[k]; else if (v[k] === null) row[k] = null; }
    for (const k of SUBAGENT_NUM_KEYS) if (typeof v[k] === 'number' && Number.isFinite(v[k])) row[k] = v[k];
    for (const k of SUBAGENT_DETAIL_LISTS) if (Array.isArray(v[k])) row[k] = v[k].filter((i): i is string => typeof i === 'string'); const group = subagentGroupOf(v.group);
    if (group) row.group = { ...group }; if (v.closed === true) row.closed = true; rows.push(row); } return rows; }
export const exactSessionApiCalls = (s: DaemonSession): number | undefined => s.apiCallsComplete === true ? s.totalApiCalls ?? 0 : s.turnCount === 0 && s.totalApiCalls === undefined ? 0 : undefined;
function sessionCallsPayload(s: DaemonSession): JsonRpcPayload {
  const calls = exactSessionApiCalls(s);
  return { ...(calls === undefined ? {} : { calls }), calls_complete: calls !== undefined, ...(calls === undefined && s.totalApiCalls !== undefined ? { observed_calls: s.totalApiCalls } : {}), usage_complete: s.usageComplete ?? s.turnCount === 0 };
}
export function sessionUsagePayload(session: DaemonSession, contextMax: number): JsonRpcPayload {
  const used = sessionContextTokens(session, session.model);
  return { model: session.model, input: session.totalInputTokens, output: session.totalOutputTokens, total: session.totalInputTokens + session.totalOutputTokens,
    context_used: used, context_max: contextMax, context_percent: contextMax > 0 ? (used / contextMax) * 100 : 0, ...sessionCallsPayload(session) };
}
export const sessionHistoryPayload = (s: DaemonSession): JsonRpcPayload => ({ message_count: s.messages.length, turn_count: s.turnCount, input_tokens: s.totalInputTokens, output_tokens: s.totalOutputTokens });
export const savedSessionMatches = (s: SavedDaemonSession, needle: string): boolean => s.id.toLowerCase().startsWith(needle) || s.key.toLowerCase() === needle || s.title.toLowerCase() === needle;
export const savedSessionPayload = (s: SavedDaemonSession): JsonRpcPayload => ({
  id: s.id, session_id: s.id, key: s.key, kind: s.kind, session_kind: s.kind, resumable: s.resumable, title: s.title, agent_id: s.agentId, cwd: s.cwd,
  ...(s.model ? { model: s.model } : {}), ...(s.acpProvider ? { acp_provider: s.acpProvider } : {}), ...(s.acpAgentId ? { acp_agent_id: s.acpAgentId } : {}),
  ...(s.parentSessionId ? { parent_session_id: s.parentSessionId } : {}), ...(s.rootSessionId ? { root_session_id: s.rootSessionId } : {}),
  ...(s.status ? { status: s.status } : {}), ...(s.subagentId ? { subagent_id: s.subagentId } : {}),
  updated_at: s.updatedAt, turn_count: s.turnCount, messages: s.messageCount, message_count: s.messageCount, path: s.path });
export const savedSessionKind = (v: unknown): 'all' | 'main' | 'subagent' | undefined => { const n = optionalString(v)?.toLowerCase(); return n === 'all' || n === 'main' || n === 'subagent' ? n : undefined; };
export function cronJobPayload(job: CronJob): JsonRpcPayload { let tokens: { used: number | null; complete: boolean };
  try { tokens = lazyCronTokenUsage().scheduleTokenState(job.metadata.total_token_usage, job.runsStarted); } catch { tokens = { used: null, complete: false }; } return {
    token_budget: { ...tokens, maximum: job.maxTotalTokens ?? null, blocked: job.maxTotalTokens !== undefined && (!tokens.complete || tokens.used === null || tokens.used >= job.maxTotalTokens) },
    missed_run_policy: job.missedRunPolicy, misfire_grace_seconds: job.misfireGraceSeconds, overlap_policy: 'forbid',
    timeout_seconds: job.timeoutMs === undefined ? null : job.timeoutMs / 1000, max_retries: job.maxRetries ?? null,
    target_session_id: job.targetSessionId ?? null, stop_condition: job.stopCondition ?? null, expires_at: job.expiresAt ?? null,
    max_runs: job.maxRuns ?? null, runs_started: job.runsStarted, max_model_calls: job.maxModelCalls ?? null,
    max_total_tokens: job.maxTotalTokens ?? null, interval_seconds: job.intervalSeconds ?? null, id: job.id, prompt: job.prompt,
    schedule: job.schedule, timezone: job.timezone, deliver: job.deliver, recipient: job.recipient, paused: job.paused, oneshot: job.oneshot,
    last_run_at: job.lastRunAt ?? null, next_run_at: job.nextRunAt ?? null, workspace_id: job.workspaceId ?? null }; }
export const snapshotPayload = (s: SnapshotRecord): JsonRpcPayload => ({ id: s.id, label: s.label, commit_sha: s.commitSha, created_at: s.createdAt, workspace_dir: s.workspaceDir, ...(s.sessionId === undefined ? {} : { session_id: s.sessionId }), ...(s.turnIndex === undefined ? {} : { turn_index: s.turnIndex }) });
export const searchHitPayload = (h: TranscriptSearchHit): JsonRpcPayload => ({ session_id: h.sessionId, message_index: h.messageIndex, role: h.role, excerpt: h.excerpt, title: h.title, updated_at: h.updatedAt });
export const searchStatsPayload = (s: ReturnType<TranscriptSearchIndex['stats']>): JsonRpcPayload => ({ sessions: s.sessions, indexed_messages: s.indexedMessages, searchable_messages: s.searchableMessages, truncated_messages: s.truncatedMessages, unrecognized_messages: s.unrecognizedMessages });
export const initPayload = (s: DaemonSession, model: string, reasoningEffort = 'off', permissionMode: PermissionMode = lazyPermissions().DEFAULT_PERMISSION_MODE, contextLimit = 0): JsonRpcPayload => ({
  session_id: s.id, local_provider_label: localProviderLabel(s.metadata), ...localProviderRoutePayload(s.metadata),
  model, cwd: s.cwd, context_limit: contextLimit, agent_name: s.agentId, mode: s.interactionMode, plan_mode: s.planMode,
  ultra_mode: s.ultraMode === true, delegation_mode: lazyDelegationMode().delegationModeOf(s.metadata), reasoning_effort: reasoningEffort,
  permission_mode: permissionMode, skills: [], skill_descriptions: {}, head_hash: '', version: lazyRuntime().XERXES_VERSION });
export function statusUpdatePayload(s: DaemonSession, model: string, contextLimit: number, channelData: ChannelStatusData, reasoningEffort = 'off', permissionMode: PermissionMode = lazyPermissions().DEFAULT_PERMISSION_MODE, mcpStatus: Record<string, unknown> = {}, costUsd?: number): JsonRpcPayload {
  const goal = lazyGoalDomain().getGoal(s.metadata, s.id);
  return {
    model, goal: goal?.objective ?? null, goal_phase: goal?.phase ?? null, context_tokens: sessionContextTokens(s, model),
    max_context: contextLimit, input_tokens: s.totalInputTokens, output_tokens: s.totalOutputTokens,
    ...(costUsd === undefined ? {} : { cost_usd: costUsd }), ...sessionCallsPayload(s), turn_count: s.turnCount, ...sessionRuntimeTelemetryPayload(s.extra.runtime_telemetry),
    plan_mode: s.planMode, ultra_mode: s.ultraMode === true, delegation_mode: lazyDelegationMode().delegationModeOf(s.metadata), mode: s.interactionMode,
    reasoning_effort: reasoningEffort, permission_mode: permissionMode, mcp_status: mcpStatus,
    channels: channelData.channels, channels_available: channelData.available, channels_configured: channelData.configured };
}
export const sessionContextScaffold = (s: DaemonSession) => ({ systemPrompt: s.requestScaffold?.systemPrompt ?? s.systemPromptAddendum, toolSchemas: s.requestScaffold?.toolSchemas });
const contextEstimateOpts = (s: DaemonSession, model: string) => { const sc = sessionContextScaffold(s); return { model, ...(sc.systemPrompt ? { systemPrompt: sc.systemPrompt } : {}), ...(sc.toolSchemas?.length ? { toolSchemas: sc.toolSchemas } : {}) }; };
export const compactionBudget = (budget: number, session: DaemonSession, model: string): number => {
  const wu = lazyWindowUsage();
  return Math.max(4096, Math.floor(budget / wu.contextCalibrationRatio(session.metadata, model)) - wu.estimateContextTokens([], contextEstimateOpts(session, model)));
};
export function sessionContextMessages(session: DaemonSession, source: readonly Readonly<Record<string, unknown>>[] = session.messages): readonly Readonly<Record<string, unknown>>[] {
  const tools = session.requestScaffold?.toolSchemas;
  return tools?.length && !isRecord(session.metadata.acp_binding)
    ? lazySearchHistory().projectToolSearchHistory(source, tools) : source;
}
export function sessionContextTokens(session: DaemonSession, model: string, messages = sessionContextMessages(session)): number {
  const ext = acpContextUsed(session);
  if (ext !== undefined && isRecord(session.metadata.acp_binding)) return ext;
  const wu = lazyWindowUsage();
  return Math.ceil(wu.contextCalibrationRatio(session.metadata, model) * wu.estimateContextTokens(messages, contextEstimateOpts(session, model)));
}
export const channelStatusPayload = (s: ManagedChannelStatus): JsonRpcPayload => ({ name: s.name, adapter_name: s.adapterName, enabled: s.enabled, ...(s.lastOperation === undefined ? {} : { last_operation: s.lastOperation }), ...(s.lastError === undefined ? {} : { last_error: s.lastError }) });
export const channelStatusEventPayload = (d: ChannelStatusData): JsonRpcPayload => ({ channels: d.channels, channels_available: d.available, channels_configured: d.configured });
const HARNESS_REPLAY_ORIGINS = new Set(['goal', 'monitor', 'schedule', 'harness']);
export const isHarnessReplayOrigin = (origin: unknown): boolean => typeof origin === 'string' && HARNESS_REPLAY_ORIGINS.has(origin);
const INTERNAL_HEAD_PREFIXES = ['[sub-agent events]', '<system-reminder>', '[Workspace guard]', '[Objective gate]', '[Previous conversation summary'] as const;
const INTERNAL_FULL_PREFIXES = ['Please compact this conversation:', 'Write a reusable agent skill called', 'Generate an image matching this brief'] as const;
export function looksLikeInternalReplayMessage(text: string): boolean { const trimmed = text.trimStart(), head = trimmed.slice(0, 64);
  return /^Goal round \d+\/(?:\d+|unlimited) — /.test(trimmed) || (head.startsWith('[Skill') && head.includes('activated'))
    || INTERNAL_HEAD_PREFIXES.some(p => head.startsWith(p)) || INTERNAL_FULL_PREFIXES.some(p => trimmed.startsWith(p)); }
export function firstExchangeText(session: DaemonSession, role: 'assistant' | 'user'): string {
  for (const m of session.messages) { if (m.role.toLowerCase() !== role) continue; const t = messageText(m).trim(); if (t) return t; } return ''; }
const STEER_REPLAY_PREFIX = /^\[(?:mid-turn steer from user|steer from [^\]\r\n]+?(?: saved for next turn)?)\](?:\r?\n|$)/;
const cleanUserReplayText = (raw: string): string => { const { stripTurnContext } = lazyContextAssembly(); return stripTurnContext(stripTurnContext(raw).replace(STEER_REPLAY_PREFIX, '')).trim(); };
export function messageText(message: DaemonSession['messages'][number]): string { const isUser = message.role.toLowerCase() === 'user';
  if (typeof message.text === 'string') return isUser ? cleanUserReplayText(message.text) : message.text.trim();
  if (isUser && typeof message.displayText === 'string') return cleanUserReplayText(message.displayText); const c = message.content;
  if (typeof c === 'string') return isUser ? cleanUserReplayText(c) : c.trim(); if (Array.isArray(c)) {
    const joined = c.map(p => typeof p === 'string' ? p : isRecord(p) ? stringValue(p.text) || stringValue(p.content) : '').filter(Boolean).join('\n');
    return isUser ? cleanUserReplayText(joined) : joined.trim(); } const fb = isRecord(c) ? stringValue(c.text) || stringValue(c.content) : '';
  return isUser ? cleanUserReplayText(fb) : fb; }
export function extractImmortalsTaskPrompt(raw: string): string | undefined { const m = /^\/(?:immortals|swarm)\s+([\s\S]+)$/i.exec(raw.trim()); if (!m?.[1]) return undefined;
  const parsed = lazySwarmCommand().parseSwarmCommand(m[1]); return parsed.kind === 'activate' ? parsed.task : undefined; }
export const wrapImmortalsSteerDirective = (content: string): string => ['[Immortals Coordinator ACTIVE — user invoked /immortals]',
  'You MUST use the `swarm` tool (`swarm{action:"title", title:"..."}` and `swarm{action:"add", name, brief, workspace, ...}`) so workers appear on the Immortals Board.',
  'Do NOT substitute `AgentTool`, `SpawnAgents`, or plain subagents for `swarm{action:"add"}`.', '', content].join('\n');
export function explicitBuiltInTransportModel(model: string): string | undefined { const t = model.trim(), l = t.toLowerCase(); if (!t) return undefined;
  if (l.startsWith('claude-code/') || l.startsWith('openai-codex/') || l.startsWith('codex/')) return t; return l.startsWith('cc/') ? `claude-code/${t.slice(3)}` : undefined; }
export function builtInTransportProvider(model: string): 'claude-code' | 'openai-codex' | undefined { const l = model.trim().toLowerCase();
  if (l.startsWith('claude-code/') || l.startsWith('cc/')) return 'claude-code'; return l.startsWith('openai-codex/') || l.startsWith('codex/') ? 'openai-codex' : undefined; }
export function formatLoopJobsList(rawJobs: unknown): string { const jobs = Array.isArray(rawJobs) ? rawJobs.filter(isRecord) : [];
  if (!jobs.length) return 'No session follow-ups scheduled.'; return jobs.map(j => {
    const id = optionalString(j.id) ?? 'unknown', st = j.paused === true ? 'paused' : optionalString(j.status) ?? 'active';
    const sch = optionalString(j.schedule) ?? optionalString(j.next_run_at) ?? '', pr = (optionalString(j.prompt) ?? '').replace(/\s+/g, ' ').slice(0, 80);
    return `• ${id} [${st}]${sch ? ` (${sch})` : ''}${pr ? ` — ${pr}` : ''}`; }).join('\n'); }
export function formatBackgroundActivitySummary(result: JsonRpcPayload): string { const rows = Array.isArray(result.rows) ? result.rows.filter(isRecord) : [];
  if (!rows.length) return 'No background activity recorded.'; return rows.slice(0, 20).map(r => {
    const kind = optionalString(r.kind) ?? 'task', label = optionalString(r.label) ?? optionalString(r.title) ?? optionalString(r.id) ?? kind;
    const state = optionalString(r.state) ?? optionalString(r.status) ?? '', detail = optionalString(r.detail) ?? optionalString(r.summary) ?? '';
    return `• [${kind}] ${label}${state ? ` (${state})` : ''}${detail ? ` — ${detail}` : ''}`; }).join('\n'); }
/** Callers own the time limit. `silentMs` streams every call and ends it only when the provider stops sending. */
export function createCompactionClient(model: string, profile: ProviderProfile | undefined, status: JsonRpcPayload, options: { readonly silentMs?: number } = {}): LlmClient { let inner: Promise<LlmClient> | undefined;
  const resolveInner = (): Promise<LlmClient> => (inner ??= (async () => { const [{ createLlmClient }, { profileSessionOptions }] = await Promise.all([import('../llms/client.js'),
      import('../auth/profileSessionOptions.js')]); const builtIn = explicitBuiltInTransportModel(model); if (!profile && builtIn) return createLlmClient(builtIn, {}, {});
    return createLlmClient(model, { ...(profile?.api_key ? { api_key: profile.api_key } : {}), ...(profile?.base_url ? { base_url: profile.base_url } : {}),
      ...(profile?.provider ? { provider: profile.provider } : {}), ...(!profile && typeof status.base_url === 'string' && status.base_url ? { base_url: status.base_url } : {}),
      ...(!profile && typeof status.provider === 'string' && status.provider ? { provider: status.provider } : {}) }, profileSessionOptions(profile)); })());
  const { silentMs } = options;
  const stream: LlmClient['stream'] = async function* (request, signal) { const client = await resolveInner();
    if (silentMs === undefined) { yield* client.stream(request, signal); return; }
    const { withSilenceLimit } = await import('../llms/silenceLimit.js'); yield* withSilenceLimit(s => client.stream(request, s), silentMs, signal); };
  return { stream, async complete(request, signal) { const client = await resolveInner();
      if (client.complete && silentMs === undefined) return client.complete(request, signal);
      const { collectLlmCompletion } = await import('../llms/client.js'); return collectLlmCompletion(stream(request, signal)); },
    async close() { if (!inner) return; const client = await inner.catch(() => undefined); if (client) (await import('../llms/client.js')).closeLlmClient(client); } }; }
export function requireConfiguredModel(model: string | undefined): string { const configured = model?.trim() ?? '';
  if (!configured) { const { ConfigurationError } = lazyErrors(); throw new ConfigurationError('model', 'is not configured; select a provider model or pass an explicit model in runtime configuration'); } return configured; }
const SUBSCRIPTION_PROVIDERS = new Set(['claude-code', 'kimi-code', 'openai-codex']);
export function profileAcceptsModelSync(profile: ProviderProfile, model: string, mode: 'explicit' | 'claim' = 'explicit'): boolean {
  if (!SUBSCRIPTION_PROVIDERS.has(profile.provider)) return true; const { bareModel } = lazyProviderRegistry(); const bare = bareModel(model);
  if (profile.provider === 'claude-code') return /^claude[-_]code\//i.test(model) || Boolean(loadedClaudeCodeCatalog?.find(bare));
  const listed = Object.keys(profile.model_capabilities ?? {}); if (listed.length) return listed.includes(model) || listed.includes(bare);
  return mode === 'explicit' || model === profile.model || bare === bareModel(profile.model); }
export function sessionProviderSync(profiles: { get(n: string): ProviderProfile | undefined; list(): readonly ProviderProfile[]; active(): ProviderProfile | undefined },
  session: { metadata: Record<string, unknown> }, model: string): ProviderProfile | undefined { const pinned = session.metadata.provider_profile;
  if (typeof pinned === 'string' && pinned) { const profile = profiles.get(pinned);
    if (!profile || !profileAcceptsModelSync(profile, model)) throw new Error(`Provider profile ${pinned} cannot serve ${model}. Use /model to select its provider and model together.`);
    return profile; } const all = profiles.list(); if (!all.some(p => p.provider !== 'claude-code')) return undefined; const slash = model.indexOf('/');
  const prefix = slash > 0 ? lazyProfiles().canonicalProfileName(model.slice(0, slash).toLowerCase()) : '';
  const owners = all.filter(p => (prefix && (p.name.toLowerCase() === prefix || p.provider.toLowerCase() === prefix)) || p.model === model || Object.hasOwn(p.model_capabilities ?? {}, model));
  const owner = owners.length === 1 ? owners[0] : undefined;
  if (owner && profileAcceptsModelSync(owner, model, 'claim')) { session.metadata.provider_profile = owner.name; return owner; } let inferred = '';
  try { inferred = lazyProviderRegistry().resolveProvider(model); } catch { /* custom model */ }
  const compatible = all.filter(p => profileAcceptsModelSync(p, model, 'claim'));
  const native = compatible.filter(p => p.provider === inferred || (inferred === 'openai' && p.provider === 'openai-codex'));
  const known = native.length ? native : compatible.filter(p => p.model === model || Object.hasOwn(p.model_capabilities ?? {}, model)); const active = profiles.active();
  const profile = known.find(p => p.name === active?.name) ?? (known.length === 1 ? known[0] : undefined)
    ?? (!known.length && active && profileAcceptsModelSync(active, model, 'claim') && (!inferred || active.provider === 'openai') ? active : undefined);
  if (!profile && all.length) throw new Error(`No unambiguous provider profile for ${model}. Use /model to select its provider and model together.`);
  if (profile) session.metadata.provider_profile = profile.name; return profile; }
export const errorMessage = (error: unknown): string => error instanceof Error ? error.message : String(error);
export const integerValue = (v: unknown): number => typeof v === 'number' && Number.isFinite(v) ? Math.max(0, Math.trunc(v)) : 0;
export const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
export const newConnectionKey = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12);
export const optionalString = (v: unknown): string | undefined => typeof v === 'string' && v.trim() ? v.trim() : undefined;
export const nullablePositiveSafeInteger = (v: unknown): number | null | undefined => v === null ? null : typeof v === 'number' && Number.isSafeInteger(v) && v > 0 ? v : undefined;
export const integerOption = (v: unknown): number | undefined => typeof v === 'number' && Number.isInteger(v) && v > 0 ? v : undefined;
export const stringValue = (v: unknown): string => typeof v === 'string' ? v : '';
export const booleanValue = (v: unknown, fb: boolean): boolean => typeof v === 'boolean' ? v : fb;
export const numberValue = (v: unknown): number => typeof v === 'number' && Number.isFinite(v) ? v : 0;
export const normalizeProviderIdentity = (v: string): string => v.trim().toLowerCase().replaceAll('_', '-');
export const normalizeBaseUrlIdentity = (v: string): string => v.trim().replace(/\/+$/u, '');
export const discoveredContextKey = (p: ProviderProfile, model: string): string => [p.name, normalizeProviderIdentity(p.provider), normalizeBaseUrlIdentity(p.base_url), model.trim()].join('\u0000');
export const discoveredContextProfilePrefix = (p: ProviderProfile): string => `${p.name}\u0000`;
export function resolveProviderSafely(model: string, profile: ProviderProfile | undefined): ProviderName | undefined { if (!model.trim()) return undefined;
  try { return lazyProviderRegistry().resolveProvider(model, { ...(profile?.provider ? { provider: profile.provider } : {}), ...(profile?.base_url ? { base_url: profile.base_url } : {}) }); }
  catch { return undefined; } }
const BROWSE_HIDDEN = new Set(['.git', '.DS_Store']);
const externalMentionPath = (raw: string): boolean => raw.startsWith('/') || raw.startsWith('~/') || raw === '~' || raw.startsWith('../') || /^[A-Za-z]:[\\/]/.test(raw);
const mentionCompletionValue = (p: string): string => /\s/.test(p) ? `@"${p.replaceAll('"', '\\"')}"` : `@${p}`;
const completionDirectory = (prefix: string, cwd: string): string => {
  const exp = prefix === '~' || prefix === '~/' ? homedir() : prefix.startsWith('~/') ? resolve(homedir(), prefix.slice(2)) : prefix;
  return isAbsolute(exp) ? resolve(exp) : resolve(cwd, exp); };
export async function completePath(text: string, cwd: string, directoryBrowse = false, offset = 0): Promise<JsonRpcPayload[]> {
  const token = directoryBrowse ? text : text.trim().split(/\s+/).at(-1) ?? ''; const mention = !directoryBrowse && token.startsWith('@'), raw = mention ? token.slice(1) : token;
  if (mention && !externalMentionPath(raw)) { const query = raw.replace(/^"/, '').replace(/^\.\//, '');
    if (!query) return []; const result = await (await import('./projectFileMentions.js')).searchProjectFileMentions(cwd, query); if (result.matches.length) {
      return result.matches.slice(0, 8).map(m => ({ value: mentionCompletionValue(relative(cwd, m.absolutePath).replaceAll('\\', '/') || m.basename), label: m.relativePath, meta: 'file' }));
    } } if (!directoryBrowse && !mention && (!raw || (raw[0] !== '/' && raw[0] !== '.' && raw[0] !== '~' && !raw.includes('/')))) return [];
  const slash = raw.lastIndexOf('/'), prefix = slash >= 0 ? raw.slice(0, slash + 1) : '', base = slash >= 0 ? raw.slice(slash + 1) : raw;
  const directory = completionDirectory(prefix || '.', cwd); try { const entries = await readdir(directory, { withFileTypes: true }); const sorted = entries
      .filter(e => (directoryBrowse ? base.startsWith('.') || !BROWSE_HIDDEN.has(e.name) : base.startsWith('.') || !e.name.startsWith('.')) && (!base || e.name.toLowerCase().startsWith(base.toLowerCase())))
      .sort((a, b) => directoryBrowse ? Number(b.isDirectory()) - Number(a.isDirectory()) || a.name.replace(/^\./, '').toLowerCase().localeCompare(b.name.replace(/^\./, '').toLowerCase()) || a.name.localeCompare(b.name) : a.name.localeCompare(b.name))
      .slice(offset, offset + 50); return await Promise.all(sorted.map(async e => { const label = `${e.name}${e.isDirectory() ? '/' : ''}`;
      const modified = directoryBrowse && !e.isDirectory() ? await stat(resolve(directory, e.name)).then(i => new Date(i.mtimeMs).toISOString(), () => undefined) : undefined;
      return { value: `${mention ? '@' : ''}${prefix}${label}`, label, meta: e.isDirectory() ? 'dir' : 'file', ...(modified ? { modified_at: modified } : {}) }; }));
  } catch (error) { if (directoryBrowse) throw error; return []; } }
export const formatSessionHistory = (s: DaemonSession): string => `Messages: ${s.messages.length}\nTurns: ${s.turnCount}\nInput tokens: ${s.totalInputTokens}\nOutput tokens: ${s.totalOutputTokens}`;
export const isPermissionMode = (v: string): v is PermissionMode => v === 'accept-all' || v === 'auto' || v === 'manual' || v === 'plan';
export const runtimePermissionMode = (v: unknown): PermissionMode => { const m = stringValue(v); return isPermissionMode(m) ? m : lazyPermissions().DEFAULT_PERMISSION_MODE; };
export const isDaemonUiAction = (v: string): v is DaemonUiAction => v === 'paste' || v === 'queue' || v === 'skin' || v === 'statusbar' || v === 'voice';
export const projectInitializationPrompt = (projectDirectory: string, args: string): string => ['Initialize this repository for Xerxes using evidence from the current workspace.',
  `Project root: \`${projectDirectory}\`.`, ...(args.trim() ? ['', `Additional request: ${args.trim()}`] : []), '',
  'Inspect package manifests, source directories, CI workflows, existing docs, XERXES.md, AGENTS.md and existing .xerxes/.agents setup before changing files. Ground every choice in this repository; do not create a generic roster of unrelated experts.',
  'Write or carefully update XERXES.md with real build/test commands, architecture, conventions and useful operating notes. Preserve accurate content and user instructions.',
  'Use create_project_setup to create a small useful set of missing specialists, skills and slash commands. Do not write their files with generic file tools: create_project_setup validates formats, preserves existing files and records trust for newly authored workflows. If that tool is unavailable, report the blocker rather than claiming setup is done.',
  "Agents go in .xerxes/agents/<name>.md. Give each a concrete when-to-use description and repo-specific instructions. Select only tools it needs, using registered tool names; omitted tools default to read-only file exploration. Do not pin provider/model names: inherit the user's model selection or configured intelligence tier.",
  'Skills go in .xerxes/skills/<name>/SKILL.md and contain reusable domain workflows with relevant paths and verification steps. Commands go in .xerxes/commands/<name>.md and describe user-invoked workflows, such as repo-test or repo-review, using $ARGUMENTS for optional user input. Avoid reserved command names and duplicate skill/command names.',
  'Do not overwrite existing specialists, skills or commands. Reuse what fits and add only missing capabilities. Do not create scheduled jobs, start agents or execute generated command instructions as part of setup.',
  'Finish with the actual created/skipped paths and examples of invoking the new commands and specialists. Explain any missing capabilities or errors. The daemon refreshes discovery after this turn; do not claim a live provider test unless one was actually run.',
].join('\n');
export function displayedRuntimeConfig(status: JsonRpcPayload): JsonRpcPayload { const out: JsonRpcPayload = {};
  for (const k of DISPLAYED_RUNTIME_CONFIG_KEYS) { const v = status[k]; if (typeof v === 'boolean' || typeof v === 'number' || typeof v === 'string') out[k] = v; } return out; }
export function samplingConfig(status: JsonRpcPayload): Record<string, boolean | number | string | undefined> {
  const model = typeof status.model === 'string' && status.model ? status.model : undefined;
  const route = { provider: typeof status.provider === 'string' ? status.provider : undefined, baseUrl: typeof status.base_url === 'string' ? status.base_url : undefined };
  const defaults: Readonly<Record<string, number | undefined>> = { ...lazySamplingDefaults().nativeSamplingDefaults(model, route), ...(lazyRuntimeConnection().openAiOutputTokens(model ?? '', status) ? { max_tokens: lazyOutputTokens().DEFAULT_MAX_OUTPUT_TOKENS } : {}) };
  return Object.fromEntries(NATIVE_SAMPLING_KEYS.map(k => { const v = status[k]; return [k, typeof v === 'boolean' || typeof v === 'number' || typeof v === 'string' ? v : defaults[k]]; }));
}
export const isNativeSamplingKey = (v: string): v is NativeSamplingKey => (NATIVE_SAMPLING_KEYS as readonly string[]).includes(v);
export function parseNativeSamplingValue(key: NativeSamplingKey, raw: string, efforts: readonly string[], openAiLimits: boolean): boolean | number | string | undefined {
  if (key === 'thinking') { const l = raw.toLowerCase(); return ['on', 'true', '1'].includes(l) ? true : ['off', 'false', '0'].includes(l) ? false : undefined; }
  if (key === 'reasoning_effort') return efforts.find(e => e.toLowerCase() === raw.trim().toLowerCase());
  if (key === 'service_tier') { const t = raw.trim().toLowerCase(); return ['auto', 'default', 'flex', 'priority'].includes(t) ? t : undefined; } const v = Number(raw);
  if (!Number.isFinite(v)) return undefined; if (key === 'temperature') return v >= 0 && v <= 2 ? v : undefined; if (key === 'top_p' || key === 'min_p') return v >= 0 && v <= 1 ? v : undefined;
  if (key === 'max_tokens' && openAiLimits) return Number.isSafeInteger(v) && (v === -1 || (v >= 1 && v <= 1_000_000)) ? v : undefined;
  if (key === 'max_tokens' || key === 'top_k' || key === 'thinking_budget') return Number.isInteger(v) && v >= 0 && v <= 100_000 ? v : undefined;
  return v >= -2 && v <= 2 ? v : undefined; }
export function invalidSamplingMessage(key: NativeSamplingKey, efforts: readonly string[], openAiLimits: boolean): string {
  if (key === 'max_tokens' && openAiLimits) return '`max_tokens` must be a positive integer from 1 to 1000000, or `-1` for no user-set output cap. `0` is not a valid output budget.';
  if (key === 'temperature') return '`temperature` must be a finite number from 0 to 2.'; if (key === 'top_p' || key === 'min_p') return `\`${key}\` must be a finite number from 0 to 1.`;
  if (key === 'thinking') return '`thinking` must be `on` or `off`.';
  if (key === 'reasoning_effort') return efforts.length ? `\`reasoning_effort\` must be one of: ${efforts.join(', ')}.` : '`reasoning_effort` is not available for this model.';
  if (key === 'service_tier') return '`service_tier` must be one of: auto, default, flex, priority.'; return `\`${key}\` must be a valid finite numeric value.`; }
export const agentDefinitionPayload = (d: AgentDefinition): JsonRpcPayload => ({ name: d.name, description: d.description, source: d.source, model: d.model, tools: [...d.tools], allowed_tools: d.allowedTools === null ? null : [...d.allowedTools], exclude_tools: [...d.excludeTools], max_depth: d.maxDepth, isolation: d.isolation });
export const profileCostBasis = (p: ProviderProfile | undefined): 'subscription' | undefined => p && lazyProviderRegistry().providerBilledBySubscription(p.provider, { ...(p.api_key ? { apiKey: p.api_key } : {}) }) ? 'subscription' : undefined;
export function profileOverrides(profile: ProviderProfile | undefined): JsonRpcPayload { const cleared = Object.fromEntries(NATIVE_SAMPLING_KEYS.map(k => [k, null]));
  const { nativeSamplingDefaults } = lazySamplingDefaults();
  if (!profile) return { ...cleared, ...nativeSamplingDefaults(undefined) };
  return { ...cleared, ...nativeSamplingDefaults(profile.model || undefined, { provider: profile.provider, baseUrl: profile.base_url }), ...profile.sampling, provider_profile: profile.name, model: profile.model, base_url: profile.base_url, api_key: profile.api_key, provider: profile.provider };
}
export function localProviderRoutePayload(metadata: Record<string, unknown>): JsonRpcPayload { const m = metadata[LOCAL_PROVIDER_BINDING];
  return isRecord(m) && typeof m.profile === 'string' && typeof m.model === 'string' ? { local_provider_route: { profile: m.profile, model: m.model } } : {}; }
export const profilePayload = (p: ProviderProfile & { readonly active: boolean }): JsonRpcPayload => {
  const pr = lazyProfiles();
  return {
    name: p.name, label: pr.profileLabel(p.name), base_url: p.base_url, model: p.model, provider: p.provider, sampling: { ...p.sampling },
    active: p.active, local: isLocalProfileFast(p), signs_in: pr.signsInPerMachine(p.provider), ...(p.responses_api === undefined ? {} : { responses_api: p.responses_api }),
  };
};
export const providerTypePayloads = (): JsonRpcPayload[] => Object.values(lazyProviderRegistry().PROVIDERS).map(c => ({ name: c.name, transport: c.transport, base_url: c.baseUrl ?? null, api_key_env: c.apiKeyEnv ?? null }));
export function describedModel(profile: Pick<ProviderProfile, 'provider' | 'base_url'>, model: string,
  catalogs?: { readonly modelsDev: Pick<typeof modelsDevType, 'find'>; readonly claudeCode: { find(model: string): { readonly resolvedModel?: string; readonly displayName?: string; readonly description?: string } | undefined } },
): { displayName?: string; description?: string } {
  const { PROVIDERS } = lazyProviderRegistry();
  const config = Object.prototype.hasOwnProperty.call(PROVIDERS, profile.provider) ? PROVIDERS[profile.provider as keyof typeof PROVIDERS] as { readonly modelsDevVendor?: string } : undefined;
  const cc = profile.provider === 'claude-code' ? (catalogs?.claudeCode ?? loadedClaudeCodeCatalog)?.find(model) : undefined;
  const lookupModel = cc?.resolvedModel?.replace(/\[[^\]]*\]$/, '') ?? model; const vendor = config?.modelsDevVendor;
  const cat = (catalogs?.modelsDev ?? lazyModelsDev().modelsDev).find(vendor ? { model: lookupModel, provider: vendor } : { model: lookupModel, provider: profile.provider, ...(profile.base_url ? { baseUrl: profile.base_url } : {}) });
  const displayName = cc?.displayName ?? cat?.displayName, description = cc?.description ?? cat?.description;
  return { ...(displayName ? { displayName } : {}), ...(description ? { description } : {}) }; }
export function modelCapabilityPayload(profile: ProviderProfile, model: string): JsonRpcPayload {
  const r = lazyProfiles().resolvedProfileModelCapabilities(profile, model), d = describedModel(profile, model);
  const displayName = profile.model_capabilities?.[model]?.display_name ?? d.displayName; return {
    id: model, ...(displayName && displayName !== model ? { display_name: displayName } : {}), ...(d.description ? { description: d.description } : {}),
    ...(r.contextLimit === undefined ? {} : { context_limit: r.contextLimit }), ...(r.contextSource === 'unknown' ? {} : { context_source: r.contextSource }),
    ...(r.maxOutputTokens === undefined ? {} : { max_output_tokens: r.maxOutputTokens }), ...(r.outputSource === 'unknown' ? {} : { output_source: r.outputSource }),
    ...(r.contextSource === 'override' || r.outputSource === 'override' ? { overridden: true } : {}) }; }
export const agentPresetPayload = (p: AgentPresetEntry): JsonRpcPayload => ({ id: p.id, name: p.name, description: p.description, trust: p.trust, is_default: p.isDefault, manageable: p.manageable, ...(p.broken ? { broken: p.broken } : {}) });
export const forgePackagePayload = (pkg: DeclarativeForgePackage, includeTemplate = false): JsonRpcPayload => ({ name: pkg.name, version: pkg.version, description: pkg.description,
  parameters: pkg.parameters.map(p => ({ name: p.name, description: p.description, required: p.required, ...(p.defaultValue === undefined ? {} : { default: p.defaultValue }) })),
  ...(includeTemplate ? { template: pkg.template } : {}), created_at: pkg.createdAt });
export const creatorTracePayload = (r: CreatorTraceRow): JsonRpcPayload => ({ action: r.action, name: r.name, version: r.version, status: r.status, detail: r.detail, at: r.at });
export const runtimeOverrides = (params: JsonRpcPayload): JsonRpcPayload => Object.fromEntries(Object.entries(params).filter(([k]) => RUNTIME_OVERRIDE_KEYS.has(k)));
export const stringRecord = (v: unknown): Record<string, string> => isRecord(v) ? Object.fromEntries(Object.entries(v).filter((e): e is [string, string] => typeof e[1] === 'string')) : {};
export function questionAnswersRecord(value: unknown): Record<string, string | readonly string[]> { if (!isRecord(value)) return {};
  const out: Record<string, string | readonly string[]> = {}; for (const [k, v] of Object.entries(value)) { if (typeof v === 'string') out[k] = v;
    else if (Array.isArray(v)) { const items = v.filter((i): i is string => typeof i === 'string'); if (items.length) out[k] = items; } } return out; }
export function flattenQuestionAnswers(answers: Readonly<Record<string, string | readonly string[]>>): Record<string, string> { const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(answers)) out[k] = Array.isArray(v) ? v.join('\n') : String(v); return out; }
export async function closeServer(server: Server | undefined): Promise<void> { if (!server) return;
  await new Promise<void>((res, rej) => server.close(e => (!e || (e as NodeJS.ErrnoException).code === 'ERR_SERVER_NOT_RUNNING') ? res() : rej(e))); }
export function monitorEvidenceInWorkspace(workspace: string, evidenceDir: string): boolean {
  const { resolveProjectDirectory } = lazyPaths();
  const p = relative(resolveProjectDirectory(workspace), resolveProjectDirectory(evidenceDir)); return p === '' || (p !== '..' && !p.startsWith('..' + sep) && !isAbsolute(p)); }
export const runNoticeBody = (run: Pick<RunRecord, 'kind' | 'state' | 'title' | 'error' | 'id'>): string =>
  `${run.kind} ${run.state}: ${(run.state !== 'succeeded' && run.error ? run.error : run.title).slice(0, 160)}\n/runs inspect ${run.id}`;
export function parseSideQuestionArgs(raw: string): { readonly model?: string; readonly question: string } { const trimmed = raw.trim(); if (!trimmed) return { question: '' };
  const m = /^(?:--model|-m)(?:=|\s+)("[^"]+"|'[^']+'|\S+)(?:\s+([\s\S]*))?$/.exec(trimmed); if (!m) return { question: trimmed };
  const model = m[1]!.replace(/^["']|["']$/g, '').trim(); return { ...(model ? { model } : {}), question: (m[2] ?? '').trim() }; }
export function findProfileForSideQuestionModel(profiles: readonly ProviderProfile[], requestedModel: string): { readonly effectiveModel: string; readonly profile: ProviderProfile } | undefined {
  const t = requestedModel.trim(); if (!t) return undefined; const has = (p: ProviderProfile, c: string): boolean => p.model === c
    || Boolean(p.model_capabilities && Object.hasOwn(p.model_capabilities, c)) || Boolean(p.model_overrides && Object.hasOwn(p.model_overrides, c))
    || (Array.isArray((p as { readonly models?: readonly string[] }).models) && (p as { readonly models?: readonly string[] }).models!.includes(c));
  const exact = profiles.find(p => p.model === t) ?? profiles.find(p => has(p, t)); if (exact) return { profile: exact, effectiveModel: t }; const colon = t.indexOf(':');
  if (colon > 0) { const pre = t.slice(0, colon).trim().toLowerCase(), suf = t.slice(colon + 1).trim();
    const hit = suf ? profiles.find(p => p.name.toLowerCase() === pre || p.provider.toLowerCase() === pre) : undefined; if (hit) return { profile: hit, effectiveModel: suf }; }
  const slash = t.indexOf('/'); if (slash > 0) { const pre = lazyProfiles().canonicalProfileName(t.slice(0, slash).trim().toLowerCase()), suf = t.slice(slash + 1).trim();
    const hit = profiles.find(p => p.name.toLowerCase() === pre || p.provider.toLowerCase() === pre || (suf.length > 0 && has(p, suf)));
    if (hit) return { profile: hit, effectiveModel: explicitBuiltInTransportModel(t) ?? t }; } return undefined; }
export function buildAcpForkedSideQuestionPrompt(input: { readonly history: ReadonlyArray<{ readonly role: 'user' | 'assistant'; readonly content: string }>; readonly question: string; readonly plain?: boolean }): string {
  if (!input.history.length) return input.question;
  return `${input.history.map(e => `[${e.role === 'user' ? (input.plain ? 'Q' : 'Side Q') : (input.plain ? 'A' : 'Side A')}]\n${e.content}`).join('\n\n')}\n\n${input.question}`; }
export function buildAcpSideQuestionPrompt(input: { readonly workspaceDir: string; readonly transcript: readonly ChatMessage[];
  readonly history: ReadonlyArray<{ readonly role: 'user' | 'assistant'; readonly content: string }>; readonly question: string; readonly plain?: boolean;
  readonly inflight?: { readonly user: string; readonly steers: readonly string[]; readonly assistant: string; readonly todos: string; readonly tools: ReadonlyArray<{ readonly name: string; readonly context?: string; readonly ok?: boolean; readonly error?: string }> };
}): string { const sections: string[] = input.plain
    ? ['Answer this read-only side question directly and concisely in Markdown using the live context below or read-only file reads only. Shell commands and file edits are disabled.']
    : ['You are answering an ephemeral, read-only side question (`/btw`) alongside an active Xerxes session.', `Workspace: ${input.workspaceDir}`, 'Rules:', '- Answer concisely, accurately, and directly in Markdown.', '- Read-only only: never edit, write, or delete files, never run shell commands, and never alter the main session.'];
  const ctx: string[] = []; let used = 0; for (let i = input.transcript.length - 1; i >= 0; i--) { const m = input.transcript[i];
    if (!m || (m.role !== 'user' && m.role !== 'assistant')) continue; const raw = typeof m.content === 'string' ? m.content.trim() : ''; if (!raw) continue;
    const line = `[${m.role === 'user' ? 'User' : 'Assistant'}]\n${raw.length > 2400 ? `${raw.slice(0, 2400)}…` : raw}`; if (used + line.length > 16_000 && ctx.length) break;
    ctx.unshift(line); used += line.length; } if (ctx.length) sections.push('', input.plain ? 'Recent context:' : 'Recent main-session context:', ctx.join('\n\n'));
  if (input.inflight) { const live: string[] = []; if (input.inflight.user.trim()) live.push(`Active prompt: ${input.inflight.user.trim().slice(0, 800)}`);
    if (input.inflight.steers.length) live.push(`Live steers: ${input.inflight.steers.map(s => s.slice(0, 400)).join(' | ')}`);
    if (input.inflight.todos.trim()) live.push(`Current steps/todos:\n${input.inflight.todos.trim().slice(0, 1200)}`);
    if (input.inflight.tools.length) live.push(`Recent in-flight tools:\n${input.inflight.tools.map(t => `- ${t.name}${t.context ? ` (${t.context})` : ''} [${t.error ? `error: ${t.error}` : t.ok === true ? 'done' : t.ok === false ? 'failed' : 'running'}]`).join('\n')}`);
    if (input.inflight.assistant.trim()) live.push(`Partial reply so far:\n${input.inflight.assistant.trim().slice(-1600)}`);
    if (live.length) sections.push('', 'Live in-progress main turn:', live.join('\n')); } if (input.history.length) {
    sections.push('', input.plain ? 'Previous questions:' : 'Previous side-question exchange:', input.history.map(e => `[${e.role === 'user' ? (input.plain ? 'Q' : 'Side Q') : (input.plain ? 'A' : 'Side A')}]\n${e.content}`).join('\n\n'));
  } sections.push('', input.plain ? 'Question:' : 'Side question:', input.question); return sections.join('\n'); }
export function sideQuestionToolTarget(args: JsonObject, workspaceDir: string): string {
  const pathRaw = optionalString(args.file_path) ?? optionalString(args.path) ?? optionalString(args.directory_path) ?? '';
  const patRaw = optionalString(args.pattern) ?? optionalString(args.query) ?? ''; const fmt = (v: string): string => { if (!v) return '';
    const rel = relative(workspaceDir, isAbsolute(v) ? resolve(v) : resolve(workspaceDir, v));
    return rel && !rel.startsWith('..') && !isAbsolute(rel) ? (rel.length > 48 ? basename(rel) : rel) : basename(v) || v; };
  if (patRaw && pathRaw) return `${patRaw.slice(0, 36)} (${fmt(pathRaw)})`; if (patRaw) return patRaw.slice(0, 48); if (pathRaw) return fmt(pathRaw);
  for (const val of Object.values(args)) if (typeof val === 'string' && val.trim()) return val.trim().slice(0, 48); return ''; }
export function selectAcpPermissionOption(options: readonly AcpPermissionOption[], decision: 'approve' | 'approve_for_session' | 'reject'): AcpClientPermissionResponse {
  // A one-time choice must never become a permanent grant or an arbitrary first option.
  const once = (kind: 'allow_once' | 'reject_once', label: RegExp) =>
    options.find(o => o.kind === kind) ?? options.find(o => !o.kind && label.test(o.name.trim()));
  const chosen = decision === 'reject' ? once('reject_once', /^(deny|reject|cancel)( once)?$/i)
    : (decision === 'approve_for_session' ? options.find(o => o.kind === 'allow_always') : undefined)
      ?? once('allow_once', /^(allow|approve)( once)?$/i);
  return chosen ? { outcome: 'selected', optionId: chosen.optionId } : { outcome: 'cancelled' };
}
const normSlash = (s: string): string => s.trim().replace(/^\/+/, '').toLowerCase();
export function findAcpDiscoveredSkill(binding: AcpSessionBinding, token: string): AcpDiscoveredSkill | undefined {
  const wanted = normSlash(token);
  return wanted ? (binding.discovered_skills ?? []).find(s => normSlash(s.name) === wanted || (s.slash_command !== undefined && normSlash(s.slash_command) === wanted)) : undefined;
}
export function isAcpAdvertisedSlashToken(binding: AcpSessionBinding, token: string): boolean {
  const wanted = normSlash(token);
  return Boolean(wanted && wanted !== 'acp' && ((binding.available_commands ?? []).some(c => normSlash(c.name) === wanted) || findAcpDiscoveredSkill(binding, wanted) !== undefined));
}
export const formatAcpConfigValueDisplay = (value: string | boolean): string => typeof value === 'boolean' ? (value ? 'true' : 'false') : value || 'unset';
export function formatAcpCapabilitiesSummary(binding: AcpSessionBinding): string | undefined { const c = binding.capabilities; if (!c) return undefined;
  const p = [c.prompt.image ? 'images' : '', c.prompt.embedded_context ? 'embedded-context' : '', c.prompt.audio ? 'audio' : ''].filter(Boolean);
  const s = [c.session.load ? 'load' : '', c.session.resume ? 'resume' : '', c.session.fork ? 'fork' : '', c.session.list ? 'list' : '', c.session.close ? 'close' : '', c.session.additional_directories ? 'additional-dirs' : ''].filter(Boolean);
  const m = [c.mcp.http ? 'http' : '', c.mcp.sse ? 'sse' : ''].filter(Boolean);
  return [`prompt[${p.join(', ') || 'text'}]`, `session[${s.join(', ') || 'new'}]`, ...(m.length ? [`mcp[${m.join(', ')}]`] : []), ...(c.auth_methods.length ? [`auth[${c.auth_methods.length}]`] : [])].join(' · ');
}
export function formatAcpCatalogText(binding: AcpSessionBinding): string {
  const commands: readonly AcpExternalCommandOption[] = (binding.available_commands ?? []).filter(i => i.kind !== 'skill');
  const skills: readonly AcpDiscoveredSkill[] = binding.discovered_skills ?? [];
  const lines = [`${binding.name}${binding.agent_version ? ` v${binding.agent_version}` : ''} (${binding.provider} · ${binding.transport})`];
  const caps = formatAcpCapabilitiesSummary(binding); if (caps) lines.push(`Capabilities: ${caps}`);
  if (binding.config_options?.length) lines.push(`Config options (${binding.config_options.length}): ${binding.config_options.map(o => `${o.id}=${formatAcpConfigValueDisplay(o.current_value)}`).join(' · ')}`);
  lines.push('', `Commands (${commands.length}):`, ...(commands.length ? commands.map(c => `  /${c.name}${c.input_hint ? ` ${c.input_hint}` : ''}${c.source ? ` [${c.source}]` : ''}${c.description ? ` — ${c.description}` : ''}`) : ['  (none advertised)']));
  lines.push('', `Skills (${skills.length}):`, ...(skills.length ? skills.map(s => `  /${s.name}${s.source ? ` [${s.source}]` : ''}${s.description ? ` — ${s.description}` : ''}`) : ['  (none discovered)']));
  lines.push('', 'Host controls: `/acp status`, `/acp model <id>`, `/acp mode <id>`, `/acp thinking <level>`, `/acp config <id> <value>`, `/acp sessions`, `/acp fork`, `/acp auth <method_id>`, `/acp disconnect`.');
  return lines.join('\n'); }
export function formatAcpAgentsStatusText(agents: readonly AcpExternalAgentInfo[], active: AcpSessionBinding | null): string { const header = active?.connected
    ? `Active runtime: ${active.name}${active.agent_version ? ` v${active.agent_version}` : ''} (${active.provider} · ${active.transport})${active.current_model_name || active.current_model ? ` · model ${active.current_model_name ?? active.current_model}` : ''}${active.thought_level ? ` · thinking ${active.thought_levels?.find(i => i.id === active.thought_level)?.name ?? active.thought_level}` : ''}${active.current_mode_name || active.current_mode ? ` · mode ${active.current_mode_name ?? active.current_mode}` : ''}${active.external_session_id ? ` [session ${active.external_session_id}]` : ''}`
    : 'Active runtime: Xerxes (native)'; const disc: string[] = []; if (active?.connected && active.transport !== 'native') {
    disc.push(`Discovered: ${(active.available_commands ?? []).filter(i => i.kind !== 'skill').length} commands · ${active.discovered_skills?.length ?? 0} skills · ${active.config_options?.length ?? 0} config options`);
    const caps = formatAcpCapabilitiesSummary(active); if (caps) disc.push(`Capabilities: ${caps}`);
    if (active.config_options?.length) disc.push(`Config: ${active.config_options.map(o => `${o.id}=${formatAcpConfigValueDisplay(o.current_value)}`).join(', ')}`); }
  const rows = agents.map(a => `${(active?.connected ? active.agent_id === a.id : a.id === 'xerxes') ? '*' : ' '} ${a.id} (${a.name}) [${a.available ? 'ready' : 'missing'}] — ${a.binaryPath ? `${a.transport} · ${a.binaryPath}` : a.installHint || a.transport}`);
  return [header, ...disc, '', ...rows, '', 'Switch with `/acp use <claude-code|antigravity|xerxes>`, `/acp catalog`, `/acp model <id>`, `/acp mode <id>`, `/acp thinking <level>`, `/acp config <id> <value>`, `/acp sessions`, `/acp fork`, `/acp auth <method_id>`, or `/acp disconnect`.'].join('\n');
}
const nonNegNum = (v: unknown): number | undefined => typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : undefined;
const finiteInt = (v: unknown): number | undefined => typeof v === 'number' && Number.isFinite(v) ? Math.trunc(v) : undefined;
export const acpContextUsed = (s: DaemonSession): number | undefined => { const n = isRecord(s.extra.acp_context) ? nonNegNum(s.extra.acp_context.used) : undefined; return n === undefined ? undefined : Math.trunc(n); };
export const acpContextSize = (s: DaemonSession): number | undefined => { const v = isRecord(s.extra.acp_context) ? s.extra.acp_context.size : undefined; return typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.trunc(v) : undefined; };
export function acpSessionCost(s: DaemonSession): { readonly amount: number; readonly currency: string } | undefined {
  const r = isRecord(s.extra.acp_cost) ? s.extra.acp_cost : undefined, amount = r ? nonNegNum(r.amount) : undefined;
  return amount !== undefined ? { amount, currency: optionalString(r?.currency) ?? 'USD' } : undefined;
}
export function applyAcpUsageToSession(session: DaemonSession, event: Extract<AcpBridgeStreamEvent, { readonly type: 'usage' }>, binding: AcpSessionBinding | null): JsonRpcPayload {
  if (binding) lazyAcpUsage().recordAgentUsage(session.extra, binding, event);
  session.totalInputTokens += nonNegNum(event.inputTokens) ?? 0;
  session.totalOutputTokens += nonNegNum(event.outputTokens) ?? 0;
  const prev = isRecord(session.extra.acp_context) ? session.extra.acp_context : {};
  const usedIn = nonNegNum(event.contextUsed), nextUsed = usedIn !== undefined ? Math.trunc(usedIn) : finiteInt(prev.used);
  const nextSize = typeof event.contextSize === 'number' && Number.isFinite(event.contextSize) && event.contextSize > 0 ? Math.trunc(event.contextSize) : finiteInt(prev.size);
  if (nextUsed !== undefined || nextSize !== undefined) session.extra.acp_context = { ...(nextUsed !== undefined ? { used: nextUsed } : {}), ...(nextSize !== undefined ? { size: nextSize } : {}) };
  const costAmt = event.cost ? nonNegNum(event.cost.amount) : undefined, costUsd = nonNegNum(event.costUsd);
  const nextCost = costAmt !== undefined ? (session.extra.acp_cost = { amount: costAmt, currency: event.cost!.currency || 'USD' })
    : costUsd !== undefined ? (session.extra.acp_cost = { amount: costUsd, currency: 'USD' }) : acpSessionCost(session);
  let cacheReadTokens: number | undefined, cacheWriteTokens: number | undefined, cacheHitRate: number | undefined;
  if (event.cachedReadTokens !== undefined || event.cachedWriteTokens !== undefined) {
    const stored = isRecord(session.extra.runtime_telemetry) ? session.extra.runtime_telemetry : {};
    const nextInput = nonNegMetric(stored, 'inputTokens') + Math.max(0, event.inputTokens ?? 0);
    const nextRead = nonNegMetric(stored, 'cacheReadTokens') + Math.max(0, event.cachedReadTokens ?? 0);
    const nextWrite = nonNegMetric(stored, 'cacheWriteTokens') + Math.max(0, event.cachedWriteTokens ?? 0);
    const denom = nextInput + nextRead + nextWrite, rate = denom > 0 ? nextRead / denom : nonNegMetric(stored, 'cacheHitRate');
    session.extra.runtime_telemetry = { ...stored, cacheTelemetryKnown: true, inputTokens: nextInput, cacheReadTokens: nextRead, cacheWriteTokens: nextWrite, cacheHitRate: rate };
    cacheReadTokens = nextRead; cacheWriteTokens = nextWrite; cacheHitRate = rate;
  }
  return {
    ...(nextUsed !== undefined ? { context_tokens: nextUsed } : {}), ...(nextSize !== undefined ? { max_context: nextSize, context_limit: nextSize } : {}),
    ...(nextCost !== undefined ? { cost: nextCost, ...(nextCost.currency.toUpperCase() === 'USD' ? { cost_usd: nextCost.amount } : {}) } : {}),
    input_tokens: session.totalInputTokens, output_tokens: session.totalOutputTokens, total_input_tokens: session.totalInputTokens, total_output_tokens: session.totalOutputTokens,
    ...(cacheReadTokens !== undefined ? { cache_read_tokens: cacheReadTokens } : {}), ...(cacheWriteTokens !== undefined ? { cache_creation_tokens: cacheWriteTokens } : {}), ...(cacheHitRate !== undefined ? { cache_hit_rate: cacheHitRate } : {}),
  };
}
const MIME_BY_EXT: Readonly<Record<string, string>> = { '.ts': 'text/typescript', '.tsx': 'text/typescript', '.js': 'text/javascript', '.jsx': 'text/javascript', '.mjs': 'text/javascript', '.cjs': 'text/javascript', '.json': 'application/json', '.md': 'text/markdown', '.markdown': 'text/markdown', '.css': 'text/css', '.html': 'text/html', '.htm': 'text/html', '.yaml': 'text/yaml', '.yml': 'text/yaml', '.py': 'text/x-python' };
export function guessTextMimeType(filePath: string): string { const l = filePath.toLowerCase(), dot = l.lastIndexOf('.'); return dot >= 0 ? MIME_BY_EXT[l.slice(dot)] ?? 'text/plain' : 'text/plain'; }
export const resourcesFromProcessedMentions = (p: { readonly resources?: readonly { readonly path: string; readonly text: string }[] }): readonly AcpPromptResourceInput[] =>
  (p.resources ?? []).filter(i => Boolean(i.path)).map(i => ({ path: i.path, uri: pathToFileURL(i.path).href, mimeType: guessTextMimeType(i.path), text: i.text }));
export function parseToolInputsObject(rawInput: unknown, argumentsText: string): JsonObject { if (isRecord(rawInput)) return rawInput as JsonObject;
  if (argumentsText.trim()) { try { const p: unknown = JSON.parse(argumentsText); if (isRecord(p)) return p as JsonObject; } catch { /* raw */ } return { raw: argumentsText }; }
  return {}; }
export function normalizeAcpPlanStatus(status: string | undefined): 'completed' | 'in_progress' | 'pending' { const l = status?.trim().toLowerCase() ?? '';
  if (l === 'completed' || l === 'done' || l === 'finished' || l === 'skipped') return 'completed';
  return l === 'in_progress' || l === 'in-progress' || l === 'running' || l === 'active' ? 'in_progress' : 'pending'; }
export const formatAcpPlanTodoItems = (entries: readonly { readonly content: string; readonly priority?: string; readonly status?: string }[]) =>
  entries.map((e, i) => ({ id: `plan-${i + 1}`, content: e.content, status: normalizeAcpPlanStatus(e.status), ...(e.priority ? { priority: e.priority } : {}) }));
export const formatAcpPlanTodoText = (items: readonly { readonly content: string; readonly status: 'completed' | 'in_progress' | 'pending' }[]): string =>
  items.map((i, idx) => `${idx + 1}. [${i.status === 'completed' ? 'x' : i.status === 'in_progress' ? '~' : ' '}] ${i.content}`).join('\n');
export function formatCompactUnifiedDiff(path: string, oldText: string | undefined, newText: string | undefined): string {
  if (oldText === undefined && newText === undefined) return ''; const before = (oldText ?? '').split('\n'), after = (newText ?? '').split('\n');
  const lines = [`--- a/${path || 'file'}`, `+++ b/${path || 'file'}`, `@@ -1,${before.length} +1,${after.length} @@`]; let emitted = 0;
  if (oldText !== undefined && (oldText.length > 0 || before.length > 1)) for (const l of before) { if (emitted >= 120) break; lines.push(`-${l}`); emitted++; }
  if (newText !== undefined && (newText.length > 0 || after.length > 1)) for (const l of after) { if (emitted >= 120) break; lines.push(`+${l}`); emitted++; }
  return lines.join('\n'); }
export function compactWireMemberActivity(activity: SwarmMemberActivitySnapshot): SwarmMemberActivitySnapshot {
  const recent = activity.recent_tools.slice(-WIRE_MEMBER_ACTIVITY_MAX_RECENT_TOOLS).map(i => ({
    id: i.id, name: i.name, ...(i.summary === undefined ? {} : { summary: i.summary }), status: i.status, started_at: i.started_at,
    ...(i.finished_at === undefined ? {} : { finished_at: i.finished_at }),
    ...(i.result_preview === undefined ? {} : { result_preview: i.result_preview.length > WIRE_MEMBER_ACTIVITY_MAX_PREVIEW_CHARS ? `${i.result_preview.slice(0, WIRE_MEMBER_ACTIVITY_MAX_PREVIEW_CHARS - 1)}…` : i.result_preview }),
  }));
  const live = activity.live_text_preview && activity.live_text_preview.length > WIRE_MEMBER_ACTIVITY_MAX_LIVE_CHARS ? activity.live_text_preview.slice(-WIRE_MEMBER_ACTIVITY_MAX_LIVE_CHARS) : activity.live_text_preview;
  return { phase: activity.phase, ...(activity.summary === undefined ? {} : { summary: activity.summary }), active_tools: activity.active_tools, recent_tools: recent, ...(live ? { live_text_preview: live } : {}), ...(activity.updated_at === undefined ? {} : { updated_at: activity.updated_at }) };
}
export const isAntigravityBinding = (b: AcpSessionBinding | null | undefined): boolean => Boolean(b && (b.provider === 'antigravity' || b.agent_id === 'antigravity'));
export const isAgySwarmTriggerTool = (n: string): boolean => { const l = n.trim().toLowerCase(); return l === 'swarm' || l === 'post_message' || l === 'read_board' || l === 'swarm_wait'; };
export function modelDisplayMapOfBinding(binding: AcpSessionBinding): Map<string, string> { const map = new Map<string, string>();
  for (const m of binding.models ?? []) if (m.id && m.name) map.set(m.id, m.name); return map; }
export const agyArtifactSummaryWire = (s: ArtifactSummary): JsonRpcPayload => ({ id: s.id, title: s.title, kind: s.kind, ...(s.language === undefined ? {} : { language: s.language }), size: s.size, created_at: s.created_at, updated_at: s.updated_at, pinned: s.pinned, version: s.version });
export const agyArtifactWire = (a: Artifact): JsonRpcPayload => ({ ...agyArtifactSummaryWire(lazyArtifacts().summaryOf(a)), content: a.content });
export function mergeSubagentSnapshotRows(nativeRows: readonly JsonRpcPayload[], agyRows: readonly JsonRpcPayload[]): JsonRpcPayload[] {
  const seen = new Set<string>(), merged: JsonRpcPayload[] = [];
  for (const row of [...nativeRows, ...agyRows]) { const id = optionalString(row.id); if (id && !seen.has(id)) { seen.add(id); merged.push(row); } } return merged; }
export function permissionDecisionName(response: string): string { const v = response.trim().toLowerCase(); if (v === 'always') return 'approve_always';
  if (v === 'approve_for_session') return 'approve_for_session'; return v === 'approve' || v === 'allow' ? 'approve' : 'reject'; }
export const slashCompletionPrefix = (text: string): string => (text.trim().replace(/^\/+/, '').split('@', 1)[0] ?? '').toLowerCase();
export const sessionHasHistory = (session: DaemonSession): boolean => session.messages.length > 0 || lazyDaemonTranscript().transcriptHasHistory(session);
export const reportedModelCost: typeof import('../bridge/profiles.js').reportedModelCost = (...args) => lazyProfiles().reportedModelCost(...args);
export const reportedModelReasoning: typeof import('../bridge/profiles.js').reportedModelReasoning = (...args) => lazyProfiles().reportedModelReasoning(...args);
