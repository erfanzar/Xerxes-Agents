// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from "node:fs";
import type { AcpClientPermissionRequest, AcpClientPermissionResponse, AcpElicitationRequest, AcpElicitationResponse } from "../acp/client.js";
import {
  buildElicitationResponseFromAnswers, elicitationToQuestionItems, formatElicitationAnswersSummary, isAcpTurboMode,
  type AcpBridgeStreamEvent, type AcpSessionBinding,
} from "../acp/externalAgents.js";
import type { JsonRpcPayload } from "../protocol/jsonRpc.js";
import type { VerifiedHubContext } from "../security/hubIdentityVerifier.js";
import type { JsonObject } from "../types/toolCalls.js";
import { isAcpQuestion, isAcpPlanReview, type AcpConnectMcpServerInput, type AcpPromptResourceInput } from "./acpBridgeHost.js";
import { artifactsRpc, type ArtifactsRpcMethod } from "./artifactsRpc.js";
import { processAtMentions } from "./atMentions.js";
import { collabState, hasQueuedSteers, lookupSubmission, recordSubmission, submissionDigest } from "./collaboration.js";
import type { ExternalImportableSession } from "./externalSessionImporter.js";
import { imageUrlContentParts, type TurnImage } from "./images.js";
import { resolveProjectDirectory } from "./paths.js";
import { isFolder, PROJECT_MISSING_CODE, projectMissingMessage } from "./projectMove.js";
import { inflightToolContext, type DaemonEvent, type DaemonSession, type SubmitTurnOptions } from "./runtime.js";
import {
  ANTIGRAVITY_COMPOSED_TURN_REFUSAL, ANTIGRAVITY_REMOTE_REFUSAL, AcpTurnTranscriptRecorder, LOCAL_PROVIDER_BINDING,
  agyArtifactSummaryWire, agyArtifactWire, applyAcpUsageToSession, errorMessage, formatAcpAgentsStatusText,
  formatAcpCatalogText, formatAcpConfigValueDisplay, formatAcpPlanTodoItems, formatAcpPlanTodoText,
  formatCompactUnifiedDiff, isAgySwarmTriggerTool, isAntigravityBinding, isRecord, optionalString,
  packInlineEventImages, parseToolInputsObject, resourcesFromProcessedMentions, selectAcpPermissionOption,
  slashCompletionPrefix, summarizeAcpContentBlocksForText,
} from "./serverHelpers.js";
import type { DaemonServerHost } from "./serverHost.js";
import type { DaemonTransportConnection } from "./transport.js";

type PendingQuestion = DaemonServerHost["pendingAcpQuestions"] extends Map<string, infer V> ? V : never;
type QuestionAnswers = Readonly<Record<string, string | readonly string[]>>;
type QuestionOutcome = { readonly kind: "answered"; readonly answers: QuestionAnswers } | { readonly kind: "completed" } | { readonly kind: "aborted" };
type OptionItem = { readonly id: string; readonly name?: string | undefined; readonly description?: string | undefined };
type AwaitQuestionOpts = {
  readonly sessionId: string; readonly toolCallId: string; readonly title: string; readonly specs: PendingQuestion["specs"];
  readonly signal: AbortSignal | undefined; readonly activeQuestionIds: Set<string> | undefined; readonly send: (event: DaemonEvent) => void;
  readonly wirePayload: JsonRpcPayload; readonly entryMode?: "url" | "form"; readonly elicitationId?: string; readonly allowAgentComplete?: boolean;
};

const HOST_COMMANDS: ReadonlyArray<{ readonly name: string; readonly meta: string; readonly always?: boolean }> = [
  { name: "acp", meta: "Manage external ACP runtime (status, catalog, model, mode, thinking, config, disconnect)", always: true },
  { name: "new", meta: "Start a fresh conversation (Xerxes host)" },
  { name: "clear", meta: "Clear the visible scrollback (Xerxes host)" },
  { name: "export", meta: "Export conversation transcript (Xerxes host)" },
];

const fail = (error: string, code?: string): JsonRpcPayload => ({ ok: false, ...(code ? { code } : {}), error });
const optTrim = (value: unknown): string | undefined => optionalString(value)?.trim() || undefined;
const nonEmpty = <T>(arr: readonly T[] | undefined): readonly T[] | undefined => (arr?.length ? arr : undefined);
const nonEmptyStrings = (value: unknown): string[] | undefined =>
  Array.isArray(value) ? value.filter((i): i is string => typeof i === "string" && i.trim().length > 0).map(i => i.trim()) : undefined;
const normalizeDiffs = <T>(diff: T | undefined, diffs: readonly T[] | undefined): readonly T[] => (diffs?.length ? diffs : diff ? [diff] : []);

function compact(obj: Record<string, unknown>): JsonRpcPayload {
  const out: JsonRpcPayload = {};
  for (const [k, v] of Object.entries(obj)) if (v !== undefined) out[k] = v;
  return out;
}

function imageWire(images?: readonly TurnImage[]): JsonRpcPayload {
  if (!images?.length) return {};
  const packed = packInlineEventImages(imageUrlContentParts(images).map(part => part.image_url.url));
  return packed ? { image_count: images.length, images: packed } : { image_count: images.length };
}

function toolMetaWire(
  ev: { readonly title?: string | undefined; readonly kind?: string | undefined; readonly contentBlocks?: readonly unknown[] | undefined; readonly locations?: readonly unknown[] | undefined },
  diff: unknown, diffs: readonly unknown[] | undefined,
): JsonRpcPayload {
  return compact({ title: ev.title || undefined, kind: ev.kind || undefined, diff: diff || undefined, diffs: nonEmpty(diffs), content_blocks: nonEmpty(ev.contentBlocks), locations: nonEmpty(ev.locations) });
}

function clearAcpSessionFields(session: DaemonSession, onlyUsageIfBound: boolean): void {
  const hadBinding = Object.hasOwn(session.metadata, "acp_binding");
  delete session.metadata.acp_binding;
  if (!onlyUsageIfBound || hadBinding) delete session.extra.acp_usage;
  delete session.extra.acp_context; delete session.extra.acp_cost;
}

function resetInflightState(session: DaemonSession): void {
  session.activeTurnId = ""; session.status = "idle";
  delete session.inflightUser; delete session.inflightSteers; delete session.inflightAssistant;
  delete session.inflightThinking; delete session.inflightTools; delete session.inflightStartedAt; delete session.inflightTodoResult;
}

const pushPlanTodoExecution = (session: DaemonSession, turnId: string, result: string): void => {
  session.toolExecutions.push({ toolCallId: `acp-plan-${turnId}`, name: "TodoWriteTool", inputs: {}, result, permitted: true, durationMs: 0 });
};

function buildCatalogPayload(binding: AcpSessionBinding | null | undefined): JsonRpcPayload {
  if (!binding?.connected || binding.transport === "native") return { ok: true, connected: false, commands: [], skills: [], config_options: [] };
  return compact({
    ok: true, connected: true, binding,
    commands: (binding.available_commands ?? []).filter(item => item.kind !== "skill"),
    skills: [...(binding.discovered_skills ?? [])], capabilities: binding.capabilities, config_options: binding.config_options ?? [],
  });
}

async function applyUpdatedBinding(
  host: DaemonServerHost, target: { readonly id: string; readonly cwd: string; readonly session?: DaemonSession | undefined },
  binding: AcpSessionBinding, turboConn?: DaemonTransportConnection,
): Promise<JsonRpcPayload> {
  if (target.session) { target.session.metadata.acp_binding = binding; await host.runtime.flushSessions(); }
  host.emitAcpStatus(target.id, binding, target.cwd);
  if (turboConn && isAcpTurboMode(binding)) autoApprovePendingAcpRequests(host, target.id, turboConn);
  return { ok: true, binding: binding as unknown as JsonRpcPayload };
}

async function restoreBindingPreferences(
  host: DaemonServerHost, sessionId: string, initial: AcpSessionBinding,
  modelId: string | undefined, thoughtLevel: string | undefined, thoughtConfigId: string | undefined, requireAdvertised: boolean,
): Promise<AcpSessionBinding> {
  let binding = initial;
  const models = binding.models ?? [];
  if (modelId && binding.current_model !== modelId && (!requireAdvertised || !models.length || models.some(m => m.id === modelId))) {
    const res = await host.acpBridgeHost.setModel(sessionId, modelId);
    if (res.ok) binding = res.binding;
  }
  const efforts = binding.thought_levels ?? [];
  if (thoughtLevel && binding.thought_level !== thoughtLevel && (!requireAdvertised || !efforts.length || efforts.some(o => o.id === thoughtLevel))) {
    const res = await host.acpBridgeHost.setConfigOption(sessionId, thoughtConfigId || binding.thought_level_config_id || "thought_level", thoughtLevel);
    if (res.ok) binding = res.binding;
  }
  return binding;
}

function parseConfigOptionValue(raw: unknown, explicitType: string | undefined): string | boolean | undefined {
  if (typeof raw === "boolean") return raw;
  if (explicitType === "boolean" && typeof raw === "string") {
    const lower = raw.trim().toLowerCase();
    return lower === "true" ? true : lower === "false" ? false : undefined;
  }
  return typeof raw === "number" && Number.isFinite(raw) ? String(raw) : typeof raw === "string" ? (raw.trim() || undefined) : undefined;
}

async function awaitPendingAcpQuestion(host: DaemonServerHost, p: AwaitQuestionOpts): Promise<QuestionOutcome> {
  const requestId = crypto.randomUUID().replaceAll("-", "");
  p.activeQuestionIds?.add(requestId);
  try {
    return await new Promise<QuestionOutcome>(resolveWait => {
      const abort = () => {
        const pending = host.pendingAcpQuestions.get(requestId);
        if (!pending) return;
        host.pendingAcpQuestions.delete(requestId); p.activeQuestionIds?.delete(requestId);
        pending.signal?.removeEventListener("abort", pending.abort);
        host.questionOwners.delete(requestId); host.pendingInteractionFrames.delete(requestId);
        pending.resolve(null);
      };
      host.pendingAcpQuestions.set(requestId, {
        abort, sessionId: p.sessionId, signal: p.signal, specs: p.specs, title: p.title, toolCallId: p.toolCallId,
        ...(p.allowAgentComplete ? { completeByAgent: () => { p.activeQuestionIds?.delete(requestId); resolveWait({ kind: "completed" }); } } : {}),
        ...(p.elicitationId ? { elicitationId: p.elicitationId } : {}), ...(p.entryMode ? { mode: p.entryMode } : {}),
        resolve: answers => { p.activeQuestionIds?.delete(requestId); resolveWait(answers === null ? { kind: "aborted" } : { kind: "answered", answers }); },
      });
      p.signal?.addEventListener("abort", abort, { once: true });
      if (p.signal?.aborted) { abort(); return; }
      p.send({ type: "question_request", payload: { id: requestId, session_id: p.sessionId, tool_call_id: p.toolCallId, ...p.wirePayload } });
    });
  } finally {
    p.activeQuestionIds?.delete(requestId);
  }
}

const formatOptionList = (header: string, section: string, items: readonly OptionItem[] | undefined, currentId: string | undefined, hint: string): string => [
  header,
  ...(items?.length ? ["", section, ...items.map(i => `${i.id === currentId ? "*" : " "} ${i.name && i.name !== i.id ? `${i.id} (${i.name})` : i.id}${i.description ? ` — ${i.description}` : ""}`)] : []),
  "", hint,
].join("\n");

const refreshAgySwarmIfTriggered = (host: DaemonServerHost, session: DaemonSession, toolName: string): void => {
  if (isAgySwarmTriggerTool(toolName)) { host.ensureAgySwarmWatch(session); host.agyBrainBridge.refreshSession(session.id); }
};

export async function completeAcpSlashAndSkills(
  host: DaemonServerHost, stripped: string, binding: AcpSessionBinding, cwd?: string,
): Promise<JsonRpcPayload[]> {
  void host; void cwd;
  const wanted = slashCompletionPrefix(stripped);
  const acpNames = new Set<string>(), seen = new Set<string>();
  type Ranked = { readonly payload: JsonRpcPayload; readonly labelLower: string; readonly metaLower: string; readonly tier: number };
  const entries: Ranked[] = [];
  const add = (rawName: string, tier: number, meta: string, extra: Record<string, unknown>, isAcp = true): void => {
    const name = rawName.trim().replace(/^\/+/, ""), lower = name.toLowerCase();
    if (!name || seen.has(lower)) return;
    seen.add(lower);
    if (isAcp) acpNames.add(lower);
    entries.push({ labelLower: lower, metaLower: meta.toLowerCase(), tier, payload: compact({ value: `/${name}`, label: name, meta, ...extra }) });
  };
  for (const cmd of binding.available_commands ?? []) {
    if (cmd.kind !== "skill") add(cmd.name, 0, cmd.description || `${binding.name} command`, { category: "acp", kind: "command", source: cmd.source ?? binding.name, input_hint: cmd.input_hint || undefined });
  }
  for (const skill of binding.discovered_skills ?? []) {
    add(skill.name, 1, skill.description || `${skill.source ?? binding.name} skill`, { ...(skill.slash_command ? { value: skill.slash_command } : {}), kind: "skill", source: skill.source ?? binding.name, path: skill.path || undefined });
  }
  for (const cmd of binding.available_commands ?? []) {
    if (cmd.kind === "skill") add(cmd.name, 1, cmd.description || `${cmd.source ?? binding.name} skill`, { kind: "skill", source: cmd.source ?? binding.name, input_hint: cmd.input_hint || undefined });
  }
  for (const h of HOST_COMMANDS) {
    if (h.always || !acpNames.has(h.name)) add(h.name, 2, h.meta, { category: "host", kind: "command", source: "Xerxes host" }, false);
  }
  const buckets: [Ranked[], Ranked[], Ranked[]] = [[], [], []];
  for (const e of entries) {
    if (!wanted || e.labelLower.startsWith(wanted)) buckets[0].push(e);
    else if (e.labelLower.includes(wanted)) buckets[1].push(e);
    else if (e.metaLower.includes(wanted)) buckets[2].push(e);
  }
  const byRank = (a: Ranked, b: Ranked): number => a.tier - b.tier || a.labelLower.localeCompare(b.labelLower);
  return buckets.flatMap(b => b.sort(byRank)).map(e => e.payload);
}

export async function steerExternalAcpSession(
  host: DaemonServerHost,
  input: {
    readonly connection: DaemonTransportConnection; readonly key: string; readonly session: DaemonSession;
    readonly content: string; readonly images: readonly TurnImage[]; readonly clientSteerId: string | undefined;
    readonly submissionId: string | undefined; readonly params: JsonRpcPayload; readonly hub: VerifiedHubContext | undefined;
  },
): Promise<JsonRpcPayload> {
  const { connection, key, session, content, images, clientSteerId, submissionId, params, hub } = input;
  if (host.localSuperagentConnections.has(connection) && host.isAntigravitySession(session)) return fail(ANTIGRAVITY_COMPOSED_TURN_REFUSAL, "antigravity-local-only");
  if (hub && !host.isHubOwnerHuman(hub) && host.isAntigravitySession(session)) return fail(ANTIGRAVITY_REMOTE_REFUSAL, "antigravity-local-only");
  if (!content.trim() && !images.length) return fail("No session or steering text to apply");
  if (session.cancelRequested) return fail("Turn was cancelled");

  const principalId = hub?.principal_id ?? "local";
  const digest = submissionDigest(content, "", "steer", images);
  if (submissionId) {
    const found = lookupSubmission(collabState(session.metadata), principalId, submissionId, digest);
    if (found.kind === "duplicate") return { ...found.outcome, duplicate: true };
    if (found.kind === "conflict") return fail("submission-conflict", "submission-conflict");
  }

  const hasBridge = host.acpBridgeHost.hasActiveBridge(session.id);
  const isBusy = host.acpBridgeHost.hasActiveTurn(session.id) || host.sessionBusy(key, session);
  const steerAccepts = (conn: DaemonTransportConnection): boolean => conn === connection || host.runtime.sessionStatus(conn.activeSessionKey)?.id === session.id;
  const imgFields = imageWire(images);
  const sendObservers = (type: string, payload: JsonRpcPayload): void => host.broadcastEvent(type, payload, steerAccepts, [connection, ...host.sessionObservers], session.cwd);
  const sendSteerInput = (): void => host.emit(connection, "steer_input", compact({ session_id: session.id, content, ...imgFields, client_steer_id: clientSteerId || undefined }));
  const maybeContinue = (): void => {
    if (!host.sessionBusy(key, session) && !host.acpBridgeHost.hasActiveTurn(session.id) && !host.acpOutOfTurnWakeups.has(session.id) && !session.cancelRequested) {
      host.scheduleSteerContinuation(key, ev => sendObservers(ev.type, ev.payload), connection);
    }
  };

  if (hasBridge && isBusy) {
    const allowLive = params.queue !== true && host.acpBridgeHost.hasActiveTurn(session.id) && !host.hasPendingAcpInteraction(session.id)
      && (params.live === true || params.mode === "live" || host.acpBridgeHost.supportsLiveSteer(session.id));
    if (allowLive) {
      let recorded = false;
      const recordAccepted = (): void => {
        if (recorded) return;
        recorded = true;
        const steerDisplay = content.trim();
        if (steerDisplay || images.length) {
          session.inflightSteers = [...(session.inflightSteers ?? []), { text: steerDisplay, ...(images.length ? { images } : {}) }];
          const rec = host.activeAcpTurnRecorders.get(session.id);
          if (rec) rec.addUser(images.length ? [{ type: "text" as const, text: steerDisplay }, ...imageUrlContentParts(images)] : steerDisplay, images.length ? steerDisplay : undefined);
        }
        sendSteerInput();
        sendObservers("steer_applied", { session_id: session.id, contents: [content], count: 1, ...imgFields });
      };
      const liveOutcome = await host.acpBridgeHost.steerPrompt({
        sessionId: session.id, text: content, ...(images.length ? { images } : {}),
        onAccepted: recordAccepted,
        onFallbackQueue: async () => {
          if (session.cancelRequested) return;
          const queued = await host.queueDurableSteer({ session, text: content, images, hub, submissionId: undefined, digest });
          if (queued.ok !== true) return;
          sendObservers("notification", { session_id: session.id, level: "info", message: "Live steer could not interrupt the active step — queued to run next." });
          maybeContinue();
        },
      });
      if (liveOutcome.ok) {
        recordAccepted();
        const outcome = compact({ ok: true, disposition: "live_steer", submission_id: submissionId || undefined, turn_id: session.activeTurnId || undefined });
        if (submissionId) recordSubmission(collabState(session.metadata), principalId, submissionId, digest, outcome);
        return outcome;
      }
      if (session.cancelRequested) return fail("Turn was cancelled");
    }
    const outcome = await host.queueDurableSteer({ session, text: content, images, hub, submissionId, digest });
    if (outcome.ok === true) { sendSteerInput(); maybeContinue(); }
    return outcome;
  }

  if (!hasBridge) {
    const saved = host.savedExternalAcpBinding(session), name = saved?.name || saved?.agent_id || "External ACP";
    return fail(`${name} is disconnected for this session — reconnect ${name} before sending.`);
  }
  if (hub?.principal_kind === "user" && hub.scopes.includes("session.submit")) {
    const trimmed = content.trim();
    if (!trimmed) return fail("text is required");
    connection.activeSessionKey = key;
    return host.collaborativeSubmit({ connection, key, text: trimmed, displayText: trimmed, images, submissionId, submissionDigestOverride: digest, ifBusy: "steer", hub });
  }
  return fail("Session is not active for steering");
}

export async function handleAcpRpc(
  host: DaemonServerHost, connection: DaemonTransportConnection, method: string, params: JsonRpcPayload, allowHubReconnect = false,
): Promise<JsonRpcPayload> {
  if (method === "acp.importable_sessions") return handleAcpImportableSessions(host, connection, params);
  if (method === "acp.import_session") return handleAcpImportSession(host, connection, params);

  const target = await host.resolveSwarmTarget(connection, params, method === "acp.connect");
  const finishBinding = (
    res: { readonly ok: true; readonly binding: AcpSessionBinding } | { readonly ok: false; readonly error: string },
    turbo = false,
  ): Promise<JsonRpcPayload> | JsonRpcPayload => (res.ok ? applyUpdatedBinding(host, target!, res.binding, turbo ? connection : undefined) : fail(res.error));

  switch (method) {
    case "acp.reconnect": {
      if (!target?.session) return fail("no active session");
      const live = host.acpBridgeHost.getBinding(target.id), candidate = live ?? host.savedExternalAcpBinding(target.session);
      if (!candidate || candidate.agent_id === "xerxes" || candidate.transport === "native") return fail("This session is not linked to an external runtime.");
      const hub = host.hubContexts.getStore();
      if (hub && !host.isHubOwnerHuman(hub) && isAntigravityBinding(candidate)) return fail(ANTIGRAVITY_REMOTE_REFUSAL, "antigravity-local-only");
      if (live?.connected) return { ok: true, connected: true, agent_id: live.agent_id, name: live.name || live.agent_id, binding: live as unknown as JsonRpcPayload };
      const reconnected = await handleAcpRpc(host, connection, "acp.connect", { session_id: target.id, agent_id: candidate.agent_id }, true);
      return reconnected.ok !== true ? reconnected : { ...reconnected, connected: true, agent_id: candidate.agent_id, name: candidate.name || candidate.agent_id };
    }
    case "acp.agents": {
      if (target) host.refreshAcpRuntimeFeaturesForSession(target.session ?? target.id);
      const { agents, active } = host.acpBridgeHost.listAgents(target?.id);
      // Session-based providers only advertise their catalog on connect. Reuse
      // the most recent local workspace's options without starting a process.
      const hints = new Map<string, { id: string; name: string }[]>();
      if (params.include_models === true && target?.session && !host.hubContexts.getStore()) {
        for (const session of host.runtime.listSessions()) {
          if (session.cwd !== target.session.cwd) continue;
          const b = host.acpBridgeHost.getBinding(session.id) ?? host.savedExternalAcpBinding(session);
          if (!b || b.transport !== "acp" || b.cwd !== session.cwd || hints.has(b.agent_id) || !Array.isArray(b.models)) continue;
          const agent = agents.find(a => a.id === b.agent_id && a.available && a.transport === b.transport && a.usageSource === b.agent_id);
          if (!agent || b.provider !== agent.provider || !agent.command || b.command !== [agent.command, ...(agent.args ?? [])].join(" ")) continue;
          const models = b.models.flatMap(m => typeof m?.id === "string" && m.id ? [{ id: m.id, name: typeof m.name === "string" ? m.name : m.id }] : []);
          if (models.length) hints.set(b.agent_id, models);
        }
      }
      const listed = agents.map(a => hints.has(a.id) ? { ...a, models: hints.get(a.id) } : a);
      return { ok: true, agents: listed as unknown as JsonRpcPayload[], active: active as unknown as JsonRpcPayload | null };
    }
    case "acp.catalog":
      return buildCatalogPayload(target ? host.refreshAcpRuntimeFeaturesForSession(target.session ?? target.id) : null);
    case "acp.disconnect": {
      if (!target) return { ok: true, disconnected: false, binding: null };
      await settleAcpOutOfTurnWakeup(host, target.id, "end_turn");
      host.agyBrainBridge.unwatchSession(target.id); host.acpBackgroundTasks.delete(target.id);
      const disconnected = await host.acpBridgeHost.disconnect(target.id);
      if (target.session) { clearAcpSessionFields(target.session, true); await host.runtime.flushSessions(); }
      host.emitAcpStatus(target.id, null, target.cwd);
      if (target.session) host.emitStatus(connection, target.session, { scoped: true });
      return { ok: true, disconnected, binding: null };
    }
    case "acp.cancel": {
      if (!target) return { ok: true, cancelled: false };
      if (target.session) host.cancelQueuedSteers(target.session.sessionKey, "turn-cancelled");
      const cancelled = await host.acpBridgeHost.cancel(target.id);
      if (target.session) host.cancelTrackedTurn(target.session.sessionKey);
      return { ok: true, cancelled };
    }
    case "acp.set_model": {
      if (!target) return fail("no active session");
      const modelId = optTrim(params.model_id) ?? optTrim(params.model) ?? "";
      return modelId ? finishBinding(await host.acpBridgeHost.setModel(target.id, modelId)) : fail("model_id is required");
    }
    case "acp.set_mode": {
      if (!target) return fail("no active session");
      const modeId = optTrim(params.mode_id) ?? optTrim(params.mode) ?? "";
      return modeId ? finishBinding(await host.acpBridgeHost.setMode(target.id, modeId), true) : fail("mode_id is required");
    }
    case "acp.set_config_option": {
      if (!target) return fail("no active session");
      const configId = optTrim(params.config_id) ?? optTrim(params.id) ?? "", explicitType = optTrim(params.type);
      const value = parseConfigOptionValue(params.value, explicitType);
      if (!configId) return fail("config_id is required");
      return value === undefined ? fail("value is required") : finishBinding(await host.acpBridgeHost.setConfigOption(target.id, configId, value, explicitType), true);
    }
    case "acp.authenticate": {
      const methodId = optTrim(params.method_id) ?? optTrim(params.id) ?? "";
      if (!methodId) return fail("method_id is required");
      const agentId = optTrim(params.agent_id), cwd = optTrim(params.cwd) || target?.cwd;
      const res = await host.acpBridgeHost.authenticate({ sessionId: target?.id ?? optTrim(params.session_id) ?? "", methodId, ...(agentId ? { agentId } : {}), ...(cwd ? { cwd: resolveProjectDirectory(cwd) } : {}) });
      if (!res.ok) return fail(res.error);
      return res.mode === "terminal" ? { ok: true, mode: "terminal", command: res.command, args: [...res.args], env: { ...res.env }, label: res.label } : { ok: true, mode: "agent" };
    }
    case "acp.login": {
      const action = optTrim(params.action)?.toLowerCase() ?? "start";
      if (action === "start") {
        const agentId = optTrim(params.agent_id), cwd = optTrim(params.cwd) || target?.cwd;
        return (await host.acpBridgeHost.startAgyLogin({ ...(agentId ? { agentId } : {}), ...(cwd ? { cwd: resolveProjectDirectory(cwd) } : {}) })) as unknown as JsonRpcPayload;
      }
      const loginId = optTrim(params.login_id) ?? "";
      if (!loginId) return fail("login_id is required");
      if (action === "status") return host.acpBridgeHost.getAgyLoginStatus(loginId) as unknown as JsonRpcPayload;
      if (action === "submit") return (await host.acpBridgeHost.submitAgyLoginCode(loginId, typeof params.code === "string" ? params.code : "")) as unknown as JsonRpcPayload;
      return action === "cancel" ? (host.acpBridgeHost.cancelAgyLogin(loginId) as unknown as JsonRpcPayload) : fail(`unsupported acp.login action "${action}"`);
    }
    case "acp.sessions": {
      if (!target) return fail("no active session");
      const cursor = optTrim(params.cursor), cwd = optTrim(params.cwd);
      const res = await host.acpBridgeHost.listExternalSessions(target.id, { ...(cursor ? { cursor } : {}), ...(cwd ? { cwd: resolveProjectDirectory(cwd) } : {}) });
      return res.ok ? compact({ ok: true, sessions: res.sessions, next_cursor: res.next_cursor || undefined }) : fail(res.error);
    }
    case "acp.fork": {
      if (!target) return fail("no active session");
      const cwd = optTrim(params.cwd);
      return finishBinding(await host.acpBridgeHost.forkSession(target.id, cwd ? { cwd: resolveProjectDirectory(cwd) } : {}));
    }
    default: {
      if (!target) return fail("no active session");
      const command = optTrim(params.command), agentId = optTrim(params.agent_id) || (command ? "custom" : "");
      if (!agentId) return fail("agent_id is required");
      if (host.hubContexts.getStore() && !allowHubReconnect && ((agentId !== "claude-code" && agentId !== "codex") || command !== undefined || "args" in params)) {
        return fail("hub_auth acp.connect only permits built-in claude-code or codex without custom command args");
      }
      const cwd = resolveProjectDirectory(optTrim(params.cwd) || target.cwd);
      const args = Array.isArray(params.args) ? params.args.filter((item): item is string => typeof item === "string") : undefined;
      const ideMcpPort = typeof params.ide_mcp_port === "number" && Number.isInteger(params.ide_mcp_port) && params.ide_mcp_port > 0 && params.ide_mcp_port <= 65535 ? params.ide_mcp_port : undefined;
      const mcpServers = collectAcpMcpServers(host, cwd);
      const rtPerm = host.runtime.status().permission_mode;
      const permissionMode = target.session?.permissionMode ?? (typeof rtPerm === "string" ? rtPerm : undefined);
      const saved = params.fresh !== true && isRecord(target.session?.metadata.acp_binding) ? (target.session.metadata.acp_binding as unknown as AcpSessionBinding) : undefined;
      const matched = saved && saved.agent_id === agentId && resolveProjectDirectory(saved.cwd || cwd) === cwd ? saved : undefined;
      const additionalDirectories = "additional_directories" in params ? nonEmptyStrings(params.additional_directories) : matched ? nonEmptyStrings(matched.additional_directories) : undefined;
      const agentFlag = "agent" in params ? optTrim(params.agent) : optTrim(matched?.agent_override);
      const sandbox = "sandbox" in params ? params.sandbox === true : matched?.sandbox === true;
      const resumeSessionId = optTrim(params.resume_session_id) ?? optTrim(params.external_session_id) ?? optTrim(matched?.external_session_id);
      const initialModeId = optTrim(params.mode_id) ?? optTrim(params.mode) ?? optTrim(matched?.current_mode);

      const res = await host.acpBridgeHost.connect({
        sessionId: target.id, agentId, cwd,
        ...(additionalDirectories?.length ? { additionalDirectories } : {}), ...(agentFlag ? { agent: agentFlag } : {}),
        ...(command ? { command } : {}), ...(args ? { args } : {}), ...(ideMcpPort !== undefined ? { ideMcpPort } : {}),
        ...(initialModeId ? { initialModeId } : {}), ...(mcpServers.length > 0 ? { mcpServers } : {}),
        ...(permissionMode ? { permissionMode } : {}), ...(resumeSessionId ? { resumeSessionId } : {}), ...(sandbox ? { sandbox: true } : {}),
      });
      // Starting a program in a missing folder fails as if the program itself were missing.
      if (!res.ok && !isFolder(cwd)) return { ok: false, code: PROJECT_MISSING_CODE, error: projectMissingMessage(cwd) };
      if (!res.ok) return compact({ ok: false, error: res.error, auth_required: res.auth_required ? true : undefined, auth_methods: res.auth_methods, install_hint: res.install_hint || undefined });

      const finalBinding = agentId !== "xerxes" && matched
        ? await restoreBindingPreferences(host, target.id, res.binding, optTrim(matched.current_model), optTrim(matched.thought_level), optTrim(matched.thought_level_config_id), false)
        : res.binding;
      const activeExternal = agentId === "xerxes" ? null : finalBinding;
      if (target.session) {
        if (activeExternal) {
          target.session.metadata.acp_binding = activeExternal;
          if (Object.hasOwn(target.session.metadata, LOCAL_PROVIDER_BINDING)) {
            try { host.remoteProviderBindings?.useRemote(target.session); } catch { /* let live relay drain */ }
            if (!host.remoteProviderBindings) { delete target.session.metadata[LOCAL_PROVIDER_BINDING]; delete target.session.metadata.local_provider_profile; }
          }
        } else {
          clearAcpSessionFields(target.session, false);
        }
        await host.runtime.flushSessions();
      }
      host.emitAcpStatus(target.id, activeExternal, cwd);
      if (activeExternal && target.session && isAntigravityBinding(activeExternal)) host.ensureAgySwarmWatch(target.session);
      else if (!activeExternal && target.session) { host.agyBrainBridge.unwatchSession(target.id); host.emitStatus(connection, target.session, { scoped: true }); }
      return { ok: true, binding: finalBinding as unknown as JsonRpcPayload };
    }
  }
}

export async function handleAcpImportableSessions(
  host: DaemonServerHost, connection: DaemonTransportConnection, params: JsonRpcPayload,
): Promise<JsonRpcPayload> {
  const activeSession = host.runtime.sessionStatus(connection.activeSessionKey);
  const cwd = resolveProjectDirectory(optTrim(params.cwd) || activeSession?.cwd || host.projectDirectory || process.cwd());
  const runtimeFilter = optTrim(params.runtime) || "all", allProjects = params.all_projects === true, query = optTrim(params.query);
  const rawLimit = typeof params.limit === "number" && Number.isFinite(params.limit) ? Math.max(1, Math.min(200, Math.trunc(params.limit))) : 80;

  const existingExternalKeys = new Set<string>();
  for (const s of host.runtime.listSessions()) {
    const b = host.savedExternalAcpBinding(s) ?? host.acpBridgeHost.getBinding(s.id);
    if (b?.agent_id && b.external_session_id) existingExternalKeys.add(`${b.agent_id}:${b.external_session_id}`);
  }
  try {
    for (const row of await host.runtime.listSavedSessions(400, { kind: "main" })) {
      const a = row.acpAgentId?.trim(), e = row.acpExternalSessionId?.trim();
      if (a && e) existingExternalKeys.add(`${a}:${e}`);
    }
  } catch { /* Non-fatal: continue with live session index. */ }

  const { discoverImportableExternalSessions } = await import("./externalSessionImporter.js");
  const diskSessions = discoverImportableExternalSessions({ allProjects, cwd, existingExternalKeys, limit: rawLimit, ...(query ? { query } : {}), runtime: runtimeFilter });
  const merged = new Map<string, ExternalImportableSession>(diskSessions.map(item => [`${item.runtime_id}:${item.id}`, item]));
  const live = activeSession ? host.acpBridgeHost.getBinding(activeSession.id) : null;
  if (activeSession && live?.connected && live.transport === "acp" && live.capabilities?.session.list
    && (runtimeFilter === "all" || runtimeFilter.toLowerCase() === live.agent_id.toLowerCase())) {
    const listed = await host.acpBridgeHost.listExternalSessions(activeSession.id, allProjects ? {} : { cwd }).catch(() => null);
    if (listed?.ok) {
      const needle = (query ?? "").toLowerCase();
      for (const item of listed.sessions) {
        const key = `${live.agent_id}:${item.session_id}`, prev = merged.get(key);
        const candidate: ExternalImportableSession = {
          ...(prev ?? {}), id: item.session_id, runtime_id: live.agent_id, runtime_name: live.name, provider: live.provider,
          title: item.title?.trim() || prev?.title || `${live.name} ${item.session_id.slice(0, 8)}`,
          cwd: item.cwd?.trim() || prev?.cwd || cwd, updated_at: item.updated_at?.trim() || prev?.updated_at || new Date().toISOString(),
          ...(existingExternalKeys.has(key) ? { already_imported: true } : {}),
        };
        if (!needle || candidate.title.toLowerCase().includes(needle) || candidate.id.toLowerCase().includes(needle) || candidate.cwd.toLowerCase().includes(needle)) merged.set(key, candidate);
      }
    }
  }
  const sessions = [...merged.values()].sort((a, b) => Date.parse(b.updated_at || "0") - Date.parse(a.updated_at || "0")).slice(0, rawLimit);
  const counts = new Map<string, number>();
  for (const s of sessions) counts.set(s.runtime_id, (counts.get(s.runtime_id) ?? 0) + 1);
  const runtimes = host.acpBridgeHost.listAgents(activeSession?.id).agents.filter(a => a.id !== "xerxes")
    .map(a => ({ id: a.id, name: a.name, provider: a.provider, available: a.available, count: counts.get(a.id) ?? 0 }));
  return { ok: true, cwd, sessions: sessions as unknown as JsonRpcPayload[], runtimes: runtimes as unknown as JsonRpcPayload[] };
}

export async function handleAcpImportSession(
  host: DaemonServerHost, connection: DaemonTransportConnection, params: JsonRpcPayload,
): Promise<JsonRpcPayload> {
  const runtimeId = optTrim(params.runtime_id) ?? optTrim(params.agent_id) ?? "";
  const externalSessionId = optTrim(params.external_session_id) ?? optTrim(params.session_id) ?? "";
  if (!runtimeId || runtimeId === "xerxes") return fail("runtime_id must name an external runtime (e.g. antigravity, claude-code, codex).");
  if (!externalSessionId) return fail("external_session_id is required.");

  const activeSession = host.runtime.sessionStatus(connection.activeSessionKey), source = optTrim(params.source);
  const { loadExternalSessionTranscript } = await import("./externalSessionImporter.js");
  const loaded = loadExternalSessionTranscript({ runtimeId, externalSessionId, ...(source ? { source } : {}) });
  const fallbackCwd = activeSession?.cwd || host.projectDirectory || process.cwd();
  const candidateCwd = optTrim(params.cwd) || loaded?.cwd || fallbackCwd;
  const cwd = resolveProjectDirectory(existsSync(candidateCwd) ? candidateCwd : fallbackCwd);
  const session = await host.runtime.openSession(`import-${runtimeId}-${crypto.randomUUID().slice(0, 8)}`, undefined, { cwd, preserveProject: true });

  host.importingSessionIds.add(session.id);
  try {
    const agentInfo = host.acpBridgeHost.listAgents(session.id).agents.find(a => a.id === runtimeId);
    const runtimeName = agentInfo?.name ?? runtimeId;
    const provider = agentInfo?.provider ?? (runtimeId === "antigravity" || runtimeId === "claude-code" || runtimeId === "codex" ? runtimeId : "acp");
    const command = optTrim(params.command);
    const resolvedTitle = optTrim(params.title) || loaded?.title || optTrim(session.metadata.title) || `${runtimeName} ${externalSessionId.slice(0, 8)}`;

    if (loaded?.messages.length) {
      session.messages.splice(0, session.messages.length, ...loaded.messages);
      session.toolExecutions.splice(0, session.toolExecutions.length, ...loaded.toolExecutions);
      session.thinkingContent.splice(0, session.thinkingContent.length, ...loaded.thinkingContent);
      session.turnCount = loaded.turnCount;
    }
    session.metadata.title = resolvedTitle;
    session.metadata.title_derived = true;
    session.metadata.imported_from = { runtime_id: runtimeId, external_session_id: externalSessionId, imported_at: new Date().toISOString() };
    const initialBinding: AcpSessionBinding = {
      session_id: session.id, agent_id: runtimeId, name: runtimeName, provider,
      transport: agentInfo?.transport && agentInfo.transport !== "native" ? agentInfo.transport : "acp",
      cwd, external_session_id: externalSessionId, connected: false,
      ...(agentInfo?.command ? { command: agentInfo.command } : {}),
      ...(loaded?.model ? { current_model: loaded.model, current_model_name: loaded.model } : {}),
      ...(loaded?.thoughtLevel ? { thought_level: loaded.thoughtLevel } : {}),
    };
    session.metadata.acp_binding = initialBinding;

    let connected = false, connectWarning: string | undefined, connectedBinding: AcpSessionBinding | undefined;
    if (params.connect !== false) {
      const res = await host.acpBridgeHost.connect({ sessionId: session.id, agentId: runtimeId, cwd, resumeSessionId: externalSessionId, ...(command ? { command } : {}) });
      if (res.ok) {
        connected = true;
        connectedBinding = await restoreBindingPreferences(host, session.id, res.binding, loaded?.model, loaded?.thoughtLevel, undefined, true);
        if (connectedBinding.external_session_id && connectedBinding.external_session_id !== externalSessionId) {
          connectWarning = `${runtimeName} could not directly resume session ${externalSessionId.slice(0, 8)} and opened a fresh runtime context; imported history remains visible locally.`;
        }
      } else {
        connectWarning = res.error;
      }
    }

    if (session.messages.length === 0 && !connected) {
      delete session.metadata.imported_from;
      host.runtime.evictSession(session.sessionKey);
      await host.runtime.removeSavedTranscript?.(session.id);
      return fail(connectWarning
        ? `Could not import "${externalSessionId}" from ${runtimeName}: no local transcript found and runtime connection failed (${connectWarning}).`
        : `No local transcript found for "${externalSessionId}" in ${runtimeName}.`);
    }

    session.metadata.acp_binding = connectedBinding ?? initialBinding;
    session.lastActive = Date.now();
    await host.runtime.flushSessions("rewrite", session.sessionKey);
    if (connected && connectedBinding) {
      host.emitAcpStatus(session.id, connectedBinding, cwd);
      if (isAntigravityBinding(connectedBinding)) host.ensureAgySwarmWatch(session);
    }
    host.notifySessionStateChanged(session.id);
    return compact({
      ok: true, session_id: session.id, session_key: session.sessionKey, title: resolvedTitle, cwd: session.cwd,
      imported_messages: session.messages.length, imported_turns: session.turnCount, connected, warning: connectWarning || undefined,
      session: host.sessionWirePayload(session, host.contextLimit(session.model, session), host.mcpStatusRecord(session), 100, session),
    });
  } finally {
    host.importingSessionIds.delete(session.id);
  }
}

export async function handleAcpSlashCommand(
  host: DaemonServerHost, connection: DaemonTransportConnection, args: string, session: DaemonSession | undefined,
): Promise<JsonRpcPayload> {
  const tokens = args.trim() ? args.trim().split(/\s+/) : [];
  const sub = (tokens[0] ?? "status").toLowerCase();
  const base = { ...(session ? { session_id: session.id } : {}), session_key: connection.activeSessionKey };
  const rpc = (method: string, extra: JsonRpcPayload = {}): Promise<JsonRpcPayload> => handleAcpRpc(host, connection, method, { ...base, ...extra });
  const reply = (text: string, payload: JsonRpcPayload, warn = false): JsonRpcPayload => {
    if (warn) host.emitSlash(connection, text, "warning"); else host.emitSlash(connection, text);
    return { ...payload, text };
  };
  const warnErr = (error: string): JsonRpcPayload => { host.emitSlash(connection, error, "warning"); return { ok: false, error }; };
  const binding = session ? host.acpBridgeHost.getBinding(session.id) : null;

  const selectOpt = async (
    cmd: string, argHint: string, label: string, section: string, switchHint: string,
    getItems: (b: AcpSessionBinding) => readonly OptionItem[] | undefined,
    getId: (b: AcpSessionBinding) => string | undefined,
    getName: (b: AcpSessionBinding) => string,
    apply: (v: string) => Promise<JsonRpcPayload>,
    appliedName: (b: AcpSessionBinding | undefined, v: string) => string,
  ): Promise<JsonRpcPayload> => {
    const val = tokens.slice(1).join(" ").trim();
    if (!val) {
      if (!binding) return warnErr(`Usage: \`/acp ${cmd} <${argHint}>\` (connect an external ACP agent first with \`/acp use <agent>\`).`);
      return reply(formatOptionList(`Active ${binding.name} ${label}: ${getName(binding)}`, section, getItems(binding), getId(binding), switchHint), { ok: true, binding: binding as unknown as JsonRpcPayload });
    }
    const res = await apply(val);
    if (res.ok !== true) return reply(String(res.error ?? `Failed to switch ACP ${label}.`), res, true);
    const b = res.binding as unknown as AcpSessionBinding | undefined;
    return reply(`Switched ${b?.name ?? "ACP"} ${label} to ${appliedName(b, val)}.`, res);
  };

  switch (sub) {
    case "list":
    case "status": {
      const { agents, active } = host.acpBridgeHost.listAgents(session?.id);
      return reply(formatAcpAgentsStatusText(agents, active), { ok: true, agents: agents as unknown as JsonRpcPayload[], active: active as unknown as JsonRpcPayload | null });
    }
    case "catalog":
    case "skills":
    case "capabilities":
      return !binding?.connected || binding.transport === "native"
        ? reply("No external ACP runtime is connected. Connect one with `/acp use <claude-code|antigravity>`.", buildCatalogPayload(null), true)
        : reply(formatAcpCatalogText(binding), buildCatalogPayload(binding));
    case "disconnect":
    case "off":
    case "native":
      return reply("Disconnected external ACP agent. Switched back to native Xerxes runtime.", await rpc("acp.disconnect"));
    case "use":
    case "connect": {
      const agentId = tokens[1]?.trim() ?? "";
      if (!agentId) return warnErr("Usage: `/acp use <claude-code|antigravity|xerxes|custom> [command ...]`");
      const customCmd = tokens[2]?.trim(), customArgs = tokens.slice(3);
      const res = await rpc("acp.connect", { agent_id: agentId, ...(customCmd ? { command: customCmd } : {}), ...(customArgs.length ? { args: customArgs } : {}) });
      if (res.ok === true) {
        const b = res.binding as unknown as AcpSessionBinding | undefined;
        return reply(b?.provider === "xerxes" ? "Switched back to native Xerxes runtime." : `Connected to ${b?.name ?? agentId} (${b?.transport ?? "acp"}).`, res);
      }
      const hint = typeof res.install_hint === "string" && res.install_hint ? `\n${res.install_hint}` : "";
      return reply(`${String(res.error ?? "ACP connection failed.")}${hint}`, res, true);
    }
    case "model":
      return selectOpt("model", "model_id", "model", "Available models:", "Switch with `/acp model <id>`.",
        b => b.models, b => b.current_model, b => b.current_model_name ?? b.current_model ?? `${b.name} default`,
        v => rpc("acp.set_model", { model_id: v }), (b, v) => b?.current_model_name ?? b?.current_model ?? v);
    case "mode":
      return selectOpt("mode", "mode_id", "mode", "Available modes:", "Switch with `/acp mode <id>`.",
        b => b.modes, b => b.current_mode, b => b.current_mode_name ?? b.current_mode ?? "default",
        v => rpc("acp.set_mode", { mode_id: v }), (b, v) => b?.current_mode_name ?? b?.current_mode ?? v);
    case "thinking":
    case "thought":
      return selectOpt("thinking", "level", "thinking level", "Available thinking levels:", "Switch with `/acp thinking <level>`.",
        b => b.thought_levels, b => b.thought_level, b => b.thought_levels?.find(i => i.id === b.thought_level)?.name ?? b.thought_level ?? "default",
        v => rpc("acp.set_config_option", { config_id: binding?.thought_level_config_id ?? "thought_level", value: v }),
        (b, v) => b?.thought_levels?.find(i => i.id === b.thought_level)?.name ?? b?.thought_level ?? v);
    case "config": {
      const configId = tokens[1]?.trim() ?? "", rawValue = tokens.slice(2).join(" ").trim();
      if (!configId || !rawValue) {
        if (!binding) return warnErr("Usage: `/acp config <id> <value>` (connect an external ACP agent first with `/acp use <agent>`).");
        const opts = binding.config_options?.length
          ? binding.config_options.map(o => `- ${o.id} (${o.name}): ${formatAcpConfigValueDisplay(o.current_value)}${o.type === "boolean" ? " [true, false]" : o.options.length ? ` [${o.options.map(c => c.value).join(", ")}]` : ""}`)
          : ["(none reported by external agent)"];
        return reply([`Active ${binding.name} config options:`, ...opts, "", "Update with `/acp config <id> <value>`."].join("\n"), { ok: true, binding: binding as unknown as JsonRpcPayload });
      }
      const isBool = binding?.config_options?.find(o => o.id.toLowerCase() === configId.toLowerCase())?.type === "boolean";
      const parsedVal: string | boolean = isBool && /^(?:true|1|on)$/i.test(rawValue) ? true : isBool && /^(?:false|0|off)$/i.test(rawValue) ? false : rawValue;
      const res = await rpc("acp.set_config_option", { config_id: configId, value: parsedVal, ...(typeof parsedVal === "boolean" ? { type: "boolean" } : {}) });
      if (res.ok !== true) return reply(String(res.error ?? `Failed to set ACP config "${configId}".`), res, true);
      const b = res.binding as unknown as AcpSessionBinding | undefined;
      return reply(`Set ${b?.name ?? "ACP"} config "${configId}" to ${String(parsedVal)}.`, res);
    }
    case "sessions": {
      const res = await rpc("acp.sessions");
      if (res.ok !== true) return reply(String(res.error ?? "Failed to list external ACP sessions."), res, true);
      const rows = Array.isArray(res.sessions) ? (res.sessions as Array<Record<string, unknown>>) : [];
      const text = rows.length ? [`External ACP sessions (${rows.length}):`, ...rows.map(r => `- ${String(r.session_id ?? "")}${typeof r.title === "string" && r.title ? ` — ${r.title}` : ""}${typeof r.updated_at === "string" && r.updated_at ? ` (${r.updated_at})` : ""}`)].join("\n") : "No external ACP sessions returned.";
      return reply(text, res);
    }
    case "fork": {
      const res = await rpc("acp.fork");
      if (res.ok !== true) return reply(String(res.error ?? "Failed to fork external ACP session."), res, true);
      const b = res.binding as unknown as AcpSessionBinding | undefined;
      return reply(`Forked ${b?.name ?? "ACP"} session to ${b?.external_session_id ?? "new session"}.`, res);
    }
    case "auth": {
      const methodId = tokens[1]?.trim() ?? "", agentId = tokens[2]?.trim() || undefined;
      if (!methodId) {
        const methods = session ? host.acpBridgeHost.getAuthMethods(session.id) : [];
        if (!methods.length) return warnErr("Usage: `/acp auth <method_id>` (no advertised auth methods on the current session).");
        return reply(["Available ACP auth methods:", ...methods.map(m => `- ${m.id} (${m.name})${m.type ? ` [${m.type}]` : ""}${m.description ? ` — ${m.description}` : ""}`), "", "Run `/acp auth <method_id>` to authenticate."].join("\n"), { ok: true, auth_methods: methods as unknown as JsonRpcPayload[] });
      }
      const res = await rpc("acp.authenticate", { method_id: methodId, ...(agentId ? { agent_id: agentId } : {}) });
      if (res.ok !== true) return reply(String(res.error ?? `Failed to authenticate via "${methodId}".`), res, true);
      if (res.mode === "terminal") {
        const cmd = [String(res.command ?? ""), ...(Array.isArray(res.args) ? (res.args as string[]) : [])].filter(Boolean).join(" ");
        return reply(`Run in your terminal to complete ${String(res.label ?? methodId)}:\n  ${cmd}`, res);
      }
      return reply(`Authenticated ACP agent via "${methodId}".`, res);
    }
    default:
      return warnErr("Usage: `/acp [list|status|catalog|use <claude-code|antigravity|xerxes>|model <id>|mode <id>|thinking <level>|config <id> <value>|sessions|fork|auth <method_id>|disconnect]`");
  }
}

export function autoApprovePendingAcpRequests(host: DaemonServerHost, sessionId: string, connection: DaemonTransportConnection): void {
  const pendingIds = host.pendingAcpApprovalIds.get(sessionId);
  if (!pendingIds?.size) return;
  for (const requestId of [...pendingIds]) {
    const owner = host.approvalOwners.get(requestId);
    const pending = host.interactions.pendingPermissionInfo(requestId);
    if (!pending || isAcpPlanReview(pending.toolName) || !host.interactions.respondPermission(requestId, "approve")) continue;
    host.acpNonPermanentApprovals.delete(requestId);
    host.approvalOwners.delete(requestId);
    host.pendingInteractionFrames.delete(requestId);
    host.emit(host.interactionAudience(owner, connection), "approval_response", { request_id: requestId, response: "approve" });
  }
}

export function collectAcpMcpServers(host: DaemonServerHost, cwd: string): readonly AcpConnectMcpServerInput[] {
  const byName = new Map<string, AcpConnectMcpServerInput>();
  const addServer = (s: {
    readonly args?: readonly string[]; readonly command?: string; readonly enabled?: boolean; readonly env?: Readonly<Record<string, string>>;
    readonly headers?: Readonly<Record<string, string>>; readonly name: string; readonly transport?: "stdio" | "sse" | "streamable_http"; readonly url?: string;
  } | undefined): void => {
    if (!s || s.enabled === false) return;
    const name = s.name.trim();
    if (!name || byName.has(name)) return;
    byName.set(name, {
      name, enabled: true, ...(s.transport ? { transport: s.transport } : {}), ...(s.command ? { command: s.command } : {}),
      ...(s.args ? { args: [...s.args] } : {}), ...(s.env ? { env: { ...s.env } } : {}), ...(s.url ? { url: s.url } : {}), ...(s.headers ? { headers: { ...s.headers } } : {}),
    });
  };
  const mgr = host.workspaceCatalog.get(resolveProjectDirectory(cwd))?.mcpManager ?? host.mcpManager;
  if (mgr) for (const name of mgr.listServers()) addServer(mgr.getServer(name)?.config);
  if (host.mcpSettingsStore) try { for (const server of host.mcpSettingsStore.read().servers) addServer(server); } catch { /* ignore */ }
  return [...byName.values()];
}

export function createAcpElicitationHandler(
  host: DaemonServerHost,
  input: {
    readonly activeQuestionIds?: Set<string> | undefined; readonly emit: (event: DaemonEvent) => void;
    readonly questionSummaries?: Map<string, string> | undefined; readonly session: DaemonSession; readonly signal?: AbortSignal | undefined;
  },
): (req: AcpElicitationRequest, elicitSignal?: AbortSignal) => Promise<AcpElicitationResponse> {
  const { session, emit: send, activeQuestionIds, questionSummaries } = input;
  return async (req, elicitSignal) => {
    const waitSignal = elicitSignal ?? input.signal;
    if (waitSignal?.aborted) return { action: "cancel" };
    const toolCallId = req.toolCallId ?? "";

    if (req.mode === "url") {
      const promptText = req.message || "Open external link to continue";
      const outcome = await awaitPendingAcpQuestion(host, {
        sessionId: session.id, toolCallId, title: promptText, specs: [], signal: waitSignal, activeQuestionIds, send,
        entryMode: "url", allowAgentComplete: true, ...(req.elicitationId ? { elicitationId: req.elicitationId } : {}),
        wirePayload: compact({ mode: "url", url: req.url || undefined, elicitation_id: req.elicitationId || undefined, message: req.message, questions: [{ id: "url_consent", question: promptText, options: ["Open link & continue", "Decline"], allow_free_form: false }] }),
      });
      if (outcome.kind === "aborted") return { action: "cancel" };
      if (outcome.kind === "completed") return { action: "accept" };
      const rawChoice = outcome.answers.url_consent;
      const choice = Array.isArray(rawChoice) && rawChoice.length === 1 ? rawChoice[0] : rawChoice;
      return typeof choice === "string" && /^(Open link & continue|accept|yes|done)$/i.test(choice.trim()) ? { action: "accept" } : { action: "decline" };
    }

    if (req.mode !== "form") return { action: "cancel" };
    const fields = elicitationToQuestionItems(req);
    const confirmation = fields.length === 0;
    if (confirmation && isRecord(req.requestedSchema?.properties) && Object.keys(req.requestedSchema.properties).length) return { action: "cancel" };
    const specs = confirmation ? [{
      id: "confirmation", question: req.message || "Continue?", options: ["Continue", "Decline"],
      allowFreeform: false, multiSelect: false, fieldType: "string" as const, choiceMap: [],
    }] : fields;
    const outcome = await awaitPendingAcpQuestion(host, {
      sessionId: session.id, toolCallId, title: specs[0]?.question || req.message || "Agent question",
      specs, signal: waitSignal, activeQuestionIds, send, entryMode: "form", ...(req.elicitationId ? { elicitationId: req.elicitationId } : {}),
      wirePayload: compact({
        mode: "form", elicitation_id: req.elicitationId || undefined, message: req.message || undefined,
        questions: specs.map(s => compact({ id: s.id, question: s.question, options: [...s.options], allow_free_form: s.allowFreeform, multi_select: s.multiSelect ? true : undefined, placeholder: s.placeholder || undefined })),
      }),
    });
    if (outcome.kind !== "answered") return { action: "cancel" };
    if (confirmation) return outcome.answers.confirmation === "Continue" ? { action: "accept", content: {} } : { action: "decline" };
    const response = buildElicitationResponseFromAnswers(specs, outcome.answers);
    if (toolCallId && questionSummaries) {
      const summary = formatElicitationAnswersSummary(specs, response);
      if (summary) questionSummaries.set(toolCallId, summary);
    }
    return response;
  };
}

export function createAcpPermissionHandler(
  host: DaemonServerHost,
  input: {
    readonly activeQuestionIds?: Set<string> | undefined; readonly deniedToolCallIds?: Set<string> | undefined;
    readonly effectivePermissionMode: string; readonly emit: (event: DaemonEvent) => void;
    readonly session: DaemonSession; readonly signal?: AbortSignal | undefined;
  },
): (req: AcpClientPermissionRequest, permSignal?: AbortSignal) => Promise<AcpClientPermissionResponse> {
  const { session, emit: send, effectivePermissionMode, activeQuestionIds, deniedToolCallIds, signal } = input;
  return async (req, permSignal) => {
    const waitSignal = permSignal ?? signal;
    if (waitSignal?.aborted) return { outcome: "cancelled" };
    const activeBinding = host.acpBridgeHost.getBinding(session.id);

    // Antigravity multiple-choice `interaction_*` questions share `session/request_permission`;
    // always prompt the user and NEVER auto-approve, even in Turbo / Full Access mode.
    if (isAcpQuestion(req)) {
      if (!req.options.length) return { outcome: "cancelled" };
      const questionText = (req.title || "Choose an option.").trim();
      const labels = req.options.map(opt => (opt.name.trim() || opt.optionId).slice(0, 512));
      const optionLabels = new Set(labels).size === labels.length ? labels : labels.map((label, index) => String(index + 1) + ". " + label);
      const labelToValue = new Map<string, string>(req.options.map((opt, idx) => [optionLabels[idx]!, opt.optionId]));
      const spec = { id: req.toolCallId, question: questionText, options: optionLabels, allowFreeform: false, multiSelect: false, fieldType: "string" as const, choiceMap: req.options.map((opt, idx) => ({ const: opt.optionId, title: optionLabels[idx]! })) };
      const outcome = await awaitPendingAcpQuestion(host, {
        sessionId: session.id, toolCallId: req.toolCallId, title: questionText, specs: [spec], signal: waitSignal, activeQuestionIds, send,
        wirePayload: { mode: "form", questions: [{ id: req.toolCallId, question: questionText, options: optionLabels, allow_free_form: false }] },
      });
      if (outcome.kind !== "answered" || waitSignal?.aborted) return { outcome: "cancelled" };
      const rawChoice = outcome.answers[req.toolCallId], chosen = Array.isArray(rawChoice) ? String(rawChoice[0] ?? "") : String(rawChoice ?? "");
      const directId = labelToValue.get(chosen) ?? req.options.find(opt => opt.optionId === chosen)?.optionId;
      return directId ? { outcome: "selected", optionId: directId } : { outcome: "cancelled" };
    }

    const agentOwnsPermissionMode = activeBinding?.provider === "antigravity" || (activeBinding?.modes?.length ?? 0) > 0;
    const automatic = isAcpTurboMode(activeBinding) || host.acpBridgeHost.isTurboMode(session.id) || (!agentOwnsPermissionMode && effectivePermissionMode === "accept-all");
    if (automatic && !isAcpPlanReview(req.toolName)) {
      const once = selectAcpPermissionOption(req.options, "approve");
      if (once.outcome === "selected") return once;
    }

    const requestId = crypto.randomUUID().replaceAll("-", "");
    const inputs: JsonObject = isRecord(req.rawInput) ? (req.rawInput as JsonObject) : {};
    const description = req.title || `${req.toolName} permission requested by external ACP agent`;
    const allowPermanent = req.options.some(opt => opt.kind === "allow_always");
    if (!allowPermanent) host.acpNonPermanentApprovals.add(requestId);
    const wireDiffs = normalizeDiffs(req.diff, req.diffs).map(e => compact({ path: e.path, old_text: e.oldText, new_text: e.newText }));
    const wireOptions = req.options.length ? req.options.map(o => compact({ option_id: o.optionId, name: o.name, kind: o.kind ?? "", warning: o.warning || undefined })) : undefined;
    let sessionPendingIds = host.pendingAcpApprovalIds.get(session.id);
    if (!sessionPendingIds) host.pendingAcpApprovalIds.set(session.id, (sessionPendingIds = new Set<string>()));
    sessionPendingIds.add(requestId);
    let decision: "approve" | "approve_for_session" | "reject", chosenOptionId: string | undefined;
    try {
      const broker = host.interactions.permissionBroker(session.id);
      const registered = broker.request({ requestId, description, inputs, toolCall: { id: req.toolCallId, type: "function", function: { name: req.toolName, arguments: inputs } } }, waitSignal);
      if (broker.isPending?.(requestId) !== false) send({
        type: "approval_request",
        payload: compact({
          id: requestId, request_id: requestId, session_id: session.id, tool_call_id: req.toolCallId, action: req.toolName,
          name: req.toolName, tool_name: req.toolName, description, inputs, cwd: session.cwd, allow_permanent: allowPermanent,
          diff: wireDiffs[0], diffs: nonEmpty(wireDiffs), options: wireOptions, locations: nonEmpty(req.locations),
        }),
      });
      decision = await registered;
      chosenOptionId = host.acpApprovalOptionChoices.get(requestId);
    } finally {
      sessionPendingIds.delete(requestId);
      if (sessionPendingIds.size === 0) host.pendingAcpApprovalIds.delete(session.id);
      host.acpApprovalOptionChoices.delete(requestId); host.acpNonPermanentApprovals.delete(requestId);
      if (waitSignal?.aborted) { host.approvalOwners.delete(requestId); host.pendingInteractionFrames.delete(requestId); }
    }
    if (waitSignal?.aborted) return { outcome: "cancelled" };
    host.touchAcpOutOfTurnWakeup(session.id);
    const matchedOption = chosenOptionId ? req.options.find(opt => opt.optionId === chosenOptionId) : undefined;
    const resolved: AcpClientPermissionResponse = matchedOption ? { outcome: "selected", optionId: matchedOption.optionId } : selectAcpPermissionOption(req.options, decision);
    const selectedMeta = resolved.optionId ? req.options.find(opt => opt.optionId === resolved.optionId) : undefined;
    if (resolved.outcome === "cancelled" || selectedMeta?.kind === "reject_once" || selectedMeta?.kind === "reject_always" || (decision === "reject" && !matchedOption)) deniedToolCallIds?.add(req.toolCallId);
    return resolved;
  };
}

export async function runExternalAcpTurn(
  host: DaemonServerHost, session: DaemonSession, text: string, emit: (event: DaemonEvent) => void, options: SubmitTurnOptions,
): Promise<void> {
  host.startingAcpTurnSessions.add(session.id);
  try { await settleAcpOutOfTurnWakeup(host, session.id, "end_turn"); } catch (error) { host.startingAcpTurnSessions.delete(session.id); throw error; }

  const turnId = crypto.randomUUID(), displayText = options.displayText ?? text, now = Date.now();
  session.activeTurnId = turnId;
  host.startingAcpTurnSessions.delete(session.id);
  session.status = "working"; session.cancelRequested = false; session.lastActive = now; session.inflightStartedAt = now;
  session.inflightUser = displayText; session.inflightSteers = []; session.inflightAssistant = ""; session.inflightThinking = ""; session.inflightTools = [];

  const unbindInteractions = host.interactions.bind(session.id, emit);
  const toolStartTimes = new Map<string, number>(), toolInputsById = new Map<string, JsonObject>();
  const deniedToolCallIds = new Set<string>(), acpQuestionSummaries = new Map<string, string>(), activeAcpQuestionIds = new Set<string>();
  const recorder = new AcpTurnTranscriptRecorder();
  const userContent = options.images?.length ? [{ type: "text" as const, text: displayText }, ...imageUrlContentParts(options.images)] : displayText;
  recorder.addUser(userContent, displayText !== text || options.images?.length ? displayText : undefined);
  host.activeAcpTurnRecorders.set(session.id, recorder);

  let lastPlanTodoText: string | undefined, persistedPlanTodo = false, stopReason = "end_turn", cancelled = false, turnError: string | undefined;
  const rtPerm = host.runtime.status().permission_mode;
  const effectivePermissionMode = session.permissionMode ?? (typeof rtPerm === "string" ? rtPerm : "auto");

  // Forward verbatim user text only; never inject @mention resources for Local Superagent AGY delegation.
  const activeAcpBinding = host.acpBridgeHost.getBinding(session.id);
  const plainLocalSuperagentAgy = options.localSuperagentDelegated === true && host.isAntigravitySession(session);
  const embeddedContextSupported = !plainLocalSuperagentAgy && activeAcpBinding?.capabilities?.prompt.embedded_context === true;
  const processedMentions = embeddedContextSupported ? await processAtMentions(text, session.cwd) : { enhancedMessage: text, mentionedFiles: [], resources: [] };
  const acpResources: readonly AcpPromptResourceInput[] = processedMentions.mentionedFiles.length > 0 ? resourcesFromProcessedMentions(processedMentions) : [];

  emit({ type: "turn_begin", payload: compact({ session_id: session.id, user_input: displayText, ...imageWire(options.images), origin: options.origin || undefined }) });

  const onStreamEvent = (event: AcpBridgeStreamEvent): void => {
    switch (event.type) {
      case "session_init": case "model_update": case "mode_update": case "config_update": case "available_commands": {
        const latest = host.acpBridgeHost.getBinding(session.id);
        if (latest) { session.metadata.acp_binding = latest; host.emitAcpStatus(session.id, latest, session.cwd); }
        return;
      }
      case "session_info":
        if (event.title) host.applyExternalSessionTitle(session, event.title);
        return;
      case "thought_delta":
        recorder.addThought(event.text);
        session.inflightThinking = `${session.inflightThinking ?? ""}${event.text}`.slice(-32000);
        emit({ type: "think_part", payload: { session_id: session.id, think: event.text } });
        return;
      case "text_delta": {
        const delta = event.text || summarizeAcpContentBlocksForText(event.contentBlocks);
        if (delta) { recorder.addText(delta); session.inflightAssistant = `${session.inflightAssistant ?? ""}${delta}`; }
        emit({ type: "text_part", payload: compact({ session_id: session.id, text: event.text, content_blocks: nonEmpty(event.contentBlocks) }) });
        return;
      }
      case "tool_call": {
        toolStartTimes.set(event.toolCallId, Date.now());
        const parsedInputs = parseToolInputsObject(event.rawInput, event.argumentsText);
        toolInputsById.set(event.toolCallId, parsedInputs);
        recorder.addToolCall(event.toolCallId, event.name, event.argumentsText);
        const toolCtx = inflightToolContext(event.name, event.rawInput ?? event.argumentsText);
        session.inflightTools = [...(session.inflightTools ?? []), { id: event.toolCallId, name: event.name, ...(event.argumentsText ? { arguments: event.argumentsText.slice(0, 200) } : {}), ...(toolCtx ? { context: toolCtx } : {}) }];
        host.recordAcpBackgroundToolCall(session, event.toolCallId, event.name, parsedInputs);
        emit({ type: "tool_call", payload: { session_id: session.id, id: event.toolCallId, tool_call_id: event.toolCallId, name: event.name, arguments: event.argumentsText, ...toolMetaWire(event, event.diff, event.diffs) } });
        refreshAgySwarmIfTriggered(host, session, event.name);
        return;
      }
      case "tool_update": {
        let parsedInputs: JsonObject | undefined;
        if (event.rawInput !== undefined || event.argumentsText !== undefined) {
          parsedInputs = parseToolInputsObject(event.rawInput, event.argumentsText ?? "");
          toolInputsById.set(event.toolCallId, { ...(toolInputsById.get(event.toolCallId) ?? {}), ...parsedInputs });
        }
        const updateDiffs = normalizeDiffs(event.diff, event.diffs), primaryDiff = updateDiffs[0];
        const artifactId = host.detectAgyArtifactId(session, event.name, toolInputsById.get(event.toolCallId) ?? parsedInputs ?? {}, event.locations, primaryDiff, event.kind);
        recorder.updateTool(event.toolCallId, {
          ...(event.argumentsText !== undefined ? { argumentsText: event.argumentsText } : {}), ...(parsedInputs ? { inputs: parsedInputs } : {}),
          ...(event.output !== undefined ? { output: event.output } : {}), ...(event.title ? { title: event.title } : {}), ...(event.kind ? { kind: event.kind } : {}),
          ...(primaryDiff ? { diff: primaryDiff as unknown as Record<string, unknown> } : {}), ...(updateDiffs.length > 0 ? { diffs: updateDiffs as unknown as Record<string, unknown>[] } : {}),
          ...(event.contentBlocks?.length ? { contentBlocks: event.contentBlocks } : {}), ...(event.locations?.length ? { locations: event.locations } : {}), ...(artifactId ? { artifactId } : {}),
        });
        if (event.output && session.inflightTools) {
          const m = session.inflightTools.find(item => item.id === event.toolCallId);
          if (m && !m.output_preview) m.output_preview = event.output.slice(0, 240);
        }
        emit({ type: "tool_update", payload: compact({ id: event.toolCallId, tool_call_id: event.toolCallId, session_id: session.id, name: event.name, status: event.status || undefined, inputs: parsedInputs, output: event.output, ...toolMetaWire(event, event.diff, event.diffs) }) });
        return;
      }
      case "tool_result": {
        const started = toolStartTimes.get(event.toolCallId);
        const durationMs = event.durationMs ?? (started !== undefined ? Math.max(0, Date.now() - started) : 0);
        const isError = event.isError === true, permitted = !event.permissionDenied && !deniedToolCallIds.has(event.toolCallId);
        const inputs = toolInputsById.get(event.toolCallId) ?? {}, output = event.output || acpQuestionSummaries.get(event.toolCallId) || "";
        const allDiffs = normalizeDiffs(event.diff, event.diffs), primaryDiff = allDiffs[0];
        const artifactId = !isError && permitted ? host.detectAgyArtifactId(session, event.name, inputs, event.locations, primaryDiff, event.kind) : undefined;
        const errSnippet = isError ? (output.slice(0, 240) || "Tool execution failed.") : undefined;
        recorder.addToolResult(
          { role: "tool", tool_call_id: event.toolCallId, name: event.name, content: output, duration_ms: durationMs, ...(isError ? { is_error: true } : {}) },
          {
            toolCallId: event.toolCallId, name: event.name, inputs, result: output, permitted, durationMs,
            ...(event.title ? { title: event.title } : {}), ...(event.kind ? { kind: event.kind } : {}), ...(errSnippet ? { error: errSnippet } : {}),
            ...(primaryDiff ? { diff: primaryDiff } : {}), ...(allDiffs.length > 0 ? { diffs: allDiffs } : {}),
            ...(event.contentBlocks?.length ? { content_blocks: event.contentBlocks } : {}), ...(event.locations?.length ? { locations: event.locations } : {}), ...(artifactId ? { artifact_id: artifactId } : {}),
          },
        );
        const match = session.inflightTools?.find(item => item.id === event.toolCallId);
        if (match) {
          match.ok = !isError && permitted; match.duration_ms = durationMs;
          if (output) match.output_preview = output.slice(0, 240);
          if ((isError || !permitted) && output) match.error = output.slice(0, 200);
        }
        host.recordAcpToolTelemetry(session, durationMs);
        host.recordAcpBackgroundToolResult(session, event.toolCallId, event.name, inputs, output, isError || !permitted);
        const displayBlocks = allDiffs.flatMap(d => {
          const unified = formatCompactUnifiedDiff(d.path, d.old_text, d.new_text);
          return unified ? [{ type: "diff", diff: unified, language: "diff", path: d.path }] : [];
        });
        emit({ type: "tool_result", payload: compact({ session_id: session.id, tool_call_id: event.toolCallId, name: event.name, return_value: output, raw_output: event.rawOutput, duration_ms: durationMs, permitted, error: errSnippet, artifact_id: artifactId, ...toolMetaWire(event, primaryDiff, allDiffs), display_blocks: displayBlocks }) });
        refreshAgySwarmIfTriggered(host, session, event.name);
        return;
      }
      case "usage": {
        const activeBinding = host.acpBridgeHost.getBinding(session.id), statusPatch = applyAcpUsageToSession(session, event, activeBinding);
        const activeModel = activeBinding?.current_model ?? session.model;
        emit({ type: "status_update", payload: { session_id: session.id, ...(activeModel ? { model: activeModel } : {}), ...statusPatch } });
        return;
      }
      case "notice":
        emit({ type: "notification", payload: { session_id: session.id, level: event.severity === "error" || event.severity === "warning" ? event.severity : "info", message: event.description ? `${event.title}: ${event.description}` : event.title } });
        return;
      case "focus":
        emit({ type: "status_update", payload: { session_id: session.id, kind: "focus", text: event.focus } });
        return;
      case "plan": {
        const todoItems = formatAcpPlanTodoItems(event.entries), todoText = formatAcpPlanTodoText(todoItems);
        session.inflightTodoResult = todoText; lastPlanTodoText = todoText;
        emit({ type: "tool_result", payload: { session_id: session.id, tool_call_id: `acp-plan-${turnId}`, name: "TodoWriteTool", return_value: todoText, duration_ms: 0, permitted: true, display_blocks: [{ type: "todo", items: todoItems }] } });
        const doneCount = todoItems.filter(item => item.status === "completed").length;
        emit({ type: "status_update", payload: { session_id: session.id, kind: "plan", todos: todoItems, text: todoItems.length === 0 ? "Plan cleared" : `Plan updated (${doneCount}/${todoItems.length} completed)` } });
        return;
      }
      case "error":
        turnError = event.message || turnError;
        emit({ type: "notification", payload: { session_id: session.id, level: "error", message: event.message } });
        return;
      case "elicitation_complete": case "session_replay": case "user_message_chunk": case "continuation": return;
    }
  };

  try {
    const result = await host.acpBridgeHost.runPrompt({
      sessionId: session.id, text, permissionMode: effectivePermissionMode,
      ...(acpResources.length > 0 ? { resources: acpResources } : {}), ...(options.images?.length ? { images: options.images } : {}), ...(options.signal ? { signal: options.signal } : {}),
      createElicitation: createAcpElicitationHandler(host, { session, emit, activeQuestionIds: activeAcpQuestionIds, questionSummaries: acpQuestionSummaries, signal: options.signal }),
      requestPermission: createAcpPermissionHandler(host, { session, emit, effectivePermissionMode, activeQuestionIds: activeAcpQuestionIds, deniedToolCallIds, signal: options.signal }),
      onEvent: onStreamEvent,
    });
    stopReason = result.stopReason; cancelled = result.cancelled;
    if (result.error) turnError = turnError ?? result.error;
    if (!recorder.hasThinkingText && result.thinkingText) recorder.addThought(result.thinkingText);
    if (!recorder.hasAssistantText && result.assistantText) recorder.addText(result.assistantText);
    recorder.commitTo(session);
    if (lastPlanTodoText !== undefined) { pushPlanTodoExecution(session, turnId, lastPlanTodoText); persistedPlanTodo = true; }
    session.turnCount += 1;
    const latestBinding = host.acpBridgeHost.getBinding(session.id);
    if (latestBinding) session.metadata.acp_binding = latestBinding;
  } catch (error) {
    turnError = turnError ?? errorMessage(error); throw error;
  } finally {
    if (host.activeAcpTurnRecorders.get(session.id) === recorder) host.activeAcpTurnRecorders.delete(session.id);
    if (!recorder.isCommitted && recorder.commitTo(session)) session.turnCount += 1;
    for (const requestId of [...activeAcpQuestionIds]) host.pendingAcpQuestions.get(requestId)?.abort();
    activeAcpQuestionIds.clear(); unbindInteractions();
    if (!persistedPlanTodo && lastPlanTodoText !== undefined) { pushPlanTodoExecution(session, turnId, lastPlanTodoText); persistedPlanTodo = true; }
    resetInflightState(session); session.lastActive = Date.now();
    host.refreshAcpRuntimeFeaturesForSession(session);
    await host.runtime.flushSessions("append", undefined, session.sessionKey).catch(err => console.error(`Could not persist external ACP turn: ${errorMessage(err)}`));
    emit({ type: "turn_end", payload: compact({ session_id: session.id, stop_reason: stopReason, cancelled: cancelled ? true : undefined, ...(turnError ? { failed: true, error: turnError } : {}) }) });
  }
}

export async function handleArtifactsRpc(
  host: DaemonServerHost, session: DaemonSession, method: ArtifactsRpcMethod, params: JsonRpcPayload,
): Promise<JsonRpcPayload> {
  const agyLoc = host.resolveAgyBrainLocationForSession(session);
  const persistedPins = Array.isArray(session.metadata.agy_pinned_artifacts)
    ? session.metadata.agy_pinned_artifacts.filter((item): item is string => typeof item === "string") : undefined;

  if (method === "artifacts.list") {
    const nativeReply = await artifactsRpc(host.artifactStore, method, session.id, params);
    if (!agyLoc) return nativeReply;
    const agySummaries = await host.agyBrainBridge.listArtifacts(session.id, agyLoc, persistedPins);
    const nativeList = Array.isArray(nativeReply.artifacts) ? (nativeReply.artifacts as JsonRpcPayload[]) : [];
    const seen = new Set<string>(), merged: JsonRpcPayload[] = [];
    for (const item of [...nativeList, ...agySummaries.map(agyArtifactSummaryWire)]) {
      const id = optionalString(item.id);
      if (id && !seen.has(id)) { seen.add(id); merged.push(item); }
    }
    merged.sort((l, r) => {
      if ((l.pinned === true) !== (r.pinned === true)) return l.pinned === true ? -1 : 1;
      const lu = typeof l.updated_at === "string" ? l.updated_at : "", ru = typeof r.updated_at === "string" ? r.updated_at : "";
      return lu !== ru ? (lu < ru ? 1 : -1) : String(l.id ?? "").localeCompare(String(r.id ?? ""));
    });
    return { ok: true, artifacts: merged };
  }

  const id = typeof params.id === "string" ? params.id.trim() : "";
  if (!id.startsWith("agy:")) return artifactsRpc(host.artifactStore, method, session.id, params);
  if (!agyLoc) return fail("No Antigravity session is linked to this thread. Open the original Antigravity thread to view this artifact.");
  const unavailable = "This file is not available in the linked Antigravity session. If it’s still being saved, retry in a moment.";
  try {
    if (method === "artifacts.read") {
      const artifact = await host.agyBrainBridge.readArtifact(session.id, agyLoc, id, persistedPins);
      return artifact ? { ok: true, artifact: agyArtifactWire(artifact) } : fail(unavailable);
    }
    if (method === "artifacts.update") return fail("Antigravity artifacts are read-only in Xerxes. Edit them in Antigravity.");
    if (typeof params.pinned !== "boolean") return fail("pinned must be a boolean");
    const pinned = await host.agyBrainBridge.pinArtifact(session.id, agyLoc, id, params.pinned, persistedPins);
    if (!pinned) return fail(unavailable);
    const nextPins = host.agyBrainBridge.getSessionPinnedArtifactIds(session.id);
    if (nextPins.length > 0) session.metadata.agy_pinned_artifacts = nextPins; else delete session.metadata.agy_pinned_artifacts;
    await host.runtime.flushSessions().catch(() => undefined);
    return { ok: true, artifact: agyArtifactSummaryWire(pinned) };
  } catch (error) {
    return fail(errorMessage(error));
  }
}

export async function settleAcpOutOfTurnWakeup(host: DaemonServerHost, sessionId: string, stopReason: string): Promise<void> {
  const wakeup = host.acpOutOfTurnWakeups.get(sessionId);
  if (!wakeup) return;
  host.acpOutOfTurnWakeups.delete(sessionId);
  if (wakeup.settleTimer !== undefined) { clearTimeout(wakeup.settleTimer); wakeup.settleTimer = undefined; }

  const session = host.sessionById(sessionId);
  if (!session) return;

  wakeup.recorder.commitTo(session);
  if (wakeup.lastPlanTodoText !== undefined) pushPlanTodoExecution(session, wakeup.turnId, wakeup.lastPlanTodoText);
  session.turnCount += 1;
  if (session.activeTurnId === wakeup.turnId) resetInflightState(session);
  session.lastActive = Date.now();
  host.refreshAcpRuntimeFeaturesForSession(session);
  await host.runtime.flushSessions("append", undefined, session.sessionKey).catch(err => console.error(`Could not persist autonomous ACP coordinator wakeup: ${errorMessage(err)}`));

  if (!host.runtimeShutdown && !(session.activeTurnId && session.activeTurnId !== wakeup.turnId)) {
    const accepts = (conn: DaemonTransportConnection): boolean => host.runtime.sessionStatus(conn.activeSessionKey)?.id === session.id;
    const wakeEndPayload = compact({ session_id: session.id, stop_reason: stopReason, cancelled: stopReason === "cancelled" ? true : undefined, origin: "agent" });
    host.broadcastEvent("turn_end", wakeEndPayload, accepts, [...host.sessionObservers], session.cwd);
    host.emitSessionAttention(session, { type: "turn_end", payload: wakeEndPayload });
    host.notifySessionStateChanged(session.id);
  }
  if (!host.runtimeShutdown && stopReason !== "cancelled" && !host.startingAcpTurnSessions.has(session.id) && !session.activeTurnId && hasQueuedSteers(session.metadata)) {
    host.scheduleSteerContinuation(session.sessionKey, host.createOutOfTurnAcpEmitter(session), undefined);
  }
}
