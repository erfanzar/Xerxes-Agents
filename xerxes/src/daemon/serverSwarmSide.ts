// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from "node:path";
import type { ProviderProfile } from "../bridge/profiles.js";
import { ToolRegistry, type ToolExecutor } from "../executors/toolRegistry.js";
import type { LlmClient } from "../llms/client.js";
import type { JsonRpcPayload } from "../protocol/jsonRpc.js";
import { GOOGLE_SIDE_QUESTION_NOTICE, iterateAsDelegate, transcriptHasGoogleData } from "../mcp/googleIsolation.js";
import type { TurnStopReason } from "../streaming/events.js";
import type { TurnDependencies, TurnRequest } from "../streaming/loop.js";
import { WorkspacePathResolver } from "../tools/pathSafety.js";
import type { ChatMessage } from "../types/messages.js";
import { resolveProjectDirectory, xerxesHome } from "./paths.js";
import type { DaemonEvent, DaemonSession } from "./runtime.js";
import {
  AGY_BOARD_ACTION_REFUSAL, buildAcpForkedSideQuestionPrompt, buildAcpSideQuestionPrompt,
  builtInTransportProvider, createCompactionClient, errorMessage, explicitBuiltInTransportModel,
  findProfileForSideQuestionModel, isAntigravityBinding, isRecord, optionalString, sideQuestionToolTarget, wrapImmortalsSteerDirective,
} from "./serverHelpers.js";
import type { AgySwarmContext, DaemonServerHost } from "./serverHost.js";
import { SWARM_USAGE, parseSwarmCommand, renderSwarmChannelsText, renderSwarmStatusText } from "./swarmCommand.js";
import type { DaemonTransportConnection } from "./transport.js";

type SwarmTarget = { readonly id: string; readonly cwd: string; readonly model: string };
const SIDE_QUESTION_TOOLS = new Set(["ReadFile", "GlobTool", "GrepTool", "FileOutlineTool", "ListDir"]);
const FAILED_STOP_REASONS: ReadonlySet<TurnStopReason> = new Set<TurnStopReason>(["provider_failed", "context_overflow", "aborted", "turn_failed", "unconfigured_tools"]);
const fail = (error: string): JsonRpcPayload => ({ ok: false, error });
const intParam = (v: unknown, min?: number): number | undefined =>
  typeof v === "number" && Number.isInteger(v) && (min === undefined || v >= min) ? v : undefined;
const stripErrorWrapper = (text: string): string => text.replace(/^\[Error:\s*|\s*\]$/g, "").trim();
const idleSwarmStatus = (sessionId: string, openBoard: string) => ({
  active: false, session_id: sessionId, title: "", board: "local" as const, open_board: openBoard, head: 0, overview: null,
  channels: [{ name: "main", topic: "", created_by: "coordinator", archived: false, subscriber_count: 0 }], members: [],
});
const readAgyStatus = (host: DaemonServerHost, id: string, agy: AgySwarmContext) =>
  host.agyBrainBridge.readSwarmStatus(id, agy.location, agy.modelDisplayMap);
const swarmManager = async (host: DaemonServerHost, target: SwarmTarget) => (await host.ensureSwarmHost()).ensureSession(target);
const activateCoordinator = async (host: DaemonServerHost, target: SwarmTarget, enabled: boolean) =>
  (await host.ensureSwarmHost()).activateCoordinator({ id: target.id, cwd: target.cwd, model: target.model, enabled });

export async function handleSwarmRpc(host: DaemonServerHost, connection: DaemonTransportConnection, method: string, params: JsonRpcPayload): Promise<JsonRpcPayload> {
  const isReadOnly = method === "swarm.status" || method === "swarm.board" || method === "swarm.inspect";
  const target = await host.resolveSwarmTarget(connection, params, !isReadOnly);
  const session = target?.session;
  const agySwarm = session ? host.resolveAgySwarmContext(session) : undefined;
  const liveExternalAcp = session ? host.acpBridgeHost.getBinding(session.id) : null;
  const { SWARM_OPEN_BOARD_MARKDOWN, USER_BOARD_AUTHOR } = await import("../swarm/index.js");
  const isExternalAcpIsolated = Boolean(
    target && !agySwarm && !(host.swarmHost?.hasActiveSwarm(target.id) ?? false) && liveExternalAcp?.connected && liveExternalAcp.transport !== "native",
  );
  const mgr = () => swarmManager(host, target!);
  const agyWatchStatus = () => { host.ensureAgySwarmWatch(session!); return readAgyStatus(host, target!.id, agySwarm!); };

  if (method === "swarm.inspect") {
    const name = optionalString(params.name) ?? "";
    if (!name) return fail("name is required");
    if (!target) return fail("no active session");
    const limit = intParam(params.limit, 1), unknown = fail(`unknown swarm member "${name}"`);
    if (agySwarm && session) {
      host.ensureAgySwarmWatch(session);
      const inspected = await host.agyBrainBridge.inspectSwarmMember(target.id, agySwarm.location, name, {
        ...(limit === undefined ? {} : { limit }), modelDisplayMap: agySwarm.modelDisplayMap,
      });
      return inspected ? inspected as unknown as JsonRpcPayload : unknown;
    }
    return isExternalAcpIsolated ? unknown : (await mgr()).inspectMember(name, limit === undefined ? {} : { limit }) as unknown as JsonRpcPayload;
  }

  if (method === "swarm.status") {
    if (!target) return idleSwarmStatus("", SWARM_OPEN_BOARD_MARKDOWN);
    if (agySwarm && session) return await agyWatchStatus() as unknown as JsonRpcPayload;
    return isExternalAcpIsolated ? idleSwarmStatus(target.id, SWARM_OPEN_BOARD_MARKDOWN) : (await mgr()).status() as unknown as JsonRpcPayload;
  }

  if (method === "swarm.board") {
    if (!target) return { head: 0, messages: [] };
    const since = intParam(params.since, 0), limit = intParam(params.limit), channel = optionalString(params.channel);
    const seqs = Array.isArray(params.seqs) ? params.seqs.filter((i): i is number => typeof i === "number" && Number.isInteger(i) && i > 0) : undefined;
    const options = {
      ...(since === undefined ? {} : { since }), ...(limit === undefined ? {} : { limit }),
      ...(seqs === undefined ? {} : { seqs }), ...(channel === undefined ? {} : { channel }),
    };
    if (agySwarm && session) {
      host.ensureAgySwarmWatch(session);
      const page = await host.agyBrainBridge.readSwarmBoard(agySwarm.location, options);
      return { head: page.head, messages: page.messages as unknown as JsonRpcPayload[] };
    }
    if (isExternalAcpIsolated) return { head: 0, messages: [] };
    const page = await (await mgr()).readBoard({ caller: USER_BOARD_AUTHOR, ...options });
    return { head: page.head, messages: ("messages" in page ? page.messages : []) as unknown as JsonRpcPayload[] };
  }

  if (!target) return fail("no active session");
  const refused = Boolean(agySwarm) || isExternalAcpIsolated;

  if (method === "swarm.add") {
    const name = optionalString(params.name), brief = optionalString(params.brief), workspace = optionalString(params.workspace);
    if (!name) return fail("name is required");
    if (!brief) return fail("brief is required");
    if (workspace !== undefined && workspace !== "inherit" && workspace !== "share" && workspace !== "branch") {
      return fail("workspace must be 'inherit', 'share', or 'branch'");
    }
    const model = optionalString(params.model);
    if (refused) return fail(AGY_BOARD_ACTION_REFUSAL);
    await host.refreshSkills(target.session);
    await activateCoordinator(host, target, true);
    const added = await (await mgr()).add({
      caller: "coordinator", name, brief, ...(workspace === undefined ? {} : { workspace }), ...(model === undefined ? {} : { model }),
    });
    return {
      ok: true, status: added.status, session_id: target.id, added: added.added as unknown as JsonRpcPayload[],
      brief_seqs: added.brief_seqs, channel: added.channel, head: added.head, note: added.note,
    };
  }

  if (method === "swarm.post") {
    if (refused) return fail(AGY_BOARD_ACTION_REFUSAL);
    const channel = optionalString(params.channel);
    const posted = await (await mgr()).postFromUser({
      text: optionalString(params.text) ?? "", ...(channel === undefined ? {} : { channel }), ...(params.as_feedback === true ? { as_feedback: true } : {}),
    });
    return { status: "posted", seq: posted.seq, channel: posted.channel };
  }

  if (method === "swarm.kill") {
    if (refused) return fail(AGY_BOARD_ACTION_REFUSAL);
    return { status: "killed", killed: (await (await mgr()).killFromHost(optionalString(params.name) ?? "")).killed };
  }

  if (method === "swarm.model") {
    const name = optionalString(params.name), model = optionalString(params.model), reason = optionalString(params.reason);
    if (agySwarm && session) {
      if (!agySwarm.liveConnected) return fail("Reconnect Antigravity to send swarm actions; board remains readable offline.");
      if (!model) return fail("model is required");
      if ((name || "coordinator") !== "coordinator") return fail(AGY_BOARD_ACTION_REFUSAL);
      const switched = await host.acpBridgeHost.setModel(target.id, model);
      if (!switched.ok) return fail(switched.error);
      session.metadata.acp_binding = switched.binding;
      await host.runtime.flushSessions();
      host.emitAcpStatus(target.id, switched.binding, target.cwd);
      return { ok: true, status: "switched", name: "coordinator", model: switched.binding.current_model ?? model, ...(reason === undefined ? {} : { reason }) };
    }
    if (isExternalAcpIsolated) return fail(AGY_BOARD_ACTION_REFUSAL);
    const switched = await (await mgr()).switchModel({
      caller: "coordinator", ...(name === undefined ? {} : { name }), ...(model === undefined ? {} : { model }), ...(reason === undefined ? {} : { reason }),
    });
    return { status: "switched", name: switched.name, model: switched.model, ...(switched.reason === undefined ? {} : { reason: switched.reason }) };
  }

  // method === "swarm.activate"
  if (agySwarm && session) return { ok: true, active: (await agyWatchStatus()).active, prompt_overlay: "" };
  if (isExternalAcpIsolated) return { ok: true, active: false, prompt_overlay: "" };
  await host.refreshSkills(target.session);
  const activated = await activateCoordinator(host, target, params.enabled !== false);
  return { ok: true, active: activated.active, prompt_overlay: activated.prompt_overlay };
}

export async function handleSwarmSlashCommand(host: DaemonServerHost, connection: DaemonTransportConnection, args: string, session: DaemonSession | undefined): Promise<JsonRpcPayload> {
  const parsed = parseSwarmCommand(args);
  const warn = (error: string): JsonRpcPayload => { host.emitSlash(connection, error, "warning"); return fail(error); };
  const say = (text: string, extra: JsonRpcPayload): JsonRpcPayload => { host.emitSlash(connection, text); return { ok: true, text, ...extra }; };
  const statusReply = (status: Parameters<typeof renderSwarmStatusText>[0], messages: Parameters<typeof renderSwarmStatusText>[1], openBoard: boolean) =>
    say(renderSwarmStatusText(status, messages), { open_board: openBoard, status: status as unknown as JsonRpcPayload });
  const channelsReply = (status: { readonly channels: Parameters<typeof renderSwarmChannelsText>[0]; readonly title: string }) =>
    say(renderSwarmChannelsText(status.channels, status.title), { channels: status.channels as unknown as JsonRpcPayload[] });
  if (parsed.kind === "invalid-kill") return warn(`Specify a worker name or "all".\n${SWARM_USAGE}`);

  const activeSession = session ?? await host.runtime.openSession(
    connection.activeSessionKey, undefined, host.projectDirectory ? { cwd: host.projectDirectory } : {},
  );
  const agySwarm = host.resolveAgySwarmContext(activeSession);
  if (agySwarm) {
    host.ensureAgySwarmWatch(activeSession);
    if (parsed.kind === "status") {
      const [status, board] = await Promise.all([readAgyStatus(host, activeSession.id, agySwarm), host.agyBrainBridge.readSwarmBoard(agySwarm.location, { limit: 15 })]);
      return statusReply(status, board.messages, parsed.openBoard);
    }
    if (parsed.kind === "channels") return channelsReply(await readAgyStatus(host, activeSession.id, agySwarm));
    if (parsed.kind === "kill") return warn(AGY_BOARD_ACTION_REFUSAL);
    if (!agySwarm.liveConnected) return warn("Reconnect Antigravity to start a swarm; existing board remains readable offline.");
    return host.forwardSlashToExternalAcp(connection, activeSession.sessionKey, `/swarm ${parsed.task}`, agySwarm.binding);
  }

  const liveExternalAcp = host.acpBridgeHost.getBinding(activeSession.id);
  if (liveExternalAcp?.connected && liveExternalAcp.transport !== "native" && !(host.swarmHost?.hasActiveSwarm(activeSession.id) ?? false)) {
    if (parsed.kind === "activate") return host.forwardSlashToExternalAcp(connection, activeSession.sessionKey, `/swarm ${parsed.task}`, liveExternalAcp);
    if (parsed.kind === "kill") return warn(AGY_BOARD_ACTION_REFUSAL);
    const { SWARM_OPEN_BOARD_MARKDOWN } = await import("../swarm/index.js");
    const idleStatus = { ...idleSwarmStatus(activeSession.id, SWARM_OPEN_BOARD_MARKDOWN), tail_from_seq: 1 };
    return parsed.kind === "channels" ? channelsReply(idleStatus) : statusReply(idleStatus, [], parsed.openBoard);
  }

  const target: SwarmTarget = {
    id: activeSession.id,
    cwd: activeSession.cwd || host.projectDirectory || process.cwd(),
    model: activeSession.model || String(host.runtime.status().model ?? ""),
  };
  const manager = await swarmManager(host, target);

  if (parsed.kind === "status") {
    const { USER_BOARD_AUTHOR } = await import("../swarm/index.js");
    const status = manager.status(), board = await manager.readBoard({ caller: USER_BOARD_AUTHOR, limit: 15 });
    return statusReply(status, "messages" in board ? board.messages : [], parsed.openBoard);
  }
  if (parsed.kind === "channels") return channelsReply(manager.status());
  if (parsed.kind === "kill") {
    const killed = await manager.killFromHost(parsed.target);
    const text = killed.killed.length > 0
      ? `Killed Immortals worker(s): ${killed.killed.join(", ")}`
      : parsed.target.toLowerCase() === "all" ? "No living Immortals workers to stop." : `No living Immortals worker matched "${parsed.target}".`;
    return say(text, { status: "killed", killed: killed.killed });
  }

  await host.refreshSkills(activeSession);
  const activated = await activateCoordinator(host, target, true);
  const authoredPrompt = `/immortals ${parsed.task}`;
  if (host.sessionBusy(activeSession.sessionKey, activeSession) && host.runtime.steerTurn(activeSession.sessionKey, wrapImmortalsSteerDirective(authoredPrompt))) {
    host.emit(connection, "steer_input", { session_id: activeSession.id, content: authoredPrompt });
    return { ok: true, active: true, steered: true, prompt_overlay: activated.prompt_overlay };
  }
  void host.submitTrackedTurn(
    activeSession.sessionKey, authoredPrompt, (event) => host.emit(connection, event.type, event.payload), connection, { displayText: authoredPrompt },
  ).catch((error) => host.emit(connection, "notification", { level: "error", message: errorMessage(error), session_id: activeSession.id }));
  return { ok: true, active: true, queued: true, prompt_overlay: activated.prompt_overlay };
}

export async function resolveSideQuestionLlm(
  host: DaemonServerHost, session: DaemonSession | undefined, model: string, explicitModel = false, hasConfiguredNativeModel = true,
): Promise<{ readonly llm: LlmClient; readonly model: string; readonly owned: boolean } | undefined> {
  const runtimeClient = host.runtime.defaultLlmClient?.();
  const status = host.runtime.status(), profiles = host.profileStore.list(), activeProfile = host.profileStore.active();
  const builtInModel = explicitBuiltInTransportModel(model);
  const builtInProvider = builtInModel ? builtInTransportProvider(builtInModel) : undefined;
  const shared = (llm: LlmClient) => ({ llm, model, owned: false });
  const owned = async (effectiveModel: string, profile: ProviderProfile | undefined, builtIn = false) => ({
    llm: host.sideQuestionClientFactory
      ? host.sideQuestionClientFactory(effectiveModel, profile)
      : builtIn ? (await import("../llms/client.js")).createLlmClient(effectiveModel, {}, {}) : createCompactionClient(effectiveModel, profile, status),
    model: effectiveModel, owned: true,
  });

  if (!explicitModel && session) {
    const boundLocal = host.boundLocalProvider(session, model);
    if (boundLocal) return shared(boundLocal);
  }
  if (explicitModel) {
    const found = findProfileForSideQuestionModel(profiles, model);
    if (found) return owned(found.effectiveModel, found.profile);
    if (builtInModel) return owned(builtInModel, undefined, true);
    if (runtimeClient) return shared(runtimeClient);
  }
  if (session && host.acpBridgeHost.hasActiveBridge(session.id) && !explicitModel && !hasConfiguredNativeModel) return undefined;

  const pinnedName = optionalString(session?.metadata.provider_profile);
  const modelMatch = findProfileForSideQuestionModel(profiles, model);
  const sessionProfile = (pinnedName ? host.profileStore.get(pinnedName) : undefined) ?? modelMatch?.profile;
  const statusProvider = optionalString(status.provider)?.toLowerCase() ?? "";
  const statusModel = optionalString(status.model) ?? "";
  // Never route a session-pinned or built-in-transport model into an unrelated daemon-default runtimeClient.
  const profileDiffers = Boolean(sessionProfile && (
    (activeProfile && sessionProfile.name !== activeProfile.name) ||
    (statusProvider && sessionProfile.provider.toLowerCase() !== statusProvider) ||
    (builtInProvider && sessionProfile.provider.toLowerCase() === builtInProvider)
  ));
  const builtInDiffers = Boolean(builtInModel && builtInProvider && (
    (activeProfile && activeProfile.provider.toLowerCase() !== builtInProvider) ||
    (statusProvider && statusProvider !== builtInProvider) ||
    (statusModel && !explicitBuiltInTransportModel(statusModel))
  ));
  if (sessionProfile && (!runtimeClient || profileDiffers)) {
    return owned(builtInModel ?? modelMatch?.effectiveModel ?? (model || sessionProfile.model || "default"), sessionProfile);
  }
  if (builtInModel && (!runtimeClient || builtInDiffers)) return owned(builtInModel, undefined, true);
  if (runtimeClient) return shared(runtimeClient);
  const matchedProfile = sessionProfile ?? activeProfile;
  const hasProviderConfig = Boolean(
    matchedProfile || builtInModel || (typeof status.provider === "string" && status.provider) || (typeof status.base_url === "string" && status.base_url),
  );
  return hasProviderConfig ? owned(builtInModel ?? (model || matchedProfile?.model || "default"), matchedProfile) : undefined;
}

export async function handleSideQuestionRpc(host: DaemonServerHost, connection: DaemonTransportConnection, params: JsonRpcPayload): Promise<JsonRpcPayload> {
  const requestId = optionalString(params.request_id) ?? crypto.randomUUID();
  const question = optionalString(params.question) ?? "", requestedModel = optionalString(params.model) ?? "";
  const target = await host.resolveSwarmTarget(connection, params, false), session = target?.session;
  const sessionId = target?.id ?? (optionalString(params.session_id) ?? "");
  const workspaceDir = resolveProjectDirectory(target?.cwd ?? host.projectDirectory ?? process.cwd());
  const acpBinding = session && host.acpBridgeHost.hasActiveBridge(session.id) ? host.acpBridgeHost.getBinding(session.id) : null;
  // Keep /btw strictly inside an active external ACP runtime so side questions never fall back to unrelated native providers.
  const useAcpSideQuestion = Boolean(session && acpBinding?.connected && acpBinding.transport === "acp");
  const acpModelForCall = useAcpSideQuestion && acpBinding
    ? requestedModel && (!acpBinding.models?.length || requestedModel === acpBinding.current_model || acpBinding.models.some((e) => e.id === requestedModel))
      ? requestedModel : acpBinding.current_model || ""
    : "";
  const runtimeModel = String(host.runtime.status().model ?? "").trim();
  const activeProfileModel = (host.profileStore.active()?.model ?? "").trim();
  const configuredNativeModel = requestedModel || (acpBinding?.connected
    ? (runtimeModel && runtimeModel !== acpBinding.current_model ? runtimeModel : "") || activeProfileModel
    : (target?.model && target.model.trim()) || runtimeModel || activeProfileModel);
  const initialModel = (useAcpSideQuestion ? acpModelForCall || acpBinding?.name : configuredNativeModel) || "default";
  const reply = (ok: boolean, answer: string, model: string, error?: string): JsonRpcPayload => ({
    ok, request_id: requestId, session_id: sessionId, question, answer, model, ...(error === undefined ? {} : { error }),
  });
  if (!question) return reply(false, "", initialModel, "question is required");

  const accepts = (candidate: DaemonTransportConnection): boolean => {
    if (!sessionId) return candidate === connection;
    const current = host.runtime.sessionStatus(candidate.activeSessionKey);
    return candidate === connection || !current || current.id === sessionId;
  };
  const emitBtw = (payload: JsonRpcPayload): void => {
    if (!host.runtimeShutdown) host.broadcastEvent("btw_event", { session_id: sessionId, request_id: requestId, ...payload }, accepts, [...host.sessionObservers], workspaceDir);
  };
  const finish = (model: string, answer: string): JsonRpcPayload => { emitBtw({ kind: "end", question, answer, model }); return reply(true, answer, model); };
  const failWith = (model: string, error: string, answer: string): JsonRpcPayload => { emitBtw({ kind: "error", question, model, error }); return reply(false, answer, model, error); };

  const rawTranscript = session ? (host.runtime.liveTurnMessages?.(session) ?? session.messages) : [];
  const [{ sanitizeForkedMessages }, { transcriptMessagesToChatMessages }] = await Promise.all([import("../swarm/index.js"), import("./swarmHost.js")]);
  // A history that may hold private Google data is withheld whole: assistant prose can paraphrase tool results.
  const googleWithheld = session !== undefined && transcriptHasGoogleData(rawTranscript, session.toolExecutions, session.metadata);
  const forkedMessages: ChatMessage[] = googleWithheld ? [] : sanitizeForkedMessages(transcriptMessagesToChatMessages(rawTranscript));
  const sideHistory: Array<{ readonly role: "user" | "assistant"; readonly content: string }> = [];
  for (const entry of Array.isArray(params.history) ? params.history : []) {
    if (!isRecord(entry)) continue;
    const role = entry.role, content = typeof entry.content === "string" ? entry.content.trim() : "";
    if ((role === "user" || role === "assistant") && content) { forkedMessages.push({ role, content }); sideHistory.push({ role, content }); }
  }

  if (useAcpSideQuestion && session && acpBinding) {
    const acpModel = acpModelForCall || acpBinding.name, plain = isAntigravityBinding(acpBinding);
    emitBtw({ kind: "begin", question, model: acpModel });
    const inflight = session.activeTurnId ? {
      user: session.inflightUser ?? "", steers: (session.inflightSteers ?? []).map((e) => e.text).filter(Boolean),
      assistant: session.inflightAssistant ?? "", todos: session.inflightTodoResult ?? "",
      tools: (session.inflightTools ?? []).slice(-12).map((t) => ({
        name: t.name, ...(t.context ? { context: t.context } : {}),
        ...(typeof t.ok === "boolean" ? { ok: t.ok } : {}), ...(t.error ? { error: t.error } : {}),
      })),
    } : undefined;
    const acpResult = await host.acpBridgeHost.runSideQuestion({
      sessionId: session.id,
      prompt: buildAcpSideQuestionPrompt({
        workspaceDir, transcript: forkedMessages.slice(0, forkedMessages.length - sideHistory.length), history: sideHistory, question, plain,
        ...(inflight ? { inflight } : {}),
      }),
      forkedPrompt: buildAcpForkedSideQuestionPrompt({ history: sideHistory, question, plain }),
      ...(acpModelForCall ? { model: acpModelForCall } : {}),
      onDelta: (delta) => emitBtw({ kind: "delta", delta, model: acpModel }),
      onTool: (tool) => emitBtw({ kind: "tool", model: acpModel, tool }),
    });
    const resultModel = acpResult.model || acpModel;
    return acpResult.ok
      ? finish(resultModel, acpResult.answer)
      : failWith(resultModel, acpResult.error || `${acpBinding.name} could not answer the side question.`, acpResult.answer);
  }

  const resolvedLlm = await resolveSideQuestionLlm(host, session, initialModel, Boolean(requestedModel), Boolean(configuredNativeModel));
  if (!resolvedLlm) {
    return failWith(initialModel, acpBinding?.connected
      ? `Side questions (/btw) run on a native Xerxes provider profile so they don't interrupt ${acpBinding.name}. Configure a provider with \`/provider\` (or pass \`/btw --model <model> <question>\`) to enable /btw alongside ${acpBinding.name}.`
      : "No model provider configured for side questions.", "");
  }
  const model = resolvedLlm.model;
  const registry = new ToolRegistry({ onDuplicateRegistration: () => undefined });
  const paths = new WorkspacePathResolver(workspaceDir, () => workspaceDir, [join(xerxesHome(), "tool-results")]);
  const [{ registerFileTools }, { registerFileOutlineTool }, { createAgentState }, { runTurn }, { closeLlmClient }] = await Promise.all([
    import("../tools/fileTools.js"), import("../tools/outlineTool.js"), import("../streaming/events.js"),
    import("../streaming/loop.js"), import("../llms/client.js"),
  ]);
  registerFileTools(registry, paths);
  registerFileOutlineTool(registry, paths);
  const readOnlyTools = registry.definitions().filter((tool) => SIDE_QUESTION_TOOLS.has(tool.function.name));
  const readOnlyExecutor: ToolExecutor = {
    execute: async (call, context, signal) => {
      if (!SIDE_QUESTION_TOOLS.has(call.function.name)) throw new Error(`Tool "${call.function.name}" is not permitted in a read-only side question.`);
      return registry.execute(call, context, signal);
    },
  };
  const state = createAgentState(forkedMessages);
  state.metadata.workspaceDir = workspaceDir;
  state.metadata.sideQuestion = true;
  const systemPrompt = [
    "You are answering an ephemeral side question (`/btw`) alongside an active Xerxes session.",
    `Workspace: ${workspaceDir}`, "Rules:",
    ...(googleWithheld ? [`- ${GOOGLE_SIDE_QUESTION_NOTICE}`] : []),
    "- You have read-only visibility into the session transcript so far and read-only file inspection tools (`ReadFile`, `GlobTool`, `GrepTool`, `FileOutlineTool`, `ListDir`).",
    "- Answer concisely, accurately, and directly in Markdown. Never claim to edit files or alter the main session.",
  ].join("\n");
  emitBtw({ kind: "begin", question, model });

  let answer = "", finalProviderError: string | undefined, terminalGuardText = "", stopReason: TurnStopReason | undefined;
  const activeToolMeta = new Map<string, { readonly name: string; readonly target: string }>();
  try {
    const request: TurnRequest = {
      agentId: "side-question", sessionId: `${sessionId || "ephemeral"}:btw:${requestId}`, model, state, systemPrompt,
      systemPromptRequestOnly: true, tools: readOnlyTools, userMessage: question, permissionMode: "accept-all", maxToolTurns: 6,
    };
    const dependencies: TurnDependencies = {
      llm: resolvedLlm.llm, toolExecutor: readOnlyExecutor,
      capabilities: (toolName, agentId, args) => registry.capabilities(toolName, agentId, args),
    };
    for await (const event of iterateAsDelegate("side-question", runTurn(request, dependencies))) {
      if (event.type === "provider_retry" && event.final && event.cause !== "reply_budget") {
        finalProviderError = event.error;
      } else if (event.type === "tool_start") {
        const tool = { name: event.call.function.name, target: sideQuestionToolTarget(event.call.function.arguments, workspaceDir) };
        activeToolMeta.set(event.call.id, tool);
        emitBtw({ kind: "tool", model, tool: { ...tool, status: "running" } });
      } else if (event.type === "tool_end") {
        const meta = activeToolMeta.get(event.result.toolCallId);
        const failed = event.result.permitted === false || /^(?:tool execution failed|error|exception|failed|denied)(?:\b|:)/i.test(event.result.result.trim());
        emitBtw({ kind: "tool", model, tool: { name: meta?.name ?? event.result.name, target: meta?.target ?? "", status: failed ? "error" : "done" } });
      } else if (event.type === "text" && event.text) {
        if (finalProviderError !== undefined) terminalGuardText += event.text;
        else { answer += event.text; emitBtw({ kind: "delta", delta: event.text, model }); }
      } else if (event.type === "turn_done") {
        stopReason = event.reason;
      }
    }
    const trimmedAnswer = answer.trim();
    if (stopReason !== undefined && FAILED_STOP_REASONS.has(stopReason)) {
      const errorText = finalProviderError?.trim() || stripErrorWrapper(terminalGuardText.trim()) ||
        (trimmedAnswer.startsWith("[Error:") ? stripErrorWrapper(trimmedAnswer) : "") || `Side question stopped (${stopReason}).`;
      return failWith(model, errorText, trimmedAnswer);
    }
    return finish(model, trimmedAnswer);
  } catch (error) {
    return failWith(model, errorMessage(error), answer.trim());
  } finally {
    if (resolvedLlm.owned) await closeLlmClient(resolvedLlm.llm).catch(() => undefined);
  }
}

export function drainPendingSwarmCoordinatorWake(host: DaemonServerHost, sessionKey: string): void {
  const ready = (): DaemonSession | undefined => {
    if (host.runtimeShutdown || host.stoppingGoalWakes || host.turnOwners.has(sessionKey)) return undefined;
    const s = host.runtime.sessionStatus(sessionKey);
    return s && !s.activeTurnId && s.status === "idle" && host.pendingSwarmCoordinatorWakes.has(s.id) && !host.swarmCoordinatorWakeInFlight.has(s.id) ? s : undefined;
  };
  if (!ready()) return;

  queueMicrotask(async () => {
    const live = ready();
    if (!live) return;
    const wake = host.pendingSwarmCoordinatorWakes.get(live.id)!;
    host.pendingSwarmCoordinatorWakes.delete(live.id);

    const manager = host.swarmHost?.peekManager(live.id), isWorkerError = wake.reason === "worker_error";
    if (!isWorkerError && manager && manager.coordinatorLastReadSeq() >= wake.wake_seq) return;
    const latestHead = manager ? manager.head() : wake.head;
    const lastRead = manager ? manager.coordinatorLastReadSeq() : wake.last_read_seq;
    const headLine = `[board] the latest message is #${latestHead} (you have read up to #${lastRead}).`;
    const [wakePrompt, displayText] = isWorkerError && wake.worker_error
      ? [
          `${headLine} ${wake.notice || (await import("../swarm/index.js")).formatWorkerErrorWakeNotice(wake.worker_error)}`,
          `Immortals worker error (@${wake.worker_error.member_name})`,
        ]
      : (() => {
          const sender = wake.message?.agent ?? "swarm", channel = wake.message?.channel ?? "main";
          return [
            `${headLine} New board message #${wake.wake_seq} from @${sender} in #${channel} addressed @coordinator. Call read_board with since:${lastRead} to inspect what arrived, act on completed deliverables or blockers, and wait for messages if workers remain active.`,
            `Immortals board #${wake.wake_seq} (@${sender})`,
          ];
        })();

    host.swarmCoordinatorWakeInFlight.add(live.id);
    const accepts = (conn: DaemonTransportConnection): boolean => host.runtime.sessionStatus(conn.activeSessionKey)?.id === live.id;
    const broadcast = (type: string, payload: JsonRpcPayload): void => host.broadcastEvent(type, payload, accepts, [...host.sessionObservers], live.cwd);
    const emitWake = (turnEvent: DaemonEvent): void =>
      broadcast(turnEvent.type, { ...turnEvent.payload, session_id: live.id, ...(turnEvent.type === "turn_begin" ? { origin: "agent" } : {}) });
    void host.submitTrackedTurn(sessionKey, wakePrompt, emitWake, undefined, { origin: "agent", displayText })
      .catch((error) => broadcast("notification", { level: "error", message: `Swarm coordinator wake failed: ${errorMessage(error)}`, session_id: live.id }))
      .finally(() => { host.swarmCoordinatorWakeInFlight.delete(live.id); drainPendingSwarmCoordinatorWake(host, sessionKey); });
  });
}
