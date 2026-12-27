// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AsyncLocalStorage } from "node:async_hooks";
import type { AcpElicitationQuestionSpec, AcpSessionBinding } from "../acp/externalAgents.js";
import type { ProfileStore, ProviderProfile } from "../bridge/profiles.js";
import type { LlmClient } from "../llms/client.js";
import type { MCPManager } from "../mcp/manager.js";
import type { McpSettingsStore } from "../mcp/settingsStore.js";
import type { JsonRpcPayload } from "../protocol/jsonRpc.js";
import type { VerifiedHubContext } from "../security/hubIdentityVerifier.js";
import type { ArtifactStore } from "../session/artifacts.js";
import type { SwarmCoordinatorWakeEvent } from "../swarm/index.js";
import type { JsonObject } from "../types/toolCalls.js";
import type { DaemonAcpBridgeHost } from "./acpBridgeHost.js";
import type { AgyBackgroundTaskSnapshot, AgyBrainBridge, AgyBrainLocation } from "./agyBrainBridge.js";
import type { TurnImage } from "./images.js";
import type { DaemonInteractionBoard } from "./interactions.js";
import type { RemoteProviderBindings } from "./remoteProviderBindings.js";
import type { DaemonEvent, DaemonRuntime, DaemonSession, SubmitTurnOptions } from "./runtime.js";
import type { AcpOutOfTurnWakeupState, AcpTurnTranscriptRecorder } from "./serverHelpers.js";
import type { DaemonSwarmHost } from "./swarmHost.js";
import type { DaemonTransportConnection } from "./transport.js";
import type { WorkspaceResources } from "./workspaceResources.js";

export interface PendingAcpQuestionEntry {
  readonly abort: () => void;
  readonly completeByAgent?: () => void;
  readonly elicitationId?: string;
  readonly mode?: "form" | "url";
  readonly resolve: (answers: Readonly<Record<string, string | readonly string[]>> | null) => void;
  readonly sessionId: string;
  readonly signal: AbortSignal | undefined;
  readonly specs: readonly AcpElicitationQuestionSpec[];
  readonly title: string;
  readonly toolCallId: string;
}

export interface SwarmTargetInfo {
  readonly session: DaemonSession | undefined;
  readonly id: string;
  readonly cwd: string;
  readonly model: string;
}

export interface AgySwarmContext {
  readonly binding: AcpSessionBinding;
  readonly liveConnected: boolean;
  readonly location: AgyBrainLocation;
  readonly modelDisplayMap: ReadonlyMap<string, string>;
}

export interface DaemonServerHost {
  readonly runtime: DaemonRuntime;
  readonly profileStore: ProfileStore;
  readonly projectDirectory: string | undefined;
  readonly acpBridgeHost: DaemonAcpBridgeHost;
  readonly agyBrainBridge: AgyBrainBridge;
  readonly artifactStore: ArtifactStore;
  readonly interactions: DaemonInteractionBoard;
  readonly hubContexts: AsyncLocalStorage<VerifiedHubContext>;
  readonly mcpManager: MCPManager | undefined;
  readonly mcpSettingsStore: McpSettingsStore | undefined;
  readonly remoteProviderBindings: RemoteProviderBindings | undefined;
  readonly sideQuestionClientFactory: ((model: string, profile: ProviderProfile | undefined) => LlmClient) | undefined;
  readonly runtimeShutdown: boolean;
  readonly stoppingGoalWakes: boolean;
  readonly swarmHost: DaemonSwarmHost | undefined;
  readonly acpApprovalOptionChoices: Map<string, string>;
  readonly acpBackgroundTasks: Map<string, Map<string, AgyBackgroundTaskSnapshot>>;
  readonly acpNonPermanentApprovals: Set<string>;
  readonly acpOutOfTurnWakeups: Map<string, AcpOutOfTurnWakeupState>;
  readonly activeAcpTurnRecorders: Map<string, AcpTurnTranscriptRecorder>;
  readonly approvalOwners: Map<string, DaemonTransportConnection>;
  readonly importingSessionIds: Set<string>;
  readonly localSuperagentConnections: WeakSet<DaemonTransportConnection>;
  readonly pendingAcpApprovalIds: Map<string, Set<string>>;
  readonly pendingAcpQuestions: Map<string, PendingAcpQuestionEntry>;
  readonly pendingInteractionFrames: Map<string, { owner: DaemonTransportConnection; sessionId?: string; type: string; payload: JsonRpcPayload }>;
  readonly pendingSwarmCoordinatorWakes: Map<string, SwarmCoordinatorWakeEvent>;
  readonly questionOwners: Map<string, DaemonTransportConnection>;
  readonly sessionObservers: Set<DaemonTransportConnection>;
  readonly startingAcpTurnSessions: Set<string>;
  readonly swarmCoordinatorWakeInFlight: Set<string>;
  readonly turnOwners: Map<string, DaemonTransportConnection>;
  readonly workspaceCatalog: Map<string, WorkspaceResources>;
  applyExternalSessionTitle(session: DaemonSession, rawTitle: string): void;
  boundLocalProvider(session: DaemonSession, model: string): LlmClient | undefined;
  broadcastEvent(type: string, payload: JsonRpcPayload, accepts?: (connection: DaemonTransportConnection) => boolean, observers?: readonly DaemonTransportConnection[], projectDirectory?: string): void;
  cancelQueuedSteers(key: string, reason: string): number;
  cancelTrackedTurn(sessionKey: string): boolean;
  collaborativeSubmit(input: { readonly connection: DaemonTransportConnection; readonly key: string; readonly text: string; readonly displayText: string; readonly images: readonly TurnImage[]; readonly submissionId: string | undefined; readonly submissionDigestOverride?: string; readonly ifBusy: "refuse" | "steer"; readonly hub?: VerifiedHubContext }): Promise<JsonRpcPayload>;
  contextLimit(model: string, session?: DaemonSession): number;
  createOutOfTurnAcpEmitter(session: DaemonSession): (event: DaemonEvent) => void;
  detectAgyArtifactId(session: DaemonSession, toolName: string, inputs: JsonObject, locations?: readonly { readonly path: string; readonly line?: number }[], diff?: { readonly path: string }, toolKind?: string): string | undefined;
  emit(connection: DaemonTransportConnection, type: string, payload: JsonRpcPayload): void;
  emitAcpStatus(sessionId: string, binding: AcpSessionBinding | null, workspaceDir: string): void;
  emitSessionAttention(session: DaemonSession | undefined, event: DaemonEvent): void;
  emitSlash(connection: DaemonTransportConnection, body: string, severity?: "error" | "info" | "warning"): void;
  emitStatus(connection: DaemonTransportConnection, session: DaemonSession, options?: { readonly scoped?: boolean }): void;
  ensureAgySwarmWatch(session: DaemonSession | undefined): void;
  ensureSwarmHost(): Promise<DaemonSwarmHost>;
  forwardSlashToExternalAcp(connection: DaemonTransportConnection, sessionKey: string, command: string, binding: AcpSessionBinding): JsonRpcPayload;
  hasPendingAcpInteraction(sessionId: string): boolean;
  interactionAudience(owner: DaemonTransportConnection | undefined, connection: DaemonTransportConnection): DaemonTransportConnection;
  isAntigravitySession(session: DaemonSession): boolean;
  /** Why an external agent may not start in the current run mode (Hybrid), or undefined. */
  externalAgentRefusal(agentId: string, cwd: string): Promise<string | undefined>;
  isHubOwnerHuman(hub: VerifiedHubContext | undefined): boolean;
  mcpStatusRecord(session?: DaemonSession): Record<string, unknown>;
  notifySessionStateChanged(sessionId: string): void;
  queueDurableSteer(input: { readonly session: DaemonSession; readonly text: string; readonly images: readonly TurnImage[]; readonly hub: VerifiedHubContext | undefined; readonly submissionId: string | undefined; readonly digest: string; readonly userAuthoredOverride?: boolean }): Promise<JsonRpcPayload>;
  recordAcpBackgroundToolCall(session: DaemonSession, toolCallId: string, toolName: string, inputs: JsonObject): void;
  recordAcpBackgroundToolResult(session: DaemonSession, toolCallId: string, toolName: string, inputs: JsonObject, output: string, failed: boolean): void;
  recordAcpToolTelemetry(session: DaemonSession, durationMs: number): void;
  refreshAcpRuntimeFeaturesForSession(sessionOrId: DaemonSession | string | undefined): AcpSessionBinding | null;
  refreshSkills(session: DaemonSession | undefined, options?: { readonly maxAgeMs?: number }): Promise<void>;
  resolveAgyBrainLocationForSession(session: DaemonSession | undefined): AgyBrainLocation | undefined;
  resolveAgySwarmContext(session: DaemonSession | undefined): AgySwarmContext | undefined;
  resolveSwarmTarget(connection: DaemonTransportConnection, params: JsonRpcPayload, openIfMissing: boolean): Promise<SwarmTargetInfo | undefined>;
  savedExternalAcpBinding(session: DaemonSession | undefined): AcpSessionBinding | undefined;
  scheduleSteerContinuation(key: string, emit: (event: DaemonEvent) => void, owner: DaemonTransportConnection | undefined): void;
  sessionBusy(key: string, session: DaemonSession | undefined): boolean;
  sessionById(id: string): DaemonSession | undefined;
  sessionWirePayload(session: DaemonSession, contextLimit: number, mcpStatus?: Record<string, unknown>, requestedHistory?: number, historySession?: DaemonSession): JsonRpcPayload;
  submitTrackedTurn(sessionKey: string, text: string, emit: (event: DaemonEvent) => void, owner: DaemonTransportConnection | undefined, options?: SubmitTurnOptions, alreadyAdmitted?: boolean, beforeLaunch?: () => Promise<void>): Promise<void>;
  touchAcpOutOfTurnWakeup(sessionId: string): void;
}
