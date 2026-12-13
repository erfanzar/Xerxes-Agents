// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type DataBoundaryMode = 'off' | 'private' | 'hybrid' | 'cloud'
export type DataTrust = 'local' | 'cloud'
export type OutboundApproval = 'off' | 'first' | 'every'
export type OutboundPurpose = 'turn' | 'subagent' | 'advisor' | 'title' | 'compaction' | 'helper'

export interface OutboundRequestSummary {
  readonly provider: string; readonly model: string; readonly trust: DataTrust; readonly purpose: OutboundPurpose
  readonly sessionId?: string; readonly agentId?: string; readonly text: string; readonly bytes: number
}

export type OutboundVerdict = { readonly allow: true; readonly decision: 'sent' | 'approved' } | { readonly allow: false; readonly reason: string }
export interface OutboundGate { check(request: OutboundRequestSummary, signal?: AbortSignal): Promise<OutboundVerdict> }

export interface DisclosureRecord {
  readonly at: string; readonly sessionId?: string; readonly agentId?: string
  readonly provider: string; readonly model: string; readonly trust: DataTrust; readonly purpose: OutboundPurpose
  readonly bytes: number; readonly digest: string; readonly decision: 'sent' | 'approved' | 'denied'; readonly reason?: string
}

export type DataBoundaryErrorCode = 'DATA_BOUNDARY_DENIED' | 'DATA_BOUNDARY_NO_LOCAL_ROUTE' | 'DATA_BOUNDARY_TIER_LOCKED' | 'DATA_BOUNDARY_READ_ONLY'

export class DataBoundaryError extends Error {
  readonly code: DataBoundaryErrorCode
  constructor(code: DataBoundaryErrorCode, message: string) {
    super(message)
    this.name = 'DataBoundaryError'
    this.code = code
  }
}
