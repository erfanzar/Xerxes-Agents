// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export type JsonRpcId = number | string
export type JsonRpcPayload = Record<string, unknown>
export interface JsonRpcRequest { readonly id: JsonRpcId; readonly jsonrpc: '2.0'; readonly method: string; readonly params: JsonRpcPayload }
export interface JsonRpcSuccess { readonly id: JsonRpcId; readonly jsonrpc: '2.0'; readonly result: JsonRpcPayload }
export interface JsonRpcFailure { readonly error: { readonly code: number; readonly message: string }; readonly id: JsonRpcId | null; readonly jsonrpc: '2.0' }
export interface DaemonEventFrame { readonly jsonrpc: '2.0'; readonly method: 'event'; readonly params: { readonly payload: JsonRpcPayload; readonly type: string } }

export class JsonRpcParseError extends Error {
  constructor(message: string) { super(message); this.name = 'JsonRpcParseError' }
}

export function parseJsonRpcRequest(line: string): JsonRpcRequest {
  let value: unknown
  try { value = JSON.parse(line) as unknown } catch { throw new JsonRpcParseError('Invalid JSON') }
  if (!isRecord(value) || value.jsonrpc !== '2.0' || typeof value.method !== 'string') throw new JsonRpcParseError('Invalid JSON-RPC request')
  if (typeof value.id !== 'string' && typeof value.id !== 'number') throw new JsonRpcParseError('JSON-RPC request id must be a string or number')
  return { jsonrpc: '2.0', id: value.id, method: value.method, params: isRecord(value.params) ? value.params : {} }
}

export const jsonRpcSuccess = (id: JsonRpcId, result: JsonRpcPayload): JsonRpcSuccess => ({ jsonrpc: '2.0', id, result })
export const jsonRpcFailure = (id: JsonRpcId | null, code: number, message: string): JsonRpcFailure => ({ jsonrpc: '2.0', id, error: { code, message } })
export const daemonEvent = (type: string, payload: JsonRpcPayload): DaemonEventFrame => ({ jsonrpc: '2.0', method: 'event', params: { type, payload } })
