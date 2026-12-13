// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import http from 'node:http'
import https from 'node:https'

export interface HubHttpRequest { readonly url: string; readonly headers: Readonly<Record<string, string>>; readonly body: string; readonly timeoutMs: number }
export interface HubHttpResponse { readonly status: number; readonly setCookies: readonly string[]; readonly body: string }
export type HubHttp = (request: HubHttpRequest) => Promise<HubHttpResponse>

const MAX_RESPONSE_BYTES = 256 * 1024

export const nodeHubHttp: HubHttp = request =>
  new Promise<HubHttpResponse>((resolve, reject) => {
    let url: URL
    try { url = new URL(request.url) } catch { reject(new Error('The Hub address is not a valid URL.')); return }
    const secure = url.protocol === 'https:'
    if (!secure && url.protocol !== 'http:') { reject(new Error('The Hub address must be http(s).')); return }
    let settled = false
    const done = (v: HubHttpResponse) => { if (!settled) { settled = true; resolve(v) } }
    const fail = (e: unknown) => { if (!settled) { settled = true; reject(e instanceof Error ? e : new Error(String(e))) } }
    const body = Buffer.from(request.body, 'utf8')
    const req = (secure ? https : http).request(url, {
      method: 'POST', agent: false, timeout: request.timeoutMs,
      headers: { accept: 'application/json', ...request.headers, 'content-length': String(body.length) },
    }, res => {
      const chunks: Buffer[] = []
      let size = 0
      res.on('data', (chunk: Buffer) => {
        size += chunk.length
        if (size > MAX_RESPONSE_BYTES) { res.destroy(new Error('The Hub answered with too much data.')); return }
        chunks.push(chunk)
      })
      res.on('error', fail)
      res.on('end', () => done({ status: res.statusCode ?? 0, setCookies: res.headers['set-cookie'] ?? [], body: Buffer.concat(chunks).toString('utf8') }))
      res.on('close', () => { if (!res.complete) fail(new Error('The Hub connection closed before the response finished.')) })
    })
    req.on('timeout', () => req.destroy(new Error('The Hub did not answer in time.')))
    req.on('error', fail)
    req.end(body)
  })
