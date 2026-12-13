// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, boundedInteger, numberValue, stringValue } from '../../core/parse.js'
import { requireSkillText, skillJsonArray, skillJsonObject, type SkillFetch, type SkillJsonObject } from '../http.js'

export type GoogleWorkspaceApi = 'calendar' | 'docs' | 'drive' | 'gmail' | 'people' | 'sheets'
export interface GoogleWorkspaceEndpoints {
  readonly calendar: string; readonly docs: string; readonly drive: string
  readonly gmail: string; readonly people: string; readonly sheets: string
}

export const GOOGLE_WORKSPACE_ENDPOINTS: GoogleWorkspaceEndpoints = {
  calendar: 'https://www.googleapis.com/calendar/v3/', docs: 'https://docs.googleapis.com/v1/',
  drive: 'https://www.googleapis.com/drive/v3/', gmail: 'https://gmail.googleapis.com/gmail/v1/',
  people: 'https://people.googleapis.com/v1/', sheets: 'https://sheets.googleapis.com/v4/',
}

export type GoogleQueryValue = boolean | number | string | readonly string[] | undefined
export interface GoogleWorkspaceRequest {
  readonly api: GoogleWorkspaceApi; readonly body?: unknown; readonly method?: 'DELETE' | 'GET' | 'PATCH' | 'POST' | 'PUT'
  readonly path: string; readonly query?: Readonly<Record<string, GoogleQueryValue>>; readonly signal?: AbortSignal
}
export interface GoogleWorkspaceAccessTokenProvider { accessToken(signal?: AbortSignal): Promise<string> }
export interface GoogleWorkspaceClientOptions {
  readonly endpoints?: Partial<GoogleWorkspaceEndpoints>; readonly fetchImplementation: SkillFetch
  readonly now?: () => Date; readonly tokenProvider: GoogleWorkspaceAccessTokenProvider
}
export interface GmailMessageSummary {
  readonly date: string; readonly from: string; readonly id: string; readonly labels: readonly string[]
  readonly snippet: string; readonly subject: string; readonly threadId: string; readonly to: string
}
export interface GmailMessage extends GmailMessageSummary { readonly body: string }
export interface GmailSendOptions {
  readonly body: string; readonly cc?: string; readonly from?: string; readonly html?: boolean
  readonly subject: string; readonly threadId?: string; readonly to: string
}
export interface GmailSendResult { readonly id: string; readonly status: 'sent'; readonly threadId: string }
export interface GmailLabel { readonly id: string; readonly name: string; readonly type: string }
export interface CalendarListOptions { readonly calendarId?: string; readonly end?: string; readonly maxResults?: number; readonly start?: string }
export interface GoogleCalendarEvent {
  readonly description: string; readonly end: string; readonly htmlLink: string; readonly id: string
  readonly location: string; readonly start: string; readonly status: string; readonly summary: string
}
export interface CalendarCreateOptions {
  readonly attendees?: readonly string[]; readonly calendarId?: string; readonly description?: string
  readonly end: string; readonly location?: string; readonly start: string; readonly summary: string
}
export interface CalendarCreateResult { readonly htmlLink: string; readonly id: string; readonly status: 'created'; readonly summary: string }
export interface GoogleDriveFile { readonly id: string; readonly mimeType: string; readonly modifiedTime: string; readonly name: string; readonly webViewLink: string }
export interface GoogleContact { readonly emails: readonly string[]; readonly name: string; readonly phones: readonly string[] }
export type GoogleSheetValues = readonly (readonly unknown[])[]
export interface GoogleSheetUpdateResult { readonly updatedCells: number; readonly updatedRange: string }
export interface GoogleDocument { readonly body: string; readonly documentId: string; readonly title: string }

export class GoogleWorkspaceApiError extends Error {
  readonly api: GoogleWorkspaceApi
  readonly operation: string
  readonly status: number | undefined
  constructor(api: GoogleWorkspaceApi, operation: string, message: string, options: { readonly cause?: unknown; readonly status?: number } = {}) {
    super(message, options); this.name = 'GoogleWorkspaceApiError'; this.api = api; this.operation = operation; this.status = options.status
  }
}

const ENCODER = new TextEncoder()
const HTTP_PROTO_RE = /^https?:$/
const TZ_SUFFIX_RE = /(?:Z|[+-]\d{2}:?\d{2})$/i
const CRLF_RE = /[\r\n]/
const BASE64URL_RE = /^[A-Za-z0-9_\-=\s]*$/

export class GoogleWorkspaceClient {
  private readonly endpoints: GoogleWorkspaceEndpoints
  private readonly fetchImplementation: SkillFetch
  private readonly now: () => Date
  private readonly tokenProvider: GoogleWorkspaceAccessTokenProvider

  constructor(options: GoogleWorkspaceClientOptions) {
    this.endpoints = normalizeEndpoints({ ...GOOGLE_WORKSPACE_ENDPOINTS, ...(options.endpoints ?? {}) })
    this.fetchImplementation = options.fetchImplementation
    this.now = options.now ?? (() => new Date())
    this.tokenProvider = options.tokenProvider
  }

  async request(req: GoogleWorkspaceRequest): Promise<SkillJsonObject> {
    const method = req.method ?? (req.body === undefined ? 'GET' : 'POST')
    const fail = (msg: string, opts?: { readonly cause?: unknown; readonly status?: number }) => new GoogleWorkspaceApiError(req.api, method, msg, opts)
    const url = googleWorkspaceRequestUrl(this.endpoints[req.api], req.path, req.query)
    const accessToken = await this.tokenProvider.accessToken(req.signal)
    if (!accessToken.trim()) throw fail('Google access-token provider returned an empty token')
    const headers: Record<string, string> = { Accept: 'application/json', Authorization: `Bearer ${accessToken}` }
    const init: RequestInit = { headers, method, ...(req.signal === undefined ? {} : { signal: req.signal }) }
    if (req.body !== undefined) { headers['Content-Type'] = 'application/json'; init.body = JSON.stringify(req.body) }

    let response: Response
    try { response = await this.fetchImplementation(url, init) } catch (cause) { throw fail('Google Workspace API request failed', { cause }) }
    if (!response.ok) throw fail(`Google Workspace API request failed with HTTP ${response.status}`, { status: response.status })
    let text: string
    try { text = await response.text() } catch (cause) { throw fail('Google Workspace API response could not be read', { cause }) }
    if (!text.trim()) return {}
    try { return skillJsonObject(JSON.parse(text) as unknown, 'Google Workspace API response') }
    catch (cause) { throw fail('Google Workspace API response was not valid JSON', { cause }) }
  }

  async gmailSearch(query: string, options: { readonly maxResults?: number; readonly signal?: AbortSignal } = {}): Promise<readonly GmailMessageSummary[]> {
    const res = await this.call('gmail', 'users/me/messages', {
      query: { maxResults: boundedCount(options.maxResults, 10, 'maxResults'), q: requireSkillText(query, 'query') }, signal: options.signal,
    })
    const summaries: GmailMessageSummary[] = []
    for (const rec of records(res.messages, 'Gmail message list')) {
      const msg = await this.call('gmail', gmailMsgPath(requiredText(rec.id, 'Gmail message id')), {
        query: { format: 'metadata', metadataHeaders: ['From', 'To', 'Subject', 'Date'] }, signal: options.signal,
      })
      summaries.push(gmailMessage(msg, false))
    }
    return summaries
  }

  async gmailGet(messageId: string, signal?: AbortSignal): Promise<GmailMessage> {
    return gmailMessage(await this.call('gmail', gmailMsgPath(messageId), { query: { format: 'full' }, signal }), true)
  }

  async gmailSend(options: GmailSendOptions, signal?: AbortSignal): Promise<GmailSendResult> {
    const threadId = options.threadId === undefined ? undefined : requireSkillText(options.threadId, 'threadId')
    return this.sendGmailRaw(encodeGmailMessage(options), threadId, signal)
  }

  async gmailReply(messageId: string, options: { readonly body: string; readonly from?: string }, signal?: AbortSignal): Promise<GmailSendResult> {
    const orig = await this.call('gmail', gmailMsgPath(messageId), { query: { format: 'metadata', metadataHeaders: ['From', 'Subject', 'Message-ID'] }, signal })
    const headers = gmailHeaderMap(orig), replyTo = headers.get('from')
    if (!replyTo) throw new GoogleWorkspaceApiError('gmail', 'GET', 'Gmail reply source message did not include a From header')
    const subject = headers.get('subject') ?? '', ref = headers.get('message-id')
    const raw = encodeGmailMessage({
      body: options.body, ...(options.from === undefined ? {} : { from: options.from }),
      ...(ref === undefined ? {} : { references: ref }), subject: /^re:/i.test(subject) ? subject : `Re: ${subject}`, to: replyTo,
    })
    return this.sendGmailRaw(raw, requiredText(orig.threadId, 'Gmail source threadId'), signal)
  }

  async gmailLabels(signal?: AbortSignal): Promise<readonly GmailLabel[]> {
    const res = await this.call('gmail', 'users/me/labels', { signal })
    return records(res.labels, 'Gmail labels').map(l => ({ id: requiredText(l.id, 'Gmail label id'), name: requiredText(l.name, 'Gmail label name'), type: stringValue(l.type) }))
  }

  async gmailModify(
    messageId: string, options: { readonly addLabelIds?: readonly string[]; readonly removeLabelIds?: readonly string[] }, signal?: AbortSignal,
  ): Promise<{ readonly id: string; readonly labels: readonly string[] }> {
    const addLabelIds = optionalIdList(options.addLabelIds, 'addLabelIds'), removeLabelIds = optionalIdList(options.removeLabelIds, 'removeLabelIds')
    if (!addLabelIds.length && !removeLabelIds.length) throw new TypeError('provide at least one Gmail label to add or remove')
    const res = await this.call('gmail', `${gmailMsgPath(messageId)}/modify`, {
      body: { ...(addLabelIds.length ? { addLabelIds } : {}), ...(removeLabelIds.length ? { removeLabelIds } : {}) }, method: 'POST', signal,
    })
    return { id: requiredText(res.id, 'Gmail message id'), labels: strings(res.labelIds, 'Gmail labelIds') }
  }

  async calendarList(options: CalendarListOptions = {}, signal?: AbortSignal): Promise<readonly GoogleCalendarEvent[]> {
    const start = withGoogleTimezone(options.start ?? this.now().toISOString())
    const end = withGoogleTimezone(options.end ?? new Date(this.now().getTime() + 7 * 86_400_000).toISOString())
    const res = await this.call('calendar', calendarEventsPath(options.calendarId), {
      query: { maxResults: boundedCount(options.maxResults, 25, 'maxResults'), orderBy: 'startTime', singleEvents: true, timeMax: end, timeMin: start }, signal,
    })
    return records(res.items, 'Google Calendar events').map(calendarEvent)
  }

  async calendarCreate(options: CalendarCreateOptions, signal?: AbortSignal): Promise<CalendarCreateResult> {
    const attendees = optionalIdList(options.attendees, 'attendees')
    const res = await this.call('calendar', calendarEventsPath(options.calendarId), {
      body: {
        ...(attendees.length ? { attendees: attendees.map(email => ({ email })) } : {}),
        ...(options.description === undefined ? {} : { description: requireSkillText(options.description, 'description') }),
        end: { dateTime: withGoogleTimezone(options.end) },
        ...(options.location === undefined ? {} : { location: requireSkillText(options.location, 'location') }),
        start: { dateTime: withGoogleTimezone(options.start) }, summary: requireSkillText(options.summary, 'summary'),
      },
      method: 'POST', signal,
    })
    return { htmlLink: stringValue(res.htmlLink), id: requiredText(res.id, 'Calendar event id'), status: 'created', summary: stringValue(res.summary) }
  }

  async calendarDelete(eventId: string, options: { readonly calendarId?: string } = {}, signal?: AbortSignal): Promise<{ readonly eventId: string; readonly status: 'deleted' }> {
    const normalizedEventId = requireSkillText(eventId, 'eventId')
    await this.call('calendar', `${calendarEventsPath(options.calendarId)}/${pathSegment(normalizedEventId, 'eventId')}`, { method: 'DELETE', signal })
    return { eventId: normalizedEventId, status: 'deleted' }
  }

  async driveSearch(query: string, options: { readonly maxResults?: number; readonly rawQuery?: boolean; readonly signal?: AbortSignal } = {}): Promise<readonly GoogleDriveFile[]> {
    const rawQuery = requireSkillText(query, 'query')
    const res = await this.call('drive', 'files', {
      query: {
        fields: 'files(id,name,mimeType,modifiedTime,webViewLink)', pageSize: boundedCount(options.maxResults, 10, 'maxResults'),
        q: options.rawQuery === true ? rawQuery : `fullText contains '${rawQuery.replaceAll('\\', '\\\\').replaceAll("'", "\\'")}'`,
      },
      signal: options.signal,
    })
    return records(res.files, 'Google Drive files').map(f => ({
      id: requiredText(f.id, 'Drive file id'), mimeType: stringValue(f.mimeType), modifiedTime: stringValue(f.modifiedTime),
      name: requiredText(f.name, 'Drive file name'), webViewLink: stringValue(f.webViewLink),
    }))
  }

  async contactsList(options: { readonly pageSize?: number; readonly signal?: AbortSignal } = {}): Promise<readonly GoogleContact[]> {
    const res = await this.call('people', 'people/me/connections', {
      query: { pageSize: boundedCount(options.pageSize, 50, 'pageSize'), personFields: 'names,emailAddresses,phoneNumbers' }, signal: options.signal,
    })
    return records(res.connections, 'People connections').map(c => ({
      emails: records(c.emailAddresses, 'People email addresses').map(v => stringValue(v.value)).filter(Boolean),
      name: stringValue(records(c.names, 'People names')[0]?.displayName),
      phones: records(c.phoneNumbers, 'People phone numbers').map(v => stringValue(v.value)).filter(Boolean),
    }))
  }

  async sheetsGet(spreadsheetId: string, range: string, signal?: AbortSignal): Promise<GoogleSheetValues> {
    const res = await this.call('sheets', sheetRangePath(spreadsheetId, range), { signal })
    return res.values === undefined ? [] : skillJsonArray(res.values, 'Google Sheets values').map((r, i) => [...skillJsonArray(r, `Google Sheets values row ${i}`)])
  }

  async sheetsUpdate(spreadsheetId: string, range: string, values: GoogleSheetValues, signal?: AbortSignal): Promise<GoogleSheetUpdateResult> {
    const res = await this.call('sheets', sheetRangePath(spreadsheetId, range), {
      body: { values: normalizeSheetValues(values) }, method: 'PUT', query: { valueInputOption: 'USER_ENTERED' }, signal,
    })
    return { updatedCells: numberValue(res.updatedCells), updatedRange: stringValue(res.updatedRange) }
  }

  async sheetsAppend(spreadsheetId: string, range: string, values: GoogleSheetValues, signal?: AbortSignal): Promise<{ readonly updatedCells: number }> {
    const res = await this.call('sheets', sheetRangePath(spreadsheetId, range, ':append'), {
      body: { values: normalizeSheetValues(values) }, method: 'POST', query: { insertDataOption: 'INSERT_ROWS', valueInputOption: 'USER_ENTERED' }, signal,
    })
    return { updatedCells: numberValue(asRecord(res.updates)?.updatedCells) }
  }

  async docsGet(documentId: string, signal?: AbortSignal): Promise<GoogleDocument> {
    const res = await this.call('docs', `documents/${pathSegment(documentId, 'documentId')}`, { signal })
    return { body: extractGoogleDocumentText(res), documentId: stringValue(res.documentId) || requireSkillText(documentId, 'documentId'), title: stringValue(res.title) }
  }

  private call(
    api: GoogleWorkspaceApi, path: string,
    opts: { readonly body?: unknown; readonly method?: GoogleWorkspaceRequest['method']; readonly query?: Readonly<Record<string, GoogleQueryValue>>; readonly signal?: AbortSignal | undefined } = {},
  ): Promise<SkillJsonObject> {
    return this.request({
      api, path, ...(opts.body === undefined ? {} : { body: opts.body }), ...(opts.method === undefined ? {} : { method: opts.method }),
      ...(opts.query === undefined ? {} : { query: opts.query }), ...(opts.signal === undefined ? {} : { signal: opts.signal }),
    })
  }

  private async sendGmailRaw(encoded: Uint8Array, threadId: string | undefined, signal?: AbortSignal): Promise<GmailSendResult> {
    const res = await this.call('gmail', 'users/me/messages/send', {
      body: { raw: Buffer.from(encoded).toString('base64url'), ...(threadId === undefined ? {} : { threadId }) }, method: 'POST', signal,
    })
    return { id: requiredText(res.id, 'Gmail sent message id'), status: 'sent', threadId: stringValue(res.threadId) }
  }
}

export function googleWorkspaceRequestUrl(endpoint: string, path: string, query?: Readonly<Record<string, GoogleQueryValue>>): URL {
  const base = new URL(normalizedEndpoint(endpoint))
  const rel = requireSkillText(path, 'Google API path')
  const invalid = () => new TypeError('Google API path must be a relative path without query strings or traversal')
  if (rel.startsWith('/') || rel.includes('\\') || rel.includes('://') || rel.includes('?') || rel.includes('#') || rel.split('/').some(p => p === '.' || p === '..')) {
    throw invalid()
  }
  const url = new URL(rel, base)
  if (url.origin !== base.origin || !url.pathname.startsWith(base.pathname) || hasDecodedDotTraversal(url.pathname)) throw invalid()
  if (query !== undefined) {
    for (const [key, value] of Object.entries(query)) {
      if (value === undefined) continue
      const qk = requireSkillText(key, 'Google API query key')
      if (Array.isArray(value)) for (const item of value) url.searchParams.append(qk, requireSkillText(item, `Google API query ${qk}`))
      else url.searchParams.set(qk, String(value))
    }
  }
  return url
}

export function withGoogleTimezone(value: string): string {
  const text = requireSkillText(value, 'datetime')
  return !text.includes('T') || TZ_SUFFIX_RE.test(text) ? text : `${text}Z`
}

function normalizeEndpoints(endpoints: GoogleWorkspaceEndpoints): GoogleWorkspaceEndpoints {
  const out = {} as Record<GoogleWorkspaceApi, string>
  for (const key of Object.keys(GOOGLE_WORKSPACE_ENDPOINTS) as GoogleWorkspaceApi[]) out[key] = normalizedEndpoint(endpoints[key])
  return out
}

function normalizedEndpoint(value: string): string {
  let url: URL
  try { url = new URL(requireSkillText(value, 'Google API endpoint')) }
  catch (error) { throw new TypeError(`Google API endpoint must be an absolute URL: ${String(error)}`) }
  if (!HTTP_PROTO_RE.test(url.protocol)) throw new TypeError('Google API endpoint must use HTTP or HTTPS')
  if (!url.pathname.endsWith('/')) url.pathname = `${url.pathname}/`
  return url.toString()
}

function hasDecodedDotTraversal(pathname: string): boolean {
  for (const segment of pathname.split('/')) {
    try { const d = decodeURIComponent(segment); if (d === '.' || d === '..' || d.includes('/') || d.includes('\\')) return true }
    catch { return true }
  }
  return false
}

const pathSegment = (value: string, name: string): string => encodeURIComponent(requireSkillText(value, name))
const gmailMsgPath = (id: string): string => `users/me/messages/${pathSegment(id, 'messageId')}`
const calendarEventsPath = (calendarId?: string): string => `calendars/${pathSegment(calendarId ?? 'primary', 'calendarId')}/events`
const sheetRangePath = (id: string, range: string, suffix = ''): string => `spreadsheets/${pathSegment(id, 'spreadsheetId')}/values/${pathSegment(range, 'range')}${suffix}`

function gmailMessage(value: SkillJsonObject, includeBody: boolean): GmailMessage {
  const headers = gmailHeaderMap(value)
  return {
    body: includeBody ? extractGmailBody(asRecord(value.payload)) : '',
    date: headers.get('date') ?? '', from: headers.get('from') ?? '',
    id: requiredText(value.id, 'Gmail message id'), labels: strings(value.labelIds, 'Gmail labelIds'),
    snippet: stringValue(value.snippet), subject: headers.get('subject') ?? '',
    threadId: requiredText(value.threadId, 'Gmail threadId'), to: headers.get('to') ?? '',
  }
}

function gmailHeaderMap(message: SkillJsonObject): Map<string, string> {
  const result = new Map<string, string>()
  for (const h of records(asRecord(message.payload)?.headers, 'Gmail headers')) {
    const name = stringValue(h.name)
    if (name) result.set(name.toLowerCase(), stringValue(h.value))
  }
  return result
}

function extractGmailBody(payload: SkillJsonObject | undefined): string {
  if (!payload) return ''
  let plain: string | undefined, html: string | undefined
  const walk = (part: SkillJsonObject): boolean => {
    const data = asRecord(part.body)?.data, mime = stringValue(part.mimeType)
    if (typeof data === 'string' && data) {
      if (mime === 'text/plain') { plain = data; return true }
      if (mime === 'text/html' && html === undefined) html = data
    }
    for (const child of records(part.parts, 'Gmail MIME parts')) if (walk(child)) return true
    return false
  }
  walk(payload)
  const chosen = plain ?? html
  if (!chosen || !BASE64URL_RE.test(chosen)) return ''
  try { return Buffer.from(chosen.replace(/\s+/g, ''), 'base64url').toString('utf8') } catch { return '' }
}

function encodeGmailMessage(options: GmailSendOptions & { readonly references?: string }): Uint8Array {
  const headers = [
    'MIME-Version: 1.0', `To: ${headerValue(options.to, 'to')}`, `Subject: ${headerValue(options.subject, 'subject')}`,
    `Content-Type: ${options.html === true ? 'text/html' : 'text/plain'}; charset=UTF-8`, 'Content-Transfer-Encoding: 8bit',
  ]
  if (options.cc !== undefined) headers.push(`Cc: ${headerValue(options.cc, 'cc')}`)
  if (options.from !== undefined) headers.push(`From: ${headerValue(options.from, 'from')}`)
  if (options.references !== undefined) { const ref = headerValue(options.references, 'references'); headers.push(`In-Reply-To: ${ref}`, `References: ${ref}`) }
  if (typeof options.body !== 'string') throw new TypeError('body must be a string')
  return ENCODER.encode(`${headers.join('\r\n')}\r\n\r\n${options.body}`)
}

function headerValue(value: string, name: string): string {
  const text = requireSkillText(value, name)
  if (CRLF_RE.test(text)) throw new TypeError(`${name} must not contain newline characters`)
  return text
}

function calendarEvent(event: SkillJsonObject): GoogleCalendarEvent {
  const start = asRecord(event.start), end = asRecord(event.end)
  return {
    description: stringValue(event.description), end: stringValue(end?.dateTime) || stringValue(end?.date),
    htmlLink: stringValue(event.htmlLink), id: requiredText(event.id, 'Calendar event id'),
    location: stringValue(event.location), start: stringValue(start?.dateTime) || stringValue(start?.date),
    status: stringValue(event.status), summary: stringValue(event.summary) || '(no title)',
  }
}

function extractGoogleDocumentText(document: SkillJsonObject): string {
  const text: string[] = []
  for (const c of records(asRecord(document.body)?.content, 'Google Document body content')) {
    for (const el of records(asRecord(c.paragraph)?.elements, 'Google Document paragraph elements')) {
      const value = stringValue(asRecord(el.textRun)?.content)
      if (value) text.push(value)
    }
  }
  return text.join('')
}

function normalizeSheetValues(value: GoogleSheetValues): unknown[][] {
  if (!Array.isArray(value)) throw new TypeError('Google Sheet values must be an array of rows')
  return value.map((row, i) => { if (!Array.isArray(row)) throw new TypeError(`Google Sheet row ${i} must be an array`); return [...row] })
}

const boundedCount = (value: number | undefined, fallback: number, name: string): number => boundedInteger(value, fallback, name, 1, 1_000)
const optionalIdList = (value: readonly string[] | undefined, name: string): string[] => (value ?? []).map(item => requireSkillText(item, name))
const records = (value: unknown, context: string): SkillJsonObject[] =>
  value === undefined || value === null ? [] : skillJsonArray(value, context).map((item, i) => skillJsonObject(item, `${context} item ${i}`))
const strings = (value: unknown, context: string): string[] =>
  value === undefined || value === null ? [] : skillJsonArray(value, context).map((item, i) => requiredText(item, `${context} item ${i}`))
const requiredText = (value: unknown, name: string): string => requireSkillText(typeof value === 'string' ? value : '', name)
