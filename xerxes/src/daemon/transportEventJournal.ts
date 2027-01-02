// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto';
import { mkdir, open, readdir, rename, rm, type FileHandle } from 'node:fs/promises';
import { join } from 'node:path';
import { redactPayload } from '../security/redact.js';
import type { JsonRpcPayload } from '../protocol/jsonRpc.js';
import { resolveProjectDirectory } from './paths.js';

export interface TransportEvent {
  readonly event_id: string;
  readonly sequence: number;
  readonly cursor: string;
  readonly runtime_id: string;
  readonly instance_id: string;
  readonly project_dir: string;
  readonly session_id?: string;
  readonly type: string;
  readonly payload: JsonRpcPayload;
  readonly occurred_at: string;
}
export interface CompactTransportEvent {
  readonly event_id: string;
  readonly sequence: number;
  readonly cursor: string;
  readonly runtime_id: string;
  readonly instance_id: string;
  readonly type: string;
  readonly payload: JsonRpcPayload;
  readonly truncated: true;
  readonly original_bytes: number;
}
export type WireTransportEvent = TransportEvent | CompactTransportEvent;
export type EventGapReason = 'retention' | 'stream_replaced' | 'journal_unavailable';
export interface JournalInput {
  readonly project_dir: string;
  readonly session_id?: string;
  readonly type: string;
  readonly payload: JsonRpcPayload;
}
export interface TransportEventJournalOptions {
  readonly directory: string;
  readonly maxBytes?: number;
  readonly maxAgeMs?: number;
  readonly segmentBytes?: number;
  readonly maxPendingBytes?: number;
  /** Default: none (OS write completion). batch additionally fsyncs before delivery. */
  readonly fsync?: 'none' | 'batch';
  readonly now?: () => number;
  /** Fault-injection seam, before the native append; never a replacement storage backend. */
  readonly beforeWrite?: () => void | Promise<void>;
}
interface StoredEntry { event: TransportEvent; bytes: number; readonly occurredAtMs: number }
interface LiveImages { readonly entry: StoredEntry; readonly saved: TransportEvent; readonly savedBytes: number }
interface Segment { path: string; bytes: number; entries: StoredEntry[]; maxOccurredAtMs: number }
interface Pending { readonly entry: StoredEntry; readonly line: string; readonly lineBytes: number; readonly deliver: () => void }
export interface JournalPage {
  events: WireTransportEvent[];
  next_cursor: string;
  has_more: boolean;
  watermark: string;
  oldest_cursor: string;
  reset_required: boolean;
  reason?: EventGapReason;
}

export const EVENT_BATCH_BYTES = 256 * 1024;
export const EVENT_HARD_BYTES = 1024 * 1024;
export const eventBytes = (value: unknown): number => Buffer.byteLength(JSON.stringify(value));

/** How many recent events keep their pictures in memory for live readers. */
const MAX_LIVE_IMAGE_EVENTS = 16;
const DELTA_FLUSH_MS = 12;
const IDENTITY_FLUSH_MS = 5_000;
const IDENTITY_FLUSH_EVENTS = 10_000;
const SAFE_DELTA_KEYS = new Set(['text', 'think', 'session_id', 'turn_id', 'chunk', 'delta', 'index', 'agent_id', 'subagent_id']);
const MAYBE_SENSITIVE_TEXT = /(?:api[_-]?key|sk-|authorization:|password|eyJ|AKIA|ghp_|@|\+\d|\d{3}\)?[\s.-]?\d{3})/i;

function fastRedactPayload(payload: JsonRpcPayload): JsonRpcPayload {
  for (const key in payload) {
    if (!Object.prototype.hasOwnProperty.call(payload, key)) continue;
    if (!SAFE_DELTA_KEYS.has(key)) {
      const redacted = redactPayload(payload);
      return isRecord(redacted) ? redacted : {};
    }
    const value = payload[key];
    if (typeof value === 'string') {
      if (MAYBE_SENSITIVE_TEXT.test(value)) {
        const redacted = redactPayload(payload);
        return isRecord(redacted) ? redacted : {};
      }
    } else if (value !== null && value !== undefined && typeof value !== 'number' && typeof value !== 'boolean') {
      const redacted = redactPayload(payload);
      return isRecord(redacted) ? redacted : {};
    }
  }
  return payload;
}

/** Pictures are private: the transcript holds the only saved copy, so the event file keeps just their count. */
function withoutImages(payload: JsonRpcPayload): JsonRpcPayload {
  const { images, attachments } = payload;
  const pictures = Array.isArray(images) && images.some(url => typeof url === 'string' && url.startsWith('data:image/'));
  const kept = Array.isArray(attachments) ? attachments.map((item: unknown) => isRecord(item) ? withoutImages(item) : item) : undefined;
  const changed = kept !== undefined && Array.isArray(attachments) && kept.some((item, i) => item !== attachments[i]);
  if (!pictures && !changed) return payload;
  const rest: JsonRpcPayload = { ...payload, ...(changed ? { attachments: kept } : {}) };
  if (pictures) delete rest.images;
  return rest;
}

/** One writer per daemon state root. All I/O is asynchronous, and token deltas batch cleanly. */
export class TransportEventJournal {
  streamId: string = randomUUID();
  runtimeId: string = randomUUID();
  readonly instanceId = randomUUID();
  available = false;
  private started = false;
  private closed = false;
  private committed = 0;
  private assigned = 0;
  private identitySequence = 0;
  private lastIdentitySaveAt = 0;
  private lastOccurredAt = 0;
  private lastIsoStr = '';
  private totalBytes = 0;
  private segments: Segment[] = [];
  private file: FileHandle | undefined;
  private readonly liveImages: LiveImages[] = [];
  private pending: Pending[] = [];
  private pendingBytes = 0;
  private readonly projectPaths = new Map<string, string>();
  private flushMode: 'none' | 'timer' | 'microtask' = 'none';
  private flushTimer: ReturnType<typeof setTimeout> | undefined;
  private inflightTail = 0;
  private tail: Promise<void> = Promise.resolve();
  private readonly listeners = new Set<(events: readonly TransportEvent[] | undefined) => void>();
  private readonly maxBytes: number;
  private readonly maxAgeMs: number;
  private readonly segmentBytes: number;
  private readonly maxPendingBytes: number;
  private readonly maxEventBytes: number;
  private readonly now: () => number;
  private maintenance: ReturnType<typeof setInterval> | undefined;

  constructor(private readonly options: TransportEventJournalOptions) {
    this.maxBytes = positive(options.maxBytes, 64 * 1024 * 1024);
    this.maxAgeMs = positive(options.maxAgeMs, 7 * 24 * 60 * 60 * 1000);
    this.segmentBytes = Math.min(this.maxBytes, positive(options.segmentBytes, EVENT_HARD_BYTES));
    this.maxPendingBytes = positive(options.maxPendingBytes, 4 * EVENT_HARD_BYTES);
    this.maxEventBytes = Math.min(this.maxBytes, EVENT_HARD_BYTES) - 128;
    this.now = options.now ?? Date.now;
  }
  get sequence(): number { return this.committed; }
  get hasPending(): boolean { return this.pending.length > 0 || this.inflightTail > 0; }
  cursor(sequence = this.committed): string { return `${this.streamId}:${sequence}`; }
  get watermark(): string { return this.cursor(); }
  get oldestCursor(): string {
    const first = this.firstRetainedSequence();
    return this.cursor(first !== undefined ? first - 1 : this.committed);
  }
  listen(listener: (events: readonly TransportEvent[] | undefined) => void): () => void {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  }
  async start(): Promise<void> {
    if (this.started) return;
    this.started = true;
    try {
      await mkdir(this.options.directory, { recursive: true, mode: 0o700 });
      const identityPath = join(this.options.directory, 'identity.json');
      const paths = (await readdir(this.options.directory)).filter(p => /^events-\d+-[\w-]+\.jsonl$/.test(p)).sort();
      if (await Bun.file(identityPath).exists()) {
        const identity: unknown = await Bun.file(identityPath).json();
        if (!isRecord(identity) || !isUuid(identity.stream_id) || !isUuid(identity.runtime_id)
          || !Number.isSafeInteger(identity.sequence) || Number(identity.sequence) < 0) throw new Error('Invalid event stream identity');
        this.streamId = identity.stream_id;
        this.runtimeId = identity.runtime_id;
        this.committed = Number(identity.sequence);
        this.identitySequence = this.committed;
        this.lastIdentitySaveAt = this.now();
      } else {
        if (paths.length) throw new Error('Event journal identity missing; refusing an invented replay');
        await this.saveIdentity();
      }
      // Replay needs one unbroken run that ends at the newest event. Older damage only shortens that run.
      let previous = 0;
      let damaged = false;
      let lostNewest = false;
      for (const name of paths) {
        const path = join(this.options.directory, name);
        const text = await Bun.file(path).text();
        const lines = text.split('\n');
        lines.pop(); // An incomplete final append was never acknowledged; abandon that tail.
        let entries: StoredEntry[] = [];
        let maxAt = 0;
        for (const line of lines) {
          const value = this.savedEvent(line);
          lostNewest = value === undefined;
          if (!value || (previous !== 0 && value.sequence !== previous + 1)) {
            damaged = true;
            this.forgetSavedEvents();
            entries = [];
            maxAt = 0;
          }
          if (!value) { previous = 0; continue; }
          const at = Date.parse(value.occurred_at);
          previous = value.sequence;
          entries.push({ event: value, bytes: Buffer.byteLength(line), occurredAtMs: at });
          if (at > maxAt) maxAt = at;
          if (at > this.lastOccurredAt) { this.lastOccurredAt = at; this.lastIsoStr = value.occurred_at; }
          if (value.sequence > this.committed) this.committed = value.sequence;
        }
        const segBytes = Buffer.byteLength(text);
        this.segments.push({ path, bytes: segBytes, entries, maxOccurredAtMs: maxAt });
        this.totalBytes += segBytes;
      }
      if (lostNewest || (previous !== 0 && previous < this.committed)) {
        // Readers may hold cursors for the lost events, so those positions must never name new ones.
        damaged = true;
        this.forgetSavedEvents();
        this.streamId = randomUUID();
        await this.saveIdentity();
      }
      if (damaged) console.warn('Daemon event journal had damaged saved events; they were dropped and readers will see a gap.');
      this.assigned = this.committed;
      await this.prune();
      this.available = true;
      this.maintenance = setInterval(() => {
        this.tail = this.tail.then(() => this.prune()).catch(error => this.fail(error));
      }, Math.min(this.maxAgeMs, 60_000));
      this.maintenance.unref();
    } catch (error) { this.fail(error); }
  }
  private savedEvent(line: string): TransportEvent | undefined {
    let value: unknown;
    try { value = JSON.parse(line); } catch { return undefined; }
    return validEvent(value) && value.runtime_id === this.runtimeId && value.cursor === this.cursor(value.sequence)
      && value.event_id === value.cursor ? value : undefined;
  }
  /** Empties the loaded segments, so the next prune deletes their files. */
  private forgetSavedEvents(): void {
    for (const segment of this.segments) { segment.entries = []; segment.maxOccurredAtMs = 0; }
  }
  /** Ordered legacy-only delivery for credential-bearing UI responses. Never persisted. */
  deliverPrivate(deliver: () => void): void {
    if (this.flushMode !== 'none') this.scheduleFlush();
    this.inflightTail++;
    this.tail = this.tail.then(() => { deliver(); }).catch(error => { console.error('Daemon private event delivery failed:', error); }).finally(() => { this.inflightTail--; });
  }
  append(input: JournalInput, deliver: () => void = () => undefined): void {
    // Private desktop/provider transport requests have separate authority and never enter replay.
    if (input.type.startsWith('provider.') || input.type === 'event_batch' || input.type === 'event_gap') { deliver(); return; }
    if (!this.available || this.closed) {
      if (this.flushMode !== 'none') this.scheduleFlush();
      this.inflightTail++;
      this.tail = this.tail.then(() => { deliver(); }).catch(error => { console.error('Daemon event delivery failed:', error); }).finally(() => { this.inflightTail--; });
      return;
    }
    if (this.assigned >= Number.MAX_SAFE_INTEGER) {
      this.fail(new Error('Event stream sequence exhausted'));
      this.deliverPrivate(deliver);
      return;
    }
    const payload = fastRedactPayload(input.payload);
    let project = this.projectPaths.get(input.project_dir);
    if (!project) {
      project = resolveProjectDirectory(input.project_dir);
      if (this.projectPaths.size >= 1000) this.projectPaths.clear();
      this.projectPaths.set(input.project_dir, project);
    }
    const ts = this.now();
    if (ts > this.lastOccurredAt || !this.lastIsoStr) {
      this.lastOccurredAt = Math.max(this.lastOccurredAt, ts);
      this.lastIsoStr = new Date(this.lastOccurredAt).toISOString();
    }
    const sequence = ++this.assigned;
    const cursor = `${this.streamId}:${sequence}`;
    const event: TransportEvent = {
      event_id: cursor, sequence, cursor,
      runtime_id: this.runtimeId, instance_id: this.instanceId, project_dir: project,
      ...(input.session_id === undefined ? {} : { session_id: input.session_id }),
      type: input.type, payload, occurred_at: this.lastIsoStr,
    };
    const savedPayload = withoutImages(payload);
    const saved: TransportEvent = savedPayload === payload ? event : { ...event, payload: savedPayload };
    let raw = JSON.stringify(saved);
    let bytes = Buffer.byteLength(raw);
    let bounded = saved;
    if (bytes > this.maxEventBytes) {
      bounded = eventStub(saved, bytes);
      raw = JSON.stringify(bounded);
      bytes = Buffer.byteLength(raw);
    }
    const line = `${raw}\n`;
    const lineBytes = bytes + 1;
    const entry: StoredEntry = { event: bounded, bytes, occurredAtMs: this.lastOccurredAt };
    if (saved !== event) this.keepLiveImages(entry, event);
    this.pending.push({ entry, line, lineBytes, deliver });
    this.pendingBytes += lineBytes;
    if (this.pendingBytes > this.maxPendingBytes) this.fail(new Error('Event journal ingestion queue limit reached'));
    const isDelta = input.type === 'text_part' || input.type === 'think_part';
    if (isDelta && this.pending.length < 64 && this.pendingBytes < 32_768) {
      if (this.flushMode === 'none') {
        this.flushMode = 'timer';
        this.flushTimer = setTimeout(() => this.scheduleFlush(), DELTA_FLUSH_MS);
        this.flushTimer.unref?.();
      }
    } else if (this.flushMode !== 'microtask') {
      if (this.flushTimer) { clearTimeout(this.flushTimer); this.flushTimer = undefined; }
      this.flushMode = 'microtask';
      queueMicrotask(() => this.scheduleFlush());
    }
  }
  private keepLiveImages(entry: StoredEntry, event: TransportEvent): void {
    const bytes = eventBytes(event);
    // A larger event would reach readers as an empty stub, so they get its text without the pictures.
    if (bytes > EVENT_BATCH_BYTES - 1024) return;
    this.liveImages.push({ entry, saved: entry.event, savedBytes: entry.bytes });
    entry.event = event;
    entry.bytes = bytes;
    const oldest = this.liveImages.length > MAX_LIVE_IMAGE_EVENTS ? this.liveImages.shift() : undefined;
    if (oldest) { oldest.entry.event = oldest.saved; oldest.entry.bytes = oldest.savedBytes; }
  }
  private scheduleFlush(): void {
    if (this.flushTimer) { clearTimeout(this.flushTimer); this.flushTimer = undefined; }
    this.flushMode = 'none';
    const pending = this.pending.splice(0);
    if (!pending.length) return;
    this.inflightTail++;
    this.tail = this.tail.then(async () => {
      let batchBytes = 0;
      for (let i = 0; i < pending.length; i++) batchBytes += pending[i]!.lineBytes;
      try {
        if (this.available) {
          let rotated = false;
          let index = 0;
          while (index < pending.length) {
            const first = pending[index]!;
            let segment = this.segments.at(-1);
            if (!this.file || !segment || segment.bytes + first.lineBytes > this.segmentBytes) {
              if (this.file) {
                rotated = true;
                if (this.options.fsync === 'batch') await this.file.sync();
                await this.file.close();
              }
              const path = join(this.options.directory, `events-${String(first.entry.event.sequence).padStart(16, '0')}-${this.instanceId}.jsonl`);
              this.file = await open(path, 'ax', 0o600);
              segment = { path, bytes: 0, entries: [], maxOccurredAtMs: 0 };
              this.segments.push(segment);
            }
            const start = index;
            let bytes = 0;
            do {
              const item = pending[index]!;
              if (index > start && segment.bytes + bytes + item.lineBytes > this.segmentBytes) break;
              bytes += item.lineBytes;
              index++;
            } while (index < pending.length);
            await this.options.beforeWrite?.();
            let chunk: string;
            if (index - start === 1) {
              chunk = pending[start]!.line;
            } else {
              const parts = new Array<string>(index - start);
              for (let j = start; j < index; j++) parts[j - start] = pending[j]!.line;
              chunk = parts.join('');
            }
            // The fd is O_APPEND. One asynchronous native write per batch/segment, not per token.
            // Not Bun.write: on Linux it pads appends over 256 KiB with zero bytes (seen on Bun 1.3.12).
            await this.file.appendFile(chunk);
            segment.bytes += bytes;
            this.totalBytes += bytes;
            for (let j = start; j < index; j++) {
              const entry = pending[j]!.entry;
              segment.entries.push(entry);
              if (entry.occurredAtMs > segment.maxOccurredAtMs) segment.maxOccurredAtMs = entry.occurredAtMs;
            }
          }
          if (this.options.fsync === 'batch') await this.file?.sync();
          this.committed = pending.at(-1)!.entry.event.sequence;
          await this.prune();
          const nowMs = this.now();
          if (rotated || (this.committed - this.identitySequence >= IDENTITY_FLUSH_EVENTS)
            || (nowMs - this.lastIdentitySaveAt >= IDENTITY_FLUSH_MS && this.committed > this.identitySequence)) {
            await this.saveIdentity();
          }
          if (this.listeners.size > 0) {
            const committedEvents = new Array<TransportEvent>(pending.length);
            for (let i = 0; i < pending.length; i++) committedEvents[i] = pending[i]!.entry.event;
            this.notify(committedEvents);
          }
        }
      } catch (error) { this.fail(error); }
      finally {
        this.pendingBytes -= batchBytes;
        for (let i = 0; i < pending.length; i++) {
          try { pending[i]!.deliver(); }
          catch (error) { console.error('Daemon event delivery failed:', error); }
        }
        this.inflightTail--;
      }
    });
  }
  async flush(): Promise<void> {
    if (this.flushMode !== 'none') this.scheduleFlush();
    await this.tail;
  }
  async close(): Promise<void> {
    await this.flush();
    this.closed = true;
    if (this.maintenance) clearInterval(this.maintenance);
    if (this.available && this.identitySequence !== this.committed) {
      try { await this.saveIdentity(); } catch { /* ignore shutdown identity write errors */ }
    }
    await this.file?.close();
    this.file = undefined;
  }
  checkCursor(cursor?: string): { sequence: number; reason?: EventGapReason } {
    if (!this.available) return { sequence: this.committed, reason: 'journal_unavailable' };
    if (cursor === undefined) return { sequence: this.committed };
    const split = cursor.lastIndexOf(':');
    if (split <= 0 || cursor.slice(0, split) !== this.streamId) return { sequence: this.committed, reason: 'stream_replaced' };
    const raw = cursor.slice(split + 1);
    const sequence = Number(raw);
    if (!/^\d+$/.test(raw) || !Number.isSafeInteger(sequence) || sequence > this.committed) return { sequence: this.committed, reason: 'stream_replaced' };
    const oldest = this.firstRetainedSequence() ?? this.committed + 1;
    return sequence < oldest - 1 ? { sequence, reason: 'retention' } : { sequence };
  }
  read(afterCursor?: string, options: { limit?: number; maxBytes?: number; through?: number; accepts?: (event: TransportEvent) => boolean } = {}): JournalPage {
    const checked = this.checkCursor(afterCursor);
    const base = { watermark: this.watermark, oldest_cursor: this.oldestCursor, reset_required: Boolean(checked.reason) };
    if (checked.reason) return { ...base, events: [], next_cursor: afterCursor ?? this.watermark, has_more: false, reason: checked.reason };
    const events: WireTransportEvent[] = [];
    let sequence = checked.sequence;
    const through = Math.min(this.committed, Math.max(checked.sequence, options.through ?? this.committed));
    const maxBytes = Math.min(EVENT_HARD_BYTES, options.maxBytes ?? EVENT_BATCH_BYTES);
    const limit = options.limit ?? 500;
    let bytes = 2;
    let hasMore = false;
    const cutoff = this.now() - this.maxAgeMs;
    outer: for (let s = 0; s < this.segments.length; s++) {
      const segment = this.segments[s]!;
      if (segment.maxOccurredAtMs <= cutoff || (segment.entries.at(-1)?.event.sequence ?? 0) <= checked.sequence) continue;
      for (let i = 0; i < segment.entries.length; i++) {
        const entry = segment.entries[i]!;
        const original = entry.event;
        if (original.sequence > through) break outer;
        if (original.sequence <= checked.sequence || entry.occurredAtMs <= cutoff) continue;
        if (options.accepts && !options.accepts(original)) { sequence = original.sequence; continue; }
        let event: WireTransportEvent = original;
        let evSize = entry.bytes;
        if (evSize + 320 > maxBytes) {
          event = eventStub(original, evSize);
          evSize = eventBytes(event);
        }
        if (evSize + 322 > maxBytes) {
          // Very long paths/metadata must not turn a too-small page into an endless empty page.
          event = {
            event_id: original.event_id, sequence: original.sequence, cursor: original.cursor,
            runtime_id: original.runtime_id, instance_id: original.instance_id, type: original.type.slice(0, 32),
            payload: { truncated: true, original_bytes: entry.bytes, type: original.type.slice(0, 32) },
            truncated: true, original_bytes: entry.bytes,
          };
          evSize = eventBytes(event);
        }
        const size = evSize + (events.length ? 1 : 0);
        if (events.length >= limit || (events.length > 0 && bytes + size + 320 > maxBytes)) { hasMore = true; break outer; }
        events.push(event);
        bytes += size;
        sequence = original.sequence;
      }
    }
    if (!hasMore) sequence = through;
    return { ...base, events, next_cursor: this.cursor(sequence), has_more: hasMore };
  }
  private firstRetainedSequence(): number | undefined {
    const cutoff = this.now() - this.maxAgeMs;
    for (let s = 0; s < this.segments.length; s++) {
      const segment = this.segments[s]!;
      if (segment.maxOccurredAtMs <= cutoff) continue;
      for (let i = 0; i < segment.entries.length; i++) {
        const entry = segment.entries[i]!;
        if (entry.occurredAtMs > cutoff) return entry.event.sequence;
      }
    }
    return undefined;
  }
  private async prune(): Promise<void> {
    const cutoff = this.now() - this.maxAgeMs;
    while (this.segments.length) {
      const first = this.segments[0]!;
      if (this.totalBytes <= this.maxBytes && first.maxOccurredAtMs > cutoff) break;
      // Save the high watermark before deleting even the final retained segment.
      if (this.identitySequence !== this.committed) await this.saveIdentity();
      if (this.segments.length === 1) { await this.file?.close(); this.file = undefined; }
      await rm(first.path);
      this.totalBytes -= first.bytes;
      this.segments.shift();
    }
  }
  private async saveIdentity(): Promise<void> {
    const target = join(this.options.directory, 'identity.json');
    const temp = `${target}.${this.instanceId}.tmp`;
    const fd = await open(temp, 'w', 0o600);
    try {
      await Bun.write(Bun.file(fd.fd), JSON.stringify({ stream_id: this.streamId, runtime_id: this.runtimeId, sequence: this.committed }));
      if (this.options.fsync === 'batch') await fd.sync();
    } finally { await fd.close(); }
    await rename(temp, target);
    this.identitySequence = this.committed;
    this.lastIdentitySaveAt = this.now();
  }
  private fail(error: unknown): void {
    this.available = false;
    console.error('Daemon event journal unavailable:', error instanceof Error ? error.message : String(error));
    this.notify(undefined);
  }
  private notify(events: readonly TransportEvent[] | undefined): void {
    for (const listener of this.listeners) {
      try { listener(events); }
      catch (error) { console.error('Daemon event subscription delivery failed:', error); }
    }
  }
}
export function eventStub(event: TransportEvent, originalBytes?: number): TransportEvent {
  return { ...event, payload: { truncated: true, original_bytes: originalBytes ?? eventBytes(event), type: event.type } };
}
function positive(value: number | undefined, fallback: number): number {
  if (value === undefined) return fallback;
  if (!Number.isSafeInteger(value) || value <= 0) throw new Error('Event journal quotas must be positive integers');
  return value;
}
function isRecord(value: unknown): value is Record<string, unknown> { return typeof value === 'object' && value !== null && !Array.isArray(value); }
function isUuid(value: unknown): value is string { return typeof value === 'string' && /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(value); }
function validEvent(value: unknown): value is TransportEvent {
  return isRecord(value) && typeof value.event_id === 'string' && Number.isSafeInteger(value.sequence) && Number(value.sequence) > 0
    && typeof value.cursor === 'string' && isUuid(value.runtime_id) && isUuid(value.instance_id)
    && typeof value.project_dir === 'string' && (value.session_id === undefined || typeof value.session_id === 'string')
    && typeof value.type === 'string' && isRecord(value.payload) && typeof value.occurred_at === 'string' && Number.isFinite(Date.parse(value.occurred_at));
}
