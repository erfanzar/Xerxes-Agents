// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createConnection, type Socket } from 'node:net'
import { connect as connectTls, type TLSSocket } from 'node:tls'

import type { EmailSmtpSendRequest, EmailSmtpTransport } from './emailImap.js'
import { positiveInteger } from './webhookRelay.js'

type SmtpSocket = Socket | TLSSocket
interface SmtpReply { readonly code: number; readonly lines: readonly string[] }
export interface BunSmtpTransportOptions { readonly connectionTimeout?: number; readonly hostname?: string }

/** Native TCP/STARTTLS SMTP transport used when an embedding host does not inject one. */
export class BunSmtpTransport implements EmailSmtpTransport {
  private readonly connectionTimeout: number
  private readonly hostname: string

  constructor(options: BunSmtpTransportOptions = {}) {
    this.connectionTimeout = positiveInteger(options.connectionTimeout ?? 30_000, 'SMTP connectionTimeout')
    const host = (options.hostname ?? 'xerxes').trim()
    if (!host || /[\s\r\n]/.test(host)) throw new TypeError('SMTP hostname must be a non-empty single token')
    this.hostname = host
  }

  async send(request: EmailSmtpSendRequest): Promise<void> {
    const wire = await SmtpWire.connect(request.host, request.port, this.connectionTimeout)
    try {
      await wire.expectReply([220], 'server greeting')
      const hello = await wire.command(`EHLO ${this.hostname}`)
      if (hello.code < 200 || hello.code >= 300) await wire.expectCommand(`HELO ${this.hostname}`, [250], 'HELO')
      if (request.startTls) {
        await wire.expectCommand('STARTTLS', [220], 'STARTTLS')
        await wire.upgradeToTls(request.host)
        await wire.expectCommand(`EHLO ${this.hostname}`, [250], 'EHLO after STARTTLS')
      }
      if (request.authentication) {
        const resp = Buffer.from(`\u0000${request.authentication.username}\u0000${request.authentication.password}`, 'utf8').toString('base64')
        const reply = await wire.command(`AUTH PLAIN ${resp}`)
        if (reply.code === 334) { await wire.write(`${resp}\r\n`); await wire.expectReply([235], 'AUTH PLAIN') }
        else expectCode(reply, [235], 'AUTH PLAIN')
      }
      await wire.expectCommand(`MAIL FROM:<${envelopeAddr(request.from, 'from')}>`, [250], 'MAIL FROM')
      await wire.expectCommand(`RCPT TO:<${envelopeAddr(request.to, 'to')}>`, [250, 251], 'RCPT TO')
      await wire.expectCommand('DATA', [354], 'DATA')
      const body = request.mime.replace(/\r?\n/g, '\r\n').replace(/(^|\r\n)\./g, '$1..')
      await wire.write(`${body.endsWith('\r\n') ? body : `${body}\r\n`}.\r\n`)
      await wire.expectReply([250], 'message body')
      await wire.expectCommand('QUIT', [221], 'QUIT')
    } finally { wire.close() }
  }
}

class SmtpWire {
  private buffer = ''
  private readonly replies: SmtpReply[] = []
  private currentCode: number | undefined
  private currentLines: string[] = []
  private failure: Error | undefined
  private waiter: { resolve: (r: SmtpReply) => void; reject: (e: Error) => void } | undefined
  private socket: SmtpSocket

  private constructor(socket: SmtpSocket, private readonly timeout: number) { this.socket = socket; this.attach(socket) }

  static async connect(host: string, port: number, timeout: number): Promise<SmtpWire> {
    const socket = createConnection({ host, port }), wire = new SmtpWire(socket, timeout)
    try { await waitForSocket(socket, 'connect', timeout, 'SMTP connection'); return wire } catch (e) { wire.close(); throw e }
  }

  async command(cmd: string): Promise<SmtpReply> { await this.write(`${cmd}\r\n`); return this.readReply() }
  async expectCommand(cmd: string, codes: readonly number[], op: string): Promise<SmtpReply> { return expectCode(await this.command(cmd), codes, op) }
  async expectReply(codes: readonly number[], op: string): Promise<SmtpReply> { return expectCode(await this.readReply(), codes, op) }

  async write(value: string): Promise<void> {
    if (this.failure) throw this.failure
    await withTimeout(new Promise<void>((res, rej) => { this.socket.write(value, e => (e == null ? res() : rej(e))) }), this.timeout, 'SMTP write')
  }

  async upgradeToTls(host: string): Promise<void> {
    const prior = this.socket; this.detach(prior)
    const secure = connectTls({ socket: prior, servername: host })
    try { await waitForSocket(secure, 'secureConnect', this.timeout, 'SMTP STARTTLS negotiation') } catch (e) { secure.destroy(); throw e }
    this.socket = secure; this.attach(secure)
  }

  close(): void { this.detach(this.socket); this.socket.destroy() }

  private attach(s: SmtpSocket): void { s.setEncoding('utf8'); s.on('data', this.onData); s.once('error', this.onError); s.once('close', this.onClose) }
  private detach(s: SmtpSocket): void { s.off('data', this.onData); s.off('error', this.onError); s.off('close', this.onClose) }

  private readonly onData = (chunk: unknown): void => {
    try {
      const text = typeof chunk === 'string' ? chunk : chunk instanceof Uint8Array ? new TextDecoder().decode(chunk) : null
      if (text === null) throw new TypeError('SMTP socket emitted an unsupported data chunk')
      this.buffer += text
      for (let end = this.buffer.indexOf('\n'); end >= 0; end = this.buffer.indexOf('\n')) {
        const line = this.buffer.slice(0, end).replace(/\r$/, '')
        this.buffer = this.buffer.slice(end + 1)
        this.acceptLine(line)
      }
    } catch (error) { this.fail(error instanceof Error ? error : new Error('SMTP response parsing failed')) }
  }

  private readonly onError = (error: Error): void => this.fail(new Error('SMTP socket failed', { cause: error }))
  private readonly onClose = (): void => this.fail(new Error('SMTP server closed the connection'))

  private acceptLine(line: string): void {
    const m = /^(\d{3})([ -])(.*)$/.exec(line)
    if (!m) { this.fail(new Error('SMTP server sent an invalid response')); return }
    const code = Number.parseInt(m[1] ?? '', 10), text = m[3] ?? ''
    if (this.currentCode === undefined) { this.currentCode = code; this.currentLines = [text] }
    else if (this.currentCode === code) this.currentLines.push(text)
    else { this.fail(new Error('SMTP server changed response code in a multiline reply')); return }
    if (m[2] === '-') return
    const reply: SmtpReply = { code, lines: this.currentLines }
    this.currentCode = undefined; this.currentLines = []
    if (this.waiter) { const w = this.waiter; this.waiter = undefined; w.resolve(reply) } else this.replies.push(reply)
  }

  private async readReply(): Promise<SmtpReply> {
    if (this.failure) throw this.failure
    const queued = this.replies.shift()
    if (queued) return queued
    return withTimeout(new Promise<SmtpReply>((resolve, reject) => { this.waiter = { resolve, reject } }), this.timeout, 'SMTP response')
  }

  private fail(error: Error): void {
    if (this.failure) return
    this.failure = error
    const w = this.waiter; this.waiter = undefined; w?.reject(error)
  }
}

function expectCode(reply: SmtpReply, codes: readonly number[], op: string): SmtpReply {
  if (codes.includes(reply.code)) return reply
  throw new Error(`SMTP server rejected ${op} (${reply.code})`)
}

function envelopeAddr(value: string, name: string): string {
  const addr = (/<([^<>]+)>$/.exec(value.trim())?.[1] ?? value).trim()
  if (!addr || /[\r\n<>]/.test(addr)) throw new TypeError(`SMTP ${name} address is invalid`)
  return addr
}

function waitForSocket(socket: SmtpSocket, event: 'connect' | 'secureConnect', timeout: number, op: string): Promise<void> {
  return withTimeout(new Promise<void>((resolve, reject) => {
    const off = (): void => { socket.off(event, ok); socket.off('error', fail) }
    const ok = (): void => { off(); resolve() }
    const fail = (err: Error): void => { off(); reject(new Error(`${op} failed`, { cause: err })) }
    socket.once(event, ok); socket.once('error', fail)
  }), timeout, op)
}

async function withTimeout<T>(promise: Promise<T>, timeout: number, op: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([promise, new Promise<T>((_, rej) => { timer = setTimeout(() => rej(new Error(`${op} timed out`)), timeout) })])
  } finally { if (timer !== undefined) clearTimeout(timer) }
}
