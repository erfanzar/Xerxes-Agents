// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'
import { expect, spyOn, test } from 'bun:test'

import {
  BLUEBUBBLES_TRANSPORT, BlueBubblesChannel, DINGTALK_TRANSPORT, DingTalkChannel, FEISHU_TRANSPORT, FeishuChannel,
  HOME_ASSISTANT_TRANSPORT, HomeAssistantChannel, MATRIX_TRANSPORT, MATTERMOST_TRANSPORT, MatrixChannel, MattermostChannel,
  MessageDirection, SIGNAL_TRANSPORT, SignalChannel, TWILIO_SMS_TRANSPORT, TwilioSmsChannel, UNSUPPORTED_CHANNEL_TRANSPORTS,
  WECOM_TRANSPORT, WHATSAPP_TRANSPORT, WeComChannel, WhatsAppChannel, createChannelMessage, whatsAppWebhookChallenge,
  type ChannelFetch, type ChannelMessage,
} from '../src/channels/index.js'

const enc = (v: unknown) => new TextEncoder().encode(typeof v === 'string' ? v : JSON.stringify(v))
const twilioSig = (url: string, form: string, token: string) =>
  createHmac('sha1', token).update(url + [...new URLSearchParams(form).entries()].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)).map(([, v]) => v).join('')).digest('base64')
const hubSig = (body: Uint8Array, secret: string) => 'sha256=' + createHmac('sha256', secret).update(body).digest('hex')

interface FetchCall { readonly body: string; readonly headers: Headers; readonly method: string; readonly url: string }
const bodyStr = (b: BodyInit | null | undefined) => (b instanceof URLSearchParams ? b.toString() : typeof b === 'string' ? b : b == null ? '' : String(b))
const recordingFetch = (calls: FetchCall[]): ChannelFetch => async (input, init) => {
  calls.push({ url: String(input), method: init?.method ?? '', headers: new Headers(init?.headers), body: bodyStr(init?.body) })
  return Response.json({ ok: true })
}
const outbound = (channel: string, f: Partial<ChannelMessage> = {}) => createChannelMessage({
  channel, direction: MessageDirection.OUTBOUND, text: f.text ?? 'agent reply',
  ...(f.channelUserId ? { channelUserId: f.channelUserId } : {}), ...(f.replyTo ? { replyTo: f.replyTo } : {}), ...(f.roomId ? { roomId: f.roomId } : {}),
})
const req0 = (calls: readonly FetchCall[]) => { if (!calls[0]) throw new Error('expected a provider HTTP request'); return calls[0] }

test('relay-only adapters expose their unsupported persistent transports', () => {
  expect(MATTERMOST_TRANSPORT).toMatchObject({ inbound: 'webhook-relay', outbound: 'http-api' })
  for (const [t, needle] of [
    [MATRIX_TRANSPORT, 'Matrix /sync polling'], [FEISHU_TRANSPORT, 'persistent WebSocket event delivery'],
    [WECOM_TRANSPORT, 'encrypted XML callback decryption'], [DINGTALK_TRANSPORT, 'DingTalk stream-mode connections'],
    [HOME_ASSISTANT_TRANSPORT, 'Home Assistant WebSocket event subscriptions'], [BLUEBUBBLES_TRANSPORT, 'BlueBubbles persistent event socket'],
    [SIGNAL_TRANSPORT, 'signal-cli receive loop'], [WHATSAPP_TRANSPORT, 'persistent WhatsApp socket transport'],
    [TWILIO_SMS_TRANSPORT, 'MMS media download and delivery callbacks'],
  ] as const) expect(t.unsupported).toContain(needle)
  expect(WHATSAPP_TRANSPORT.unsupported).not.toContain('webhook signature verification')
  expect(TWILIO_SMS_TRANSPORT.unsupported).not.toContain('Twilio X-Twilio-Signature verification')
  expect(UNSUPPORTED_CHANNEL_TRANSPORTS.email_imap.reason).toContain('direct SMTP delivery')
})

test('Mattermost relay parses outgoing-webhook messages and posts threaded REST replies', async () => {
  const calls: FetchCall[] = [], received: ChannelMessage[] = []
  const ch = new MattermostChannel({ baseUrl: 'https://mattermost.test', botToken: 'mattermost-token', fetchImplementation: recordingFetch(calls) })
  await ch.start(async m => { received.push(m) })
  await ch.handleWebhook({}, enc({ text: 'hello', user_id: 'U1', channel_id: 'C1', post_id: 'P1', team_id: 'T1' }))
  expect(received[0]).toMatchObject({ channel: 'mattermost', text: 'hello', channelUserId: 'U1', roomId: 'C1', platformMessageId: 'P1', metadata: { team_id: 'T1' } })
  await ch.send(outbound('mattermost', { roomId: 'C1', replyTo: 'P1' }))
  expect(calls[0]).toMatchObject({ method: 'POST', url: 'https://mattermost.test/api/v4/posts', body: JSON.stringify({ channel_id: 'C1', message: 'agent reply', root_id: 'P1' }) })
  expect(calls[0]?.headers.get('authorization')).toBe('Bearer mattermost-token')
})

test('Matrix relay accepts room events and sends an idempotent client-server PUT', async () => {
  const calls: FetchCall[] = [], received: ChannelMessage[] = []
  const ch = new MatrixChannel({ homeserverUrl: 'https://matrix.test', accessToken: 'matrix-token', transactionId: () => 'txn-1', fetchImplementation: recordingFetch(calls) })
  await ch.start(async m => { received.push(m) })
  await ch.handleWebhook({}, enc({ events: [{ type: 'm.room.message', sender: '@alice:example.test', room_id: '!room:example.test', event_id: '$event', content: { msgtype: 'm.text', body: 'matrix hello' } }, { type: 'm.room.member' }] }))
  expect(received).toHaveLength(1); expect(received[0]).toMatchObject({ text: 'matrix hello', roomId: '!room:example.test' })
  await ch.send(outbound('matrix', { roomId: '!room:example.test' }))
  const r = req0(calls)
  expect(r.method).toBe('PUT'); expect(new URL(r.url).pathname).toBe('/_matrix/client/v3/rooms/!room%3Aexample.test/send/m.room.message/txn-1')
  expect(r.body).toBe(JSON.stringify({ msgtype: 'm.text', body: 'agent reply' })); expect(r.headers.get('authorization')).toBe('Bearer matrix-token')
})

test('Feishu URL verification, inbound content decoding, and refreshed-token output work through HTTP', async () => {
  const calls: FetchCall[] = [], received: ChannelMessage[] = []
  const ch = new FeishuChannel({ apiBaseUrl: 'https://feishu.test', tokenProvider: () => 'fresh-token', fetchImplementation: recordingFetch(calls) })
  expect(await ch.handleWebhook({}, enc({ type: 'url_verification', challenge: 'challenge-value' }))).toEqual({ status: 200, body: 'challenge-value', headers: { 'content-type': 'text/plain; charset=utf-8' } })
  await ch.start(async m => { received.push(m) })
  await ch.handleWebhook({}, enc({ event: { sender: { sender_id: { open_id: 'ou_1' } }, message: { chat_id: 'oc_1', message_id: 'om_1', message_type: 'text', content: JSON.stringify({ text: 'Lark hello' }) } } }))
  expect(received[0]).toMatchObject({ text: 'Lark hello', channelUserId: 'ou_1', roomId: 'oc_1', platformMessageId: 'om_1' })
  await ch.send(outbound('feishu', { roomId: 'oc_1' }))
  const r = req0(calls)
  expect(new URL(r.url).searchParams.get('receive_id_type')).toBe('chat_id')
  expect(r.body).toBe(JSON.stringify({ receive_id: 'oc_1', msg_type: 'text', content: JSON.stringify({ text: 'agent reply' }) }))
  expect(r.headers.get('authorization')).toBe('Bearer fresh-token')
})

test('WeCom, DingTalk, and Home Assistant map practical webhook/API shapes', async () => {
  const wecomCalls: FetchCall[] = [], wecomIn: ChannelMessage[] = []
  const wecom = new WeComChannel({ accessToken: 'wecom-token', agentId: 42, apiBaseUrl: 'https://wecom.test', fetchImplementation: recordingFetch(wecomCalls) })
  await wecom.start(async m => { wecomIn.push(m) })
  await wecom.handleWebhook({}, enc({ Content: 'enterprise hello', FromUserName: 'alice', MsgId: 'm1', Event: 'text' }))
  expect(wecomIn[0]).toMatchObject({ text: 'enterprise hello', roomId: 'alice' })
  await wecom.send(outbound('wecom', { channelUserId: 'alice' }))
  expect(new URL(req0(wecomCalls).url).searchParams.get('access_token')).toBe('wecom-token')
  expect(wecomCalls[0]?.body).toBe(JSON.stringify({ touser: 'alice', msgtype: 'text', agentid: 42, text: { content: 'agent reply' } }))

  const dingCalls: FetchCall[] = [], dingIn: ChannelMessage[] = []
  const ding = new DingTalkChannel({ webhookUrl: 'https://dingtalk.test/robot/send?access_token=token', fetchImplementation: recordingFetch(dingCalls) })
  await ding.start(async m => { dingIn.push(m) })
  await ding.handleWebhook({}, enc({ text: { content: 'ding hello' }, senderId: 'staff-1', conversationId: 'conv-1', msgId: 'msg-1', senderNick: 'Alice' }))
  expect(dingIn[0]).toMatchObject({ text: 'ding hello', roomId: 'conv-1', metadata: { sender_nick: 'Alice' } })
  await ding.send(outbound('dingtalk'))
  expect(dingCalls[0]?.body).toBe(JSON.stringify({ msgtype: 'text', text: { content: 'agent reply' } }))

  const homeCalls: FetchCall[] = [], homeIn: ChannelMessage[] = []
  const home = new HomeAssistantChannel({ baseUrl: 'https://home.test', accessToken: 'ha-token', notificationTitle: 'Assistant', fetchImplementation: recordingFetch(homeCalls) })
  await home.start(async m => { homeIn.push(m) })
  await home.handleWebhook({}, enc({ input: { text: 'turn lights on' }, user_id: 'home-user', conversation_id: 'conv', event_id: 'event', language: 'tr' }))
  expect(homeIn[0]).toMatchObject({ text: 'turn lights on', metadata: { language: 'tr' } })
  await home.send(outbound('home_assistant'))
  expect(homeCalls[0]?.url).toBe('https://home.test/api/services/persistent_notification/create')
  expect(JSON.parse(homeCalls[0]?.body ?? '{}')).toMatchObject({ title: 'Assistant', message: 'agent reply', notification_id: expect.any(String) })
  expect(homeCalls[0]?.headers.get('authorization')).toBe('Bearer ha-token')
})

test('zero-is-success provider envelopes do not hide API-level failures', async () => {
  const ch = new DingTalkChannel({ webhookUrl: 'https://dingtalk.test/robot/send?access_token=token', fetchImplementation: async () => Response.json({ errcode: 310000, errmsg: 'rejected' }) })
  await expect(ch.send(outbound('dingtalk'))).rejects.toThrow('DingTalk API request failed')
})

test('BlueBubbles and Signal support relay-in/API-out without owning their gateway loops', async () => {
  const blueCalls: FetchCall[] = [], blueIn: ChannelMessage[] = []
  const blue = new BlueBubblesChannel({ serverUrl: 'https://blue.test', password: 'secret pass', fetchImplementation: recordingFetch(blueCalls) })
  await blue.start(async m => { blueIn.push(m) })
  await blue.handleWebhook({}, enc({ data: { body: 'iMessage hello', guid: 'message-guid', chats: [{ guid: 'chat-guid' }], handle: { address: '+15550001' } } }))
  expect(blueIn[0]).toMatchObject({ text: 'iMessage hello', roomId: 'chat-guid' })
  await blue.handleWebhook({}, enc({ data: { body: 'agent echo', guid: 'self-message-guid', isFromMe: true, chats: [{ guid: 'chat-guid' }], handle: { address: '+15550001' } } }))
  expect(blueIn).toHaveLength(1)
  await blue.send(outbound('bluebubbles', { roomId: 'chat-guid' }))
  expect(new URL(req0(blueCalls).url).searchParams.get('password')).toBe('secret pass')
  expect(blueCalls[0]?.body).toBe(JSON.stringify({ chatGuid: 'chat-guid', message: 'agent reply', method: 'private-api' }))

  const signalCalls: FetchCall[] = [], signalIn: ChannelMessage[] = []
  const signal = new SignalChannel({ restBaseUrl: 'https://signal.test', senderNumber: '+15550100', fetchImplementation: recordingFetch(signalCalls) })
  await signal.start(async m => { signalIn.push(m) })
  await signal.handleWebhook({}, enc({ envelope: { sourceNumber: '+15550001', timestamp: 123, dataMessage: { message: 'signal hello' } } }))
  expect(signalIn[0]).toMatchObject({ text: 'signal hello', roomId: '+15550001' })
  await signal.send(outbound('signal', { roomId: '+15550001' }))
  expect(signalCalls[0]).toMatchObject({ url: 'https://signal.test/v2/send', body: JSON.stringify({ number: '+15550100', recipients: ['+15550001'], message: 'agent reply' }) })
})

test('WhatsApp unpacks batched Cloud API webhooks, sends Graph text, and exposes verification helper', async () => {
  const calls: FetchCall[] = [], received: ChannelMessage[] = [], warnings: unknown[][] = []
  const ch = new WhatsAppChannel({ apiBaseUrl: 'https://graph.test', apiVersion: 'v99.0', accessToken: 'wa-token', phoneNumberId: 'phone-id', fetchImplementation: recordingFetch(calls) })
  await ch.start(async m => { received.push(m) })
  const warnSpy = spyOn(console, 'warn').mockImplementation((...a: unknown[]) => { warnings.push(a) })
  let response: Awaited<ReturnType<typeof ch.handleWebhook>>
  try {
    response = await ch.handleWebhook({}, enc({ entry: [{ changes: [{ value: { messages: [
      { from: '15550001', id: 'wamid-1', type: 'text', text: { body: 'WhatsApp hello' } },
      { from: '15550002', id: 'wamid-2', type: 'interactive', interactive: { button_reply: { title: 'Choose me' } } },
    ] } }] }] }))
  } finally { warnSpy.mockRestore() }
  expect(response).toEqual({ status: 200, body: 'ok' })
  expect(received.map(m => m.text)).toEqual(['WhatsApp hello', 'Choose me'])
  expect(warnings).toHaveLength(1); expect(String(warnings[0]?.[0])).toContain('app_secret')
  await ch.send(outbound('whatsapp', { roomId: '15550001' }))
  expect(calls[0]).toMatchObject({ url: 'https://graph.test/v99.0/phone-id/messages', body: JSON.stringify({ messaging_product: 'whatsapp', to: '15550001', type: 'text', text: { body: 'agent reply' } }) })
  expect(calls[0]?.headers.get('authorization')).toBe('Bearer wa-token')
  expect(whatsAppWebhookChallenge({ 'hub.mode': 'subscribe', 'hub.verify_token': 'match', 'hub.challenge': 'challenge' }, 'match')).toBe('challenge')
  expect(whatsAppWebhookChallenge({ 'hub.mode': 'subscribe' }, 'match')).toBeUndefined()
})

test('Twilio verifies X-Twilio-Signature and parses form callbacks before sending a Basic-auth SMS', async () => {
  const calls: FetchCall[] = [], received: ChannelMessage[] = [], webhookUrl = 'https://edge.test/channels/sms/webhook'
  const ch = new TwilioSmsChannel({ accountSid: 'AC123', authToken: 'auth-token', fromNumber: '+15550100', apiBaseUrl: 'https://twilio.test', fetchImplementation: recordingFetch(calls), webhookUrl })
  await ch.start(async m => { received.push(m) })
  const form = 'Body=SMS+hello&From=%2B15550001&To=%2B15550100&MessageSid=SM1'
  expect(await ch.handleWebhook({ 'X-Twilio-Signature': twilioSig(webhookUrl, form, 'auth-token') }, enc(form))).toEqual({ status: 200, body: 'ok' })
  expect(received[0]).toMatchObject({ text: 'SMS hello', channelUserId: '+15550001', roomId: '+15550001', metadata: { to: '+15550100' } })
  await ch.send(outbound('sms', { roomId: '+15550001' }))
  expect(calls[0]?.url).toBe('https://twilio.test/2010-04-01/Accounts/AC123/Messages.json')
  expect([...new URLSearchParams(calls[0]?.body).entries()]).toEqual(expect.arrayContaining([['From', '+15550100'], ['To', '+15550001'], ['Body', 'agent reply']]))
  expect(calls[0]?.headers.get('authorization')).toBe(`Basic ${Buffer.from('AC123:auth-token').toString('base64')}`)
  expect(calls[0]?.headers.get('content-type')).toContain('application/x-www-form-urlencoded')
})

test('Twilio rejects inbound webhooks with a missing or unverifiable X-Twilio-Signature', async () => {
  const webhookUrl = 'https://edge.test/channels/sms/webhook'
  const ch = new TwilioSmsChannel({ accountSid: 'AC123', authToken: 'auth-token', fromNumber: '+15550100', webhookUrl })
  let dispatched = 0
  await ch.start(async () => { dispatched += 1 })
  const form = 'Body=spoofed&From=%2B15559999', body = enc(form)
  for (const h of [
    {},
    { 'X-Twilio-Signature': 'garbage' },
    { 'X-Twilio-Signature': twilioSig('https://evil.test/channels/sms/webhook', form, 'auth-token') },
    { 'x-twilio-signature': twilioSig(webhookUrl, form, 'other-token') },
  ]) expect(await ch.handleWebhook(h, body)).toEqual({ status: 401, body: 'unauthorized' })
  expect(dispatched).toBe(0)
})

test('Twilio reconstructs the signed URL from forwarded headers when no webhookUrl is configured', async () => {
  const ch = new TwilioSmsChannel({ accountSid: 'AC123', authToken: 'auth-token', fromNumber: '+15550100' }), received: ChannelMessage[] = []
  await ch.start(async m => { received.push(m) })
  const form = 'Body=proxied&From=%2B15550001', body = enc(form)
  expect(await ch.handleWebhook({ Host: 'internal.test', 'X-Forwarded-Proto': 'https', 'X-Forwarded-Host': 'proxy.test', 'X-Twilio-Signature': twilioSig('https://proxy.test/channels/sms/webhook', form, 'auth-token') }, body)).toEqual({ status: 200, body: 'ok' })
  expect(received[0]?.text).toBe('proxied')
  expect(await ch.handleWebhook({ Host: 'internal.test', 'X-Twilio-Signature': twilioSig('https://internal.test/channels/sms/webhook', form, 'auth-token') }, body)).toEqual({ status: 401, body: 'unauthorized' })
})

test('WhatsApp enforces X-Hub-Signature-256 when an appSecret is configured', async () => {
  const body = enc({ entry: [{ changes: [{ value: { messages: [{ from: '15550001', id: 'wamid-signed', type: 'text', text: { body: 'signed hello' } }] } }] }] })
  const ch = new WhatsAppChannel({ accessToken: 'wa-token', phoneNumberId: 'phone-id', appSecret: 'meta-secret' }), received: ChannelMessage[] = []
  await ch.start(async m => { received.push(m) })
  expect(await ch.handleWebhook({}, body)).toEqual({ status: 401, body: 'unauthorized' })
  expect(await ch.handleWebhook({ 'X-Hub-Signature-256': 'sha256=' + '0'.repeat(64) }, body)).toEqual({ status: 401, body: 'unauthorized' })
  expect(received).toEqual([])
  expect(await ch.handleWebhook({ 'X-Hub-Signature-256': hubSig(body, 'meta-secret') }, body)).toEqual({ status: 200, body: 'ok' })
  expect(received.map(m => m.text)).toEqual(['signed hello'])
})
