// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { prepareCallSpeech } from '../../client/callSpeech.js'
import { voiceIntent } from '../../client/voiceIntent.js'
import type { VoiceOrbState } from '../../client/voiceOrbMotion.js'
import type { CallSnapshot, CallStream } from '../../mobile/voice/call/engine.js'
import type { VoiceCaption } from '../voiceView.js'
import { artemisIntent } from '../artemis.js'
import { parseToolContentBlocks } from './blocks.js'
import type { LocalSuperagentSession } from './localSuperagentClient.js'
import type { Snapshot, Store, XerxesLike } from './store.js'
import type { XerxesBridge } from './types.js'

export const APPROVAL_NOTICE = 'An approval is waiting. Review the card on screen.'

export function voiceOrbInput(call: CallSnapshot, working: boolean, failed: boolean): { state: VoiceOrbState; level: number } {
  if (failed || call.phase === 'error') return { state: 'error', level: 0 }
  const level = call.muted ? 0 : call.inputLevel ?? 0
  if (call.phase === 'speaking' && call.spokenSentence) return { state: 'speaking', level: call.outputLevel ?? 0 }
  if (!working && call.phase === 'hearing') return { state: 'hearing', level }
  return { state: working || call.phase !== 'listening' ? 'working' : 'idle', level }
}

/** Captions for the floating hands-free panel. A streaming call never fills `heard` or `reply`,
 * so keep the words last sent and the sentence last spoken. Only a sentence that is playing
 * becomes the reply, so one left on the snapshot after playback cannot return after a new message. */
export function createCallCaptions() {
  let heard = '', reply = ''
  return {
    sent(text: string): void { heard = text; reply = '' },
    caption(call: CallSnapshot, activity: string): VoiceCaption {
      if (call.phase === 'speaking' && call.spokenSentence) reply = call.spokenSentence
      return { heard: heard || call.heard, reply: reply || call.reply, activity }
    },
  }
}

type Session = Pick<LocalSuperagentSession, 'getSnapshot' | 'send' | 'cancel' | 'onVoice' | 'subscribe'>
interface SpeechSink {
  speak(text: string, pending?: () => boolean): void
  inputLost?(): void
  error(text: string, outputFailed?: boolean): void
  working(busy: boolean): void
}

function speechFailure(sink: SpeechSink, reason: 'input' | 'output'): void {
  // Input recovery is already audible through the engine, even mid-turn.
  if (reason === 'input') sink.inputLost?.()
  else sink.error('Speech output failed. Close the orb and try again.', true)
}

export interface VoiceChat {
  readonly key: string
  readonly id: string
  readonly runtime: 'xerxes' | 'claude-code' | 'codex'
}

/** Resolve once on click, then compare before setup and every send. */
export function voiceChatTarget(s: Snapshot): VoiceChat | string {
  const binding = s.acpBinding ?? s.savedAcpBinding
  if (binding?.provider === 'antigravity' || binding?.agent_id === 'antigravity' || /^antigravity(?:\/|$)/i.test(s.model)) {
    return 'Live voice is unavailable for Antigravity. Only the owner can send plain prompts directly.'
  }
  if (s.connection !== 'online' || s.navigating || !s.sessionKey || !s.currentId) return 'Wait for the chat to connect before starting live voice.'
  if (!s.voiceChatSupported) return 'Live voice in agent chats needs a matching desktop runtime. Update the runtime before starting voice.'
  if (s.acpConnecting || s.acpAuthRequired) return 'Finish connecting the agent before starting live voice.'
  const chat = { key: s.sessionKey, id: s.currentId }
  if (binding && binding.transport !== 'native') {
    if (binding.provider !== 'claude-code' && binding.provider !== 'codex') return 'Live voice supports Xerxes, Claude Code and Codex chats.'
    if (!s.acpBinding?.connected || binding.session_id !== s.currentId) return `Reconnect ${binding.name} in this chat before starting live voice.`
    if (binding.current_model_unavailable) return `Choose an available model for ${binding.name} before starting live voice.`
    return { ...chat, runtime: binding.provider }
  }
  if (!s.model) return 'Choose a model for this chat before starting live voice.'
  return { ...chat, runtime: 'xerxes' }
}

export function voiceChatProblem(target: VoiceChat, s: Snapshot): string | undefined {
  const current = voiceChatTarget(s)
  if (typeof current === 'string') return current
  if (current.key !== target.key || current.id !== target.id || current.runtime !== target.runtime) {
    return 'The chat or its runtime changed. Close the orb and start live voice again.'
  }
  return undefined
}

const interaction = (s: Snapshot) => s.approval ?? s.waitingInteractions?.find(item => 'id' in item) ?? s.question ?? s.waitingInteractions?.[0]
const SEND_FAILED = 'I could not confirm delivery. Check the chat before repeating your message.'
const QUEUE_DROPPED = 'Queued voice messages were not sent.'
const CANCEL_FAILED = 'I could not confirm the stop. Check the chat on screen.'

/** The owner view stays bound to its session. Its live events include typed
 * turns as well as voice, without replaying history or reading tool output. */
export function connectChatVoice(
  target: VoiceChat, store: Pick<Store, 'getSnapshot' | 'subscribe'>,
  bridge: Pick<XerxesLike, 'call'> & Pick<XerxesBridge, 'onEvent'>,
  sink: SpeechSink & { interrupt(): void; stop(message: string): void },
): CallStream & { close(): void } {
  const queue: { text: string; id: string; retries: number }[] = []
  const address = { session_key: target.key, voice_chat: { session_id: target.id, runtime: target.runtime } }
  let closed = false, cancelling = false, reply = '', cardId = '', turns = 0
  let sending: { stopped: boolean } | undefined
  let refusedCard = false, muted = false, announced = false, approvalAnnounced = false
  let retry: ReturnType<typeof setTimeout> | undefined, awaiting: ReturnType<typeof setTimeout> | undefined
  // Keep the refusal audible even if the card is resolved before playback.
  // The stable callback lets the engine coalesce it until playback finishes.
  const stillOpen = () => !closed
  function refused() {
    refusedCard = true
    sink.speak('Message not sent. Review the card on screen first.', stillOpen)
  }
  const flush = () => {
    if (reply.trim()) sink.speak(reply)
    reply = ''
  }
  function close() {
    if (closed) return
    closed = true; queue.length = 0; clearTimeout(retry); clearTimeout(awaiting)
    offEvents(); offStore()
  }
  function stop(message: string) { close(); sink.stop(message) }
  function refresh() {
    if (closed) return
    const s = store.getSnapshot(), problem = voiceChatProblem(target, s)
    if (problem) { stop(problem); return }
    const card = interaction(s)
    const id = card ? 'id' in card ? card.id : card.requestId : ''
    if (id !== cardId) {
      cardId = id; refusedCard = false
      if (card) {
        reply = ''
        if (!('id' in card) || !approvalAnnounced) {
          approvalAnnounced = 'id' in card
          sink.speak(approvalAnnounced ? APPROVAL_NOTICE : 'Your input is needed. Review the card on screen.', () => !closed && cardId === id && !refusedCard)
        }
      }
    }
    const busy = cancelling || s.turnActive || s.submissionPending || s.steeringPending || !!s.compacting || !!s.queue.length
    sink.working(!!busy || !!sending || !!awaiting || queue.length > 0)
    if (!busy && !card && !sending && !awaiting && !retry && queue.length) void sendNext()
  }
  async function cancel(s: Snapshot) {
    sink.interrupt()
    reply = ''
    const running = s.turnActive || s.submissionPending || sending || awaiting || retry
    clearTimeout(retry); retry = undefined
    // A submit awaiting its RPC result may already have reached the agent.
    // Never claim that it was dropped, and never retry it after this stop.
    if (sending) sending.stopped = true
    if (queue.length) {
      queue.length = 0
      sink.speak(QUEUE_DROPPED, stillOpen)
    }
    if (!running || cancelling) { refresh(); return }
    // Words already on their way when the owner says stop stay on screen only.
    cancelling = true; muted = true
    try {
      const result = await bridge.call('turn.cancel', address)
      if (result.ok !== true) throw new Error('The stop was refused.')
    } catch {
      // The turn may still be running, so its replies must be audible again.
      muted = false
      if (!closed) sink.speak(CANCEL_FAILED)
    } finally { cancelling = false; refresh() }
  }
  async function sendNext() {
    const item = queue.shift()!, before = turns
    sending = { stopped: false }
    try {
      const result = await bridge.call('turn.submit', {
        ...address, text: item.text, submission_id: item.id,
      })
      if (closed) return
      // turn_end can precede release of the daemon's turn owner. Only an
      // explicit busy refusal is safe to retry, always with the same id.
      if (result.code === 'turn-active' && sending.stopped) { sink.speak(QUEUE_DROPPED, stillOpen); return }
      if (result.code === 'turn-active' && item.retries++ < 10) {
        queue.unshift(item)
        retry = setTimeout(() => { retry = undefined; refresh() }, Math.min(1000, 100 * item.retries))
        return
      }
      if (result.code === 'interaction-pending') { refused(); return }
      if (result.code === 'voice-unavailable') { stop('Voice is no longer available for this chat. Check its runtime.'); return }
      if (result.ok !== true) { sink.error(SEND_FAILED); return }
      if (before === turns) awaiting = setTimeout(() => stop(SEND_FAILED), 120_000)
    } catch {
      if (!closed) stop(SEND_FAILED)
    } finally { sending = undefined; refresh() }
  }
  const offEvents = bridge.onEvent(({ type, payload }) => {
    if (closed || payload.session_id !== target.id || payload.background_task_id) return
    if (type === 'text_part') {
      if (muted) return
      reply += typeof payload.text === 'string' && payload.text || parseToolContentBlocks(payload.content_blocks)
        .flatMap(block => block.type === 'text' && block.text ? [block.text] : []).join('\n')
    } else if (type === 'turn_begin' || type === 'turn_end') {
      // The store processes turn_end before this listener, and may already
      // have started sending the next item. Only a new start acknowledges it.
      if (type === 'turn_begin' || payload.unstarted) {
        turns++; clearTimeout(awaiting); awaiting = undefined
      }
      flush()
      announced = false; approvalAnnounced = !!cardId
      if (type === 'turn_end' || !cancelling) muted = false
      if (type === 'turn_end' && (payload.failed || payload.unstarted || payload.error)) sink.error('The turn failed. Check the chat.')
      refresh()
    } else if (type === 'tool_call') {
      reply = ''
      if (!muted && !announced && !approvalAnnounced && !cardId) { announced = true; sink.speak('Working on it.') }
    }
  })
  const offStore = store.subscribe(refresh)
  refresh()
  return {
    transcript(text) {
      if (closed || !text.trim()) return
      const s = store.getSnapshot()
      if (voiceChatProblem(target, s)) { refresh(); return }
      if (voiceIntent(text) === 'stop') { void cancel(s); return }
      if (interaction(s)) { refresh(); refused(); return }
      if (text.trimStart().startsWith('/')) { sink.speak('Type slash commands in the chat.'); return }
      queue.push({ text: text.trim(), id: crypto.randomUUID(), retries: 0 })
      refresh()
    },
    interrupted() { /* Barge-in stops playback only. */ },
    failed(reason) { if (!closed) speechFailure(sink, reason) },
    close,
  }
}

/** Only an explicit stop command calls cancel. Barge-in only affects playback.
 * The voice transport deliberately has no confirmation or steering port. */
/** `look` captures the screen for an explicit spoken request and returns one host attachment id, or a reason it could not. */
export type ScreenLook = (text: string) => Promise<{ readonly id: string } | { readonly error: string } | undefined>
interface VoiceCommands {
  local(text: string): Promise<string>
  interrupt(): void
  discard(id: string): Promise<void>
}
export function connectVoice(session: Session, sink: SpeechSink, repliesOnly = false, look?: ScreenLook, commands?: VoiceCommands): CallStream & { close(): void; approval(id: string | undefined): void } {
  // An unset timer means the owner is still reviewing a local preview. The
  // reply deadline begins only once the request is handed to Superagent.
  const pending = new Map<string, ReturnType<typeof setTimeout> | undefined>()
  const notices = new Set<string>()
  let previous = session.getSnapshot().hub.supervisor
  const seen = new Set(previous.messages.map(m => m.id))
  const outcomes = new Set<string>()
  let desktopCard: string | undefined
  let stopRevision = 0
  let closed = false, approvalAnnounced = false
  const speakResult = (text: string) => {
    if (!desktopCard && !cards().length) approvalAnnounced = false
    sink.speak(text)
  }
  const refresh = () => sink.working(pending.size > 0 || (!repliesOnly && !!previous.working))
  const finish = (id: string) => {
    clearTimeout(pending.get(id)); pending.delete(id); refresh()
  }
  const cards = () => previous.confirmations.filter(c => !c.auto && c.state === 'pending' &&
    (!c.expiresAt || Date.parse(c.expiresAt) > Date.now()))
  const approval = (id: string) => {
    if (closed || notices.has(id)) return
    notices.add(id)
    if (approvalAnnounced) return
    approvalAnnounced = true
    sink.speak(APPROVAL_NOTICE, () => !closed && (!!desktopCard || cards().length > 0))
  }
  const unvoice = session.onVoice(event => {
    if (!pending.has(event.id)) return
    if (event.sentence && !event.sentence.startsWith('Autopilot is off for this workspace.') &&
        !(approvalAnnounced && /\b(?:review|check|confirm|approve)\b.*\b(?:card|screen)\b/iu.test(event.sentence))) speakResult(event.sentence)
    if (event.stop) {
      finish(event.id)
      if (event.stop === 'approval_pending') { if (!approvalAnnounced) sink.speak(APPROVAL_NOTICE); return }
      if (event.stop !== 'completed' && event.stop !== 'cancelled') sink.error(event.stop === 'quota'
        ? 'I reached a usage limit. Check the thread.' : 'I could not finish that request. Check the thread.')
    }
  })
  const unsub = session.subscribe(() => {
    const current = session.getSnapshot().hub.supervisor, old = previous
    previous = current
    if (old.confirmations !== current.confirmations) for (const card of cards()) approval(card.id)
    if (!desktopCard && !cards().length && !current.working) approvalAnnounced = false
    // Snapshot refreshes may replay or batch messages. Seed with history at
    // entry and deduplicate by identity, not text or array position.
    if (!repliesOnly && old.messages !== current.messages) for (const m of current.messages) {
      if (seen.has(m.id)) continue
      seen.add(m.id)
      const cause = m.causalMessageId
      if (m.role === 'system' && cause && !outcomes.has(cause)) {
        const result = m.text.startsWith('Done:') ? 'Done.' : m.text.startsWith('Not done:') ? 'The action failed.'
          : m.text.startsWith('Outcome unknown:') ? 'The outcome is unknown. Please check the task.' : undefined
        if (result) { outcomes.add(cause); speakResult(result) }
      } else if (m.role === 'xerxes' && (!cause || !pending.has(cause) &&
          !current.messages.some(u => u.id === cause && u.role === 'user' && u.source === 'voice'))) {
        const first = prepareCallSpeech(m.text, 240, 150)[0]
        if (first) speakResult(first)
      }
    }
    refresh()
  })
  for (const card of cards()) approval(card.id)
  refresh()
  return {
    approval(id) { desktopCard = id; if (id) approval(id); else if (!cards().length && !previous.working) approvalAnnounced = false },
    interrupted() { /* Keep the pending result, never restart progress narration. */ },
    transcript(text) {
      if (closed || !text.trim()) return
      const intent = voiceIntent(text), command = commands && artemisIntent(text)
      if (commands && command && command.kind !== 'stop') {
        const before = stopRevision
        void commands.local(text).then(message => {
          if (!closed && before === stopRevision) sink.speak(message)
        }, () => { if (!closed && before === stopRevision) sink.error('Could not run that command. Check Xerxes.') })
        return
      }
      if (intent === 'stop' || command?.kind === 'stop') {
        stopRevision++; commands?.interrupt()
        const ids = [...pending.keys()], reviewing = ids.some(id => pending.get(id) === undefined)
        for (const id of ids) finish(id)
        const stops = ids.length ? ids.map(id => session.cancel(id)) : [session.cancel()]
        void Promise.all(stops).then(cancelled => {
          if (!closed) sink.speak(cancelled.some(Boolean) ? 'I requested a stop for the current turn.' : reviewing ? 'Sharing cancelled.' : 'There is no active turn I can stop. Check the task on screen.')
        }, () => { if (!closed) sink.error('I could not stop the current turn.') })
        return
      }
      if (intent === 'answer' && (desktopCard || cards().length)) {
        if (!approvalAnnounced) approval(desktopCard ?? cards()[0]!.id)
        return
      }
      const id = crypto.randomUUID()
      const fail = () => {
        if (pending.has(id)) { finish(id); sink.error('I lost the reply. Please check the thread.') }
      }
      const check = () => {
        if (!pending.has(id)) return
        if (!previous.working) { fail(); return }
        pending.set(id, setTimeout(check, 120_000))
      }
      pending.set(id, undefined)
      refresh()
      const send = async () => {
        const before = stopRevision
        const shot = look ? await look(text) : undefined
        let accepted = false
        try {
          if (closed || !pending.has(id)) return false
          if (before !== stopRevision) { finish(id); return false }
          if (shot && 'error' in shot) { finish(id); sink.speak(shot.error); return false }
          pending.set(id, setTimeout(check, 120_000))
          accepted = await session.send(text, id, shot ? [shot.id] : undefined)
          return accepted
        } finally {
          if (shot && 'id' in shot && !accepted) await commands?.discard(shot.id)
        }
      }
      void send().then(accepted => { if (!accepted) fail() }, fail)
    },
    failed(reason) {
      if (!closed) speechFailure(sink, reason)
    },
    close() {
      closed = true; unvoice(); unsub()
      for (const timer of pending.values()) clearTimeout(timer)
      pending.clear()
    },
  }
}
