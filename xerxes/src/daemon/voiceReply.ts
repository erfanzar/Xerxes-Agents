// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { prepareCallSpeech } from '../client/callSpeech.js'
import type { SupervisorVoiceTurn } from '../hub/supervisor/runner.js'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import { redactString } from '../security/redact.js'

/** One sink per utterance. Keep raw deltas (including unfinished code blocks)
 * off the wire. Each model call may produce a preamble before a tool call. */
export function voiceReply(messageId: string, emit: (payload: JsonRpcPayload) => void): Omit<SupervisorVoiceTurn, 'isOwner' | 'work'> {
  let pending = '', streamed = false, spoken = 0, ended = false, announced = false
  const send = (payload: JsonRpcPayload) => emit({ kind: 'voice', message_id: messageId, ...payload })
  const speak = (text: string) => {
    for (const sentence of prepareCallSpeech(redactString(text), 480, 190, 120)) {
      if (spoken >= 3) break
      spoken++
      send({ sentence })
    }
  }
  return {
    onQueued() { if (!ended && !announced) { announced = true; send({ sentence: 'I queued that for after the current turn.' }) } },
    onNotice(text) { if (!ended && !announced) { announced = true; send({ sentence: text }) } },
    onAction(summary) {
      if (ended || announced) return
      announced = true
      // Only a short redacted description, never script bodies or tool JSON.
      const label = summary.replace(/^(Run workspace script).*$/iu, '$1')
      const first = prepareCallSpeech(redactString(label), 120, 120)[0]?.replace(/[.!?]+$/u, '')
      send({ sentence: first ? `I'm going to ${first.charAt(0).toLowerCase()}${first.slice(1)}.` : "I'm starting the requested action." })
    },
    onText(delta, toolFree) {
      // The completed response owns the text if tools were available. Even
      // a full sentence can be followed by a tool call in the next delta.
      if (!toolFree || ended || spoken >= 3) return
      streamed = true
      pending = (pending + delta).slice(0, 2048)
      for (;;) {
        const match = /[.!?](?=\s)|[!?]$|(?<!\d)\.$/u.exec(pending)
        if (!match) return
        const part = pending.slice(0, match.index + 1)
        if (part.split('```').length % 2 === 0) return
        speak(part)
        pending = pending.slice(match.index + 1)
      }
    },
    onBoundary(text, final, confirming) {
      if (ended) return
      if (!final) {
        pending = ''; streamed = false
        // Confirmations have a card or a specific Auto action announcement.
        if (!confirming && !announced) { announced = true; send({ sentence: 'Working on it.' }) }
        return
      }
      // complete-only ports fall back to the same sentence path.
      speak((streamed ? pending : text).replace(/```[\s\S]*?(?:```|$)/gu, ' '))
      if (final && !spoken) send({ sentence: 'I left the details in the thread.' })
      pending = ''; streamed = false; spoken = 0
    },
    onEnd(stop) { ended = true; send({ stop }) },
  }
}
