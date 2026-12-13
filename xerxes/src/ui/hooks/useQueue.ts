// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useMemo, useRef, useState } from 'react'

import { appendQueuedMessage, type QueuedMessage, queuedMessage, queuedMessageDisplays, shiftQueuedMessage } from '../domain/queuedMessage.js'

export function removeAtInPlace<T>(arr: T[], i: number): T[] {
  if (i >= 0 && i < arr.length) arr.splice(i, 1)
  return arr
}

export function useQueue() {
  const queueRef = useRef<QueuedMessage[]>([])
  const queueEditRef = useRef<number | null>(null)
  const st = useRef({ active: null as null | string, held: new Set<QueuedMessage>(), queues: new Map<string, QueuedMessage[]>() }).current
  const [queuedDisplay, setQueuedDisplay] = useState<string[]>([])
  const [queueEditIdx, setQueueEditIdx] = useState<number | null>(null)

  const syncQueue = useCallback(() => setQueuedDisplay(queuedMessageDisplays(queueRef.current)), [])
  const setQueueEdit = useCallback((idx: number | null) => { queueEditRef.current = idx; setQueueEditIdx(idx) }, [])

  const activateSessionQueue = useCallback((sessionId: string) => {
    const prev = st.active, held = st.held
    st.held = new Set()
    if (prev === sessionId) return
    if (prev) {
      const kept: QueuedMessage[] = [], carried: QueuedMessage[] = []
      for (const msg of queueRef.current) (held.has(msg) ? carried : kept).push(msg)
      if (kept.length) st.queues.set(prev, kept)
      else st.queues.delete(prev)
      queueRef.current = [...(st.queues.get(sessionId) ?? []), ...carried]
    }
    st.active = sessionId
    st.queues.delete(sessionId)
    setQueueEdit(null)
    syncQueue()
  }, [setQueueEdit, st, syncQueue])

  const holdForSwitch = useCallback((message: QueuedMessage) => {
    st.held.add(message); queueRef.current = appendQueuedMessage(queueRef.current, message); syncQueue()
  }, [st, syncQueue])

  const releaseSwitchHold = useCallback(() => { st.held = new Set() }, [st])

  const enqueue = useCallback((submitText: string, displayText = submitText) => {
    queueRef.current = appendQueuedMessage(queueRef.current, queuedMessage(displayText, submitText)); syncQueue()
  }, [syncQueue])

  const dequeue = useCallback(() => {
    const { message, rest } = shiftQueuedMessage(queueRef.current)
    queueRef.current = rest; syncQueue()
    return message
  }, [syncQueue])

  const replaceQ = useCallback((i: number, submitText: string, displayText = submitText) => {
    const images = queueRef.current[i]?.images
    queueRef.current[i] = { ...queuedMessage(displayText, submitText), ...(images === undefined ? {} : { images }) }
    syncQueue()
  }, [syncQueue])

  const removeQ = useCallback((i: number) => {
    const before = queueRef.current.length
    removeAtInPlace(queueRef.current, i)
    if (queueRef.current.length !== before) syncQueue()
  }, [syncQueue])

  return useMemo(() => ({
    activateSessionQueue, dequeue, enqueue, holdForSwitch, queueEditIdx, queueEditRef,
    queueRef, queuedDisplay, releaseSwitchHold, removeQ, replaceQ, setQueueEdit, syncQueue
  }), [activateSessionQueue, dequeue, enqueue, holdForSwitch, queueEditIdx, queuedDisplay, releaseSwitchHold, removeQ, replaceQ, setQueueEdit, syncQueue])
}
