// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'

/** Endless loops move in steps of this length, so the window redraws 10 times a second instead of 60. */
export const MOTION_BEAT_MS = 100

type Loop = Pick<Animation, 'effect' | 'ready' | 'startTime'>

/** Moves each endless loop onto the shared beat. Loops that step at different moments would each cause their own redraw. */
export async function alignLoops(animations: readonly Loop[]): Promise<void> {
  await Promise.all(animations.map(async animation => {
    if (animation.effect?.getTiming().iterations !== Infinity) return
    // A loop that is starting or resuming has no start time yet. One cancelled meanwhile no longer matters.
    try { await animation.ready } catch { return }
    const start = animation.startTime
    if (typeof start !== 'number') return
    const aligned = Math.round(start / MOTION_BEAT_MS) * MOTION_BEAT_MS
    if (aligned !== start) animation.startTime = aligned
  }))
}

export function installMotionBeat(doc: Document = document): () => void {
  const onStart = (event: Event): void => {
    const target = event.target
    if (target instanceof Element) void alignLoops(target.getAnimations({ subtree: true }))
  }
  doc.addEventListener('animationstart', onStart)
  // Resuming a paused loop gives it a new start time without an animationstart event.
  const unsubscribe = subscribePerfPaused(() => { if (!pageIsInactive(doc)) void alignLoops(doc.getAnimations()) })
  void alignLoops(doc.getAnimations())
  return () => { doc.removeEventListener('animationstart', onStart); unsubscribe() }
}
