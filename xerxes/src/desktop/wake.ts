// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type WakeName = 'Artemis' | 'Xerxes' | 'both'
export function wakeMatches(words: string, name: WakeName = 'Artemis'): boolean {
  const phrase = words.trim().replace(/^hey[\s,]+/iu, '').replace(/[.!?…]+$/u, '')
  return (name !== 'Xerxes' && /^(?:artemis|artimus|artimuses|art\s+miss|artem\s+is|artemiss|artemys)$/iu.test(phrase)) ||
    (name !== 'Artemis' && /^xerxes$/iu.test(phrase))
}

export function handsFreeCommand(words: string): 'end' | 'mute' | 'ignore' | 'send' {
  const phrase = words.trim().replace(/[.!?…]+$/u, '')
  if (/^(?:mute(?: (?:the )?(?:mic|microphone))?|stop listening|turn off wake word)$/iu.test(phrase)) return 'mute'
  if (/^(?:stop|cancel|hang up|end (?:the )?(?:call|conversation|live voice)|goodbye)$/iu.test(phrase)) return 'end'
  return !phrase || wakeMatches(phrase, 'both') ? 'ignore' : 'send'
}
