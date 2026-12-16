// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Whole, self-contained exchanges only. A prefix cannot rule out a tool
 * request, and even a short answer may refer to a pending decision. */
export function conversationalOnly(text: string): boolean {
  return /^(?:(?:hey|hi|hello)[, ]+)?(?:xerxes[, ]+)?(?:hi|hello|hey|good (?:morning|afternoon|evening)|how are you(?: doing)?|are you there|can you hear me|what did (?:i|you) just say|who are you|thanks|thank you)[.!?]*$/iu.test(text.trim())
}

/** Only a standalone answer can refer to a pending card. Check the live
 * approval state at admission. Classifying a prefix never edits the message. */
export function voiceIntent(text: string): 'stop' | 'answer' | 'work' | 'question' {
  if (conversationalOnly(text)) return 'question'
  const clean = text.trim().toLowerCase().replace(/[.,!?]+/gu, ' ').replace(/\s+/gu, ' ').trim()
    .replace(/^(?:hey )?xerxes /u, '').replace(/ please$/u, '').replace(/’/gu, "'")
  if (/^(?:please )?(?:stop|cancel)(?: that| it| the (?:task|work|turn|command))?(?: now)?$/u.test(clean)) return 'stop'
  const request = clean.replace(/^(?:(?:can|could|would|will) you (?:mind )?|(?:i want|i need|i'd like) you to |let's |please |also |then |next |now |after (?:that|this) |when you(?:'re| are) (?:done|finished) )+/u, '')
  const rest = request.replace(/^(?:(?:yes|yeah|yep|sure|ok|okay|go ahead|do it|no|nope|affirmative|please)(?: |$))+/u, '')
  if (rest !== request && (!rest || rest === 'thanks')) return 'answer'
  const action = rest.replace(/^and /u, '')
  if (/^(?:do it|give permission|(?:i )?(?:approve|confirm|allow|reject|deny|agree|accept|cancel))(?: it| that| this| the (?:request|card|action))?$/u.test(action)) return 'answer'
  if (/^(?:give me (?:an? )?(?:update|status)|tell me|explain|show me|summari[sz]e|what|how|why|where|when|who|which|is|are|has|have|did|does|do you|can|could|would|will)\b/u.test(action)) return 'question'
  if (rest !== request || request !== clean && /^(?:please |(?:can|could|would|will) you |(?:i want|i need|i'd like) you to |let's )/u.test(clean)) return 'work'
  return /^(?:approve|confirm|allow|reject|deny|add|apply|build|change|check|clean|clone|commit|compile|configure|continue|copy|create|debug|delete|deploy|design|disable|download|draft|edit|enable|execute|fetch|find|fix|generate|implement|install|launch|make|merge|move|open|patch|post|prepare|propose|publish|push|queue|read|refactor|remove|rename|replace|rerun|restart|resume|review|run|save|schedule|search|send|set|start|steer|stop|switch|test|update|upgrade|upload|verify|write)\b/u.test(action) ? 'work' : 'question'
}
