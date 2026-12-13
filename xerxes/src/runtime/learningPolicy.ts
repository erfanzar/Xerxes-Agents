// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const LEARNING_POLICY_TOOLS: ReadonlySet<string> = new Set(['lesson_record', 'lesson_recall', 'lesson_list', 'session_search'])
export interface LearningPolicyInput { readonly tools: ReadonlySet<string>; readonly reflection: 'goals' | 'all' | 'off' }

export function learningPolicyPrompt(input: LearningPolicyInput): string {
  const { tools } = input
  const lessons = tools.has('lesson_record'), recall = tools.has('lesson_recall'), list = tools.has('lesson_list'), search = tools.has('session_search')
  if (!lessons && !recall && !list && !search) return ''
  const lines = ['[Learning policy]', 'You improve across sessions only through what you record now. Treat learning as part of finishing work, not an extra.']
  if (list) lines.push('Read: at the start of non-trivial work, call lesson_list once to scan every lesson title for this workspace (one\nshort row each), then read the ones that match what you are about to touch with lesson_recall and follow them.\nApproved lessons are reviewed guidance; pending ones are unreviewed hints worth checking.')
  if (recall) lines.push('Before: when a task touches an area that went wrong before (a flaky test, a build or deploy step, a tool quirk, a\ncommand that needs special flags), call lesson_recall with a few words for the situation first. Approved lessons for\nthe current message arrive automatically in the turn context; recall also finds pending ones and other cues.')
  if (lessons) lines.push('After: right after a tool call or test proves something reusable, call lesson_record so the host cites that call as\nevidence. Good lessons: a root cause that took more than one attempt to find, a command or flag that works where the\nobvious one fails, an environment or test quirk, a correction the user gave you. Write the general rule, not the\ntask answer. Never record an unverified guess. A person approves lessons before they are injected, so record\nfreely when the evidence is real; one or two per substantive task is normal, zero after a hard-won fix is a miss.\nLessons versus memory: a lesson is an evidence-backed rule about how to work in this workspace; memory files hold\nfacts, decisions and user preferences. Do not write the same thing to both.')
  if (search) lines.push('Context: after a compaction summary, or whenever an exact value, path, error, command or decision from earlier in\nthis session is missing, call session_search before guessing, re-deriving, or asking the user to repeat it.')
  if (input.reflection !== 'off') {
    const when = input.reflection === 'all' ? 'Reflection: after a goal completes or is blocked, and after a long turn (25 tool calls or 20 minutes), the host' : 'Reflection: after a goal completes or is blocked, the host'
    lines.push(`${when}\nreviews the transcript and may propose one skill or agent improvement for a person to approve. You do not call it;\nit can only cite what the transcript shows, so state failures, fixes and the evidence for them plainly.`)
  }
  return lines.join('\n')
}
