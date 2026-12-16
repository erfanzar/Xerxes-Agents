// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Sent when the runtime restarts a turn it cut off. That turn continues; it is not new work. */
export const TURN_RESUME_PROMPT = '[The Xerxes runtime restarted (an update) while you were working on this task, and your previous turn was cut off. Its last step may be incomplete, and any subagents or background commands it started were stopped. Check the transcript above and the workspace state, then continue the task from where it stopped. Do not redo work that already finished.]';
