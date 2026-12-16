// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { VoiceModelTier } from '../../../client/voiceModelManifest.js'

export interface CallProgress { readonly loaded: number; readonly total: number }
export interface CallAudio { readonly samples: Float32Array; readonly sampleRate: number }

export type CallWorkerRequest =
  | { readonly id: number; readonly type: 'load'; readonly tier: VoiceModelTier; readonly forceWasm?: boolean; readonly recognitionOnly?: boolean }
  | { readonly id: number; readonly type: 'vad' | 'transcribe'; readonly samples: Float32Array }
  | { readonly id: number; readonly type: 'synthesize'; readonly text: string }
  | { readonly id: number; readonly type: 'dispose' | 'reset-vad' | 'cancel' }

export type CallWorkerResponse =
  | { readonly id: number; readonly type: 'progress'; readonly progress: CallProgress }
  | { readonly id: number; readonly type: 'loaded'; readonly tier: VoiceModelTier; readonly notice?: string }
  | { readonly id: number; readonly type: 'probability'; readonly probability: number }
  | { readonly id: number; readonly type: 'transcript'; readonly text: string }
  | { readonly id: number; readonly type: 'retry-wasm' | 'restart-speech' | 'done' }
  | { readonly id: number; readonly type: 'audio'; readonly audio: CallAudio }
  | { readonly id: number; readonly type: 'error'; readonly message: string }

export class CallStepError extends Error {
  constructor(message: string) { super(message); this.name = 'CallStepError' }
}

export function workerFailureMessage(job: string, detail: string): string {
  return job === 'synthesize'
    ? `On-phone speech output failed (${detail}). Choose Light in voice settings to use the phone’s own voice.`
    : `On-phone ${job} failed (${detail}). Reload the app; if it keeps happening, update the Hub so its call models are available.`
}

export interface CallTranscriptionRecovery {
  restarting(): void
  progress(value: CallProgress): void
}

export interface CallModels {
  load(tier: VoiceModelTier, progress: (value: CallProgress) => void, signal: AbortSignal): Promise<{ tier: VoiceModelTier; notice?: string }>
  vad(frame: Float32Array, signal: AbortSignal): Promise<number>
  resetVad(): void
  transcribe(samples: Float32Array, signal: AbortSignal, recovery?: CallTranscriptionRecovery): Promise<string | null>
  streamSpeech?(text: string, signal: AbortSignal): AsyncIterable<CallAudio>
  synthesize(text: string, signal: AbortSignal): Promise<CallAudio>
  dispose(): void
}
