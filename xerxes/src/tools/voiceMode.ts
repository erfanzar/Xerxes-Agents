// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { normalizeAudioInput, type AudioInput, type TranscriptionPort, type TranscriptionRequest, type TranscriptionResult } from './transcription.js'

export interface VoiceRecorder {
  readonly recording: boolean
  start(signal?: AbortSignal): Promise<void> | void
  stop(signal?: AbortSignal): Promise<AudioInput> | AudioInput
}

export class UnavailableVoiceRecorder implements VoiceRecorder {
  readonly recording = false
  start(): never {
    throw new ConfigurationError('voice.capture', 'no microphone capture adapter is configured; inject a browser, desktop, or hardware VoiceRecorder before enabling voice mode.')
  }
  stop(): never {
    throw new ConfigurationError('voice.capture', 'cannot stop recording because no microphone capture adapter is configured')
  }
}

export interface VoiceModeOptions { readonly recorder: VoiceRecorder; readonly transcription: TranscriptionPort }

export class VoiceModeController {
  private readonly recorder: VoiceRecorder
  private readonly transcription: TranscriptionPort

  constructor(options: VoiceModeOptions) { this.recorder = options.recorder; this.transcription = options.transcription }
  get recording(): boolean { return this.recorder.recording }

  async start(signal?: AbortSignal): Promise<void> {
    if (!this.recorder.recording) await this.recorder.start(signal)
  }

  async stopAndTranscribe(options: Omit<TranscriptionRequest, 'audio'> = {}, signal?: AbortSignal): Promise<TranscriptionResult> {
    if (!this.recorder.recording) throw new ValidationError('voice_mode', 'cannot transcribe because push-to-talk is not recording')
    return this.transcription.transcribe({ ...options, audio: normalizeAudioInput(await this.recorder.stop(signal)) }, signal)
  }
}
