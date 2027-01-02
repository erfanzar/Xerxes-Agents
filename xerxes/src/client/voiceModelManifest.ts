// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Pinned on-phone voice model manifest (sizes + sha256) served same-origin under `/voice-models/`. Browser-safe. */

export interface VoiceModelFile { readonly path: string; readonly size: number; readonly sha256: string }
export interface VoiceModel { readonly repo: string; readonly revision: string; readonly dtype: 'fp32' | 'q8'; readonly license: string; readonly files: readonly VoiceModelFile[] }
export type VoiceModelId = 'vad' | 'tts'
export type VoiceModelTier = 'standard' | 'light'
export interface ResolvedVoiceModelFile { readonly id: VoiceModelId; readonly model: VoiceModel; readonly file: VoiceModelFile }

export const VOICE_MODELS: Readonly<Record<VoiceModelId, VoiceModel>> = Object.freeze({
  vad: {
    repo: 'onnx-community/silero-vad', revision: 'e71cae966052b992a7eca6b17738916ce0eca4ec', dtype: 'fp32', license: 'MIT',
    files: [{ path: 'onnx/model.onnx', size: 2243022, sha256: 'a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808' }],
  },
  tts: {
    repo: 'onnx-community/Kokoro-82M-v1.0-ONNX', revision: '1939ad2a8e416c0acfeecc08a694d14ef25f2231', dtype: 'q8', license: 'Apache-2.0',
    files: [
      { path: 'config.json', size: 44, sha256: 'df34b4f930b23447cd4dc410fabfb42eb3f24e803e6c3f97d618fb359380a36f' },
      { path: 'tokenizer.json', size: 3497, sha256: '77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34' },
      { path: 'tokenizer_config.json', size: 113, sha256: 'be1cb066d6ef6b074b3f15e6a6dd21ac88ff3cdaedf325f0aaed686c70f75d20' },
      { path: 'onnx/model_quantized.onnx', size: 92361116, sha256: 'fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478' },
      { path: 'voices/af_heart.bin', size: 522240, sha256: 'd583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b' },
    ],
  },
} satisfies Record<VoiceModelId, VoiceModel>)

export const VOICE_CALL_TTS_VOICE = 'af_heart'
export const VOICE_MODEL_TIERS: Readonly<Record<VoiceModelTier, readonly VoiceModelId[]>> = Object.freeze({ standard: ['vad', 'tts'], light: ['vad'] })
export const VOICE_MODELS_PATH_PREFIX = '/voice-models/'

export const voiceModelFileUrlPath = (model: VoiceModel, path: string): string => `${VOICE_MODELS_PATH_PREFIX}${model.repo}/resolve/${model.revision}/${path}`
export const tierDownloadBytes = (tier: VoiceModelTier): number => VOICE_MODEL_TIERS[tier].reduce((sum, id) => sum + VOICE_MODELS[id].files.reduce((s, f) => s + f.size, 0), 0)

export function resolveVoiceModelFile(relative: string): ResolvedVoiceModelFile | undefined {
  if (relative.length > 300 || /[\0\\]|(^|\/)\.\.?(\/|$)/u.test(relative)) return undefined
  const match = /^([A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)\/resolve\/([0-9a-f]{40}|main)\/(.+)$/u.exec(relative)
  if (!match) return undefined
  const [, repo, revision, path] = match
  for (const id of Object.keys(VOICE_MODELS) as VoiceModelId[]) {
    const model = VOICE_MODELS[id]
    if (model.repo !== repo || (revision !== 'main' && revision !== model.revision)) continue
    const file = model.files.find(c => c.path === path)
    if (file) return { id, model, file }
  }
  return undefined
}
