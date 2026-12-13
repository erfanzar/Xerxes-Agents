// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { OpenAiCompatibleImageGenerationPort, serializableImageGenerationResult, type ImageGenerationPort } from './imageGeneration.js'
import { optionalInteger, optionalString, requireRange, requiredString } from './inputs.js'
import { decodeMediaBase64, type HttpMediaClientOptions } from './mediaHttp.js'
import { sEnum, sInt, sNum, sStr, toolDef } from './schemaKit.js'
import { OpenAiCompatibleTranscriptionPort, serializableTranscription, type TranscriptionPort } from './transcription.js'
import { normalizeAudioFormat, OpenAiCompatibleTextToSpeechPort, serializableSynthesizedAudio, type TextToSpeechPort } from './tts.js'
import { AnthropicVisionPort, OpenAiCompatibleVisionPort, serializableVisionAnalysis, visionImageFromBase64, visionImageFromUrl, type VisionPort } from './vision.js'

const DEFAULT_IMAGE_SIZE = '1024x1024', DEFAULT_IMAGE_MEDIA_TYPE = 'image/png', DEFAULT_VISION_QUESTION = 'Describe this image in detail.', DEFAULT_AUDIO_MEDIA_TYPE = 'audio/wav', DEFAULT_AUDIO_FILENAME = 'audio.wav'

export const IMAGE_GENERATE_DEFINITION: ToolDefinition = toolDef('image_generate', 'Generate one or more images through a configured image-generation provider.', {
  prompt: sStr('Non-empty image description.'), size: sStr('Provider-supported image dimensions.', { default: DEFAULT_IMAGE_SIZE }),
  n: sInt(undefined, { minimum: 1, maximum: 10, default: 1 }), model: sStr('Optional image-model override.'),
}, ['prompt'])

export const VISION_ANALYZE_DEFINITION: ToolDefinition = toolDef('vision_analyze', 'Ask a separate vision model about one image, registered only when the host sets XERXES_MEDIA_BASE_URL and XERXES_MEDIA_API_KEY. Pass exactly one of image_url (absolute HTTP(S)) or image_b64; both or neither is refused. The image and question are sent to that external endpoint, so never pass screenshots or files holding secrets or private data the user did not agree to share. The answer is another model\'s description, not ground truth: verify details (text, numbers) that matter. There is no file-path argument; read a local image as base64 yourself first.', {
  image_url: sStr('Absolute HTTP(S) image URL. Mutually exclusive with image_b64.'), image_b64: sStr('Base64 image payload. Mutually exclusive with image_url.'),
  image_media_type: sStr(undefined, { default: DEFAULT_IMAGE_MEDIA_TYPE }), question: sStr(undefined, { default: DEFAULT_VISION_QUESTION }),
  model: sStr('Optional vision-model override.'), max_tokens: sInt(undefined, { minimum: 1, maximum: 16384 }),
})

export const TEXT_TO_SPEECH_DEFINITION: ToolDefinition = toolDef('text_to_speech', 'Synthesize speech through the host-configured OpenAI-compatible media endpoint (XERXES_MEDIA_BASE_URL + XERXES_MEDIA_API_KEY). It returns base64 audio in the tool result and writes no file, so a long text produces a very large result that costs context; keep inputs short and save the audio yourself if it must persist. voice and model are provider-specific names; an unknown one fails at the provider. The text is sent to that external endpoint.', {
  text: sStr('Non-empty text to speak.'), voice: sStr('Provider voice identifier.'),
  audio_format: sEnum(['aac', 'flac', 'mp3', 'opus', 'pcm', 'wav'], undefined, { default: 'mp3' }), model: sStr('Optional TTS-model override.'),
}, ['text'])

export const TRANSCRIBE_AUDIO_DEFINITION: ToolDefinition = toolDef('transcribe_audio', 'Transcribe audio through the host-configured OpenAI-compatible media endpoint (XERXES_MEDIA_BASE_URL + XERXES_MEDIA_API_KEY). audio_b64 is the whole file base64-encoded — there is no path argument, so encode the file yourself and set media_type/filename to match its real format, or the provider may reject or misdecode it. The audio is sent to that external endpoint. temperature must be 0 to 1; language is an optional ISO hint, not a translation request.', {
  audio_b64: sStr('Non-empty base64 audio payload.'), media_type: sStr(undefined, { default: DEFAULT_AUDIO_MEDIA_TYPE }),
  filename: sStr(undefined, { default: DEFAULT_AUDIO_FILENAME }), model: sStr('Optional transcription-model override.'),
  language: sStr('Optional ISO language hint.'), prompt: sStr('Optional provider transcription hint.'), temperature: sNum(undefined, { minimum: 0, maximum: 1 }),
}, ['audio_b64'])

export const MEDIA_TOOL_DEFINITIONS: readonly ToolDefinition[] = [IMAGE_GENERATE_DEFINITION, VISION_ANALYZE_DEFINITION, TEXT_TO_SPEECH_DEFINITION, TRANSCRIBE_AUDIO_DEFINITION]

export interface MediaToolPorts { readonly imageGeneration?: ImageGenerationPort; readonly textToSpeech?: TextToSpeechPort; readonly transcription?: TranscriptionPort; readonly vision?: VisionPort }
export interface OpenAiCompatibleMediaToolsOptions extends HttpMediaClientOptions {
  readonly imageModel?: string; readonly transcriptionModel?: string; readonly ttsModel?: string; readonly ttsVoice?: string; readonly visionMaxTokens?: number; readonly visionModel?: string
}

export function createOpenAiCompatibleMediaTools(o: OpenAiCompatibleMediaToolsOptions): MediaToolPorts {
  return {
    imageGeneration: new OpenAiCompatibleImageGenerationPort({ ...o, ...(o.imageModel === undefined ? {} : { defaultModel: o.imageModel }) }),
    textToSpeech: new OpenAiCompatibleTextToSpeechPort({ ...o, ...(o.ttsModel === undefined ? {} : { defaultModel: o.ttsModel }), ...(o.ttsVoice === undefined ? {} : { defaultVoice: o.ttsVoice }) }),
    transcription: new OpenAiCompatibleTranscriptionPort({ ...o, ...(o.transcriptionModel === undefined ? {} : { defaultModel: o.transcriptionModel }) }),
    vision: new OpenAiCompatibleVisionPort({ ...o, ...(o.visionMaxTokens === undefined ? {} : { defaultMaxTokens: o.visionMaxTokens }), ...(o.visionModel === undefined ? {} : { defaultModel: o.visionModel }) }),
  }
}

export const createAnthropicVisionTool = (options: ConstructorParameters<typeof AnthropicVisionPort>[0]): VisionPort => new AnthropicVisionPort(options)
export const MEDIA_BASE_URL_ENV = 'XERXES_MEDIA_BASE_URL'
export const MEDIA_API_KEY_ENV = 'XERXES_MEDIA_API_KEY'

export function mediaToolsFromEnv(env: Readonly<Record<string, string | undefined>>): MediaToolPorts | undefined {
  const baseUrl = env[MEDIA_BASE_URL_ENV]?.trim() ?? '', apiKey = env[MEDIA_API_KEY_ENV]?.trim() ?? ''
  if (!baseUrl || !apiKey) return undefined
  const m = (k: string) => env[k]?.trim() || undefined
  const visionModel = m('XERXES_MEDIA_VISION_MODEL'), ttsModel = m('XERXES_MEDIA_TTS_MODEL'), transcriptionModel = m('XERXES_MEDIA_TRANSCRIPTION_MODEL')
  const { imageGeneration: _, ...ports } = createOpenAiCompatibleMediaTools({
    apiKey, baseUrl, providerName: 'media',
    ...(visionModel === undefined ? {} : { visionModel }), ...(ttsModel === undefined ? {} : { ttsModel }), ...(transcriptionModel === undefined ? {} : { transcriptionModel }),
  })
  return ports
}

export function registerMediaTools(registry: ToolRegistry, ports: MediaToolPorts): void {
  if (ports.imageGeneration) { const p = ports.imageGeneration; registry.register(IMAGE_GENERATE_DEFINITION, i => imageGenerateTool(i, p)) }
  if (ports.vision) { const p = ports.vision; registry.register(VISION_ANALYZE_DEFINITION, i => visionAnalyzeTool(i, p)) }
  if (ports.textToSpeech) { const p = ports.textToSpeech; registry.register(TEXT_TO_SPEECH_DEFINITION, i => textToSpeechTool(i, p)) }
  if (ports.transcription) { const p = ports.transcription; registry.register(TRANSCRIBE_AUDIO_DEFINITION, i => transcribeAudioTool(i, p)) }
}

export async function imageGenerateTool(inputs: JsonObject, port: ImageGenerationPort): Promise<JsonObject> {
  const model = optionalString(inputs, 'model')
  return serializableImageGenerationResult(await port.generate({
    prompt: requiredString(inputs, 'prompt'), size: optionalString(inputs, 'size') ?? DEFAULT_IMAGE_SIZE,
    count: requireRange(optionalInteger(inputs, 'n', 1), 'n', 1, 10), ...(model === undefined ? {} : { model }),
  }))
}

export async function visionAnalyzeTool(inputs: JsonObject, port: VisionPort): Promise<JsonObject> {
  const imageUrl = optionalString(inputs, 'image_url'), imageB64 = optionalString(inputs, 'image_b64'), hasUrl = Boolean(imageUrl?.trim())
  if (hasUrl === Boolean(imageB64?.trim())) throw new ValidationError('image', 'requires exactly one of image_url or image_b64')
  const image = hasUrl && imageUrl ? visionImageFromUrl(imageUrl) : visionImageFromBase64(imageB64 ?? '', optionalString(inputs, 'image_media_type') ?? DEFAULT_IMAGE_MEDIA_TYPE)
  const model = optionalString(inputs, 'model'), maxTokens = inputs.max_tokens === undefined ? undefined : requireRange(optionalInteger(inputs, 'max_tokens', 1), 'max_tokens', 1, 16_384)
  return serializableVisionAnalysis(await port.analyze({
    image, prompt: optionalString(inputs, 'question') ?? DEFAULT_VISION_QUESTION, ...(model === undefined ? {} : { model }), ...(maxTokens === undefined ? {} : { maxTokens }),
  }))
}

export async function textToSpeechTool(inputs: JsonObject, port: TextToSpeechPort): Promise<JsonObject> {
  const voice = optionalString(inputs, 'voice'), model = optionalString(inputs, 'model')
  return serializableSynthesizedAudio(await port.synthesize({
    text: requiredString(inputs, 'text'), format: normalizeAudioFormat(optionalString(inputs, 'audio_format') ?? 'mp3'),
    ...(voice === undefined ? {} : { voice }), ...(model === undefined ? {} : { model }),
  }))
}

export async function transcribeAudioTool(inputs: JsonObject, port: TranscriptionPort): Promise<JsonObject> {
  const model = optionalString(inputs, 'model'), language = optionalString(inputs, 'language'), prompt = optionalString(inputs, 'prompt'), temp = inputs.temperature
  if (temp !== undefined && (typeof temp !== 'number' || !Number.isFinite(temp))) throw new ValidationError('temperature', 'must be a finite number', temp)
  if (temp !== undefined && (temp < 0 || temp > 1)) throw new ValidationError('temperature', 'must be a number from 0 to 1', temp)
  return serializableTranscription(await port.transcribe({
    audio: { bytes: decodeMediaBase64(requiredString(inputs, 'audio_b64'), 'audio_b64'), filename: optionalString(inputs, 'filename') ?? DEFAULT_AUDIO_FILENAME, mediaType: optionalString(inputs, 'media_type') ?? DEFAULT_AUDIO_MEDIA_TYPE },
    ...(model === undefined ? {} : { model }), ...(language === undefined ? {} : { language }), ...(prompt === undefined ? {} : { prompt }), ...(temp === undefined ? {} : { temperature: temp }),
  }))
}
