// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Private per-recording helper. The renderer owns the microphone. Only mono 16 kHz
// signed PCM arrives over stdin. No recording paths, network recognizer, or tokens.
import AVFoundation
import Foundation
import Speech

struct Failure: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

@main
struct AppleSpeech {
    static func main() async {
        do {
            try await run()
        } catch {
            FileHandle.standardError.write(Data(error.localizedDescription.utf8))
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count == 3, SpeechTranscriber.isAvailable else {
            throw Failure("Apple Speech is unavailable on this Mac.")
        }
        let requested = args[2].isEmpty ? Locale.preferredLanguages.first ?? "en-US" : args[2]
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: requested)) else {
            if await SpeechTranscriber.supportedLocales.isEmpty {
                throw Failure("macOS could not load its speech languages. Check your connection and try again in Settings → Voice.")
            }
            throw Failure("Apple Speech does not support \(requested). Choose another language in Settings → Voice.")
        }
        let live = args[1] == "stream"
        let transcriber = SpeechTranscriber(locale: locale, preset: live ? .progressiveTranscription : .transcription)
        if args[1] == "status" {
            let installed = await SpeechTranscriber.installedLocales.contains(locale)
            print("\(locale.identifier) \(installed ? "installed" : "download required")")
            return
        }
        if args[1] == "prepare" {
            if let assets = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                try await assets.downloadAndInstall()
            }
            return
        }
        guard live || args[1] == "transcribe" else { throw Failure("Unknown Apple Speech operation.") }
        guard let input = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: false),
              let output = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber], considering: input),
              let converter = AVAudioConverter(from: input, to: output) else {
            throw Failure("Apple Speech could not read this recording.")
        }
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        // Keep reading recognition results while the pipe waits for more audio.
        // Each volatile result replaces the current phrase. Only finals append.
        let results = Task.detached {
            var transcript = ""
            for try await result in transcriber.results {
                let text = String(result.text.characters)
                if live {
                    let event = try JSONEncoder().encode(Phrase(text: text, final: result.isFinal))
                    FileHandle.standardOutput.write(event + Data([10]))
                } else if result.isFinal {
                    transcript += text
                }
            }
            return transcript
        }
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        try await analyzer.start(inputSequence: stream)
        defer { continuation.finish() }
        try feed(continuation, input: input, output: output, converter: converter)
        continuation.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()
        let transcript = try await results.value
        if !live { print(transcript) }
    }

    struct Phrase: Encodable {
        let text: String
        let final: Bool
    }

    static func feed(_ continuation: AsyncStream<AnalyzerInput>.Continuation, input: AVAudioFormat,
                     output: AVAudioFormat, converter: AVAudioConverter) throws {
        // Pipe writes can split a sample. Retain any odd byte until the next
        // read, and drain the resampler at EOF even on an exact block boundary.
        var pending = Data()
        var received = 0
        while true {
            let block = FileHandle.standardInput.availableData
            received += block.count
            let eof = block.isEmpty
            guard received <= 16000 * 2 * 301, !eof || (received > 0 && received.isMultiple(of: 2)) else {
                throw Failure("Invalid or oversized microphone recording.")
            }
            pending.append(block)
            let count = pending.count / 2
            if count == 0 && !eof { continue }
            let frames = AVAudioFrameCount(count)
            guard let source = AVAudioPCMBuffer(pcmFormat: input, frameCapacity: max(1, frames)),
                  let samples = source.int16ChannelData?[0] else {
                throw Failure("Could not allocate the speech buffer.")
            }
            source.frameLength = frames
            pending.copyBytes(to: UnsafeMutableRawPointer(samples).assumingMemoryBound(to: UInt8.self), count: count * 2)
            pending = Data(pending.dropFirst(count * 2))
            var supplied = count == 0
            // A resampler can retain a partial output block between input
            // buffers. Drain every full block and signal end only on the last.
            while true {
                guard let target = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: 1024) else {
                    throw Failure("Could not allocate the conversion buffer.")
                }
                var error: NSError?
                let status = converter.convert(to: target, error: &error) { _, flag in
                    if supplied {
                        flag.pointee = eof ? .endOfStream : .noDataNow
                        return nil
                    }
                    supplied = true
                    flag.pointee = .haveData
                    return source
                }
                if let error { throw error }
                guard status != .error else { throw Failure("Could not convert microphone audio.") }
                if target.frameLength > 0 { continuation.yield(AnalyzerInput(buffer: target)) }
                if status != .haveData { break }
            }
            if eof { break }
        }
    }
}
