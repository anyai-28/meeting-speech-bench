import AVFoundation
import Foundation
import Speech

struct TranscriptEvent: Encodable {
    let text: String
    let start: Double
    let end: Double
    let display_s: Double
    let final: Bool
}

struct Transcript: Encodable {
    let text: String
    let events: [TranscriptEvent]
    let audio_s: Double
    let elapsed_s: Double
    let load_s: Double
    let gpu_peak_bytes: Int?
    let stream_started_s: Double
}

enum CommandError: Error {
    case usage, japaneseUnavailable, missingAsset, incompatibleFormat, emptyInput
}

@main
struct AppleSpeech {
    static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    static func push(
        _ file: AVAudioFile, format: AVAudioFormat, paced: Bool, origin: ContinuousClock.Instant,
        into input: AsyncStream<AnalyzerInput>.Continuation
    ) async throws {
        defer { input.finish() }
        let rate = file.processingFormat.sampleRate
        let count = AVAudioFrameCount(rate / 10)
        let convert: (AVAudioPCMBuffer, AVAudioFramePosition) throws -> [AnalyzerInput]
        let flush: () throws -> [AnalyzerInput]
        if #available(macOS 27, *) {
            let converter = AnalyzerInputConverter(analyzerFormat: format)
            convert = { buffer, start in
                try converter.convert(buffer, at: AVAudioTime(sampleTime: start, atRate: rate))
            }
            flush = { try converter.flush() }
        } else {
            guard file.processingFormat == format else { throw CommandError.incompatibleFormat }
            convert = { buffer, start in
                let time = CMTime(value: start, timescale: CMTimeScale(rate))
                return [AnalyzerInput(buffer: buffer, bufferStartTime: time)]
            }
            flush = { [] }
        }
        while file.framePosition < file.length {
            guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: count) else {
                throw CommandError.incompatibleFormat
            }
            let start = file.framePosition
            try file.read(into: buffer)
            if buffer.frameLength == 0 {
                throw CommandError.emptyInput
            }
            if paced {
                try await ContinuousClock().sleep(until: origin.advanced(by: .seconds(Double(file.framePosition) / rate)))
            }
            for packet in try convert(buffer, start) {
                input.yield(packet)
            }
        }
        for packet in try flush() {
            input.yield(packet)
        }
    }

    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args == ["install"] || (args.count == 2 && ["offline", "paced", "unpaced"].contains(args[0])) else {
            throw CommandError.usage
        }
        let memory = MetalPeak()
        let started = ContinuousClock.now
        guard SpeechTranscriber.isAvailable,
              let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "ja-JP"))
        else { throw CommandError.japaneseUnavailable }
        let mode = args[0]
        let progressive = mode == "paced" || mode == "unpaced"
        let transcriber = SpeechTranscriber(
            locale: locale, transcriptionOptions: [],
            reportingOptions: progressive ? [.volatileResults] : [], attributeOptions: [.audioTimeRange]
        )
        if mode == "install" {
            if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                try await request.downloadAndInstall()
            }
            print("\(locale.identifier) \(await AssetInventory.status(forModules: [transcriber]))")
            return
        }
        guard await AssetInventory.status(forModules: [transcriber]) == .installed else {
            throw CommandError.missingAsset
        }
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: args[1]))
        let rate = file.processingFormat.sampleRate
        guard rate == 16_000, file.processingFormat.channelCount == 1,
              let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber],
                                                                         considering: file.processingFormat)
        else { throw CommandError.incompatibleFormat }
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        try await analyzer.prepareToAnalyze(in: format)
        let loaded = seconds(started.duration(to: .now))
        let wallStart = Date().timeIntervalSince1970
        let origin = ContinuousClock.now
        let reader = Task {
            var events: [TranscriptEvent] = []
            for try await result in transcriber.results {
                let start = result.range.start.seconds
                let end = result.range.end.seconds
                if start.isFinite && end.isFinite {
                    events.append(TranscriptEvent(text: String(result.text.characters), start: start, end: end,
                                                  display_s: seconds(origin.duration(to: .now)), final: result.isFinal))
                }
            }
            return events
        }
        if progressive {
            let (stream, input) = AsyncStream<AnalyzerInput>.makeStream()
            try await analyzer.start(inputSequence: stream)
            try await push(file, format: format, paced: mode == "paced", origin: origin, into: input)
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        } else if let last = try await analyzer.analyzeSequence(from: file) {
            try await analyzer.finalizeAndFinish(through: last)
        } else {
            await analyzer.cancelAndFinishNow()
        }
        let events = try await reader.value
        let transcript = Transcript(
            text: events.filter(\.final).sorted { $0.start < $1.start }.map(\.text).joined(),
            events: events, audio_s: Double(file.length) / rate,
            elapsed_s: seconds(origin.duration(to: .now)), load_s: loaded, gpu_peak_bytes: memory.bytes,
            stream_started_s: wallStart
        )
        let output = try JSONEncoder().encode(transcript)
        FileHandle.standardOutput.write(output)
    }
}
