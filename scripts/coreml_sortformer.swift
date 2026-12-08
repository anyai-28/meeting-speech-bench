import AVFoundation
import CoreML
import Foundation
import FluidAudio

struct SpeakerEvent: Encodable {
    let speaker: String
    let start: Double
    let end: Double
    let released_s: Double
}

struct DiarizationOutput: Encodable {
    let events: [SpeakerEvent]
    let processing_s: Double
    let audio_s: Double
    let load_s: Double
    let gpu_peak_bytes: Int?
    let stream_started_s: Double
}

enum CommandError: Error {
    case usage, audioFormat
}

@main
struct CoreMLSortformer {
    static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count == 3, ["offline", "paced"].contains(args[0]) else { throw CommandError.usage }
        let paced = args[0] == "paced"
        let memory = MetalPeak()
        let started = ContinuousClock.now
        let preset: SortformerConfig = paced ? .fastV2 : .highContextV2
        let diarizer = SortformerDiarizer(config: preset)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = SortformerModels.recommendedComputeUnits(for: preset)
        let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: configuration)
        diarizer.initialize(models: try SortformerModels(config: preset, main: model))
        let loaded = seconds(started.duration(to: .now))

        let file = try AVAudioFile(forReading: URL(fileURLWithPath: args[2]))
        let format = file.processingFormat
        let rate = format.sampleRate
        guard rate == 16_000, format.channelCount == 1,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(file.length))
        else { throw CommandError.audioFormat }
        try file.read(into: buffer)
        guard let samples = buffer.floatChannelData?[0] else { throw CommandError.audioFormat }
        let audio = Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
        let duration = Double(audio.count) / rate
        var released: [UUID: Double] = [:]
        var processing = 0.0
        let wallStart = Date().timeIntervalSince1970
        let origin = ContinuousClock.now
        let timeline: DiarizerTimeline
        if paced {
            let packet = Int(rate / 10)
            for left in stride(from: 0, to: audio.count, by: packet) {
                let right = min(left + packet, audio.count)
                try await ContinuousClock().sleep(until: origin.advanced(by: .seconds(Double(right) / rate)))
                let start = ContinuousClock.now
                let update = try diarizer.process(samples: audio[left..<right], sourceSampleRate: rate)
                let finished = ContinuousClock.now
                processing += seconds(start.duration(to: finished))
                for segment in update?.finalizedSegments ?? [] where released[segment.id] == nil {
                    released[segment.id] = seconds(origin.duration(to: finished))
                }
            }
            let start = ContinuousClock.now
            _ = try diarizer.finalizeSession()
            processing += seconds(start.duration(to: .now))
            timeline = diarizer.timeline
        } else {
            timeline = try diarizer.processComplete(audio, sourceSampleRate: rate)
            processing = seconds(origin.duration(to: .now))
        }
        let finished = seconds(origin.duration(to: .now))
        let events = timeline.speakers.values.flatMap(\.finalizedSegments).compactMap { segment -> SpeakerEvent? in
            let start = Double(segment.startTime)
            let end = min(Double(segment.endTime), duration)
            guard start < end else { return nil }
            return SpeakerEvent(speaker: "speaker_\(segment.speakerIndex)", start: start, end: end,
                                released_s: released[segment.id] ?? finished)
        }.sorted { ($0.start, $0.speaker) < ($1.start, $1.speaker) }
        let output = DiarizationOutput(events: events, processing_s: processing, audio_s: duration,
                                       load_s: loaded, gpu_peak_bytes: memory.bytes,
                                       stream_started_s: wallStart)
        FileHandle.standardOutput.write(try JSONEncoder().encode(output))
    }
}
