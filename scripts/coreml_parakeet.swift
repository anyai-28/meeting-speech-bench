import AVFoundation
import Foundation
import FluidAudio

struct ParakeetOutput: Encodable {
    let text: String
    let audio_s: Double
    let processing_s: Double
    let load_s: Double
    let gpu_peak_bytes: Int
}

@main
struct CoreMLParakeet {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard [1, 2].contains(arguments.count) else { throw CocoaError(.fileReadInvalidFileName) }
        ModelHub.offlineMode = true
        let started = ContinuousClock.now
        let models = try await AsrModels.load(from: URL(fileURLWithPath: arguments[0]), version: .tdtJa)
        let manager = AsrManager(models: models)
        let load = seconds(started.duration(to: .now))
        if arguments.count == 2 {
            try await transcribe(arguments[1], manager: manager, load: load)
        } else {
            try write(["load_s": load])
            while let path = readLine(), !path.isEmpty {
                try await transcribe(path, manager: manager, load: load)
            }
        }
    }

    static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
    }

    static func write<T: Encodable>(_ value: T) throws {
        FileHandle.standardOutput.write(try JSONEncoder().encode(value))
        FileHandle.standardOutput.write(Data([10]))
    }

    static func transcribe(_ path: String, manager: AsrManager, load: Double) async throws {
        let input = URL(fileURLWithPath: path)
        let file = try AVAudioFile(forReading: input)
        var decoder = try TdtDecoderState()
        let start = ContinuousClock.now
        let result = try await manager.transcribe(input, decoderState: &decoder)
        try write(ParakeetOutput(
            text: result.text, audio_s: Double(file.length) / file.processingFormat.sampleRate,
            processing_s: seconds(start.duration(to: .now)), load_s: load, gpu_peak_bytes: 0
        ))
    }
}
