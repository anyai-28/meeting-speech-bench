import Foundation
import WhisperKit

struct WhisperResult: Encodable {
    let text: String
    let processing_s: Double
    let gpu_peak_bytes: Int?
}

func write<T: Encodable>(_ value: T) throws {
    FileHandle.standardOutput.write(try JSONEncoder().encode(value))
    FileHandle.standardOutput.write(Data([10]))
}

func seconds(_ duration: Duration) -> Double {
    let parts = duration.components
    return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
}

@main
struct CoreMLWhisper {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count == 2 else { throw CocoaError(.fileReadInvalidFileName) }
        let memory = MetalPeak()
        let started = ContinuousClock.now
        let model = try await WhisperKit(WhisperKitConfig(
            modelFolder: arguments[0], tokenizerFolder: URL(fileURLWithPath: arguments[1]),
            verbose: false, logLevel: .none, load: true, download: false
        ))
        try write(["load_s": seconds(started.duration(to: .now))])
        while let input = readLine(), !input.isEmpty {
            let began = ContinuousClock.now
            let result = try await model.transcribe(audioPath: input, decodeOptions: DecodingOptions(language: "ja"))
            let text = result.flatMap(\.segments).map(\.text).joined()
            try write(WhisperResult(text: text, processing_s: seconds(began.duration(to: .now)),
                                    gpu_peak_bytes: memory.bytes))
        }
    }
}
