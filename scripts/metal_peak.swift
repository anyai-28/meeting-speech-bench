import Foundation
import Metal

final class MetalPeak: @unchecked Sendable {
    private let device = MTLCreateSystemDefaultDevice()
    private let lock = NSLock()
    private let timer = DispatchSource.makeTimerSource()
    private var maximum = 0

    init() {
        timer.schedule(deadline: .now(), repeating: .milliseconds(50))
        timer.setEventHandler { [weak self] in self?.sample() }
        timer.activate()
    }

    deinit { timer.cancel() }

    func sample() {
        if let size = device?.currentAllocatedSize {
            lock.withLock { maximum = max(maximum, size) }
        }
    }

    var bytes: Int? {
        sample()
        return device == nil ? nil : lock.withLock { maximum }
    }
}
