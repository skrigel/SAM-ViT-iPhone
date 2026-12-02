import Foundation

/// Separate spatial and pointer histories: their retention windows and order differ.
nonisolated struct FrameBankState: Sendable {
    struct Entry: Sendable {
        let index: Int
        let memory: [Float]
        let position: [Float]
        let pointer: [Float]
    }
    struct Packed: Sendable {
        let count: Int
        let memory: [Float]
        let position: [Float]
        let cosine: [Float]
        let sine: [Float]
    }
    private(set) var prompt: Entry?
    private(set) var recent: [Entry] = []
    private(set) var pointers: [[Float]] = [] // newest first, excluding prompt
    private(set) var nextIndex = 0

    var tokenCount: Int { prompt == nil ? 0 : (1 + recent.count) * 512 + (1 + pointers.count) * 4 }

    mutating func reset() { self = FrameBankState() }

    /// PyTorch caches spatial memory as bfloat16, rounding ties to even.
    nonisolated static func cached(_ value: Float) -> Float {
        let bits = value.bitPattern
        guard value.isFinite else { return value }
        return Float(bitPattern: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) & 0xffff0000)
    }

    mutating func append(memory: [Float], position: [Float], pointer: [Float]) throws {
        guard memory.count == 512 * 64, position.count == 512 * 64, pointer.count == 256,
              memory.allSatisfy(\.isFinite), position.allSatisfy(\.isFinite), pointer.allSatisfy(\.isFinite)
        else { throw FrameBankError.invalidTensor("memory entry") }
        let entry = Entry(index: nextIndex, memory: memory.map(Self.cached), position: position, pointer: pointer)
        if prompt == nil { prompt = entry }
        else {
            recent.append(entry)
            if recent.count > 6 { recent.removeFirst() }
            pointers.insert(pointer, at: 0)
            if pointers.count > 15 { pointers.removeLast() }
        }
        nextIndex += 1
    }

    func pack(temporal: [Float], cosine: [Float], sine: [Float], includeRotary: Bool = true) throws -> Packed {
        guard let prompt, temporal.count == 7 * 64,
              cosine.count == 256 * 128, sine.count == 256 * 128
        else { throw FrameBankError.invalidTensor("host constants or empty bank") }
        let spatial = [prompt] + recent
        let pointerList = [prompt.pointer] + pointers
        let n = spatial.count * 512 + pointerList.count * 4
        var memory = [Float](); memory.reserveCapacity(n * 64)
        var position = [Float](); position.reserveCapacity(n * 64)
        var cos = [Float](repeating: 1, count: includeRotary ? n * 128 : 0)
        var sin = [Float](repeating: 0, count: includeRotary ? n * 128 : 0)
        for (i, entry) in spatial.enumerated() {
            memory.append(contentsOf: entry.memory)
            let temporalIndex = i == 0 ? 6 : nextIndex - entry.index - 1
            guard (0...6).contains(temporalIndex) else { throw FrameBankError.invalidTensor("memory age") }
            for j in 0..<(512 * 64) {
                position.append(entry.position[j] + temporal[temporalIndex * 64 + j % 64])
            }
            let start = (i * 512 + 256) * 128
            if includeRotary {
                cos.replaceSubrange(start..<(start + cosine.count), with: cosine)
                sin.replaceSubrange(start..<(start + sine.count), with: sine)
            }
        }
        for pointer in pointerList { memory.append(contentsOf: pointer) }
        position.append(contentsOf: repeatElement(0, count: pointerList.count * 256))
        return Packed(count: n, memory: memory, position: position, cosine: cos, sine: sin)
    }
}

nonisolated enum FrameBankError: LocalizedError {
    case invalidTensor(String)
    case missingResource(String)
    var errorDescription: String? {
        switch self {
        case .invalidTensor(let name): return "Invalid frame-bank tensor: \(name). Tracking was reset."
        case .missingResource(let name): return "Missing frame-bank resource: \(name). Run the model bundling script."
        }
    }
}
