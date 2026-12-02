import Foundation

@main struct StateCheck {
    static func main() throws {
        var bank = FrameBankState()
        let temporal = (0..<448).map { Float($0 / 64) }
        let cos = [Float](repeating: 0.25, count: 32768), sin = [Float](repeating: 0.75, count: 32768)
        for i in 0..<40 {
            try bank.append(memory: [Float](repeating: Float(i), count: 32768),
                            position: [Float](repeating: 0, count: 32768),
                            pointer: [Float](repeating: Float(i), count: 256))
            let p = try bank.pack(temporal: temporal, cosine: cos, sine: sin)
            let withoutRotary = try bank.pack(temporal: temporal, cosine: cos, sine: sin, includeRotary: false)
            precondition(withoutRotary.count == p.count && bank.tokenCount == p.count)
            precondition(withoutRotary.memory == p.memory && withoutRotary.position == p.position)
            precondition(withoutRotary.cosine.isEmpty && withoutRotary.sine.isEmpty)
            let spatialCount = 1 + min(i, 6), pointerCount = 1 + min(i, 15)
            precondition(p.count == spatialCount * 512 + pointerCount * 4)
            precondition(p.position[0] == 6 && p.memory[0] == 0)
            precondition(p.cosine[0] == 1 && p.cosine[256 * 128] == 0.25)
            for j in 1..<spatialCount {
                precondition(p.memory[j * 32768] == Float(i - min(i, 6) + j))
                precondition(p.position[j * 32768] == Float(spatialCount - j - 1))
            }
            let offset = spatialCount * 32768
            precondition(p.memory[offset] == 0 && p.position[offset] == 0)
            for j in 1..<pointerCount { precondition(p.memory[offset + j * 256] == Float(i - j + 1)) }
        }
        let before = bank.nextIndex
        do { try bank.append(memory: [.nan], position: [], pointer: []); fatalError("accepted malformed tensor") }
        catch { precondition(bank.nextIndex == before) }
        precondition(FrameBankState.cached(Float(bitPattern: 0x3f808000)).bitPattern == 0x3f800000)
        precondition(FrameBankState.cached(Float(bitPattern: 0x3f818000)).bitPattern == 0x3f820000)
        bank.reset()
        precondition(bank.nextIndex == 0 && bank.prompt == nil && bank.recent.isEmpty && bank.pointers.isEmpty)
        print("State checks passed: packing, eviction, pointer order, bfloat16 ties, rejected entry, reset")
    }
}
