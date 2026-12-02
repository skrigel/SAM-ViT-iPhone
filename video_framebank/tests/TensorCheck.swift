import Foundation
import CoreML

@main struct TensorCheck {
    static func main() throws {
        func check(shape: [Int], strides: [Int], expected: [Float]) throws {
            let storage = UnsafeMutablePointer<Float>.allocate(capacity: 8)
            storage.initialize(from: (0..<8).map(Float.init), count: 8)
            defer { storage.deinitialize(count: 8); storage.deallocate() }
            let a = try MLMultiArray(dataPointer: UnsafeMutableRawPointer(storage), shape: shape.map(NSNumber.init),
                                     dataType: .float32, strides: strides.map(NSNumber.init), deallocator: nil)
            let actual = try FrameBankTracker.values(a)
            let original = try FrameBankTracker.values(a, fastPath: false)
            precondition(actual == expected && original == expected)
            storage[0] = .nan
            do {
                _ = try FrameBankTracker.values(a)
                fatalError("Accepted non-finite output")
            } catch FrameBankError.invalidTensor { }
        }
        try check(shape: [2,3], strides: [3,1], expected: [0,1,2,3,4,5])
        try check(shape: [1,2,3], strides: [999,3,1], expected: [0,1,2,3,4,5])
        try check(shape: [2,3], strides: [4,1], expected: [0,1,2,4,5,6])
        try check(shape: [3,2], strides: [1,4], expected: [0,4,1,5,2,6])
        print("Tensor checks passed: contiguous, singleton, padded, transposed, non-finite rejection")
    }
}
