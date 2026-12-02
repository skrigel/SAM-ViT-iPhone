import Foundation

@main struct ReplayCheck {
    static func main() throws {
        let args = CommandLine.arguments
        let cancelled = ReplayControl()
        cancelled.cancel()
        do {
            _ = try ReplayBenchmark.run(control: cancelled) { _ in }
            fatalError("Cancelled replay ran")
        } catch is CancellationError { }
        let url = try ReplayBenchmark.run(control: ReplayControl(), experiment: args.contains("--rotary-cache") ? .rotaryCache : .inputBuffer,
            fixtureDirectory: URL(fileURLWithPath: args[1]),
            modelDirectory: URL(fileURLWithPath: args[2]),
            outputDirectory: URL(fileURLWithPath: args[3])) { print($0); fflush(stdout) }
        let report = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let rows = report["records"] as! [[String: Any]]
        let framesPerPass = report["frames_per_pass"] as! Int
        precondition(rows.count == 4 * framesPerPass)
        for (i, row) in rows.enumerated() {
            precondition(row["pass"] as! Int == i / framesPerPass)
            precondition(row["frame"] as! Int == i % framesPerPass)
            precondition(row["variant"] as! String == ([0,3].contains(i / framesPerPass) ? "A-original" : "B-fast"))
            precondition(row["mask_different_pixels"] as! Int == 0)
            precondition(row["total_ms"] as! Double > 0)
        }
        print("Replay checks passed: cancellation, ABBA order, all timed frames, exact masks, saved report", url.path)
    }
}
