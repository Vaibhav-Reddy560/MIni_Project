// Apple's date detector, as PathOS's ScanHeuristics.eventTimes uses it: the first date in the text
// that isn't already past (a range preferred), with its end when the text gives one.
//
// Reads JSON lines {"text": "...", "now": "ISO-8601"} on stdin; writes {"start": ISO|null, "end": ISO|null}.
// Build: swiftc -O datedetect.swift -o datedetect
import Foundation

let iso = ISO8601DateFormatter()
iso.formatOptions = [.withInternetDateTime]
let detector = try! NSDataDetector(types: NSTextCheckingResult.CheckingType.date.rawValue)

while let line = readLine() {
    guard let data = line.data(using: .utf8),
          let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let text = object["text"] as? String else {
        print("{\"start\":null,\"end\":null}")
        continue
    }
    let now = (object["now"] as? String).flatMap { iso.date(from: $0) } ?? Date()
    let startOfToday = Calendar.current.startOfDay(for: now)
    let found = detector.matches(in: text, range: NSRange(text.startIndex..., in: text)).compactMap { match -> (Date, TimeInterval)? in
        guard let date = match.date, date >= startOfToday else { return nil }
        return (date, match.duration)
    }
    guard let chosen = found.first(where: { $0.1 > 0 }) ?? found.first else {
        print("{\"start\":null,\"end\":null}")
        fflush(stdout)
        continue
    }
    let end = chosen.1 > 0 ? "\"\(iso.string(from: chosen.0.addingTimeInterval(chosen.1)))\"" : "null"
    print("{\"start\":\"\(iso.string(from: chosen.0))\",\"end\":\(end)}")
    fflush(stdout)
}
