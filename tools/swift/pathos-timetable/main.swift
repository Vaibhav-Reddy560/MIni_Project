// PathOS's own timetable reader, run on image files: the baseline the timetable model must beat.
//
// Compiled together with PathOS's unchanged sources (TableReader.swift, TimetableGrid.swift), read
// from the PathOS repository. It does what TimetableService.readTimetable(from:) does with a photo:
// read every table (as shot and squared up), take teachers from any faculty table, and keep the
// reading with the most classes.
//
// Usage: pathos-timetable image.png [more.png …] → one JSON object per line.
import CoreGraphics
import Foundation
import ImageIO

struct Output: Encodable {
    struct Class: Encodable { let subject: String; let weekday: Int; let start: Int; let end: Int; let room: String?; let teacher: String? }
    let file: String
    let classes: [Class]
    let electives: [[String]]
    let error: String?
}

@main
struct Main {
    static func main() async {
        let encoder = JSONEncoder()
        for path in CommandLine.arguments.dropFirst() {
            var output = Output(file: path, classes: [], electives: [], error: nil)
            if let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
               let image = CGImageSourceCreateImageAtIndex(source, 0, nil) {
                do {
                    let grids = try await TableReader.tables(in: image)
                    let teachers = grids.reduce(into: [String: String]()) { found, grid in
                        found.merge(FacultyTable.teachers(in: grid)) { first, _ in first }
                    }
                    if let reading = grids.compactMap({ $0.reading() }).max(by: { $0.classes.count < $1.classes.count }) {
                        let applied = FacultyTable.apply(teachers, to: reading)
                        output = Output(file: path, classes: applied.classes.map {
                            .init(subject: $0.subject, weekday: $0.weekday, start: $0.start, end: $0.end, room: $0.room, teacher: $0.teacher)
                        }, electives: applied.electives, error: nil)
                    }
                } catch {
                    output = Output(file: path, classes: [], electives: [], error: String(describing: error))
                }
            } else {
                output = Output(file: path, classes: [], electives: [], error: "unreadable image")
            }
            if let data = try? encoder.encode(output), let line = String(data: data, encoding: .utf8) { print(line) }
        }
    }
}
