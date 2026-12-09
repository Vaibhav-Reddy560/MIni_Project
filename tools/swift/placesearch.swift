// Places in Bengaluru matching a query, from Apple Maps (MapKit local search) — the same search
// PathOS uses on the phone. Prints JSON: [{"name", "address", "latitude", "longitude"}].
//   placesearch "Phoenix Marketcity"
import Foundation
import MapKit

let query = CommandLine.arguments.dropFirst().joined(separator: " ")
guard !query.isEmpty else { print("[]"); exit(0) }

let request = MKLocalSearch.Request()
request.naturalLanguageQuery = query
request.region = MKCoordinateRegion(center: CLLocationCoordinate2D(latitude: 12.97, longitude: 77.59),
                                    span: MKCoordinateSpan(latitudeDelta: 0.6, longitudeDelta: 0.6))
request.resultTypes = [.pointOfInterest, .address]

var output = "[]"
var done = false
MKLocalSearch(request: request).start { response, _ in
    let items = (response?.mapItems ?? []).prefix(8).compactMap { item -> [String: Any]? in
        let c = item.placemark.coordinate
        // Bengaluru and around only: a place 60 km away isn't where a student is going for class.
        guard abs(c.latitude - 12.97) < 0.55, abs(c.longitude - 77.59) < 0.55 else { return nil }
        let p = item.placemark
        let address = [p.subLocality, p.locality].compactMap { $0 }.joined(separator: ", ")
        return ["name": item.name ?? query, "address": address, "latitude": c.latitude, "longitude": c.longitude]
    }
    if let data = try? JSONSerialization.data(withJSONObject: Array(items)), let text = String(data: data, encoding: .utf8) {
        output = text
    }
    done = true
}
let deadline = Date().addingTimeInterval(12)
while !done && Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.05)) }
print(output)
