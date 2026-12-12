import Foundation

/// One value of an event's payload: numbers and words, lists of them and, for Apple Health (remote_device_health.py),
/// a workout's numbers by name and a deleted sample's unknown day (null).
enum JSONValue: Codable, Equatable {
    case string(String)
    case int(Int)
    case double(Double)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if value.decodeNil() { self = .null }
        else if let int = try? value.decode(Int.self) { self = .int(int) }
        else if let double = try? value.decode(Double.self) { self = .double(double) }
        else if let array = try? value.decode([JSONValue].self) { self = .array(array) }
        else if let object = try? value.decode([String: JSONValue].self) { self = .object(object) }
        else { self = .string(try value.decode(String.self)) }
    }

    func encode(to encoder: Encoder) throws {
        var value = encoder.singleValueContainer()
        switch self {
        case .string(let text): try value.encode(text)
        case .int(let number): try value.encode(number)
        case .double(let number): try value.encode(number)
        case .array(let array): try value.encode(array)
        case .object(let object): try value.encode(object)
        case .null: try value.encodeNil()
        }
    }
}

/// An event of the INFINITO Device API v1 (remote_device_api.py): what the phone saw or what the person said, when, and
/// how. The server checks it and writes the words of the memory itself; the event_id makes a resend harmless.
struct DeviceEvent: Codable, Equatable, Identifiable {
    var v = 1
    var event_id: String
    var device_id: String
    var capability: String
    var type: String
    var origin: String
    var observed_from: String
    var observed_to: String
    var payload: [String: JSONValue]

    var id: String { event_id }

    init(capability: String, type: String, origin: String = "observed", from: Date, to: Date,
         payload: [String: JSONValue]) {
        event_id = UUID().uuidString.lowercased()
        device_id = Keychain.deviceID
        self.capability = capability
        self.type = type
        self.origin = origin
        observed_from = DeviceEvent.stamp(from)
        observed_to = DeviceEvent.stamp(to)
        self.payload = payload
    }

    /// ISO 8601 with the iPhone's own offset: the server writes the memory's times in the person's hour from it.
    static func stamp(_ date: Date, in zone: TimeZone = .current) -> String {
        let format = ISO8601DateFormatter()
        format.timeZone = zone
        format.formatOptions = [.withInternetDateTime]
        return format.string(from: date)
    }

    /// What the person wrote, said to Siri or shared: their own words, kept as theirs (origin declared).
    static func note(_ text: String, at date: Date = Date()) -> DeviceEvent {
        DeviceEvent(capability: "note", type: "text", origin: "declared", from: date, to: date,
                    payload: ["text": .string(text)])
    }

    /// One notification, as the person's shortcut passes it on (phone.notifications, remote_device_phone.py).
    static func notification(app: String, title: String?, subtitle: String?, text: String?,
                             at date: Date = Date()) -> DeviceEvent {
        var payload: [String: JSONValue] = ["app": .string(app)]
        for (name, value) in [("title", title), ("subtitle", subtitle), ("text", text)] {
            if let value, !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                payload[name] = .string(value)
            }
        }
        return DeviceEvent(capability: "phone.notifications", type: "notification", from: date, to: date,
                           payload: payload)
    }

    /// Apple Health (phone.health, remote_device_health.py): a batch of one type's samples, its deleted samples,
    /// "caught up" (synced) or "erase all".
    static func health(_ type: String, payload: [String: JSONValue], from: Date, to: Date) -> DeviceEvent {
        DeviceEvent(capability: "phone.health", type: type, from: min(from, to), to: to, payload: payload)
    }

    /// An episode of movement: how many shakes, and how the phone lay once still (phone.motion).
    static func motion(shakes: Int, position: String, from: Date, to: Date) -> DeviceEvent {
        DeviceEvent(capability: "phone.motion", type: "episode", from: from, to: to,
                    payload: ["shakes": .int(shakes), "position": .string(position)])
    }
}
