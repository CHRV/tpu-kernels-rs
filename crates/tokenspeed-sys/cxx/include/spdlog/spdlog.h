// A dependency-free stand-in for spdlog (and the `fmt::format` it bundles),
// for the vendored scheduler: what its sources call, nothing else.
//
// Placeholders are substituted in order: `{}`, and `{:...}` / `{N}` with the
// spec ignored (the value is printed as `operator<<` prints it); `{{` and
// `}}` are braces. A value `operator<<` cannot print is printed as its
// underlying integer if it is an enum, else as `?`. No `<format>`: g++ 11,
// the VMs' compiler, lacks it.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace tokenspeed_log {

template <typename T, typename = void>
struct Streamable : std::false_type {};
template <typename T>
struct Streamable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

template <typename T>
void Put(std::ostream& out, const T& value) {
    if constexpr (Streamable<T>::value) {
        out << value;
    } else if constexpr (std::is_enum_v<T>) {
        out << static_cast<long long>(static_cast<std::underlying_type_t<T>>(value));
    } else {
        out << '?';
    }
}

// Copies `f` up to its next placeholder (unescaping braces) and consumes the
// placeholder; returns whether there was one.
inline bool Literal(std::ostream& out, std::string_view& f) {
    std::size_t i = 0;
    while (i < f.size()) {
        const char c = f[i];
        if ((c == '{' || c == '}') && i + 1 < f.size() && f[i + 1] == c) {
            out << c;
            i += 2;
            continue;
        }
        if (c == '{') {
            const std::size_t close = f.find('}', i);
            if (close == std::string_view::npos) break;
            f.remove_prefix(close + 1);
            return true;
        }
        out << c;
        ++i;
    }
    out << f.substr(i);
    f = {};
    return false;
}

inline void FormatInto(std::ostream& out, std::string_view f) {
    while (Literal(out, f)) {
        out << "{}";  // a placeholder without a value
    }
}

template <typename T, typename... A>
void FormatInto(std::ostream& out, std::string_view f, const T& first, const A&... rest) {
    if (!Literal(out, f)) return;
    Put(out, first);
    FormatInto(out, f, rest...);
}

template <typename... A>
std::string Format(std::string_view f, const A&... args) {
    std::ostringstream out;
    FormatInto(out, f, args...);
    return out.str();
}

}  // namespace tokenspeed_log

namespace fmt {
template <typename... A>
std::string format(std::string_view f, const A&... args) {
    return tokenspeed_log::Format(f, args...);
}
}  // namespace fmt

namespace spdlog {
namespace level {
enum level_enum { trace, debug, info, warn, err, critical, off };
inline level_enum from_str(const std::string& name) {
    if (name == "trace") return trace;
    if (name == "debug") return debug;
    if (name == "warn" || name == "warning") return warn;
    if (name == "error" || name == "err") return err;
    if (name == "critical") return critical;
    if (name == "off") return off;
    return info;
}
}  // namespace level

inline level::level_enum& current_level() {
    static level::level_enum level = level::info;
    return level;
}
inline void set_level(level::level_enum level) { current_level() = level; }

template <typename... A>
void log(level::level_enum level, const char* tag, std::string_view f, const A&... args) {
    if (level < current_level()) return;
    const std::string line = tokenspeed_log::Format(f, args...);
    std::fprintf(stderr, "[tokenspeed] %s%s\n", tag, line.c_str());
}

template <typename... A>
void debug(std::string_view f, const A&... args) { log(level::debug, "debug: ", f, args...); }
template <typename... A>
void info(std::string_view f, const A&... args) { log(level::info, "", f, args...); }
template <typename... A>
void warn(std::string_view f, const A&... args) { log(level::warn, "warning: ", f, args...); }
template <typename... A>
void error(std::string_view f, const A&... args) { log(level::err, "error: ", f, args...); }

struct logger {
    template <typename... A>
    void critical(std::string_view f, const A&... args) { log(level::critical, "critical: ", f, args...); }
    void flush() { std::fflush(stderr); }
};
inline std::shared_ptr<logger> default_logger() {
    static auto instance = std::make_shared<logger>();
    return instance;
}
}  // namespace spdlog
