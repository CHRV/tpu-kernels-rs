// Dependency-free stand-in for spdlog: prints the format string, not the arguments.
#pragma once
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
// The plain "{}" substitution the scheduler's three direct fmt::format calls use.
namespace fmt {
inline void format_into(std::ostringstream& out, std::string_view f) { out << f; }
template <typename T, typename... A>
void format_into(std::ostringstream& out, std::string_view f, T&& first, A&&... rest) {
    const auto at = f.find("{}");
    if (at == std::string_view::npos) { out << f; return; }
    out << f.substr(0, at) << first;
    format_into(out, f.substr(at + 2), std::forward<A>(rest)...);
}
template <typename... A> std::string format(std::string_view f, A&&... a) {
    std::ostringstream out;
    format_into(out, f, std::forward<A>(a)...);
    return out.str();
}
}  // namespace fmt
namespace spdlog {
namespace level {
enum level_enum { trace, debug, info, warn, err, critical, off };
inline level_enum from_str(const std::string&) { return info; }
}  // namespace level
inline void set_level(level::level_enum) {}
template <typename... A> void debug(const char*, A&&...) {}
template <typename... A> void info(const char* f, A&&...) { std::fprintf(stderr, "[tokenspeed] %s\n", f); }
template <typename... A> void warn(const char* f, A&&...) { std::fprintf(stderr, "[tokenspeed] warning: %s\n", f); }
template <typename... A> void error(const char* f, A&&...) { std::fprintf(stderr, "[tokenspeed] error: %s\n", f); }
struct logger {
    template <typename... A> void critical(const char* f, A&&...) { std::fprintf(stderr, "[tokenspeed] critical: %s\n", f); }
    void flush() { std::fflush(stderr); }
};
inline std::shared_ptr<logger> default_logger() { static auto l = std::make_shared<logger>(); return l; }
}  // namespace spdlog
