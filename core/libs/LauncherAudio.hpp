#ifndef CORE_LIBS_LAUNCHERAUDIO_HPP
#define CORE_LIBS_LAUNCHERAUDIO_HPP

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace launcher_audio {

inline bool SameDeviceName(std::string_view left, std::string_view right) {
    if (left.size() != right.size()) return false;
    for (std::size_t index = 0; index < left.size(); ++index) {
        char a = left[index];
        char b = right[index];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

inline std::optional<std::size_t> FindDevice(const std::vector<std::string>& names, std::string_view wanted) {
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (names[index] == wanted) return index;
    }
    std::optional<std::size_t> match;
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (!SameDeviceName(names[index], wanted)) continue;
        if (match) return std::nullopt;
        match = index;
    }
    return match;
}

inline std::string_view Trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

inline void ReadAudioKey(std::istream& file, std::string_view key, std::string& value) {
    std::string line;
    bool inAudio = false;
    while (std::getline(file, line)) {
        std::string_view content = Trim(line);
        if (content.starts_with("\xEF\xBB\xBF")) content = Trim(content.substr(3));
        if (content.starts_with('[')) {
            inAudio = SameDeviceName(Trim(content.substr(0, content.find(']') + 1)), "[audio]");
            continue;
        }
        const auto separator = content.find('=');
        if (!inAudio || separator == std::string_view::npos) continue;
        const auto found = Trim(content.substr(separator + 1));
        if (SameDeviceName(Trim(content.substr(0, separator)), key) && !found.empty()) value = found;
    }
}

#ifdef _WIN32
inline std::filesystem::path EnvironmentPath(const wchar_t* name) {
    const wchar_t* value = _wgetenv(name);
    return value != nullptr && *value != L'\0' ? std::filesystem::path(value) : std::filesystem::path{};
}

inline void ReadAudioKey(const std::filesystem::path& file, const wchar_t* key, std::string& value) {
    wchar_t text[256];
    if (GetPrivateProfileStringW(L"audio", key, L"", text, 256, file.c_str()) == 0) return;
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    if (bytes <= 1) return;
    value.resize(static_cast<std::size_t>(bytes));
    WideCharToMultiByte(CP_UTF8, 0, text, -1, value.data(), bytes, nullptr, nullptr);
    value.pop_back();
}

inline std::string ChosenDevice(bool input) {
    const wchar_t* key = input ? L"input" : L"output";
    std::string value;
    std::filesystem::path launcher = EnvironmentPath(L"PORT_LAUNCHER_HOME");
    if (launcher.empty()) {
        const auto appData = EnvironmentPath(L"APPDATA");
        if (!appData.empty()) launcher = appData / L"port-launcher";
    }
    if (!launcher.empty()) ReadAudioKey(launcher / L"input.ini", key, value);
    const auto game = EnvironmentPath(L"PORT_INPUT_GAME_DIR");
    if (!game.empty()) ReadAudioKey(game / L"input.ini", key, value);
    return value;
}
#else
inline std::filesystem::path EnvironmentPath(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? std::filesystem::path(value) : std::filesystem::path{};
}

inline void ReadAudioKey(const std::filesystem::path& path, std::string_view key, std::string& value) {
    std::ifstream file(path);
    if (file) ReadAudioKey(file, key, value);
}

inline std::string ChosenDevice(bool input) {
    const std::string_view key = input ? "input" : "output";
    std::string value;
    std::filesystem::path launcher = EnvironmentPath("PORT_LAUNCHER_HOME");
    if (launcher.empty()) {
        const auto home = EnvironmentPath("HOME");
#ifdef __APPLE__
        if (!home.empty()) launcher = home / "Library/Application Support/port-launcher";
#else
        const auto config = EnvironmentPath("XDG_CONFIG_HOME");
        if (!config.empty()) launcher = config / "port-launcher";
        else if (!home.empty()) launcher = home / ".config/port-launcher";
#endif
    }
    if (!launcher.empty()) ReadAudioKey(launcher / "input.ini", key, value);
    const auto game = EnvironmentPath("PORT_INPUT_GAME_DIR");
    if (!game.empty()) ReadAudioKey(game / "input.ini", key, value);
    return value;
}
#endif

}  // namespace launcher_audio

#endif  // CORE_LIBS_LAUNCHERAUDIO_HPP
