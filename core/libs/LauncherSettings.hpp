#ifndef CORE_LIBS_LAUNCHERSETTINGS_HPP
#define CORE_LIBS_LAUNCHERSETTINGS_HPP

#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <istream>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
extern "C" __declspec(dllimport) unsigned long __stdcall GetPrivateProfileSectionW(const wchar_t* appName, wchar_t* returned, unsigned long size, const wchar_t* fileName);
#endif

namespace launcher_settings {

using Section = std::map<std::string, std::string, std::less<>>;

inline char LowerAscii(char character) {
    return character >= 'A' && character <= 'Z' ? static_cast<char>(character - 'A' + 'a') : character;
}

inline std::string Lower(std::string_view text) {
    std::string result(text);
    for (auto& character : result) character = LowerAscii(character);
    return result;
}

inline bool SameText(std::string_view left, std::string_view right) {
    if (left.size() != right.size()) return false;
    for (std::size_t index = 0; index < left.size(); ++index) {
        if (LowerAscii(left[index]) != LowerAscii(right[index])) return false;
    }
    return true;
}

inline std::optional<std::size_t> FindDevice(const std::vector<std::string>& names, std::string_view wanted) {
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (names[index] == wanted) return index;
    }
    std::optional<std::size_t> match;
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (!SameText(names[index], wanted)) continue;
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

inline void ApplyEntry(std::string_view line, Section& values) {
    const auto content = Trim(line);
    if (content.empty() || content.front() == ';' || content.front() == '#') return;
    const auto separator = content.find('=');
    if (separator == std::string_view::npos) return;
    const auto key = Trim(content.substr(0, separator));
    const auto value = Trim(content.substr(separator + 1));
    if (!key.empty() && !value.empty()) values[Lower(key)] = std::string(value);
}

inline void ReadSection(std::istream& file, std::string_view section, Section& values) {
    const std::string header = "[" + std::string(section) + "]";
    std::string line;
    bool inSection = false;
    bool first = true;
    while (std::getline(file, line)) {
        std::string_view content = Trim(line);
        if (first && content.starts_with("\xEF\xBB\xBF")) content = Trim(content.substr(3));
        first = false;
        if (content.starts_with('[')) {
            inSection = SameText(Trim(content.substr(0, content.find(']') + 1)), header);
            continue;
        }
        if (inSection) ApplyEntry(content, values);
    }
}

inline std::string Value(const Section& values, std::string_view key) {
    const auto found = values.find(Lower(key));
    return found != values.end() ? found->second : std::string{};
}

inline std::optional<int> Number(const Section& values, std::string_view key, int minimum, int maximum) {
    const auto text = Value(values, key);
    int parsed = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, parsed);
    if (text.empty() || result.ec != std::errc{} || result.ptr != end) return std::nullopt;
    return parsed < minimum ? minimum : parsed > maximum ? maximum : parsed;
}

#ifdef _WIN32
inline std::filesystem::path EnvironmentPath(const wchar_t* name) {
    const wchar_t* value = _wgetenv(name);
    return value != nullptr && *value != L'\0' ? std::filesystem::path(value) : std::filesystem::path{};
}

inline void ReadSection(const std::filesystem::path& file, std::string_view section, Section& values) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(file, error)) return;
    const auto name = std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(section.data()), section.size())).wstring();
    std::wstring text(4096, L'\0');
    for (;;) {
        const auto length = GetPrivateProfileSectionW(name.c_str(), text.data(), static_cast<unsigned long>(text.size()), file.c_str());
        if (length + 2u < text.size() || text.size() >= (1u << 22u)) {
            text.resize(length);
            break;
        }
        text.assign(text.size() * 2u, L'\0');
    }
    std::size_t start = 0;
    while (start < text.size()) {
        auto end = text.find(L'\0', start);
        if (end == std::wstring::npos) end = text.size();
        const auto entry = std::filesystem::path(text.substr(start, end - start)).u8string();
        ApplyEntry(std::string_view(reinterpret_cast<const char*>(entry.data()), entry.size()), values);
        start = end + 1;
    }
}

inline std::vector<std::filesystem::path> Files() {
    std::vector<std::filesystem::path> files;
    std::filesystem::path launcher = EnvironmentPath(L"PORT_LAUNCHER_HOME");
    if (launcher.empty()) {
        const auto appData = EnvironmentPath(L"APPDATA");
        if (!appData.empty()) launcher = appData / L"port-launcher";
    }
    if (!launcher.empty()) files.push_back(launcher / L"input.ini");
    const auto game = EnvironmentPath(L"PORT_INPUT_GAME_DIR");
    if (!game.empty()) files.push_back(game / L"input.ini");
    return files;
}
#else
inline std::filesystem::path EnvironmentPath(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? std::filesystem::path(value) : std::filesystem::path{};
}

inline void ReadSection(const std::filesystem::path& path, std::string_view section, Section& values) {
    std::ifstream file(path);
    if (file) ReadSection(file, section, values);
}

inline std::vector<std::filesystem::path> Files() {
    std::vector<std::filesystem::path> files;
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
    if (!launcher.empty()) files.push_back(launcher / "input.ini");
    const auto game = EnvironmentPath("PORT_INPUT_GAME_DIR");
    if (!game.empty()) files.push_back(game / "input.ini");
    return files;
}
#endif

inline Section Read(std::string_view section) {
    Section values;
    for (const auto& file : Files()) ReadSection(file, section, values);
    return values;
}

inline std::string ChosenAudioDevice(bool input) {
    return Value(Read("audio"), input ? "input" : "output");
}

}  // namespace launcher_settings

#endif  // CORE_LIBS_LAUNCHERSETTINGS_HPP
