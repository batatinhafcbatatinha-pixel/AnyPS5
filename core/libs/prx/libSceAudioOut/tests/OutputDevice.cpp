#include "prx/libSceAudioOut/include/OutputDevice.hpp"
#include "LauncherAudio.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* reason) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", reason);
        std::exit(1);
    }
}

}

int main() {
    const std::vector<std::string> devices{"Built-in Audio", "USB Headset"};
    require(FindOutputDevice(devices, "USB Headset") == std::optional<std::size_t>{1}, "a listed device is found by its exact name");
    require(FindOutputDevice(devices, "usb headset") == std::nullopt, "device names are matched exactly, not by case");
    require(FindOutputDevice(devices, "Missing") == std::nullopt, "an unlisted device is not found");
    require(FindOutputDevice({}, "Built-in Audio") == std::nullopt, "an empty device list finds nothing");
    require(launcher_audio::FindDevice(devices, "usb headset") == std::optional<std::size_t>{1}, "a launcher choice is matched without case");
    require(launcher_audio::FindDevice({"Mic", "mic"}, "mic") == std::optional<std::size_t>{1}, "an exact launcher match wins over a case match");
    require(launcher_audio::FindDevice({"Mic", "MIC"}, "mic") == std::nullopt, "an ambiguous launcher choice is not found");
    require(launcher_audio::FindDevice(devices, "Missing") == std::nullopt, "an unlisted launcher choice is not found");
    std::istringstream ini("output=Ignored\n[input]\noutput=Pad\n[Audio]\r\n Output = USB Headset \r\ninput=\n[other]\ninput=Ignored\n");
    std::string output = "Default";
    std::string input = "Default";
    launcher_audio::ReadAudioKey(ini, "output", output);
    ini.clear();
    ini.seekg(0);
    launcher_audio::ReadAudioKey(ini, "input", input);
    require(output == "USB Headset", "the [audio] output key is read trimmed and without case");
    require(input == "Default", "an empty [audio] key keeps the earlier choice");
    std::puts("audio output device selection passed");
    return 0;
}
