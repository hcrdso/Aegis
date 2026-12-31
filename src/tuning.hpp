#pragma once

#include <string_view>
#include <vector>

namespace aegis {

struct TunableValue {
    std::string_view name;
    int* value;
    int minimum, maximum;
};

inline std::vector<TunableValue>& tunables() {
    static std::vector<TunableValue> list;
    return list;
}

struct Tunable {
    int value;
    Tunable(std::string_view name, int initial, int minimum, int maximum) : value(initial) { tunables().push_back({name,&value,minimum,maximum}); }
    Tunable(const Tunable&) = delete;
    operator int() const { return value; }
};

}

#ifdef AEGIS_TUNE
#define AEGIS_PARAMETER(name, value, minimum, maximum) Tunable name(#name, value, minimum, maximum)
#else
#define AEGIS_PARAMETER(name, value, minimum, maximum) constexpr int name = value
#endif
