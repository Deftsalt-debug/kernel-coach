// Lets every version register itself with the test runner instead of defining main().
#pragma once
#include <string>
#include <vector>

namespace kc {
struct Options;
struct Entry { std::string kernel, version; int (*run)(const Options&); };
std::vector<Entry>& registry();
struct Register {
    Register(const char* k, const char* v, int (*run)(const Options&)) { registry().push_back({k, v, run}); }
};
}  // namespace kc
