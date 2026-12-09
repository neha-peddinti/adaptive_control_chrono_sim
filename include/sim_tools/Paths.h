#pragma once
// Package-relative file paths, so nothing depends on where the workspace lives.
//
// Resolution order for the package root:
//   1. $CHRONO_SIM_PKG_DIR, if set (e.g. to run a copied binary elsewhere)
//   2. CHRONO_SIM_PKG_DIR compile definition = this package's source directory
//      (set in CMakeLists.txt)

#include <cstdlib>
#include <filesystem>
#include <string>

#ifndef CHRONO_SIM_PKG_DIR
#error "CHRONO_SIM_PKG_DIR must be defined by CMakeLists.txt"
#endif

namespace sim_tools {

inline std::string PackageDir() {
    if (const char* env = std::getenv("CHRONO_SIM_PKG_DIR"); env && *env)
        return env;
    return CHRONO_SIM_PKG_DIR;
}

// PackagePath("meshes/wheel.png") -> <pkg>/meshes/wheel.png
inline std::string PackagePath(const std::string& relative) {
    return (std::filesystem::path(PackageDir()) / relative).string();
}

// <pkg>/data_collection/logs, created if missing.
inline std::string LogsDir() {
    std::filesystem::path dir = std::filesystem::path(PackageDir()) / "data_collection" / "logs";
    std::filesystem::create_directories(dir);
    return dir.string();
}

}  // namespace sim_tools
