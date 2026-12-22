// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <string>
#include <vector>

std::vector<std::string> rc_files(const std::vector<std::string>& dirs);
void* rc_module(const std::string& path);
void* rc_symbol(void* handle, const char* name);
inline void rc_release(void*) {}
