#pragma once
#include <string>
void configure_ep_binding(int threads,const char* affinity);
std::string ep_binding_json();
