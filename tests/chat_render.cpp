// Test tool: reads {"messages":..,"tools":..,"effort":..,"preserve_thinking":..} on stdin, prints the
// rendered prompt (or "ERROR: ..."). Original code.
#include "chat.h"
#include <cstdio>
#include <iostream>
#include <iterator>
using namespace qe;
int main() {
    std::string in((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    JValue j;
    std::string err;
    if (!json_parse(in, &j, &err)) { std::printf("ERROR: %s", err.c_str()); return 1; }
    ChatOptions o;
    o.effort = j.get_str("effort", "high");
    o.preserve_thinking = j.get_bool("preserve_thinking", true);
    std::vector<ChatSeg> s;
    if (!render_chat(ChatFormat(), *j.get("messages"), j.get("tools"), o, &s, &err)) { std::printf("ERROR: %s", err.c_str()); return 1; }
    std::fwrite(join_segs(s).data(), 1, join_segs(s).size(), stdout);
    return 0;
}
