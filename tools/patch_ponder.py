import pathlib

p = pathlib.Path('cpp/wasm_bridge.cpp')
s = p.read_text()

anchor = '''const char* kg_last_error() { return g_lastError.c_str(); }

const char* kg_genmove'''
repl = '''const char* kg_last_error() { return g_lastError.c_str(); }

void kg_ponder() {
  if(g_bot != nullptr) g_bot->ponder();
}

const char* kg_genmove'''
assert anchor in s
s = s.replace(anchor, repl, 1)

s = s.replace('const char* kg_genmove(const char* movesCsv, int pla, double seconds) {', 'const char* kg_genmove(const char* movesCsv, int pla, double seconds, int applyMove) {', 1)

anchor = '''    if(g_bot == nullptr) { snprintf(g_result, sizeof(g_result), "{\\"error\\":\\"not initialized\\"}"); return g_result; }
    string moves'''
repl = '''    if(g_bot == nullptr) { snprintf(g_result, sizeof(g_result), "{\\"error\\":\\"not initialized\\"}"); return g_result; }
    g_bot->stopAndWait();
    string moves'''
assert anchor in s
s = s.replace(anchor, repl, 1)

anchor = '''    snprintf(g_result, sizeof(g_result),
      "{\\"move\\":\\"%s\\",\\"visits\\":%lld,\\"win\\":%.6f,\\"loss\\":%.6f,\\"noResult\\":%.6f}",
      coord.c_str(), (long long)visits,
      haveValues ? values.winValue : 0.0,
      haveValues ? values.lossValue : 0.0,
      haveValues ? values.noResultValue : 0.0);
    return g_result;'''
repl = '''    snprintf(g_result, sizeof(g_result),
      "{\\"move\\":\\"%s\\",\\"visits\\":%lld,\\"win\\":%.6f,\\"loss\\":%.6f,\\"noResult\\":%.6f}",
      coord.c_str(), (long long)visits,
      haveValues ? values.winValue : 0.0,
      haveValues ? values.lossValue : 0.0,
      haveValues ? values.noResultValue : 0.0);
    if(applyMove && move != Board::NULL_LOC) {
      if(g_bot->makeMove(move, p)) {
        g_curMoves.push_back(move);
        g_curToPlay = getOpp(p);
        g_bot->ponder();
      }
    }
    return g_result;'''
assert anchor in s
s = s.replace(anchor, repl, 1)
p.write_text(s)

cm = pathlib.Path('cpp/CMakeLists.txt')
c = cm.read_text()
old = "_kg_init','_kg_genmove','_kg_free','_kg_last_error','_malloc','_free'"
new = "_kg_init','_kg_genmove','_kg_ponder','_kg_free','_kg_last_error','_malloc','_free'"
assert old in c
cm.write_text(c.replace(old, new, 1))
print('ponder patch applied')
