from pathlib import Path
p = Path('cpp/wasm_bridge.cpp')
s = p.read_text()
old = '    TimeControls tc = TimeControls::absoluteTime(seconds > 0 ? seconds : 3.0);'
new = '''    Search* searchLimits = const_cast<Search*>(g_bot->getSearch());
    if(searchLimits != nullptr) {
      searchLimits->searchParams.maxTime = seconds > 0 ? seconds : 3.0;
      searchLimits->searchParams.maxPlayouts = 5000;
    }
    TimeControls tc;'''
if old not in s:
    raise SystemExit('time-control anchor not found')
p.write_text(s.replace(old, new, 1))
print('patched search limits')
