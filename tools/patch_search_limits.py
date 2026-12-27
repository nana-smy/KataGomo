from pathlib import Path
p = Path('cpp/wasm_bridge.cpp')
s = p.read_text()
if 'webPlayoutBudget(' not in s:
    raise SystemExit('expected dynamic search budget helper missing in cpp/wasm_bridge.cpp')
print('search limits already handled in cpp/wasm_bridge.cpp (dynamic time-based budget)')
