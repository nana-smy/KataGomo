#!/usr/bin/env python3
import pathlib, sys
root = pathlib.Path(__file__).resolve().parents[1]
p = root / 'cpp/neuralnet/eigenbackend.cpp'
s = p.read_text()
anchor = 'extern "C" int kg_webgpu_eval(const float* spatial, const float* global, int n, float* policy, float* value, int* ctrl);'
if 'g_wasmGpuEnabled' not in s:
    if anchor not in s:
        sys.exit('gpu extern anchor missing')
    s = s.replace(anchor, anchor + '''
static bool g_wasmGpuEnabled = false;
extern "C" void kg_set_gpu_enabled(int v) { g_wasmGpuEnabled = (v != 0); }''', 1)
    s = s.replace('bool gpuOk = true;', 'bool gpuOk = g_wasmGpuEnabled;')
    s = s.replace('if(batchSize <= 0) return false;', 'if(batchSize <= 0) return false;\n  if(!g_wasmGpuEnabled) return false;')
    p.write_text(s)
    print('gated GPU bridge')
else:
    print('GPU gating already present')

c = root / 'cpp/CMakeLists.txt'
t = c.read_text()
old = "'_kg_last_error','_malloc','_free'"
if "_kg_set_gpu_enabled" not in t:
    if old in t:
        t = t.replace(old, "'_kg_last_error','_kg_set_gpu_enabled','_malloc','_free'", 1)
        c.write_text(t)
        print('exported kg_set_gpu_enabled')
    else:
        sys.exit('export anchor missing')
else:
    print('export already present')
