#!/usr/bin/env python3
import pathlib, sys

root = pathlib.Path(__file__).resolve().parents[1]
eigen = root / 'cpp/neuralnet/eigenbackend.cpp'
nneval = root / 'cpp/neuralnet/nneval.cpp'
lib = root / 'cpp/wasm_gpu_lib.js'
cmake = root / 'cpp/CMakeLists.txt'

helper = r'''// Out-of-line GPU batch entry. Keeping this in a separate function prevents the
// Emscripten optimizer from deleting the imported WebGPU bridge when the caller
// is in nneval.cpp.
bool kg_wasm_gpu_get_output(
  ComputeHandle* computeHandle,
  InputBuffers* inputBuffers,
  int numBatchEltsFilled,
  NNResultBuf** inputBufs,
  vector<NNOutput*>& outputs,
  float* outputPolicys
) {
#if defined(__EMSCRIPTEN__) || defined(KG_WASM_GPU)
  if(computeHandle == NULL || inputBuffers == NULL) return false;
  int batchSize = numBatchEltsFilled;
  if(batchSize <= 0) return false;
  int nnXLen = computeHandle->context->nnXLen;
  int nnYLen = computeHandle->context->nnYLen;
  int gpuCtrl = 0;
  std::vector<float> gpuPolicy(225);
  std::vector<float> gpuValue(3);
  for(int nIdx = 0; nIdx < batchSize; nIdx++) {
    const float* sp = inputBuffers->spatialInput.data() + inputBuffers->singleInputElts * nIdx;
    const float* gl = inputBuffers->globalInput.data() + inputBuffers->singleInputGlobalElts * nIdx;
    int rc = kg_webgpu_eval(sp, gl, 1, gpuPolicy.data(), gpuValue.data(), &gpuCtrl);
    if(rc != 1) return false;
    float* policyProbs = outputPolicys + nIdx * NNPos::MAX_NN_POLICY_SIZE;
    SymmetryHelpers::copyOutputsWithSymmetry(
      gpuPolicy.data(), policyProbs, 1, nnYLen, nnXLen, inputBufs[nIdx]->symmetry);
    policyProbs[225] = -20.0f;
    NNOutput* out = outputs[nIdx];
    out->whiteWinProb = gpuValue[0];
    out->whiteLossProb = gpuValue[1];
    out->whiteNoResultProb = gpuValue[2];
    out->varTimeLeft = 0.0f;
    out->shorttermWinlossError = 0.0f;
  }
  return true;
#else
  (void)computeHandle; (void)inputBuffers; (void)numBatchEltsFilled;
  (void)inputBufs; (void)outputs; (void)outputPolicys;
  return false;
#endif
}

'''

src = eigen.read_text()
if 'kg_wasm_gpu_get_output(' not in src:
    marker = 'void NeuralNet::getOutput('
    if src.count(marker) != 1:
        sys.exit('eigenbackend getOutput marker not unique')
    src = src.replace(marker, helper + marker, 1)

start = src.find('#if defined(__EMSCRIPTEN__) || defined(KG_WASM_GPU)\n#include <emscripten.h>')
if start >= 0:
    end = src.find('});\n#endif', start)
    if end < 0:
        sys.exit('EM_JS block end not found')
    end += len('});\n#endif')
    decl = '''#if defined(__EMSCRIPTEN__) || defined(KG_WASM_GPU)
extern "C" int kg_webgpu_eval(const float* spatial, const float* global, int n, float* policy, float* value, int* ctrl);
#endif'''
    src = src[:start] + decl + src[end:]

src = src.replace('std::vector<float> gpuPolicy(225);', 'int gpuCtrl = 0;\n    std::vector<float> gpuPolicy(225);')
src = src.replace('kg_webgpu_eval(sp, gl, 1, gpuPolicy.data(), gpuValue.data())', 'kg_webgpu_eval(sp, gl, 1, gpuPolicy.data(), gpuValue.data(), &gpuCtrl)')
eigen.write_text(src)
print('patched eigenbackend.cpp')

src = nneval.read_text()
decl = '''#if defined(__EMSCRIPTEN__) || defined(KG_WASM_GPU)
bool kg_wasm_gpu_get_output(ComputeHandle*, InputBuffers*, int, NNResultBuf**, vector<NNOutput*>&, float*);
#endif

'''
if 'bool kg_wasm_gpu_get_output(' not in src:
    marker = 'using namespace std;'
    if src.count(marker) != 1:
        sys.exit('nneval using marker not unique')
    src = src.replace(marker, marker + '\n\n' + decl, 1)
old = '      NeuralNet::getOutput(gpuHandle, buf.inputBuffers, numRows, buf.resultBufs, outputBuf, policyBuf.data());'
new = '''#if defined(__EMSCRIPTEN__) || defined(KG_WASM_GPU)
      bool gpuDone = kg_wasm_gpu_get_output(gpuHandle, buf.inputBuffers, numRows, buf.resultBufs, outputBuf, policyBuf.data());
      if(!gpuDone)
#endif
      NeuralNet::getOutput(gpuHandle, buf.inputBuffers, numRows, buf.resultBufs, outputBuf, policyBuf.data());'''
if old in src:
    src = src.replace(old, new, 1)
    nneval.write_text(src)
print('patched nneval.cpp')

lib.write_text('''mergeInto(LibraryManager.library, {
  kg_webgpu_eval: function(spatial, global, n, policy, value, ctrl) {
    try {
      if (typeof BroadcastChannel === 'undefined') return 0;
      if (!self.__kgGpuBus) self.__kgGpuBus = new BroadcastChannel('kgGpuEvalBus');
      const ctrlArr = new Int32Array(wasmMemory.buffer, ctrl, 1);
      Atomics.store(ctrlArr, 0, 0);
      self.__kgGpuBus.postMessage({type:'eval', spatial, global, n, policy, value, ctrl});
      const r = Atomics.wait(ctrlArr, 0, 0, 180000);
      return Atomics.load(ctrlArr, 0) === 1 ? 1 : 0;
    } catch (e) { return 0; }
  }
});
''')
print('wrote wasm_gpu_lib.js')

src = cmake.read_text()
old = 'target_link_options(katago PRIVATE "-sDISABLE_EXCEPTION_CATCHING=0" "-Wl,--no-gc-sections")'
new = 'target_link_options(katago PRIVATE "-sDISABLE_EXCEPTION_CATCHING=0" "-Wl,--no-gc-sections" "--js-library=${CMAKE_CURRENT_SOURCE_DIR}/wasm_gpu_lib.js")'
if old in src:
    src = src.replace(old, new, 1)
    cmake.write_text(src)
print('patched CMakeLists.txt')
