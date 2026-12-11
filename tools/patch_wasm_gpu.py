#!/usr/bin/env python3
import pathlib, sys

root = pathlib.Path(__file__).resolve().parents[1]
eigen = root / 'cpp/neuralnet/eigenbackend.cpp'
nneval = root / 'cpp/neuralnet/nneval.cpp'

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
  std::vector<float> gpuPolicy(225);
  std::vector<float> gpuValue(3);
  for(int nIdx = 0; nIdx < batchSize; nIdx++) {
    const float* sp = inputBuffers->spatialInput.data() + inputBuffers->singleInputElts * nIdx;
    const float* gl = inputBuffers->globalInput.data() + inputBuffers->singleInputGlobalElts * nIdx;
    int rc = kg_webgpu_eval(sp, gl, 1, gpuPolicy.data(), gpuValue.data());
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
    eigen.write_text(src)
    print('patched eigenbackend.cpp')
else:
    print('eigenbackend.cpp already patched')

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
else:
    print('nneval.cpp already patched')
