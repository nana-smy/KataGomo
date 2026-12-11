const SHADERS = {
  conv: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let oc = gid.x; let p = gid.y;
  if (oc >= pr.cout || p >= pr.p) { return; }
  let px = p % 15u; let py = p / 15u;
  var acc: f32 = 0.0;
  for (var ic:u32=0u; ic<pr.cin; ic++) {
    for (var ky:u32=0u; ky<pr.k; ky++) {
      for (var kx:u32=0u; kx<pr.k; kx++) {
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          let v = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
          let wi = oc * (pr.cin * pr.k * pr.k) + ic * (pr.k * pr.k) + ky * pr.k + kx;
          acc = acc + v * w[wi];
        }
      }
    }
  }
  if (pr.acc != 0u) { out[oc * pr.p + p] = out[oc * pr.p + p] + acc; }
  else { out[oc * pr.p + p] = acc; }
}`,
  conv1: `
struct Params { cin:u32, cout:u32, p:u32, acc:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let oc = gid.x; let p = gid.y;
  if (oc >= pr.cout || p >= pr.p) { return; }
  var acc: f32 = 0.0;
  for (var ic:u32=0u; ic<pr.cin; ic++) {
    acc = acc + inp[ic * pr.p + p] * w[oc * pr.cin + ic];
  }
  if (pr.acc != 0u) { out[oc * pr.p + p] = out[oc * pr.p + p] + acc; }
  else { out[oc * pr.p + p] = acc; }
}`,
  norm: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> pr: Params;
fn tanhF(x:f32) -> f32 { let xc = clamp(x, -20.0, 20.0); let e = exp(2.0 * xc); return (e - 1.0) / (e + 1.0); }
fn mishF(x:f32) -> f32 {
  var sp = log(1.0 + exp(min(x, 20.0)));
  if (x > 20.0) { sp = x; }
  return x * tanhF(sp);
}
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  out[idx] = mishF(inp[idx] * scale[c] + bias[c]);
}`,
  act: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
fn tanhF(x:f32) -> f32 { let xc = clamp(x, -20.0, 20.0); let e = exp(2.0 * xc); return (e - 1.0) / (e + 1.0); }
fn mishF(x:f32) -> f32 {
  var sp = log(1.0 + exp(min(x, 20.0)));
  if (x > 20.0) { sp = x; }
  return x * tanhF(sp);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= pr.c * pr.p) { return; }
  out[i] = mishF(inp[i]);
}`,
  gpool: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
var<workgroup> sums: array<f32, 256>;
var<workgroup> maxs: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = wid.x;
  var s = 0.0; var m = -1e30;
  if (lid < 225u) { let v = inp[c * 225u + lid]; s = v; m = v; }
  sums[lid] = s; maxs[lid] = m;
  workgroupBarrier();
  var stride:u32 = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) { sums[lid] = sums[lid] + sums[lid + stride]; maxs[lid] = max(maxs[lid], maxs[lid + stride]); }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lid == 0u) {
    let mean = sums[0] / 225.0;
    out[c] = mean;
    out[pr.c + c] = mean * 0.1;
    out[pr.c * 2u + c] = maxs[0];
  }
}`,
  vpool: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
var<workgroup> sums: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = wid.x;
  var s = 0.0;
  if (lid < 225u) { s = inp[c * 225u + lid]; }
  sums[lid] = s;
  workgroupBarrier();
  var stride:u32 = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) { sums[lid] = sums[lid] + sums[lid + stride]; }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lid == 0u) {
    let mean = sums[0] / 225.0;
    out[c] = mean;
    out[pr.c + c] = mean * 0.1;
    out[pr.c * 2u + c] = mean * -0.09;
  }
}`,
  matmul: `
struct Params { ic:u32, oc:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= pr.oc) { return; }
  var s = 0.0;
  for (var i:u32=0u; i<pr.ic; i++) { s = s + inp[i] * w[o * pr.ic + i]; }
  out[o] = s;
}`,
  addvec: `
struct Params { c:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  out[idx] = inp[idx] + vec[c];
}`
};

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    if (f === 0) return s ? -0 : 0;
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
function weightData(id) {
  const w = GPU.meta.weights[id];
  if (!w) throw new Error('missing weight ' + id);
  const data = new Float32Array(w.n);
  const raw = GPU.raw;
  for (let i = 0; i < w.n; i++) data[i] = f16ToF32(raw[w.off + i]);
  return data;
}
function getWeight(id) {
  if (GPU.weights.has(id)) return GPU.weights.get(id);
  const data = weightData(id);
  const buf = GPU.device.createBuffer({size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'w:' + id});
  GPU.device.queue.writeBuffer(buf, 0, data);
  GPU.gpuBytes += data.byteLength;
  GPU.weights.set(id, buf);
  return buf;
}
function getTensor(name, c, p) {
  const key = name;
  if (GPU.tensors.has(key)) return GPU.tensors.get(key);
  const buf = GPU.device.createBuffer({size: Math.max(4, c * p * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: 't:' + name});
  GPU.tensors.set(key, buf);
  GPU.gpuBytes += Math.max(4, c * p * 4);
  return buf;
}
function uniform(vals) {
  const buf = GPU.device.createBuffer({size: Math.max(16, Math.ceil(vals.length * 4 / 16) * 16), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
  GPU.device.queue.writeBuffer(buf, 0, new Uint32Array(vals));
  return buf;
}
function makePipeline(kind) {
  if (GPU.pipelines[kind]) return GPU.pipelines[kind];
  const module = GPU.device.createShaderModule({code: SHADERS[kind]});
  const pipeline = GPU.device.createComputePipeline({layout: 'auto', compute: {module, entryPoint: 'main'}});
  GPU.pipelines[kind] = pipeline;
  return pipeline;
}
function bindGroup(kind, entries) {
  return GPU.device.createBindGroup({layout: makePipeline(kind).getBindGroupLayout(0), entries});
}
function prepareOps() {
  GPU.prepared = [];
  const m = GPU.meta;
  for (const op of m.ops) {
    if (op.op === 'conv') {
      const inp = getTensor(op.in, op.cin, op.p || P);
      const out = getTensor(op.out, op.cout, op.p || P);
      const w = getWeight(op.w);
      const one = op.k === 1 && (op.pad || 0) === 0;
      const ub = one ? uniform([op.cin, op.cout, op.p || P, op.acc ? 1 : 0])
                     : uniform([op.cin, op.cout, op.k, op.pad, op.acc ? 1 : 0, op.p || P]);
      const bg = bindGroup(one ? 'conv1' : 'conv', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:w}},
        {binding:2, resource:{buffer:out}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:one ? 'conv1' : 'conv', bg, x:Math.ceil(op.cout/16), y:Math.ceil((op.p||P)/16)});
    } else if (op.op === 'norm') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const sc = getWeight(op.scale), bi = getWeight(op.bias);
      const ub = uniform([c, p]);
      const bg = bindGroup('norm', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:sc}},
        {binding:2, resource:{buffer:bi}}, {binding:3, resource:{buffer:out}},
        {binding:4, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'norm', bg, x:Math.ceil(c/16), y:Math.ceil(p/16)});
    } else if (op.op === 'act') {
      const c = op.c, p = op.p || 1;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const ub = uniform([c, p]);
      const bg = bindGroup('act', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:out}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'act', bg, x:Math.ceil(c*p/64), y:1});
    } else if (op.op === 'gpool') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c*3, 1);
      const ub = uniform([c, p]);
      const bg = bindGroup('gpool', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:out}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'gpool', bg, x:c, y:1});
    } else if (op.op === 'vpool') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c*3, 1);
      const ub = uniform([c, p]);
      const bg = bindGroup('vpool', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:out}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'vpool', bg, x:c, y:1});
    } else if (op.op === 'matmul') {
      const inp = getTensor(op.in, op.ic, 1);
      const out = getTensor(op.out, op.oc, 1);
      const w = getWeight(op.w);
      const ub = uniform([op.ic, op.oc]);
      const bg = bindGroup('matmul', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:w}},
        {binding:2, resource:{buffer:out}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'matmul', bg, x:Math.ceil(op.oc/64), y:1});
    } else if (op.op === 'addvec') {
      const c = op.c, p = op.p || 1;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const vec = GPU.meta.weights[op.vec] ? getWeight(op.vec) : getTensor(op.vec, c, 1);
      const ub = uniform([c, p]);
      const bg = bindGroup('addvec', [
        {binding:0, resource:{buffer:inp}}, {binding:1, resource:{buffer:vec}},
        {binding:2, resource:{buffer:out}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'addvec', bg, x:Math.ceil(c/16), y:Math.ceil(p/16)});
    } else {
      throw new Error('unknown op ' + op.op);
    }
  }
}


const P = 225;
const GPU = {
  device:null, adapter:null, meta:null, raw:null,
  weights:new Map(), tensors:new Map(), prepared:[], pipelines:{}, gpuBytes:0
};

async function loadModel() {
  const adapter = await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
  if (!adapter) throw new Error('no WebGPU adapter');
  if (adapter.isFallbackAdapter || /swiftshader|software/i.test(String((adapter.info&&(adapter.info.description||adapter.info.architecture))||''))) throw new Error('software WebGPU adapter; use CPU backend');
  const device = await adapter.requestDevice();
  GPU.adapter = adapter; GPU.device = device;
  const meta = await (await fetch('./dist/model.json', {cache:'force-cache'})).json();
  GPU.meta = meta;
  const res = await fetch('./dist/model.f16.bin.gz', {cache:'force-cache'});
  if (!res.ok) throw new Error('weights HTTP ' + res.status);
  const blob = await res.blob();
  const stream = blob.stream().pipeThrough(new DecompressionStream('gzip'));
  const buf = await new Response(stream).arrayBuffer();
  GPU.raw = new Uint16Array(buf);
  prepareOps();
  GPU.ready = true;
}

async function readTensor(name, c, p) {
  const src = typeof name === 'string' ? getTensor(name, c, p) : name;
  const bytes = Math.max(4, c * p * 4);
  const staging = GPU.device.createBuffer({size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'read:' + name});
  const enc = GPU.device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, bytes);
  GPU.device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0, bytes));
  staging.unmap();
  staging.destroy();
  return out;
}

async function runEval(spatial, global, outPolicy, outValue) {
  const inp = getTensor('spatial', 22, P);
  GPU.device.queue.writeBuffer(inp, 0, spatial);
  const glob = getTensor('global', 39, 1);
  GPU.device.queue.writeBuffer(glob, 0, global);
  const enc = GPU.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  for (const it of GPU.prepared) {
    pass.setPipeline(makePipeline(it.kind));
    pass.setBindGroup(0, it.bg);
    pass.dispatchWorkgroups(it.x, it.y, 1);
  }
  pass.end();
  GPU.device.queue.submit([enc.finish()]);
  await GPU.device.queue.onSubmittedWorkDone();
  const policy = await readTensor(GPU.meta.policy, 1, P);
  const value = await readTensor(GPU.meta.value, 3, 1);
  outPolicy.set(policy.subarray(0, P));
  outValue.set(value.subarray(0, 3));
}

let SAB = null, CTRL = null, F32 = null;
let WASM_F32 = null;
const INPUT_OFF = 4, OUTPUT_OFF = 4 + 22*225 + 39;

async function runShared(msg) {
  const t0=performance.now();
  self.postMessage({type:'gpu-debug',text:'eval start'});
  const ctrl = new Int32Array(WASM_F32 ? WASM_F32.buffer : msg.buffer, msg.ctrl, 1);
  try {
    if (!GPU.ready || !WASM_F32) throw new Error('gpu wasm not ready');
    const spOff = msg.spatial >> 2;
    const glOff = msg.global >> 2;
    const polOff = msg.policy >> 2;
    const valOff = msg.value >> 2;
    const spatial = WASM_F32.subarray(spOff, spOff + 22*225);
    const global = WASM_F32.subarray(glOff, glOff + 39);
    const outPolicy = WASM_F32.subarray(polOff, polOff + 225);
    const outValue = WASM_F32.subarray(valOff, valOff + 3);
    await runEval(spatial, global, outPolicy, outValue);
    Atomics.store(ctrl, 0, 1);
    Atomics.notify(ctrl, 0);
    self.postMessage({type:'gpu-debug',text:'eval done ' + Math.round(performance.now()-t0) + 'ms'});
  } catch (err) {
    self.postMessage({type:'gpu-debug',text:'eval error '+(err&&err.message||err)});
    Atomics.store(ctrl, 0, -1);
    Atomics.notify(ctrl, 0);
    throw err;
  }
}

if (typeof BroadcastChannel !== 'undefined') {
  const BUS = new BroadcastChannel('kgGpuEvalBus');
  BUS.onmessage = (e) => {
    if (e.data && e.data.type === 'eval') runShared(e.data).catch(()=>{});
  };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      await loadModel();
      self.postMessage({type:'ready', bytes:GPU.raw.byteLength, gpuBytes:GPU.gpuBytes});
    } else if (msg.type === 'wasm') {
      WASM_F32 = new Float32Array(msg.buffer);
      self.postMessage({type:'wasmReady', bytes:msg.buffer.byteLength});
    } else if (msg.type === 'sab') {
      SAB = msg.sab; CTRL = new Int32Array(SAB, 0, 4); F32 = new Float32Array(SAB, 0);
    } else if (msg.type === 'eval') {
      if (!GPU.ready || !SAB) throw new Error('gpu not ready');
      const spatial = F32.subarray(INPUT_OFF, INPUT_OFF + 22*225);
      const global = F32.subarray(INPUT_OFF + 22*225, INPUT_OFF + 22*225 + 39);
      const outPolicy = F32.subarray(OUTPUT_OFF, OUTPUT_OFF + 225);
      const outValue = F32.subarray(OUTPUT_OFF + 225, OUTPUT_OFF + 228);
      await runEval(spatial, global, outPolicy, outValue);
      Atomics.store(CTRL, 2, 1);
      Atomics.notify(CTRL, 2);
    }
  } catch (err) {
    self.postMessage({type:'error', error:String(err && err.stack || err)});
    if (msg.type === 'eval') { Atomics.store(CTRL, 2, -1); Atomics.notify(CTRL, 2); }
  }
};
