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
  convT: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 1088>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y;
  let lin = ty * 16u + tx;
  let oc0 = wid.x * 64u; let p0 = wid.y * 64u;
  let K = pr.cin * pr.k * pr.k;
  var acc: array<f32, 16>;
  for (var z:u32=0u; z<16u; z++) { acc[z] = 0.0; }
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<4u; t++) {
      let ai = lin + t * 256u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ar * 17u + ac] = av;
      let bi = lin + t * 256u;
      let br = bi / 64u; let bc = bi % 64u;
      var bv: f32 = 0.0;
      let kk = k0 + br;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / (pr.k * pr.k);
        let rem = kk % (pr.k * pr.k);
        let ky = rem / pr.k; let kx = rem % pr.k;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          bv = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
        }
      }
      Bs[bi] = bv;
    }
    workgroupBarrier();
    for (var q:u32=0u; q<16u; q++) {
      let a0 = As[(tx * 4u + 0u) * 17u + q];
      let a1 = As[(tx * 4u + 1u) * 17u + q];
      let a2 = As[(tx * 4u + 2u) * 17u + q];
      let a3 = As[(tx * 4u + 3u) * 17u + q];
      let b0 = Bs[q * 64u + ty * 4u + 0u];
      let b1 = Bs[q * 64u + ty * 4u + 1u];
      let b2 = Bs[q * 64u + ty * 4u + 2u];
      let b3 = Bs[q * 64u + ty * 4u + 3u];
      acc[0] = acc[0] + a0 * b0; acc[1] = acc[1] + a0 * b1; acc[2] = acc[2] + a0 * b2; acc[3] = acc[3] + a0 * b3;
      acc[4] = acc[4] + a1 * b0; acc[5] = acc[5] + a1 * b1; acc[6] = acc[6] + a1 * b2; acc[7] = acc[7] + a1 * b3;
      acc[8] = acc[8] + a2 * b0; acc[9] = acc[9] + a2 * b1; acc[10] = acc[10] + a2 * b2; acc[11] = acc[11] + a2 * b3;
      acc[12] = acc[12] + a3 * b0; acc[13] = acc[13] + a3 * b1; acc[14] = acc[14] + a3 * b2; acc[15] = acc[15] + a3 * b3;
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  for (var i:u32=0u; i<4u; i++) {
    for (var j:u32=0u; j<4u; j++) {
      let oc = oc0 + tx * 4u + i; let pos = p0 + ty * 4u + j;
      if (oc < pr.cout && pos < pr.p) {
        let id = oc * pr.p + pos;
        if (pr.acc != 0u) { out[id] = out[id] + acc[i * 4u + j]; }
        else { out[id] = acc[i * 4u + j]; }
      }
    }
  }
}`,
  convT32: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 544>;
var<workgroup> Bs: array<f32, 512>;
@compute @workgroup_size(8,8)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y;
  let lin = ty * 8u + tx;
  let oc0 = wid.x * 32u; let p0 = wid.y * 32u;
  let K = pr.cin * pr.k * pr.k;
  var acc: array<f32, 16>;
  for (var z:u32=0u; z<16u; z++) { acc[z] = 0.0; }
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<8u; t++) {
      let ai = lin + t * 64u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ar * 17u + ac] = av;
      let bi = lin + t * 64u;
      let br = bi / 32u; let bc = bi % 32u;
      var bv: f32 = 0.0;
      let kk = k0 + br;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / (pr.k * pr.k);
        let rem = kk % (pr.k * pr.k);
        let ky = rem / pr.k; let kx = rem % pr.k;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          bv = inp[ic * pr.p + u32(iy) * 15u + u32(ix)];
        }
      }
      Bs[bi] = bv;
    }
    workgroupBarrier();
    for (var q:u32=0u; q<16u; q++) {
      let a0 = As[(tx * 4u + 0u) * 17u + q];
      let a1 = As[(tx * 4u + 1u) * 17u + q];
      let a2 = As[(tx * 4u + 2u) * 17u + q];
      let a3 = As[(tx * 4u + 3u) * 17u + q];
      let b0 = Bs[q * 32u + ty * 4u + 0u];
      let b1 = Bs[q * 32u + ty * 4u + 1u];
      let b2 = Bs[q * 32u + ty * 4u + 2u];
      let b3 = Bs[q * 32u + ty * 4u + 3u];
      acc[0] = acc[0] + a0 * b0; acc[1] = acc[1] + a0 * b1; acc[2] = acc[2] + a0 * b2; acc[3] = acc[3] + a0 * b3;
      acc[4] = acc[4] + a1 * b0; acc[5] = acc[5] + a1 * b1; acc[6] = acc[6] + a1 * b2; acc[7] = acc[7] + a1 * b3;
      acc[8] = acc[8] + a2 * b0; acc[9] = acc[9] + a2 * b1; acc[10] = acc[10] + a2 * b2; acc[11] = acc[11] + a2 * b3;
      acc[12] = acc[12] + a3 * b0; acc[13] = acc[13] + a3 * b1; acc[14] = acc[14] + a3 * b2; acc[15] = acc[15] + a3 * b3;
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  for (var i:u32=0u; i<4u; i++) {
    for (var j:u32=0u; j<4u; j++) {
      let oc = oc0 + tx * 4u + i; let pos = p0 + ty * 4u + j;
      if (oc < pr.cout && pos < pr.p) {
        let id = oc * pr.p + pos;
        if (pr.acc != 0u) { out[id] = out[id] + acc[i * 4u + j]; }
        else { out[id] = acc[i * 4u + j]; }
      }
    }
  }
}`,
  convT64x32: `
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32, stride:u32, ostride:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 1088>;
var<workgroup> Bs: array<f32, 512>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y; let lin = ty * 16u + tx;
  let oc0 = wid.x * 64u; let p0 = wid.y * 32u;
  let ib = wid.z * pr.stride; let ob = wid.z * pr.ostride;
  let K = pr.cin * pr.k * pr.k;
  var a00 = 0.0;
  var a01 = 0.0;
  var a10 = 0.0;
  var a11 = 0.0;
  var a20 = 0.0;
  var a21 = 0.0;
  var a30 = 0.0;
  var a31 = 0.0;
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<4u; t++) {
      let ai = lin + t * 256u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ar * 17u + ac] = av;
    }
    for (var t:u32=0u; t<2u; t++) {
      let bi = lin + t * 256u;
      let br = bi / 32u; let bc = bi % 32u;
      var bv: f32 = 0.0;
      let kk = k0 + br;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / (pr.k * pr.k);
        let rem = kk % (pr.k * pr.k);
        let ky = rem / pr.k; let kx = rem % pr.k;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          bv = inp[ib + ic * pr.p + u32(iy) * 15u + u32(ix)];
        }
      }
      Bs[bi] = bv;
    }
    workgroupBarrier();
    let ar0 = (tx * 4u + 0u) * 17u;
    let ar1 = (tx * 4u + 1u) * 17u;
    let ar2 = (tx * 4u + 2u) * 17u;
    let ar3 = (tx * 4u + 3u) * 17u;
    let bc0 = ty * 2u + 0u;
    let bc1 = ty * 2u + 1u;
    for (var q:u32=0u; q<16u; q++) {
      let s0 = As[ar0 + q];
      let s1 = As[ar1 + q];
      let s2 = As[ar2 + q];
      let s3 = As[ar3 + q];
      a00 = a00 + s0 * Bs[q * 32u + bc0];
      a01 = a01 + s0 * Bs[q * 32u + bc1];
      a10 = a10 + s1 * Bs[q * 32u + bc0];
      a11 = a11 + s1 * Bs[q * 32u + bc1];
      a20 = a20 + s2 * Bs[q * 32u + bc0];
      a21 = a21 + s2 * Bs[q * 32u + bc1];
      a30 = a30 + s3 * Bs[q * 32u + bc0];
      a31 = a31 + s3 * Bs[q * 32u + bc1];
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  let oco0 = oc0 + tx * 4u + 0u;
  let oco1 = oc0 + tx * 4u + 1u;
  let oco2 = oc0 + tx * 4u + 2u;
  let oco3 = oc0 + tx * 4u + 3u;
  let ps0 = p0 + ty * 2u + 0u;
  let ps1 = p0 + ty * 2u + 1u;
  if (oco0 < pr.cout) {
    if (ps0 < pr.p) { let id = ob + oco0 * pr.p + ps0; out[id] = select(a00, a00 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = ob + oco0 * pr.p + ps1; out[id] = select(a01, a01 + out[id], pr.acc != 0u); }
  }
  if (oco1 < pr.cout) {
    if (ps0 < pr.p) { let id = ob + oco1 * pr.p + ps0; out[id] = select(a10, a10 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = ob + oco1 * pr.p + ps1; out[id] = select(a11, a11 + out[id], pr.acc != 0u); }
  }
  if (oco2 < pr.cout) {
    if (ps0 < pr.p) { let id = ob + oco2 * pr.p + ps0; out[id] = select(a20, a20 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = ob + oco2 * pr.p + ps1; out[id] = select(a21, a21 + out[id], pr.acc != 0u); }
  }
  if (oco3 < pr.cout) {
    if (ps0 < pr.p) { let id = ob + oco3 * pr.p + ps0; out[id] = select(a30, a30 + out[id], pr.acc != 0u); }
    if (ps1 < pr.p) { let id = ob + oco3 * pr.p + ps1; out[id] = select(a31, a31 + out[id], pr.acc != 0u); }
  }
}`,  convB: `
enable f16;
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32, stride:u32, ostride:u32, nb:u32, nstride:u32, fused:u32, skipRaw:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f16>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f16>;
@group(0) @binding(3) var<uniform> pr: Params;
@group(0) @binding(4) var<storage, read> scale: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> outNorm: array<f16>;
var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;
fn mishF(x:f32) -> f32 {
  if (x > 15.0) { return x; }
  let t = exp(x);
  let u = t * t + 2.0 * t;
  return x * u / (u + 2.0);
}
fn storeVal(oco:u32, ps:u32, zz:u32, val:f32) {
  let id = zz * pr.ostride + oco * pr.p + ps;
  var raw = val;
  if (pr.acc != 0u) { raw = raw + f32(out[id]); }
  if (pr.skipRaw == 0u) { out[id] = f16(raw); }
  if (pr.fused != 0u) { outNorm[zz * pr.nstride + oco * pr.p + ps] = f16(mishF(raw * scale[oco] + bias[oco])); }
}
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y; let lin = ty * 16u + tx;
  let oc0 = wid.x * 64u; let p0 = wid.y * 64u;
  let zz = wid.z;
  let K = pr.cin;
  var a0_0: f32 = 0.0; var a0_1: f32 = 0.0; var a0_2: f32 = 0.0; var a0_3: f32 = 0.0;
  var a1_0: f32 = 0.0; var a1_1: f32 = 0.0; var a1_2: f32 = 0.0; var a1_3: f32 = 0.0;
  var a2_0: f32 = 0.0; var a2_1: f32 = 0.0; var a2_2: f32 = 0.0; var a2_3: f32 = 0.0;
  var a3_0: f32 = 0.0; var a3_1: f32 = 0.0; var a3_2: f32 = 0.0; var a3_3: f32 = 0.0;
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    var av: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (k0 + tx < K) {
      if (oc0 + ty < pr.cout) { av.x = w[(oc0 + ty) * K + k0 + tx]; }
      if (oc0 + 16u + ty < pr.cout) { av.y = w[(oc0 + 16u + ty) * K + k0 + tx]; }
      if (oc0 + 32u + ty < pr.cout) { av.z = w[(oc0 + 32u + ty) * K + k0 + tx]; }
      if (oc0 + 48u + ty < pr.cout) { av.w = w[(oc0 + 48u + ty) * K + k0 + tx]; }
    }
    As[lin] = av;
    var bv: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (zz < pr.nb && k0 + ty < K) {
      let bbase = zz * pr.stride + (k0 + ty) * pr.p + p0 + tx;
      if (p0 + tx < pr.p) { bv.x = f32(inp[bbase]); }
      if (p0 + 16u + tx < pr.p) { bv.y = f32(inp[bbase + 16u]); }
      if (p0 + 32u + tx < pr.p) { bv.z = f32(inp[bbase + 32u]); }
      if (p0 + 48u + tx < pr.p) { bv.w = f32(inp[bbase + 48u]); }
    }
    Bs[lin] = bv;
    workgroupBarrier();
    for (var q:u32=0u; q<16u; q++) {
      let A = As[ty * 16u + q];
      let B = Bs[q * 16u + tx];
      a0_0 = a0_0 + A.x * B.x; a0_1 = a0_1 + A.x * B.y; a0_2 = a0_2 + A.x * B.z; a0_3 = a0_3 + A.x * B.w;
      a1_0 = a1_0 + A.y * B.x; a1_1 = a1_1 + A.y * B.y; a1_2 = a1_2 + A.y * B.z; a1_3 = a1_3 + A.y * B.w;
      a2_0 = a2_0 + A.z * B.x; a2_1 = a2_1 + A.z * B.y; a2_2 = a2_2 + A.z * B.z; a2_3 = a2_3 + A.z * B.w;
      a3_0 = a3_0 + A.w * B.x; a3_1 = a3_1 + A.w * B.y; a3_2 = a3_2 + A.w * B.z; a3_3 = a3_3 + A.w * B.w;
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  if (zz < pr.nb) {
    let ps0 = p0 + 0u + tx; let ps1 = p0 + 16u + tx; let ps2 = p0 + 32u + tx; let ps3 = p0 + 48u + tx;
    let oco0 = oc0 + 0u + ty;
    if (oco0 < pr.cout) {
      if (ps0 < pr.p) { storeVal(oco0, ps0, zz, a0_0); }
      if (ps1 < pr.p) { storeVal(oco0, ps1, zz, a0_1); }
      if (ps2 < pr.p) { storeVal(oco0, ps2, zz, a0_2); }
      if (ps3 < pr.p) { storeVal(oco0, ps3, zz, a0_3); }
    }
    let oco1 = oc0 + 16u + ty;
    if (oco1 < pr.cout) {
      if (ps0 < pr.p) { storeVal(oco1, ps0, zz, a1_0); }
      if (ps1 < pr.p) { storeVal(oco1, ps1, zz, a1_1); }
      if (ps2 < pr.p) { storeVal(oco1, ps2, zz, a1_2); }
      if (ps3 < pr.p) { storeVal(oco1, ps3, zz, a1_3); }
    }
    let oco2 = oc0 + 32u + ty;
    if (oco2 < pr.cout) {
      if (ps0 < pr.p) { storeVal(oco2, ps0, zz, a2_0); }
      if (ps1 < pr.p) { storeVal(oco2, ps1, zz, a2_1); }
      if (ps2 < pr.p) { storeVal(oco2, ps2, zz, a2_2); }
      if (ps3 < pr.p) { storeVal(oco2, ps3, zz, a2_3); }
    }
    let oco3 = oc0 + 48u + ty;
    if (oco3 < pr.cout) {
      if (ps0 < pr.p) { storeVal(oco3, ps0, zz, a3_0); }
      if (ps1 < pr.p) { storeVal(oco3, ps1, zz, a3_1); }
      if (ps2 < pr.p) { storeVal(oco3, ps2, zz, a3_2); }
      if (ps3 < pr.p) { storeVal(oco3, ps3, zz, a3_3); }
    }
  }
}
`

,  normR: `
struct Params { c:u32, p:u32, stride:u32, ostride:u32, r0:u32, r1:u32, r2:u32, r3:u32, nb:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> pr: Params;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  let sc = scale[c]; let bi = bias[c];
  let sb = gid.z * 4u;
  for (var sl:u32=0u; sl<4u; sl++) {
    let zz = sb + sl;
    if (zz < pr.nb) { out[zz * pr.ostride + idx] = max(inp[zz * pr.stride + idx] * sc + bi, 0.0); }
  }
}`,
  actR: `
struct Params { c:u32, p:u32, stride:u32, ostride:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= pr.c * pr.p) { return; }
  let ib = gid.z * pr.stride; let ob = gid.z * pr.ostride;
  out[ob + i] = max(inp[ib + i], 0.0);
}`,
  norm: `
struct Params { c:u32, p:u32, stride:u32, ostride:u32, r0:u32, r1:u32, r2:u32, r3:u32, nb:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> pr: Params;
fn tanhF(x:f32) -> f32 { let xc = clamp(x, -20.0, 20.0); let e = exp(2.0 * xc); return (e - 1.0) / (e + 1.0); }
fn mishF(x:f32) -> f32 {
  if (x > 15.0) { return x; }
  let t = exp(x);
  let u = t * t + 2.0 * t;
  return x * u / (u + 2.0);
}
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let idx = c * pr.p + p;
  let sc = scale[c]; let bi = bias[c];
  let sb = gid.z * 4u;
  for (var sl:u32=0u; sl<4u; sl++) {
    let zz = sb + sl;
    if (zz < pr.nb) { out[zz * pr.ostride + idx] = mishF(inp[zz * pr.stride + idx] * sc + bi); }
  }
}`,
  act: `
struct Params { c:u32, p:u32, stride:u32, ostride:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
fn tanhF(x:f32) -> f32 { let xc = clamp(x, -20.0, 20.0); let e = exp(2.0 * xc); return (e - 1.0) / (e + 1.0); }
fn mishF(x:f32) -> f32 {
  if (x > 15.0) { return x; }
  let t = exp(x);
  let u = t * t + 2.0 * t;
  return x * u / (u + 2.0);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= pr.c * pr.p) { return; }
  let ib = gid.z * pr.stride; let ob = gid.z * pr.ostride;
  out[ob + i] = mishF(inp[ib + i]);
}`,
  gpool: `
enable f16;
struct Params { c:u32, p:u32, stride:u32, ostride:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f16>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
var<workgroup> sums: array<f32, 256>;
var<workgroup> maxs: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let c = wid.x;
  let ib = wid.z * pr.stride; let ob = wid.z * pr.ostride;
  var s = 0.0; var m = -1e30;
  if (lid < 225u) { let v = f32(inp[ib + c * 225u + lid]); s = v; m = v; }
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
    out[ob + c] = mean;
    out[ob + pr.c + c] = mean * 0.1;
    out[ob + pr.c * 2u + c] = maxs[0];
  }
}`,
vpool: `
enable f16;
struct Params { c:u32, p:u32, stride:u32, ostride:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f16>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> pr: Params;
var<workgroup> sums: array<f32, 256>;
var<workgroup> maxs: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
let c = wid.x;
let ib = wid.z * pr.stride; let ob = wid.z * pr.ostride;
var s = 0.0; var m = -1e30;
if (lid < 225u) { let v = f32(inp[ib + c * 225u + lid]); s = v; m = v; }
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
out[ob + c] = mean;
// matches Eigen poolRowsValueHead: mean*(sqrtdiv-14)*0.1 and mean*((sqrtdiv-14)^2*0.01-0.1), sqrtdiv=sqrt(225)=15
let d = 15.0 - 14.0;
out[ob + pr.c + c] = mean * d * 0.1;
out[ob + pr.c * 2u + c] = mean * (d * d * 0.01 - 0.1);
}
}`,
  matmul: `
struct Params { ic:u32, oc:u32, stride:u32, ostride:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let o = gid.x;
  if (o >= pr.oc) { return; }
  let ib = gid.z * pr.stride; let ob = gid.z * pr.ostride;
  var s = 0.0;
  for (var i:u32=0u; i<pr.ic; i++) { s = s + inp[ib + i] * w[o * pr.ic + i]; }
  out[ob + o] = s;
}`,
  addvec: `
struct Params { c:u32, p:u32, stride:u32, vstride:u32, ostride:u32, nstride:u32, fused:u32, skipRaw:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> pr: Params;
@group(0) @binding(4) var<storage, read> scale: array<f32>;
@group(0) @binding(5) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> outNorm: array<f32>;
fn mishF(x:f32) -> f32 {
  if (x > 15.0) { return x; }
  let t = exp(x);
  let u = t * t + 2.0 * t;
  return x * u / (u + 2.0);
}
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x; let p = gid.y;
  if (c >= pr.c || p >= pr.p) { return; }
  let ib = gid.z * pr.stride; let vb = gid.z * pr.vstride; let ob = gid.z * pr.ostride;
  let idx = c * pr.p + p;
  let val = inp[ib + idx] + vec[vb + c];
  if (pr.skipRaw == 0u) { out[ob + idx] = val; }
  if (pr.fused != 0u) { outNorm[gid.z * pr.nstride + idx] = mishF(val * scale[c] + bias[c]); }
}`

};
SHADERS.addvecH = '\nenable f16;\n' + SHADERS.addvec
  .replace('@group(0) @binding(0) var<storage, read> inp: array<f32>;', '@group(0) @binding(0) var<storage, read> inp: array<f16>;')
  .replace('@group(0) @binding(2) var<storage, read_write> out: array<f32>;', '@group(0) @binding(2) var<storage, read_write> out: array<f16>;')
  .replace('@group(0) @binding(6) var<storage, read_write> outNorm: array<f32>;', '@group(0) @binding(6) var<storage, read_write> outNorm: array<f16>;')
  .replace('let val = inp[ib + idx] + vec[vb + c];', 'let val = f32(inp[ib + idx]) + vec[vb + c];')
  .replace('out[ob + idx] = val;', 'out[ob + idx] = f16(val);')
  .replace('outNorm[gid.z * pr.nstride + idx] = mishF(val * scale[c] + bias[c]);', 'outNorm[gid.z * pr.nstride + idx] = f16(mishF(val * scale[c] + bias[c]));');
SHADERS.winIn = `
enable f16;
struct Params { cin:u32, stride:u32, n:u32 };
struct V6 { a: vec3<f32>, b: vec3<f32> };
@group(0) @binding(0) var<storage, read> inp: array<f16>;
@group(0) @binding(1) var<storage, read_write> vout: array<f16>;
@group(0) @binding(2) var<uniform> pr: Params;
fn xf6(z0:f32, z1:f32, z2:f32, z3:f32, z4:f32, z5:f32) -> V6 {
  return V6(
    vec3<f32>(4.0*z0 - 5.0*z2 + z4, -4.0*z1 - 4.0*z2 + z3 + z4, 4.0*z1 - 4.0*z2 - z3 + z4),
    vec3<f32>(-2.0*z1 - z2 + 2.0*z3 + z4, 2.0*z1 - z2 - 2.0*z3 + z4, 4.0*z1 - 5.0*z3 + z5));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let slot = wid.z;
  let lin = wid.x * 64u + lid;
  let c = lin / 16u;
  if (c >= pr.cin) { return; }
  let tile = lin % 16u;
  let x0 = i32(tile % 4u) * 4 - 1;
  let ybase = i32(tile / 4u) * 4 - 1;
  let rowbase = slot * pr.stride + c * 225u;
  let iy0 = ybase + 0;
  var z0_0: f32 = 0.0; var z0_1: f32 = 0.0; var z0_2: f32 = 0.0; var z0_3: f32 = 0.0; var z0_4: f32 = 0.0; var z0_5: f32 = 0.0;
  if (iy0 >= 0 && iy0 < 15) {
    let rb0 = rowbase + u32(iy0) * 15u;
    if (x0 + 0 >= 0 && x0 + 0 < 15) { z0_0 = f32(inp[rb0 + u32(x0 + 0)]); }
    if (x0 + 1 >= 0 && x0 + 1 < 15) { z0_1 = f32(inp[rb0 + u32(x0 + 1)]); }
    if (x0 + 2 >= 0 && x0 + 2 < 15) { z0_2 = f32(inp[rb0 + u32(x0 + 2)]); }
    if (x0 + 3 >= 0 && x0 + 3 < 15) { z0_3 = f32(inp[rb0 + u32(x0 + 3)]); }
    if (x0 + 4 >= 0 && x0 + 4 < 15) { z0_4 = f32(inp[rb0 + u32(x0 + 4)]); }
    if (x0 + 5 >= 0 && x0 + 5 < 15) { z0_5 = f32(inp[rb0 + u32(x0 + 5)]); }
  }
  let w0 = xf6(z0_0, z0_1, z0_2, z0_3, z0_4, z0_5);
  let iy1 = ybase + 1;
  var z1_0: f32 = 0.0; var z1_1: f32 = 0.0; var z1_2: f32 = 0.0; var z1_3: f32 = 0.0; var z1_4: f32 = 0.0; var z1_5: f32 = 0.0;
  if (iy1 >= 0 && iy1 < 15) {
    let rb1 = rowbase + u32(iy1) * 15u;
    if (x0 + 0 >= 0 && x0 + 0 < 15) { z1_0 = f32(inp[rb1 + u32(x0 + 0)]); }
    if (x0 + 1 >= 0 && x0 + 1 < 15) { z1_1 = f32(inp[rb1 + u32(x0 + 1)]); }
    if (x0 + 2 >= 0 && x0 + 2 < 15) { z1_2 = f32(inp[rb1 + u32(x0 + 2)]); }
    if (x0 + 3 >= 0 && x0 + 3 < 15) { z1_3 = f32(inp[rb1 + u32(x0 + 3)]); }
    if (x0 + 4 >= 0 && x0 + 4 < 15) { z1_4 = f32(inp[rb1 + u32(x0 + 4)]); }
    if (x0 + 5 >= 0 && x0 + 5 < 15) { z1_5 = f32(inp[rb1 + u32(x0 + 5)]); }
  }
  let w1 = xf6(z1_0, z1_1, z1_2, z1_3, z1_4, z1_5);
  let iy2 = ybase + 2;
  var z2_0: f32 = 0.0; var z2_1: f32 = 0.0; var z2_2: f32 = 0.0; var z2_3: f32 = 0.0; var z2_4: f32 = 0.0; var z2_5: f32 = 0.0;
  if (iy2 >= 0 && iy2 < 15) {
    let rb2 = rowbase + u32(iy2) * 15u;
    if (x0 + 0 >= 0 && x0 + 0 < 15) { z2_0 = f32(inp[rb2 + u32(x0 + 0)]); }
    if (x0 + 1 >= 0 && x0 + 1 < 15) { z2_1 = f32(inp[rb2 + u32(x0 + 1)]); }
    if (x0 + 2 >= 0 && x0 + 2 < 15) { z2_2 = f32(inp[rb2 + u32(x0 + 2)]); }
    if (x0 + 3 >= 0 && x0 + 3 < 15) { z2_3 = f32(inp[rb2 + u32(x0 + 3)]); }
    if (x0 + 4 >= 0 && x0 + 4 < 15) { z2_4 = f32(inp[rb2 + u32(x0 + 4)]); }
    if (x0 + 5 >= 0 && x0 + 5 < 15) { z2_5 = f32(inp[rb2 + u32(x0 + 5)]); }
  }
  let w2 = xf6(z2_0, z2_1, z2_2, z2_3, z2_4, z2_5);
  let iy3 = ybase + 3;
  var z3_0: f32 = 0.0; var z3_1: f32 = 0.0; var z3_2: f32 = 0.0; var z3_3: f32 = 0.0; var z3_4: f32 = 0.0; var z3_5: f32 = 0.0;
  if (iy3 >= 0 && iy3 < 15) {
    let rb3 = rowbase + u32(iy3) * 15u;
    if (x0 + 0 >= 0 && x0 + 0 < 15) { z3_0 = f32(inp[rb3 + u32(x0 + 0)]); }
    if (x0 + 1 >= 0 && x0 + 1 < 15) { z3_1 = f32(inp[rb3 + u32(x0 + 1)]); }
    if (x0 + 2 >= 0 && x0 + 2 < 15) { z3_2 = f32(inp[rb3 + u32(x0 + 2)]); }
    if (x0 + 3 >= 0 && x0 + 3 < 15) { z3_3 = f32(inp[rb3 + u32(x0 + 3)]); }
    if (x0 + 4 >= 0 && x0 + 4 < 15) { z3_4 = f32(inp[rb3 + u32(x0 + 4)]); }
    if (x0 + 5 >= 0 && x0 + 5 < 15) { z3_5 = f32(inp[rb3 + u32(x0 + 5)]); }
  }
  let w3 = xf6(z3_0, z3_1, z3_2, z3_3, z3_4, z3_5);
  let iy4 = ybase + 4;
  var z4_0: f32 = 0.0; var z4_1: f32 = 0.0; var z4_2: f32 = 0.0; var z4_3: f32 = 0.0; var z4_4: f32 = 0.0; var z4_5: f32 = 0.0;
  if (iy4 >= 0 && iy4 < 15) {
    let rb4 = rowbase + u32(iy4) * 15u;
    if (x0 + 0 >= 0 && x0 + 0 < 15) { z4_0 = f32(inp[rb4 + u32(x0 + 0)]); }
    if (x0 + 1 >= 0 && x0 + 1 < 15) { z4_1 = f32(inp[rb4 + u32(x0 + 1)]); }
    if (x0 + 2 >= 0 && x0 + 2 < 15) { z4_2 = f32(inp[rb4 + u32(x0 + 2)]); }
    if (x0 + 3 >= 0 && x0 + 3 < 15) { z4_3 = f32(inp[rb4 + u32(x0 + 3)]); }
    if (x0 + 4 >= 0 && x0 + 4 < 15) { z4_4 = f32(inp[rb4 + u32(x0 + 4)]); }
    if (x0 + 5 >= 0 && x0 + 5 < 15) { z4_5 = f32(inp[rb4 + u32(x0 + 5)]); }
  }
  let w4 = xf6(z4_0, z4_1, z4_2, z4_3, z4_4, z4_5);
  let iy5 = ybase + 5;
  var z5_0: f32 = 0.0; var z5_1: f32 = 0.0; var z5_2: f32 = 0.0; var z5_3: f32 = 0.0; var z5_4: f32 = 0.0; var z5_5: f32 = 0.0;
  if (iy5 >= 0 && iy5 < 15) {
    let rb5 = rowbase + u32(iy5) * 15u;
    if (x0 + 0 >= 0 && x0 + 0 < 15) { z5_0 = f32(inp[rb5 + u32(x0 + 0)]); }
    if (x0 + 1 >= 0 && x0 + 1 < 15) { z5_1 = f32(inp[rb5 + u32(x0 + 1)]); }
    if (x0 + 2 >= 0 && x0 + 2 < 15) { z5_2 = f32(inp[rb5 + u32(x0 + 2)]); }
    if (x0 + 3 >= 0 && x0 + 3 < 15) { z5_3 = f32(inp[rb5 + u32(x0 + 3)]); }
    if (x0 + 4 >= 0 && x0 + 4 < 15) { z5_4 = f32(inp[rb5 + u32(x0 + 4)]); }
    if (x0 + 5 >= 0 && x0 + 5 < 15) { z5_5 = f32(inp[rb5 + u32(x0 + 5)]); }
  }
  let w5 = xf6(z5_0, z5_1, z5_2, z5_3, z5_4, z5_5);
  let q0 = xf6(w0.a.x, w1.a.x, w2.a.x, w3.a.x, w4.a.x, w5.a.x);
  let q1 = xf6(w0.a.y, w1.a.y, w2.a.y, w3.a.y, w4.a.y, w5.a.y);
  let q2 = xf6(w0.a.z, w1.a.z, w2.a.z, w3.a.z, w4.a.z, w5.a.z);
  let q3 = xf6(w0.b.x, w1.b.x, w2.b.x, w3.b.x, w4.b.x, w5.b.x);
  let q4 = xf6(w0.b.y, w1.b.y, w2.b.y, w3.b.y, w4.b.y, w5.b.y);
  let q5 = xf6(w0.b.z, w1.b.z, w2.b.z, w3.b.z, w4.b.z, w5.b.z);
  let obase = (slot * pr.cin + c) * 16u + tile;
  let fs = pr.n * pr.cin * 16u;
  vout[(0 + 0) * fs + obase] = f16(q0.a.x);
  vout[(6 + 0) * fs + obase] = f16(q0.a.y);
  vout[(12 + 0) * fs + obase] = f16(q0.a.z);
  vout[(18 + 0) * fs + obase] = f16(q0.b.x);
  vout[(24 + 0) * fs + obase] = f16(q0.b.y);
  vout[(30 + 0) * fs + obase] = f16(q0.b.z);
  vout[(0 + 1) * fs + obase] = f16(q1.a.x);
  vout[(6 + 1) * fs + obase] = f16(q1.a.y);
  vout[(12 + 1) * fs + obase] = f16(q1.a.z);
  vout[(18 + 1) * fs + obase] = f16(q1.b.x);
  vout[(24 + 1) * fs + obase] = f16(q1.b.y);
  vout[(30 + 1) * fs + obase] = f16(q1.b.z);
  vout[(0 + 2) * fs + obase] = f16(q2.a.x);
  vout[(6 + 2) * fs + obase] = f16(q2.a.y);
  vout[(12 + 2) * fs + obase] = f16(q2.a.z);
  vout[(18 + 2) * fs + obase] = f16(q2.b.x);
  vout[(24 + 2) * fs + obase] = f16(q2.b.y);
  vout[(30 + 2) * fs + obase] = f16(q2.b.z);
  vout[(0 + 3) * fs + obase] = f16(q3.a.x);
  vout[(6 + 3) * fs + obase] = f16(q3.a.y);
  vout[(12 + 3) * fs + obase] = f16(q3.a.z);
  vout[(18 + 3) * fs + obase] = f16(q3.b.x);
  vout[(24 + 3) * fs + obase] = f16(q3.b.y);
  vout[(30 + 3) * fs + obase] = f16(q3.b.z);
  vout[(0 + 4) * fs + obase] = f16(q4.a.x);
  vout[(6 + 4) * fs + obase] = f16(q4.a.y);
  vout[(12 + 4) * fs + obase] = f16(q4.a.z);
  vout[(18 + 4) * fs + obase] = f16(q4.b.x);
  vout[(24 + 4) * fs + obase] = f16(q4.b.y);
  vout[(30 + 4) * fs + obase] = f16(q4.b.z);
  vout[(0 + 5) * fs + obase] = f16(q5.a.x);
  vout[(6 + 5) * fs + obase] = f16(q5.a.y);
  vout[(12 + 5) * fs + obase] = f16(q5.a.z);
  vout[(18 + 5) * fs + obase] = f16(q5.b.x);
  vout[(24 + 5) * fs + obase] = f16(q5.b.y);
  vout[(30 + 5) * fs + obase] = f16(q5.b.z);
}`;

SHADERS.winGemm = `
enable f16;
struct Params { cin:u32, cout:u32, n:u32 };
@group(0) @binding(0) var<storage, read> U: array<f32>;
@group(0) @binding(1) var<storage, read> V: array<f16>;
@group(0) @binding(2) var<storage, read_write> Y: array<f16>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<vec4<f32>, 256>;
var<workgroup> Bs: array<vec4<f32>, 256>;
@compute @workgroup_size(16,8)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y; let lin = ty * 16u + tx;
  let oc0 = wid.x * 64u;
  let ng = (pr.n + 3u) / 4u;
  let f = wid.z / ng;
  let sb = (wid.z % ng) * 4u;
  var a0_0: f32 = 0.0;
  var a0_1: f32 = 0.0;
  var a0_2: f32 = 0.0;
  var a0_3: f32 = 0.0;
  var a0_4: f32 = 0.0;
  var a0_5: f32 = 0.0;
  var a0_6: f32 = 0.0;
  var a0_7: f32 = 0.0;
  var a1_0: f32 = 0.0;
  var a1_1: f32 = 0.0;
  var a1_2: f32 = 0.0;
  var a1_3: f32 = 0.0;
  var a1_4: f32 = 0.0;
  var a1_5: f32 = 0.0;
  var a1_6: f32 = 0.0;
  var a1_7: f32 = 0.0;
  var a2_0: f32 = 0.0;
  var a2_1: f32 = 0.0;
  var a2_2: f32 = 0.0;
  var a2_3: f32 = 0.0;
  var a2_4: f32 = 0.0;
  var a2_5: f32 = 0.0;
  var a2_6: f32 = 0.0;
  var a2_7: f32 = 0.0;
  var a3_0: f32 = 0.0;
  var a3_1: f32 = 0.0;
  var a3_2: f32 = 0.0;
  var a3_3: f32 = 0.0;
  var a3_4: f32 = 0.0;
  var a3_5: f32 = 0.0;
  var a3_6: f32 = 0.0;
  var a3_7: f32 = 0.0;
  var k0: u32 = 0u;
  loop {
    if (k0 >= pr.cin) { break; }
    {
      let idx = lin + 0u;
      let arow = idx / 16u; let ak = idx % 16u;
      var av: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
      if (k0 + ak < pr.cin) {
        if (oc0 + arow + 0u < pr.cout) { av.x = U[(f * pr.cout + oc0 + arow + 0u) * pr.cin + k0 + ak]; }
        if (oc0 + arow + 16u < pr.cout) { av.y = U[(f * pr.cout + oc0 + arow + 16u) * pr.cin + k0 + ak]; }
        if (oc0 + arow + 32u < pr.cout) { av.z = U[(f * pr.cout + oc0 + arow + 32u) * pr.cin + k0 + ak]; }
        if (oc0 + arow + 48u < pr.cout) { av.w = U[(f * pr.cout + oc0 + arow + 48u) * pr.cin + k0 + ak]; }
      }
      As[idx] = av;
    }
    {
      let idx = lin + 0u;
      let bk = idx / 16u; let tile = idx % 16u;
      var bv: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
      if (k0 + bk < pr.cin) {
        let vrow = (f * pr.n * pr.cin + (k0 + bk)) * 16u + tile;
        let vstr = pr.cin * 16u;
        if (sb + 0u < pr.n) { bv.x = f32(V[vrow + (sb + 0u) * vstr]); }
        if (sb + 1u < pr.n) { bv.y = f32(V[vrow + (sb + 1u) * vstr]); }
        if (sb + 2u < pr.n) { bv.z = f32(V[vrow + (sb + 2u) * vstr]); }
        if (sb + 3u < pr.n) { bv.w = f32(V[vrow + (sb + 3u) * vstr]); }
      }
      Bs[idx] = bv;
    }
    {
      let idx = lin + 128u;
      let arow = idx / 16u; let ak = idx % 16u;
      var av: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
      if (k0 + ak < pr.cin) {
        if (oc0 + arow + 0u < pr.cout) { av.x = U[(f * pr.cout + oc0 + arow + 0u) * pr.cin + k0 + ak]; }
        if (oc0 + arow + 16u < pr.cout) { av.y = U[(f * pr.cout + oc0 + arow + 16u) * pr.cin + k0 + ak]; }
        if (oc0 + arow + 32u < pr.cout) { av.z = U[(f * pr.cout + oc0 + arow + 32u) * pr.cin + k0 + ak]; }
        if (oc0 + arow + 48u < pr.cout) { av.w = U[(f * pr.cout + oc0 + arow + 48u) * pr.cin + k0 + ak]; }
      }
      As[idx] = av;
    }
    {
      let idx = lin + 128u;
      let bk = idx / 16u; let tile = idx % 16u;
      var bv: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
      if (k0 + bk < pr.cin) {
        let vrow = (f * pr.n * pr.cin + (k0 + bk)) * 16u + tile;
        let vstr = pr.cin * 16u;
        if (sb + 0u < pr.n) { bv.x = f32(V[vrow + (sb + 0u) * vstr]); }
        if (sb + 1u < pr.n) { bv.y = f32(V[vrow + (sb + 1u) * vstr]); }
        if (sb + 2u < pr.n) { bv.z = f32(V[vrow + (sb + 2u) * vstr]); }
        if (sb + 3u < pr.n) { bv.w = f32(V[vrow + (sb + 3u) * vstr]); }
      }
      Bs[idx] = bv;
    }
    workgroupBarrier();
    for (var q:u32=0u; q<16u; q++) {
      let A = As[ty * 16u + q];
      let B0 = Bs[q * 16u + tx];
      let B1 = Bs[q * 16u + tx + 8u];
      a0_0 = a0_0 + A.x * B0.x;
      a0_1 = a0_1 + A.x * B0.y;
      a0_2 = a0_2 + A.x * B0.z;
      a0_3 = a0_3 + A.x * B0.w;
      a0_4 = a0_4 + A.x * B1.x;
      a0_5 = a0_5 + A.x * B1.y;
      a0_6 = a0_6 + A.x * B1.z;
      a0_7 = a0_7 + A.x * B1.w;
      a1_0 = a1_0 + A.y * B0.x;
      a1_1 = a1_1 + A.y * B0.y;
      a1_2 = a1_2 + A.y * B0.z;
      a1_3 = a1_3 + A.y * B0.w;
      a1_4 = a1_4 + A.y * B1.x;
      a1_5 = a1_5 + A.y * B1.y;
      a1_6 = a1_6 + A.y * B1.z;
      a1_7 = a1_7 + A.y * B1.w;
      a2_0 = a2_0 + A.z * B0.x;
      a2_1 = a2_1 + A.z * B0.y;
      a2_2 = a2_2 + A.z * B0.z;
      a2_3 = a2_3 + A.z * B0.w;
      a2_4 = a2_4 + A.z * B1.x;
      a2_5 = a2_5 + A.z * B1.y;
      a2_6 = a2_6 + A.z * B1.z;
      a2_7 = a2_7 + A.z * B1.w;
      a3_0 = a3_0 + A.w * B0.x;
      a3_1 = a3_1 + A.w * B0.y;
      a3_2 = a3_2 + A.w * B0.z;
      a3_3 = a3_3 + A.w * B0.w;
      a3_4 = a3_4 + A.w * B1.x;
      a3_5 = a3_5 + A.w * B1.y;
      a3_6 = a3_6 + A.w * B1.z;
      a3_7 = a3_7 + A.w * B1.w;
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  if (sb + 0u < pr.n) {
    let si = sb + 0u;
    let oco0 = oc0 + 0u + ty;
    let oco1 = oc0 + 16u + ty;
    let oco2 = oc0 + 32u + ty;
    let oco3 = oc0 + 48u + ty;
    let tl0 = tx + 0u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_0); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_1); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_2); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_3); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_0); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_1); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_2); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_3); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_0); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_1); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_2); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_3); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_0); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_1); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_2); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_3); }
    let tl1 = tx + 8u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_4); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_5); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_6); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_7); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_4); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_5); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_6); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_7); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_4); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_5); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_6); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_7); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_4); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_5); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_6); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_7); }
  }
  if (sb + 1u < pr.n) {
    let si = sb + 1u;
    let oco0 = oc0 + 0u + ty;
    let oco1 = oc0 + 16u + ty;
    let oco2 = oc0 + 32u + ty;
    let oco3 = oc0 + 48u + ty;
    let tl0 = tx + 0u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_0); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_1); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_2); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_3); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_0); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_1); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_2); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_3); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_0); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_1); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_2); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_3); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_0); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_1); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_2); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_3); }
    let tl1 = tx + 8u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_4); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_5); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_6); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_7); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_4); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_5); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_6); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_7); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_4); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_5); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_6); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_7); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_4); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_5); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_6); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_7); }
  }
  if (sb + 2u < pr.n) {
    let si = sb + 2u;
    let oco0 = oc0 + 0u + ty;
    let oco1 = oc0 + 16u + ty;
    let oco2 = oc0 + 32u + ty;
    let oco3 = oc0 + 48u + ty;
    let tl0 = tx + 0u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_0); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_1); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_2); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_3); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_0); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_1); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_2); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_3); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_0); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_1); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_2); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_3); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_0); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_1); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_2); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_3); }
    let tl1 = tx + 8u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_4); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_5); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_6); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_7); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_4); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_5); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_6); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_7); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_4); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_5); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_6); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_7); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_4); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_5); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_6); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_7); }
  }
  if (sb + 3u < pr.n) {
    let si = sb + 3u;
    let oco0 = oc0 + 0u + ty;
    let oco1 = oc0 + 16u + ty;
    let oco2 = oc0 + 32u + ty;
    let oco3 = oc0 + 48u + ty;
    let tl0 = tx + 0u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_0); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_1); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_2); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl0)] = f16(a0_3); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_0); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_1); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_2); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl0)] = f16(a1_3); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_0); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_1); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_2); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl0)] = f16(a2_3); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_0); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_1); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_2); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl0)] = f16(a3_3); }
    let tl1 = tx + 8u;
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_4); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_5); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_6); }
    if (oco0 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco0) * 16u + tl1)] = f16(a0_7); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_4); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_5); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_6); }
    if (oco1 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco1) * 16u + tl1)] = f16(a1_7); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_4); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_5); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_6); }
    if (oco2 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco2) * 16u + tl1)] = f16(a2_7); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_4); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_5); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_6); }
    if (oco3 < pr.cout) { Y[(((f * pr.n + si) * pr.cout + oco3) * 16u + tl1)] = f16(a3_7); }
  }
}
`;

SHADERS.winOut = `
enable f16;
struct Params { cout:u32, n:u32, acc:u32, ostride:u32, fused:u32, r0:u32 };
@group(0) @binding(0) var<storage, read> Y: array<f16>;
@group(0) @binding(1) var<storage, read_write> outRaw: array<f16>;
@group(0) @binding(2) var<storage, read_write> outNorm: array<f16>;
@group(0) @binding(3) var<storage, read> scale: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;
@group(0) @binding(5) var<uniform> pr: Params;
var<workgroup> sh: array<f32, 768>;
var<workgroup> sY: array<f32, 512>;
fn mishF(x:f32) -> f32 {
  if (x > 15.0) { return x; }
  let t = exp(x);
  let u = t * t + 2.0 * t;
  return x * u / (u + 2.0);
}
fn inv6(z0:f32, z1:f32, z2:f32, z3:f32, z4:f32, z5:f32) -> vec4<f32> {
  return vec4<f32>(
    z0 + z1 + z2 + z3 + z4,
    (z1 - z2) + 2.0 * (z3 - z4),
    (z1 + z2) + 4.0 * (z3 + z4),
    (z1 - z2) + 8.0 * (z3 - z4) + z5);
}
fn ldY(f:u32, base:u32, fs:u32) -> f32 { return f32(Y[f * fs + base]); }
@compute @workgroup_size(192)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let c0 = wid.x * 2u;
  let slot = wid.z;
  if (lid < 192u) {
    let fr = lid / 32u; let tc = lid % 32u;
    let cl = tc / 16u; let tile = tc % 16u;
    let c = c0 + cl;
    if (c < pr.cout) {
      let base = (slot * pr.cout + c) * 16u + tile;
      let fs = pr.n * pr.cout * 16u;
      let f0 = fr * 6u;
      let r = inv6(ldY(f0+0u,base,fs), ldY(f0+1u,base,fs), ldY(f0+2u,base,fs), ldY(f0+3u,base,fs), ldY(f0+4u,base,fs), ldY(f0+5u,base,fs));
      let sb = tc * 24u + fr * 4u;
      sh[sb+0u] = r.x; sh[sb+1u] = r.y; sh[sb+2u] = r.z; sh[sb+3u] = r.w;
    }
  }
  workgroupBarrier();
  if (lid < 128u) {
    let oy = lid / 32u; let tc = lid % 32u;
    let cl = tc / 16u; let tile = tc % 16u;
    let c = c0 + cl;
    if (c < pr.cout) {
      let sb = tc * 24u;
      let r0 = vec4<f32>(sh[sb+0u], sh[sb+1u], sh[sb+2u], sh[sb+3u]);
      let r1 = vec4<f32>(sh[sb+4u], sh[sb+5u], sh[sb+6u], sh[sb+7u]);
      let r2 = vec4<f32>(sh[sb+8u], sh[sb+9u], sh[sb+10u], sh[sb+11u]);
      let r3 = vec4<f32>(sh[sb+12u], sh[sb+13u], sh[sb+14u], sh[sb+15u]);
      let r4 = vec4<f32>(sh[sb+16u], sh[sb+17u], sh[sb+18u], sh[sb+19u]);
      let r5 = vec4<f32>(sh[sb+20u], sh[sb+21u], sh[sb+22u], sh[sb+23u]);
      var yr: vec4<f32>;
      if (oy == 0u) { yr = r0 + r1 + r2 + r3 + r4; }
      else if (oy == 1u) { yr = (r1 - r2) + 2.0 * (r3 - r4); }
      else if (oy == 2u) { yr = (r1 + r2) + 4.0 * (r3 + r4); }
      else { yr = (r1 - r2) + 8.0 * (r3 - r4) + r5; }
      let oyg = (tile / 4u) * 4u + oy;
      if (oyg < 15u) {
        let ox0 = (tile % 4u) * 4u;
        let sb2 = cl * 256u + oyg * 16u + ox0;
        sY[sb2 + 0u] = yr.x; sY[sb2 + 1u] = yr.y; sY[sb2 + 2u] = yr.z; sY[sb2 + 3u] = yr.w;
      }
    }
  }
  workgroupBarrier();
  for (var i: u32 = lid; i < 450u; i = i + 192u) {
    let cl = i / 225u;
    let pix = i % 225u;
    let c = c0 + cl;
    if (c < pr.cout) {
      let py = pix / 15u; let px = pix % 15u;
      let val = sY[cl * 256u + py * 16u + px];
      let id = slot * pr.ostride + c * 225u + pix;
      var raw = val;
      if (pr.acc != 0u) { raw = raw + f32(outRaw[id]); }
      if (pr.r0 == 0u) { outRaw[id] = f16(raw); }
      if (pr.fused != 0u) { outNorm[id] = f16(mishF(raw * scale[c] + bias[c])); }
    }
  }
}`;

SHADERS.convB3 = SHADERS.convB.split('pr.k').join('3u');
SHADERS.convBPol = SHADERS.convB
  .replace('var<storage, read_write> out: array<f16>;', 'var<storage, read_write> out: array<f32>;')
  .replace('raw = raw + f32(out[id])', 'raw = raw + out[id]')
  .replace('out[id] = f16(raw)', 'out[id] = raw');

SHADERS.convB32 = `
enable f16;
struct Params { cin:u32, cout:u32, k:u32, pad:u32, acc:u32, p:u32, stride:u32, ostride:u32, nb:u32 };
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f16>;
@group(0) @binding(3) var<uniform> pr: Params;
var<workgroup> As: array<f32, 544>;
var<workgroup> Bs: array<f32, 2048>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x; let ty = lid.y; let lin = ty * 16u + tx;
  let oc0 = wid.x * 32u; let p0 = wid.y * 32u;
  let sb = wid.z * 4u;
  let K = pr.cin * 9u;
  var s0_0 = 0.0; var s0_1 = 0.0; var s0_2 = 0.0; var s0_3 = 0.0;
  var s1_0 = 0.0; var s1_1 = 0.0; var s1_2 = 0.0; var s1_3 = 0.0;
  var s2_0 = 0.0; var s2_1 = 0.0; var s2_2 = 0.0; var s2_3 = 0.0;
  var s3_0 = 0.0; var s3_1 = 0.0; var s3_2 = 0.0; var s3_3 = 0.0;
  var k0: u32 = 0u;
  loop {
    if (k0 >= K) { break; }
    for (var t:u32=0u; t<2u; t++) {
      let ai = lin + t * 256u;
      let ar = ai / 16u; let ac = ai % 16u;
      var av: f32 = 0.0;
      if (oc0 + ar < pr.cout && k0 + ac < K) { av = w[(oc0 + ar) * K + k0 + ac]; }
      As[ac * 34u + ar] = av;
    }
    for (var t:u32=0u; t<2u; t++) {
      let bi = lin + t * 256u;
      let br = bi / 32u; let bc = bi % 32u;
      let kk = k0 + br;
      var valid = false;
      var off: u32 = 0u;
      if (kk < K && p0 + bc < pr.p) {
        let ic = kk / 9u;
        let rem = kk % 9u;
        let ky = rem / 3u; let kx = rem % 3u;
        let pos = p0 + bc;
        let px = pos % 15u; let py = pos / 15u;
        let ix = i32(px) + i32(kx) - i32(pr.pad);
        let iy = i32(py) + i32(ky) - i32(pr.pad);
        if (ix >= 0 && iy >= 0 && ix < 15 && iy < 15) {
          valid = true;
          off = ic * pr.p + u32(iy) * 15u + u32(ix);
        }
      }
      for (var sl:u32=0u; sl<4u; sl++) {
        let zz = sb + sl;
        var bv: f32 = 0.0;
        if (valid && zz < pr.nb) { bv = inp[zz * pr.stride + off]; }
        Bs[sl * 512u + bi] = bv;
      }
    }
    workgroupBarrier();
    let bc0 = ty * 2u + 0u;
    let bc1 = ty * 2u + 1u;
    if (p0 + bc0 < pr.p) {
    for (var q:u32=0u; q<16u; q++) {
      let a0 = As[q * 34u + tx];
      let a1 = As[q * 34u + 16u + tx];
      let b00 = Bs[0u * 512u + q * 32u + bc0];
      let b01 = Bs[0u * 512u + q * 32u + bc1];
      let b10 = Bs[1u * 512u + q * 32u + bc0];
      let b11 = Bs[1u * 512u + q * 32u + bc1];
      let b20 = Bs[2u * 512u + q * 32u + bc0];
      let b21 = Bs[2u * 512u + q * 32u + bc1];
      let b30 = Bs[3u * 512u + q * 32u + bc0];
      let b31 = Bs[3u * 512u + q * 32u + bc1];
      s0_0 = s0_0 + a0 * b00; s0_1 = s0_1 + a0 * b01; s0_2 = s0_2 + a1 * b00; s0_3 = s0_3 + a1 * b01;
      s1_0 = s1_0 + a0 * b10; s1_1 = s1_1 + a0 * b11; s1_2 = s1_2 + a1 * b10; s1_3 = s1_3 + a1 * b11;
      s2_0 = s2_0 + a0 * b20; s2_1 = s2_1 + a0 * b21; s2_2 = s2_2 + a1 * b20; s2_3 = s2_3 + a1 * b21;
      s3_0 = s3_0 + a0 * b30; s3_1 = s3_1 + a0 * b31; s3_2 = s3_2 + a1 * b30; s3_3 = s3_3 + a1 * b31;
    }
    }
    workgroupBarrier();
    k0 = k0 + 16u;
  }
  let oco0 = oc0 + tx;
  let oco1 = oc0 + 16u + tx;
  let ps0 = p0 + ty * 2u + 0u;
  let ps1 = p0 + ty * 2u + 1u;
  if (sb + 0u < pr.nb) {
    let ob = (sb + 0u) * pr.ostride;
    if (oco0 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco0 * pr.p + ps0; out[id] = f16(select(s0_0, s0_0 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco0 * pr.p + ps1; out[id] = f16(select(s0_1, s0_1 + f32(out[id]), pr.acc != 0u)); }
    }
    if (oco1 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco1 * pr.p + ps0; out[id] = f16(select(s0_2, s0_2 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco1 * pr.p + ps1; out[id] = f16(select(s0_3, s0_3 + f32(out[id]), pr.acc != 0u)); }
    }
  }
  if (sb + 1u < pr.nb) {
    let ob = (sb + 1u) * pr.ostride;
    if (oco0 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco0 * pr.p + ps0; out[id] = f16(select(s1_0, s1_0 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco0 * pr.p + ps1; out[id] = f16(select(s1_1, s1_1 + f32(out[id]), pr.acc != 0u)); }
    }
    if (oco1 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco1 * pr.p + ps0; out[id] = f16(select(s1_2, s1_2 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco1 * pr.p + ps1; out[id] = f16(select(s1_3, s1_3 + f32(out[id]), pr.acc != 0u)); }
    }
  }
  if (sb + 2u < pr.nb) {
    let ob = (sb + 2u) * pr.ostride;
    if (oco0 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco0 * pr.p + ps0; out[id] = f16(select(s2_0, s2_0 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco0 * pr.p + ps1; out[id] = f16(select(s2_1, s2_1 + f32(out[id]), pr.acc != 0u)); }
    }
    if (oco1 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco1 * pr.p + ps0; out[id] = f16(select(s2_2, s2_2 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco1 * pr.p + ps1; out[id] = f16(select(s2_3, s2_3 + f32(out[id]), pr.acc != 0u)); }
    }
  }
  if (sb + 3u < pr.nb) {
    let ob = (sb + 3u) * pr.ostride;
    if (oco0 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco0 * pr.p + ps0; out[id] = f16(select(s3_0, s3_0 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco0 * pr.p + ps1; out[id] = f16(select(s3_1, s3_1 + f32(out[id]), pr.acc != 0u)); }
    }
    if (oco1 < pr.cout) {
      if (ps0 < pr.p) { let id = ob + oco1 * pr.p + ps0; out[id] = f16(select(s3_2, s3_2 + f32(out[id]), pr.acc != 0u)); }
      if (ps1 < pr.p) { let id = ob + oco1 * pr.p + ps1; out[id] = f16(select(s3_3, s3_3 + f32(out[id]), pr.acc != 0u)); }
    }
  }
}`;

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
function getWinoWeight(id, cin, cout) {
  const key = id + ':' + cin + ':' + cout;
  if (GPU.winoWeights.has(key)) return GPU.winoWeights.get(key);
  const data = weightData(id);
  const cc = cout * cin;
  const U = new Float32Array(36 * cc);
  for (let oc = 0; oc < cout; oc++) {
    for (let ic = 0; ic < cin; ic++) {
      const gb = (oc * cin + ic) * 9;
      const g00 = data[gb], g01 = data[gb+1], g02 = data[gb+2];
      const g10 = data[gb+3], g11 = data[gb+4], g12 = data[gb+5];
      const g20 = data[gb+6], g21 = data[gb+7], g22 = data[gb+8];
      const t = [
        [g00/4, g01/4, g02/4],
        [-(g00+g10+g20)/6, -(g01+g11+g21)/6, -(g02+g12+g22)/6],
        [(-g00+g10-g20)/6, (-g01+g11-g21)/6, (-g02+g12-g22)/6],
        [g00/24 + g10/12 + g20/6, g01/24 + g11/12 + g21/6, g02/24 + g12/12 + g22/6],
        [g00/24 - g10/12 + g20/6, g01/24 - g11/12 + g21/6, g02/24 - g12/12 + g22/6],
        [g20, g21, g22]
      ];
      const oi = oc * cin + ic;
      for (let r = 0; r < 6; r++) {
        const a = t[r][0], b = t[r][1], c = t[r][2];
        const fb = r * 6;
        U[(fb + 0) * cc + oi] = a / 4;
        U[(fb + 1) * cc + oi] = -(a + b + c) / 6;
        U[(fb + 2) * cc + oi] = (-a + b - c) / 6;
        U[(fb + 3) * cc + oi] = a / 24 + b / 12 + c / 6;
        U[(fb + 4) * cc + oi] = a / 24 - b / 12 + c / 6;
        U[(fb + 5) * cc + oi] = c;
      }
    }
  }
  const buf = GPU.device.createBuffer({size: U.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: 'wu:' + key});
  GPU.device.queue.writeBuffer(buf, 0, U);
  GPU.gpuBytes += U.byteLength;
  GPU.winoWeights.set(key, buf);
  return buf;
}
let PREP_SLOT = 0;
// Arena tensors: one GPU buffer per logical tensor holding SLOTS slices (each slice 256B-aligned).
// A single compute dispatch with grid.z = batch index reads/writes slice z via wid.z * stride,
// collapsing "n slots -> n sequential dispatches per op" into one dispatch per op.
function makeTensor(name, elems) {
  if (GPU.tensors.has(name)) return GPU.tensors.get(name);
  elems = Math.max(1, elems);
  const bps = GPU.f32T.has(name) ? 4 : 2;
  const strideF = Math.ceil(elems * bps / 256) * (256 / bps);
  const buf = GPU.device.createBuffer({size: strideF * bps * SLOTS, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: 't:' + name});
  const t = {name, buf, strideF, cap: strideF, bps};
  GPU.tensors.set(name, t);
  GPU.gpuBytes += strideF * bps * SLOTS;
  return t;
}
function getTensor(name, c, p) {
  const t = GPU.tensors.get(name);
  if (!t) throw new Error('tensor not preallocated: ' + name);
  const elems = Math.max(1, c * p);
  if (elems > t.cap) throw new Error('tensor ' + name + ' capacity ' + t.cap + ' < ' + elems);
  return t;
}
function preallocateTensors() {
  const m = GPU.meta, need = new Map();
  const f32T = new Set(['spatial', 'global', m.policy, m.value]);
  for (const op of m.ops) {
    if (op.op === 'conv') { if (op.out === m.policy || op.out === m.value) f32T.add(op.out); }
    else if (op.op === 'matmul' || op.op === 'gpool' || op.op === 'vpool') f32T.add(op.out);
    else if (op.op === 'addvec' || op.op === 'act') { if (f32T.has(op.in)) f32T.add(op.out); }
  }
  GPU.f32T = f32T;
  const req = (n, e) => { if (n === null || n === undefined) return; need.set(n, Math.max(need.get(n) || 0, Math.max(1, e))); };
  req('spatial', 22 * P); req('global', (m.global || 39)); req(m.policy, P); req(m.value, 3);
  for (const op of m.ops) {
    if (op.op === 'conv') { req(op.in, op.cin * (op.p || P)); req(op.out, op.cout * (op.p || P)); }
    else if (op.op === 'norm' || op.op === 'act') { req(op.in, op.c * (op.p || P)); req(op.out, op.c * (op.p || P)); }
    else if (op.op === 'gpool' || op.op === 'vpool') { req(op.in, op.c * (op.p || P)); req(op.out, op.c * 3); }
    else if (op.op === 'matmul') { req(op.in, op.ic); req(op.out, op.oc); }
    else if (op.op === 'addvec') { req(op.in, op.c * (op.p || 1)); req(op.out, op.c * (op.p || 1)); if (!m.weights[op.vec]) req(op.vec, op.c); }
  }
  for (const [n, e] of need) makeTensor(n, e);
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
  const winoInfo = new Map();
  const skipOps = new Set();
  const inRefs = new Map();
  for (const o of m.ops) { if (typeof o.in === 'string') inRefs.set(o.in, (inRefs.get(o.in) || 0) + 1); }
  for (let i = 0; i + 1 < m.ops.length; i++) {
    const op = m.ops[i], nx = m.ops[i+1];
    if (op.op === 'conv' && op.k === 3 && (op.pad || 0) === 1 && (op.p || P) === 225 && op.cin <= 64 && op.cout <= 64) {
      let fused = null;
      if (nx.op === 'norm' && nx.in === op.out && nx.c === op.cout && (nx.p || P) === 225 && !nx.relu) {
        fused = nx; skipOps.add(i + 1);
      }
      winoInfo.set(i, {fused});
    }
  }
  const fuseNorm = new Map();
  for (let i = 0; i + 1 < m.ops.length; i++) {
    const op = m.ops[i], nx = m.ops[i+1];
    if (skipOps.has(i) || nx.op !== 'norm' || nx.in !== op.out || nx.act !== 'MISH' || nx.relu || (nx.p || P) !== P) continue;
    const ok = (op.op === 'conv' && op.k === 1 && (op.p || P) === P && nx.c === op.cout) ||
               (op.op === 'addvec' && (op.p || P) === P && nx.c === op.c);
    if (ok) { fuseNorm.set(i, nx); skipOps.add(i + 1); }
  }
  for (let oi = 0; oi < m.ops.length; oi++) {
    const op = m.ops[oi];
    if (skipOps.has(oi)) continue;
    if (op.op === 'conv') {
      const inp = getTensor(op.in, op.cin, op.p || P);
      const out = getTensor(op.out, op.cout, op.p || P);
      const winfo = winoInfo.get(oi);
      if (winfo) {
        const wu = getWinoWeight(op.w, op.cin, op.cout);
        const uI = new Uint32Array([op.cin, inp.strideF, 0]);
        const ubI = GPU.device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        GPU.device.queue.writeBuffer(ubI, 0, uI);
        const bgI = bindGroup('winIn', [
          {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:SCRV}}, {binding:2, resource:{buffer:ubI}}
        ]);
        GPU.prepared.push({kind:'winIn', bg:bgI, x:Math.ceil(op.cin*16/64), y:1, nupd:[[ubI, uI, 2]]});
        const uG = new Uint32Array([op.cin, op.cout, 0]);
        const ubG = GPU.device.createBuffer({size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        GPU.device.queue.writeBuffer(ubG, 0, uG);
        const bgG = bindGroup('winGemm', [
          {binding:0, resource:{buffer:wu}}, {binding:1, resource:{buffer:SCRV}},
          {binding:2, resource:{buffer:SCRY}}, {binding:3, resource:{buffer:ubG}}
        ]);
        GPU.prepared.push({kind:'winGemm', bg:bgG, x:Math.ceil(op.cout/64), y:1, z4:true, zdiv:4, zmul:36, nupd:[[ubG, uG, 2]]});
        const fused = winfo.fused;
        const nOut = fused ? getTensor(fused.out, fused.c, fused.p || P) : null;
        const scBuf = fused ? getWeight(fused.scale) : DUMMY_SCALE;
        const biBuf = fused ? getWeight(fused.bias) : DUMMY_BIAS;
        const skipRaw = (fused && !op.acc && (inRefs.get(op.out) || 0) === 1) ? 1 : 0;
        const uO = new Uint32Array([op.cout, 0, op.acc ? 1 : 0, out.strideF, fused ? 1 : 0, skipRaw]);
        const ubO = GPU.device.createBuffer({size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        GPU.device.queue.writeBuffer(ubO, 0, uO);
        const bgO = bindGroup('winOut', [
          {binding:0, resource:{buffer:SCRY}}, {binding:1, resource:{buffer:out.buf}},
          {binding:2, resource:{buffer:fused ? nOut.buf : DUMMY_OUT}},
          {binding:3, resource:{buffer:scBuf}}, {binding:4, resource:{buffer:biBuf}},
          {binding:5, resource:{buffer:ubO}}
        ]);
        GPU.prepared.push({kind:'winOut', bg:bgO, x:Math.ceil(op.cout/2), y:1, nupd:[[ubO, uO, 1]]});
        continue;
      }
      const w = getWeight(op.w);
      if (op.k === 3) {
        const uarr = new Uint32Array([op.cin, op.cout, op.k, op.pad || 0, op.acc ? 1 : 0, op.p || P, inp.strideF, out.strideF, 0]);
        const ub = GPU.device.createBuffer({size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        GPU.device.queue.writeBuffer(ub, 0, uarr);
        const bg = bindGroup('convB32', [
          {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:w}},
          {binding:2, resource:{buffer:out.buf}}, {binding:3, resource:{buffer:ub}}
        ]);
        GPU.prepared.push({kind:'convB32', bg, x:Math.ceil(op.cout/32), y:Math.ceil((op.p||P)/32), z4:true, zdiv:4, ub, uarr});
      } else {
        const fn = fuseNorm.get(oi);
        let nstride = 0, fusedFlag = 0, skipRaw = 0;
        let scBuf = DUMMY_SCALE, biBuf = DUMMY_BIAS, nOutBuf = DUMMY_OUT;
        if (fn) {
          const nOut = getTensor(fn.out, fn.c, fn.p || P);
          nstride = nOut.strideF; fusedFlag = 1;
          scBuf = getWeight(fn.scale); biBuf = getWeight(fn.bias); nOutBuf = nOut.buf;
          skipRaw = ((inRefs.get(op.out) || 0) === 1 && !op.acc) ? 1 : 0;
        }
        const uarr = new Uint32Array([op.cin, op.cout, op.k, op.pad || 0, op.acc ? 1 : 0, op.p || P, inp.strideF, out.strideF, 0, nstride, fusedFlag, skipRaw]);
        const ub = GPU.device.createBuffer({size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
        GPU.device.queue.writeBuffer(ub, 0, uarr);
        const kkind = (op.out === GPU.meta.policy || op.out === GPU.meta.value) ? 'convBPol' : 'convB';
        const bg = bindGroup(kkind, [
          {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:w}},
          {binding:2, resource:{buffer:out.buf}}, {binding:3, resource:{buffer:ub}},
          {binding:4, resource:{buffer:scBuf}}, {binding:5, resource:{buffer:biBuf}},
          {binding:6, resource:{buffer:nOutBuf}}
        ]);
        GPU.prepared.push({kind:kkind, bg, x:Math.ceil(op.cout/64), y:Math.ceil((op.p||P)/64), ub, uarr});
      }
    } else if (op.op === 'norm') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const sc = getWeight(op.scale), bi = getWeight(op.bias);
      const uarr = new Uint32Array([c, p, inp.strideF, out.strideF, 0, 0, 0, 0, 0]);
      const ub = uniform(Array.from(uarr));
      const kind = op.relu ? 'normR' : 'norm';
      const bg = bindGroup(kind, [
        {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:sc}},
        {binding:2, resource:{buffer:bi}}, {binding:3, resource:{buffer:out.buf}},
        {binding:4, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind, bg, x:Math.ceil(c/16), y:Math.ceil(p/16), z4:true, ub, uarr});
    } else if (op.op === 'act') {
      const c = op.c, p = op.p || 1;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const ub = uniform([c, p, inp.strideF, out.strideF]);
      const kind = op.relu ? 'actR' : 'act';
      const bg = bindGroup(kind, [
        {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:out.buf}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind, bg, x:Math.ceil(c*p/64), y:1});
    } else if (op.op === 'gpool') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c*3, 1);
      const ub = uniform([c, p, inp.strideF, out.strideF]);
      const bg = bindGroup('gpool', [
        {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:out.buf}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'gpool', bg, x:c, y:1});
    } else if (op.op === 'vpool') {
      const c = op.c, p = op.p || P;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c*3, 1);
      const ub = uniform([c, p, inp.strideF, out.strideF]);
      const bg = bindGroup('vpool', [
        {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:out.buf}}, {binding:2, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'vpool', bg, x:c, y:1});
    } else if (op.op === 'matmul') {
      const inp = getTensor(op.in, op.ic, 1);
      const out = getTensor(op.out, op.oc, 1);
      const w = getWeight(op.w);
      const ub = uniform([op.ic, op.oc, inp.strideF, out.strideF]);
      const bg = bindGroup('matmul', [
        {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:w}},
        {binding:2, resource:{buffer:out.buf}}, {binding:3, resource:{buffer:ub}}
      ]);
      GPU.prepared.push({kind:'matmul', bg, x:Math.ceil(op.oc/64), y:1});
    } else if (op.op === 'addvec') {
      const c = op.c, p = op.p || 1;
      const inp = getTensor(op.in, c, p);
      const out = getTensor(op.out, c, p);
      const isW = !!GPU.meta.weights[op.vec];
      const vecT = isW ? null : getTensor(op.vec, c, 1);
      const vecBuf = isW ? getWeight(op.vec) : vecT.buf;
      const fn = fuseNorm.get(oi);
      let nstride = 0, fusedFlag = 0, skipRaw = 0;
      let scBuf = DUMMY_SCALE, biBuf = DUMMY_BIAS, nOutBuf = DUMMY_OUT;
      if (fn) {
        const nOut = getTensor(fn.out, fn.c, fn.p || P);
        nstride = nOut.strideF; fusedFlag = 1;
        scBuf = getWeight(fn.scale); biBuf = getWeight(fn.bias); nOutBuf = nOut.buf;
        skipRaw = ((inRefs.get(op.out) || 0) === 1) ? 1 : 0;
      }
      const ub = uniform([c, p, inp.strideF, isW ? 0 : vecT.strideF, out.strideF, nstride, fusedFlag, skipRaw]);
      const akind = GPU.f32T.has(op.in) ? 'addvec' : 'addvecH';
      const bg = bindGroup(akind, [
        {binding:0, resource:{buffer:inp.buf}}, {binding:1, resource:{buffer:vecBuf}},
        {binding:2, resource:{buffer:out.buf}}, {binding:3, resource:{buffer:ub}},
        {binding:4, resource:{buffer:scBuf}}, {binding:5, resource:{buffer:biBuf}},
        {binding:6, resource:{buffer:nOutBuf}}
      ]);
      GPU.prepared.push({kind:akind, bg, x:Math.ceil(c/16), y:Math.ceil(p/16)});
    } else {
      throw new Error('unknown op ' + op.op);
    }
  }
}

const P = 225;
const SLOTS = 64;
const MAXB = 64;
const BATCH_MAX = 64;   // large batches amortize the per-batch WebGPU dispatch cost
const BATCH_WAIT_MS = 2;
const OUT_BYTES = P * 4 + 12;
let DUMMY_SCALE = null, DUMMY_BIAS = null, DUMMY_OUT = null, SCRV = null, SCRY = null;
const GPU = {
  device:null, adapter:null, meta:null, raw:null,
  weights:new Map(), tensors:new Map(), prepared:[], pipelines:{}, gpuBytes:0, staging:[]
};

async function loadModel() {
  const adapter = await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
  if (!adapter) throw new Error('no WebGPU adapter');
  if (adapter.isFallbackAdapter || /swiftshader|software/i.test(String((adapter.info&&(adapter.info.description||adapter.info.architecture))||''))) throw new Error('software WebGPU adapter; use CPU backend');
  const device = await adapter.requestDevice({requiredFeatures:['timestamp-query','shader-f16']});
  GPU.adapter = adapter; GPU.device = device;
  const meta = await (await fetch('./dist/model.b10gomoku3.json', {cache:'no-store'})).json();
  GPU.meta = meta;
  const GH = 'https://ghfast.top/https://raw.githubusercontent.com/nana-smy/KataGomo/Gom2024/docs/wasm/dist/';
  const isLocal = /^(127\.0\.0\.1|localhost)$/.test(location.hostname);
  let res = null;
  const localUrl = './dist/model.b10gomoku3.f16.bin.gz';
  if (isLocal) {
    try { res = await fetch(localUrl, {cache:'force-cache'}); } catch (_) { res = null; }
    if (!res || !res.ok) res = null;
  }
  if (!res) {
    try { res = await fetch(GH + 'model.b10gomoku3.f16.bin.gz', {cache:'force-cache'}); } catch (_) { res = null; }
  }
  if (!res || !res.ok) res = await fetch(localUrl, {cache:'force-cache'});
  if (!res.ok) throw new Error('weights HTTP ' + res.status);
  const blob = await res.blob();
  const stream = blob.stream().pipeThrough(new DecompressionStream('gzip'));
  const buf = await new Response(stream).arrayBuffer();
  GPU.raw = new Uint16Array(buf);
  const ones = new Float32Array(128); ones.fill(1);
  DUMMY_SCALE = device.createBuffer({size:ones.byteLength, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  DUMMY_BIAS = device.createBuffer({size:ones.byteLength, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  device.queue.writeBuffer(DUMMY_SCALE, 0, ones);
  device.queue.writeBuffer(DUMMY_BIAS, 0, new Float32Array(128));
  DUMMY_OUT = device.createBuffer({size:64, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  for (const kind of ['convT64x32','convB','convB3','convBPol','convB32','winIn','winGemm','winOut','norm','normR','act','actR','gpool','vpool','matmul','addvec','addvecH']) {
    try {
      const mod = device.createShaderModule({code:SHADERS[kind]});
      const info = await mod.getCompilationInfo();
      if (info.messages.length) { throw new Error(kind + ' compile: ' + info.messages.map(m => m.lineNum + ':' + m.message).join(' | ')); }
      GPU.pipelines[kind] = await device.createComputePipelineAsync({layout:'auto', compute:{module:mod, entryPoint:'main'}});
    } catch (err) {
      throw new Error('shader ' + kind + ': ' + String(err && err.message || err));
    }
  }
  GPU.prepared = [];
  GPU.staging = [];
  for (let sx = 0; sx < SLOTS; sx++) {
    GPU.staging.push(device.createBuffer({size:P*4+16, usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label:'read:slot'+sx}));
  }
  GPU.readBuf = device.createBuffer({size:OUT_BYTES * SLOTS, usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label:'read:batch'});
  preallocateTensors();
  const winoBytes = 36 * 64 * 64 * 16 * 2;
  SCRV = device.createBuffer({size:winoBytes, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label:'winV'});
  SCRY = device.createBuffer({size:winoBytes, usage:GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label:'winY'});
  GPU.winoWeights = new Map();
  GPU.gpuBytes += winoBytes * 2;
  prepareOps();
  self.__profRes = await profilerBench();
  GPU.ready = true;
}


async function profilerBench() {
  try {
    const n = 56;
    for (const it of GPU.prepared) { if (it.nupd) for (const e of it.nupd) { e[1][e[2]] = n; GPU.device.queue.writeBuffer(e[0], 0, e[1]); } if (it.ub) { it.uarr[8] = n; GPU.device.queue.writeBuffer(it.ub, 0, it.uarr); } }
    const order = ['winIn','winGemm','winOut','convB','convB32','norm','act','pool','matmul','addvec'];
    const gk = k => (k==='winIn'||k==='winGemm'||k==='winOut'||k==='convB'||k==='convB32'||k==='matmul') ? k : (k==='addvec'||k==='addvecH') ? 'addvec' : (k==='convBPol'||k==='convB3') ? 'convB' : (k==='norm'||k==='normR') ? 'norm' : (k==='act'||k==='actR') ? 'act' : (k==='gpool'||k==='vpool') ? 'pool' : 'other';
    const groups = {}; for (const k of order) groups[k] = [];
    for (const it of GPU.prepared) groups[gk(it.kind)].push(it);
    const QN = order.length * 2;
    const qs = GPU.device.createQuerySet({type:'timestamp', count: QN});
    const qbuf = GPU.device.createBuffer({size: QN*8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC});
    const rbuf = GPU.device.createBuffer({size: QN*8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    let out = '';
    const counts = order.map(k=>groups[k].length).join(',');
    for (let rep = 0; rep < 2; rep++) {
      const enc = GPU.device.createCommandEncoder();
      for (let i = 0; i < order.length; i++) {
        const pass = enc.beginComputePass({timestampWrites:{querySet:qs, beginningOfPassWriteIndex:i*2, endOfPassWriteIndex:i*2+1}});
        let last = '';
        for (const it of groups[order[i]]) {
          if (it.kind !== last) { pass.setPipeline(makePipeline(it.kind)); last = it.kind; }
          pass.setBindGroup(0, it.bg);
          pass.dispatchWorkgroups(it.x, it.y, it.z4 ? Math.ceil(n / (it.zdiv || 4)) * (it.zmul || 1) : n);
        }
        pass.end();
      }
      enc.resolveQuerySet(qs, 0, QN, qbuf, 0);
      enc.copyBufferToBuffer(qbuf, 0, rbuf, 0, QN*8);
      GPU.device.queue.submit([enc.finish()]);
      await rbuf.mapAsync(GPUMapMode.READ, 0, QN*8);
      const ts = new BigUint64Array(rbuf.getMappedRange(0, QN*8).slice(0)); rbuf.unmap();
      let s = '';
      for (let i = 0; i < order.length; i++) s += order[i] + '=' + (Number(ts[i*2+1]-ts[i*2])/1e6).toFixed(1) + 'ms ';
      out = s.trim();
    }
    return 'PROF['+counts+'] '+out;
  } catch (e) { return 'PROFERR '+String(e && e.message || e); }
}
async function readTensor(name, c, p, slot) {
  const t = getTensor(name, c, p);
  const bytes = t.strideF * t.bps;
  const off = (slot || 0) * bytes;
  const staging = GPU.device.createBuffer({size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'read:' + name});
  const enc = GPU.device.createCommandEncoder();
  enc.copyBufferToBuffer(t.buf, off, staging, 0, bytes);
  GPU.device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const raw = staging.getMappedRange().slice(0, bytes);
  const out = new Float32Array(t.strideF);
  if (t.bps === 4) out.set(new Float32Array(raw));
  else { const u = new Uint16Array(raw); for (let i = 0; i < u.length; i++) out[i] = f16ToF32(u[i]); }
  staging.unmap();
  staging.destroy();
  return out;
}

function softmaxProb(a){let m=-Infinity;for(const x of a){if(x>m)m=x;}let sum=0;for(let i=0;i<a.length;i++){a[i]=Math.exp(a[i]-m);sum+=a[i];}for(let i=0;i<a.length;i++)a[i]/=sum;}
function probOut(pol,val){softmaxProb(pol);softmaxProb(val);}
async function runEval(spatial, global, outPolicy, outValue, slot) {
  await runEvalBatch([{spatial, global, outPolicy, outValue, slot: slot === undefined ? 0 : slot}]);
}

// --- batched forward: group up to BATCH_MAX independent evals into one compute pass ---
const evalQueue = [];
let evalFlushPending = false;

async function requestEval(job) { job.slot = await acquireSlot();
  return new Promise((resolve, reject) => {
    job.resolve = resolve;
    job.reject = reject;
    evalQueue.push(job);
    if (evalQueue.length >= BATCH_MAX) {
      if (evalFlushPending) { evalFlushPending = false; }
      flushEvalQueue();
    } else if (!evalFlushPending) {
      evalFlushPending = true;
      setTimeout(() => { evalFlushPending = false; flushEvalQueue(); }, BATCH_WAIT_MS);
    }
  });
}

let batchChain = Promise.resolve();
function runEvalBatchSerial(jobs) {
  const p = batchChain.then(() => runEvalBatch(jobs, true));
  batchChain = p.catch(() => {});
  return p;
}

async function flushEvalQueue() {
  if (!evalQueue.length) return;
  const jobs = evalQueue.splice(0, BATCH_MAX);
  try {
    // One single-readback mapAsync for the whole batch; serialize writes to the shared readBuf.
    await runEvalBatchSerial(jobs);
    for (const j of jobs) { j.resolve(); releaseSlot(j.slot); }
  } catch (err) {
    for (const j of jobs) { j.reject(err); releaseSlot(j.slot); }
  }
  if (evalQueue.length && !evalFlushPending) {
    evalFlushPending = true;
    setTimeout(() => { evalFlushPending = false; flushEvalQueue(); }, BATCH_WAIT_MS);
  }
}

async function runEvalBatch(jobs, singleReadback) {
  if (!GPU.ready) throw new Error('gpu not ready');
  const n = jobs.length;
  const gn = GPU.meta.global || 39;
  const spT = getTensor('spatial', 22, P);
  const glT = getTensor('global', gn, 1);
  for (let zi = 0; zi < n; zi++) {
    const j = jobs[zi];
    GPU.device.queue.writeBuffer(spT.buf, zi * spT.strideF * 4, j.spatial);
    GPU.device.queue.writeBuffer(glT.buf, zi * glT.strideF * 4, j.global.subarray(0, gn));
  }
  const ops = GPU.prepared;
  for (let oi = 0; oi < ops.length; oi++) {
    const it = ops[oi];
    if (it._lastN === n) continue;
    it._lastN = n;
    if (it.nupd) { for (const e of it.nupd) { e[1][e[2]] = n; GPU.device.queue.writeBuffer(e[0], 0, e[1]); } }
    if (it.ub) { it.uarr[8] = n; GPU.device.queue.writeBuffer(it.ub, 0, it.uarr); }
  }
  const outBytes = OUT_BYTES;
  const enc = GPU.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  // One dispatch per op covering the whole batch: grid.z = arena slice index.
  let lastKind = '';
  for (let oi = 0; oi < ops.length; oi++) {
    const it = ops[oi];
    if (it.kind !== lastKind) { pass.setPipeline(makePipeline(it.kind)); lastKind = it.kind; }
    pass.setBindGroup(0, it.bg);
    pass.dispatchWorkgroups(it.x, it.y, it.z4 ? Math.ceil(n / (it.zdiv || 4)) * (it.zmul || 1) : n);
  }
  pass.end();
  const polT = getTensor(GPU.meta.policy, 1, P);
  const valT = getTensor(GPU.meta.value, 3, 1);
  if (singleReadback) {
    for (let zi = 0; zi < n; zi++) {
      enc.copyBufferToBuffer(polT.buf, zi * polT.strideF * 4, GPU.readBuf, zi * outBytes, P * 4);
      enc.copyBufferToBuffer(valT.buf, zi * valT.strideF * 4, GPU.readBuf, zi * outBytes + P * 4, 12);
    }
  } else {
    for (let zi = 0; zi < n; zi++) {
      const j = jobs[zi];
      enc.copyBufferToBuffer(polT.buf, zi * polT.strideF * 4, GPU.staging[j.slot], 0, P * 4);
      enc.copyBufferToBuffer(valT.buf, zi * valT.strideF * 4, GPU.staging[j.slot], P * 4, 12);
    }
  }
  GPU.device.queue.submit([enc.finish()]);
  if (singleReadback) {
    await GPU.readBuf.mapAsync(GPUMapMode.READ, 0, n * outBytes);
    const all = new Float32Array(GPU.readBuf.getMappedRange(0, n * outBytes).slice(0));
    GPU.readBuf.unmap();
    const strideF = outBytes >> 2;
    for (let zi = 0; zi < n; zi++) {
      const j = jobs[zi]; const base = zi * strideF;
      j.outPolicy.set(all.subarray(base, base + P));
      j.outValue.set(all.subarray(base + P, base + P + 3));
    }
  } else {
    await Promise.all(jobs.map(async j => {
      await GPU.staging[j.slot].mapAsync(GPUMapMode.READ, 0, outBytes);
      const f32 = new Float32Array(GPU.staging[j.slot].getMappedRange(0, outBytes).slice(0));
      GPU.staging[j.slot].unmap();
      j.outPolicy.set(f32.subarray(0, P));
      j.outValue.set(f32.subarray(P, P + 3));
    }));
  }
  GPU.batches = (GPU.batches || 0) + 1;
  GPU.batchJobs = (GPU.batchJobs || 0) + n;
  GPU.batchMax = Math.max(GPU.batchMax || 0, n);
}

let SAB = null, CTRL = null, F32 = null;
let WASM_F32 = null;
const INPUT_OFF = 4, OUTPUT_OFF = 4 + 22*225 + 39;

let slotBusy = new Array(SLOTS).fill(false);
let slotWaiters = [];
function acquireSlot() {
  for (let i = 0; i < SLOTS; i++) if (!slotBusy[i]) { slotBusy[i] = true; return Promise.resolve(i); }
  return new Promise(res => slotWaiters.push(res));
}
function releaseSlot(i) {
  const w = slotWaiters.shift();
  if (w) w(i); else slotBusy[i] = false;
}

async function runShared(msg) { self.__directPort=1;
  self.__pN=(self.__pN||0)+1; if(self.__pN<=4)self.postMessage({type:'gpu-debug',text:'port eval '+self.__pN+' wasm='+(WASM_F32?1:0)+' gpu='+(GPU.ready?1:0)});
  const t0=performance.now();
  const ctrl = new Int32Array(msg.ctrlSab ? msg.ctrlSab : (WASM_F32 ? WASM_F32.buffer : msg.buffer), msg.ctrl, 1);
  try {
    if (!GPU.ready || !WASM_F32) throw new Error('gpu wasm not ready');
    const n = Math.max(1, Math.min(MAXB, msg.batch || 1));
    const spOff = msg.spatial >> 2;
    const glOff = msg.global >> 2;
    const polOff = msg.policy >> 2;
    const valOff = msg.value >> 2;
    const GN = GPU.meta.global || 19;
    const jobs = [];
    for (let i = 0; i < n; i++) {
      const spRaw = WASM_F32.subarray(spOff + i*22*225, spOff + (i+1)*22*225);
      const spatial = new Float32Array(22*225);
      for (let p = 0; p < 225; p++) for (let c = 0; c < 22; c++) spatial[c*225+p] = spRaw[p*22+c];
      const global = WASM_F32.subarray(glOff + i*GN, glOff + (i+1)*GN);
      const outPolicy = WASM_F32.subarray(polOff + i*225, polOff + (i+1)*225);
      const outValue = WASM_F32.subarray(valOff + i*3, valOff + (i+1)*3);
      jobs.push(requestEval({spatial, global, outPolicy, outValue}));
    }
    // The single NN server thread delivers all rows of a batch together; don't wait for the fallback timer.
    await Promise.resolve();
    if (evalQueue.length) flushEvalQueue();
    await Promise.all(jobs);
    Atomics.or(ctrl, 0, 1 << ((msg.seq || 0) & 31));
    Atomics.notify(ctrl, 0);
    GPU.evals = (GPU.evals || 0) + 1;
    GPU.msSum = (GPU.msSum || 0) + (performance.now() - t0);
    if (GPU.evals % 32 === 0) self.postMessage({type:'gpu-debug', text:'gpu eval avg ' + (GPU.msSum / GPU.evals).toFixed(1) + 'ms over ' + GPU.evals + ' batch ' + (GPU.batchJobs/GPU.batches).toFixed(2) + ' max ' + GPU.batchMax});
  } catch (err) {
    console.error('KG eval error', err && err.message || err); self.postMessage({type:'gpu-debug',text:'eval error '+(err&&err.message||err)});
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
      self.postMessage({type:'ready', bytes:(self.__profRes||'noprof'), gpuBytes:GPU.gpuBytes});
    } else if (msg.type === 'wasm') {
      WASM_F32 = new Float32Array(msg.buffer);
      self.postMessage({type:'wasmReady', bytes:msg.buffer.byteLength});
    } else if (msg.type === 'sab') {
      SAB = msg.sab; CTRL = new Int32Array(SAB, 0, 4); F32 = new Float32Array(SAB, 0);
    } else if (msg.type === 'port') {
      self.postMessage({type:'gpu-debug',text:'port accepted '+(msg.port?1:0)});
      msg.port.onmessage = (e) => { if (e.data && e.data.type === 'eval') runShared(e.data).catch(()=>{}); };
    } else if (msg.type === 'eval') {
      if (!GPU.ready || !SAB) throw new Error('gpu not ready');
      const nb = Math.max(1, Math.min(MAXB, msg.batch || 1));
      const polOff = GPU_IN + SP_STRIDE*nb + GL_STRIDE*nb;
      const valOff = polOff + POL_STRIDE*nb;
      const jobs = [];
      for (let i = 0; i < nb; i++) {
        jobs.push({
          spatial: F32.subarray(GPU_IN + SP_STRIDE*i, GPU_IN + SP_STRIDE*(i+1)),
          global: F32.subarray(GPU_IN + SP_STRIDE*nb + GL_STRIDE*i, GPU_IN + SP_STRIDE*nb + GL_STRIDE*(i+1)),
          outPolicy: F32.subarray(polOff + POL_STRIDE*i, polOff + POL_STRIDE*(i+1)),
          outValue: F32.subarray(valOff + VAL_STRIDE*i, valOff + VAL_STRIDE*(i+1)),
          slot: i
        });
      }
      const dt0 = performance.now();
      await runEvalBatch(jobs, true);
      GPU.directMs = (GPU.directMs || 0) + (performance.now() - dt0);
      GPU.directN = (GPU.directN || 0) + 1;
      GPU.directJobs = (GPU.directJobs || 0) + nb;
      GPU.directMax = Math.max(GPU.directMax || 0, nb);
      if (GPU.directN === 1 || GPU.directN % 8 === 0) self.postMessage({type:'gpu-debug', text:'direct avg ' + (GPU.directMs/GPU.directN).toFixed(1) + 'ms batch ' + (GPU.directJobs/GPU.directN).toFixed(2) + ' max ' + GPU.directMax + ' calls=' + GPU.directN + ' jobs=' + GPU.directJobs});
      Atomics.store(CTRL, 2, 1);
      Atomics.notify(CTRL, 2);
    } else if (msg.type === 'batchbench') {
      const n = Math.min(8, msg.n || 4);
      const spatial = new Float32Array(22*225); for (let i=0;i<spatial.length;i++) spatial[i]=(i%7)/7;
      const global = new Float32Array(39); for (let i=0;i<global.length;i++) global[i]=(i%5)/5;
      const jobs=[]; for(let i=0;i<n;i++) jobs.push({spatial,global,outPolicy:new Float32Array(225),outValue:new Float32Array(3),slot:i});
      const t0=performance.now(); await runEvalBatch(jobs); const ms=performance.now()-t0;
      let maxd=0; for(let i=1;i<n;i++){ for(let k=0;k<225;k++) maxd=Math.max(maxd,Math.abs(jobs[i].outPolicy[k]-jobs[0].outPolicy[k])); }
      self.postMessage({type:'batchbench', n, ms, maxPolicyDiff:maxd, policy0:jobs[0].outPolicy[0], value0:jobs[0].outValue[0]});
    } else if (msg.type === 'bench') {
      const n = msg.n || 10;
      const spatial = new Float32Array(22*225); for (let i=0;i<spatial.length;i++) spatial[i]=(i%7)/7;
      const global = new Float32Array(39); for (let i=0;i<global.length;i++) global[i]=(i%5)/5;
      const pol = new Float32Array(225), val = new Float32Array(3);
      const times = [];
      for (let i=0;i<n;i++) {
        const t0=performance.now();
        await runEval(spatial, global, pol, val, 0);
        times.push(performance.now()-t0);
      }
      const warm = times.slice(3);
      const avg = warm.reduce((a,b)=>a+b,0)/Math.max(1,warm.length);
      self.postMessage({type:'bench', times, avg, policy0:pol[0], value0:val[0]});    } else if (msg.type === 'read') {
      const arr = await readTensor(msg.name, msg.c, msg.p, 0);
      self.postMessage({type:'tensor', name:msg.name, data:Array.from(arr.slice(0, 24))});
    } else if (msg.type === 'weight') {
      const d = weightData(msg.id);
      self.postMessage({type:'weight', id:msg.id, n:d.length, data:Array.from(d.slice(0, 8))});
    } else if (msg.type === 'setread') {
      const b = getTensor(msg.name, msg.c, msg.p, 0);
      GPU.device.queue.writeBuffer(b.buf, 0, new Float32Array(msg.c*msg.p).fill(7));
      const arr = await readTensor(msg.name, msg.c, msg.p, 0);
      self.postMessage({type:'tensor', name:msg.name, data:Array.from(arr.slice(0, 8))});
    } else if (msg.type === 'rawconv') {
      const cin = msg.cin||1, cout = msg.cout||1, k = msg.k||1, p=225;      const ib = GPU.device.createBuffer({size:cin*p*4, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const wb = GPU.device.createBuffer({size:cout*cin*k*k*4, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      const ob = GPU.device.createBuffer({size:cout*p*4, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
      const iv = new Float32Array(cin*p); iv.fill(1);
      const wv = new Float32Array(cout*cin*k*k); wv.fill(1);
      GPU.device.queue.writeBuffer(ib,0,iv); GPU.device.queue.writeBuffer(wb,0,wv);
      const ub = uniform([cin,cout,k,msg.pad||0,0,p,0,0]);
      const bg = bindGroup('convT64x32',[{binding:0,resource:{buffer:ib}},{binding:1,resource:{buffer:wb}},{binding:2,resource:{buffer:ob}},{binding:3,resource:{buffer:ub}}]);
      const enc=GPU.device.createCommandEncoder(); const pass=enc.beginComputePass();
      pass.setPipeline(makePipeline('convT64x32')); pass.setBindGroup(0,bg); pass.dispatchWorkgroups(Math.ceil(cout/64),Math.ceil(p/32),1); pass.end();
      const st=GPU.device.createBuffer({size:64,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      enc.copyBufferToBuffer(ob,0,st,0,64); GPU.device.queue.submit([enc.finish()]);
      await st.mapAsync(GPUMapMode.READ); const f=new Float32Array(st.getMappedRange().slice(0)); st.unmap();
      self.postMessage({type:'rawconv', data:Array.from(f)});
    }
  } catch (err) {
    self.postMessage({type:'error', error:String(err && err.stack || err)});
    if (msg.type === 'eval') { Atomics.store(CTRL, 2, -1); Atomics.notify(CTRL, 2); }
  }
};















