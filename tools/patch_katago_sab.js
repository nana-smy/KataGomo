const fs=require('fs');
const file=process.argv[2];
if(!file){console.error('usage: node patch_katago_sab.js <katago.js>');process.exit(2)}
let s=fs.readFileSync(file,'utf8');
const orig=`function kg_webgpu_eval(spatial,global,n,policy,value){if(typeof Module!=="undefined"&&typeof Module.kgGpuEval==="function"){Module.kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval(spatial,global,n,policy,value)}if(typeof self!=="undefined"&&typeof self.kgGpuEval==="function"){self.kgGpuEvalCalls=(self.kgGpuEvalCalls||0)+1;return self.kgGpuEval(spatial,global,n,policy,value)}return 0}`;
const patched=`function kg_webgpu_eval(spatial,global,n,policy,value){
  if(typeof Module!=="undefined" && Module.__kgGpuSAB && Module.HEAPF32){
    const F=new Float32Array(Module.__kgGpuSAB);
    const C=new Int32Array(Module.__kgGpuSAB);
    const SP=22*225, GL=39, POL=225, VAL=3, IN=4;
    const nb=Math.max(1,Math.min(16,n));
    const polOff=IN+SP*nb+GL*nb;
    const valOff=polOff+POL*nb;
    const sp=spatial>>2, gl=global>>2, po=policy>>2, va=value>>2;
    for(let i=0;i<nb;i++){
      F.set(Module.HEAPF32.subarray(sp+SP*i,sp+SP*(i+1)),IN+SP*i);
      F.set(Module.HEAPF32.subarray(gl+GL*i,gl+GL*(i+1)),IN+SP*nb+GL*i);
    }
    Atomics.store(C,2,0);
    const ch=new BroadcastChannel('kgGpuEvalBus');
    ch.postMessage({type:'eval',buffer:Module.HEAPF32.buffer,ctrl:8,spatial:spatial,global:global,policy:policy,value:value,batch:nb});
    const r=Atomics.wait(C,2,0,180000);
    ch.close();
    if(r==='timed-out'||Atomics.load(C,2)!==1)return 0;
    for(let i=0;i<nb;i++){
      Module.HEAPF32.set(F.subarray(polOff+POL*i,polOff+POL*(i+1)),po+POL*i);
      Module.HEAPF32.set(F.subarray(valOff+VAL*i,valOff+VAL*(i+1)),va+VAL*i);
    }
    return 1;
  }
  if(typeof Module!=="undefined"&&typeof Module.kgGpuEval==="function"){Module.kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval(spatial,global,n,policy,value)}
  if(typeof self!=="undefined"&&typeof self.kgGpuEval==="function"){self.kgGpuEvalCalls=(self.kgGpuEvalCalls||0)+1;return self.kgGpuEval(spatial,global,n,policy,value)}
  return 0
}`;
if(s.includes('__kgGpuSAB')){console.log('already patched');process.exit(0)}
if(!s.includes(orig)){console.error('original kg_webgpu_eval not found');process.exit(3)}
s=s.replace(orig,patched);
fs.writeFileSync(file,s);
console.log('patched SAB bridge, bytes='+s.length);
