const fs=require('fs');
const file=process.argv[2];
if(!file){console.error('usage: node patch-sab-pthread.js <katago.js>');process.exit(2)}
let s=fs.readFileSync(file,'utf8');
const orig='function kg_webgpu_eval(spatial,global,n,policy,value){if(typeof Module!=="undefined"&&typeof Module.kgGpuEval==="function"){Module.kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval(spatial,global,n,policy,value)}if(typeof self!=="undefined"&&typeof self.kgGpuEval==="function"){self.kgGpuEvalCalls=(self.kgGpuEvalCalls||0)+1;return self.kgGpuEval(spatial,global,n,policy,value)}return 0}';
const patched=`function kg_webgpu_eval(spatial,global,n,policy,value){
  if(typeof Module!=="undefined"&&typeof Module.kgGpuEval==="function"){Module.kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval(spatial,global,n,policy,value)}if(typeof self!=="undefined"&&typeof self.kgGpuEval==="function"){self.kgGpuEvalCalls=(self.kgGpuEvalCalls||0)+1;return self.kgGpuEval(spatial,global,n,policy,value)}self.__kgRawHit=(self.__kgRawHit||0)+1;
  if(self.__kgRawHit%16===1){try{self.postMessage({cmd:'evalhit',n:self.__kgRawHit})}catch(e){}}
  var PORT=(typeof self!=="undefined"&&self.__kgPort)||(typeof Module!=="undefined"&&Module.__kgPort);
  if(PORT){self.__kgPortHits=(self.__kgPortHits||0)+1;if(self.__kgPortHits%16===1){try{self.postMessage({cmd:'evport',n:self.__kgPortHits})}catch(e){}}}
  var SAB0=(typeof self!=="undefined"&&self.__kgGpuSAB)||(typeof Module!=="undefined"&&Module.__kgGpuSAB);
  if(SAB0){try{const C0=new Int32Array(SAB0);Atomics.add(C0,3,1)}catch(e){}}
  if(PORT && typeof HEAPF32!=="undefined"){
    const C=new Int32Array((self.__kgGpuSAB)||(Module.__kgGpuSAB));
    const seq=Atomics.add(C,1,1)&31; const bit=1<<seq;
    const __wb=(typeof wasmMemory!=="undefined"&&wasmMemory&&wasmMemory.buffer)?wasmMemory.buffer:HEAPF32.buffer;
    Atomics.store(C,2,0);
    PORT.postMessage({type:'eval',buffer:__wb,ctrl:8,ctrlSab:self.__kgGpuSAB,spatial:spatial,global:global,policy:policy,value:value,batch:n,seq:seq});
    while(true){
      const v=Atomics.load(C,2);
      if(v===-1){Atomics.store(C,2,0);return 0;}
      if((v&bit)!==0){Atomics.store(C,2,0);return 1;}
      Atomics.wait(C,2,v,100);
    }
  }
  var SAB=(typeof Module!=="undefined"&&Module.__kgGpuSAB)||(typeof self!=="undefined"&&self.__kgGpuSAB);
  if(SAB && typeof HEAPF32!=="undefined"){
    const C=new Int32Array(SAB);
    const seq=Atomics.add(C,1,1)&31; const bit=1<<seq;
    const ch=new BroadcastChannel('kgGpuEvalBus');
    const __wb2=(typeof wasmMemory!=="undefined"&&wasmMemory&&wasmMemory.buffer)?wasmMemory.buffer:HEAPF32.buffer;
    Atomics.store(C,2,0);
    ch.postMessage({type:'eval',buffer:__wb2,ctrl:8,ctrlSab:SAB,spatial:spatial,global:global,policy:policy,value:value,batch:n,seq:seq});
    while(true){const v=Atomics.load(C,2);if(v===-1){Atomics.store(C,2,0);ch.close();return 0;}if((v&bit)!==0){Atomics.store(C,2,0);ch.close();return 1;}Atomics.wait(C,2,v,100);}
  }
  if(typeof Module!=="undefined"&&typeof Module.kgGpuEval==="function"){Module.kgGpuEvalCalls=(Module.kgGpuEvalCalls||0)+1;return Module.kgGpuEval(spatial,global,n,policy,value)}
  if(typeof self!=="undefined"&&typeof self.kgGpuEval==="function"){self.kgGpuEvalCalls=(self.kgGpuEvalCalls||0)+1;return self.kgGpuEval(spatial,global,n,policy,value)}
  return 0
}`;
const kStart=s.indexOf('function kg_webgpu_eval(');
if(kStart>=0 && s.includes('__kgPort')){
  const kEnd=s.indexOf('}if(ENVIRONMENT_IS_PTHREAD){self.addEventListener', kStart);
  if(kEnd<0){console.error('patched function end not found');process.exit(4)}
  s=s.slice(0,kStart)+patched+s.slice(kEnd+1);
} else {
  if(!s.includes(orig)){console.error('original kg_webgpu_eval not found');process.exit(3)}
  s=s.replace(orig,patched);
  s=s.replace('function ExitStatus(status)', "if(ENVIRONMENT_IS_PTHREAD){self.addEventListener('message',e=>{if(e.data&&e.data.type==='kg-sab'&&e.data.sab){self.__kgGpuSAB=e.data.sab;}if(e.data&&e.data.type==='kg-port'&&e.data.sab&&e.data.port){self.__kgGpuSAB=e.data.sab;self.__kgPort=e.data.port;}});}function ExitStatus(status)");
  s=s.replace('var msg={cmd:"run",start_routine:threadParams.startRoutine,arg:threadParams.arg,pthread_ptr:threadParams.pthread_ptr};', 'var msg={cmd:"run",start_routine:threadParams.startRoutine,arg:threadParams.arg,pthread_ptr:threadParams.pthread_ptr,kgGpuSAB:self.__kgGpuSAB};if(self.__kgGpuWorker&&self.__kgGpuSAB){var kgCh=new MessageChannel();self.__kgGpuWorker.postMessage({type:"port",port:kgCh.port2},[kgCh.port2]);msg.port=kgCh.port1;worker.postMessage(msg,[kgCh.port1])}else{worker.postMessage(msg,threadParams.transferList)}');
  s=s.replace('}else{worker.postMessage(msg,threadParams.transferList)}worker.postMessage(msg,threadParams.transferList);', '}else{worker.postMessage(msg,threadParams.transferList)}');
  s=s.replace('__emscripten_thread_init(msgData["pthread_ptr"],0,0,1,0,0);', 'if(msgData["port"])self.__kgPort=msgData["port"];__emscripten_thread_init(msgData["pthread_ptr"],0,0,1,0,0);');
  s=s.replace('worker.postMessage({cmd:"load",handlers:handlers,wasmMemory:wasmMemory,wasmModule:wasmModule})', 'worker.postMessage({cmd:"load",handlers:handlers,wasmMemory:wasmMemory,wasmModule:wasmModule,...(typeof Module!=="undefined"&&Module.__kgGpuSAB?{kgGpuSAB:Module.__kgGpuSAB}:{})})');
  s=s.replace('var cmd=msgData["cmd"];', 'var cmd=msgData["cmd"];if(msgData["kgGpuSAB"]){self.__kgGpuSAB=msgData["kgGpuSAB"];if(typeof Module!=="undefined")Module.__kgGpuSAB=msgData["kgGpuSAB"];self.postMessage({cmd:"saback",ok:1})}');
  s=s.replace('worker.onmessage=e=>{var d=e["data"];var cmd=d["cmd"];', 'worker.onmessage=e=>{var d=e["data"];var cmd=d["cmd"];if(cmd==="saback"){Module.__kgSabAck=(Module.__kgSabAck||0)+1;return}if(cmd==="evalhit"){Module.__kgEvalHits=d.n;return}if(cmd==="evport"){Module.__kgPortHits=d.n;return}');
  s=s.replace('var calledRun;', 'Module.PThread=PThread;var calledRun;');
}
// Diagnostics: capture pthread crash stack / nested worker errors into page kgDebug
if(s.includes('}catch(ex){__emscripten_thread_crashed();throw ex}')) s=s.replace('}catch(ex){__emscripten_thread_crashed();throw ex}', '}catch(ex){try{postMessage({cmd:"kgerr",msg:String(ex&&ex.message||ex),stack:String(ex&&ex.stack||""),line:ex&&ex.lineNumber,file:ex&&ex.fileName})}catch(_){}__emscripten_thread_crashed();throw ex}');
if(!s.includes('if(cmd==="kgerr"){')) s=s.replace('if(cmd==="saback"){', 'if(cmd==="kgerr"){try{console.error("KG_CRASH",d);self.postMessage({type:"debug",text:"KG_CRASH "+JSON.stringify(d)})}catch(_){}return}if(cmd==="saback"){',1);
if(!s.includes('KG_WERR')) s=s.replace('worker.onerror=e=>{var message="worker sent an error!";err(', 'worker.onerror=e=>{var message="worker sent an error!";try{self.postMessage({type:"debug",text:"KG_WERR "+JSON.stringify({msg:e.message,file:e.filename,line:e.lineno,col:e.colno,stack:String(e.error&&e.error.stack||"")})})}catch(_){}err(');

s=s.replace('function ExitStatus(status)', "if(ENVIRONMENT_IS_PTHREAD){self.addEventListener('message',e=>{if(e.data&&e.data.type==='kg-sab'&&e.data.sab){self.__kgGpuSAB=e.data.sab;}if(e.data&&e.data.type==='kg-port'&&e.data.sab&&e.data.port){self.__kgGpuSAB=e.data.sab;self.__kgPort=e.data.port;}});}function ExitStatus(status)");
s=s.replace('var msg={cmd:"run",start_routine:threadParams.startRoutine,arg:threadParams.arg,pthread_ptr:threadParams.pthread_ptr};', 'var msg={cmd:"run",start_routine:threadParams.startRoutine,arg:threadParams.arg,pthread_ptr:threadParams.pthread_ptr,kgGpuSAB:self.__kgGpuSAB};if(self.__kgGpuWorker&&self.__kgGpuSAB){var kgCh=new MessageChannel();self.__kgGpuWorker.postMessage({type:"port",port:kgCh.port2},[kgCh.port2]);msg.port=kgCh.port1;worker.postMessage(msg,[kgCh.port1])}else{worker.postMessage(msg,threadParams.transferList)}');
s=s.replace('}else{worker.postMessage(msg,threadParams.transferList)}worker.postMessage(msg,threadParams.transferList);', '}else{worker.postMessage(msg,threadParams.transferList)}');
s=s.replace('__emscripten_thread_init(msgData["pthread_ptr"],0,0,1,0,0);', 'if(msgData["port"])self.__kgPort=msgData["port"];__emscripten_thread_init(msgData["pthread_ptr"],0,0,1,0,0);');
s=s.replace('worker.postMessage({cmd:"load",handlers:handlers,wasmMemory:wasmMemory,wasmModule:wasmModule})', 'worker.postMessage({cmd:"load",handlers:handlers,wasmMemory:wasmMemory,wasmModule:wasmModule,...(typeof Module!=="undefined"&&Module.__kgGpuSAB?{kgGpuSAB:Module.__kgGpuSAB}:{})})');
s=s.replace('var cmd=msgData["cmd"];', 'var cmd=msgData["cmd"];if(msgData["kgGpuSAB"]){self.__kgGpuSAB=msgData["kgGpuSAB"];if(typeof Module!=="undefined")Module.__kgGpuSAB=msgData["kgGpuSAB"];self.postMessage({cmd:"saback",ok:1})}');
s=s.replace('worker.onmessage=e=>{var d=e["data"];var cmd=d["cmd"];', 'worker.onmessage=e=>{var d=e["data"];var cmd=d["cmd"];if(cmd==="saback"){Module.__kgSabAck=(Module.__kgSabAck||0)+1;return}if(cmd==="evalhit"){Module.__kgEvalHits=d.n;return}if(cmd==="evport"){Module.__kgPortHits=d.n;return}');
s=s.replace('var calledRun;', 'Module.PThread=PThread;var calledRun;');
fs.writeFileSync(file,s);
console.log('patched direct port + pthread SAB bridge, bytes='+s.length);
