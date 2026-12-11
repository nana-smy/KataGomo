importScripts('dist/katago.js?v=20261211t');
let M=null, ready=false, board=15;
let gpuWorker=null, GPUReady=false, SAB=null, CTRL=null, F32=null;
let gpuEvals=0;
const GPU_IN=4, GPU_OUT=4+22*225+39;
const enc=new TextEncoder();
function cstr(s){const p=M._malloc(s.length*3+8);M.HEAPU8.set([...enc.encode(s),0],p);return p;}
let bridgeCalls=0;
self.kgGpuEval=function(spatialPtr,globalPtr,n,policyPtr,valuePtr){
  bridgeCalls++;
  if(!GPUReady||!CTRL||!M) return 0;
  // serialize the synchronous bridge; C++ search threads block here
  while(Atomics.compareExchange(CTRL,0,0,1)!==0){
    if(Atomics.wait(CTRL,0,1,20)==='timed-out'){}
  }
  try{
    F32.set(M.HEAPF32.subarray(spatialPtr>>2,(spatialPtr>>2)+22*225),GPU_IN);
    F32.set(M.HEAPF32.subarray(globalPtr>>2,(globalPtr>>2)+39),GPU_IN+22*225);
    Atomics.store(CTRL,2,0);
    gpuWorker.postMessage({type:'eval'});
    const r=Atomics.wait(CTRL,2,0,180000);
    if(r==='timed-out'||Atomics.load(CTRL,2)!==1){return 0;}
    M.HEAPF32.set(F32.subarray(GPU_OUT,GPU_OUT+225),policyPtr>>2);
    M.HEAPF32.set(F32.subarray(GPU_OUT+225,GPU_OUT+228),valuePtr>>2);
    return 1;
  } finally {
    Atomics.store(CTRL,2,0);
    Atomics.store(CTRL,0,0);
    Atomics.notify(CTRL,0);
  }
};
function sendReqText(ms){return new Promise((res,rej)=>{const t=setTimeout(()=>rej(new Error('engine timeout')),ms);const old=M._kg_genmove; /* no */});}
self.onmessage=async(e)=>{
  const d=e.data;
  try{
    if(d.type==='init'){
      board=d.board||15;
      postMessage({type:'progress',pct:d.modelBuffer?88:2,text:'启动 WebGPU 后端…'});
      if(navigator.gpu){
        try{
          gpuWorker=new Worker('gpu-worker.js?v=33');
          await new Promise((res,rej)=>{
            const tm=setTimeout(()=>rej(new Error('GPU init timeout')),90000);
            gpuWorker.onmessage=(ev)=>{
              if(ev.data.type==='ready'){clearTimeout(tm);res();}
              else if(ev.data.type==='error'){clearTimeout(tm);rej(new Error(ev.data.error));}
            };
            gpuWorker.onerror=(ev)=>{clearTimeout(tm);rej(new Error(ev.message||'gpu worker error'));};
            gpuWorker.postMessage({type:'init'});
          });
          const sab=new SharedArrayBuffer((GPU_OUT+228)*4+16);
          CTRL=new Int32Array(sab,0,4);F32=new Float32Array(sab,0);
          gpuWorker.postMessage({type:'sab',sab});
          GPUReady=true;
          postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'WebGPU 网络已就绪'});
        }catch(err){postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'WebGPU 不可用，使用 CPU 后端'});gpuWorker=null;GPUReady=false;}
      }
      let mb;
      if(d.modelBuffer){
        // The page downloads the ~93MB model itself (worker fetch can stall on some proxies)
        mb=new Uint8Array(d.modelBuffer);
      }else{
        postMessage({type:'progress',pct:7,text:'下载模型权重（约 93MB）…'});
        const r=await fetch(d.model);
        const total=+(r.headers.get('content-length')||0);
        const chunks=[];let got=0;
        if(r.body){const reader=r.body.getReader();while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);got+=value.length;if(total)postMessage({type:'progress',pct:5+Math.round(got/total*80),text:`下载权重 ${Math.round(got/1048576)} / ${Math.round(total/1048576)} MB`});}}
        else chunks.push(new Uint8Array(await r.arrayBuffer()));
        mb=new Uint8Array(got);let o=0;for(const c of chunks){mb.set(c,o);o+=c.length;}
      }
      postMessage({type:'progress',pct:d.modelBuffer?92:88,text:'配置运行时…'});
      const cfg=await (await fetch(d.cfg+(d.cfg.includes('?')?'&':'?')+'v=20261211x')).text();
      const mv=(cfg.match(/maxVisits\s*=\s*(\d+)/)||[])[1]||'none';
      const lv=(cfg.match(/lagBuffer\s*=\s*([0-9.]+)/)||[])[1]||'none';
      postMessage({type:'progress',pct:93,text:'cfg maxVisits='+mv+' lag='+lv});
      M=await createKataGo({mainScriptUrlOrBlob:new URL('dist/katago.js',self.location.href).href,locateFile:f=>new URL('dist/'+f+(f.endsWith('.wasm')?'?v=20261211t':''),self.location.href).href,print:m=>console.log('[kata]',m),printErr:m=>console.error('[kata]',m)});
      M.kgGpuEval=self.kgGpuEval;
      M.FS.writeFile('/model.bin.gz',mb);M.FS.writeFile('/gtp.cfg',cfg);
      postMessage({type:'progress',pct:94,text:'加载 b18c384n 神经网络…'});
      const rc=M.ccall('kg_init','number',['string','string','number','number'],['/model.bin.gz','/gtp.cfg',board,Math.min(4,Math.max(1,Number(d.threads)||4))]);
      if(rc!==0){postMessage({type:'error',error:M.ccall('kg_last_error','string',[],[])});return;}
      if(GPUReady && gpuWorker){
        await new Promise((res,rej)=>{
          const tm=setTimeout(()=>rej(new Error('GPU wasm memory timeout')),15000);
          gpuWorker.onmessage=(ev)=>{
            if(ev.data.type==='wasmReady'){clearTimeout(tm);res();}
            else if(ev.data.type==='gpu-debug'){if(String(ev.data.text||'').startsWith('eval done'))gpuEvals++;postMessage({type:'progress',pct:95,text:ev.data.text});}
            else if(ev.data.type==='error'){clearTimeout(tm);rej(new Error(ev.data.error));}
          };
          gpuWorker.onerror=(ev)=>{clearTimeout(tm);rej(new Error(ev.message||'gpu worker error'));};
          gpuWorker.postMessage({type:'wasm',buffer:M.HEAPU8.buffer});
        });
      }
      try{M.ccall('kg_set_gpu_enabled',null,['number'],[GPUReady?1:0]);}catch(e){console.error('[kata] gpu flag',e);}
      ready=true;postMessage({type:'ready',backend:GPUReady?'webgpu':'eigen'});return;
    }
    if(d.type==='genmove'){
      if(!ready){postMessage({type:'result',req:d.req,error:'not ready'});return;}
      const t0=performance.now();
      const sec=Math.max(10,Number(d.seconds)||10);
      postMessage({type:'progress',pct:95,text:'search '+sec+'s threads '+Math.min(4,Math.max(1,Number(d.threads)||4))});
      const raw=M.ccall('kg_genmove','string',['string','number','number'],[d.moves||'',d.color||2,sec]);
      let result;try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
      result.req=d.req;result.kind=(d.type==='hint'||d.hint)?'hint':'move';result.elapsed=Math.round(performance.now()-t0);
      result.wrapper=gpuEvals;
      if(result.error)result.error=String(result.error).slice(0,200);
      postMessage({...result,type:'result'});
      return;
    }
  }catch(err){postMessage({type:'error',error:String(err&&err.stack||err)});}
};
