const KG_VER='r19';
importScripts('dist/gpu/katago.js?v='+KG_VER);
let M=null, ready=false, board=15, gRule='freestyle', gModelPath='/model.bin.gz';
let RTPOLL=null, RTREQ=0, RTKIND='move', RTSTART=0;
function stopRTPoll(){ if(RTPOLL){ clearInterval(RTPOLL); RTPOLL=null; } }
let LAST_N=1, gpuWorker=null, gpuSAB=null, GPUReady=false, SAB=null, CTRL=null, F32=null, STOP_CTRL=null;
const GPU_IN=4;
// v81: 槽位默认由本地启发式（Eigen/无GPU路径），GPU 路径以 gpu-worker 回传的 slots 为准
let TOUCH_POINTS=-1;
function detectMobileHint(){const ua=navigator.userAgent||'';if(/Android|iPhone|iPad|iPod|Mobile|HarmonyOS/i.test(ua))return true;const tp=TOUCH_POINTS>=0?TOUCH_POINTS:(navigator.maxTouchPoints||0);if(/Macintosh/i.test(ua)&&tp>1)return true;return false;}

function effectiveThreads(requested){
  const base = Math.min(SLOTS, Math.max(1, Number(requested) || 8));
  // Large CPU boards run one b18 model on 2 Eigen NN server threads; high search-thread counts
  // (e.g. the 56 tuned for WebGPU) only thrash and can stall the search clock. Cap at cores/8.
  if(!GPUReady && board !== 15){
    const cores = Math.max(1, Number(navigator.hardwareConcurrency) || 4);
    return Math.max(1, Math.min(base, 8, cores));
  }
  return base;
}
function fallbackSlots(){if(detectMobileHint())return 16;const dm=Number(navigator.deviceMemory)||0;if(dm>0&&dm<=2)return 16;if(dm>0&&dm<=4)return 32;return 64;}
let SLOTS=fallbackSlots(), MAXB=SLOTS;
const SP_STRIDE=22*225, GL_STRIDE=39, POL_STRIDE=225, VAL_STRIDE=3;
const enc=new TextEncoder();
function cstr(s){const p=M._malloc(s.length*3+8);M.HEAPU8.set([...enc.encode(s),0],p);return p;}
self.kgGpuEval=function(spatialPtr,globalPtr,n,policyPtr,valuePtr){
  if(!GPUReady||!CTRL||!M) return 0;
  if(n>1 && !self._loggedBatch){self._loggedBatch=1;console.log('[kg] batch n='+n);}
  while(Atomics.compareExchange(CTRL,0,0,1)!==0){
    if(Atomics.wait(CTRL,0,1,20)==='timed-out'){}
  }
  try{
    const nb = Math.max(1, Math.min(MAXB, n|0)); LAST_N=nb;
    self.__gCalls=(self.__gCalls||0)+1; self.__gJobs=(self.__gJobs||0)+nb; self.__gHist=self.__gHist||{}; self.__gHist[nb]=(self.__gHist[nb]||0)+1;
    const sp0=spatialPtr>>2; for(let bi=0;bi<nb;bi++){for(let pp=0;pp<225;pp++){for(let cc=0;cc<22;cc++){F32[GPU_IN+bi*SP_STRIDE+cc*225+pp]=M.HEAPF32[sp0+bi*SP_STRIDE+pp*22+cc];}}}
    try{if(!self.__inpLog){self.__inpLog=1;let s=0;for(let i=0;i<22*225;i++)s+=Math.abs(M.HEAPF32[sp0+i]);self.__inpSum=s;postMessage({type:'debug',text:'inp sum='+s.toFixed(3)+' a='+M.HEAPF32[sp0]+','+M.HEAPF32[sp0+1]+' b='+M.HEAPF32[sp0+22]+','+M.HEAPF32[sp0+23]});}}catch(e){}
    F32.set(M.HEAPF32.subarray(globalPtr>>2,(globalPtr>>2)+GL_STRIDE*nb),GPU_IN+SP_STRIDE*nb);
    const polOff=GPU_IN+SP_STRIDE*nb+GL_STRIDE*nb;
    const valOff=polOff+POL_STRIDE*nb;
    Atomics.store(CTRL,2,0);
    gpuWorker.postMessage({type:'eval',batch:nb});
    const r=Atomics.wait(CTRL,2,0,30000);
    if(r==='timed-out'||Atomics.load(CTRL,2)!==1){
      try{postMessage({type:'error',error:r==='timed-out'?'GPU eval timeout':'GPU eval failed'});}catch(_){}
      return 0;
    }
    try{if(!self.__topLog){self.__topLog=1;let bi=0,bv=-1e9;for(let i=0;i<225;i++){let v=F32[polOff+i];if(v>bv){bv=v;bi=i;}}postMessage({type:'debug',text:'pol top='+bi+' v='+bv.toFixed(4)+' p0='+F32[polOff]+' val='+F32[valOff].toFixed(4)});}}catch(e){}
    M.HEAPF32.set(F32.subarray(polOff,polOff+POL_STRIDE*nb),policyPtr>>2); try{if(!self.__polLog||self.__polLog<5){self.__polLog=(self.__polLog||0)+1;console.info('[gpuout]',F32[polOff],F32[polOff+1],M.HEAPF32[policyPtr>>2],M.HEAPF32[(policyPtr>>2)+1]);}}catch(e){}
    M.HEAPF32.set(F32.subarray(valOff,valOff+VAL_STRIDE*nb),valuePtr>>2); try{self.__gpuVal=[F32[valOff],F32[valOff+1],F32[valOff+2]];}catch(e){}
    return 1;
  } finally {
    Atomics.store(CTRL,2,0);
    Atomics.store(CTRL,0,0);
    Atomics.notify(CTRL,0);
  }
};
self.onmessage=async(e)=>{
  const d=e.data;
  try{
    if(['init','reset','retune','analyze','genmove','hint','stopponder'].includes(d.type)) stopRTPoll();
    if(d.type==='init'){
      board=d.board||15;
      if(d.stopSab){try{STOP_CTRL=new Int32Array(d.stopSab);}catch(e){STOP_CTRL=null;}}
      if(d.touchPoints!==undefined){TOUCH_POINTS=Number(d.touchPoints)||0;if(!GPUReady){} }
      postMessage({type:'progress',pct:d.modelBuffer?88:2,text:'启动神经网络后端…'});
      if(navigator.gpu && !d.forceCpu){
        try{
          gpuWorker=new Worker(d.nnWorker==='onnx'?'onnx-worker.js?v=20261212nano4':(d.nnWorker==='gpu-b10'?'gpu-worker-b10-port-fix-gomoku-v9v54.js?v=v84d':'gpu-worker.js?v=20261212b10'));
          let gpuSlots=0, gpuProfile=null;
          await new Promise((res,rej)=>{
            const tm=setTimeout(()=>rej(new Error('GPU init timeout')),90000);
            gpuWorker.onmessage=(ev)=>{
              console.log('[gpu]',ev.data.type,ev.data.text||'');
              if(ev.data.type==='gpu-debug'){self.__gpuDebugText=ev.data.text;postMessage({type:'progress',pct:95,text:ev.data.text});}else if(ev.data.type==='ready'){self.__gpuInfo='bytes='+ev.data.bytes+' gpuBytes='+ev.data.gpuBytes+(ev.data.slots?' slots='+ev.data.slots:'');gpuSlots=Number(ev.data.slots)||0;gpuProfile=ev.data.profile||null;clearTimeout(tm);res();}
              else if(ev.data.type==='error'){clearTimeout(tm);rej(new Error(ev.data.error));}
            };
            gpuWorker.onerror=(ev)=>{clearTimeout(tm);rej(new Error(ev.message||'gpu worker error'));};
            gpuWorker.postMessage({type:'init', modelBase:(d.gpuModel==='model.b10gomoku2'?'model.b10gomoku2':(d.gpuModel==='model.b10gomoku'?'model.b10gomoku':'model.b10gomoku3')), touchPoints: TOUCH_POINTS>=0?TOUCH_POINTS:(Number(navigator.maxTouchPoints)||0)});
          });
          if(gpuSlots>0){SLOTS=Math.max(1,Math.min(64,gpuSlots));MAXB=SLOTS;}
          self.__gpuSlots=SLOTS; self.__gpuProfile=gpuProfile;
          const sab=gpuSAB=new SharedArrayBuffer((4+MAXB*(SP_STRIDE+GL_STRIDE+POL_STRIDE+VAL_STRIDE))*4+16);
          CTRL=new Int32Array(sab,0,4);F32=new Float32Array(sab,0);
          gpuWorker.postMessage({type:'sab',sab});
          GPUReady=true;
          postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'神经网络已就绪'});
        }catch(err){postMessage({type:'progress',pct:d.modelBuffer?90:6,text:'神经网络不可用: '+String(err&&err.message||err).slice(0,120)});console.error('[kg] nn init failed',err&&err.stack||err);gpuWorker=null;GPUReady=false;}
      }
      let mb;
      if(d.modelBuffer){ mb=new Uint8Array(d.modelBuffer); }
      else{
        postMessage({type:'progress',pct:7,text:'下载模型权重…'});
        const r=await fetch(d.model);
        const total=+(r.headers.get('content-length')||0);
        const chunks=[];let got=0;
        if(r.body){const reader=r.body.getReader();while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);got+=value.length;if(total)postMessage({type:'progress',pct:5+Math.round(got/total*80),text:`下载权重 ${Math.round(got/1048576)} / ${Math.round(total/1048576)} MB`});}}
        else chunks.push(new Uint8Array(await r.arrayBuffer()));
        mb=new Uint8Array(got);let o=0;for(const c of chunks){mb.set(c,o);o+=c.length;}
      }
      postMessage({type:'progress',pct:d.modelBuffer?92:88,text:'配置运行时…'});
      const KB=KG_VER;
      let cfg=await (await fetch(d.cfg+'?v='+KB)).text();
      // GPU path: single NN server thread so all search threads' queries funnel into one batch
      // (multiple Eigen server threads each call the WebGPU bridge and get serialized, forcing batch=1).
      if(GPUReady) cfg += '\nnumEigenThreadsPerModel = 1\n';
      else {
        // Eigen backend allocates a full compute handle per NN server thread. On the large
        // multi-size b18 weights, many handles exhaust the 4GB wasm memory; cap at 2 for
        // both stability and 2x parallel NN evaluation on CPU boards.
        const nnt = Math.max(1, Math.min(2, Number(d.threads) || 8));
        if(/^\s*numEigenThreadsPerModel\s*=/m.test(cfg)) cfg = cfg.replace(/^\s*numEigenThreadsPerModel\s*=.*$/m, 'numEigenThreadsPerModel = ' + nnt);
        else cfg += '\nnumEigenThreadsPerModel = ' + nnt + '\n';
      }
      if(d.hashPow){const hp=Number(d.hashPow);if(hp>=14&&hp<=22){if(/^\s*nnCacheSizePowerOfTwo\s*=/m.test(cfg))cfg=cfg.replace(/^\s*nnCacheSizePowerOfTwo\s*=.*$/m,'nnCacheSizePowerOfTwo = '+hp);else cfg+='\nnnCacheSizePowerOfTwo = '+hp+'\n';}}
      if(!GPUReady){SLOTS=fallbackSlots();MAXB=SLOTS;}
      M=await createKataGo({kgGpuSAB:gpuSAB,kgGpuCtrl:8,mainScriptUrlOrBlob:new URL('dist/gpu/katago.js?v='+KB,self.location.href).href,locateFile:f=>new URL((f==='katago.wasm'?'dist/gpu/':'dist/')+f+'?v='+KB,self.location.href).href,print:m=>console.log('[kata]',m),printErr:m=>console.error('[kata]',m)});
      M.kgGpuEval=self.kgGpuEval; M.kgGpuEvalCalls=self.kgGpuEvalCalls; const mpath=d.modelIsText?'/model.txt.gz':'/model.bin.gz';
      M.__kgGpuSAB=gpuSAB; M.kgGpuCtrl=8; M.__kgGpuWorker=gpuWorker; self.__kgGpuSAB=gpuSAB; self.__kgGpuWorker=gpuWorker;try{postMessage({type:'progress',pct:95,text:'mainSAB='+(M.__kgGpuSAB?1:0)+' ctor='+(typeof createKataGo)});}catch(e){}
      if(!M.FS){postMessage({type:'error',error:'M.FS missing'});return;}M.FS.writeFile(mpath,mb);M.FS.writeFile('/gtp.cfg',cfg);let __mlen=-1;try{__mlen=M.FS.readFile(mpath).length;}catch(e){}if(__mlen!==mb.length){postMessage({type:'error',error:'modelLen mismatch '+__mlen+' vs '+mb.length});return;}
      postMessage({type:'progress',pct:94,text:'加载搜索基线模型…'});
      const ruleId = d.rule || 'freestyle';
      gRule=ruleId; gModelPath=mpath;
      const rc=M.ccall('kg_init','number',['string','string','number','number','string'],[mpath,'/gtp.cfg',board,effectiveThreads(d.threads),ruleId]);
      if(rc!==0){postMessage({type:'error',error:M.ccall('kg_last_error','string',[],[])});return;}
      let basicRule=-1; try{basicRule=M.ccall('kg_get_basic_rule','number',[],[]);}catch(e){}
      try{M.ccall('kg_set_handicap','number',['number'],[Number(d.handicap)||0]);}catch(e){}
      try{M.ccall('kg_set_ponder_time','number',['number'],[Number(d.ponderTime)||5]);}catch(e){}
      try{M.ccall('kg_set_candidate_range','number',['number'],[(d.candRange===undefined?5:Number(d.candRange))]);}catch(e){}
      try{M.ccall('kg_set_max_nodes','number',['number'],[Number(d.maxNodes)||0]);}catch(e){}
      try{M.ccall('kg_set_max_depth','number',['number'],[Number(d.maxDepth)||0]);}catch(e){}
      if(GPUReady && gpuWorker) gpuWorker.postMessage({type:'wasm', buffer:M.HEAPF32.buffer});
      self.Module=M; self.Module.kgGpuEval=self.kgGpuEval; M.kgGpuEval=self.kgGpuEval;
    try{postMessage({type:'debug',text:'modFn='+(typeof self.Module.kgGpuEval)+' mFn='+(typeof M.kgGpuEval)+' basicRule='+basicRule});}catch(e){}
      setInterval(()=>{try{postMessage({type:'progress',pct:95,text:'ack='+(M.__kgSabAck||0)});}catch(e){}},500);ready=true;postMessage({type:'ready',backend:GPUReady?(d.nnWorker==='onnx'?'ONNX':(d.nnWorker==='gpu-b10'?'WEBGPU-B10':'WEBGPU')):'EIGEN', rule:ruleId, basicRule, slots:SLOTS, effectiveThreads:effectiveThreads(d.threads), profile:self.__gpuProfile||null});return;
    }
    if(d.type==='retune'){
      if(!ready||!M){postMessage({type:'retune-done',ok:false,error:'not ready',threads:d.threads});return;}
      try{
        const nt=effectiveThreads(d.threads);
        try{M.ccall('kg_free','number',[],[]);}catch(_){}
        const rc=M.ccall('kg_init','number',['string','string','number','number','string'],[gModelPath,'/gtp.cfg',board,nt,gRule]);
        if(rc!==0){postMessage({type:'retune-done',ok:false,error:M.ccall('kg_last_error','string',[],[]),threads:nt});return;}
        let basicRule=-1; try{basicRule=M.ccall('kg_get_basic_rule','number',[],[]);}catch(e){}
        try{M.ccall('kg_set_handicap','number',['number'],[Number(d.handicap)||0]);}catch(e){}
        try{M.ccall('kg_set_ponder_time','number',['number'],[Number(d.ponderTime)||5]);}catch(e){}
        try{M.ccall('kg_set_candidate_range','number',['number'],[(d.candRange===undefined?5:Number(d.candRange))]);}catch(e){}
        try{M.ccall('kg_set_max_nodes','number',['number'],[Number(d.maxNodes)||0]);}catch(e){}
        try{M.ccall('kg_set_max_depth','number',['number'],[Number(d.maxDepth)||0]);}catch(e){}
        postMessage({type:'retune-done',ok:true,threads:nt,effectiveThreads:nt,basicRule});
      }catch(err){postMessage({type:'retune-done',ok:false,error:String(err&&err.message||err),threads:d.threads});}
      return;
    }
    if(d.type==='options'){
      if(M){
        try{if(d.handicap!==undefined)M.ccall('kg_set_handicap','number',['number'],[Number(d.handicap)||0]);}catch(e){}
        try{if(d.ponderTime!==undefined)M.ccall('kg_set_ponder_time','number',['number'],[Number(d.ponderTime)||5]);}catch(e){}
        try{if(d.candRange!==undefined)M.ccall('kg_set_candidate_range','number',['number'],[Number(d.candRange)]);}catch(e){}
        try{if(d.maxNodes!==undefined)M.ccall('kg_set_max_nodes','number',['number'],[Number(d.maxNodes)||0]);}catch(e){}
        try{if(d.maxDepth!==undefined)M.ccall('kg_set_max_depth','number',['number'],[Number(d.maxDepth)||0]);}catch(e){}
      }
      postMessage({type:'options-ok'});return;
    }
    if(d.type==='ponder'){
      if(!ready||!M){postMessage({type:'ponder-ok',ok:false});return;}
      try{M.ccall('kg_ponder','number',[],[]);postMessage({type:'ponder-ok',ok:true});}catch(e){postMessage({type:'ponder-ok',ok:false,error:String(e)});}
      return;
    }
    if(d.type==='stopponder'){
      if(M){try{M.ccall('kg_stop_search','number',[],[]);}catch(e){}}
      return;
    }
    if(d.type==='reset'){ if(ready&&M){ try{M.ccall('kg_reset','number',[],[]);postMessage({type:'reset-ok'});}catch(e){postMessage({type:'reset-err',error:String(e)});} } return; }
    if(d.type==='analyze'){
      if(!ready){postMessage({type:'result',req:d.req,error:'not ready'});return;}
      const t0=performance.now();
      const count=Math.max(1,Math.min(16,Number(d.count)||8));
      const inf=!!d.infinite || Number(d.seconds)<=0;
      if(!inf && d.stream){
        if(STOP_CTRL && Atomics.load(STOP_CTRL,0)===1){ postMessage({type:'result',req:d.req,kind:d.mode==='choice'?'choice':'analyze',elapsed:0,partial:false,stopped:true}); return; }
        const total=Math.max(0.2,Number(d.seconds)||3);
        const firstChunk=Math.min(total,0.5);
        let raw=M.ccall('kg_analyze','string',['string','number','number','number'],[d.moves||'',d.color||1,firstChunk,count]);
        let result; try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
        const deco=(r,partial)=>{r.req=d.req;r.kind=d.mode==='choice'?'choice':'analyze';r.elapsed=Math.round(performance.now()-t0);r.partial=partial;r.infinite=false;if(r.error)r.error=String(r.error).slice(0,200);return r;};
        if(!result.error){
          result=deco(result,true);
          postMessage({type:'result',...result});
          let spent=firstChunk;
          while(spent<total-0.05){
            if(STOP_CTRL && Atomics.load(STOP_CTRL,0)===1){ result.stopped=true; break; }
            const chunk=Math.min(0.75,total-spent);
            raw=M.ccall('kg_analyze_continue','string',['number','number'],[chunk,count]);
            try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
            spent+=chunk;
            if(result.error){ result=deco(result,false); postMessage({type:'result',...result}); return; }
            result=deco(result,true);
            postMessage({type:'result',...result});
          }
        }
        result=deco(result,false);
        postMessage({type:'result',...result});
        return;
      }
      if(inf && !STOP_CTRL){
        const raw=M.ccall('kg_analyze','string',['string','number','number','number'],[d.moves||'',d.color||1,30,count]);
        let result;try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
        result.req=d.req;result.kind=d.mode==='choice'?'choice':'analyze';result.elapsed=Math.round(performance.now()-t0);result.infinite=true;
        if(result.error)result.error=String(result.error).slice(0,200);
        postMessage({type:'result',...result});return;
      }
      if(inf && STOP_CTRL){
        Atomics.store(STOP_CTRL,0,0);
        let raw=M.ccall('kg_analyze','string',['string','number','number','number'],[d.moves||'',d.color||1,1.0,count]);
        let result;try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
        if(!result.error){
          for(let chunk=0;chunk<3600;chunk++){
            result.req=d.req;result.kind=d.mode==='choice'?'choice':'analyze';result.elapsed=Math.round(performance.now()-t0);result.partial=true;result.infinite=true;
            postMessage({type:'result',...result});
            if(Atomics.load(STOP_CTRL,0)===1)break;
            raw=M.ccall('kg_analyze_continue','string',['number','number'],[1.0,count]);
            try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
            if(result.error)break;
          }
        }
        result.req=d.req;result.kind=d.mode==='choice'?'choice':'analyze';result.elapsed=Math.round(performance.now()-t0);result.partial=false;result.infinite=true;result.stopped=!!STOP_CTRL&&Atomics.load(STOP_CTRL,0)===1;
        if(result.error)result.error=String(result.error).slice(0,200);
        postMessage({type:'result',...result});return;
      }
      const raw=M.ccall('kg_analyze','string',['string','number','number','number'],[d.moves||'',d.color||1,Number(d.seconds)||3,count]);
      let result;try{result=JSON.parse(raw);}catch(e){result={error:'bad result '+raw};}
      result.req=d.req;result.kind=d.mode==='choice'?'choice':'analyze';result.elapsed=Math.round(performance.now()-t0);
      if(result.error)result.error=String(result.error).slice(0,200);
      postMessage({type:'result',...result});
      return;
    }
    if(d.type==='genmove'||d.type==='hint'){
      if(!ready){postMessage({type:'result',req:d.req,error:'not ready'});return;}
      const t0=performance.now();
      const apply=d.type==='genmove'?1:0;
      RTREQ=d.req; RTKIND=d.type==='hint'?'hint':'move'; RTSTART=t0;
      const raw=M.ccall('kg_genmove_async','string',['string','number','number','number'],[d.moves||'',d.color||2,Number(d.seconds)||3,apply]);
      let startRes; try{startRes=JSON.parse(raw);}catch(e){startRes={error:'bad result '+raw};}
      if(startRes.error || startRes.running===false){ startRes.running=false; startRes.req=RTREQ; startRes.kind=RTKIND; startRes.elapsed=Math.round(performance.now()-t0); postMessage({type:'result',...startRes}); return; }
      const poll=()=>{
        if(!M){ stopRTPoll(); return; }
        let sr; try{sr=JSON.parse(M.ccall('kg_genmove_status','string',[],[]));}catch(e){ stopRTPoll(); postMessage({type:'result',req:RTREQ,kind:RTKIND,elapsed:Math.round(performance.now()-RTSTART),error:'status failed'}); return; }
        if(sr.running){
          if(sr.candidates && sr.candidates.length) postMessage({type:'realtime',req:RTREQ,visits:sr.visits||0,win:sr.win,winLoss:sr.winLoss,candidates:sr.candidates});
          return;
        }
        stopRTPoll();
        sr.req=RTREQ; sr.kind=RTKIND; sr.elapsed=Math.round(performance.now()-RTSTART);
        if(sr.error) sr.error=String(sr.error).slice(0,200);
        // 五子棋网页不支持虚手：占优/必败局面搜索可能返回 pass，若棋盘未满则改用分析候选中的最强非虚手着法，避免回合死锁。
        try {
          const mvRaw=String(sr.move||'');
          const movesArr=String(d.moves||'').split(',').filter(Boolean);
          const full=movesArr.length>=board*board;
          if(!sr.error && /^pass$/i.test(mvRaw) && !full){
            const anRaw=M.ccall('kg_analyze','string',['string','number','number','number'],[d.moves||'',d.color||2,Math.min(1.5,Math.max(0.4,Number(d.seconds)||0.8)),16]);
            const an=JSON.parse(anRaw);
            const pick=(an&&an.candidates||[]).find(c=>c&&c.move&&!/^pass$/i.test(String(c.move)));
            if(pick){
              sr.move=pick.move;
              sr.fallbackFromPass=true;
              if(Number.isFinite(Number(pick.visits))) sr.visits=Number(pick.visits);
              if(an&&Number.isFinite(Number(an.win))) sr.win=Number(an.win);
              sr.elapsed=Math.round(performance.now()-RTSTART);
              try{postMessage({type:'realtime',req:RTREQ,visits:sr.visits||0,win:sr.win,winLoss:Number(an&&an.winLoss)||0,candidates:an.candidates||[]});}catch(_){}
            }
          }
        } catch(_) {}
        postMessage({type:'result',...sr});
      };
      RTPOLL=setInterval(poll, 110);
      poll();
      return;
    }
  }catch(err){postMessage({type:'error',error:String(err&&err.stack||err)});}
};
