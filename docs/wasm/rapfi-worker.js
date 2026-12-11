/* Rapfi (GPL-3.0) browser worker — single-threaded SIMD128 build.
   Stateless per request: replay the whole board, then BEGIN. */
importScripts('rapfi/rapfi-mini.js');

let engine = null;
let outLines = [];
let engErr = '';
const N = 15;
const RULE_ID = {freestyle: 0, standard: 1, renju: 2};
const COL = 'ABCDEFGHJKLMNOPQRST';

function coord(x, y) { return COL[x] + (N - y); }
function decode(t) {
  t = (t || '').trim().toUpperCase();
  if (!t || t.length < 2) return null;
  const x = COL.indexOf(t[0]);
  const y = N - parseInt(t.slice(1), 10);
  return x >= 0 && y >= 0 && y < N ? {x, y} : null;
}
function num(v) {
  if (!v) return 0;
  const m = String(v).match(/([0-9.]+)\s*([KMB]?)/i);
  if (!m) return 0;
  let n = parseFloat(m[1]);
  const u = (m[2] || '').toUpperCase();
  if (u === 'K') n *= 1e3; else if (u === 'M') n *= 1e6; else if (u === 'B') n *= 1e9;
  return Math.round(n);
}

async function boot() {
  try {
    engine = await Rapfi({
      locateFile: f => 'rapfi/' + f,
      onReceiveStdout: l => { if (l) outLines.push(String(l)); },
      onReceiveStderr: l => { if (l) engErr += String(l) + '\n'; },
    });
    postMessage({type: 'ready', backend: 'RAPFI'});
  } catch (e) {
    postMessage({type: 'error', error: 'Rapfi 启动失败：' + (e && e.message || e)});
  }
}

function send(cmd) { outLines.push('#cmd ' + cmd); engine.sendCommand(cmd); }

onmessage = async e => {
  const d = e.data || {};
  if (d.type === 'init') { if (!engine) await boot(); else postMessage({type:'ready', backend:'RAPFI'}); return; }
  if (d.type !== 'genmove' && d.type !== 'hint') return;
  if (!engine) { postMessage({type:'error', error:'Rapfi 尚未就绪'}); return; }

  const kind = d.type;
  const req = d.req;
  const color = Number(d.color) || 1;
  const ms = Math.max(200, Math.round((Number(d.seconds) || 2) * 1000));
  const moves = (d.moves || '').split(',').map(decode).filter(Boolean);
  outLines = []; engErr = '';
  const t0 = performance.now();

  try {
    send('START ' + N);
    send('INFO rule ' + (RULE_ID[d.rule] ?? 0));
    send('INFO thread_num 1');
    send('INFO timeout_turn ' + ms);
    send('INFO timeout_match 0');
    if (!moves.length) {
      send('BEGIN');
    } else {
      // BOARD sets the whole position and searches once. Colors are relative
      // to the side the engine plays: 1 = self, 2 = opponent.
      const selfBlack = moves.length % 2 === 0;
      const rows = moves.map((m, i) => {
        const isBlack = i % 2 === 0;
        const c = (isBlack === selfBlack) ? 1 : 2;
        return m.x + ',' + m.y + ',' + c;
      });
      send('BOARD\n' + rows.join('\n') + '\nDONE');
    }
    const elapsed = performance.now() - t0;

    let move = '';
    let evalVal = 0, depth = 0, nodes = 0, speed = 0, pv = [];
    for (const raw of outLines) {
      const line = raw.trim();
      const mm = line.match(/^([0-9]{1,2}),([0-9]{1,2})$/);
      if (mm) {
        const x = +mm[1], y = +mm[2];
        if (x >= 0 && x < N && y >= 0 && y < N) move = coord(x, y);
        continue;
      }
      if (!line.startsWith('MESSAGE')) continue;
      const dm = line.match(/Depth\s+(\d+)(?:-(\d+))?/i);
      if (dm) depth = Math.max(depth, +dm[2] || +dm[1]);
      const em = line.match(/Eval\s+(-?\d+)/i);
      if (em) evalVal = +em[1];
      const nm = line.match(/Node\s+([0-9.]+\s*[KMB]?)/i);
      if (nm) nodes = num(nm[1]);
      const sm = line.match(/Speed\s+([0-9.]+\s*[KMB]?)/i);
      if (sm) speed = num(sm[1]);
      if (line.includes('|')) {
        const seg = line.split('|');
        if (seg.length >= 4) pv = seg.slice(3).join('|').trim().split(/\s+/).filter(t => /^[A-Z]\d{1,2}$/i.test(t)).slice(0, 14);
      }
    }
    if (!move) throw new Error(engErr || 'Rapfi 未返回着法');
    const p = 1 / (1 + Math.exp(-evalVal / 250));
    const white = color === 1 ? 1 - p : p;
    postMessage({
      type: 'result', kind, req, move,
      win: Math.max(0.001, Math.min(0.999, white)),
      visits: nodes, nps: speed, depth, pv,
      elapsed: Math.round(elapsed),
      eval: evalVal, n: moves.length, self: color,
    });
  } catch (err) {
    postMessage({type:'result', kind, req, error: (err && err.message) || String(err), elapsed: Math.round(performance.now() - t0)});
  }
};
