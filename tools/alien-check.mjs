// SPDX-License-Identifier: GPL-3.0-or-later
// Smoke-test the full exported ONNX file using A.C.A.S's personal model runtime.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import * as ort from '../app/assets/engines/lc0/dist/ort.webgpu.bundle.min.mjs';
import { Chess } from '../app/assets/engines/libraries/chessjs/chess.js';

const bytes=fs.readFileSync(process.argv[2]);
assert(bytes.length<128*1024*1024);
const oldFetch=globalThis.fetch;
globalThis.fetch=async url=>{
    if(url.protocol!=='file:'||!/all_moves_maia3(_reversed)?\.json$/.test(url.pathname))throw Error('Unexpected tensor dependency.');
    return new Response(fs.readFileSync(url));
};
const {preprocessMaia3,mirrorMove,allPossibleMovesMaia3Reversed:labels}=await import('../app/assets/engines/Maia3/tensor.js');
globalThis.fetch=oldFetch;
ort.env.wasm.numThreads=1;
const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
assert.deepEqual(session.inputNames,['tokens','elo_self','elo_oppo']);
assert.equal(session.inputMetadata[0].shape[2],12);
const rows=[];
function probe(line='',expect){
    const g=new Chess();
    for(const san of line.split(' ').filter(Boolean))assert(g.move(san),san);
    rows.push({g,expect});
}
const main='e4 c6 d4 d5 Nd2 dxe4 Nxe4 Nf6 Ng5 h6 Nxf7 Kxf7 Nf3'.split(' ');
for(let n=0;n<main.length;n+=2)probe(main.slice(0,n).join(' '),main[n]);
probe('e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Ng5 h6','Nxf7');
probe('e4 c6 d4 d5 Nd2 dxe4 Nxe4 Nf6 Ng5 Bf5');
probe('e4 d5');
probe('e4 e5 Nf3 Nc6 Bc4');
probe('d4');
probe('e4');
probe('e4 c6 d4 d5 Nd2 dxe4 Nxe4 Nf6 Ng5 h6 Nxf7 Kxf7 Nf3 e6');
const cases=rows.map(({g,expect})=>({g,expect,...preprocessMaia3(g.fen())}));
const mismatches=[];
for(const elo of [1200,1500,1800,2200,2500]){
    const n=cases.length;
    const rating=()=>new ort.Tensor('float32',new Float32Array(n).fill(elo),[n]);
    const tokens=Float32Array.from(cases.flatMap(row=>[...row.boardTokens]));
    const feed={tokens:new ort.Tensor('float32',tokens,[n,64,12]),elo_self:rating(),elo_oppo:rating()};
    const out=await session.run(feed);
    assert.deepEqual(out.logits_move.dims,[n,4352]);
    assert.deepEqual(out.logits_value.dims,[n,3]);
    assert(out.logits_value.data.every(Number.isFinite));
    const picks=cases.map(({g,expect,legalMoves},j)=>{
        const scores=out.logits_move.data.slice(j*4352,(j+1)*4352);
        assert(scores.every(Number.isFinite));
        const legal=[];
        legalMoves.forEach((v,k)=>{if(v)legal.push(k);});
        legal.sort((a,b)=>scores[b]-scores[a]);
        const raw=labels[legal[0]],uci=g.turn()==='w'?raw:mirrorMove(raw);
        const move=g.moves({verbose:true}).find(m=>m.from+m.to+(m.promotion||'')===uci);
        assert(move);
        if(expect&&move.san!==expect)mismatches.push({elo,fen:g.fen(),actual:move.san,expect});
        return move.san;
    });
    console.log(elo,picks.join(' '));
    [...Object.values(feed),...Object.values(out)].forEach(t=>t.dispose());
}
await session.release();
assert.deepEqual(mismatches,[]);
console.log('Pass:',cases.length*5,'predictions, including both knight routes.');
