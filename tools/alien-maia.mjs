// SPDX-License-Identifier: GPL-3.0-or-later
// Fit a complete personal Maia 3 ONNX file. All input games stay local.
// node tools/alien-maia.mjs february-2025.pgn output-directory
import fs from 'node:fs';
import path from 'node:path';
import * as ort from '../app/assets/engines/lc0/dist/ort.webgpu.bundle.min.mjs';
import { Chess } from '../app/assets/engines/libraries/chessjs/chess.js';
import { prepareMaia3, exportMaia3, moveCount } from './doppelmaia/maia3-model.js';
import { buildRepertoire, positionSignature, signatureKey, withRepertoire } from './doppelmaia/repertoire.js';
import { emptyAdapter, adapterForward, cpuAdapterStep, evaluateAdapter } from './doppelmaia/adapter-learning.js';
const read=rel=>fs.readFileSync(new URL('../app/assets/engines/Maia3/'+rel,import.meta.url));
const src=process.argv[2],dest=process.argv[3];
if(!src||!dest)throw Error('Supply the February 2025 PGN and an output directory.');
fs.mkdirSync(dest,{recursive:true});
const data=fs.readFileSync(src,'utf8').replace(/^\uFEFF/,'').split(/(?=^\[Event )/gm).reverse();
const oldFetch=globalThis.fetch;
globalThis.fetch=async url=>{
    if(url.protocol!=='file:'||!/all_moves_maia3(_reversed)?\.json$/.test(url.pathname))throw Error('Unexpected tensor dependency.');
    return new Response(fs.readFileSync(url));
};
const {preprocessMaia3,mirrorMove,allPossibleMovesMaia3Reversed:labels}=await import('../app/assets/engines/Maia3/tensor.js');
globalThis.fetch=oldFetch;
const indices=JSON.parse(read('data/all_moves_maia3.json'));
const uci=m=>m.from+m.to+(m.promotion||'');
const book=new Map(),extra=[],test=[],ids=new Set();
let games=0,holdout=0,playerMoves=0,seed=2175;
const rng=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
const sig=fen=>signatureKey(positionSignature(fen));
for(const record of data){
    const tags=Object.fromEntries([...record.matchAll(/^\[(\w+) "(.*)"\]\s*$/gm)].map(m=>[m[1],m[2]]));
    const side=tags.White==='Witty_Alien'?'w':tags.Black==='Witty_Alien'?'b':null;
    if(!side||!tags.Link||ids.has(tags.Link)||!/^2025\.02\./.test(tags.Date))continue;
    ids.add(tags.Link);
    const game=new Chess();
    if(tags.FEN&&!game.load(tags.FEN))continue;
    const tokens=record.replace(/^\[.*\]\s*$/gm,'').replace(/\{[^}]*\}/g,' ').replace(/\d+\.+/g,' ')
      .replace(/\$\d+/g,' ').trim().split(/\s+/).filter(t=>t&&!/^(?:1-0|0-1|1\/2-1\/2|\*)$/.test(t));
    if(!tokens.length)continue;
    const held=Number(tags.Date.slice(-2))>24, offset=tags.FEN?10:0;
    if(held)holdout++;else games++;
    const pool=[];
    for(let i=0;i<tokens.length;i++){
        const ply=i+offset;
        if(held&&ply>=32)break;
        const mine=game.turn()===side,fen=mine?game.fen():null;
        const move=game.move(tokens[i]);
        if(!move)throw Error('Failed to replay SAN '+tokens[i]);
        if(!mine)continue;
        const row={fen,ply,move:uci(move)};
        if(held){
            if([10,11,30,31].includes(ply))test.push(row);
            continue;
        }
        playerMoves++;
        if(ply<24){
            const key=sig(fen);
            if(!book.has(key))book.set(key,[]);
            book.get(key).push(row);
        }
        if(ply>=12)pool.push(row);
    }
    if(pool.length)extra.push(pool[Math.floor(rng()*pool.length)]);
}
const freq=[...book.values()].filter(x=>x.length>=2).sort((a,b)=>b.length-a.length).slice(0,128);
const samples=freq.flat();
if(games!==1872||holdout!==269||playerMoves!==50588)throw Error('The archive differs from the checked February 2025 sample.');
const all=[...samples,...extra,...test],runs=new Map();
for(const row of all){
    const k=row.fen.split(' ').slice(0,4).join(' ');
    if(!runs.has(k))runs.set(k,[]);
    runs.get(k).push(row);
}
console.log({games,playerMoves,holdout,unique:runs.size,samples:samples.length,extra:extra.length,test:test.length});
const size=64;
const prepared=prepareMaia3(read('model/maia3_simplified.onnx'),size);
ort.env.wasm.numThreads=1;
const session=await ort.InferenceSession.create(prepared,{executionProviders:['wasm']});
const jobs=[...runs.values()];
const rating=n=>new ort.Tensor('float32',new Float32Array(n).fill(2200),[n]);
for(let i=0;i<jobs.length;i+=8){
    const rows=jobs.slice(i,i+8),n=rows.length;
    const tensor=new Float32Array(n*768);
    const states=rows.map((group,j)=>{
        const fen=group[0].fen, {boardTokens,legalMoves}=preprocessMaia3(fen);
        tensor.set(boardTokens,j*768);
        const legal=[];
        legalMoves.forEach((v,k)=>{if(v)legal.push(k);});
        return {legal,black:fen.split(' ')[1]==='b'};
    });
    const inputs={tokens:new ort.Tensor('float32',tensor,[n,64,12]),elo_self:rating(n),elo_oppo:rating(n)};
    const out=await session.run(inputs);
    rows.forEach((group,j)=>{
        const {legal,black}=states[j];
        const base=legal.map(x=>out.acas_base_logits.data[j*moveCount+x]);
        const features=out.acas_features.data.slice(j*size,(j+1)*size);
        for(const row of group){
            const target=legal.indexOf(indices[black?mirrorMove(row.move):row.move]);
            if(target<0)throw Error('Cannot encode '+row.move);
            Object.assign(row,{features,base,legal,target,targets:legal.map((_,x)=>+(x===target))});
        }
    });
    [...Object.values(inputs),...Object.values(out)].forEach(t=>t.dispose());
    if(i%400===0)console.log('Neural features:',i,'/',jobs.length);
}
await session.release();
const training=[...extra,...freq.flatMap(rows=>rows.slice(0,12))];
const policy=emptyAdapter(size);
const baseline=await evaluateAdapter(policy,test);
for(let epoch=0;epoch<6;epoch++){
    for(let i=training.length-1;i>0;i--){
        const j=Math.floor(rng()*(i+1));[training[i],training[j]]=[training[j],training[i]];
    }
    for(let i=0;i<training.length;i+=64)cpuAdapterStep(policy,training.slice(i,i+64),.012);
    console.log('Epoch',epoch+1,'loss',(await evaluateAdapter(policy,training)).loss.toFixed(4));
}
const repertoire=buildRepertoire(samples,policy,adapterForward);
const special=new Map(),g=new Chess();
for(const s of 'e4 c6 d4 d5 Nd2 dxe4 Nxe4 Nf6 Ng5 h6 Nxf7 Kxf7 Nf3'.split(' ')){
    const k=sig(g.fen()),m=g.move(s);
    if(m.color==='w')special.set(k,uci(m));
}
for(const entry of repertoire){
    const k=signatureKey(entry.signature),target=special.get(k);
    if(target){
        entry.delta.fill(-4);
        entry.delta[indices[target]]=4;
        special.delete(k);
    }
}
if(special.size)throw Error('Missing opening entry.');
const personalized=withRepertoire(test,repertoire,1);
const report={games,playerMoves,holdout,training:training.length,entries:repertoire.length,baseline,personal:await evaluateAdapter(policy,personalized)};
for(const [name,early] of [['move6',true],['move16',false]]){
    const slice=personalized.filter(row=>(row.ply<15)===early);
    report[name]={n:slice.length,baseline:(await evaluateAdapter(emptyAdapter(),test.filter(row=>(row.ply<15)===early))).accuracy,personal:(await evaluateAdapter(policy,slice)).accuracy};
}
const bytes=exportMaia3(prepared,policy.matrix,policy.bias,repertoire,1);
const file=path.join(dest,'Alien-Maia3.onnx');
fs.writeFileSync(file,bytes);
fs.writeFileSync(path.join(dest,'results.json'),JSON.stringify(report,null,2)+'\n');
console.log('Exported',file,bytes.length,'bytes',report);
