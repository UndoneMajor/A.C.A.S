// SPDX-License-Identifier: GPL-3.0-or-later
// Build the A.C.A.S model picker with an embedded, directly importable network.
import fs from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { deflateSync, crc32, gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { prepareMaia3,exportMaia3,moveCount } from './doppelmaia/maia3-model.js';
const [target,src]=process.argv.slice(2);
if(!target)throw Error('Supply a fresh destination directory.');
const out=resolve(target);
if(fs.existsSync(out))throw Error('Output folder already exists.');
function reconstruct(){
    const raw=gunzipSync(fs.readFileSync(new URL('alien-weights.gz',import.meta.url)));
    const floats=new Float32Array(raw.buffer,raw.byteOffset,raw.byteLength/4);
    let at=0;
    const take=n=>floats.subarray(at,at+=n);
    const matrix=take(64*moveCount),bias=take(moveCount);
    const entries=Array.from({length:128},()=>({signature:take(16)}));
    for(const entry of entries)entry.delta=take(moveCount);
    if(at!==floats.length)throw Error('Unexpected adapter size.');
    const prepared=prepareMaia3(fs.readFileSync(new URL('../app/assets/engines/Maia3/model/maia3_simplified.onnx',import.meta.url)));
    const result=exportMaia3(prepared,matrix,bias,entries,1);
    const digest=createHash('sha256').update(result).digest('hex');
    if(digest!=='9a0fcaf93152c50564822d9a8b1b43d33ff1517644e2f68d878505d94d8598ab')
        throw Error('The rebuilt model differs from the verified release.');
    return result;
}
const model=src?fs.readFileSync(src):reconstruct();
if(model.length>128*1024*1024||model.length<40000000)throw Error('Invalid model size');
const write=(file,content)=>{
    const name=join(out,file);
    fs.mkdirSync(dirname(name),{recursive:true});
    fs.writeFileSync(name,content);
};
const int=n=>{const b=Buffer.alloc(4);b.writeUInt32BE(n);return b;};
function icon(size){
    const pixels=Buffer.alloc((size*4+1)*size);
    for(let y=0;y<size;y++)for(let x=0;x<size;x++){
        let hit=0,alpha=0;
        for(let i=0;i<4;i++)for(let j=0;j<4;j++){
            const X=Math.abs((x+(i+.5)/4)/size*2-1),Y=(y+(j+.5)/4)/size*2-1;
            if(Math.hypot(Math.max(0,X-.53),Math.max(0,Math.abs(Y)-.53))>.46)continue;
            alpha++;
            const eye=((X-.33)/.21)**2+((Y+.6*(X-.33))/.115)**2<1;
            if(((X/(.79-.33*Math.max(0,Y+.08)))**2+((Y+.02)/.8)**2<1)&&!eye)hit++;
        }
        const o=y*(size*4+1)+1+x*4;
        const mix=hit/Math.max(alpha,1);
        [29+173*mix,27+219*mix,49+101*mix,255*alpha/16].forEach((v,i)=>pixels[o+i]=Math.round(v));
    }
    function chunk(name,b){
        const bytes=Buffer.concat([Buffer.from(name),b]);
        return Buffer.concat([int(b.length),bytes,int(crc32(bytes))]);
    }
    return Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),
        chunk('IHDR',Buffer.concat([int(size),int(size),Buffer.from([8,6,0,0,0])])),
        chunk('IDAT',deflateSync(pixels)),chunk('IEND',Buffer.alloc(0))]);
}
const icons={};
for(const n of [16,32,48,128]){
    icons[n]='icons/alien-'+n+'.png';write(icons[n],icon(n));
}
const filename='Alien-Maia3.onnx';
const dir=new URL('./',import.meta.url);
write('manifest.json',JSON.stringify({
    manifest_version:3,name:'Alien Maia 3 for A.C.A.S',version:'1.0.0',
    description:'Add a Witty Alien-inspired ONNX network to the A.C.A.S Maia 3 Weights selector.',
    action:{default_title:'Open A.C.A.S Maia 3 Weights',default_icon:icons},icons,
    background:{service_worker:'open.js'},
    content_scripts:[{matches:['https://acaschess.com/app/*'],js:['picker.js'],run_at:'document_idle'}],
    web_accessible_resources:[{resources:[filename],matches:['https://acaschess.com/*']}]
},null,2)+'\n');
write('open.js',"chrome.action.onClicked.addListener(() => chrome.tabs.create({url:'https://acaschess.com/app/?shl=maia3Model'}));\n");
write('picker.js',fs.readFileSync(new URL('alien-loader.js',dir),'utf8').replace('__MODEL_SIZE__',String(model.length)));
write(filename,model);
write('README.md',fs.readFileSync(new URL('ALIEN-MODEL.md',dir)));
write('LICENSE',fs.readFileSync(new URL('../LICENSE',dir)));
write('licenses/AGPL-3.0.txt',fs.readFileSync(new URL('doppelmaia/experiments/finetune_LICENSE.txt',dir)));
console.log('Wrote',out);
