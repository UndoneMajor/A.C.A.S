// SPDX-License-Identifier: GPL-3.0-or-later
// A.C.A.S model picker. This isolated content script runs only on the settings app.
// It hands a normal local ONNX File to the existing upload control.
(()=>{
    'use strict';
    const filename='Alien-Maia3.onnx';
    const panel=document.querySelector('#maia3-models');
    const input=panel?.querySelector('input[type="file"][accept*=".onnx"]');
    const row=panel?.querySelector('.book-upload-row');
    const status=panel?.querySelector('[data-network-status]');
    if(!input||!row||!status||document.getElementById('alien-maia-install'))return;
    const wrapper=document.createElement('div');
    wrapper.style.cssText='display:grid;gap:7px;margin:10px 0 4px;width:100%';
    const button=document.createElement('button');
    button.id='alien-maia-install';button.type='button';
    button.textContent='Use Alien Maia 3';
    button.style.cssText='font:600 14px/1.4 system-ui,sans-serif;color:#1d1832;background:#ccf599;border:0;border-radius:8px;padding:10px 14px;cursor:pointer;width:100%';
    const detail=document.createElement('div');
    detail.setAttribute('role','status');
    detail.style.cssText='font:13px/1.4 system-ui,sans-serif;opacity:.87;overflow-wrap:anywhere;';
    const hint='Witty Alien–inspired • Replaces the network selected for this profile.';
    const active=()=>status.textContent.trim()===filename;
    let busy=false;
    const sync=()=>{
        if(busy)return;
        button.disabled=active()||input.disabled;
        button.style.opacity=button.disabled?'.7':'1';
        button.textContent=active()?'Alien Maia 3 selected ✓':'Use Alien Maia 3';
        detail.textContent=active()?'Ready • 128 opening positions • Original Maia 3 value head':hint;
    };
    wrapper.append(button,detail);
    row.after(wrapper);
    const watcher=new MutationObserver(sync);
    watcher.observe(status,{childList:true,subtree:true,characterData:true});
    watcher.observe(input,{attributes:true,attributeFilter:['disabled']});
    sync();
    button.addEventListener('click',async event=>{
        if(!event.isTrusted||busy||input.disabled||active())return;
        busy=true;button.disabled=true;button.textContent='Loading bundled weights…';
        detail.textContent='Keep this profile selected while A.C.A.S saves the file.';
        let message='';
        try{
            const res=await fetch(chrome.runtime.getURL(filename));
            if(!res.ok)throw Error('Missing bundled network.');
            const blob=await res.blob();
            if(blob.size!==__MODEL_SIZE__)throw Error('Incomplete model file.');
            if(input.disabled||!panel.isConnected||panel.classList.contains('hidden'))throw Error('Select Maia 3 and reopen Weights.');
            const transfer=new DataTransfer();
            transfer.items.add(new File([blob],filename,{type:'application/octet-stream'}));
            input.files=transfer.files;
            input.dispatchEvent(new Event('change',{bubbles:true}));
            const start=Date.now();
            while(!active()&&Date.now()-start<30000)await new Promise(resolve=>setTimeout(resolve,150));
            if(!active())throw Error('A.C.A.S did not confirm the selection.');
        }catch(error){
            message=error.message+' You can also use Upload ONNX and select '+filename+' from the extension folder.';
        }finally{
            busy=false;sync();
            if(message)detail.textContent=message;
        }
    });
})();
