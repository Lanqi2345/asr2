// Local waveform display. Seeking, switching marks and replay never rerun Python.
export default function ({ parentElement, data }) {
  const { uid } = data;
  // Streamlit may call the renderer again on the same host before unmount.
  for (const old of parentElement.querySelectorAll('.deck')) {
    if(old.uid===uid && old.dispose){
      old.latest=data;
      old.update?.(data);
      return old.dispose;
    }
    old.dispose?.();
    old.remove();
  }
  const root = document.createElement('div');
  root.uid=uid;
  root.latest=data;
  root.className = 'deck';
  parentElement.appendChild(root);
  const controller=new AbortController();
  let cleanup;
  root.dispose=()=>{
    if(controller.signal.aborted)return;
    controller.abort();
    cleanup?.();
    root.remove();
  };
  async function load(){
    root.innerHTML='<div class="preparing" role="status">正在加载音频和波形…</div>';
    try{
      const response=await fetch(data.url,{signal:controller.signal,mode:'same-origin'});
      if(!response.ok)throw new Error('Audio unavailable');
      const bytes=await response.arrayBuffer();
      if(controller.signal.aborted)return;
      if(bytes.byteLength<=44 || new DataView(bytes).getUint32(0)!==0x52494646)
        throw new Error('Invalid WAV preview');
      cleanup=mount(root,bytes);
    }catch(error){
      if(controller.signal.aborted)return;
      root.innerHTML='<div class="preparing" role="alert">音频加载失败 <button>重新加载</button></div>';
      root.querySelector('button').onclick=load;
    }
  }
  load();
  return root.dispose;
}

function mount(root,bytes){
  const {truth}=root.latest;
  let marks=root.latest.marks;
  let revision=JSON.stringify(marks);
  root.innerHTML = `
    <div class="wave">
      <canvas class="main" tabindex="0" role="slider" aria-label="播放位置，左右键调整" aria-valuemin="0"></canvas>
      <div class="cursor"></div>
    </div>
    <div class="transport">
      <button class="play" aria-label="播放"></button>
      <span class="clock"><b>00:00</b> / <span></span></span>
      <select aria-label="播放速度"><option value=".5">0.5 ×</option><option value=".75">0.75 ×</option>
      <option value="1" selected>1.0 ×</option><option value="1.25">1.25 ×</option><option value="1.5">1.5 ×</option></select>
    </div>
    <div class="error" role="status"></div>
    <div class="review">
      <div class="strip predictions">
        <strong>定位复听</strong><div class="buttons"></div>
        <label class="toggle"><input type="checkbox"> 显示真实位置</label>
      </div>
      <div class="strip reference" hidden><strong>真实位置</strong><div class="buttons"></div></div>
      <div class="detail">
        <div><b></b><small></small></div>
        <canvas class="zoom" aria-label="中心附近 100 毫秒局部波形"></canvas>
        <span class="actions">
          <button class="listen">复听前后 2 秒</button>
          <button class="adjust" aria-label="调整复听时间" title="调整复听时间" aria-expanded="false">
            <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.7"/></svg>
          </button>
        </span>
      </div>
      <div class="range" hidden>
        <label>中心 <input class="center" type="number" step="0.001" min="0" value="0"> 秒</label>
        <button class="here">取当前时间</button>
        <label>向前 <input class="before" type="number" step="0.1" min="0" value="2"> 秒</label>
        <label>向后 <input class="after" type="number" step="0.1" min="0" value="2"> 秒</label>
        <output></output>
      </div>
    </div>`;
  const get = s => root.querySelector(s);
  const audio = new Audio();
  const url = URL.createObjectURL(new Blob([bytes], {type:'audio/wav'}));
  const pcm = new Int16Array(bytes, 44);
  const duration = pcm.length / 16000;
  const main = get('.main'), zoom = get('.zoom');
  let selected, end = null, animation = null;
  audio.preload = 'auto';
  audio.src = url;
  const pad = n => String(n).padStart(2,'0');
  const clock = t => pad(Math.floor(t/60)) + ':' + pad(Math.floor(t%60));
  const totalSeconds=Math.max(1,Math.round(duration));
  main.setAttribute('aria-valuemax', String(duration));
  get('.clock span').textContent = clock(totalSeconds);
  const reference=get('.toggle input'), centerInput=get('.center');
  const before=get('.before'), after=get('.after'), adjust=get('.adjust');
  const refs=(truth || []).map(t=>({t, note:'真实剪接位置 · 来自示例录音标注', reference:true}));
  get('.toggle').hidden = !Array.isArray(truth);
  adjust.onclick=()=>{
    const panel=get('.range');
    panel.hidden=!panel.hidden;
    adjust.setAttribute('aria-expanded',String(!panel.hidden));
  };
  centerInput.max=duration.toFixed(3);

  let overview;
  function paint(canvas, start, stop, detail) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || stop <= start) return;
    const scale = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(w*scale);
    canvas.height = Math.round(h*scale);
    const c = canvas.getContext('2d');
    c.scale(scale,scale);
    const left = Math.floor(start*16000), right = Math.min(pcm.length,Math.ceil(stop*16000));
    const bottom = h - (detail ? 2 : 29), center = (bottom + (detail ? 0 : 15))/2;
    const count = Math.max(1, Math.floor(w/(detail?1:3)));
    let bars,max;
    if(!detail && overview?.bars.length===count){
      ({bars,max}=overview);
    }else{
      bars=new Float32Array(count);
      max=1;
      for(let i=left;i<right;i++) {
        const col = Math.floor((i-left)*count/(right-left));
        const v = Math.abs(pcm[i]);
        if (v>bars[col]) bars[col]=v;
        if (v>max) max=v;
      }
      if(!detail)overview={bars,max};
    }
    if (!detail) {
      const spacing=duration/Math.max(1,Math.floor(w/90));
      const step=[1,2,5,10,15,30,60,120,300,600,900,1800,3600]
        .find(s=>s>=spacing) ?? Math.ceil(spacing/3600)*3600;
      c.font='11px monospace';
      for(let t=0;t<=duration;t+=step){
        const x=t*w/duration;
        c.fillStyle='#ffffff12';
        c.fillRect(x,0,1,bottom);
        c.fillStyle='#9ebdbc';
        c.textAlign='center';
        c.fillText(clock(t),Math.min(w-28,Math.max(28,x)),h-10);
      }
    }
    c.fillStyle=detail?'#3b867f':'#78dbbf';
    for(let k=0;k<count;k++){
      let amp=Math.max(1,Math.pow(bars[k]/max,.7)*(bottom-center-5));
      c.fillRect(k*w/count,center-amp,detail?1.1:2,2*amp);
    }
    let lastLabel = -50;
    (detail?[selected]:marks).forEach((m,i)=>{
      const x=(m.t-start)*w/(stop-start);
      c.fillStyle=m.reference?'#2271c7':m.free?'#143b39':'#ff9e60';
      c.fillRect(x-1,0,2,bottom);
      if(!detail && x-lastLabel>32){
        const pos=Math.min(w-14,Math.max(x,14));
        c.fillRect(pos-12,0,24,18);
        c.fillStyle='#482411';c.font='bold 11px monospace';c.textAlign='center';
        c.fillText(pad(i+1),pos,13);
        lastLabel=x;
      }
    });
    if(!detail && reference.checked){
      c.fillStyle='#77beff';
      for(const m of refs){
        const x=m.t*w/duration;
        for(let y=21;y<bottom;y+=7)c.fillRect(x-1.5,y,3,4);
        c.beginPath();c.moveTo(x,bottom-9);c.lineTo(x-6,bottom);c.lineTo(x+6,bottom);c.fill();
      }
    }
  }
  function tick(){
    if(end!==null && audio.currentTime>=end){audio.pause(); end=null;}
    const t=audio.currentTime;
    const label=clock(audio.ended || t>=duration ? totalSeconds : t);
    if(get('.clock b').textContent!==label)get('.clock b').textContent=label;
    get('.cursor').style.left=(100*t/duration)+'%';
    main.setAttribute('aria-valuenow',t.toFixed(2));
    if(!audio.paused) animation=requestAnimationFrame(tick);
  }
  function icon(){
    const btn=get('.play');
    btn.setAttribute('aria-label',audio.paused?'播放':'暂停');
    btn.innerHTML='<svg width="19" height="19" viewBox="0 0 20 20" fill="currentColor"><path d="'+
      (audio.paused?'M5 2L18 10L5 18Z':'M4 3H8V17H4ZM12 3H16V17H12Z')+'"/></svg>';
  }
  function seek(t){
    audio.currentTime=Math.max(0,Math.min(duration,t));
    end=null;
    cancelAnimationFrame(animation);
    tick();
  }
  function play(){
    get('.error').textContent='';
    audio.play().catch(err=>{if(err.name!=='AbortError')get('.error').textContent='无法播放，请重新选择录音。';});
  }
  audio.onplay=()=>{icon();cancelAnimationFrame(animation);tick();};
  audio.onpause=()=>{icon();cancelAnimationFrame(animation);tick();};
  get('.play').onclick=()=>{
    end=null;
    if(audio.paused) play(); else audio.pause();
  };
  get('select').onchange=e=>{audio.playbackRate=Number(e.target.value);};
  main.onkeydown=e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();seek(audio.currentTime+(e.key==='ArrowRight'?1:-1));
    }
  };
  function bounds(){
    const t=selected.t;
    return [Math.max(0,t-.1),Math.min(duration,t+.1)];
  }
  const buttons=new Map();
  function interval(){
    return [Math.max(0,selected.t-before.valueAsNumber),Math.min(duration,selected.t+after.valueAsNumber)];
  }
  function updateRange(){
    const a=before.valueAsNumber,b=after.valueAsNumber;
    const [start,stop]=interval();
    const valid=a>=0 && b>=0 && stop>start;
    get('.listen').disabled=!valid;
    get('.listen').textContent=!valid?'复听片段':a===b?'复听前后 '+a+' 秒':'复听前 '+a+' / 后 '+b+' 秒';
    get('output').textContent=valid?start.toFixed(3)+' – '+stop.toFixed(3)+' 秒':'请选择有效时长';
  }
  function show(m){
    selected=m;
    centerInput.value=m.t.toFixed(3);
    get('.detail b').textContent=m.t.toFixed(3)+' 秒';
    updateRange();
    get('.detail small').textContent=m.note || '';
    get('.detail small').hidden=!m.note;
    buttons.forEach((el,point)=>el.setAttribute('aria-pressed',String(point===m)));
    paint(zoom,...bounds(),true);
  }
  function free(t){
    show({t:Math.min(duration,Math.max(0,t)),free:true});
  }
  function add(m,i){
    const button=document.createElement('button');
    button.textContent=pad(i+1)+'　'+m.t.toFixed(3)+' s';
    button.onclick=()=>{show(m);seek(m.t);};
    get(m.reference?'.reference .buttons':'.predictions .buttons').appendChild(button);
    buttons.set(m,button);
  }
  marks.forEach(add);
  refs.forEach(add);
  if(!refs.length)get('.reference .buttons').textContent='原始录音，无标注剪接点';
  reference.onchange=()=>{
    get('.reference').hidden=!reference.checked;
    if(!reference.checked && selected.reference)free(audio.currentTime);
    paint(main,0,duration,false);
  };
  centerInput.onchange=()=>{
    free(Number.isFinite(centerInput.valueAsNumber)?centerInput.valueAsNumber:selected.t);
    seek(selected.t);
  };
  before.oninput=after.oninput=updateRange;
  get('.here').onclick=()=>free(audio.currentTime);
  main.onclick=e=>{
    const t=e.offsetX/main.clientWidth*duration;
    let closest=null, distance=9*duration/main.clientWidth;
    for(const m of (reference.checked?[...marks,...refs]:marks)){
      if(Math.abs(m.t-t)<distance){closest=m;distance=Math.abs(m.t-t);}
    }
    if(closest)show(closest);else free(t);
    seek(selected.t);
  };
  if(marks.length)show(marks[0]);else free(0);
  root.update=next=>{
    const key=JSON.stringify(next.marks);
    if(key===revision)return;
    revision=key;
    marks.forEach(m=>buttons.delete(m));
    get('.predictions .buttons').replaceChildren();
    marks=next.marks;
    marks.forEach(add);
    if(marks.length)show(marks[0]);else free(audio.currentTime);
    paint(main,0,duration,false);
  };
  zoom.onclick=e=>{const [a,b]=bounds();free(a+e.offsetX/zoom.clientWidth*(b-a));seek(selected.t);};
  get('.listen').onclick=()=>{
    const [a,b]=interval();
    seek(a);end=b;play();
  };
  icon();
  const observer=new ResizeObserver(entries=>{
    for(const {target} of entries){
      if(target===main)paint(main,0,duration,false);
      else paint(zoom,...bounds(),true);
    }
  });
  observer.observe(main);
  observer.observe(zoom);
  return ()=>{
    observer.disconnect();cancelAnimationFrame(animation);
    audio.onpause=audio.onplay=null;
    audio.pause();audio.removeAttribute('src');audio.load();
    URL.revokeObjectURL(url);
  };
}
