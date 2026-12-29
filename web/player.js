import createEvidence from './evidence.js';

// One audio element per recording. Changing methods only replaces the markers.
export default function createPlayer(host, {bytes, truth, answer}) {
  if (bytes.byteLength <= 44 || bytes.byteLength % 2 || new DataView(bytes).getUint32(0) !== 0x52494646)
    throw new Error('音频预览格式异常，请重新载入。');
  const root = document.createElement('div');
  root.className = 'deck';
  host.replaceChildren(root);
  let marks = [];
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
    <section class="scores" hidden></section>
    <div class="review">
      <div class="strip predictions">
        <strong>定位复听</strong><div class="buttons"></div>
        <label class="toggle"><input type="checkbox"> 查看标注</label>
      </div>
      <div class="strip reference" hidden><strong></strong><div class="buttons"></div></div>
      <section class="basis" hidden></section>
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
  const graph = createEvidence(get('.scores'), get('.basis'), duration, t=>{
    const alarm=marks.find(m=>Math.abs(m.t-t)<1e-6);
    if(alarm)show(alarm);else free(t);
    seek(t);
  });
  audio.preload = 'auto';
  audio.src = url;
  const pad = n => String(n).padStart(2,'0');
  const clock = t => pad(Math.floor(t/60)) + ':' + pad(Math.floor(t%60));
  const totalSeconds=Math.max(1,Math.round(duration));
  main.setAttribute('aria-valuemax', String(duration));
  get('.clock span').textContent = clock(totalSeconds);
  const reference=get('.toggle input'), centerInput=get('.center');
  const before=get('.before'), after=get('.after'), adjust=get('.adjust');
  const refs=(truth || []).map(t=>({t, reference:true}));
  get('.reference strong').textContent=answer || '真实位置';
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
  let stopTimer;
  function cancelClip(){
    clearTimeout(stopTimer);
    end=null;
  }
  function checkClip(){
    clearTimeout(stopTimer);
    if(end===null || audio.paused)return;
    const left=end-audio.currentTime;
    if(left<=0){
      const stop=end;
      cancelClip();
      audio.pause();
      audio.currentTime=stop;
    }else stopTimer=setTimeout(checkClip,Math.max(10,left*1000/audio.playbackRate));
  }
  audio.ontimeupdate=audio.onratechange=audio.onseeked=checkClip;
  function tick(){
    if(end!==null && audio.currentTime>=end)checkClip();
    const t=audio.currentTime;
    const label=clock(audio.ended || t>=duration ? totalSeconds : t);
    if(get('.clock b').textContent!==label)get('.clock b').textContent=label;
    get('.cursor').style.left=(100*t/duration)+'%';
    graph.position(t);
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
    cancelClip();
    cancelAnimationFrame(animation);
    tick();
  }
  function play(){
    get('.error').textContent='';
    audio.play().catch(err=>{if(err.name!=='AbortError')get('.error').textContent='无法播放，请重新选择录音。';});
  }
  audio.onplay=()=>{icon();checkClip();cancelAnimationFrame(animation);tick();};
  audio.onpause=()=>{icon();cancelAnimationFrame(animation);tick();};
  get('.play').onclick=()=>{
    cancelClip();
    if(audio.paused) play(); else audio.pause();
  };
  get('select').onchange=e=>{audio.playbackRate=Number(e.target.value);};
  main.onkeydown=e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();free(audio.currentTime+(e.key==='ArrowRight'?1:-1));seek(selected.t);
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
    get('.range output').textContent=valid?start.toFixed(3)+' – '+stop.toFixed(3)+' 秒':'请选择有效时长';
  }
  function show(m){
    selected=m;
    const badge=graph.select(m.t);
    centerInput.value=m.t.toFixed(3);
    get('.detail b').textContent=m.t.toFixed(3)+' 秒';
    if(badge)get('.detail b').prepend(badge);
    updateRange();
    get('.detail small').textContent=m.reference?'真实剪接位置':marks.includes(m)?'可疑剪接位置':'';
    get('.detail small').hidden=!get('.detail small').textContent;
    buttons.forEach((el,point)=>el.setAttribute('aria-pressed',String(point===m)));
    paint(zoom,...bounds(),true);
  }
  function free(t){
    show({t:Math.min(duration,Math.max(0,t)),free:true});
  }
  function add(m,i){
    const button=document.createElement('button');
    button.textContent=pad(i+1)+'　'+m.t.toFixed(3)+' 秒';
    button.onclick=()=>{show(m);seek(m.t);};
    get(m.reference?'.reference .buttons':'.predictions .buttons').appendChild(button);
    buttons.set(m,button);
  }
  refs.forEach(add);
  if(!refs.length)get('.reference .buttons').textContent='原始录音，无标注剪接点';
  reference.onchange=()=>{
    get('.reference').hidden=!reference.checked;
    if(!reference.checked && selected.reference)free(audio.currentTime);
    paint(main,0,duration,false);
    graph.references(reference.checked ? refs : []);
  };
  centerInput.onchange=()=>{
    free(Number.isFinite(centerInput.valueAsNumber)?centerInput.valueAsNumber:selected.t);
    seek(selected.t);
  };
  before.oninput=after.oninput=updateRange;
  get('.here').onclick=()=>free(audio.currentTime);
  main.onclick=e=>{
    const t=e.offsetX/main.clientWidth*duration;
    let closest=null, distance=Math.min(.05,9*duration/main.clientWidth);
    for(const m of (reference.checked?[...marks,...refs]:marks)){
      if(Math.abs(m.t-t)<distance){closest=m;distance=Math.abs(m.t-t);}
    }
    if(closest)show(closest);else free(t);
    seek(selected.t);
  };
  free(0);
  let chart=null;
  function update(next,data=null){
    if(chart===data && (next===marks || (!marks.length && !next.length)))return;
    chart=data;
    marks.forEach(m=>buttons.delete(m));
    get('.predictions .buttons').replaceChildren();
    marks=next;
    marks.forEach(add);
    const best=graph.set(chart,marks);
    graph.position(audio.currentTime);
    if(chart && best!=null){
      const alarm=marks.find(m=>m.t===best);
      if(alarm)show(alarm);else free(best);
      audio.pause();
      seek(selected.t);
    }else{
      if(end!==null){audio.pause();cancelClip();}
      free(audio.currentTime);
    }
    paint(main,0,duration,false);
  }
  zoom.onclick=e=>{const [a,b]=bounds();free(a+e.offsetX/zoom.clientWidth*(b-a));seek(selected.t);};
  get('.listen').onclick=()=>{
    const [a,b]=interval();
    seek(a);end=b;play();checkClip();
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
  function dispose(){
    graph.dispose();
    observer.disconnect();cancelAnimationFrame(animation);
    audio.onpause=audio.onplay=null;
    audio.ontimeupdate=audio.onratechange=audio.onseeked=null;
    cancelClip();
    audio.pause();audio.removeAttribute('src');audio.load();
    URL.revokeObjectURL(url);
    root.remove();
  }
  function hideTruth(){
    if(!reference.checked)return;
    reference.checked=false;
    reference.onchange();
  }
  return {update,dispose,hideTruth};
}
