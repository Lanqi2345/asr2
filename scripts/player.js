// Local waveform display. Seeking, switching marks and replay never rerun Python.
export default function ({ parentElement, data }) {
  const { wav, marks } = data;
  const root = document.createElement('div');
  root.className = 'deck';
  root.innerHTML = `
    <div class="wave">
      <canvas class="main" tabindex="0" role="slider" aria-label="播放位置，左右键调整" aria-valuemin="0"></canvas>
      <div class="cursor"></div>
    </div>
    <div class="transport">
      <button class="play" aria-label="播放"></button>
      <span class="clock"><b>00:00.0</b> / <span></span></span>
      <select aria-label="播放速度"><option value=".5">0.5 ×</option><option value=".75">0.75 ×</option>
      <option value="1" selected>1.0 ×</option><option value="1.25">1.25 ×</option><option value="1.5">1.5 ×</option></select>
    </div>
    <div class="error" role="status"></div>
    <div class="review">
      <div class="strip"><strong>定位复听</strong><div class="buttons"></div></div>
      <div class="detail">
        <div><b></b><small></small></div>
        <canvas class="zoom" aria-label="局部波形，橙线标示可疑点"></canvas>
        <button class="listen">复听前后 2 秒</button>
      </div>
    </div>`;
  parentElement.appendChild(root);
  const get = s => root.querySelector(s);
  const audio = new Audio();
  const raw = Uint8Array.from(atob(wav), c => c.charCodeAt(0));
  const url = URL.createObjectURL(new Blob([raw], {type:'audio/wav'}));
  const pcm = new Int16Array(raw.buffer, 44);
  const duration = pcm.length / 16000;
  const main = get('.main'), zoom = get('.zoom');
  let index = 0, end = null, animation = null;
  audio.preload = 'auto';
  audio.src = url;
  const pad = n => String(n).padStart(2,'0');
  const clock = t => pad(Math.floor(t/60)) + ':' + pad(Math.floor(t%60)) + '.' + Math.floor(t*10)%10;
  main.setAttribute('aria-valuemax', String(duration));
  get('.clock span').textContent = clock(duration);
  get('.review').hidden = !marks.length;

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
    const bars = new Float32Array(count);
    let max = 1;
    for(let i=left;i<right;i++) {
      const col = Math.floor((i-left)*count/(right-left));
      const v = Math.abs(pcm[i]);
      if (v>bars[col]) bars[col]=v;
      if (v>max) max=v;
    }
    if (!detail) {
      const n = Math.max(2, Math.floor(w/100));
      c.font='11px monospace';
      for(let k=0;k<=n;k++){
        let x=k*w/n;
        c.fillStyle='#ffffff12';
        c.fillRect(x,0,1,bottom);
        c.fillStyle='#9ebdbc';
        c.textAlign=k===0?'left':k===n?'right':'center';
        c.fillText(clock(duration*k/n),Math.min(w-10,Math.max(10,x)),h-10);
      }
    }
    c.fillStyle=detail?'#3b867f':'#78dbbf';
    for(let k=0;k<count;k++){
      let amp=Math.max(1,Math.pow(bars[k]/max,.7)*(bottom-center-5));
      c.fillRect(k*w/count,center-amp,detail?1.1:2,2*amp);
    }
    let lastLabel = -50;
    (detail?[marks[index]]:marks).forEach((m,i)=>{
      const x=(m.t-start)*w/(stop-start);
      c.fillStyle='#ff9e60';
      c.fillRect(x-1,0,2,bottom);
      if(!detail && x-lastLabel>32){
        const pos=Math.min(w-14,Math.max(x,14));
        c.fillRect(pos-12,0,24,18);
        c.fillStyle='#482411';c.font='bold 11px monospace';c.textAlign='center';
        c.fillText(pad(i+1),pos,13);
        lastLabel=x;
      }
    });
  }
  function tick(){
    if(end!==null && audio.currentTime>=end){audio.pause(); end=null;}
    const t=audio.currentTime;
    get('.clock b').textContent=clock(t);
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
    audio.play().catch(()=>{get('.error').textContent='无法播放，请重新选择录音。';});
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
    const t=marks[index].t;
    return [Math.max(0,t-.1),Math.min(duration,t+.1)];
  }
  function show(i){
    index=i;
    const m=marks[i];
    get('.detail b').textContent=m.t.toFixed(3)+' 秒';
    get('.detail small').textContent=m.note;
    Array.from(get('.buttons').children).forEach((el,k)=>el.setAttribute('aria-pressed',String(k===index)));
    paint(zoom,...bounds(),true);
  }
  marks.forEach((m,i)=>{
    const button=document.createElement('button');
    button.textContent=pad(i+1)+'　'+m.t.toFixed(3)+' s';
    button.onclick=()=>{show(i);seek(m.t);};
    get('.buttons').appendChild(button);
  });
  main.onclick=e=>{
    const t=e.offsetX/main.clientWidth*duration;
    const i=marks.findIndex(m=>Math.abs(m.t-t)*main.clientWidth/duration<9);
    if(i!==-1)show(i);
    seek(i===-1?t:marks[i].t);
  };
  if(marks.length){
    show(0);
    zoom.onclick=e=>{const [a,b]=bounds();seek(a+e.offsetX/zoom.clientWidth*(b-a));};
    get('.listen').onclick=()=>{
      seek(marks[index].t-2);
      end=Math.min(duration,marks[index].t+2);
      play();
    };
  }
  icon();
  const observer=new ResizeObserver(()=>{
    paint(main,0,duration,false);
    if(marks.length)paint(zoom,...bounds(),true);
  });
  observer.observe(main);
  if(marks.length)observer.observe(zoom);
  return ()=>{
    observer.disconnect();cancelAnimationFrame(animation);
    audio.onpause=audio.onplay=null;
    audio.pause();audio.removeAttribute('src');
    URL.revokeObjectURL(url);root.remove();
  };
}
