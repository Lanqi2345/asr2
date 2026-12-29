// Scores are plotted in the detector's native units against the same time axis as the waveform.
export default function createEvidence(root, duration, jump) {
  root.innerHTML = `
    <div class="score-head">
      <strong></strong>
      <span class="top-key" hidden>计分最高 4 帧</span>
      <span class="limit"></span>
      <span class="upper-limit"></span>
      <span class="alarm-key">可疑位置</span>
      <span class="truth-key" hidden>真实位置</span>
    </div>
    <div class="plot">
      <canvas tabindex="0" role="slider" aria-label="检测评分，左右键选择时间点" aria-valuemin="0"></canvas>
      <i class="play-line"></i><i class="probe" hidden></i><output hidden></output>
    </div>
    <div class="score-readout"><span></span><button type="button">定位最高分</button></div>
    <div class="alignment" hidden>
      <div>WBD 峰值<b></b></div>
      <div>LPC 精定位<b></b></div>
      <div>位置偏移<b></b></div>
      <div>融合分 − 低阈值<b></b></div>
    </div>
    <details open>
      <summary>特征贡献 <span></span></summary>
      <div class="term-key"><span>降低得分</span><span>提高得分</span></div>
      <div class="term-totals" hidden></div>
      <div class="terms"></div>
    </details>`;
  const get=s=>root.querySelector(s);
  const canvas=get('canvas'), tip=get('output'), probe=get('.probe'), line=get('.play-line');
  const details=get('details'), readout=get('.score-readout span');
  let data=null, frames=false, fusion=false, alarms=[], refs=[], best=0, index=0, low, high, termScale;
  const alignment=get('.alignment');
  const peakTime=i=>data.peakFrames[i]*data.step;
  const time=i=>frames ? i*data.step : data.times[i];
  const signed=v=>(v>0?'+':'')+v.toFixed(3);
  const describe=i=>time(i).toFixed(fusion?5:3)+' 秒 · '+(frames?'帧分 ':fusion?'融合分 ':'候选得分 ')+data.scores[i].toFixed(4);
  function nearest(t){
    if(frames)return Math.max(0,Math.min(data.scores.length-1,Math.round(t/data.step)));
    let a=0,b=data.times.length-1;
    while(a<b){
      const mid=(a+b)>>1;
      if(data.times[mid]<t)a=mid+1;else b=mid;
    }
    return a>0 && t-time(a-1)<time(a)-t ? a-1 : a;
  }
  function draw(){
    if(!data || !data.scores.length)return;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h)return;
    const scale=Math.min(2,window.devicePixelRatio||1);
    canvas.width=Math.round(w*scale);
    canvas.height=Math.round(h*scale);
    const c=canvas.getContext('2d');
    c.scale(scale,scale);
    const top=fusion?130:16,bottom=h-26;
    const x=t=>t*w/duration, y=v=>top+(high-v)*(bottom-top)/(high-low);
    const stroke=(a,b,d,e,color,width=1)=>{
      c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(a,b);c.lineTo(d,e);c.stroke();
    };
    const dot=(i,r,color)=>{
      c.fillStyle=color;c.beginPath();c.arc(x(time(i)),y(data.scores[i]),r,0,2*Math.PI);c.fill();
    };
    c.font='11px monospace';
    c.textAlign='center';
    const spacing=duration/Math.max(1,Math.floor(w/90));
    const step=[1,2,5,10,15,30,60,120,300,600,900,1800,3600]
      .find(v=>v>=spacing) ?? Math.ceil(spacing/3600)*3600;
    for(let t=0;t<=duration;t+=step){
      const px=x(t);
      stroke(px,16,px,bottom,'#dfebe7');
      c.fillStyle='#617a76';
      const label=String(Math.floor(t/60)).padStart(2,'0')+':'+String(t%60).padStart(2,'0');
      c.fillText(label,Math.min(w-28,Math.max(28,px)),h-8);
    }
    if(fusion){
      // Independent vertical scales, identical time coordinates.
      const frameY=v=>96-70*v;
      c.textAlign='left';c.fillStyle='#4b5d92';
      c.fillText('WBD 帧分  ·  0 – 1',8,15);
      stroke(0,96,w,96,'#d9e1f1');
      c.beginPath();
      data.curve.forEach((v,i)=>c.lineTo(x(i*data.step),frameY(v)));
      c.strokeStyle='#526bb2';c.lineWidth=1.5;c.stroke();
      c.fillStyle='#197d71';
      c.fillText('融合分  ·  '+low+' – '+high,8,119);
      const px=x(peakTime(index)),py=frameY(data.peaks[index]);
      c.fillStyle='#445da2';c.beginPath();c.arc(px,py,4,0,2*Math.PI);c.fill();
      stroke(px,py,px,96,'#526bb2');
    }
    for(const value of [low,(low+high)/2,high])stroke(0,y(value),w,y(value),'#d9e7e3');
    const limit=y(data.threshold), upper=y(data.high);
    c.fillStyle='#d3475010';c.fillRect(0,top,w,upper-top);
    c.fillStyle='#f08c3412';c.fillRect(0,upper,w,limit-upper);
    if(frames){
      const shade=c.createLinearGradient(0,top,0,bottom);
      shade.addColorStop(0,'#09837355');shade.addColorStop(1,'#09837308');
      c.beginPath();
      data.scores.forEach((v,i)=>c.lineTo(x(time(i)),y(v)));
      c.strokeStyle='#087d70';c.lineWidth=1.7;c.stroke();
      c.lineTo(x(time(data.scores.length-1)),bottom);c.lineTo(0,bottom);
      c.closePath();c.fillStyle=shade;c.fill();
    }else{
      data.scores.forEach((v,i)=>{
        stroke(x(time(i)),bottom,x(time(i)),y(v),'#98c9bf',1.5);
        dot(i,3,'#197d71');
      });
    }
    c.setLineDash([5,4]);
    stroke(0,limit,w,limit,'#b06b21',1.4);
    stroke(0,upper,w,upper,'#c13d4a',1.4);
    for(const p of refs)stroke(x(p.t),fusion?26:top,x(p.t),bottom,'#357bc2',1.8);
    c.setLineDash([]);
    for(const p of alarms){
      const i=nearest(p.t);
      dot(i,6,'white');dot(i,4.5,'#e76b2c');
    }
    if(frames){
      for(const i of data.top){
        const px=x(time(i));
        stroke(px,2,px,10,'#7954b7',2.5);
      }
    }
    if(fusion)return;
    c.fillStyle='#49625f';c.textAlign='left';
    c.fillText(String(high),6,12);
    c.fillText(String(low),6,bottom-4);
  }
  function contributions(i){
    const values=data.terms[i];
    get('summary span').textContent=time(i).toFixed(fusion?5:3)+' 秒';
    if(fusion){
      const acoustic=values.slice(0,5).reduce((sum,v)=>sum+v,0);
      get('.term-totals').textContent='五项声学贡献 '+signed(acoustic)+'　 ·　 WBD 贡献 '+signed(values[5]);
    }
    const rows=values.map((v,k)=>{
      const item=document.createElement('div');
      const name=document.createElement('span'),axis=document.createElement('i');
      const bar=document.createElement('i'),value=document.createElement('b');
      name.textContent=data.labels[k];
      value.textContent=v===null?'缺失':signed(v);
      if(v!==null){
        bar.style.width=((root.classList.contains('positive-only')?100:50)*Math.abs(v)/termScale)+'%';
        bar.className=v<0?'minus':'plus';
        axis.append(bar);
      }
      item.append(name,axis,value);
      return item;
    });
    get('.terms').replaceChildren(...rows);
  }
  function select(t){
    if(!data || !data.scores.length)return;
    index=nearest(t);
    const label=describe(index);
    readout.textContent=(frames?'':'最近候选 · ')+label;
    if(fusion){
      const delta=data.scores[index]-data.threshold;
      const alarm=alarms.some(p=>p.t===time(index));
      const state=alarm?'可疑位置':delta<0?'低于低阈值':'邻近合并';
      readout.textContent=label+' · '+state;
      const values=[peakTime(index).toFixed(3)+' s · '+data.peaks[index].toFixed(4),
        time(index).toFixed(5)+' s',signed((time(index)-peakTime(index))*1000)+' ms',signed(delta)];
      alignment.querySelectorAll('b').forEach((el,k)=>el.textContent=values[k]);
      draw();
    }
    canvas.setAttribute('aria-valuenow',String(index));
    canvas.setAttribute('aria-valuetext',label);
    if(!frames)contributions(index);
    probe.hidden=false;
    probe.style.left=(100*time(index)/duration)+'%';
  }
  function set(chart,marks){
    data=chart;alarms=marks;
    root.hidden=!data;
    tip.hidden=probe.hidden=true;
    if(!data)return;
    frames=data.kind==='frames';
    const count=data.scores.length;
    fusion=data.kind==='fusion';
    index=0;
    root.classList.toggle('fusion',fusion);
    const positiveOnly=fusion && data.terms.every(row=>row.every(v=>v>=0));
    root.classList.toggle('positive-only',positiveOnly);
    get('.term-key').hidden=positiveOnly;
    get('.term-totals').hidden=!fusion;
    alignment.hidden=!fusion || !count;
    get('strong').textContent=frames?'WBD · 逐帧边界评分':fusion?'深度融合检测 · 边界与融合评分':'声学特征检测 · 五项特征评分';
    get('.limit').textContent='低阈值 '+data.threshold.toFixed(4);
    get('.upper-limit').textContent='高阈值 '+data.high.toFixed(4);
    get('.alarm-key').textContent=frames?'辅助定位':'可疑位置';
    get('.top-key').hidden=!frames;
    get('.alarm-key').hidden=!alarms.length;
    get('.truth-key').hidden=!refs.length || !count;
    get('.plot').hidden=!count;
    get('button').hidden=!count;
    details.hidden=frames || !count;
    if(!count){
      readout.textContent='没有可评分的候选点';
      return;
    }
    low=Math.min(0,data.threshold);high=Math.max(1,data.high);best=0;
    data.scores.forEach((v,i)=>{
      low=Math.min(low,v);high=Math.max(high,v);
      if(v>data.scores[best])best=i;
    });
    low=Math.floor(low);high=Math.ceil(high);
    // A fixed scale lets the user compare contributions across positions in one recording.
    termScale=.001;
    if(!frames)for(const row of data.terms)for(const v of row)termScale=Math.max(termScale,Math.abs(v||0));
    canvas.setAttribute('aria-valuemax',String(count-1));
    if(!fusion)draw();
    return time(best);
  }
  function atPointer(e){
    const rect=canvas.getBoundingClientRect();
    const t=(e.clientX-rect.left)*duration/rect.width;
    if(fusion && e.clientY-rect.top<100){
      let closest=0;
      for(let i=1;i<data.peakFrames.length;i++)
        if(Math.abs(peakTime(i)-t)<Math.abs(peakTime(closest)-t))closest=i;
      return closest;
    }
    return nearest(t);
  }
  canvas.onpointermove=e=>{
    const i=atPointer(e);
    const upper=fusion && e.offsetY<100;
    tip.hidden=false;
    tip.textContent=upper?peakTime(i).toFixed(3)+' 秒 · WBD 峰值 '+data.peaks[i].toFixed(4):describe(i);
    const edge=tip.offsetWidth/2+4;
    tip.style.left=Math.max(edge,Math.min(canvas.clientWidth-edge,canvas.clientWidth*(upper?peakTime(i):time(i))/duration))+'px';
  };
  canvas.onpointerleave=canvas.onblur=()=>{tip.hidden=true;};
  canvas.onclick=e=>{tip.hidden=true;jump(time(atPointer(e)));};
  canvas.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
    e.preventDefault();
    const last=data.scores.length-1;
    const i=e.key==='Home'?0:e.key==='End'?last:index+(e.key==='ArrowLeft'?-1:1);
    jump(time(Math.max(0,Math.min(last,i))));
  };
  get('button').onclick=()=>jump(time(best));
  const observer=new ResizeObserver(draw);
  observer.observe(canvas);
  return {
    set,select,
    position(t){if(data)line.style.left=(100*t/duration)+'%';},
    references(points){
      refs=points;
      get('.truth-key').hidden=!refs.length || !data?.scores.length;
      draw();
    },
    dispose(){observer.disconnect();}
  };
}
