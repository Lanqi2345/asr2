// Scores are plotted in the detector's native units against the same time axis as the waveform.
const names = {
  '突变孤立性':'孤立的波形突变', '预测残差':'波形连续性变化', 'LPC 预测残差':'波形连续性变化',
  '高频能量集中度':'高频能量集中', '瞬态密度':'短时突变密度', '增益变化':'音量变化',
  'WBD 峰值':'深度模型边界响应'
};
export default function createEvidence(root, basis, duration, jump) {
  root.innerHTML = `
    <div class="score-head">
      <strong></strong>
      <span class="top-key" hidden>参与判断的四帧</span>
      <span class="limit">低阈值</span>
      <span class="upper-limit">高阈值</span>
      <span class="alarm-key">可疑位置</span>
      <span class="truth-key" hidden>真实位置</span>
    </div>
    <div class="plot">
      <canvas tabindex="0" role="slider" aria-label="检测评分，左右键选择时间点" aria-valuemin="0"></canvas>
      <i class="play-line"></i><i class="probe" hidden></i><output hidden></output>
    </div>
    <div class="score-readout"><span aria-live="polite"></span><button type="button">定位最强响应</button></div>`;
  basis.innerHTML = `
    <details open>
      <summary>判断依据 <span></span></summary>
      <div class="term-key"><span>降低得分</span><span>提高得分</span></div>
      <div class="terms"></div>
    </details>`;
  const get=s=>root.querySelector(s);
  const canvas=get('canvas'), tip=get('output'), probe=get('.probe'), line=get('.play-line');
  const details=basis.querySelector('details');
  const readout=get('.score-readout span');
  let data=null, frames=false, fusion=false, alarms=[], refs=[], best=0, index=0, low, high, termScale;
  const peakTime=i=>data.peakFrames[i]*data.step;
  const time=i=>frames ? i*data.step : data.times[i];
  const describe=i=>time(i).toFixed(3)+' 秒'+(alarms.some(p=>p.t===time(i))?' · 可疑位置':'');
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
      c.fillText('深度模型边界响应',8,15);
      stroke(0,96,w,96,'#d9e1f1');
      c.beginPath();
      data.curve.forEach((v,i)=>c.lineTo(x(i*data.step),frameY(v)));
      c.strokeStyle='#526bb2';c.lineWidth=1.5;c.stroke();
      c.fillStyle='#197d71';
      c.fillText('融合检测结果',8,119);
      if(!probe.hidden){
        const px=x(peakTime(index)),py=frameY(data.peaks[index]);
        c.fillStyle='#445da2';c.beginPath();c.arc(px,py,4,0,2*Math.PI);c.fill();
        stroke(px,py,px,96,'#526bb2');
      }
    }
    const limit=y(data.threshold), upper=y(data.high);
    c.fillStyle='#d3475010';c.fillRect(0,top,w,upper-top);
    c.fillStyle='#f08c3412';c.fillRect(0,upper,w,limit-upper);
    c.fillStyle='#1697750c';c.fillRect(0,limit,w,bottom-limit);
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
  }
  function contributions(i,exact){
    const ranked=data.terms[i].map((v,k)=>({v,label:names[data.labels[k]] || data.labels[k],
      boundary:data.labels[k]==='WBD 峰值'})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v));
    details.querySelector('summary span').textContent=(exact?'':'最近候选 · ')+time(i).toFixed(3)+' 秒';
    const oneSided=basis.classList.contains('positive-only');
    const rows=ranked.map(({v,label,boundary})=>{
      const item=document.createElement('div');
      const name=document.createElement('span'),axis=document.createElement('i');
      const bar=document.createElement('i');
      name.textContent=label;
      item.classList.toggle('boundary',boundary);
      item.setAttribute('role','img');
      item.setAttribute('aria-label',label+'，'+(v>0?'提高得分':v<0?'降低得分':'无贡献'));
      if(v!==null){
        bar.style.width=((oneSided?100:50)*Math.abs(v)/termScale)+'%';
        bar.className=v<0?'minus':'plus';
        axis.append(bar);
      }
      item.append(name,axis);
      return item;
    });
    details.querySelector('.terms').replaceChildren(...rows);
  }
  function select(t){
    if(!data || !data.scores.length)return;
    index=nearest(t);
    // Never attribute a distant candidate's evidence to free listening.
    if(Math.abs(time(index)-t)>(frames?data.step/2:.05)+1e-9){
      basis.hidden=probe.hidden=true;
      readout.textContent=t.toFixed(3)+' 秒 · 附近无评分点';
      canvas.setAttribute('aria-valuetext',readout.textContent);
      canvas.setAttribute('aria-valuenow',String(index));
      if(fusion)draw();
      return null;
    }
    const label=describe(index);
    const score=data.scores[index];
    const level=score>=data.high?'high':score>=data.threshold?'medium':'low';
    const badge=document.createElement('span');
    badge.className='risk '+level;
    badge.textContent='局部'+{low:'低风险',medium:'中风险',high:'高风险'}[level];
    const exact=Math.abs(time(index)-t)<1e-6;
    const prefix=exact?'当前点':frames?'最近帧':'最近候选';
    readout.replaceChildren(badge,document.createTextNode(prefix+' · '+time(index).toFixed(3)+' 秒'));
    probe.hidden=false;
    if(fusion)draw();
    canvas.setAttribute('aria-valuenow',String(index));
    canvas.setAttribute('aria-valuetext',label+' · '+badge.textContent);
    if(!frames)contributions(index,exact);
    basis.hidden=frames;
    probe.style.left=(100*time(index)/duration)+'%';
    return exact ? badge.cloneNode(true) : null;
  }
  function set(chart,marks){
    data=chart;alarms=marks;
    root.hidden=!data;
    basis.hidden=true;
    tip.hidden=probe.hidden=true;
    if(!data)return;
    frames=data.kind==='frames';
    const count=data.scores.length;
    fusion=data.kind==='fusion';
    index=0;
    root.classList.toggle('fusion',fusion);
    const positiveOnly=fusion && data.terms.every(row=>row.every(v=>v>=0));
    basis.classList.toggle('positive-only',positiveOnly);
    details.querySelector('.term-key').hidden=positiveOnly;
    get('strong').textContent=frames?'边界响应曲线':fusion?'检测证据':'声学变化';
    get('.limit').hidden=get('.upper-limit').hidden=!count;
    get('.alarm-key').textContent=frames?'辅助定位':'可疑位置';
    get('.top-key').hidden=!frames;
    get('.alarm-key').hidden=!alarms.length;
    get('.truth-key').hidden=!refs.length || !count;
    get('.plot').hidden=!count;
    get('button').hidden=!count;
    details.hidden=frames || !count;
    details.open=alarms.length>0;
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
      return Math.abs(peakTime(closest)-t)<=.05 ? closest : null;
    }
    const i=nearest(t);
    return frames || Math.abs(time(i)-t)<=.05 ? i : null;
  }
  canvas.onpointermove=e=>{
    const i=atPointer(e);
    if(i===null){tip.hidden=true;return;}
    const upper=fusion && e.offsetY<100;
    tip.hidden=false;
    tip.textContent=upper?peakTime(i).toFixed(3)+' 秒 · 边界响应':describe(i);
    const edge=tip.offsetWidth/2+4;
    tip.style.left=Math.max(edge,Math.min(canvas.clientWidth-edge,canvas.clientWidth*(upper?peakTime(i):time(i))/duration))+'px';
  };
  canvas.onpointerleave=canvas.onblur=()=>{tip.hidden=true;};
  canvas.onclick=e=>{
    tip.hidden=true;
    const i=atPointer(e);
    jump(i===null ? e.offsetX*duration/canvas.clientWidth : time(i));
  };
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
