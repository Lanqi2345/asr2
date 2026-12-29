import createPlayer from './player.js';

const $ = selector => document.querySelector(selector);
const samples = $('#samples'), file = $('#file'), host = $('#player');
const analyze = $('#analyze'), choose = $('#choose'), title = $('#title');
const evidence = $('#evidence'), recent = new Map();
const riskLabels = {low:'低风险', medium:'中风险', high:'高风险', unscored:'无法评级'};
let mode = 'sample', method = 'fusion', upload, active, pending, player, timer;
let sequence = 0, loading = false;

function tabs(id, key, value) {
  document.querySelectorAll(id+' button').forEach(button => {
    button.setAttribute('aria-pressed',String(button.dataset[key] === value));
  });
}

function showError(message='', retry=false) {
  $('#error').hidden = !message;
  $('#error span').textContent = message;
  $('#retry').hidden = !retry;
}

async function request(path, options={}) {
  let response;
  try {
    response = await fetch(path,{...options,headers:{'X-Tingji':'1',...options.headers}});
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('无法连接本地检测服务，请确认服务仍在运行。');
  }
  if (!response.ok) {
    const body = await response.json().catch(()=>({}));
    const error = new Error(typeof body.detail === 'string' ? body.detail : '请求失败，请检查本地服务。');
    error.status = response.status;
    throw error;
  }
  return response;
}

function updateButton() {
  analyze.disabled = !active || !!pending;
  let label = active?.results.has(method) ? '重新检测' : '开始检测';
  if (pending) {
    const seconds = Math.floor((performance.now()-pending.start)/1000);
    const other = pending.track !== active ? '其他录音 · ' : '';
    label = other+pending.label+' 检测中 · '+seconds+' 秒';
  }
  $('#analyze span').textContent = label;
}

function render() {
  updateButton();
  const result = active?.results.get(method);
  const current = active && pending?.track === active && pending.method === method;
  title.className = '';
  evidence.replaceChildren();
  evidence.hidden = true;
  $('#name').textContent = active?.name || '';
  if (!active) {
    title.textContent = loading ? '加载录音' : '录音预览';
    return;
  }
  if (current) {
    title.textContent = pending.label+' 正在分析录音…';
  } else if (result) {
    const count = result.points.length;
    const badge = document.createElement('span');
    badge.className = 'risk '+result.risk;
    badge.textContent = riskLabels[result.risk];
    const summary = result.risk==='unscored' ? '无可评分的候选点'
      : count ? '发现 '+count+' 处可疑位置' : '未发现明显剪接痕迹';
    title.replaceChildren(badge,document.createTextNode(summary));
    const name = document.createElement('strong');
    name.textContent = $('#methods [aria-pressed=true]').textContent;
    evidence.append(name);
    if (result.risk!=='unscored') {
      const scale=document.createElement('div');
      scale.className='risk-scale';
      scale.setAttribute('aria-hidden','true');
      for(const level of ['low','medium','high']){
        const segment=document.createElement('span');
        segment.className=level+(level===result.risk?' active':'');
        segment.textContent=riskLabels[level];
        scale.append(segment);
      }
      evidence.append(scale);
    }
    evidence.hidden = false;
  } else {
    title.textContent = '录音预览';
  }
  const marks = current ? [] : result?.points || [];
  if (player) {
    player.update(marks, current ? null : result?.chart);
  } else {
    const times = marks.map(m=>m.t.toFixed(3)+' 秒').join(' · ');
    placeholder(times || '波形不可用，仍可进行检测',false);
  }
}

let controller;
function placeholder(text, busy) {
  const box = document.createElement('div');
  box.className = 'preparing';
  if (busy) box.setAttribute('role','status');
  box.textContent = text;
  host.replaceChildren(box);
}

async function load(force=false) {
  const turn = ++sequence;
  controller?.abort();
  controller = new AbortController();
  player?.dispose();
  player = active = null;
  showError();
  const isSample = mode === 'sample';
  const key = isSample ? samples.value : upload;
  const name = isSample ? samples.selectedOptions[0]?.textContent : upload?.name;
  loading = !!key;
  render();
  if (!key) {
    placeholder(isSample ? '暂无示例录音' : '请选择或拖入音频文件',false);
    return;
  }
  placeholder('正在加载音频和波形…',true);
  try {
    let track = force ? null : recent.get(key);
    if (!track) {
      if (!isSample && upload.size>200*1024**2) throw new Error('音频文件超过 200 MB。');
      const query = isSample ? {example:key} : {suffix:name.split('.').pop().toLowerCase()};
      const response = await request('/api/audio?'+new URLSearchParams(query),{
        method:'POST', signal:controller.signal, body:isSample ? null : upload
      });
      const bytes = await response.arrayBuffer();
      if (turn !== sequence) return;
      const id = response.headers.get('X-Track');
      if (!id) throw new Error('未收到录音编号，请重新载入。');
      track = {id,name,bytes,results:new Map(),errors:new Map(),
               truth:JSON.parse(response.headers.get('X-Truth'))};
    }
    recent.delete(key);
    recent.set(key,track);
    while (recent.size>3 || [...recent.values()].reduce((sum,t)=>sum+t.bytes.byteLength,0)>32*1024**2)
      recent.delete(recent.keys().next().value);
    active = track;
    try {
      player = createPlayer(host,track);
    } catch (error) {
      recent.delete(key);
      track.playerError = error.message;
    }
    displayNotice();
  } catch (error) {
    if (turn !== sequence) return;
    placeholder('录音未加载',false);
    showError(error.message,true);
  } finally {
    if (turn === sequence) {
      loading = false;
      render();
    }
  }
}

function displayNotice() {
  const error = active.errors.get(method);
  if (error) {
    const previous = active.results.has(method);
    showError(error.message + (previous ? ' 下方保留上次结果。' : ''),error.status===410);
  } else if (active.playerError) {
    showError(active.playerError,true);
  } else {
    showError(mode==='sample' && active.truth===null ? '录音与清单不一致，已隐藏真实位置。' : '');
  }
}

analyze.onclick = async () => {
  if (!active || pending) return;
  // Keep the request bound to its originating recording even when the user switches tabs.
  const track = active, scheme = method;
  const label = $('#methods [aria-pressed=true]').textContent;
  pending = {track,method:scheme,label,start:performance.now()};
  track.errors.delete(scheme);
  displayNotice();
  timer = setInterval(updateButton,1000);
  try {
    render();
    const response = await request('/api/detect/'+scheme,{
      method:'POST',headers:{'X-Track':track.id}
    });
    const result = await response.json();
    if (!Array.isArray(result.points) || !Object.hasOwn(riskLabels,result.risk)
        || !Number.isFinite(result.chart?.high) || !(result.chart.threshold<result.chart.high))
      throw new Error('未收到有效的分级结果，请重启后端并刷新页面。');
    track.results.set(scheme,result);
  } catch (error) {
    track.errors.set(scheme,error);
    if (active === track && method === scheme) displayNotice();
  } finally {
    clearInterval(timer);
    pending = null;
    render();
  }
};

function switchSource(next) {
  mode = next;
  tabs('#source','mode',mode);
  samples.hidden = mode !== 'sample';
  choose.hidden = !samples.hidden;
  load();
}
$('#source').onclick = e => {
  const next = e.target.dataset.mode;
  if (next && next !== mode) switchSource(next);
};
$('#methods').onclick = e => {
  const next = e.target.dataset.method;
  if (!next || next === method) return;
  method = next;
  tabs('#methods','method',method);
  if (active) displayNotice();
  render();
};
samples.onchange = ()=>load();
choose.onclick = ()=>file.click();
function selectUpload(next) {
  if (!next) return;
  if (upload) recent.delete(upload);
  upload = next;
  choose.textContent = next.name;
  switchSource('upload');
}
file.onchange = ()=>{selectUpload(file.files[0]);file.value='';};
document.ondragover = e=>{e.preventDefault();document.body.classList.add('dragging');};
document.ondragleave = e=>{if (!e.relatedTarget) document.body.classList.remove('dragging');};
document.ondrop = e=>{
  e.preventDefault();
  document.body.classList.remove('dragging');
  selectUpload(e.dataTransfer.files[0]);
};

async function init() {
  const turn = sequence;
  try {
    const items = await (await request('/api/examples')).json();
    samples.replaceChildren(...items.map(item=>new Option(item.name,item.id)));
    samples.disabled = !items.length;
    $('#source [data-mode=sample]').disabled = !items.length;
    if (turn === sequence || mode === 'sample') switchSource(items.length ? 'sample' : 'upload');
  } catch (error) {
    if (mode === 'sample') {
      placeholder('未能读取示例录音',false);
      showError(error.message,true);
    }
  }
}
$('#retry').onclick = ()=>mode==='sample' && samples.disabled ? init() : load(true);
init();
