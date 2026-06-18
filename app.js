const API = "https://data.cityofchicago.org/resource/v6vf-nfxy.json";
const badge = document.querySelector("#source-badge");
const mapCanvas = document.querySelector("#map");
const histCanvas = document.querySelector("#histogram");
const tooltip = document.querySelector("#map-tooltip");
let records = [];
let plotted = [];

const types = ["Pothole in Street", "Graffiti Removal Request", "Garbage Cart Maintenance", "Street Light Out Complaint", "Rodent Baiting/Rat Complaint", "Tree Trim Request"];
const baseHours = [38, 74, 92, 31, 57, 138];

function seeded(index) { const value = Math.sin(index * 9187.31 + 17.4) * 43758.5453; return value - Math.floor(value); }
function demoData(count = 420) {
  return Array.from({ length: count }, (_, index) => {
    const typeIndex = Math.floor(seeded(index) * types.length);
    const created = new Date(Date.now() - seeded(index + 7) * 365 * 864e5);
    const hour = Math.floor(seeded(index + 13) * 24);
    created.setHours(hour);
    const weekend = [0, 6].includes(created.getDay());
    const noise = -Math.log(Math.max(.02, seeded(index + 29))) * 26;
    const duration = Math.min(720, Math.max(1, baseHours[typeIndex] + noise + (weekend ? 17 : 0) + (hour > 17 ? 9 : 0) - 22));
    return { type: types[typeIndex], created, duration, lat: 41.64 + seeded(index + 41) * .38, lon: -87.93 + seeded(index + 53) * .39, area: String(1 + Math.floor(seeded(index + 61) * 77)), demo: true };
  });
}

async function loadData() {
  badge.textContent = "Connecting to Chicago API";
  badge.className = "source-badge demo";
  const since = new Date(); since.setMonth(since.getMonth() - 15);
  const params = new URLSearchParams({
    "$select": "sr_type,created_date,closed_date,latitude,longitude,community_area",
    "$where": `closed_date IS NOT NULL AND created_date > '${since.toISOString().slice(0, 19)}'`,
    "$limit": "2500",
    "$order": "created_date DESC"
  });
  try {
    const response = await fetch(`${API}?${params}`, { signal: AbortSignal.timeout(9000) });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const rows = await response.json();
    const parsed = rows.map(parseRow).filter(Boolean);
    if (parsed.length < 50) throw new Error("Too few usable records");
    records = parsed;
    badge.textContent = "Live Chicago data";
    badge.className = "source-badge";
    document.querySelector("#data-note").textContent = `Live sample fetched ${new Date().toLocaleDateString()}`;
  } catch (error) {
    records = demoData();
    badge.textContent = "Offline demo data";
    badge.className = "source-badge demo";
    document.querySelector("#data-note").textContent = "Bundled simulated sample · refresh when online";
  }
  analyze();
}

function parseRow(row) {
  const created = new Date(row.created_date); const closed = new Date(row.closed_date);
  const duration = (closed - created) / 36e5; const lat = Number(row.latitude); const lon = Number(row.longitude);
  if (!row.sr_type || !Number.isFinite(duration) || duration < 0 || !Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  return { type: row.sr_type, created, duration: Math.min(720, duration), lat, lon, area: row.community_area || "Unknown", demo: false };
}

function analyze() {
  const durations = records.map((row) => row.duration).sort((a, b) => a - b);
  const model = trainModel(records);
  document.querySelector("#request-count").textContent = records.length.toLocaleString();
  document.querySelector("#median-hours").textContent = formatHours(quantile(durations, .5));
  document.querySelector("#p90-hours").textContent = formatHours(quantile(durations, .9));
  document.querySelector("#model-mae").textContent = formatHours(model.mae);
  document.querySelector("#compare-model").textContent = `${formatHours(model.mae)} hr`;
  document.querySelector("#compare-baseline").textContent = `${formatHours(model.baselineMae)} hr`;
  renderTypes(); renderEffects(model); renderTable(); resizeCharts();
}

function trainModel(data) {
  const counts = group(data, (row) => row.type);
  const topTypes = [...counts.entries()].sort((a, b) => b[1].length - a[1].length).slice(0, 5).map(([name]) => name);
  const names = ["Evening arrival", "Weekend arrival", "Winter season", ...topTypes.map(shortType)];
  const feature = (row) => {
    const hour = row.created.getHours(); const month = row.created.getMonth();
    return [1, hour >= 18 || hour < 6 ? 1 : 0, [0, 6].includes(row.created.getDay()) ? 1 : 0, [11, 0, 1].includes(month) ? 1 : 0, ...topTypes.map((type) => row.type === type ? 1 : 0)];
  };
  const train = data.filter((_, index) => index % 5 !== 0); const test = data.filter((_, index) => index % 5 === 0);
  const size = names.length + 1; const xtx = Array.from({ length: size }, () => Array(size).fill(0)); const xty = Array(size).fill(0);
  train.forEach((row) => { const x = feature(row); const y = Math.log1p(row.duration); for (let i = 0; i < size; i++) { xty[i] += x[i] * y; for (let j = 0; j < size; j++) xtx[i][j] += x[i] * x[j]; } });
  for (let i = 1; i < size; i++) xtx[i][i] += 2;
  const coefficients = solve(xtx, xty); const predict = (row) => Math.max(0, Math.expm1(dot(feature(row), coefficients)));
  const median = quantile(train.map((row) => row.duration).sort((a, b) => a - b), .5);
  return { mae: mean(test.map((row) => Math.abs(row.duration - predict(row)))), baselineMae: mean(test.map((row) => Math.abs(row.duration - median))), effects: names.map((name, index) => ({ name, value: Math.exp(coefficients[index + 1]) - 1 })) };
}

function solve(matrix, vector) {
  const a = matrix.map((row, index) => [...row, vector[index]]); const n = a.length;
  for (let col = 0; col < n; col++) { let pivot = col; for (let row = col + 1; row < n; row++) if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row; [a[col], a[pivot]] = [a[pivot], a[col]]; const divisor = a[col][col] || 1e-9; for (let j = col; j <= n; j++) a[col][j] /= divisor; for (let row = 0; row < n; row++) if (row !== col) { const factor = a[row][col]; for (let j = col; j <= n; j++) a[row][j] -= factor * a[col][j]; } }
  return a.map((row) => row[n]);
}

function renderTypes() {
  const stats = [...group(records, (row) => row.type).entries()].map(([type, rows]) => ({ type, count: rows.length, median: quantile(rows.map((row) => row.duration).sort((a,b) => a-b), .5) })).sort((a,b) => b.count-a.count).slice(0,8);
  const max = Math.max(...stats.map((item) => item.median));
  document.querySelector("#type-bars").innerHTML = stats.map((item) => `<div class="bar-row"><span class="bar-label" title="${escapeHtml(item.type)}">${escapeHtml(shortType(item.type))}</span><span class="bar-track"><span class="bar-fill" style="width:${item.median/max*100}%"></span></span><span class="bar-value">${formatHours(item.median)}h</span></div>`).join("");
}

function renderEffects(model) {
  const effects = model.effects.sort((a,b) => Math.abs(b.value)-Math.abs(a.value)).slice(0,7); const max = Math.max(.1,...effects.map((item) => Math.abs(item.value)));
  document.querySelector("#effects").innerHTML = effects.map((item) => { const width = Math.min(50, Math.abs(item.value)/max*50); const left = item.value < 0 ? 50-width : 50; return `<div class="effect"><span>${escapeHtml(item.name)}</span><span class="effect-track"><span class="effect-fill ${item.value<0?"negative":""}" style="left:${left}%;width:${width}%"></span></span><span class="effect-value">${item.value>=0?"+":""}${Math.round(item.value*100)}%</span></div>`; }).join("");
}

function renderTable() {
  document.querySelector("#records-body").innerHTML = [...records].sort((a,b) => b.duration-a.duration).slice(0,8).map((row) => `<tr><td>${escapeHtml(row.type)}</td><td>${row.created.toLocaleDateString()}</td><td>${escapeHtml(row.area)}</td><td>${formatDuration(row.duration)}</td></tr>`).join("");
}

function resizeCharts() { drawMap(); drawHistogram(); }
function setupCanvas(canvas) { const ratio = devicePixelRatio || 1; const rect = canvas.getBoundingClientRect(); canvas.width = rect.width*ratio; canvas.height = rect.height*ratio; const ctx = canvas.getContext("2d"); ctx.scale(ratio,ratio); return {ctx,w:rect.width,h:rect.height}; }
function drawMap() {
  const {ctx,w,h}=setupCanvas(mapCanvas); ctx.fillStyle="#dfe6df"; ctx.fillRect(0,0,w,h); ctx.strokeStyle="#c4cec5"; ctx.lineWidth=1;
  for(let i=1;i<8;i++){ctx.beginPath();ctx.moveTo(i*w/8,0);ctx.lineTo(i*w/8,h);ctx.stroke()} for(let i=1;i<10;i++){ctx.beginPath();ctx.moveTo(0,i*h/10);ctx.lineTo(w,i*h/10);ctx.stroke()}
  const valid=records.filter(r=>r.lat>=41.6&&r.lat<=42.05&&r.lon>=-88&&r.lon<=-87.45); const p90=quantile(valid.map(r=>r.duration).sort((a,b)=>a-b),.9)||1;
  plotted=valid.map(row=>{const x=(row.lon+88)/.55*w;const y=h-(row.lat-41.6)/.45*h;const t=Math.min(1,row.duration/p90);ctx.fillStyle=color(t);ctx.globalAlpha=.7;ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();return {x,y,row}});ctx.globalAlpha=1;
  ctx.fillStyle="#53645a";ctx.font="700 11px system-ui";ctx.fillText("CHICAGO",12,20);ctx.font="10px system-ui";ctx.fillText("Lake Michigan →",w-105,20);
}
function drawHistogram() {
  const {ctx,w,h}=setupCanvas(histCanvas); const bins=12, counts=Array(bins).fill(0), maxHours=720; records.forEach(r=>counts[Math.min(bins-1,Math.floor(r.duration/maxHours*bins))]++);const max=Math.max(...counts);const pad=28,bw=(w-pad*2)/bins;
  ctx.strokeStyle="#94a198";ctx.beginPath();ctx.moveTo(pad,8);ctx.lineTo(pad,h-pad);ctx.lineTo(w-pad,h-pad);ctx.stroke();counts.forEach((count,i)=>{const bh=(h-pad-14)*count/max;ctx.fillStyle=i<4?"#326c91":"#d45c45";ctx.fillRect(pad+i*bw+2,h-pad-bh,bw-4,bh)});ctx.fillStyle="#68736c";ctx.font="10px system-ui";ctx.fillText("0",pad,h-9);ctx.fillText("15 days",w/2-18,h-9);ctx.fillText("30 days",w-pad-38,h-9);
}
function color(t){if(t<.5)return `rgb(${43+Math.round(t*300)},${140+Math.round(t*120)},${104-Math.round(t*70)})`;return `rgb(${239-Math.round((t-.5)*54)},${196-Math.round((t-.5)*280)},${81-Math.round((t-.5)*18)})`}
function group(items,key){const map=new Map();items.forEach(item=>{const value=key(item);if(!map.has(value))map.set(value,[]);map.get(value).push(item)});return map}
function quantile(values,q){if(!values.length)return 0;const pos=(values.length-1)*q,base=Math.floor(pos),rest=pos-base;return values[base+1]!==undefined?values[base]+rest*(values[base+1]-values[base]):values[base]}
function mean(values){return values.reduce((a,b)=>a+b,0)/Math.max(1,values.length)}
function dot(a,b){return a.reduce((sum,value,index)=>sum+value*b[index],0)}
function formatHours(value){return value>=100?Math.round(value).toLocaleString():value.toFixed(1)}
function formatDuration(hours){return hours>=48?`${(hours/24).toFixed(1)} days`:`${hours.toFixed(1)} hours`}
function shortType(value){return value.replace(/ Request| Complaint| Maintenance/gi,"").slice(0,28)}
function escapeHtml(value){const div=document.createElement("div");div.textContent=String(value);return div.innerHTML}

mapCanvas.addEventListener("mousemove",event=>{const rect=mapCanvas.getBoundingClientRect(),x=event.clientX-rect.left,y=event.clientY-rect.top;let nearest=null,dist=12;plotted.forEach(point=>{const d=Math.hypot(point.x-x,point.y-y);if(d<dist){dist=d;nearest=point}});if(!nearest){tooltip.classList.add("hidden");return}tooltip.innerHTML=`<strong>${escapeHtml(shortType(nearest.row.type))}</strong><br>${formatDuration(nearest.row.duration)} · Area ${escapeHtml(nearest.row.area)}`;tooltip.style.left=`${Math.min(rect.width-170,x+12)}px`;tooltip.style.top=`${Math.max(8,y-44)}px`;tooltip.classList.remove("hidden")});
mapCanvas.addEventListener("mouseleave",()=>tooltip.classList.add("hidden"));
document.querySelector("#reload").addEventListener("click",loadData);
window.addEventListener("resize",()=>{clearTimeout(window.chartTimer);window.chartTimer=setTimeout(resizeCharts,120)});
loadData();
