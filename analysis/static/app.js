"use strict";
const $ = (id) => document.getElementById(id);
let state = null, selected = null, busy = false, orientation = localStorage.getItem("zenith.orientation") || "w";
let showArrow = localStorage.getItem("zenith.arrows") !== "false", annotations = [], pendingPromotion = null;
let importKind = "fen", toastTimer, drag = null, source = null, connected = false;
const pieceNames = {p:"пешка",n:"конь",b:"слон",r:"ладья",q:"ферзь",k:"король"};
const pieceSrc = (piece) => `/pieces/${piece === piece.toUpperCase() ? "w" : "b"}${piece.toUpperCase()}.svg`;
const isWhite = (piece) => piece === piece.toUpperCase();
const pieceName = (piece) => { const kind=piece.toLowerCase(),she="pr".includes(kind);return `${isWhite(piece)?she?"белая":"белый":she?"чёрная":"чёрный"} ${pieceNames[kind]}`; };
const number = new Intl.NumberFormat("ru-RU");
const compact = (n) => n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 1 : 2)} млн` : n >= 1000 ? `${(n / 1000).toFixed(n >= 1e5 ? 0 : 1)} тыс.` : number.format(n || 0);

const plural = (n,one,few,many) => { const a=n%100,b=n%10;return a>10&&a<20?many:b===1?one:b>1&&b<5?few:many; };
const decimal = (value,digits=1) => value.toLocaleString("ru-RU",{maximumFractionDigits:digits});
const seconds = (value) => `${decimal(value)} с`;
const duration = (value) => value<60?`${Math.max(1,Math.round(value))} с`:`${Math.round(value/60)} мин`;
// Same curve as WIN_SCALE in review.py: White's winning chances in percent.
const chance = (score) => score.winner?(score.winner==="w"?100:0):score.mate?(score.mate>0?100:0):100/(1+Math.exp(-(score.cp||0)/200));
const known = (score) => Boolean(score)&&((score.cp!==null&&score.cp!==undefined)||(score.mate!==null&&score.mate!==undefined));
const LABELS = {brilliant:["!!","Блестящий"],only:["!","Единственный"],best:["◆","Лучший"],excellent:["●","Отличный"],good:["•","Хороший"],book:["≡","Книжный"],forced:["□","Вынужденный"],inaccuracy:["?!","Неточность"],mistake:["?","Ошибка"],blunder:["??","Зевок"]};
const el = (tag,className="",text="") => { const node=document.createElement(tag);node.className=className;node.textContent=text;return node; };
const badge = (label) => { const node=el("span",`badge ${label}`,LABELS[label][0]);node.setAttribute("aria-hidden","true");return node; };
const moveNumber = (node) => `${Math.ceil(node.ply/2)}${node.ply%2?".":"…"}`;
function follow(id) { const map=new Map(state.tree.map(n=>[n.id,n])),line=[];for(let node=map.get(id);node.children.length;){node=map.get(node.children[0]);line.push(node.id);}return line; }
const mainline = () => [0,...follow(0)];
// The line on the board: what was played up to here and how it goes on.
const shownLine = () => [...state.path,...follow(state.node)];
const scoreOf = (id) => [state.review?.scores[id],state.evaluations[id]].find(known);

function toast(text, error = false) { clearTimeout(toastTimer); $("toast").textContent = text; $("toast").classList.toggle("error",error); $("toast").hidden = false; toastTimer = setTimeout(() => $("toast").hidden = true, 3800); }
function showError(id, message) { $(id).textContent = message || ""; $(id).hidden = !message; }
function updateState(next) {
  if(state&&state.token===next.token&&(next.revision<state.revision||(next.revision===state.revision&&next.sequence<state.sequence)))return;
  const moved = !state || state.revision !== next.revision;
  const previousNode = state?.node;
  state = next;
  if (moved) { selected = null; if (previousNode !== next.node) annotations = []; }
  render();
}
async function action(payload) {
  if (!state) throw new Error("Нет соединения с доской.");
  if (busy) throw new Error("Дождись завершения предыдущего действия.");
  busy = true;
  try {
    const response = await fetch("/api/action", {method:"POST",headers:{"Content-Type":"application/json","X-Zenith-Token":state.token},body:JSON.stringify({...payload,revision:state.revision})});
    const data = await response.json();
    if (!response.ok) { if (response.status === 409) await refresh(); throw new Error(data.error || "Ошибка запроса"); }
    updateState(data);
    return data;
  } finally { busy = false; }
}
function safely(promise) { Promise.resolve(promise).catch(error => toast(error.message,true)); }
async function refresh() { const response = await fetch("/api/state"); if (!response.ok) throw new Error("Сервер недоступен"); updateState(await response.json()); }

function squareAt(row,col) { return orientation === "w" ? "abcdefgh"[col] + (8-row) : "hgfedcba"[col] + (row+1); }
function squareCenter(square) { const file = square.charCodeAt(0)-97, rank = Number(square[1])-1; return orientation === "w" ? [(file+.5)*100,(7-rank+.5)*100] : [(7-file+.5)*100,(rank+.5)*100]; }
function renderBoard() {
  const fragment = document.createDocumentFragment();
  const legalTargets = new Set(selected ? state.legal.filter(move => move.startsWith(selected)).map(move => move.slice(2,4)) : []);
  for(let row=0;row<8;row++) for(let col=0;col<8;col++) {
    const square = squareAt(row,col), piece = state.pieces[square];
    const button = document.createElement("button");
    button.type = "button"; button.dataset.square = square; button.setAttribute("role","gridcell");
    button.className = `square ${(square.charCodeAt(0)-97+Number(square[1]))%2 ? "dark" : "light"}`;
    if(state.lastMove?.slice(0,2)===square || state.lastMove?.slice(2,4)===square) button.classList.add("last");
    if(square===selected) button.classList.add("selected");
    button.setAttribute("aria-selected",String(square===selected));
    if(square===state.king) button.classList.add("check");
    if(legalTargets.has(square)) { button.classList.add("legal"); if(piece) button.classList.add("capture"); }
    button.setAttribute("aria-label",`${square}${piece ? `, ${pieceName(piece)}` : ", пусто"}`);
    if(piece) { const img = document.createElement("img"); img.src=pieceSrc(piece); img.className="piece"; img.alt=""; img.draggable=false; button.append(img); }
    if(col===0) { const rank=document.createElement("span");rank.className="coord rank";rank.textContent=square[1];button.append(rank); }
    if(row===7) { const file=document.createElement("span");file.className="coord file";file.textContent=square[0];button.append(file); }
    button.addEventListener("click", event => { if(event.detail===0) safely(chooseSquare(square)); });
    fragment.append(button);
  }
  $("board").replaceChildren(fragment);
  $("board").setAttribute("aria-label",`Шахматная доска, ${orientation==="w"?"белые":"чёрные"} снизу`);
  $("arrows").setAttribute("aria-label","Стрелки анализа");
  $("arrow-toggle").setAttribute("aria-pressed",String(showArrow));
  renderArrows();renderBadge();
}
function renderBadge() {
  const label=state.review?.moves[state.node]?.label,node=$("board-badge");
  node.hidden=!label;if(!label)return;
  const [x,y]=squareCenter(state.lastMove.slice(2,4));
  node.className=`badge board-badge ${label}`;node.textContent=LABELS[label][0];
  node.style.left=`${Math.min(95,x/8+4.2)}%`;node.style.top=`${Math.max(4.5,y/8-4.2)}%`;
}
function drawLine(from,to,color,user=false) {
  const [x1,y1]=squareCenter(from),[x2,y2]=squareCenter(to);
  const svg=document.createElementNS("http://www.w3.org/2000/svg",from===to?"circle":"line");
  if(from===to) { svg.setAttribute("cx",x1);svg.setAttribute("cy",y1);svg.setAttribute("r",43);svg.setAttribute("fill","none");svg.setAttribute("stroke-width",8); }
  else { const length=Math.hypot(x2-x1,y2-y1), offset=length>0?16/length:0; svg.setAttribute("x1",x1);svg.setAttribute("y1",y1);svg.setAttribute("x2",x2-(x2-x1)*offset);svg.setAttribute("y2",y2-(y2-y1)*offset);svg.setAttribute("stroke-width",user?14:12);svg.setAttribute("marker-end",`url(#arrow-${color})`);svg.setAttribute("stroke-linecap","round"); }
  svg.setAttribute("stroke",color==="mint"?"#247e61":"#dc8946");svg.setAttribute("opacity",user?.85:.72);$("arrow-lines").append(svg);
}
function renderArrows() { $("arrow-lines").replaceChildren(); const best=state?.analysis?.pv?.[0]?.uci;if(showArrow&&best)drawLine(best.slice(0,2),best.slice(2,4),"mint");for(const a of annotations)drawLine(a.from,a.to,"orange",true); }
async function chooseSquare(square) {
  if(busy||!state) return;
  if(selected) {
    const moves=state.legal.filter(move=>move.startsWith(selected+square));
    if(moves.length) {
      if(moves.length>1) { pendingPromotion={from:selected,to:square,revision:state.revision};openPromotion(moves);return; }
      await action({action:"move",move:moves[0]});return;
    }
  }
  const piece=state.pieces[square];
  selected=piece&&((state.turn==="w")===isWhite(piece))&&selected!==square?square:null;
  if(!selected)annotations=[];
  renderBoard();
}
function pointSquare(event) { const rect=$("board").getBoundingClientRect();const x=(event.clientX-rect.left)/rect.width,y=(event.clientY-rect.top)/rect.height; if(x<0||y<0||x>=1||y>=1)return null;return squareAt(Math.floor(y*8),Math.floor(x*8)); }
$("board").addEventListener("pointerdown", event=>{
  if(busy||!state||![0,2].includes(event.button))return;
  const square=pointSquare(event);if(!square)return;
  event.preventDefault();$("board").setPointerCapture(event.pointerId);
  drag={square,x:event.clientX,y:event.clientY,right:event.button===2,moved:false,pointer:event.pointerId};
});
$("board").addEventListener("pointermove", event=>{
  if(!drag)return;
  if(Math.hypot(event.clientX-drag.x,event.clientY-drag.y)>5)drag.moved=true;
  const piece=state.pieces[drag.square];
  if(drag.moved&&!drag.right&&piece&&((state.turn==="w")===isWhite(piece))) {
    if(!drag.ghost) { const img=document.createElement("img");img.src=pieceSrc(piece);img.className="drag-ghost";img.style.width=`${$("board").getBoundingClientRect().width/8}px`;document.body.append(img);drag.ghost=img;$("board").querySelector(`[data-square="${drag.square}"]`)?.classList.add("drag-source"); }
    drag.ghost.style.left=`${event.clientX-drag.ghost.width/2}px`;drag.ghost.style.top=`${event.clientY-drag.ghost.width/2}px`;
  }
});
$("board").addEventListener("pointerup", event=>{
  if(!drag)return;
  const original=drag,target=pointSquare(event);drag=null;original.ghost?.remove();
  $("board").querySelector(".drag-source")?.classList.remove("drag-source");
  if(original.right) { if(target) { const index=annotations.findIndex(a=>a.from===original.square&&a.to===target);if(index>=0)annotations.splice(index,1);else annotations.push({from:original.square,to:target});renderArrows(); } return; }
  if(!target)return;
  if(original.moved) { const piece=state.pieces[original.square];if(piece&&((state.turn==="w")===isWhite(piece))) { selected=original.square;safely(chooseSquare(target)); } }
  else safely(chooseSquare(target));
});
$("board").addEventListener("pointercancel",()=>{drag?.ghost?.remove();drag=null;renderBoard();});
$("board").addEventListener("contextmenu",event=>event.preventDefault());

function scoreText(info) {
  if(info?.mate!==undefined&&info.mate!==null) { if(info.mate===0&&info.winner) return info.winner==="w"?"1–0":"0–1";return `${info.mate<0?"−":""}M${Math.abs(info.mate)}`; }
  if(info?.cp===undefined||info.cp===null)return "—";
  if(Math.abs(info.cp)>=28872&&Math.abs(info.cp)<=29000)return info.cp>0?"TB+":"TB−";
  const value=info.cp/100;return `${value>0?"+":value<0?"−":""}${Math.abs(value).toFixed(2)}`;
}
function renderAnalysis() {
  const a=state.analysis||{},active=state.enabled||["review","terminal"].includes(a.status);
  $("engine-name").textContent=state.engine;
  $("analysis-toggle").setAttribute("aria-checked",String(state.enabled));
  $("engine-dot").style.background=active&&connected?"":"#73818a";
  const statuses={starting:"НАЧИНАЕМ",running:"АНАЛИЗ",paused:"ПАУЗА",waiting:"ОЖИДАНИЕ",terminal:"РЕЗУЛЬТАТ",review:"РАЗБОР",complete:"ГОТОВО",error:"ОШИБКА"};
  $("analysis-status").textContent=!connected?"НЕТ СВЯЗИ":!active?"ПАУЗА":statuses[a.status]||"АНАЛИЗ";
  $("analysis-status").classList.toggle("paused",!connected||!active);
  $("engine-subtitle").textContent=!connected?"Переподключение к серверу…":a.status==="review"?"Разбирает партию":!active?"Анализ на паузе":a.status==="terminal"?"Позиция завершена":a.status==="complete"?"Время на ход вышло":state.limits.think?`Думает до ${seconds(state.limits.think)}`:"Думает без лимита времени";
  $("score").textContent=scoreText(a);
  const whiteAdvantage=a.mate?Math.sign(a.mate)*10000:a.cp||0;
  $("assessment").textContent=a.mate!==null&&a.mate!==undefined?"Матовая позиция":a.cp===undefined||a.cp===null?"Ожидание оценки":Math.abs(a.cp)>=28872&&Math.abs(a.cp)<=29000?`Табличная победа ${a.cp>0?"белых":"чёрных"}`:Math.abs(whiteAdvantage)<35?"Примерное равенство":whiteAdvantage>0?"Перевес белых":"Перевес чёрных";
  $("depth").textContent=a.depth??"—";$("nps").textContent=a.nps?compact(a.nps):"—";$("nodes").textContent=compact(a.nodes||0);$("tbhits").textContent=number.format(a.tbhits||0);
  $("eval-fill").style.height=`${chance(a)}%`;document.querySelector(".evaluation").classList.toggle("flipped",orientation==="b");
  document.querySelector(".evaluation").setAttribute("aria-label",`Оценка за белых: ${scoreText(a)}`);
  const pv=$("pv");pv.replaceChildren();
  const lines=a.variations?.length?a.variations:a.pv?.length?[a]:[];
  pv.classList.toggle("multiple",lines.length>1);
  const requested=state.settings.MultiPV||1;
  fillSelect("threads",[1,2,3,4,6,8,12,16,24,32].filter(n=>n<=state.cpus),state.settings.Threads,n=>String(n));
  fillSelect("think",[1,3,5,10,30,60,300,0],state.limits.think,n=>n?n<60?seconds(n):`${decimal(n/60)} мин`:"без лимита");
  fillSelect("pv-count",[1,2,3,5,8],requested,n=>String(n));
  $("threads").disabled=!state.options.Threads;$("pv-count").disabled=!state.options.MultiPV;
  $("pv-title").textContent=requested>1?"ЛУЧШИЕ ВАРИАНТЫ":"ЛУЧШИЙ ВАРИАНТ";
  if(lines.length) {
    lines.forEach((line,rank)=>{
      const row=document.createElement("div");row.className="pv-row";
      if(lines.length>1){const score=document.createElement("strong");score.className="pv-score";score.textContent=scoreText(line);score.title=`Вариант ${rank+1}, глубина ${line.depth??a.depth??0}, оценка за белых`;row.append(score);}
      const continuation=document.createElement("div");continuation.className="pv-continuation";
      line.pv.forEach((move,index)=>{if(move.turn==="w"||index===0) {const num=document.createElement("span");num.className="pv-number";num.textContent=`${move.number}${move.turn==="w"?".":"…"} `;continuation.append(num);}const button=document.createElement("button");button.className="pv-move";button.textContent=move.san;button.title="Открыть продолжение до этого хода";button.onclick=()=>safely(action({action:"pv",moves:line.pv.slice(0,index+1).map(m=>m.uci)}));continuation.append(button);});
      row.append(continuation);pv.append(row);
    });
  } else {const span=document.createElement("span");span.className="muted";span.textContent=state.result?"В этой позиции партия завершена.":a.status==="review"?"Варианты появятся, когда разбор дойдёт до этой позиции.":active?"Движок ищет продолжение…":"Включи анализ, чтобы увидеть лучший ход.";pv.append(span);}
  $("play-best").disabled=!a.pv?.length;
  $("resource-label").textContent=[state.network,`хеш ${state.settings.Hash} МБ`].filter(Boolean).join(" · ");
  renderMatchWarning();
  showError("engine-error",state.error);
  if(a.node===state.node&&known(a))state.evaluations[state.node]=a;
  renderArrows();renderChart();
}

function fillSelect(id,values,current,text) {
  const select=$(id);if(document.activeElement===select&&select.value===String(current))return;
  if(!values.includes(current))values=[...values,current].sort((a,b)=>(a||Infinity)-(b||Infinity));
  if([...select.options].map(option=>option.value).join()!==values.join())select.replaceChildren(...values.map(value=>new Option(text(value),value)));
  select.value=String(current);
}
function renderMatchWarning() {
  const threads=state.settings.Threads,idle=!state.enabled&&state.review?.status!=="running";
  $("match-warning").hidden=!state.busy;
  $("match-text").textContent=threads>1?`Сейчас идёт матч движков. Анализ в ${threads} ${plural(threads,"поток","потока","потоков")} отнимает у него время, и матч может оборваться.`:idle?"Сейчас идёт матч движков, поэтому анализ на паузе. В 1 поток он матчу почти не мешает.":"Сейчас идёт матч движков. Анализ в 1 поток ему почти не мешает, но идёт медленнее обычного.";
  $("match-button").hidden=threads===1&&!idle;$("match-button").textContent=threads>1?"Считать в 1 поток":"Включить анализ";
}
function renderMoves() {
  const container=$("moves");
  const oldScroll=container.scrollTop;
  if(state.tree.length===1) {container.innerHTML='<div class="empty-state"><span class="empty-board">♘</span><strong>Исследуй позицию</strong><p>Сделай ход на доске или импортируй партию. Ответвления сохранятся как варианты.</p></div>';$("promote").disabled=true;return;}
  container.replaceChildren();
  const map=new Map(state.tree.map(n=>[n.id,n])), ancestors=new Set(state.path);
  function moveButton(node) { const button=document.createElement("button");button.className=`move-button${node.id===state.node?" current":ancestors.has(node.id)?" ancestor":""}`;button.textContent=node.san;const label=state.review?.moves[node.id]?.label;if(label){button.append(badge(label));button.title=LABELS[label][1];}button.dataset.node=node.id;button.onclick=()=>safely(action({action:"navigate",to:node.id}));if(node.id===state.node)button.setAttribute("aria-current","step");return button; }
  function variation(start) { const div=document.createElement("div");div.className="variation-line";const marker=document.createElement("span");marker.className="variation-start";marker.textContent="↳ ";div.append(marker);let node=start;while(node) {const n=document.createElement("span");n.className="move-number";n.textContent=`${Math.ceil(node.ply/2)}${node.ply%2?".":"…"}`;div.append(n,moveButton(node));const parent=map.get(node.parent);if(parent&&parent.children.length>1&&parent.children[0]===node.id)for(const id of parent.children.slice(1))div.append(variation(map.get(id)));node=node.children.length?map.get(node.children[0]):null;}return div; }
  let parent=map.get(0),node=parent.children.length?map.get(parent.children[0]):null,row=null;
  while(node) {
    if(node.ply%2===1||!row) {row=document.createElement("div");row.className="move-row";const n=document.createElement("span");n.className="move-number";n.textContent=`${Math.ceil(node.ply/2)}.`;row.append(n);if(node.ply%2===0){const blank=document.createElement("span");blank.className="move-button";blank.textContent="…";row.append(blank);}container.append(row);}
    row.append(moveButton(node));
    if(parent.children.length>1) {for(const id of parent.children.slice(1))container.append(variation(map.get(id)));row=null;}
    parent=node;node=node.children.length?map.get(node.children[0]):null;
  }
  container.scrollTop=oldScroll;
  const active=container.querySelector(".current");if(active){const rect=active.getBoundingClientRect(),outer=container.getBoundingClientRect();if(rect.top<outer.top)container.scrollTop+=rect.top-outer.top-6;else if(rect.bottom>outer.bottom)container.scrollTop+=rect.bottom-outer.bottom+6;}
  $("promote").disabled=state.node===0;
}
const CHART_MARKS = {brilliant:4.5,only:4,inaccuracy:3.5,mistake:4.5,blunder:5};
const svgNode = (tag,attributes) => { const node=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [name,value] of Object.entries(attributes))node.setAttribute(name,value);return node; };
function chartScale(line) { const svg=$("eval-chart"),width=svg.clientWidth||600,height=svg.clientHeight||96,last=Math.max(line.length-1,1);return {width,height,x:i=>7+i*(width-14)/last,y:value=>height-6-(height-12)*value/100,index:x=>Math.max(0,Math.min(line.length-1,Math.round((x-7)/(width-14)*last)))}; }
function renderChart() {
  const svg=$("eval-chart"),line=shownLine(),{width,height,x,y}=chartScale(line);
  const points=line.map((id,index)=>({id,index,score:scoreOf(id)})).filter(point=>point.score);
  svg.setAttribute("viewBox",`0 0 ${width} ${height}`);svg.replaceChildren();
  if(points.length) {
    const top=points.map(point=>`${x(point.index).toFixed(1)},${y(chance(point.score)).toFixed(1)}`),from=x(points[0].index),to=x(points.at(-1).index);
    svg.append(svgNode("path",{class:"chart-area",d:`M${from},${height}L${top.join("L")}L${to},${height}Z`}),svgNode("path",{class:"chart-line",d:`M${top.join("L")}`}));
  }
  svg.append(svgNode("path",{class:"chart-center",d:`M0 ${y(50)}H${width}`}));
  const at=x(state.path.length-1);svg.append(svgNode("line",{class:"chart-cursor",x1:at,x2:at,y1:0,y2:height}));
  for(const point of points) { const label=state.review?.moves[point.id]?.label;if(CHART_MARKS[label])svg.append(svgNode("circle",{class:`chart-mark ${label}`,cx:x(point.index),cy:y(chance(point.score)),r:CHART_MARKS[label]})); }
  const now=scoreOf(state.node);$("chart-caption").textContent=now?`${Math.round(chance(now))} %`:"";
}
function chartTip(event) {
  const line=shownLine(),svg=$("eval-chart"),{width,x,index}=chartScale(line),i=index(event.clientX-svg.getBoundingClientRect().left),id=line[i],score=scoreOf(id),tip=$("chart-tip");
  const node=state.tree.find(n=>n.id===id),label=state.review?.moves[id]?.label;
  tip.replaceChildren(el("strong","",score?`${Math.round(chance(score))} %  ${scoreText(score)}`:"нет оценки"),el("span","",`${i?`${moveNumber(node)} ${node.san}`:"Начало"}${label?` · ${LABELS[label][1].toLowerCase()}`:""}`));
  tip.hidden=false;tip.style.left=`${Math.max(0,Math.min(width-tip.offsetWidth,x(i)-tip.offsetWidth/2))}px`;
}
function renderVerdict() {
  const box=$("verdict"),review=state.review,move=review?.moves[state.node],node=state.tree.find(n=>n.id===state.node);
  box.hidden=!review;if(!review)return;
  box.replaceChildren();
  if(!move) { box.append(el("p","",state.node===0?"Листай ходы стрелками ← →: здесь появится оценка каждого.":review.line.includes(state.node)?"До этого хода разбор ещё не дошёл.":"Этот ход не из разобранной партии.")); return; }
  const text=el("div","verdict-text"),title=el("strong","",`${moveNumber(node)} ${node.san}: ${LABELS[move.label][1].toLowerCase()}`),lost=Math.round(move.loss);
  const notes={brilliant:"Лучший ход, хотя он отдаёт материал.",only:"Остальные ходы заметно хуже.",best:"Zenith сыграл бы так же.",book:"Известный дебютный ход.",forced:"Других ходов не было."};
  text.append(title,el("span","",notes[move.label]||(lost?`Шансы на выигрыш упали на ${lost} %.`:"Почти не хуже лучшего.")));
  box.append(badge(move.label),text);
  if(!notes[move.label]) {
    const button=el("button","quiet",`Лучше ${moveNumber(node)} ${move.best.san}`);button.title=`Показать лучший ход, оценка ${scoreText(move.best)}`;
    button.onclick=()=>safely(action({action:"pv",from:node.parent,moves:move.best.moves.slice(0,1)}));box.append(button);
  }
}
function nextLabelled(side,label) {
  const {line,moves}=state.review,found=line.filter(id=>moves[id]?.turn===side&&moves[id].label===label),here=line.indexOf(state.node);
  safely(action({action:"navigate",to:found.find(id=>line.indexOf(id)>here)??found[0]}));
}
function playerName(side) { const name=state.headers[side==="w"?"White":"Black"];return !name||name==="?"?(side==="w"?"Белые":"Чёрные"):name; }
function renderReview() {
  const review=state.review,line=mainline(),running=review?.status==="running",moves=line.length-1;
  const extended=review?.status==="done"&&line.length>review.line.length;
  $("review-opening").textContent=review?.opening||"";
  $("review-progress").hidden=!review||review.status==="done";
  if(review) { $("review-bar").max=review.total;$("review-bar").value=review.done;$("review-status").textContent=running?`Разобрано ${review.done} из ${review.total}, осталось около ${duration((review.total-review.done)*state.limits.review)}`:`Остановлено: разобрано ${review.done} из ${review.total}`; }
  $("review-note").hidden=Boolean(review)&&!extended;
  $("review-note").textContent=!moves?"Сыграй партию на доске или загрузи PGN: Zenith проверит каждый ход и посчитает точность.":extended?"В партии появились новые ходы.":`В партии ${moves} ${plural(moves,"полуход","полухода","полуходов")}. Разбор займёт около ${duration(line.length*state.limits.review)}.`;
  fillSelect("review-time",[.1,.3,.5,1,2,5,10],state.limits.review,seconds);
  const button=$("review-button");button.disabled=!moves;
  button.textContent=running?"Остановить":review?.status==="stopped"?"Продолжить":extended?"Разобрать новые":review?"Разобрать заново":"Разобрать партию";
  button.className=running||review?.status==="done"&&!extended?"quiet":"primary-button";
  $("review-again").hidden=review?.status!=="stopped";
  $("review-result").hidden=!review||!Object.keys(review.moves).length;
  if($("review-result").hidden)return;
  $("review-result").classList.toggle("partial",review.status!=="done");
  for(const [side,id] of [["w","white"],["b","black"]]) { $(`${id}-name`).textContent=playerName(side);$(`${id}-accuracy`).textContent=review[side].accuracy===null?"—":`${review[side].accuracy.toLocaleString("ru-RU",{minimumFractionDigits:1})} %`; }
  $("label-rows").replaceChildren(...Object.entries(LABELS).map(([label,[,name]])=>{
    const row=el("tr"),head=el("th");head.scope="row";head.append(badge(label),name);row.append(head);
    for(const side of ["w","b"]) { const cell=el("td"),count=review[side].counts[label];if(count){const jump=el("button","",String(count));jump.title="Показать следующий такой ход";jump.setAttribute("aria-label",`${name}, ${side==="w"?"белые":"чёрные"}: ${count}. Показать следующий`);jump.onclick=()=>nextLabelled(side,label);cell.append(jump);}else cell.textContent="0";row.append(cell); }
    return row;
  }));
}
function toggleReview(fresh=false) {
  if(!state)return;const review=state.review;
  if(review?.status==="running")return safely(action({action:"review",run:false}));
  const extended=review&&mainline().length>review.line.length;
  safely(action({action:"review",run:true,fresh:fresh||(review?.status==="done"&&!extended)}));
}
function render() {
  renderBoard();renderMoves();renderAnalysis();renderReview();renderVerdict();$("fen").value=state.fen;
  const black=playerName("b"),white=playerName("w");
  $("top-player").textContent=orientation==="w"?black:white;$("bottom-player").textContent=orientation==="w"?white:black;$("top-side").textContent=orientation==="w"?"ЧЁРНЫЕ":"БЕЛЫЕ";
  const topAvatar=document.querySelector(".player-strip .avatar"),bottomAvatar=document.querySelector(".bottom-player .avatar");topAvatar.className=`avatar ${orientation==="w"?"black":"white"}-avatar`;bottomAvatar.className=`avatar ${orientation==="w"?"white":"black"}-avatar`;
  topAvatar.textContent=orientation==="w"?"♟":"♙";bottomAvatar.textContent=orientation==="w"?"♙":"♟";
  $("turn-label").textContent=state.result?"":`Ход ${state.turn==="w"?"белых":"чёрных"}${state.check?" · шах":""}`;
  const labels={CHECKMATE:"Мат",STALEMATE:"Пат",INSUFFICIENT_MATERIAL:"Недостаточно материала",FIFTY_MOVES:"Правило 50 ходов",THREEFOLD_REPETITION:"Троекратное повторение",SEVENTYFIVE_MOVES:"Правило 75 ходов",FIVEFOLD_REPETITION:"Пятикратное повторение"};
  const ended=`${labels[state.termination]||"Партия завершена"} · ${state.result}`;if(state.result)$("turn-label").textContent=ended;
  $("game-result").hidden=!state.result;$("game-result").textContent=ended;
  const current=state.tree.find(n=>n.id===state.node);$("move-counter").textContent=state.node===0?"Начальная позиция":`Ход ${Math.ceil(current.ply/2)} · ${state.tree.length-1} в дереве`;
  $("previous").disabled=state.node===0;$("first").disabled=state.node===0;$("next").disabled=!current.children.length;$("last").disabled=!current.children.length;
  renderMaterial();
}
function renderMaterial() {const values={p:1,n:3,b:3,r:5,q:9,k:0};let white=0,black=0;for(const p of Object.values(state.pieces)){if(isWhite(p))white+=values[p.toLowerCase()];else black+=values[p];}const difference=white-black;$("top-material").textContent=(orientation==="w"?-difference:difference)>0?`+${Math.abs(difference)}`:"";$("bottom-material").textContent=(orientation==="w"?difference:-difference)>0?`+${Math.abs(difference)}`:"";}

function openPromotion(moves) {const container=$("promotion-choices");container.replaceChildren();for(const letter of ["q","r","b","n"]){const move=moves.find(m=>m.endsWith(letter));if(!move)continue;const button=document.createElement("button"),img=document.createElement("img");img.src=pieceSrc(state.turn==="w"?letter.toUpperCase():letter);img.alt=pieceNames[letter];button.title=pieceNames[letter];button.append(img);button.onclick=()=>{const revision=pendingPromotion?.revision;$("promotion-dialog").close();pendingPromotion=null;if(revision!==state.revision){toast("Позиция уже изменилась",true);return;}safely(action({action:"move",move}));};container.append(button);}$("promotion-dialog").showModal();}
function flip(){orientation=orientation==="w"?"b":"w";localStorage.setItem("zenith.orientation",orientation);if(state)render();}
function toggleAnalysis(){if(state)safely(action({action:"analysis",enabled:!state.enabled}));}
function openImport(kind="fen") {importKind=kind;$("import-dialog").showModal();setImportKind(kind);$("import-text").focus();}
function setImportKind(kind) {importKind=kind;$("tab-fen").classList.toggle("active",kind==="fen");$("tab-pgn").classList.toggle("active",kind==="pgn");$("import-label").textContent=kind==="fen"?"Описание позиции FEN":"Партия с вариантами PGN";$("import-text").placeholder=kind==="fen"?"Вставь FEN позиции…":"Вставь PGN партии…";$("pgn-file-label").hidden=$("import-review").hidden=kind!=="pgn";showError("import-error",null);}
const settingLabels={MultiPV:["Варианты","Сколько лучших ходов показывать. Больше вариантов — меньше глубина"],Threads:["Потоки","Больше потоков — быстрее анализ"],Hash:["Хеш-таблица, МБ","Память движка. Для долгого анализа ставь больше"],SyzygyPath:["Папка Syzygy","Локальные таблицы эндшпиля"],SyzygyProbeLimit:["Syzygy: максимум фигур"],SyzygyProbeDepth:["Syzygy: глубина пробы"],"Null Move Pruning":["Null move pruning"],"Selective Pruning":["Селективные отсечения"],"Search Enhancements":["Улучшения поиска"],"Modern Search":["Современный поиск"],"Singular Extensions":["Singular extensions","Эксперимент"],"SMP Voting":["Голосование SMP","Эксперимент"],"RFP Margin":["Запас RFP"],"Futility Margin":["Запас futility"],"NMP Base Reduction":["Базовое сокращение NMP"],"LMR Divisor":["Делитель LMR, в сотых"]};
const limitLabels={think:["Время на ход, с","Для позиции на доске. 0 — без лимита"],review:["Время разбора, с","На каждую позицию партии"]};
function settingRow(id,[title,note],input) {
  const row=el("div","setting-row"),label=el("label","",title);label.htmlFor=input.id=id;
  if(note)label.append(el("small","",note));
  row.append(label,input);return row;
}
function openSettings() {
  if(!state)return;
  const rows={};
  for(const [name,labels] of Object.entries(limitLabels)) { const input=el("input");input.type="number";input.step="0.1";input.min=name==="think"?0:.1;input.max=name==="think"?3600:60;input.required=true;input.value=state.limits[name];input.dataset.limit=name;rows[name]=settingRow(`limit-${name}`,labels,input); }
  for(const [name,schema] of Object.entries(state.options)) {
    const input=el("input"),labels=settingLabels[name]||[name];input.dataset.option=name;
    input.type=schema.type==="check"?"checkbox":schema.type==="spin"?"number":"text";
    if(schema.type==="check")input.checked=state.settings[name];else input.value=state.settings[name]??schema.default??"";
    if(schema.type==="spin"){input.min=schema.min;input.max=schema.max;input.required=true;}
    rows[name]=settingRow(`setting-${name.replaceAll(" ","-")}`,name==="Threads"?[labels[0],`${labels[1]}. У этого компьютера ${state.cpus}`]:labels,input);
  }
  const main=["Threads","think","review","MultiPV","Hash","SyzygyPath"];
  $("settings-fields").replaceChildren(...main.filter(name=>rows[name]).map(name=>rows[name]));
  $("advanced-fields").replaceChildren(...Object.keys(rows).filter(name=>!main.includes(name)).map(name=>rows[name]));
  showError("settings-error",null);$("settings-dialog").showModal();
}

$("flip").onclick=flip;$("analysis-toggle").onclick=toggleAnalysis;
// Held-down arrows arrive faster than answers: skip a step instead of reporting an error.
const go=(to)=>{if(state&&!busy)safely(action({action:"navigate",to}));};
for(const to of ["first","previous","next","last"])$(to).onclick=()=>go(to);
$("arrow-toggle").onclick=()=>{showArrow=!showArrow;localStorage.setItem("zenith.arrows",String(showArrow));$("arrow-toggle").setAttribute("aria-pressed",String(showArrow));renderArrows();};
$("play-best").onclick=()=>{const best=state?.analysis?.pv?.[0];if(best)safely(action({action:"move",move:best.uci}));};
for(const [id,change] of [["threads",value=>({settings:{Threads:value}})],["pv-count",value=>({settings:{MultiPV:value}})],["think",value=>({limits:{think:value}})],["review-time",value=>({limits:{review:value}})]])
  $(id).onchange=event=>{const value=Number(event.target.value);event.target.blur();safely(action({action:"settings",...change(value)}).finally(()=>{if(state)render();}));};
$("review-button").onclick=()=>toggleReview();$("review-again").onclick=()=>toggleReview(true);
$("match-button").onclick=()=>safely((async()=>{if(state.settings.Threads>1)await action({action:"settings",settings:{Threads:1}});if(!state.enabled)await action({action:"analysis",enabled:true});})());
$("eval-chart").onpointermove=event=>{if(state&&event.pointerType!=="touch")chartTip(event);};$("eval-chart").onpointerleave=()=>$("chart-tip").hidden=true;
let resized;addEventListener("resize",()=>{clearTimeout(resized);resized=setTimeout(()=>{if(state)renderChart();},120);});
$("promote").onclick=()=>safely(action({action:"promote"}));
$("import-button").onclick=()=>openImport();$("import-top").onclick=()=>openImport("pgn");$("tab-fen").onclick=()=>setImportKind("fen");$("tab-pgn").onclick=()=>setImportKind("pgn");
$("settings-button").onclick=openSettings;$("settings-top").onclick=openSettings;$("help-button").onclick=()=>$("help-dialog").showModal();
$("new-button").onclick=()=>{if(state.tree.length>1&&!confirm("Открыть новую доску? Для отдельного сохранения текущей партии сначала скачай PGN."))return;safely(action({action:"new"}));};
for(const button of document.querySelectorAll(".close-dialog"))button.onclick=()=>button.closest("dialog").close();
for(const dialog of document.querySelectorAll("dialog"))dialog.addEventListener("click",event=>{if(event.target===dialog){const rect=dialog.getBoundingClientRect();if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)dialog.close();}});
$("import-form").onsubmit=async event=>{event.preventDefault();const button=event.submitter;button.disabled=true;try{const text=$("import-text").value,kind=/^\s*([pnbrqk1-8]+\/){7}/i.test(text)?"fen":"pgn";await action({action:kind,text});$("import-dialog").close();$("import-text").value="";if(kind==="pgn"&&button.id==="import-review")await action({action:"review",run:true});else toast(kind==="fen"?"Позиция загружена":"Партия загружена");}catch(error){showError("import-error",error.message);}finally{button.disabled=false;}};
$("pgn-file").onchange=async event=>{const file=event.target.files[0];if(!file)return;if(file.size>512*1024){showError("import-error","Файл больше 512 КБ");return;}$("import-text").value=await file.text();};
$("settings-form").onsubmit=async event=>{event.preventDefault();const settings={},limits={};for(const input of $("settings-form").querySelectorAll("[data-option]"))settings[input.dataset.option]=input.type==="checkbox"?input.checked:input.type==="number"?Number(input.value):input.value;for(const input of $("settings-form").querySelectorAll("[data-limit]"))limits[input.dataset.limit]=Number(input.value);try{await action({action:"settings",settings,limits});$("settings-dialog").close();toast("Настройки применены");}catch(error){showError("settings-error",error.message);}};
$("clear-hash").onclick=async()=>{try{await action({action:"clear"});toast("Хеш и история поиска очищены");}catch(error){showError("settings-error",error.message);}};
$("copy-fen").onclick=async()=>{try{await navigator.clipboard.writeText(state.fen);toast("FEN скопирован");}catch{ $("fen").focus();$("fen").select();toast("FEN выделен — нажми Ctrl+C");}};
$("export-button").onclick=async()=>{try{const response=await fetch("/api/pgn");if(!response.ok)throw new Error("Не удалось скачать PGN");const blob=await response.blob(),url=URL.createObjectURL(blob),link=document.createElement("a");link.href=url;link.download="zenith-analysis.pgn";link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(error){toast(error.message,true);}};
$("eval-chart").onclick=event=>{if(!state)return;const line=shownLine();safely(action({action:"navigate",to:line[chartScale(line).index(event.clientX-$("eval-chart").getBoundingClientRect().left)]}));};
document.addEventListener("keydown",event=>{if(event.target.closest("input,textarea,select,[contenteditable=true]")||document.querySelector("dialog[open]")||(event.target.closest("button")&&event.key===" "))return;const key=event.key.toLowerCase();if(["arrowleft","arrowright","home","end"," ","f","a","?"].includes(key))event.preventDefault();if(key==="f")flip();else if(key===" ")toggleAnalysis();else if(key==="a")$("arrow-toggle").click();else if(key==="?")$("help-dialog").showModal();else{const to={arrowleft:"previous",arrowright:"next",home:"first",end:"last"}[key];if(to)go(to);}});

async function connect() {
  try {await refresh();source=new EventSource("/api/events");source.onopen=()=>{connected=true;if(state)renderAnalysis();};source.addEventListener("state",event=>{connected=true;updateState(JSON.parse(event.data));});source.addEventListener("analysis",event=>{const packet=JSON.parse(event.data);if(!state||packet.revision!==state.revision||packet.sequence<state.sequence)return;const reviewed="review" in packet;Object.assign(state,packet);if(reviewed){renderMoves();renderReview();renderVerdict();renderBadge();}renderAnalysis();});source.onerror=()=>{connected=false;if(state)renderAnalysis();};}
  catch(error){showError("engine-error",error.message+". Запусти start-analysis.cmd.");setTimeout(connect,2500);}
}
connect();
