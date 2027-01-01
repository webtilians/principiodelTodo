"""The host's rooms live under /memory to keep the existing sign-in cookie scoped. Invited players use
/roleplay, with no account: a random cookie of theirs is who they are and what opens their seat's room key."""
import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from html import escape as e
from urllib.parse import quote, urlencode

from . import remote_roleplay_forms as forms
from . import remote_roleplay_map_svg as tactical_svg
from . import remote_roleplay_random as sheets_at_random
from . import remote_roleplay_merp as merp
from . import remote_roleplay_play as play
from . import remote_roleplay_sheet as paper
from . import remote_roleplay_v20 as v20
from .remote_accounts import _HEADERS
from .remote_roleplay import UPLOAD_BYTES, Refused, Table, check, picture
from .remote_roleplay_library import KINDS, Library

PATH = "/memory/roleplay"
LOBBY_SCENE = "La partida aún no ha empezado. Cread vuestros personajes."
STATS = paper.STATS
GUEST = "/roleplay"
COOKIE = "rp_guest"
# A game lasts longer than the 15 minutes of the memory page. This session opens the tables only, and is counted
# from the last visit: an open table asks every few seconds, so it does not run out while someone plays.
SESSION = "roleplay-session"
SESSION_COOKIE = "infinito_roleplay"
SESSION_SECONDS = 12 * 3600
GUEST_SECONDS = 180 * 86400
STYLE = """
*{box-sizing:border-box}body{margin:0;color:#d9cfc1;background:#08060a;
background-image:radial-gradient(ellipse at top,#3a0b12,transparent 60%),radial-gradient(ellipse at bottom,#160a1c,transparent 55%);
font:17px/1.6 'Palatino Linotype','Book Antiqua',Palatino,Georgia,serif;min-height:100vh}
main{width:min(1060px,93%);margin:auto;padding:28px 0 70px}
nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav button{min-height:0;padding:8px 12px;font-size:15px}nav form{margin:0}
nav{border-bottom:1px solid #ffffff30;padding-bottom:18px;margin-bottom:32px}
a,summary,b,small{color:#c9a46a}a{text-decoration:none}a:hover{text-decoration:underline}
h1,h2,.story{font:normal clamp(30px,5vw,52px)/1.12 'Palatino Linotype','Book Antiqua',Palatino,Georgia,serif;margin:12px 0 26px}
h1,h2{font-variant:small-caps;letter-spacing:.08em;color:#e8dccb;text-shadow:0 0 14px #8b0f1f}
h2{font-size:26px}.story{white-space:pre-wrap;font-size:21px;line-height:1.65}
article,aside,details{background:#120d11f0;border:1px solid #4a1a22;border-radius:3px;box-shadow:inset 0 0 30px #0009,0 6px 18px #000a;
padding:clamp(16px,3vw,30px);margin-bottom:18px;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:minmax(0,1.9fr) minmax(260px,1fr);gap:20px}
select{width:100%;padding:12px;margin:5px 0 15px;border-radius:2px;border:1px solid #5a2a32;font:inherit;
color:inherit;background:#0b080c}
.face{width:64px;height:64px;border-radius:50%;object-fit:cover;border:2px solid #8e1f2c;background:#0b080c;
display:inline-flex;align-items:center;justify-content:center;font-size:26px;flex:none}
.who{display:flex;gap:12px;align-items:center}.who div{flex:1}
.stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(105px,1fr));gap:8px}.stats input,.stats select{margin:2px 0 8px}
[data-dice]{font-size:19px;color:#f0d9a8;margin-left:10px}
[data-budget]{display:block;white-space:pre-line;margin:8px 0}[data-problem]{color:#e8a0a0;margin:0 0 6px}
[data-guide]{position:sticky;bottom:0;z-index:2;max-height:38vh;overflow:auto;margin:14px 0;padding:12px;background:#120d11;border:1px solid #6e2430}
select[aria-invalid=true]{outline:2px solid #ff6b6b}@media(max-width:640px){[data-guide]{max-height:24vh;padding:8px}}.stats[hidden]{display:none}
input[type=file]{padding:8px}canvas{width:96px;height:96px;border-radius:50%;border:2px solid #8e1f2c}
.masters{display:flex;gap:10px;flex-wrap:wrap}
.board{touch-action:none;border-radius:8px;overflow:hidden;background:#1a1619;cursor:grab}
.board svg{display:block;width:100%;height:auto;max-height:70vh;user-select:none}
.tools{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 10px}.tools button{padding:6px 12px}
.tools input[type=range]{flex:1;min-width:120px;width:auto;margin:0;padding:0}
.picked{min-height:1.6em;margin:10px 0}.picked button{padding:6px 12px;margin:6px 8px 0 0}
.clock{color:#c9a46a;font-weight:700;margin:0 0 8px}.line{display:flex;gap:10px;align-items:flex-start;margin:10px 0}
.line p{margin:0}.bar{height:7px;border-radius:4px;background:#050405;overflow:hidden}.bar i{display:block;height:100%;background:#8fae8a}
.bar i.low{background:#c4202f}.vital{margin:10px 0}.options{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}
.total{font-size:2em;font-weight:700;color:#e0485a}
figure{margin:0 0 16px}figure img{display:block;width:100%;max-height:70vh;object-fit:contain;border-radius:8px}
figcaption{margin-top:6px;color:#c9a46a}
input,textarea,button{padding:12px;border-radius:2px;border:1px solid #5a2a32;font:inherit}
input[type=checkbox]{width:auto;margin-right:8px}
input,textarea{width:100%;margin:5px 0 15px;color:inherit;background:#0b080c}
textarea{resize:vertical;min-height:115px}button{background:#8e1f2c;color:#f1e6d6;font-weight:650}
button,summary{cursor:pointer}form{margin:12px 0}button:hover{background:#b02a38}
.ready{color:#8fae8a}.note{white-space:pre-wrap;border-left:3px solid #8e1f2c;padding-left:14px}
small{letter-spacing:.13em;text-transform:uppercase}aside p{border-bottom:1px solid #ffffff21;padding-bottom:9px}
.next{background:#22080d;border:2px solid #8e1f2c;border-radius:3px;padding:18px 22px;margin-bottom:22px}
.next h2{margin:0 0 8px}.next p{margin:8px 0}a.go{display:inline-block;background:#8e1f2c;color:#f1e6d6;
font-weight:650;padding:12px 18px;border-radius:2px}
.seat{border-bottom:1px solid #ffffff21;padding-bottom:10px;margin-bottom:12px}.seat p{border:0;margin:0;padding:0}
.seat form{display:inline-block;margin:8px 8px 0 0}.seat details{padding:8px;margin:8px 0 0}
#code p{font-size:12px;opacity:.6}
#log{max-height:320px;overflow-y:auto;white-space:pre-wrap;margin-bottom:10px}#log p{margin:0 0 8px}
@media(max-width:740px){.grid{display:flex;flex-direction:column}.grid.setup aside{order:-1}}
dialog #dados{display:none}dialog{width:min(760px,94vw);max-height:88vh;overflow-y:auto;background:#110c10;color:inherit;border:2px solid #8e1f2c;
border-radius:3px;padding:18px 22px}dialog::backdrop{background:#000a}dialog h2{margin:0}
.head{display:flex;gap:6px 18px;align-items:baseline;flex-wrap:wrap}.head h1{font-size:26px;margin:0}.head .clock{margin:0}
.strip{display:flex;gap:6px 14px;align-items:center;flex-wrap:wrap;background:#22080d;border:1px solid #8e1f2c;
border-radius:3px;padding:6px 14px;margin:8px 0}.strip .next{display:contents}.strip h2{font-size:19px;margin:0}
.strip p{margin:0}.strip a.go,.strip button{padding:4px 12px}.strip .next>div{display:flex;gap:6px 12px;align-items:center;flex-wrap:wrap}
.deck{display:flex;flex-direction:column;gap:12px}.col{display:flex;flex-direction:column;gap:10px;min-width:0}
.play article{margin:0;padding:14px 16px}.play .story{font-size:19px;line-height:1.55;margin:0}
.play textarea{min-height:56px;height:56px;margin:4px 0}.play .acting button{padding:7px 14px}.play form{margin:0}
.roster{display:flex;gap:10px;align-items:center;margin:6px 0}.roster .face{width:40px;height:40px;font-size:18px}
.roster b{flex:1}.dock{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 0}.dock button,.dock a.go{padding:8px 14px}
.dock .news::after{content:" ●";color:#ff3b4e}#gallery img{cursor:zoom-in}#viewer{width:auto;max-width:96vw}
#viewer img{display:block;max-width:100%;max-height:78vh;margin:auto}
@media(min-width:900px) and (min-height:560px){
body:has(.play) main{width:97%;max-width:1600px;height:100vh;padding:8px 0;display:flex;flex-direction:column}
body:has(.play) nav{margin:0 0 6px;padding-bottom:6px}
.play{flex:1;min-height:0;display:flex;flex-direction:column}
.deck{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1.25fr) minmax(210px,.6fr);
grid-template-rows:minmax(0,1fr)}
.deck.nomap{grid-template-columns:minmax(0,2fr) minmax(230px,.8fr)}
.col{min-height:0;overflow-y:auto}.reading{flex:1;min-height:120px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}
.reading>*{flex:none}.acting{flex:none;max-height:45%;overflow-y:auto}
.maps [data-map]{flex:1 0 100%;box-sizing:border-box;min-height:0;display:flex;flex-direction:column}.maps h2{font-size:19px;margin:0 0 6px}
.maps .board{flex:1;min-height:180px}.maps .board svg{height:100%;max-height:none}.maps small{display:none}
.maps .picked{margin:4px 0;min-height:0;max-height:30%;overflow-y:auto}.play figure img{max-height:30vh}}
"""
SCRIPT = """
const board=document.querySelector('[data-state]');
const log=document.querySelector('#log');
const talk=document.querySelector('#talk');
let shown=log ? log.dataset.chat : '';
function paint(lines){
  const sign=JSON.stringify(lines);
  if(!log || sign===shown) return;
  shown=sign;
  const chat=document.querySelector('[data-open="dlg-chat"]');
  if(chat && !document.querySelector('#dlg-chat').open) chat.classList.add('news');
  log.replaceChildren(...lines.map(line=>{
    const p=document.createElement('p'), who=document.createElement('b');
    who.textContent=line.who+': ';
    p.append(who,line.text);
    return p;
  }));
  log.scrollTop=log.scrollHeight;
}
const gallery=document.querySelector('#gallery');
function show(images){
  if(!gallery) return;
  const sign=images.map(i=>i.n).join();
  if(sign===gallery.dataset.shown) return;
  gallery.dataset.shown=sign;
  gallery.parentElement.hidden=!images.length && !gallery.parentElement.querySelector('form');
  gallery.replaceChildren(...images.slice().reverse().map(image=>{
    const figure=document.createElement('figure'), a=document.createElement('a');
    const img=document.createElement('img'), text=document.createElement('figcaption');
    const url=new URL(location.href);
    url.search=new URLSearchParams({id:url.searchParams.get('id'),image:image.n});
    a.href=img.src=url; a.target='_blank'; a.rel='noopener';
    img.alt=text.textContent=image.caption;
    a.append(img); figure.append(a,text);
    return figure;
  }));
}
async function poll(){
  const url=new URL(location.href);
  url.searchParams.set('status','1');
  const response=await fetch(url,{cache:'no-store'});
  if(response.redirected) return {expired:true};
  if(!response.ok) return null;
  const next=await response.json();
  paint(next.chat||[]);
  show(next.images||[]);
  redraw(next.maps||{});
  const grid=document.querySelector('[data-state]');
  if(grid && (next.rolls||'')!==grid.dataset.rolls){
    const typing=writingSheet || [...document.querySelectorAll('textarea,input[name=text]')]
      .some(el=>el.value!==el.defaultValue);
    if(!typing && !windowOpen()) refresh();
  }
  return next;
}
if(log) log.scrollTop=log.scrollHeight;
if(talk) talk.onsubmit=async ev=>{
  ev.preventDefault();
  const btn=talk.querySelector('button'), out=document.querySelector('#unsent');
  btn.disabled=true;
  try {
    const sent=await fetch(talk.action,{method:'POST',body:new URLSearchParams(new FormData(talk))});
    out.hidden=sent.ok && !signedOut(sent);
    if(sent.ok && !signedOut(sent)){ talk.elements.text.value=''; await poll(); }
  } catch { out.hidden=false; }
  btn.disabled=false;
};
// Sounds, made here so that nothing is downloaded: [frequency, start, length, loudness] of each note.
const tunes={
  ready:[[660,0,.16,.5],[880,.13,.32,.5]],
  turn:[[196,0,1.5,.9],[392,0,1.1,.5],[523,.2,.9,.5],[659,.4,.9,.5],[784,.6,1.1,.6]],
  all:[[523,0,.2,.6],[659,.16,.2,.6],[784,.32,.2,.6],[1047,.48,.6,.6]],
  roll:[[988,0,.09,.6],[740,.1,.09,.6],[988,.2,.09,.6],[740,.3,.25,.6]],
  expired:[[440,0,.3,.5],[330,.28,.6,.5]]};
const said={turn:'Nuevo turno',all:'Todos listos',roll:'Te toca tirar',ready:'Turno terminado',expired:'Sesión caducada'};
const bell=document.querySelector('#sound'), plainTitle=document.title;
let audio=null, quiet=false, ringing=0;
try { quiet=localStorage.getItem('rp-sound')==='off'; } catch {}
const label=()=>{
  if(!bell) return;
  bell.textContent=quiet ? '🔕 Sonido apagado' : audio && audio.state==='running' ? '🔔 Sonido encendido' : '🔔 Pulsa para oír los avisos';
  bell.setAttribute('aria-pressed',String(!quiet));
};
// Browsers keep a page silent until the person touches it.
const wake=async()=>{
  try {
    if(!audio){ audio=new AudioContext(); audio.onstatechange=label; }
    if(audio.state!=='running') await audio.resume();
  } catch {}
  label();
};
const ring=kind=>{
  if(document.hidden) document.title='🔔 '+said[kind]+' · '+plainTitle;
  if(quiet || !audio) return;
  if(audio.state!=='running') audio.resume().catch(()=>{});
  const from=audio.currentTime+.03;
  let end=0;
  for(const [pitch,start,length,loud] of tunes[kind]){
    const note=audio.createOscillator(), gain=audio.createGain();
    note.type='triangle';
    note.frequency.value=pitch;
    gain.gain.setValueAtTime(.0001,from+start);
    gain.gain.exponentialRampToValueAtTime(loud*.35,from+start+.015);
    gain.gain.exponentialRampToValueAtTime(.0001,from+start+length);
    note.connect(gain).connect(audio.destination);
    note.start(from+start);
    note.stop(from+start+length+.05);
    end=Math.max(end,start+length);
  }
  if(audio.state==='running') ringing=Date.now()+end*1000+100;
};
if(bell){
  bell.hidden=false;
  label();
  const first=ev=>{ if(!bell.contains(ev.target)) wake(); };
  for(const kind of ['pointerdown','keydown']) document.addEventListener(kind,first);
  bell.onclick=async()=>{
    const silent=!audio || audio.state!=='running';
    await wake();
    if(quiet || !silent) quiet=!quiet;
    try { localStorage.setItem('rp-sound',quiet ? 'off' : 'on'); } catch {}
    label();
    if(!quiet) ring('ready');
  };
  wake();
}
// Nobody is looking at a hidden page, and some browsers silence it again when it reloads: it waits to be seen.
let leaving=false;
const refresh=()=>{
  if(document.hidden || leaving || document.querySelector('#code')) return;
  leaving=true;
  setTimeout(()=>location.reload(),Math.max(0,ringing-Date.now()));
};
const heard=board && {turn:board.dataset.state+'/'+board.dataset.stage,asked:Number(bell?.dataset.asked||0),
  all:bell?.dataset.all==='1',expired:false,
  ready:new Set([...document.querySelectorAll('[data-player].ready')].map(el=>el.dataset.player))};
function react(next){
  if(next.expired){
    if(!heard.expired) ring('expired');
    heard.expired=true;
    return;
  }
  heard.expired=false;
  const turn=next.turn+'/'+(next.stage||''), asked=next.asked||0, mine=JSON.parse(bell?.dataset.mine||'[]');
  const ready=new Set(Object.keys(next.players).filter(name=>next.players[name]==='ready'));
  // The master can go on when everyone is done and no roll of this turn is missing.
  const all=!next.stage && next.ready && !next.owed;
  if(turn!==heard.turn) ring('turn');
  else if(asked>heard.asked) ring('roll');
  else if(all && !heard.all && bell?.dataset.gm) ring('all');
  else if([...ready].some(name=>!heard.ready.has(name) && !mine.includes(name))) ring('ready');
  Object.assign(heard,{turn,asked,all,ready});
}
let asking=false;
const tick=async()=>{
  if(asking || leaving) return;
  asking=true;
  try {
    const next=await poll();
    if(!next) return;
    react(next);
    const over=document.querySelector('#expired');
    if(over) over.hidden=!next.expired;
    if(next.expired) return;
    if(String(next.turn)!==board.dataset.state || (next.stage||'')!==board.dataset.stage){
      if(!windowOpen()) refresh();
      return;
    }
    const writing=writingSheet || [...document.querySelectorAll('textarea,input:not([type=hidden]):not([readonly])')]
      .some(el=>el.type==='file' ? el.files.length : el.type!=='range' && el.value!==el.defaultValue) || windowOpen();
    if(Object.keys(next.players).join('|')!==board.dataset.names){
      if(!writing) refresh();
      return;
    }
    const seen=[...document.querySelectorAll('[data-player]')].map(el=>el.className).join();
    const now=[...document.querySelectorAll('[data-player]')].map(el=>next.players[el.dataset.player]).join();
    if(seen!==now && !writing) return refresh();
    const labels={free:'Libre',playing:board.dataset.stage ? 'Creado' : 'Falta su acción',ready:'Listo'};
    document.querySelectorAll('[data-player]').forEach(el=>{
      const state=next.players[el.dataset.player];
      el.textContent=labels[state];
      el.className=state;
    });
    document.querySelector('#count').textContent=Object.values(next.players).filter(s=>s==='ready').length;
    document.querySelector('#ready').hidden=!next.ready;
    document.querySelectorAll('[data-free]').forEach(el=>el.hidden=next.players[el.dataset.free]!=='free');
  } catch {} finally { asking=false; }
};
if(board){
  // A hidden page's own timers slow down to one a minute; a worker's do not.
  const plain=()=>setInterval(tick,5000);
  try {
    const clock=new Worker(URL.createObjectURL(new Blob(['setInterval(()=>postMessage(0),5000)'])));
    clock.onmessage=tick;
    clock.onerror=plain;
  } catch { plain(); }
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden) return;
    document.title=plainTitle;
    tick();
  });
}
async function shrink(file){
  const image=await createImageBitmap(file), side=Math.min(image.width,image.height);
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=192;
  canvas.getContext('2d').drawImage(image,(image.width-side)/2,(image.height-side)/2,side,side,0,0,192,192);
  return canvas;
}
const pic=document.querySelector('input[data-picture]');
if(pic) pic.onchange=async()=>{
  const form=pic.closest('form'), hidden=form.querySelector('input[name=picture]');
  try {
    const image=await createImageBitmap(pic.files[0]), canvas=document.createElement('canvas');
    let data='';
    for(const edge of [1600,1280,1024,800,640]){
      const scale=Math.min(1,edge/Math.max(image.width,image.height));
      canvas.width=Math.round(image.width*scale);
      canvas.height=Math.round(image.height*scale);
      canvas.getContext('2d').drawImage(image,0,0,canvas.width,canvas.height);
      data=canvas.toDataURL('image/jpeg',0.75);
      if(data.length<195000) break;
    }
    hidden.value=data.length<195000 ? data : '';
    if(!hidden.value) alert('Esa imagen es demasiado compleja. Recórtala y prueba otra vez.');
  } catch { hidden.value=''; alert('No se ha podido leer esa imagen. Prueba con un JPG o PNG.'); }
};
document.querySelectorAll('input[data-avatar]').forEach(input=>{
  input.onchange=async()=>{
    const form=input.closest('form'), hidden=form.querySelector('input[name=avatar]');
    try {
      const canvas=await shrink(input.files[0]);
      hidden.value=canvas.toDataURL('image/jpeg',0.82);
      if(input.dataset.avatar==='now') return form.submit();
      const old=form.querySelector('canvas');
      if(old) old.remove();
      input.after(canvas);
    } catch { hidden.value=''; alert('No se ha podido leer esa imagen. Prueba con un JPG o PNG.'); }
  };
});
const game=document.querySelector('select[name="system"]');
if(game){
  const shelf=()=>{
    const vampire=/vampir/i.test(game.value);
    for(const group of document.querySelectorAll('select[name="book"] optgroup')){
      group.hidden=group.disabled=/vampir/i.test(group.label)!==vampire;
      if(group.disabled && group.querySelector('option:checked')) group.parentElement.value='';
    }
  };
  game.onchange=shelf;
  shelf();
}
let writingSheet=false;
// An expired session answers with the sign-in page and status 200: that is not a yes.
const signedOut=answer=>answer.status===403 || (answer.redirected && new URL(answer.url).pathname==='/memory');
for(const mark of document.querySelectorAll('[data-sheet]')){
  const sheet=mark.closest('form'), budget=sheet.querySelector('[data-budget]');
  const problem=sheet.querySelector('[data-problem]');
  // What is written survives a reload (the game starting, the phone closing the page). The dice are the server's.
  const draft='rp-draft-'+sheet.querySelector('input[name="rid"]').value;
  const fields=()=>[...sheet.elements].filter(el=>el.name && el.type!=='hidden' && el.type!=='file');
  const keep=()=>{ try {
    localStorage.setItem(draft,JSON.stringify(fields().map(el=>[el.name,el.type==='checkbox' ? el.checked : el.value])));
  } catch {} };
  try {
    for(const [name,value] of JSON.parse(localStorage.getItem(draft)||'[]')){
      const el=fields().find(x=>x.name===name);
      if(!el) continue;
      if(el.type==='checkbox') el.checked=value; else el.value=value;
      writingSheet=true;
    }
  } catch {}
  for(const el of sheet.querySelectorAll('[data-background]'))
    sheet.querySelector('[data-three="'+el.name+'"]').hidden=el.value!=='stat1';
  sheet.addEventListener('input',()=>{ writingSheet=true; keep(); });
  // Selects that share out the same things: taking what another one has swaps them.
  const swaps=[];
  for(const group of ['pa','ph','s_']){
    const boxes=fields().filter(el=>el.matches('select') && (group==='s_' ? el.name.startsWith(group)
      : new RegExp('^'+group+'[0-2]$').test(el.name)));
    const held=new Map(boxes.map(box=>[box,box.value]));
    swaps.push(held);
    for(const box of boxes) box.addEventListener('change',()=>{
      const other=box.value && boxes.find(x=>x!==box && x.value===box.value);
      if(other){ other.value=held.get(box); held.set(other,other.value); }
      held.set(box,box.value);
    });
  }
  const send=op=>{
    const data=new URLSearchParams(new FormData(sheet));
    if(op) data.set('op',op);
    if(op==='check') data.delete('avatar');
    return fetch(sheet.getAttribute('action')||location.href,{method:'POST',body:data});
  };
  let asked=0, changed=null, retry=0;
  const boxes=[...sheet.querySelectorAll('select')];
  const good=new Map(boxes.map(box=>[box,box.value]));  // the choices the server last answered for
  // Without the server's answer nothing more can be chosen: an unchecked form would take any number of points.
  const lock=()=>{ for(const box of boxes) for(const option of box.options) option.disabled=!option.selected; };
  const stop=(why,link)=>{
    for(const [box,value] of good) box.value=value;
    lock();
    keep();
    problem.textContent=why;
    if(link){
      const a=document.createElement('a');
      a.href='/memory'; a.target='_blank'; a.rel='noopener'; a.textContent=link;
      problem.append(' ',a);
    }
  };
  const over=()=>stop('Tu sesión ha caducado. Lo que has elegido está guardado: entra de nuevo y recarga esta página.','Entrar');
  const look=async()=>{
    const turn=++asked;
    clearTimeout(retry);
    let found=null, answer=null;
    try {
      answer=await send('check');
      if(answer.ok && !signedOut(answer)) found=await answer.json();
    } catch {}
    if(turn!==asked) return;
    if(!found){
      if(answer && signedOut(answer)) return over();
      stop('No se han podido comprobar los puntos. Reintentando…');
      retry=setTimeout(look,4000);
      return;
    }
    const closed=(box,option)=>{
      const top=found.limits[box.name], some=found.choices[box.name];
      return option.value!=='' && ((top!==undefined && !(Number(option.value)<=top))
        || (some!==undefined && !some.includes(option.value)));
    };
    // Two quick changes can both leave before the first answer: the one that no longer fits goes back.
    const last=changed;
    changed=null;
    if(last && last.value!==good.get(last) && last.selectedOptions[0] && closed(last,last.selectedOptions[0])){
      last.value=good.get(last);
      keep();
      return look();
    }
    for(const box of boxes){
      for(const option of box.options)  // never the chosen one: a disabled choice would not be sent
        option.disabled=!option.selected && closed(box,option);
      // A choice that stopped being allowed when another one changed is marked, not erased.
      const kept=box.selectedOptions[0];
      box.setAttribute('aria-invalid',String(!!kept && !(box.matches('[data-background]') && box.value) && closed(box,kept)));
      good.set(box,box.value);
    }
    budget.textContent=found.budget.join('\\n');
    problem.textContent=found.problem || '✓ La ficha cumple el manual.';
  };
  sheet.addEventListener('change',ev=>{
    writingSheet=true;
    keep();
    const name=ev.target.name||'';
    if(ev.target.matches('[data-background]'))
      sheet.querySelector('[data-three="'+name+'"]').hidden=ev.target.value!=='stat1';
    changed=ev.target.matches('select') ? ev.target : null;
    look();
  });
  for(const button of sheet.querySelectorAll('[data-throw]')) button.onclick=async()=>{
    const out=sheet.querySelector('[data-dice="'+button.dataset.throw+'"]');
    const data=new URLSearchParams(new FormData(sheet));
    data.set('op','throw'); data.set('group',button.dataset.throw); data.delete('avatar');
    button.disabled=true;
    writingSheet=true;
    const tumbling=setInterval(()=>{ out.textContent='🎲 '+(1+Math.floor(Math.random()*100)); },60);
    try {
      const answer=await fetch(sheet.getAttribute('action')||location.href,{method:'POST',body:data});
      await new Promise(done=>setTimeout(done,700));
      clearInterval(tumbling);
      if(answer.ok) out.textContent=(await answer.json()).shown;
      else {
        const page=new DOMParser().parseFromString(await answer.text(),'text/html');
        out.textContent=page.querySelector('p')?.textContent||'No se pudo tirar.';
      }
    } catch { clearInterval(tumbling); out.textContent='No se pudo tirar.'; }
    button.disabled=false;
    look();
  };
  lock();
  look();
  let byHand=writingSheet;
  sheet.addEventListener('change',()=>{ byHand=true; });
  sheet.querySelector('[data-random]').onclick=async ev=>{
    if(byHand && !confirm('¿Cambiar lo que has puesto por una ficha al azar? Los dados que ya has tirado se quedan.')) return;
    const button=ev.target;
    button.disabled=true;
    try {
      const answer=await send('random');
      if(signedOut(answer)) return over();
      if(!answer.ok){
        const page=new DOMParser().parseFromString(await answer.text(),'text/html');
        problem.textContent=page.querySelector('p')?.textContent||'No se pudo hacer la ficha.';
        return;
      }
      const made=await answer.json();
      for(const el of fields()){
        const value=made.fields[el.name];
        if(el.matches('select')){ if(value===undefined) el.selectedIndex=0; else el.value=value; }
        else if(el.type==='checkbox') el.checked=value==='yes';
        else if(value!==undefined && (!el.value || el.value===el.dataset.dealt)) el.value=el.dataset.dealt=value;
      }
      for(const el of sheet.querySelectorAll('[data-background]'))
        sheet.querySelector('[data-three="'+el.name+'"]').hidden=el.value!=='stat1';
      for(const out of sheet.querySelectorAll('[data-dice]')) out.textContent=made.dice[out.dataset.dice]||'';
      for(const held of swaps) for(const box of held.keys()) held.set(box,box.value);
      for(const box of boxes) good.set(box,box.value);
      lock();  // opens what was just chosen: a disabled option is not sent
      changed=null; writingSheet=true; byHand=false;
      keep();
      await look();
    } catch { problem.textContent='No se pudo hacer la ficha. Inténtalo de nuevo.'; }
    finally { button.disabled=false; }
  };
  sheet.querySelector('[data-clear]').onclick=()=>{
    if(!confirm('¿Borrar todo lo que has puesto en esta ficha? Los dados que ya has tirado se quedan.')) return;
    try { localStorage.removeItem(draft); } catch {}
    sheet.reset();
    location.reload();
  };
  sheet.onsubmit=async ev=>{
    ev.preventDefault();
    try {
      const answer=await send();
      if(signedOut(answer)) return over();
      if(answer.ok){
        try { localStorage.removeItem(draft); } catch {}
        return location.reload();
      }
      const page=new DOMParser().parseFromString(await answer.text(),'text/html');
      problem.textContent=page.querySelector('p')?.textContent||'No se pudo crear el personaje.';
    } catch { problem.textContent='No se pudo enviar. Inténtalo de nuevo.'; }
  };
}
const open=id=>{ const box=document.getElementById(id); if(box && !box.open) box.showModal(); };
const windowOpen=()=>!!document.querySelector('dialog[open]');
for(const btn of document.querySelectorAll('[data-open]')) btn.onclick=()=>{
  btn.classList.remove('news');
  open(btn.dataset.open);
  if(btn.dataset.open==='dlg-chat' && log) log.scrollTop=log.scrollHeight;
};
function reveal(hash){
  const target=hash.length>1 && document.getElementById(hash.slice(1));
  const box=target && target.closest('dialog');
  if(!box) return false;
  open(box.id);
  target.scrollIntoView();
  return true;
}
for(const a of document.querySelectorAll('a[href^="#"]')) a.onclick=ev=>{ if(reveal(a.hash)) ev.preventDefault(); };
reveal(location.hash);
const viewer=document.querySelector('#viewer');
if(viewer && gallery) gallery.addEventListener('click',ev=>{
  const img=ev.target.closest('img');
  if(!img) return;
  ev.preventDefault();
  viewer.querySelector('img').src=img.src;
  viewer.querySelector('img').alt=img.alt;
  open('viewer');
});
const boards=[...document.querySelectorAll('[data-map]')];
function redraw(versions){
  if(Object.keys(versions).some(id=>!boards.some(b=>b.dataset.map===id))){
    const typing=[...document.querySelectorAll('textarea,input[name=text]')].some(el=>el.value!==el.defaultValue);
    if(!typing && !windowOpen()) location.reload();
  }
  for(const board of boards){
    const now=versions[board.dataset.map];
    if(now && now!==Number(board.dataset.latest)) board.load(0);
  }
}
for(const board of boards){
  const stage=board.querySelector('.board'), slider=board.querySelector('input[type=range]');
  const out=board.querySelector('.picked'), title=board.querySelector('.when');
  let view=null, drag=null, moved=false, playing=null, picked=null;
  const drawing=()=>stage.querySelector('svg');
  const fit=box=>{ view=box; drawing().setAttribute('viewBox',box.join(' ')); };
  const whole=()=>fit(drawing().dataset.box.split(' ').map(Number));
  const zoom=factor=>fit([view[0]+view[2]*(1-factor)/2,view[1]+view[3]*(1-factor)/2,view[2]*factor,view[3]*factor]);
  board.load=async version=>{
    const url=new URL(location.href);
    url.searchParams.set('map',board.dataset.map);
    url.searchParams.set('v',version);
    const response=await fetch(url,{cache:'no-store'});
    if(!response.ok || response.redirected) return;
    const next=await response.json(), box=view;
    stage.innerHTML=next.svg;
    board.dataset.latest=next.latest;
    slider.max=next.latest;
    slider.value=slider.defaultValue=next.version;
    title.textContent=next.version===next.latest ? 'Ahora' : 'Turno '+next.turn+' · paso '+next.version;
    out.replaceChildren();
    if(box && version) fit(box); else whole();
  };
  board.querySelector('[data-zoom=in]').onclick=()=>zoom(0.75);
  board.querySelector('[data-zoom=out]').onclick=()=>zoom(1.33);
  board.querySelector('[data-zoom=all]').onclick=whole;
  slider.onchange=()=>board.load(Number(slider.value));
  board.querySelector('.play').onclick=async ev=>{
    const btn=ev.target;
    if(playing){ playing=null; btn.textContent='▶ Reproducir'; return; }
    const mine=playing={};
    btn.textContent='■ Parar';
    for(let v=1; v<=Number(slider.max) && playing===mine; v++){
      await board.load(v);
      await new Promise(done=>setTimeout(done,900));
    }
    if(playing===mine){ playing=null; btn.textContent='▶ Reproducir'; }
  };
  const spot=ev=>{
    const p=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(drawing().getScreenCTM().inverse());
    return [p.x/40,p.y/40];
  };
  const action=()=>document.querySelector('textarea[name=action]');
  const offer=(label,sentence)=>{
    if(!action()) return;
    const btn=document.createElement('button');
    btn.type='button'; btn.textContent=label;
    btn.onclick=()=>{
      const box=action();
      box.value=(box.value ? box.value.trimEnd()+' ' : '')+sentence;
      box.scrollIntoView({block:'center'});
    };
    out.append(btn);
  };
  const away=(x,y)=>{
    const own=[...drawing().querySelectorAll('g[data-character]')]
      .find(g=>board.dataset.mine.split('|').includes(g.dataset.character) && g.dataset.character);
    if(!own) return '';
    const metres=Math.hypot(x-own.dataset.x,y-own.dataset.y)*Number(drawing().dataset.square);
    return ' · a '+metres.toFixed(1)+' '+drawing().dataset.unit+' de '+own.dataset.name+' (en línea recta)';
  };
  stage.onpointerdown=ev=>{ drag=[ev.clientX,ev.clientY]; moved=false; picked=ev.target.closest('g.i'); };
  stage.onpointermove=ev=>{
    if(!drag) return;
    const dx=ev.clientX-drag[0], dy=ev.clientY-drag[1];
    if(!moved && Math.hypot(dx,dy)<6) return;
    moved=true;
    const scale=1/drawing().getScreenCTM().a;
    fit([view[0]-dx*scale,view[1]-dy*scale,view[2],view[3]]);
    drag=[ev.clientX,ev.clientY];
  };
  stage.onpointerleave=()=>drag=null;
  stage.onpointerup=ev=>{
    drag=null;
    if(moved) return;
    out.replaceChildren();
    drawing().querySelectorAll('.pick').forEach(el=>el.classList.remove('pick'));
    const [x,y]=spot(ev), where='la casilla ('+Math.floor(x)+', '+Math.floor(y)+') de «'+board.dataset.name+'»';
    const text=document.createElement('p');
    out.append(text);
    if(picked && !['zone','road','passage','forest','water'].includes(picked.dataset.type)){
      picked.querySelector('circle,rect,path')?.classList.add('pick');
      const name=picked.dataset.name || picked.dataset.type;
      text.textContent=picked.dataset.info+away(Number(picked.dataset.x),Number(picked.dataset.y));
      if(picked.dataset.type==='enemy' || picked.dataset.type==='creature') offer('Atacar','Ataco a '+name+'.');
      offer('Examinar','Examino '+name+'.');
      offer('Ir hasta aquí','Me acerco a '+name+'.');
      const who=picked.dataset.character;
      if(who && board.dataset.mine.split('|').includes(who)){
        const a=document.createElement('a'), url=new URL(location.href);
        url.search=new URLSearchParams({id:url.searchParams.get('id'),sheet:who});
        a.href=url; a.target='_blank'; a.rel='noopener'; a.textContent=' 📜 Ver ficha';
        text.append(a);
      }
    } else {
      text.textContent=(picked ? picked.dataset.info+' · ' : '')+'Casilla ('+Math.floor(x)+', '+Math.floor(y)+')'+away(x,y);
      offer('Moverme aquí','Me muevo a '+where+'.');
    }
  };
  stage.addEventListener('wheel',ev=>{
    if(!ev.ctrlKey) return;
    ev.preventDefault();
    zoom(ev.deltaY<0 ? 0.85 : 1.18);
  },{passive:false});
  whole();
}
for(const btn of document.querySelectorAll('[data-say]')){
  if(!document.querySelector('textarea[name=action]')){ btn.disabled=true; continue; }
  btn.onclick=()=>{
    const box=document.querySelector('textarea[name=action]');
    box.value=(box.value ? box.value.trimEnd()+' ' : '')+btn.dataset.say;
    box.scrollIntoView({block:'center'});
  };
}
const invite=document.querySelector('#public');
if(invite) invite.value=location.origin+'/roleplay#'+invite.dataset.code;
const link=document.querySelector('#link');
if(link) link.value=location.origin+'/roleplay#'+link.dataset.code;
document.querySelectorAll('[data-copy]').forEach(btn=>{
  btn.hidden=false;
  btn.onclick=async()=>{
    const from=document.querySelector(btn.dataset.copy);
    try { await navigator.clipboard.writeText(from.value); btn.textContent='✓ Copiado'; }
    catch { from.select(); btn.textContent='Selecciona y copia el texto'; }
  };
});
document.querySelectorAll('[data-share]').forEach(btn=>{
  if(!navigator.share) return;
  btn.hidden=false;
  btn.onclick=()=>navigator.share({title:'Partida de rol',url:document.querySelector(btn.dataset.share).value})
    .catch(()=>{});
});
const invited=document.querySelector('[data-guest] input[name=code]');
if(invited && location.hash){
  invited.value=location.hash.slice(1);
  history.replaceState(null,'',location.pathname+location.search);
}
"""


def master(phrase):
    """Hand the request to the host's own AI: the server cannot wake it, so the page opens it with the text."""
    text = quote(phrase)
    out = (f'<textarea id="phrase" readonly>{e(phrase)}</textarea><p class="masters">'
           f'<a class="go" target="_blank" rel="noopener noreferrer" href="https://claude.ai/new?q={text}">'
           'Abrir en Claude</a>'
           f'<a class="go" target="_blank" rel="noopener noreferrer" href="https://chatgpt.com/?q={text}">'
           'Abrir en ChatGPT</a><button type="button" hidden data-copy="#phrase">Copiar</button></p>'
           'Pulsa enviar allí. La IA necesita tener conectado INFINITO.')
    return out


def next_step(r, rid, start):
    """One box that says what this person does now."""
    players, mine = r["players"], r["mine"]
    free = [n for n, state in players.items() if state == "free"]
    due = next((n for n in mine if n not in r["actions"]), None)
    waiting = ", ".join(n for n, state in players.items() if state != "ready" and n not in mine)
    table = f'la mesa «{r["title"]}» (id {rid}) de INFINITO Roleplay'
    if not r["started"]:
        if not mine:
            title, text = "Crea tu personaje", ('Rellena tu ficha más abajo.<p><a class="go" href="#new">'
                                                'Crear personaje</a></p>')
        elif r["gm"]:
            title, text = "¿Estáis todos?", (f'Hay {len(players)} personaje(s). Cuando estén todos, comienza.{start}')
        else:
            title, text = "Personaje listo", "Esperando a que quien organiza comience la partida."
    elif r["opening"]:
        if r["gm"]:
            title, text = "Llama al máster", master(
                f"Eres el máster de {table}. Léela con rp_get_context, consulta sus libros con rp_library y "
                "rp_page, completa en las fichas lo que falte según las reglas y publica la escena inicial con "
                "rp_resolve_turn. Cuando la historia llegue a un mapa o ilustración, enséñalo con rp_show_image.")
        else:
            title, text = "La partida empieza", "El máster está preparando la primera escena."
    elif r["gm"] and not mine and free:
        title, text = "Empieza aquí", ("En «Jugadores», pulsa <b>Lo juego yo</b> en tu personaje e <b>Invitar a un "
                                       "amigo</b> en los demás.")
    elif any("dice" not in x and x["turn"] == r["turn"] and x["character"] in mine for x in r["rolls"]):
        title, text = "Te toca tirar", 'El máster pide una tirada.<p><a class="go" href="#dados">Ver la tirada</a></p>'
    elif r["ready"]:
        if not r["gm"]:
            title, text = "Todos listos", "El máster está resolviendo el turno. Esta página se actualiza sola."
        else:
            title, text = "Todos listos: avisa al máster", master(
                f"Ya hemos acabado. Lee {table} y resuelve el turno. Si la escena tiene un mapa o una ilustración "
                "en los libros, enséñalo con rp_show_image.")
    elif due:
        title, text = "Te toca", f'Escribe qué hace {e(due)} y confirma.<p><a class="go" href="#act">Escribir</a></p>'
    elif not mine:
        title, text = "Elige personaje", 'Juega uno libre o <a href="#new">crea el tuyo</a>.'
    elif r["gm"] and free:
        title, text = "Faltan jugadores", f'Invita a alguien para {e(", ".join(free))} en «Jugadores».'
    else:
        title, text = "Hecho", f'Esperando a {e(waiting or "los demás")}. Esta página se actualiza sola.'
    return f'<div class="next"><h2>{title}</h2><div>{text}</div></div>'


def rolls_asked(r):
    """How many rolls of this turn the member's own characters still owe."""
    return sum("dice" not in x and x["turn"] == r["turn"] and x["character"] in r["mine"] for x in r["rolls"])


def sound(r):
    """The switch of the sounds, with what the page needs to know whom to warn. The script shows it."""
    playing = r["started"] and not r["opening"]
    return (f'<button type="button" id="sound" hidden data-mine="{e(json.dumps(r["mine"], ensure_ascii=False))}" '
            f'data-asked="{rolls_asked(r)}"' + (' data-gm="1"' if r["gm"] else "")
            + (' data-all="1"' if playing and r["ready"] and not r["owed"] else "") + '></button>')


def seen_rolls(rolls):
    return ",".join(f'{x["turn"]}:{x["id"]}:{int("dice" in x)}' for x in rolls)


def scene_extras(frame, face, unit="PV"):
    """What the scene shows besides its text: who speaks, health, objectives and suggested actions."""
    out = "".join(f'<div class="line">{face(row["who"])}<p><b>{e(row["who"])}</b><br>—{e(row["line"])}</p></div>'
                  for row in frame.get("dialogue", []))
    for row in frame.get("vitals", []):
        share = max(0, min(100, round(100 * row["hp"] / row["hp_max"])))
        out += (f'<div class="vital"><p class="row"><b>{e(row["name"])}</b><span>{row["hp"]}/{row["hp_max"]} {unit}'
                f'{" · " + e(row["status"]) if row.get("status") else ""}</span></p><div class="bar">'
                f'<i class="{"low" if share <= 25 else ""}" style="width:{share}%"></i></div></div>')
    if frame.get("objectives"):
        out += "<p><b>Objetivos</b></p><ul>" + "".join(f"<li>{e(x)}</li>" for x in frame["objectives"]) + "</ul>"
    if frame.get("options"):
        out += ('<div class="options">' + "".join(
            f'<button type="button" data-say="{e(x)}">{e(x)}</button>' for x in frame["options"]) + "</div>"
                "<small>Son sugerencias: puedes escribir cualquier otra cosa.</small>")
    return f"<article>{out}</article>" if out else ""


def health(r):
    return "de salud" if play.vampire(r["system"]) else "PV"


def dice_section(r, form):
    out = ""
    for x in reversed(r["rolls"]):
        who = x["character"] or "Máster"
        parts = " · ".join(f'{e(m["label"])} {m["value"]:+d}' for m in x["modifiers"]) or "Sin modificadores"
        rows = ""
        for title, key in (("Dado sin modificar", "natural"), ("Resultado", "bands")):
            for band in x[key]:
                low, high = band.get("min"), band.get("max")
                span = f"{low}–{high}" if low is not None and high is not None else (
                    f"{low} o más" if low is not None else f"hasta {high}")
                rows += f'<li>{title} {span}: {e(band["label"])}</li>'
        kind = f'{x["count"] if x["count"] > 1 else ""}D{x["die"]}' + (" abierta" if x["open"] != "none" else "")
        if "difficulty" in x:
            kind = (f'{x["count"]}D10 · dificultad {x["difficulty"]}' + (" · especialidad" if x["specialty"] else "")
                    + (" · voluntad" if x["willpower"] else ""))
            parts = " · ".join(f'{e(m["label"])} {m["value"]:+d} dados' for m in x["modifiers"]) or "Sin modificadores"
        head = f'<p><b>{e(who)} — {e(x["label"])}</b> <small>Turno {x["turn"]} · {kind}</small></p><p>{parts}</p>'
        if "dice" in x:
            body = (f'<p><span class="total">{x["total"]}</span> · dados {", ".join(map(str, x["dice"]))}</p>'
                    + (f'<p class="ready">{e(x["outcome"])}</p>' if x["outcome"] else ""))
        else:
            body = (f"<ul>{rows}</ul>" if rows else "")
            if x["turn"] == r["turn"] and x["character"] in r["mine"]:
                body += form("roll", "<button>🎲 Tirar</button>", x["id"])
            else:
                body += "<p>Esperando la tirada.</p>"
        out += f'<article class="roll">{head}{body}</article>'
    return f'<h2 id="dados">Tiradas</h2>{out}' if out else ""


def figures(rid, images):
    def one(image):
        url = e("?" + urlencode({"id": rid, "image": image["n"]}))
        return (f'<figure><a href="{url}" target="_blank" rel="noopener"><img src="{url}" alt="{e(image["caption"])}">'
                f'</a><figcaption>{e(image["caption"])}</figcaption></figure>')
    return "".join(one(image) for image in reversed(images))


def maps_section(table, rid, r, master):
    mine = e("|".join(r["mine"]))
    out = ""
    for entry in table.maps(rid, master=master):
        seen, _ = table.map(rid, entry["map_id"], master=master and r["gm"])
        out += (f'<article data-map="{e(entry["map_id"])}" data-name="{e(seen["name"])}" data-mine="{mine}" '
                f'data-latest="{seen["latest"]}"><h2>🗺️ {e(seen["name"])}</h2><div class="tools">'
                '<button type="button" data-zoom="in">+</button><button type="button" data-zoom="out">−</button>'
                '<button type="button" data-zoom="all">Todo</button><button type="button" class="play">▶ Reproducir'
                f'</button><input type="range" min="1" max="{seen["latest"]}" value="{seen["version"]}" '
                'aria-label="Historial del mapa"><span class="when">Ahora</span></div>'
                f'<div class="board">{tactical_svg.svg(seen)}</div><div class="picked"></div>'
                '<small>Toca el mapa para medir y preparar tu acción. Solo el máster mueve las fichas.</small>'
                '</article>')
    if r["gm"] and r["maps"]:
        other = "?id=" + rid + ("" if master else "&master=1")
        label = "Volver a la vista de mi personaje" if master else "Ver los mapas completos como máster (spoilers)"
        out += f'<p><a href="{e(other)}">{label}</a></p>'
    return out


def rules_of(system):
    return v20 if play.vampire(system) else merp


def character_form(form, system="", rolls=None):
    return forms.vampire_form(form, rolls) if play.vampire(system) else forms.merp_form(form, rolls)


def window(key, title, inner):
    return (f'<dialog id="{key}"><div class="row"><h2>{title}</h2><form method="dialog"><button>Cerrar</button></form>'
            f'</div>{inner}</dialog>')


def dashboard(state, head, strip, reading, acting, maps, roster, gallery, windows, links):
    """The running game: one screen on a laptop, a column on a phone. Everything else opens in a window."""
    buttons = "".join(f'<button type="button" data-open="{key}">{label}</button>' for key, label, _, _ in windows)
    out = f'<div class="play" {state}><div class="head">{head}</div>{strip}'
    out += f'<div class="deck{"" if maps else " nomap"}"><section class="col"><div class="reading">{reading}</div>'
    out += f'<div class="acting">{acting}</div></section>'
    if maps:
        out += f'<section class="col maps">{maps}</section>'
    out += f'<section class="col">{roster}{gallery}</section></div><div class="dock">{buttons}{links}</div>'
    out += "".join(window(key, title, inner) for key, _, title, inner in windows)
    return out + '<dialog id="viewer"><img alt=""><form method="dialog"><button>Cerrar</button></form></dialog></div>'


def page(csrf, table, rid, code=None, path=PATH, invited="", master=False):
    guest = path == GUEST

    def form(op, body, name="", room=None):
        return (f'<form method="post" action="{path}"><input type="hidden" name="csrf" value="{e(csrf)}">'
                f'<input type="hidden" name="op" value="{op}"><input type="hidden" name="rid" value="{e(room or rid)}">'
                f'<input type="hidden" name="seat" value="{e(name)}">{body}</form>')

    def removal(room=None):
        return ('<details><summary>Borrar partida</summary>' + form(
            "delete", '<p>Se borran escenas, personajes, chat e imágenes para todos. Tus libros se quedan. '
                      'No se puede deshacer.</p><label><input type="checkbox" name="sure" value="yes" required> '
                      'Quiero borrarla</label><button>Borrar definitivamente</button>', room=room) + '</details>')

    links = (f'<a href="{PATH}">Dirijo una partida</a>' if guest else
             f'<a href="{PATH}/library">Biblioteca PDF</a><a href="/memory">Mi memoria ↗</a>')
    if not guest:
        links += (f'<form method="post" action="{path}"><input type="hidden" name="csrf" value="{e(csrf)}">'
                  '<input type="hidden" name="op" value="signout"><button>Cerrar sesión</button></form>')
    header = f'<nav><a href="{path}">∞　INFINITO　/　Roleplay</a>{links}</nav>'
    if not rid:
        links = "".join(f'<article><div class="row"><a href="?id={r["id"]}">{e(r["title"])}</a>'
                        f'<span>Turno {r["turn"]} · {"Listo" if r["ready"] else "Abierto"}</span></div>'
                        + (removal(r["id"]) if r["gm"] and not guest else "") + '</article>'
                        for r in table.listing())
        join = form("join", '<label>Código de invitación<input required name="code" autocomplete="off"></label>'
                            '<button>Entrar en la mesa</button>')
        if guest:
            return (header + '<h1>Juega sin cuenta</h1>' + links + f'<article data-guest><h2>Unirme</h2>{join}'
                    '<p>Pide al máster tu enlace o código. Tu puesto queda guardado en este navegador: no borres '
                    'sus cookies hasta acabar la partida.</p></article>')
        shelf = {}
        for b in sorted(Library(table).catalog(), key=lambda b: b["title"].casefold()):
            if b["kind"] in KINDS[:2]:
                game = play.VAMPIRE if play.vampire(b["system"]) else b["system"]
                shelf.setdefault(game, []).append(f'<option value="{b["id"]}">{e(b["title"])}</option>')
        books = "".join(f'<optgroup label="{e(game)}">{"".join(found)}</optgroup>'
                        for game, found in sorted(shelf.items()))
        games = "".join(f"<option>{e(x)}</option>" for x in play.SYSTEMS)
        create = form("create", f"""
        <label>Juego<select name="system">{games}</select></label>
        <label>Aventura<select name="book"><option value="">Sin aventura: la inventa el máster</option>
        {books}</select></label>
        <label>Nombre de la partida (si lo dejas vacío, el de la aventura)<input name="title" maxlength="100"></label>
        <button>Crear partida</button>""")
        return (header + '<h1>Mis partidas</h1>' + links + '<div class="grid"><article><h2>Nueva partida</h2>'
                + create + f'<p><a href="{PATH}/library">Añadir aventuras en PDF →</a></p></article>'
                '<aside><h2>Unirme</h2>' + join + '</aside></div>')

    r = table.view(rid)
    players = r["players"]
    count = list(players.values()).count("ready")
    status = {"free": "Libre", "playing": "Falta su acción", "ready": "Listo"}
    if not r["started"] or r["opening"]:
        status["playing"] = "Creado"
        side = f'<aside><small>Jugadores · {len(players)}<span id="count" hidden></span></small>'
    else:
        side = f'<aside><small>Jugadores · <span id="count">{count}</span>/{len(players)} listos</small>'
    if not guest:
        side += ('<p hidden id="expired">Sesión caducada. <a target="_blank" rel="noopener" href="/memory">Entrar de '
                 'nuevo</a> y actualizar la mesa antes de enviar.</p>')
    for n, state in players.items():
        you = " (tú)" if n in r["mine"] else ""
        if n in r["avatars"]:
            query = e(urlencode({"id": rid, "avatar": n, "v": r["avatars"][n]}))
            face = f'<img class="face" alt="" src="?{query}">'
        else:
            face = f'<span class="face">{e(n[:1].upper())}</span>'
        side += (f'<div class="seat"><div class="who">{face}<div><p class="row"><b>{e(n)}{you}</b> '
                 f'<span data-player="{e(n)}" class="{state}">{status[state]}</span></p>'
                 f'<small>{e(r["about"].get(n, ""))}</small></div></div>')
        if n in r["mine"]:
            side += ('<details><summary>Cambiar avatar</summary>' + form(
                "avatar", '<input type="file" accept="image/*" data-avatar="now"><input type="hidden" name="avatar">', n)
                + '</details>')
            if not r["started"]:
                side += ('<details><summary>Rehacer personaje</summary>'
                         + form("unmake", '<button>Borrar y crear de nuevo</button>', n) + '</details>')
        if state == "free" and not r["mine"] and not r["gm"]:
            side += f'<div data-free="{e(n)}">' + form("take", '<button>Jugar con este</button>', n) + '</div>'
        if state == "free" and r["gm"]:
            side += f'<div data-free="{e(n)}">'
            side += form("claim", '<button>Lo juego yo</button>', n)
            side += form("invite", '<button>Invitar a un amigo</button>', n)
            side += '</div>'
        elif state != "free" and r["gm"]:
            side += ('<details><summary>Quitar jugador</summary>'
                     + form("release", f'<button>Dejar libre a {e(n)}</button>', n) + '</details>')
        side += '</div>'
    side += '<div id="ready"' + ('' if r["ready"] else ' hidden') + '><strong class="ready">Todos preparados</strong>'
    side += ('<p>Dile al máster «Ya hemos acabado».</p>' if r["gm"] else '<p>Esperando al máster.</p>') + '</div>'
    if not players:
        side += '<p>Todavía no hay personajes.</p>'
    if r["gm"]:
        side += f'<p><a href="{PATH}/library?room={rid}">📚 Libros de la aventura (PDF) →</a></p>'
    side += f'<a href="?id={rid}">Actualizar</a></aside>'

    def notes(data):
        return "".join(f'<p class="note">{e(n)} · {e(note)}</p>' for n, note in data.items())

    turn = r["turn"]
    if code:
        top = (f'<div class="next" id="code">Invitación para {e(invited)}: envía este enlace a una persona. Caduca en '
               f'24 horas.<p>{e(code)}</p><input id="link" readonly data-code="{e(code)}">'
               '<button type="button" hidden data-copy="#link">Copiar enlace</button> '
               f'<button type="button" hidden data-share="#link">Compartir…</button> <a href="?id={rid}">Ya está enviado</a></div>')
    else:
        start = form("start", '<button>▶ Comenzar partida</button>') if r["gm"] else ""
        top = next_step(r, rid, start)
    invite = ""
    if r["gm"] and r["link"]:
        invite = (f'<article><h2>Enlace para tus jugadores</h2><p>Quien lo abra entra en la mesa y crea su personaje. '
                f'No necesita cuenta.</p><input id="public" readonly data-code="{e(r["link"])}">'
                '<button type="button" hidden data-copy="#public">Copiar enlace</button> '
                '<button type="button" hidden data-share="#public">Compartir…</button>'
                '<details><summary>Cambiar o cerrar el enlace</summary>'
                + form("share", '<button>Crear un enlace nuevo</button>') + form("unshare", '<button>Cerrar</button>')
                + '</details></article>')
    elif r["gm"]:
        invite = form("share", '<button>Crear enlace para jugadores</button>')
    stage = "lobby" if not r["started"] else "opening" if r["opening"] else ""
    if stage:
        top += invite
    setup = " setup" if not r["started"] or (r["gm"] and "free" in players.values()) else ""

    def face(name):
        if name in r["avatars"]:
            query = e(urlencode({"id": rid, "avatar": name, "v": r["avatars"][name]}))
            return f'<img class="face" alt="" src="?{query}">'
        return f'<span class="face">{e(name[:1].upper())}</span>'

    clock = f'<p class="clock">🕯️ {e(r["frame"]["clock"])}</p>' if r["frame"].get("clock") else ""
    said = [{k: line[k] for k in ("who", "text")} for line in r["chat"]]
    lines = "".join(f'<p><b>{e(line["who"])}: </b>{e(line["text"])}</p>' for line in said)
    chat = (f'<div id="log" data-chat="{e(json.dumps(said, ensure_ascii=False, separators=(",", ":")))}">'
             f'{lines}</div><form id="talk" method="post" action="{path}">'
             f'<input type="hidden" name="csrf" value="{e(csrf)}"><input type="hidden" name="op" value="say">'
             f'<input type="hidden" name="rid" value="{e(rid)}">'
             '<input name="text" required maxlength="500" autocomplete="off" aria-label="Mensaje" '
             'placeholder="Poneos de acuerdo antes de confirmar"><button>Enviar</button></form>'
             '<p hidden id="unsent">No se ha enviado. Actualiza la página y prueba otra vez.</p>'
             '<small>Lo ven los jugadores. El máster no lo recibe.</small>')
    marks = (f'data-state="{turn}" data-stage="{stage}" data-names="{e("|".join(players))}" '
             f'data-rolls="{e(seen_rolls(r["rolls"]))}"')
    manage = ""
    if r["gm"]:
        manage = '<h3>Imágenes</h3>' + form(
            "picture", '<label>Mapa o ilustración<input type="file" accept="image/*" required data-picture></label>'
                       '<input type="hidden" name="picture">'
                       '<label>Pie de foto<input name="caption" required maxlength="200"></label>'
                       '<button>Mostrar a todos</button>')
        manage += "".join(form("unpicture", f'<button>Quitar «{e(i["caption"])}»</button>', str(i["n"]))
                          for i in r["images"])
    delete = removal() if r["gm"] else ""
    if stage and delete:
        side = side[:-len('</aside>')] + delete + '</aside>'
    if not stage:
        story = f'<article class="story">{e(r["scene"])}</article>' + notes(r["private"]) + scene_extras(r["frame"], face, health(r))
        acting, links = "", ""
        for n in r["mine"]:
            link = e(urlencode({"id": rid, "sheet": n}))
            links += f'<a class="go" target="_blank" rel="noopener" href="?{link}">📜 Ver la ficha de {e(n)}</a>'
            if n in r["actions"]:
                acting += f'<article class="note">{e(n)} · Confirmado\n{e(r["actions"][n])}</article>'
            else:
                acting += '<article id="act">' + form(
                    "submit", f'<input type="hidden" name="turn" value="{turn}"><label>¿Qué hace {e(n)}?<textarea '
                    'required maxlength="3000" name="action"></textarea></label><button title="Solo tú y el máster '
                    'veréis la acción. Al confirmar queda cerrada.">Confirmar acción</button>', n) + '</article>'
        if not r["mine"]:
            acting = '<article><a class="go" href="#new">Elige o crea tu personaje</a></article>'
        roster = '<article><small>Jugadores</small>' + "".join(
            f'<div class="roster">{face(n)}<b>{e(n)}</b><span data-player="{e(n)}" class="{state}">{status[state]}'
            '</span></div>' for n, state in players.items()) + '</article>'
        images = r["images"]
        gallery = (('<article' + ('' if images else ' hidden') + '><small>Imágenes</small>'
                    f'<div id="gallery" data-shown="{",".join(str(i["n"]) for i in images)}">'
                    f'{figures(rid, images)}</div></article>'))
        people = invite + side
        people += ('<details id="new"><summary>Añadir otro personaje</summary>' if r["mine"] else
                   '<article id="new"><h2>Crea tu personaje</h2>') + character_form(form, r["system"], r["dice"]) + (
                       '</details>' if r["mine"] else '</article>')
        past = "".join(f'<details><summary>Turno {h["turn"]}</summary><p class="story">{e(h["scene"])}</p>'
                       + notes(h["private"]) + '</details>' for h in reversed(r["history"]))
        pending = rolls_asked(r)
        windows = [("dlg-dados", "🎲 Tiradas" + (f" ({pending})" if pending else ""), "Dados",
                    dice_section(r, form) or "<p>El máster no ha pedido tiradas.</p>"),
                   ("dlg-jugadores", "👥 Jugadores", "Jugadores", people),
                   ("dlg-chat", "💬 Chat", "Chat de jugadores", chat),
                   ("dlg-historial", "📖 Turnos", "Turnos anteriores", past or "<p>Todavía no hay.</p>")]
        if r["gm"]:
            windows.append(("dlg-mesa", "⚙️ Mesa", "Mesa", manage + delete))
        strip = top
        if "<textarea" in strip:  # the request for the master is long: it waits in its own window
            windows.append(("dlg-master", "🧙 Avisar al máster", "Avisa al máster", strip))
            strip = ('<div class="next"><h2>Todos listos</h2><p><button type="button" data-open="dlg-master">'
                     'Avisar al máster</button></p></div>')
        head = f'<h1>{e(r["title"])}</h1><small>{e(r["system"])}　/　Turno {turn}</small>{clock}'
        return header.replace("</nav>", sound(r) + "</nav>") + dashboard(marks, head, f'<div class="strip">{strip}</div>', story, acting,
                                  maps_section(table, rid, r, master), roster, gallery, windows, links)
    body = (header.replace("</nav>", sound(r) + "</nav>") + f'<small>{e(r["system"])}　/　Turno {turn}</small><h1>{e(r["title"])}</h1>' + clock + top +
            f'<div class="grid{setup}" data-state="{turn}" data-stage="{stage}" data-names="{e("|".join(players))}" data-rolls="{e(seen_rolls(r["rolls"]))}"><section><article class="story">{e(r["scene"])}</article>'
            + notes(r["private"]) + scene_extras(r["frame"], face, health(r)) + dice_section(r, form))
    body += maps_section(table, rid, r, master)
    images = r["images"]
    body += ('<article' + ('' if images or r["gm"] else ' hidden') + '><h2>Imágenes de la historia</h2>'
             f'<div id="gallery" data-shown="{",".join(str(i["n"]) for i in images)}">{figures(rid, images)}</div>')
    if r["gm"]:
        body += '<details><summary>Mostrar una imagen</summary>' + form(
            "picture", '<label>Mapa o ilustración<input type="file" accept="image/*" required data-picture></label>'
                       '<input type="hidden" name="picture">'
                       '<label>Pie de foto<input name="caption" required maxlength="200"></label>'
                       '<button>Mostrar a todos</button>') + '</details>'
        if images:
            body += '<details><summary>Quitar una imagen</summary>' + "".join(
                form("unpicture", f'<button>Quitar «{e(i["caption"])}»</button>', str(i["n"]))
                for i in images) + '</details>'
    body += '</article>'
    if not r["mine"]:
        body += '<article id="new"><h2>Crea tu personaje</h2>' + character_form(form, r["system"], r["dice"]) + '</article>'
    elif r["gm"]:
        body += '<details id="new"><summary>Añadir otro personaje</summary>' + character_form(form, r["system"], r["dice"]) + '</details>'
    body += f'<article><h2>Chat de jugadores</h2>{chat}</article>'
    for n in r["mine"]:
        link = e(urlencode({"id": rid, "sheet": n}))
        body += f'<p><a class="go" target="_blank" rel="noopener" href="?{link}">📜 Ver la ficha de {e(n)}</a></p>'
    return body + '</section>' + side + '</div>'


def visitor(token):
    """Who a guest cookie is: its name among the seats, the key that opens them and its CSRF value."""
    raw = token.encode()
    return ("guest:" + hashlib.sha256(b"rp-guest-id" + raw).hexdigest(),
            hashlib.sha256(b"rp-guest-key" + raw).digest(),
            hmac.new(raw, b"rp-guest-csrf", hashlib.sha256).hexdigest())


def routes(accounts, grants, signed_in, secure=True):
    import anyio
    from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, PlainTextResponse, Response
    from starlette.routing import Route

    async def serve(request, table, csrf, path):
        post = request.method == "POST"
        if post:
            if not request.headers.get("content-type", "").startswith("application/x-www-form-urlencoded"):
                return PlainTextResponse("Formato inválido", 415)
            form = await request.form()
            if not hmac.compare_digest(str(form.get("csrf", "")).encode(), csrf.encode()):
                return PlainTextResponse("Sesión inválida", 403)

        def handle():
            rid = request.query_params.get("id", "")
            code = None
            face = None if post else request.query_params.get("avatar")
            if face is not None:
                return Response(table.avatar(rid, face), media_type="image/jpeg",
                                headers={**_HEADERS, "X-Content-Type-Options": "nosniff"})
            drawn = None if post else request.query_params.get("map")
            if drawn is not None:
                raw = request.query_params.get("v", "0")
                check(raw.isdecimal() and len(raw) <= 5)
                seen, _ = table.map(rid, drawn, int(raw), master=request.query_params.get("master") == "1")
                turn = seen["history"][seen["version"] - 1]["turn"]
                return JSONResponse(dict(version=seen["version"], latest=seen["latest"], turn=turn,
                                         svg=tactical_svg.svg(seen)), headers=_HEADERS)
            shown = None if post else request.query_params.get("image")
            if shown is not None:
                check(shown.isdecimal() and len(shown) <= 9)
                return Response(table.image(rid, int(shown)), media_type="image/jpeg",
                                headers={**_HEADERS, "X-Content-Type-Options": "nosniff"})
            wanted = None if post else request.query_params.get("sheet")
            if wanted is not None:
                r = table.view(rid)
                check(wanted in r["sheets"])
                return paper.body(wanted, r["system"], r["title"], r["sheets"][wanted]), paper.CSS
            if not post and request.query_params.get("status") == "1":
                state = table.view(rid)
                answer = {k: state[k] for k in ("turn", "players", "ready")}
                if not state["started"] or state["opening"]:
                    answer["stage"] = "lobby" if not state["started"] else "opening"
                asked = rolls_asked(state)
                if asked:
                    answer["asked"] = asked
                if state["owed"]:
                    answer["owed"] = True
                drawn = {m["map_id"]: m["version"] for m in
                         table.maps(rid, master=request.query_params.get("master") == "1")} if state["maps"] else {}
                if drawn:
                    answer["maps"] = drawn
                if state["rolls"]:
                    answer["rolls"] = seen_rolls(state["rolls"])
                if state["images"]:
                    answer["images"] = [{k: image[k] for k in ("n", "caption")} for image in state["images"]]
                if state["chat"]:
                    answer["chat"] = [{k: line[k] for k in ("who", "text")} for line in state["chat"]]
                return JSONResponse(answer, headers=_HEADERS)
            if post:
                rid, op, name = form.get("rid", ""), form.get("op"), form.get("seat", "")
                check(path == PATH or op in ("join", "submit", "say", "character", "unmake", "take", "avatar",
                                              "roll", "throw", "check", "random"),
                      "Operación desconocida.")
                if op in ("submit", "create"):
                    raw = form.get("turn", "1" if op == "create" else "")
                    check(raw.isdecimal() and len(raw) <= 5)
                    turn = int(raw)
                if op == "create":
                    names, sheets = form.getlist("name"), form.getlist("sheet")
                    check(len(names) == len(sheets) == len(set(names)))
                    title, book = form.get("title", "").strip(), form.get("book", "")
                    if book:
                        found = next((b for b in Library(table).catalog() if b["id"] == book), None)
                        check(found, "Aventura no disponible.")
                        title = title or found["title"]
                    rid = table.create(title, form.get("system"), dict(zip(names, sheets)),
                                       form.get("scene") or LOBBY_SCENE, turn)
                    if book:
                        Library(table).link(rid, book, True)
                    if not names:
                        table.share(rid)
                elif op == "join":
                    rid = table.join(form.get("code"))
                elif op in ("claim", "invite"):
                    code = table.assign(rid, name, op == "invite")
                elif op == "release":
                    table.release(rid, name)
                elif op == "throw":
                    rules, group = rules_of(table.view(rid)["system"]), form.get("group")
                    check(group in rules.DICE, "Tirada desconocida.")
                    held = table.dice(rid, lambda found: rules.throw(group, form, found))
                    if group != "stats":  # thrown from inside the form, which must not reload
                        return JSONResponse(dict(shown=forms.shown(group, held)), headers=_HEADERS)
                elif op == "random":  # fills in the form; the character is not made until the player says so
                    rules, made = rules_of(table.view(rid)["system"]), {}

                    def at_random(found):
                        made["fields"], dice = sheets_at_random.fill(rules, found)
                        return dice
                    held = table.dice(rid, at_random)
                    return JSONResponse(dict(fields=made["fields"], dice={
                        group: forms.shown(group, held) for group in rules.DICE}), headers=_HEADERS)
                elif op == "check":
                    state = table.view(rid)
                    rules, problem = rules_of(state["system"]), ""
                    rolls = state["dice"]
                    try:
                        rules.build(form, rolls)
                    except Refused as exc:
                        problem = str(exc)
                    return JSONResponse(dict(budget=rules.budget(form, rolls), problem=problem,
                                             limits=rules.limits(form),
                                             choices=rules.choices(form, rolls)), headers=_HEADERS)
                elif op == "character":
                    rules = rules_of(table.view(rid)["system"])
                    sheet, about = rules.build(form, table.view(rid)["dice"])
                    table.add_character(rid, form.get("name"), sheet, about, form.get("avatar", ""))
                elif op == "unmake":
                    table.remove_character(rid, name)
                elif op == "roll":
                    table.roll(rid, name)
                elif op == "take":
                    table.take(rid, name)
                elif op == "avatar":
                    table.set_avatar(rid, name, form.get("avatar", ""))
                elif op in ("share", "unshare"):
                    table.share(rid, op == "share")
                elif op == "delete":
                    check(form.get("sure") == "yes", "Marca la casilla para borrar la partida.")
                    table.delete(rid)
                    Library(table).unlink_room(rid)
                    return RedirectResponse(path, 303, headers=_HEADERS)
                elif op == "picture":
                    data = picture(form.get("picture"), UPLOAD_BYTES)
                    table.show_image(rid, base64.b64decode(data), form.get("caption"))
                elif op == "unpicture":
                    check(name.isdecimal() and len(name) <= 9)
                    table.hide_image(rid, int(name))
                elif op == "start":
                    table.start(rid)
                elif op == "say":
                    table.say(rid, form.get("text"))
                elif op == "submit":
                    table.submit(rid, turn, name, form.get("action"))
                else:
                    raise Refused("Operación desconocida.")
                if not code:
                    after = "#dados" if op == "roll" else ""
                    return RedirectResponse(f"{path}?id={rid}{after}", 303, headers=_HEADERS)
            return page(csrf, table, rid, code, path, form.get("seat", "") if code else "",
                        not post and request.query_params.get("master") == "1")

        try:
            result = await anyio.to_thread.run_sync(handle)
        except Refused as exc:
            return HTMLResponse(f'<p>{e(str(exc))}</p><a href="{path}">Mis partidas</a>', 409, headers=_HEADERS)
        if isinstance(result, Response):
            return result
        if isinstance(result, tuple):
            sheet, css = result
            return HTMLResponse('<!doctype html><html lang="es"><meta charset="utf-8">'
                                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                                f'<title>Ficha · INFINITO Roleplay</title><style>{css}</style>{sheet}</html>',
                                headers=_HEADERS)
        nonce = secrets.token_hex(18)
        policy = _HEADERS["Content-Security-Policy"] + f"; script-src 'nonce-{nonce}'; img-src 'self'; connect-src 'self'; worker-src blob:; form-action 'self'; base-uri 'none'"
        return HTMLResponse('<!doctype html><html lang="es"><meta charset="utf-8">'
                            '<meta name="viewport" content="width=device-width, initial-scale=1">'
                            f'<title>INFINITO Roleplay</title><style>{STYLE}</style><main>{result}</main>'
                            f'<script nonce="{nonce}">{SCRIPT}</script></html>',
                            headers={**_HEADERS, "Content-Security-Policy": policy})

    def player(request):
        """Who is at the tables: the session of the games, or the memory page's, which opens one. A memory page
        signed in as somebody else wins."""
        portal, token = signed_in(request), request.cookies.get(SESSION_COOKIE, "")
        found = grants.find(SESSION, token)
        if found and found["key"] is not None and accounts.exists(found["account"]) and (
                not portal or portal["account"] == found["account"]):
            if found["expires"] - time.time() < SESSION_SECONDS - 600:
                grants.extend(token, SESSION_SECONDS)
            return {**found, "token": token}
        if not portal:
            return None
        grants.drop(token)
        token = grants.issue(SESSION, client_id="", seconds=SESSION_SECONDS, account=portal["account"],
                             key=portal["key"], data=dict(csrf=portal["data"]["csrf"]))
        return {**portal, "token": token}

    async def endpoint(request):
        session = player(request)
        if not session:
            return RedirectResponse("/memory", 303, headers=_HEADERS)
        if request.method == "POST" and request.headers.get("content-type", "").startswith(
                "application/x-www-form-urlencoded"):
            form = await request.form()  # kept by the request: serve() reads the same one
            if form.get("op") == "signout" and hmac.compare_digest(
                    str(form.get("csrf", "")).encode(), session["data"]["csrf"].encode()):
                from .remote_memory import COOKIE as PORTAL
                grants.drop_kind(session["account"], SESSION)
                grants.drop(request.cookies.get(PORTAL, ""))
                response = RedirectResponse("/memory", 303, headers=_HEADERS)
                response.delete_cookie(SESSION_COOKIE, path=PATH)
                response.delete_cookie(PORTAL, path="/memory")
                return response
        table = Table(accounts, grants, session["account"], session["key"])
        response = await serve(request, table, session["data"]["csrf"], PATH)
        response.set_cookie(SESSION_COOKIE, session["token"], max_age=SESSION_SECONDS, path=PATH, secure=secure,
                            httponly=True, samesite="strict")
        return response

    async def guest(request):
        token = request.cookies.get(COOKIE, "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            token = secrets.token_urlsafe(32)
        person, key, csrf = visitor(token)
        response = await serve(request, Table(accounts, grants, person, key), csrf, GUEST)
        # Lax: a link opened from a chat app must find the seat the browser already holds.
        response.set_cookie(COOKIE, token, max_age=GUEST_SECONDS, path=GUEST, secure=secure, httponly=True,
                            samesite="lax")
        return response

    from .remote_roleplay_library_page import library_route
    return [Route(PATH, endpoint, methods=["GET", "POST"]), Route(GUEST, guest, methods=["GET", "POST"]),
            library_route(accounts, grants, player)]
