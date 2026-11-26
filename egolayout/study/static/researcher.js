import {CONDITION_NAMES,sceneName} from './display-language.js';
const $ = id => document.getElementById(id);
const hash = new URLSearchParams(location.hash.slice(1));
let token = hash.get('key') || sessionStorage.getItem('study_researcher_key') || '';
let catalog, displayedSession=null;
if (hash.has('key')) history.replaceState(null, '', location.pathname);
const error = msg => { $('error-banner').textContent = msg; $('error-banner').hidden = !msg; };
async function api(path, data) {
  const response = await fetch('/api/admin/' + path, {
    method: data ? 'POST' : 'GET',
    headers: { Authorization: 'Bearer ' + token, ...(data ? {'Content-Type':'application/json'} : {}) },
    body: data ? JSON.stringify(data) : undefined
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}
function cell(text) { const el=document.createElement('td'); el.textContent=text; return el; }
function currentSlot() { return catalog.study_plan.slots.find(s=>s.participant===$('study-slot').value); }
const limitDrafts=new Map();
const defaults={practice:null,A:300,B:300,C:300,D:300};
function conditionName(key) { return CONDITION_NAMES[key] || key; }

function slotLimits() {
  const id=$('study-slot').value;
  if(!limitDrafts.has(id))limitDrafts.set(id,{...defaults,...catalog.slot_settings[id]});
  return limitDrafts.get(id);
}
function limitText(seconds) { return seconds===null?'Unlimited':seconds%60===0?(seconds/60)+' min':seconds+' s'; }
function scheduleView() {
  const slot=currentSlot(); if(!slot)return;
  if(displayedSession?.slot&&displayedSession.slot!==slot.participant)clearLink();
  const limits=slotLimits();
  const existing=catalog.sessions.find(s=>s.mode==='formal'&&s.study_slot===slot.participant);
  $('slot-summary').textContent=slot.participant+': practice once per condition, then complete four blocks in the order '+slot.order.split('').join(' → ')+'; four study scenes per block.';
  $('slot-timing').replaceChildren(...['practice',...slot.order].map((key,i)=>{
    const row=document.createElement('div');row.className='time-row';
    const title=document.createElement('div'),strong=document.createElement('strong'),detail=document.createElement('span');
    strong.textContent=key==='practice'?'Practice · Four scenes':'Study block '+i+' · '+key+' · '+conditionName(key);
    detail.textContent=key==='practice'?'R01–R04 · Shared per-scene time limit':slot.condition_sets[key]+' · '+catalog.study_plan.scenes.filter(s=>s.scene_set===slot.condition_sets[key]).map(s=>s.code).join(', ')+' · Per-scene time limit';
    title.append(strong,detail);
    const inputLabel=document.createElement('label');inputLabel.className='minute-field';
    const input=document.createElement('input');input.type='number';input.min=1/60;input.max=120;input.step='any';input.value=limits[key]===null?5:Math.round(limits[key]/60*10000)/10000;input.disabled=limits[key]===null;input.dataset.limit=key;input.setAttribute('aria-label',strong.textContent+' time limit (minutes)');
    const unit=document.createElement('span');unit.textContent='minutes';inputLabel.append(input,unit);
    const label=document.createElement('label');label.className='unlimited-field';
    const check=document.createElement('input');check.type='checkbox';check.checked=limits[key]===null;check.dataset.unlimited=key;
    label.append(check,document.createTextNode('Unlimited'));
    input.oninput=()=>{const seconds=Math.round(Number(input.value)*60);input.setCustomValidity(Number.isFinite(seconds)&&seconds>=1&&seconds<=7200?'':'Enter a time greater than 0 and no more than 120 minutes');if(input.checkValidity()){limits[key]=seconds;renderSchedule();$('timing-note').textContent='Time limits have not been saved.';}};
    check.onchange=()=>{limits[key]=check.checked?null:Math.max(1,Math.round(Number(input.value||5)*60));input.disabled=check.checked;renderSchedule();$('timing-note').textContent='Time limits have not been saved.';};
    row.append(title,inputLabel,label);return row;
  }));
  $('timing-note').textContent=existing?'This slot already has a link. Started and completed trials keep their original limits.':'Changes take effect after saving limits or creating the link.';
  renderSchedule();
}
function renderSchedule() {
  const slot=currentSlot();if(!slot)return;
  const limits=slotLimits(),existing=catalog.sessions.find(s=>s.mode==='formal'&&s.study_slot===slot.participant);
  $('schedule').replaceChildren(...slot.schedule.map((t,i)=>{
    const row=document.createElement('tr'),scene=catalog.study_plan.scenes.find(s=>s.scene_key===t.scene_key);
    const locked=existing&&(i<existing.index||(i===existing.index&&existing.phase!=='ready'));
    const seconds=locked?existing.schedule[i].time_limit_seconds:limits[t.stage==='practice'?'practice':t.condition];
    row.append(...[i+1,t.stage==='practice'?'Practice (not scored)':'Study · Block '+t.block+' ',t.condition+' · '+conditionName(t.condition),scene.code+' · '+sceneName(scene),limitText(seconds)+(locked?' (started)':'')].map(cell));
    return row;
  }));
}
function validLimits() { return [...document.querySelectorAll('[data-limit]')].every(input=>input.disabled||input.reportValidity()); }
async function saveLimits() {
  if(!validLimits())return;
  $('save-limits').disabled=true;
  try {
    const result=await api('slot-settings',{study_slot:$('study-slot').value,time_limits:slotLimits()});
    limitDrafts.delete($('study-slot').value);await refresh();
    $('timing-note').textContent='Time limits saved.'+(result.preserved?'The '+result.preserved+' started trials retain their original limits.':'');
  } catch(e){error(e.message);}finally{$('save-limits').disabled=false;}
}
function clearLink() {
  displayedSession=null;$('launch-result').hidden=true;
  $('participant-link').value='';$('open-link').removeAttribute('href');$('launch-note').textContent='';
}
function showLink(result, mode) {
  displayedSession={id:result.session_id,slot:mode==='formal'?result.participant_id:null};
  const url=new URL(result.url,location.origin).href;
  $('participant-link').value=url; $('open-link').href=url;
  $('launch-note').textContent=(mode==='preview'?'Review preview · ':'Study session · ')+result.participant_id;
  $('launch-result').hidden=false;
}
async function create(mode) {
  let previewWindow=null;
  try {
    $('launch').disabled=$('preview').disabled=true;
    if(mode==='formal'&&!validLimits())return;
    // Open during the click gesture so the browser permits the review tab.
    if(mode==='preview'){
      previewWindow=window.open('about:blank','_blank');
      if(previewWindow)previewWindow.opener=null;
    }
    const payload=mode==='formal'?{mode,study_slot:$('study-slot').value,time_limits:slotLimits()}:
      {mode,schedule:[{scene_key:$('preview-scene').value,condition:'A',time_limit_seconds:null}]};
    const result=await api('sessions',payload);
    if(mode==='preview'){
      const url=new URL(result.url,location.origin).href;
      if(previewWindow&&!previewWindow.closed)previewWindow.location.replace(url);
      else location.assign(url);
    } else {
      showLink(result,mode);limitDrafts.delete($('study-slot').value);
    }
    await refresh();error('');
  } catch(e) { if(previewWindow&&!previewWindow.closed)previewWindow.close();error(e.message); }
  finally { $('preview').disabled=false;$('launch').disabled=!catalog?.study_plan?.ready_for_formal_collection; }
}
async function download(session,format) {
  try {
    const response=await fetch('/api/admin/export?session='+session+'&format='+format,{headers:{Authorization:'Bearer '+token}});
    if(!response.ok)throw new Error((await response.json()).error);
    const url=URL.createObjectURL(await response.blob()), link=document.createElement('a');
    link.href=url;link.download=session+'.'+format;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  } catch(e) { error(e.message); }
}
function updateFeedbackRanking() {
  const ranking=$('feedback-ranking').value.toUpperCase().split(/[^A-D]+/).filter(Boolean);
  const valid=ranking.length===4&&new Set(ranking).size===4&&ranking.every(value=>['A','B','C','D'].includes(value));
  $('feedback-ranking').setCustomValidity($('feedback-ranking').required&&!valid?'Rank A, B, C, and D exactly once, e.g. C,A,D,B.':'');
  if($('feedback-ranking').required)$('feedback-preference').value=valid?ranking[0]:'';
}
$('feedback-ranking').oninput=updateFeedbackRanking;

function loadFeedback() {
  const session=catalog.sessions.find(s=>s.session_id===$('feedback-session').value);
  $('feedback-submit').disabled=!session;
  $('feedback-delete').disabled=!session?.feedback;
  const required=!session?.feedback||!!session.feedback.ranking_required;
  $('feedback-ranking').required=required;
  $('feedback-ranking-title').textContent=required?'Preference ranking (1st to 4th, required)':'Preference ranking (historical record; optional)';
  $('feedback-preference').disabled=required;
  $('feedback-preference').value=session?.feedback?.preference||(required?'':'tie');
  $('feedback-reason').value=session?.feedback?.reason||'';
  $('feedback-ranking').value=session?.feedback?.ranking?.join(', ')||'';
  updateFeedbackRanking();
  $('feedback-note').textContent=session?.feedback?(session.feedback.source==='participant'?'Submitted by the participant; you may correct and save again':'Saved; you may correct and save again'):'';
}
async function refresh() {
  try {
    const old=$('study-slot').value, oldFeedback=$('feedback-session').value;
    catalog=await api('catalog');
    if(displayedSession&&!catalog.sessions.some(s=>s.session_id===displayedSession.id))clearLink();
    sessionStorage.setItem('study_researcher_key',token);
    $('auth-form').hidden=true; $('researcher-content').hidden=false;
    if(!catalog.study_plan) {
      for(const name of ['preview','launch','random-slot','save-limits']) $(name).disabled=true;
      $('collection-status').textContent='Prepare the study plan and reload this page.';
      return;
    }
    const used=new Set(catalog.sessions.filter(s=>s.mode==='formal').map(s=>s.study_slot));
    $('study-slot').replaceChildren(...catalog.study_plan.slots.map(s=>new Option(s.participant+' · '+s.order+(used.has(s.participant)?' · Session created':''),s.participant)));
    if(old)$('study-slot').value=old;
    scheduleView();
    const selected=$('preview-scene').value;
    $('preview-scene').replaceChildren(...[...catalog.study_plan.scenes].sort((a,b)=>(a.role==='practice'?-1:1)-(b.role==='practice'?-1:1)).map(s=>new Option(s.code+' · '+sceneName(s),s.scene_key)));
    if(selected)$('preview-scene').value=selected;
    $('scene-packs').replaceChildren(...['S1','S2','S3','S4','practice'].map(pack=>{
      const box=document.createElement('article'), title=document.createElement('h3');
      title.textContent=pack==='practice'?'Practice · 4 scenes':'Scene set '+pack+' · 4 scenes';
      box.append(title);
      catalog.study_plan.scenes.filter(s=>pack==='practice'?s.role==='practice':s.scene_set===pack).forEach(s=>{
        const p=document.createElement('p');p.textContent=s.code+' · '+sceneName(s);box.append(p);
      }); return box;
    }));
    $('sessions').replaceChildren(...catalog.sessions.slice().reverse().map(s=>{
      const row=document.createElement('tr');
      row.append(...[s.participant_id,s.mode==='preview'?'Review preview':'Study session',s.task_protocol==='one-reference-three-targets-bilingual-20261023-v1'?'1 fixed + 3 targets · Anchored protocol':'4 targets · Legacy protocol',s.completed+' / '+s.total,s.mode==='formal'?s.formal_completed+' / 16':'—'].map(cell));
      const actions=document.createElement('td'),a=document.createElement('a');
      a.textContent='Open';a.href='/?session='+s.session_id;a.target='_blank';a.rel='noopener';actions.append(a);
      for(const format of ['json','csv']){const b=document.createElement('button');b.textContent=format.toUpperCase();b.onclick=()=>download(s.session_id,format);actions.append(b);}
      const remove=document.createElement('button');remove.textContent='Delete record';remove.className='danger-button';
      remove.dataset.deleteSession=s.session_id;remove.onclick=()=>confirmDelete('session',s);actions.append(remove);
      row.append(actions);return row;
    }));
    $('feedback-session').replaceChildren(...catalog.sessions.filter(s=>s.mode==='formal'&&s.completed===s.total).map(s=>new Option(s.participant_id,s.session_id)));
    if(oldFeedback&&[...$('feedback-session').options].some(o=>o.value===oldFeedback))$('feedback-session').value=oldFeedback;
    const formal=catalog.sessions.filter(s=>s.mode==='formal');
    $('collection-progress').textContent='Study sessions '+formal.length+' / 16; completed: '+formal.filter(s=>s.formal_completed===16).length+' / 16 participants.';
    loadFeedback();error('');window.lucide?.createIcons();
    $('launch').disabled=!catalog.study_plan.ready_for_formal_collection;
    $('collection-status').textContent=catalog.study_plan.ready_for_formal_collection?'All four conditions are ready: 16 study scenes, 4 practice scenes, and 16 participant slots.':'Some materials still require review. See the material report.';
  } catch(e) { error(e.message);$('auth-form').hidden=false; }
}
$('auth-form').onsubmit=e=>{e.preventDefault();token=$('access-key').value.trim();refresh();};
$('refresh').onclick=refresh;
$('study-slot').onchange=()=>{if(displayedSession?.slot&&displayedSession.slot!==$('study-slot').value)clearLink();scheduleView();};
$('save-limits').onclick=saveLimits;
$('random-slot').onclick=()=>{
  const used=new Set(catalog.sessions.filter(s=>s.mode==='formal').map(s=>s.study_slot));
  const free=catalog.study_plan.slots.filter(s=>!used.has(s.participant));
  if(!free.length){error('All 16 slots already have sessions. Restore an existing link.');return;}
  $('study-slot').value=free[Math.floor(Math.random()*free.length)].participant;scheduleView();
};
$('launch').onclick=()=>create('formal');$('preview').onclick=()=>create('preview');
$('copy-link').onclick=async()=>{try{await navigator.clipboard.writeText($('participant-link').value);$('launch-note').textContent='Link copied';}catch{$('participant-link').select();document.execCommand('copy');}};
$('feedback-session').onchange=loadFeedback;
function confirmDelete(kind,session) {
  const record=kind==='session';
  $('delete-title').textContent=record?'Delete '+session.participant_id+' study record?':'Delete '+session.participant_id+' feedback?';
  $('delete-message').textContent=record?
    'All trial records, block ratings, and feedback in this session will be deleted. Its link will become invalid immediately.'+(session.study_slot?'Slot '+session.study_slot+' will be available again with default time limits.':''):
    'Only the preference, ranking, and reason will be deleted. Trial records, block ratings, slot assignment, and link will remain unchanged.';
  $('confirm-delete').onclick=async()=>{
    $('confirm-delete').disabled=true;
    try {
      const result=await api(record?'delete-session':'delete-feedback',{session_id:session.session_id});
      if(record) {
        if(result.released_slot){limitDrafts.delete(result.released_slot);$('study-slot').value=result.released_slot;}
        if(displayedSession?.id===session.session_id)clearLink();
      }
      $('delete-dialog').close();await refresh();
      if(!record)$('feedback-note').textContent='Feedback deleted. It may now be entered again.';
      error('');
    } catch(e){error(e.message);}
    finally{$('confirm-delete').disabled=false;}
  };
  $('delete-dialog').showModal();
}
$('cancel-delete').onclick=()=>$('delete-dialog').close();
$('feedback-delete').onclick=()=>{
  const session=catalog.sessions.find(s=>s.session_id===$('feedback-session').value);
  if(session?.feedback)confirmDelete('feedback',session);
};
$('feedback-form').onsubmit=async e=>{
  e.preventDefault();
  updateFeedbackRanking();
  if(!$('feedback-form').reportValidity())return;
  try{await api('feedback',{session_id:$('feedback-session').value,preference:$('feedback-preference').value,reason:$('feedback-reason').value,ranking_required:$('feedback-ranking').required,...($('feedback-ranking').value.trim()?{ranking:$('feedback-ranking').value.toUpperCase().split(/[^A-D]+/).filter(Boolean)}:{})});await refresh();$('feedback-note').textContent='Feedback saved and included in the JSON export.';}
  catch(e){error(e.message);}
};
window.lucide?.createIcons();if(token)refresh();
