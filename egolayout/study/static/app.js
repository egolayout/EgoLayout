import {LayoutViewer,colorFor,createCategoryIcon} from './viewer.js';
import {GaussianViewer} from './gaussian-viewer.js';
import {ImageTargetHighlights} from './target-highlights.js';

const $=id=>document.getElementById(id);
const sessionId=new URLSearchParams(location.search).get('session');
const INTERFACE_REVISION='english-ui-20261105-v1';
const imageHighlights=new ImageTargetHighlights($('main-photo'),$('zoom-photo'),$('reference-images'));
let recordedInterfaceTrial='';
const base=`/api/sessions/${encodeURIComponent(sessionId||'')}`;
let state,materials,answer,topView,reference,ready=false,busy=0,queue=Promise.resolve(),clockOffset=0,renderSignature='',materialTrial='';
let loadedImages=[],gaussian,gaussianDisposal=Promise.resolve(),sessionDeleted=false,leavingForFeedback=false,layoutIntro=null;
const eventId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,'0')).join('');
const icons=()=>window.lucide?.createIcons();
const active=()=>!sessionDeleted&&state?.trial.phase==='active';
const isReference=id=>!!id&&id===(state?.trial.reference_object_id||materials?.reference_object?.id);
const taskTargets=()=>materials?.targets.filter(target=>!target.is_reference)||[];
const taskObjects=()=>state?.trial.objects?.filter(obj=>!isReference(obj.id))||[];
const error=message=>{$('error-banner').textContent=message;$('error-banner').hidden=!message;};

async function api(path='',data) {
  const response=await fetch(base+path,{method:data?'POST':'GET',headers:data?{'Content-Type':'application/json'}:{},body:data?JSON.stringify(data):undefined});
  const result=await response.json();
  if(!response.ok){
    if(response.status===404){sessionDeleted=true;ready=false;closeLayoutIntro();result.error='This record was deleted by the researcher. The link is no longer valid; ask the researcher for a new link.';document.querySelectorAll('dialog[open]').forEach(dialog=>dialog.close());$('start').disabled=true;renderControls();}
    const e=new Error(result.error||'Request failed');e.status=response.status;throw e;}return result;
}

function adopt(value) {
  state=value;clockOffset=value.server_epoch*1000-performance.now();
  if(state.mode==='formal'&&state.feedback_status?.available&&!sessionDeleted) {
    leavingForFeedback=true;
    location.replace('/feedback?session='+encodeURIComponent(sessionId));
    return;
  }
  render();
}

async function reconcile(value) {
  const changed=state&&state.trial.trial_id!==value.trial.trial_id;
  if(changed)destroyTrial();adopt(value);
  if(!leavingForFeedback&&changed)await loadMaterials();
}

function send(type,data={}) {
  if(sessionDeleted)return Promise.resolve();
  const trialId=state.trial.trial_id,identity=eventId();busy++;renderControls();
  queue=queue.then(async()=>{
    if(trialId!==state.trial.trial_id)return;
    const request={type,data,trial_id:trialId,event_id:identity,revision:state.trial.revision};
    $('save-status').textContent='Saving';
    let result;
    try {result=await api('/events',request);}
    catch(e){if(e.status)throw e;await new Promise(r=>setTimeout(r,600));result=await api('/events',request);}
    await reconcile(result);error('');
  }).catch(async e=>{
    error(`Action not confirmed: ${e.message} Check your connection and retry.`);
    try{await reconcile(await api());}catch{/* The last confirmed answer remains visible. */}
    renderSignature='';render();
  }).finally(()=>{busy--;renderControls();});
  return queue;
}

function closeLayoutIntro() {
  const intro=layoutIntro;
  if(!intro)return;
  layoutIntro=null;intro.viewer.stopOrbit();
  $('reference-orbit-status').hidden=true;
}

async function startTrial() {
  if(!ready||sessionDeleted||state.trial.phase!=='ready'||layoutIntro)return;
  const trialId=state.trial.trial_id;
  busy++;renderControls();
  try {
    if(reference) {
      const intro={viewer:reference,trialId};
      layoutIntro=intro;$('reference-orbit-progress').value=0;
      $('reference-orbit-status').hidden=false;
      // Reveal the real placement interface before orbiting its reference camera.
      render();
      const complete=await intro.viewer.orbitOnce({onProgress:progress=>{
        if(layoutIntro===intro)$('reference-orbit-progress').value=progress;
      }});
      if(!complete||state.trial.trial_id!==trialId||sessionDeleted)return;
    }
    // Material loading may itself be reconciling a queued event, so start directly.
    const request={type:'start',data:{},trial_id:trialId,revision:state.trial.revision,event_id:eventId()};
    let result;
    try {result=await api('/events',request);}
    catch(e){if(e.status)throw e;await new Promise(resolve=>setTimeout(resolve,600));result=await api('/events',request);}
    await reconcile(result);error('');
  } catch(e) {
    error(e.message);
    try{await reconcile(await api());}catch{/* Keep the last confirmed task state. */}
  } finally {
    if(layoutIntro?.trialId===trialId)closeLayoutIntro();
    busy--;render();
  }
}

function destroyTrial() {
  closeLayoutIntro();imageHighlights.clear();
  if(gaussian){const previous=gaussian;gaussian=null;gaussianDisposal=previous.dispose();}
  answer?.dispose();topView?.dispose();reference?.dispose();answer=topView=reference=null;
  renderSignature='';materials=null;ready=false;materialTrial='';loadedImages=[];
  for(const id of ['target-list','object-tray','reference-object-legend','view-thumbnails'])$(id).replaceChildren();
  for(const id of ['main-photo','zoom-photo'])$(id).removeAttribute('src');
  $('fixed-reference').hidden=true;$('scene-description-zh').textContent='';$('description-chinese').hidden=true;
  $('reference-advice').textContent='';$('scene-description').textContent='';$('description-orientations').replaceChildren();$('description-orientation-section').hidden=true;$('position-info').hidden=true;$('photo-dialog').close();$('confirm-dialog').close();
  $('reference-description').hidden=$('reference-layout').hidden=$('reference-gaussian').hidden=true;
  $('experiment').hidden=true;$('preparation').hidden=false;
}

async function loadMaterials() {
  const trial=state.trial.trial_id;
  ready=false;renderControls();$('ready-status').textContent='Loading reference material and workspace…';
  await gaussianDisposal;
  const fetched=await api('/materials');
  if(fetched.trial_id!==trial)throw new Error('The trial has changed. Refresh the page.');
  const images=await Promise.all(fetched.images.map(async item=>{
    const image=new Image();image.src=item.url;await image.decode();return image;
  }));
  await Promise.all([document.fonts.ready,imageHighlights.load(fetched)]);
  if(state.trial.trial_id!==trial)return;
  materials=fetched;loadedImages=images;materialTrial=trial;
  answer=new LayoutViewer($('answer-viewer'),{
    onSelect:(id,options)=>selectObject(id,options),
    onMove:(id,position_code)=>{if(active())send('move',{id,position_code});},
    onTransform:(id,position)=>showPosition(id,position),
    onCamera:()=>{if(active())send('camera_change',{view:'answer'});}
  });
  topView=new LayoutViewer($('top-viewer'),{top:true,readonly:true});
  // Reference geometry never shares scene objects, camera controls or answer state.
  if(materials.layout)reference=new LayoutViewer($('reference-viewer'),{readonly:true,boxes:true,onCamera:()=>{if(active())send('camera_change',{view:'reference'});}});
  if(materials.gaussian) {
    gaussian=new GaussianViewer($('gaussian-viewer'),materials.gaussian,{
      onCamera:()=>{if(active())send('camera_change',{view:'gaussian'});},
      onProgress:message=>{$('ready-status').textContent=message;},targets:materials.targets
    });
    await gaussian.load();
    if(state.trial.trial_id!==trial)return;
    adopt(await api('/prepared',{trial_id:trial,sha256:materials.gaussian.sha256}));
  }
  ready=true;
  if(state.mode==='preview'&&state.trial.phase==='ready'){
    $('ready-status').textContent='Materials ready. Opening the scene review…';
    await startTrial();
  } else $('ready-status').textContent='Materials ready. Click “Start” at the top right.';
  render();
}

function descriptionTargetTag(id,attribute) {
  const tag=document.createElement('mark');tag.className='description-object-id';
  tag.textContent=id;tag.dataset[attribute]=id;tag.tabIndex=0;
  tag.setAttribute('role','button');tag.setAttribute('aria-pressed','false');
  tag.setAttribute('aria-label',id+'; click to highlight its description');
  tag.onclick=()=>selectObject(id,{toggle:true});
  tag.onkeydown=event=>{
    if(event.key==='Enter'||event.key===' ') {
      event.preventDefault();event.stopPropagation();selectObject(id,{toggle:true});
    }
  };
  return tag;
}

function buildMaterials() {
  const advice={
    images:'Review all views and locate the target objects before placing them.',
    description:'Focus on sentences describing the target objects as you place them.',
    layout:'Orbit to inspect the whole scene and locate the target objects before placing them.',
    gaussian:'Orbit to inspect the whole scene and locate the target objects before placing them.'
  };
  const selectionHelp={
    images:'Click an object above to show its red box in the images; click again to clear.',
    description:'Click an object above to highlight its ID in the text (e.g. o1); click again to clear.',
    layout:'Click an object above to show its red box in the structured 3D view; click again to clear.',
    gaussian:'Click an object above to show its red 3D box in 3D GS; click again to clear.'
  };
  const help=document.createElement('strong');help.className='reference-selection-help';
  help.textContent=selectionHelp[materials.tabs[0]]||'';
  $('reference-advice').replaceChildren(help,document.createTextNode(advice[materials.tabs[0]]||''));
  $('view-thumbnails').replaceChildren(...materials.images.map((item,index)=>{
    const button=document.createElement('button');button.dataset.view=index;button.title=`Show View ${index+1}`;
    const image=loadedImages[index].cloneNode();image.alt=`View ${index+1}`;
    const label=document.createElement('span');label.textContent=`View ${index+1}`;button.append(image,label);
    button.onclick=()=>{if(active()&&state.trial.reference_image!==index)send('reference_image',{index});};return button;
  }));
  imageHighlights.thumbnails([...$('view-thumbnails').children]);
  $('target-list').replaceChildren(...materials.targets.map(target=>{
    const button=document.createElement('button');button.className='target-row';button.dataset.target=target.id;
    const dot=document.createElement('span');dot.className='target-dot';dot.style.background=colorFor(target.id);
    const id=document.createElement('span');id.className='target-id';id.textContent=target.id;
    const label=document.createElement('span');label.className='target-label';label.textContent=target.display_label||target.label;
    if(target.is_reference) {
      const badge=document.createElement('span');badge.className='target-reference-badge';badge.textContent='Fixed reference';
      button.append(dot,id,label,badge);
    } else button.append(dot,id,label);
    button.onclick=()=>selectObject(target.id,{toggle:true});return button;
  }));
  $('reference-object-legend').replaceChildren(...(materials.layout?materials.targets:[]).map(target=>{
    const button=document.createElement('button');button.className='reference-legend-item';button.dataset.target=target.id;
    const dot=document.createElement('span');dot.className='target-dot';dot.style.background=colorFor(target.id);
    const id=document.createElement('span');id.className='target-id';id.textContent=target.id;
    const label=document.createElement('span');label.className='target-label';label.textContent=target.display_label||target.label;
    button.append(dot,id,label);button.onclick=()=>selectObject(target.id,{toggle:true});return button;
  }));
  $('object-tray').replaceChildren(...taskTargets().map(target=>{
    const card=document.createElement('div');card.className='tray-card';card.dataset.tray=target.id;
    const button=document.createElement('button');button.className='tray-object';button.dataset.target=target.id;button.style.setProperty('--object-color',colorFor(target.id));
    const icon=createCategoryIcon(target.label);
    const label=document.createElement('span');label.className='tray-name';label.textContent=target.display_label||target.label;
    const id=document.createElement('span');id.className='tray-id';id.textContent=target.id;
    const status=document.createElement('span');status.className='tray-status';status.dataset.trayStatus=target.id;
    button.append(icon,label,id,status);button.title=target.id+' · '+(target.display_label||target.label);
    button.onclick=()=>{
      if(!active()||busy)return;
      const obj=state.trial.objects.find(o=>o.id===target.id);
      if(obj.position_code)selectObject(target.id,{toggle:true});else send('place',{id:target.id});
    };
    const remove=document.createElement('button');remove.className='tray-return';remove.dataset.return=target.id;
    remove.setAttribute('aria-label','Return '+target.id+' '+target.label);remove.textContent='Return to tray';
    remove.onclick=()=>{if(active()&&!busy)send('remove',{id:target.id});};
    card.append(button,remove);return card;
  }));
  $('target-count').textContent=(materials.reference_object?'1 reference · ':'')+taskTargets().length+' to place';
  const fixed=materials.reference_object;
  $('fixed-reference').hidden=!fixed;
  if(fixed) {
    const target=materials.targets.find(target=>target.id===fixed.id);
    $('fixed-reference').textContent='Fixed reference · '+fixed.id+' · '+(target?.display_label||fixed.label)+' · Position'+(fixed.heading_code?' and orientation are':' is')+' set; no adjustment needed';
    $('fixed-reference').onclick=()=>selectObject(fixed.id,{toggle:true});
  }
  const fillDescription=(paragraph,segments,body)=>{
    paragraph.replaceChildren();
    if(!segments){paragraph.textContent=body||'';return;}
    for(const segment of segments) {
      paragraph.append(document.createTextNode(segment.text));
      if(segment.object_id) {
        const tag=descriptionTargetTag(segment.object_id,'descriptionTarget');
        paragraph.append(document.createTextNode(' '),tag);
      }
    }
  };
  fillDescription($('scene-description'),materials.description_segments,materials.description);
  const translated=null;
  $('description-chinese').hidden=$('description-english-label').hidden=!translated;
  fillDescription($('scene-description-zh'),translated?.segments,translated?.body);
  const orientations=materials.description_orientations||[];
  $('description-orientation-section').hidden=orientations.length===0;
  $('description-orientations').replaceChildren(...orientations.map(item=>{
    const row=document.createElement('li');
    const tag=descriptionTargetTag(item.object_id,'orientationTarget');
    const text=document.createElement('div');text.className='orientation-text';
    const chinese=translated?.orientations.find(orientation=>orientation.object_id===item.object_id);
    if(chinese){const span=document.createElement('span');span.lang='zh-CN';span.textContent=chinese.text;text.append(span);}
    const english=document.createElement('span');english.lang='en';english.textContent=item.text;text.append(english);
    row.append(tag,text);return row;
  }));
  icons();
}

function render() {
  if(!state)return;
  const trial=state.trial,prepared=trial.phase==='ready',review=state.mode==='preview';
  const enteringLayout=layoutIntro?.trialId===trial.trial_id;
  document.body.classList.toggle('preview-mode',review);
  const stageName=state.stage==='practice'?'Practice':state.stage==='formal'?'Study':'Preview';
  $('trial-progress').textContent=stageName+' '+state.stage_number+' / '+state.stage_total;
  $('stage-label').textContent=stageName+(state.stage==='formal'?' · Block '+state.block+' ':'');
  $('stage-notice').textContent=state.stage==='preview'?'Researcher preview; excluded from analysis. Switch A/B/C/D to inspect each representation and its controls.':state.stage==='practice'?'Practice is excluded from study results. Ask the researcher about controls or coordinates. '+(trial.time_limit_seconds===null?'This scene has no time limit.':'Time limit: '+formatLimit(trial.time_limit_seconds)+'.'):state.block_start&&state.block>1?'Take about one minute of rest, then click “Start”. Study-trial answers are not revealed.':'Study trial: '+(trial.time_limit_seconds===null?'No time limit':'Per scene: '+formatLimit(trial.time_limit_seconds))+'. Work independently; you may revisit the material.';
  $('progress-fill').style.width=(state.stage_number/state.stage_total*100)+'%';
  $('task-placement-instruction').innerHTML=trial.reference_object_id?
    'The scene contains <strong>one preplaced, fixed reference object</strong> with its position and orientation already set. Use the material to place the other three objects in the target list.':
    'Use the reference material to place the four objects in the target list.';
  $('participant-label').textContent=`Participant ${state.participant_id}`;
  $('preview-badge').hidden=$('preview-switch').hidden=state.mode!=='preview';
  document.querySelectorAll('[data-condition]').forEach(el=>el.classList.toggle('active',el.dataset.condition===state.condition));
  $('preparation').hidden=enteringLayout||(review?ready&&!prepared:!prepared);$('experiment').hidden=(!enteringLayout&&prepared)||!ready;
  $('exports').hidden=state.saved_trials===0;
  if(trial.phase==='completed')$('confirm-dialog').close();
  $('completion-note').textContent=trial.phase==='completed'?(trial.timed_out?'Time is up. Your current layout has been saved.':'Your layout has been saved.')+(state.mode==='formal'&&state.trial_number===state.trial_total?' The placement tasks are complete. Rank the reference representations and explain your preference.':'') : '';
  if(ready&&(!prepared||enteringLayout)) {
    if(!$('object-tray').children.length)buildMaterials();
    // Ready responses withhold answer objects; show only the approved fixed reference.
    const objects=trial.objects||(materials.reference_object?[materials.reference_object]:[]);
    const signature=JSON.stringify([objects,trial.selected_id,state.placement_order]);
    if(signature!==renderSignature) {
      const shown=objects.map(obj=>({...obj,locked:isReference(obj.id)}));
      answer.update(shown,trial.selected_id,active(),state.placement_order);topView.update(shown,trial.selected_id,false,state.placement_order);
      reference?.update(materials.layout.objects,trial.selected_id,false);renderSignature=signature;
    }
    answer.active=active();
    // A single reference modality is authorized for each condition.
    $('reference-images').hidden=!materials.tabs.includes('images');
    $('reference-description').hidden=!materials.tabs.includes('description');
    $('reference-layout').hidden=!materials.tabs.includes('layout');
    $('reference-gaussian').hidden=!materials.tabs.includes('gaussian');
    if(materials.gaussian)gaussian?.mount();
    const view=trial.reference_image;
    if(materials.images[view]&&$('main-photo').getAttribute('src')!==materials.images[view].url)$('main-photo').src=materials.images[view].url;
    imageHighlights.select(materials.tabs.includes('images')?trial.selected_id:null,view);
    gaussian?.selectTarget(trial.selected_id);
    $('photo-caption').textContent=`View ${view+1}`;
    document.querySelectorAll('[data-view]').forEach(el=>el.classList.toggle('active',Number(el.dataset.view)===view));
    if(materials.images[view]&&trial.image_zoom_open&&active()){
      $('zoom-title').textContent=`View ${view+1}`;$('zoom-photo').src=materials.images[view].url;if(!$('photo-dialog').open)$('photo-dialog').showModal();
    }else $('photo-dialog').close();
    const count=taskObjects().filter(o=>o.position_code).length;$('placement-count').textContent=count+' / '+taskTargets().length+' placed'+(trial.reference_object_id?' · plus 1 fixed reference':'');
    document.querySelectorAll('[data-target]').forEach(el=>{
      el.classList.toggle('selected',el.dataset.target===trial.selected_id);
      el.setAttribute('aria-pressed',String(el.dataset.target===trial.selected_id));
      el.classList.toggle('placed',!!objects.find(o=>o.id===el.dataset.target)?.position_code);
    });
    document.querySelectorAll('[data-description-target],[data-orientation-target]').forEach(tag=>{
      const selected=(tag.dataset.descriptionTarget||tag.dataset.orientationTarget)===trial.selected_id;
      tag.classList.toggle('selected',selected);tag.setAttribute('aria-pressed',String(selected));
    });
    const obj=objects.find(o=>o.id===trial.selected_id);
    if(!answer?.drag)showPosition(obj?.id,obj?.position_code);
    for(const target of taskTargets()) {
      const placed=!!objects.find(o=>o.id===target.id)?.position_code;
      document.querySelector('[data-return="'+target.id+'"]').hidden=!placed;
      document.querySelector('[data-tray-status="'+target.id+'"]').textContent=placed?(target.id===trial.selected_id?'Selected · Click again to clear':'Placed · Click to select'):'Click to place';
    }
    $('adjust-tools').hidden=!obj?.position_code||isReference(obj?.id);
    $('heading-label').textContent=obj?.heading_code?'Orientation':'No orientation';
    $('locked-label').hidden=active()||enteringLayout;
    answer.resize();topView.resize();reference?.resize();
  }
  renderControls();updateTimer();
  if(state.mode==='formal'&&state.block_end&&trial.phase==='completed'&&!state.block_rated&&!$('ratings-dialog').open) {
    $('ratings-form').reset();
    document.querySelectorAll('[data-rating-output]').forEach(output=>output.textContent='5');
    $('ratings-dialog').showModal();
  }
  if(active()&&ready&&materialTrial===trial.trial_id&&recordedInterfaceTrial!==trial.trial_id) {
    recordedInterfaceTrial=trial.trial_id;
    send('page_visibility',{visible:!document.hidden,view:INTERFACE_REVISION});
  }
}

function renderControls() {
  if(!state)return;
  const phase=state.trial.phase,enabled=active()&&!busy;
  $('practice-tutorial-link').hidden=sessionDeleted||!(state.stage==='practice'||state.mode==='preview');
  $('start').hidden=phase!=='ready'||state.mode==='preview'||!!layoutIntro;$('start').disabled=!ready||!!busy;
  $('submit').hidden=phase!=='active';$('submit').disabled=!enabled;
  $('next').hidden=phase!=='completed'||state.trial_number>=state.trial_total;$('next').disabled=!!busy||sessionDeleted;
  $('save-status').textContent=layoutIntro?'Orbiting':busy?'Saving':phase==='active'?'Synced':phase==='completed'?'Saved':'Not started';
  const obj=state.trial.objects?.find(o=>o.id===state.trial.selected_id);
  $('undo').disabled=!enabled||!state.can_undo;$('reset').disabled=!enabled;
  for(const selector of ['[data-target]','[data-view]','[data-return]','#enlarge'])document.querySelectorAll(selector).forEach(el=>el.disabled=!enabled);
  document.querySelectorAll('[data-description-target],[data-orientation-target]').forEach(tag=>{
    tag.setAttribute('aria-disabled',String(!enabled));tag.tabIndex=enabled?0:-1;
  });
  updateCoordinates(obj?.position_code);
  document.querySelectorAll('[data-rotate]').forEach(el=>el.disabled=!enabled||!obj?.heading_code||isReference(obj?.id));
  document.querySelectorAll('[data-condition],#reference-direction-reset,#reference-home,#gaussian-direction-reset').forEach(el=>el.disabled=!!busy||sessionDeleted||!ready||!!layoutIntro);
  if(answer)answer.active=enabled;
  if(sessionDeleted){$('submit').disabled=$('next').disabled=true;$('locked-label').hidden=false;$('locked-label').querySelector('span').textContent='Link invalid · Controls locked';}
}

function formatLimit(seconds) {return seconds%60===0?(seconds/60)+' min':seconds+' s';}
function updateCoordinates(position,id=state?.trial.selected_id) {
  const enabled=active()&&!busy&&!!position&&!answer?.drag&&!isReference(id);
  for(const [axis,id] of [['x','x-value'],['z','z-value'],['y','height-value']]) {
    $(id).textContent=position?.[axis]??'—';
  }
  document.querySelectorAll('[data-move],[data-elevate]').forEach(button=>{
    const [axis,delta]=button.dataset.move?button.dataset.move.split(','):['y',button.dataset.elevate];
    button.disabled=!enabled||(Number(delta)<0&&position[axis]<=-2)||(Number(delta)>0&&position[axis]>=2);
  });
}

function showPosition(id,position) {
  const obj=state?.trial.objects?.find(o=>o.id===id);
  $('position-info').hidden=!obj||!position;
  updateCoordinates(position,id);
  if(!obj||!position)return;
  $('position-name').textContent=obj.id+' · '+obj.label+(isReference(obj.id)?' (fixed reference)':'');
  $('position-values').replaceChildren(...['x','y','z'].map(axis=>{
    const span=document.createElement('span');span.className='axis-'+axis;
    span.textContent=axis.toUpperCase()+' '+position[axis];return span;
  }));
  $('position-size').textContent='Size codes (fixed): W '+obj.size_code.w+' / H '+obj.size_code.h+' / D '+obj.size_code.d;
  $('position-heading').textContent=obj.heading_code?'Orientation X '+obj.heading_code.x+' / Z '+obj.heading_code.z:'No orientation';
}
function updateTimer() {
  if(!state)return;
  if(sessionDeleted){$('timer').textContent='Invalid';$('timer').classList.add('is-unlimited');return;}
  const trial=state.trial;
  $('timer').classList.toggle('is-unlimited',trial.time_limit_seconds===null);
  if(trial.time_limit_seconds===null){$('timer').textContent='Unlimited';$('timer').classList.remove('warning');return;}
  const left=trial.phase==='ready'?trial.time_limit_seconds:trial.phase==='completed'?Math.max(0,trial.time_limit_seconds-(Date.parse(trial.ended_at)-Date.parse(trial.started_at))/1000):Math.max(0,(trial.deadline_epoch*1000-performance.now()-clockOffset)/1000);
  $('timer').textContent=`${String(Math.floor(Math.ceil(left)/60)).padStart(2,'0')}:${String(Math.ceil(left)%60).padStart(2,'0')}`;
  $('timer').classList.toggle('warning',active()&&left<30);
}

function confirmAction(title,message,action,tone='primary') {
  $('confirm-title').textContent=title;$('confirm-message').textContent=message;
  $('confirm-dialog').dataset.tone=tone;
  $('accept-confirm').className=tone==='danger'?'danger-button':tone;
  $('accept-confirm').onclick=()=>{$('confirm-dialog').close();action();};$('confirm-dialog').showModal();
}

$('start').onclick=()=>{if(!busy)startTrial();};
$('undo').onclick=()=>send('undo');
$('reset').onclick=()=>confirmAction('Reset this layout?',state.trial.reference_object_id?'The three target objects will return to the tray. The fixed reference stays in place and the timer continues. You can undo this action.':'All objects will return to the tray and the timer will continue. You can undo this action.',()=>send('reset'),'warning');
$('submit').onclick=()=>{
  if(!active()||busy)return;
  const objects=taskObjects(),placed=objects.filter(obj=>obj.position_code).length;
  if(placed===0) {
    confirmAction('No objects placed. Submit anyway?','All '+objects.length+' objects are still unplaced. Submitting will save them as unanswered; you cannot edit afterward.',()=>send('submit'),'danger');
    return;
  }
  // Check the participant's current answer only: the reminder never compares against GT.
  const initial=objects.filter(obj=>{
    const target=materials.targets.find(target=>target.id===obj.id),heading=obj.heading_code;
    return obj.position_code&&target?.heading_required&&(!heading||heading.x===0&&heading.y===0&&heading.z===1);
  });
  const messages=[];
  if(placed<objects.length)messages.push('There are '+(objects.length-placed)+' unplaced objects. They will be saved as unanswered.');
  if(initial.length) {
    const names=initial.map(obj=>{
      const target=materials.targets.find(target=>target.id===obj.id);
      return obj.id+' · '+(target?.display_label||obj.label);
    });
    messages.push('These objects still have the initial orientation. It may be unchanged or may have been restored:'+'\n'+names.join('\n'));
    messages.push('If these orientations are intentional, you may submit.');
  }
  messages.push('You cannot edit after submitting.');
  confirmAction(initial.length?'Initial orientations remain. Submit?':'Submit this layout?',messages.join('\n\n'),()=>send('submit'),initial.length||placed<objects.length?'danger':'success');
};
$('cancel-confirm').onclick=()=>$('confirm-dialog').close();
$('enlarge').onclick=()=>send('image_zoom',{open:true});
$('close-photo').onclick=()=>send('image_zoom',{open:false});
$('photo-dialog').addEventListener('cancel',e=>{e.preventDefault();if(active())send('image_zoom',{open:false});else $('photo-dialog').close();});
$('camera-home').onclick=()=>{answer?.home();if(active())send('camera_reset',{view:'answer'});};
$('camera-direction-reset').onclick=()=>{answer?.resetDirection();if(active())send('camera_reset',{view:'answer-direction'});};
$('reference-home').onclick=()=>{reference?.home();if(active())send('camera_reset',{view:'reference'});};
$('reference-direction-reset').onclick=()=>{reference?.resetDirection();if(active())send('camera_reset',{view:'reference-direction'});};
$('gaussian-home').onclick=()=>{gaussian?.home();if(active())send('camera_reset',{view:'gaussian'});};
$('gaussian-direction-reset').onclick=()=>{gaussian?.resetDirection();if(active())send('camera_reset',{view:'gaussian-direction'});};
function selectObject(id,{toggle=false}={}) {
  if(!active()||busy)return;
  const next=toggle&&state.trial.selected_id===id?null:id;
  if(next!==state.trial.selected_id)send('select',{id:next});
}
function moveSelected(axis,delta) {
  if(!active()||busy||answer?.drag)return;
  const obj=state.trial.objects.find(o=>o.id===state.trial.selected_id);
  if(!obj?.position_code||isReference(obj.id))return;
  const position_code={...obj.position_code};
  position_code[axis]=Math.max(-2,Math.min(2,position_code[axis]+delta));
  if(position_code[axis]!==obj.position_code[axis])send('move',{id:obj.id,position_code});
}
document.querySelectorAll('[data-move]').forEach(button=>button.onclick=()=>{
  const [axis,delta]=button.dataset.move.split(',');moveSelected(axis,Number(delta));
});
document.querySelector('.answer-panel').addEventListener('keydown',event=>{
  const keys={ArrowLeft:['x',-1],ArrowRight:['x',1],ArrowUp:['z',1],ArrowDown:['z',-1]};
  if(!keys[event.key]||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey||!active())return;
  if(event.target.closest('input,textarea,select,[contenteditable="true"]')||document.querySelector('dialog[open]'))return;
  const obj=state.trial.objects.find(o=>o.id===state.trial.selected_id);
  if(!obj?.position_code)return;
  event.preventDefault();moveSelected(...keys[event.key]);
});
for(const type of ['elevate','rotate'])document.querySelectorAll(`[data-${type}]`).forEach(button=>button.onclick=()=>send(type,{id:state.trial.selected_id,delta:Number(button.dataset[type])}));
document.querySelectorAll('[data-export]').forEach(button=>button.onclick=()=>{location.href=base+'/export?format='+button.dataset.export;});

async function changeTrial(path,payload) {
  busy++;renderControls();
  try {const value=await api(path,payload);destroyTrial();adopt(value);await loadMaterials();error('');}
  catch(e){error(e.message);}
  finally{busy--;renderControls();}
}
$('next').onclick=()=>changeTrial('/next',{trial_id:state.trial.trial_id});
document.querySelectorAll('[data-condition]').forEach(button=>button.onclick=()=>{
  if(button.dataset.condition!==state.condition)changeTrial('/condition',{condition:button.dataset.condition});
});
document.addEventListener('visibilitychange',()=>{if(active())send('page_visibility',{visible:!document.hidden,view:INTERFACE_REVISION});});

setInterval(updateTimer,200);
let polling=false;
setInterval(async()=>{
  if(!state||busy||polling||!active())return;polling=true;
  try{const value=await api();if(!busy&&(value.trial.trial_id!==state.trial.trial_id||value.trial.revision>=state.trial.revision))await reconcile(value);}
  catch(e){error(sessionDeleted?e.message:'Connection lost; the timer continues. Reconnect before continuing. Unconfirmed changes are not recorded.');}
  finally{polling=false;}
},1500);


const ratingNames=[
  ['mental','Mental demand','Very low — Very high'],['physical','Physical demand','Very low — Very high'],
  ['temporal','Time pressure','Very low — Very high'],['performance','Perceived performance','0 Very unsuccessful — 10 Very successful']
];
$('experience-fields').replaceChildren(...ratingNames.map(([key,name,anchors])=>{
  const label=document.createElement('label');label.className='field rating-field';
  const title=document.createElement('span');title.textContent=name+' ('+anchors+')';
  const scale=document.createElement('div');scale.className='rating-scale';
  const ticks=document.createElement('div');ticks.className='rating-ticks';ticks.setAttribute('aria-hidden','true');
  for(let n=0;n<=10;n++){const tick=document.createElement('span');tick.textContent=n;ticks.append(tick);}
  const slider=document.createElement('input');slider.type='range';slider.min=0;slider.max=10;slider.step=1;slider.value=5;slider.dataset.rating=key;
  slider.setAttribute('aria-label',name);
  const output=document.createElement('output');output.dataset.ratingOutput=key;output.textContent='5';
  slider.oninput=()=>output.textContent=slider.value;scale.append(slider,ticks);label.append(title,scale,output);return label;
}));
$('ratings-dialog').addEventListener('cancel',event=>event.preventDefault());
$('ratings-form').onsubmit=async event=>{
  event.preventDefault();
  const ratings=Object.fromEntries([...document.querySelectorAll('[data-rating]')].map(el=>[el.dataset.rating,Number(el.value)]));
  try {
    adopt(await api('/ratings',{trial_id:state.trial.trial_id,ratings,ease:Number($('ease-rating').value)}));
    $('ratings-dialog').close();$('ratings-error').textContent='';
  } catch(e) {$('ratings-error').textContent=e.message;}
};

async function init() {
  icons();
  if(!sessionId){$('ready-status').textContent='Use the personal study link provided by the researcher.';return;}
  try{adopt(await api());if(leavingForFeedback)return;const resumed=active();await loadMaterials();if(resumed&&active())await send('reload');}
  catch(e){error(e.message);$('ready-status').textContent=sessionDeleted?'This link is invalid. Ask the researcher for a new one.':'Material loading failed. Refresh or contact the researcher.';}
}
init();
