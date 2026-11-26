const $=id=>document.getElementById(id);
const sessionId=new URLSearchParams(location.search).get('session');
const base='/api/sessions/'+encodeURIComponent(sessionId||'');
let state,busy=false;
let ranking=['','','',''];
const error=message=>{$('feedback-error').textContent=message;$('feedback-error').hidden=!message;};

async function api(data) {
  const response=await fetch(base+(data?'/feedback':''),{
    method:data?'POST':'GET',headers:data?{'Content-Type':'application/json'}:{},
    body:data?JSON.stringify(data):undefined
  });
  const result=await response.json();
  if(!response.ok)throw new Error(response.status===404?'This study link is invalid or its record was deleted. Contact the researcher.':result.error||'Saving failed. Please retry.');
  return result;
}

function render(value) {
  state=value;
  $('feedback-participant').textContent='Participant '+state.participant_id;
  $('feedback-status').hidden=true;
  $('feedback-content').hidden=$('feedback-thanks').hidden=true;
  if(!state.feedback_status?.available) {
    $('feedback-status').textContent='Complete all placement trials and block ratings before providing feedback.';
    $('feedback-status').hidden=false;$('return-to-study').hidden=false;
    $('return-to-study').href='/?session='+encodeURIComponent(sessionId);
    return;
  }
  const submitted=state.feedback_status.submitted;
  $('return-to-study').hidden=true;
  $('feedback-content').hidden=submitted;$('feedback-thanks').hidden=!submitted;
  $('feedback-stage').textContent=submitted?'Completed':'Study feedback';
  if(submitted)$('feedback-thanks').focus({preventScroll:true});
}

function updateRanking(select) {
  const index=Number(select.dataset.rank),value=select.value,previous=ranking[index];
  const other=value?ranking.findIndex((item,i)=>i!==index&&item===value):-1;
  if(other!==-1)ranking[other]=previous;
  ranking[index]=value;
  document.querySelectorAll('[data-rank]').forEach((control,i)=>{control.value=ranking[i];});
  const complete=ranking.every(Boolean);
  $('ranking-status').textContent=other!==-1?
    'Swapped rank '+(index+1)+' with rank '+(other+1)+'.':complete?'Ranking complete.':'';
}

document.querySelectorAll('[data-rank]').forEach(select=>select.onchange=()=>updateRanking(select));
window.addEventListener('pageshow',()=>{ranking=[...document.querySelectorAll('[data-rank]')].map(select=>select.value);});
$('feedback-reason').oninput=()=>$('feedback-reason').setCustomValidity('');
$('participant-feedback-form').onsubmit=async event=>{
  event.preventDefault();
  if(busy||!state?.feedback_status?.available||state.feedback_status.submitted)return;
  ranking=[...document.querySelectorAll('[data-rank]')].map(select=>select.value);
  const reason=$('feedback-reason').value.trim();
  if(ranking.some(value=>!value)||new Set(ranking).size!==4) {
    error('Rank the four representations from 1 to 4, using each exactly once.');return;
  }
  if(!reason) {
    $('feedback-reason').setCustomValidity('Briefly explain the reasons for your ranking.');
    $('feedback-reason').reportValidity();return;
  }
  busy=true;error('');
  $('feedback-ranking').disabled=$('feedback-reason').disabled=$('feedback-submit').disabled=true;
  $('feedback-submit').textContent='Saving…';
  try {render(await api({ranking:[...ranking],reason}));}
  catch(e){error(e instanceof TypeError?'Connection lost. Feedback has not been confirmed as saved; please retry.':e.message||'Saving failed. Please retry.');}
  finally {
    busy=false;$('feedback-ranking').disabled=$('feedback-reason').disabled=$('feedback-submit').disabled=false;
    $('feedback-submit').textContent='Submit and finish';
  }
};

window.lucide?.createIcons();
if(!sessionId) {
  $('feedback-status').textContent='Use the personal study link provided by the researcher.';
} else {
  api().then(render).catch(e=>{$('feedback-status').textContent=e.message;});
}
