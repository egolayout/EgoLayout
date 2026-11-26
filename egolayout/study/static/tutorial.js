const sizeButton=document.getElementById('tutorial-original-size');
sizeButton.onclick=()=>{
  const original=document.body.classList.toggle('is-original');
  sizeButton.setAttribute('aria-pressed',String(original));
  sizeButton.querySelector('span').textContent=original?'Fit to page':'Original size';
  document.querySelectorAll('.tutorial-screenshot').forEach(frame=>{frame.scrollLeft=0;});
};
document.getElementById('return-to-experiment').onclick=()=>{
  document.getElementById('tutorial-return-hint').hidden=false;
  window.close();
};
window.lucide?.createIcons();
