import * as THREE from 'three';

export const TARGET_BOUNDS_REVISION='target-bounds-20261026-v1';
export const targetKey=targets=>targets.map(target=>target.id+':'+target.label).join('|');
const metadataCache=new Map();
const edgePairs=[];
for(let a=0;a<8;a++)for(let b=a+1;b<8;b++)if([1,2,4].includes(a^b))edgePairs.push([a,b]);
const svgNode=name=>document.createElementNS('http://www.w3.org/2000/svg',name);

export class ImageTargetHighlights {
  constructor(mainImage,zoomImage,referencePanel) {
    this.slots=[];this.sequence=0;this.objects={};this.targets=[];this.selectedId=null;this.view=0;
    const stage=document.createElement('div');stage.className='photo-zoom-stage';
    zoomImage.replaceWith(stage);stage.append(zoomImage);
    this.status=document.createElement('p');this.status.className='target-highlight-status';this.status.hidden=true;
    this.status.setAttribute('role','status');referencePanel.append(this.status);
    this.addSlot(mainImage,null);this.addSlot(zoomImage,null);
    this.observer=new ResizeObserver(()=>this.render());
    for(const slot of this.slots)this.observer.observe(slot.image);
  }

  addSlot(image,view) {
    const layer=document.createElement('span');layer.className='image-target-layer';layer.hidden=true;
    layer.setAttribute('aria-hidden','true');
    const box=document.createElement('span');box.className='image-target-box';
    const label=document.createElement('span');label.className='image-target-label';box.append(label);layer.append(box);
    image.parentElement.append(layer);
    const slot={image,view,layer,box,label,onLoad:()=>this.render()};
    image.addEventListener('load',slot.onLoad);this.slots.push(slot);
    return slot;
  }

  thumbnails(buttons) {
    for(const slot of this.slots.filter(slot=>slot.view!==null)) {
      this.observer.unobserve(slot.image);slot.image.removeEventListener('load',slot.onLoad);slot.layer.remove();
    }
    this.slots=this.slots.filter(slot=>slot.view===null);
    buttons.forEach((button,index)=>{
      const slot=this.addSlot(button.querySelector('img'),index);this.observer.observe(slot.image);
    });
    this.render();
  }

  clear() {
    this.sequence++;this.objects={};this.targets=[];this.selectedId=null;
    this.status.hidden=true;for(const slot of this.slots)slot.layer.hidden=true;
  }

  async load(materials) {
    this.clear();this.targets=materials.targets;
    if(!materials.highlight_url)return;
    const sequence=this.sequence,url=materials.highlight_url;
    if(!metadataCache.has(url))metadataCache.set(url,fetch(url,{cache:'no-store'}).then(response=>{
      if(!response.ok)throw new Error('Reference bounds unavailable.');return response.json();
    }).catch(()=>null));
    const data=await metadataCache.get(url);
    if(sequence!==this.sequence)return;
    if(data?.version===TARGET_BOUNDS_REVISION&&data.scene_id===materials.scene_id&&
       JSON.stringify(data.image_names)===JSON.stringify(materials.images.map(image=>image.name))) {
      this.objects=data.variants[targetKey(materials.targets)]||{};
    }
    this.render();
  }

  select(id,view=0) {this.selectedId=id;this.view=view;this.render();}

  render() {
    const object=this.objects[this.selectedId];
    const target=this.targets.find(target=>target.id===this.selectedId);
    for(const slot of this.slots) {
      slot.layer.hidden=true;
      const bounds=object?.views[slot.view??this.view],image=slot.image;
      if(!bounds||!image.naturalWidth||!image.clientWidth||!image.clientHeight)continue;
      const rect=image.getBoundingClientRect(),parent=image.parentElement.getBoundingClientRect();
      const scale=Math.min(rect.width/image.naturalWidth,rect.height/image.naturalHeight);
      const width=image.naturalWidth*scale,height=image.naturalHeight*scale;
      const left=rect.left-parent.left-image.parentElement.clientLeft+(rect.width-width)/2;
      const top=rect.top-parent.top-image.parentElement.clientTop+(rect.height-height)/2;
      Object.assign(slot.layer.style,{left:left+'px',top:top+'px',width:width+'px',height:height+'px'});
      Object.assign(slot.box.style,{left:bounds[0]*100+'%',top:bounds[1]*100+'%',
        width:(bounds[2]-bounds[0])*100+'%',height:(bounds[3]-bounds[1])*100+'%'});
      slot.box.dataset.target=this.selectedId;
      slot.label.textContent=slot.view===null?this.selectedId+' · '+(target?.display_label||target?.label||object.label):this.selectedId;
      slot.layer.hidden=false;
    }
    this.status.hidden=!this.selectedId;
    this.status.textContent=!this.selectedId?'':!object?'No bounding-box annotation is available for this object.':
      object.views[this.view]?'The red box marks '+this.selectedId+'; switch views if it is occluded.':
        this.selectedId+' is not visible in this view. Switch to another view.';
  }
}

export class GaussianTargetHighlights {
  constructor(host,camera,metadata,targets) {
    this.host=host;this.camera=camera;this.objects=metadata?.version===TARGET_BOUNDS_REVISION?
      metadata.variants?.[targetKey(targets)]||{}:{};
    this.targets=targets;this.selectedId=null;this.dirty=true;
    this.lastCamera=new THREE.Matrix4();this.lastProjection=new THREE.Matrix4();
    this.svg=svgNode('svg');this.svg.classList.add('gaussian-target-overlay');this.svg.setAttribute('aria-hidden','true');
    this.halo=svgNode('path');this.halo.classList.add('gaussian-target-halo');
    this.path=svgNode('path');this.path.classList.add('gaussian-target-wire');
    this.svg.append(this.halo,this.path);this.svg.toggleAttribute('hidden',true);
    this.label=document.createElement('span');this.label.className='gaussian-target-label';this.label.hidden=true;
    host.append(this.svg,this.label);
  }

  select(id) {if(this.selectedId===id)return;this.selectedId=id;this.dirty=true;this.update();}

  update() {
    const object=this.objects[this.selectedId],width=this.host.clientWidth,height=this.host.clientHeight;
    if(!object||!width||!height){this.svg.toggleAttribute('hidden',true);this.label.hidden=true;return;}
    this.camera.updateMatrixWorld();
    if(!this.dirty&&this.lastWidth===width&&this.lastHeight===height&&
       this.lastCamera.equals(this.camera.matrixWorld)&&this.lastProjection.equals(this.camera.projectionMatrix))return;
    this.dirty=false;this.lastWidth=width;this.lastHeight=height;
    this.lastCamera.copy(this.camera.matrixWorld);this.lastProjection.copy(this.camera.projectionMatrix);
    this.svg.setAttribute('viewBox','0 0 '+width+' '+height);
    this.svg.dataset.target=this.selectedId;
    const points=object.corners.map(point=>new THREE.Vector3().fromArray(point).applyMatrix4(this.camera.matrixWorldInverse));
    const near=-Math.max(.001,this.camera.near),screen=[],segments=[];
    const project=point=>{
      const p=point.clone().applyMatrix4(this.camera.projectionMatrix);
      return [(p.x+1)*width/2,(1-p.y)*height/2];
    };
    for(const [a,b] of edgePairs) {
      let start=points[a].clone(),end=points[b].clone();
      if(start.z>near&&end.z>near)continue;
      if((start.z>near)!==(end.z>near)) {
        const clipped=start.clone().lerp(end,(near-start.z)/(end.z-start.z));
        if(start.z>near)start=clipped;else end=clipped;
      }
      const line=[project(start),project(end)];
      if(!line.flat().every(Number.isFinite))continue;
      screen.push(...line);
      segments.push('M'+line[0].join(',')+'L'+line[1].join(','));
    }
    if(!screen.length){this.svg.toggleAttribute('hidden',true);this.label.hidden=true;return;}
    const xs=screen.map(p=>p[0]),ys=screen.map(p=>p[1]);
    const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
    const visible=maxX>=0&&minX<=width&&maxY>=0&&minY<=height;
    this.svg.toggleAttribute('hidden',!visible);this.label.hidden=!visible;
    const path=segments.join('');this.halo.setAttribute('d',path);this.path.setAttribute('d',path);
    const target=this.targets.find(target=>target.id===this.selectedId);
    this.label.textContent=this.selectedId+' · '+(target?.display_label||target?.label||object.label);
    this.label.style.left=Math.max(5,Math.min(width-125,minX))+'px';
    this.label.style.top=Math.max(5,Math.min(height-28,minY-25))+'px';
  }

  dispose() {this.svg.remove();this.label.remove();this.objects={};}
}
