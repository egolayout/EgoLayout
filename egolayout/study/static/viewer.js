import * as THREE from 'three';
import { OrbitControls } from '/vendor/OrbitControls.js';

export const COLORS = ['#397d9c', '#b17351', '#71944f', '#926aaa', '#c1903d', '#4c998c', '#b5687a', '#657fab'];
export const colorFor = id => COLORS[(Number(id.replace(/\D/g, '')) - 1 + COLORS.length) % COLORS.length];
export const codeVector = p => new THREE.Vector3(p.x, p.y, -p.z);
const clamp = v => Math.max(-2, Math.min(2, Math.round(v)));

function disposeTree(root) {
  root.traverse(item => {
    item.geometry?.dispose();
    const materials = Array.isArray(item.material) ? item.material : [item.material];
    for (const material of materials) {material?.map?.dispose();material?.dispose();}
  });
}

export function categoryIcon(label) {
  if (/table_lamp|desk_lamp/.test(label)) return 'lamp-desk';
  if (/floor_lamp|standing_lamp/.test(label)) return 'lamp-floor';
  if (/lamp/.test(label)) return 'lamp';
  if (/headboard/.test(label)) return 'panel-top';
  if (/bed/.test(label) && !/table/.test(label)) return 'bed-double';
  if (/office_chair|sofa_chair/.test(label)) return 'armchair';
  if (/sofa|couch/.test(label)) return 'sofa';
  if (/chair|seat/.test(label)) return 'armchair';
  if (/table|desk|console/.test(label)) return 'table';
  if (/television|monitor|screen|^tv$/.test(label)) return 'tv';
  if (/plant|flower/.test(label)) return 'sprout';
  if (/book|shelf|storage_rack/.test(label)) return 'library-big';
  if (/cupboard|cabinet|wardrobe/.test(label)) return 'archive';
  if (/coffee/.test(label)) return 'coffee';
  if (/microwave/.test(label)) return 'microwave';
  if (/dishwasher/.test(label)) return 'washing-machine';
  if (/drying_rack/.test(label)) return 'utensils';
  if (/sink/.test(label)) return 'bath';
  if (/kettle|oven/.test(label)) return 'cooking-pot';
  if (/stove|hob|cooktop/.test(label)) return 'flame';
  if (/heater/.test(label)) return 'heater';
  if (/guitar/.test(label)) return 'guitar';
  if (/picture/.test(label)) return 'image';
  if (/mirror/.test(label)) return 'rectangle-vertical';
  if (/whiteboard|blackboard/.test(label)) return 'presentation';
  if (/helmet/.test(label)) return 'hard-hat';
  if (/coat/.test(label)) return 'shirt';
  if (/printer/.test(label)) return 'printer';
  if (/rug/.test(label)) return 'rectangle-horizontal';
  if (/blind|curtain/.test(label)) return 'blinds';
  if (/ladder/.test(label)) return 'ladder';
  if (/trolley/.test(label)) return 'shopping-cart';
  return 'box';
}

export function createCategoryIcon(label,attrs={}) {
  const name=categoryIcon(label).split('-').map(v=>v[0].toUpperCase()+v.slice(1)).join('');
  const ladder=[['path',{d:'M7 3v18M17 3v18M7 6h10M7 10h10M7 14h10M7 18h10'}]];
  const node=name==='Ladder'?['svg',window.lucide.icons.Box[1],ladder]:window.lucide.icons[name]||window.lucide.icons.Box;
  return window.lucide.createElement([node[0],{...node[1],...attrs},node[2]]);
}
function iconMarker(label,color,onReady) {
  const icon=createCategoryIcon(label,{'stroke':color,'stroke-width':1.7,width:80,height:80,x:24,y:24});
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128"><circle cx="64" cy="64" r="60" fill="white" stroke="'+color+'" stroke-width="4"/>'+new XMLSerializer().serializeToString(icon)+'</svg>';
  const texture=new THREE.TextureLoader().load('data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg),onReady);
  texture.colorSpace=THREE.SRGBColorSpace;
  const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,transparent:true,depthTest:true,depthWrite:false}));
  sprite.scale.set(0.72,0.72,1);
  sprite.userData.markerKind='category-icon';
  return sprite;
}

function selectionHalo() {
  const canvas=document.createElement('canvas');canvas.width=128;canvas.height=128;
  const ctx=canvas.getContext('2d');
  ctx.strokeStyle='#d83c45';ctx.lineWidth=6;ctx.shadowColor='#ef7a82';ctx.shadowBlur=10;
  ctx.beginPath();ctx.arc(64,64,53,0,Math.PI*2);ctx.stroke();
  const texture=new THREE.CanvasTexture(canvas);texture.colorSpace=THREE.SRGBColorSpace;
  const halo=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,transparent:true,depthWrite:false}));
  halo.scale.set(0.96,0.96,1);halo.renderOrder=1;halo.visible=false;
  return halo;
}

const PROJECTION_FLOOR=-2.585;
function depthCue(color) {
  const group=new THREE.Group();group.name='answer-depth-cues';
  const canvas=document.createElement('canvas');canvas.width=64;canvas.height=64;
  const ctx=canvas.getContext('2d'),gradient=ctx.createRadialGradient(32,32,4,32,32,32);
  gradient.addColorStop(0,'rgba(255,255,255,.65)');gradient.addColorStop(1,'rgba(255,255,255,0)');
  ctx.fillStyle=gradient;ctx.fillRect(0,0,64,64);
  const texture=new THREE.CanvasTexture(canvas);
  const shadow=new THREE.Mesh(new THREE.PlaneGeometry(1.05,1.05),
    new THREE.MeshBasicMaterial({map:texture,color,transparent:true,opacity:.4,depthWrite:false,side:THREE.DoubleSide}));
  shadow.rotation.x=-Math.PI/2;
  const footprint=new THREE.Mesh(new THREE.RingGeometry(.25,.28,40),
    new THREE.MeshBasicMaterial({color,transparent:true,opacity:.3,depthWrite:false,side:THREE.DoubleSide}));
  footprint.rotation.x=-Math.PI/2;
  const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3()]),
    new THREE.LineDashedMaterial({color,transparent:true,opacity:.3,depthWrite:false,dashSize:.07,gapSize:.05}));
  const guides=new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(Array.from({length:4},()=>new THREE.Vector3())),
    new THREE.LineDashedMaterial({color:0xd83c45,transparent:true,opacity:.35,depthWrite:false,dashSize:.07,gapSize:.05}));
  guides.visible=false;group.add(shadow,footprint,line,guides);
  return {group,shadow,footprint,line,guides,color,last:''};
}

function referenceSelectionFrame(dims) {
  const frame=new THREE.Group();frame.name='reference-selection-frame';frame.visible=false;
  const envelope=dims.clone().addScalar(0.065),thickness=0.028;
  // Solid thin bars keep a visible outline on platforms that ignore line widths.
  for(let axis=0;axis<3;axis++) {
    const other=[0,1,2].filter(value=>value!==axis);
    for(const a of [-1,1])for(const b of [-1,1]) {
      const size=new THREE.Vector3(thickness,thickness,thickness);
      size.setComponent(axis,envelope.getComponent(axis)+thickness);
      const bar=new THREE.Mesh(new THREE.BoxGeometry(size.x,size.y,size.z),
        new THREE.MeshBasicMaterial({color:0xd83c45,transparent:true,opacity:0.95,
          depthTest:false,depthWrite:false,toneMapped:false}));
      bar.position.setComponent(other[0],a*envelope.getComponent(other[0])/2);
      bar.position.setComponent(other[1],b*envelope.getComponent(other[1])/2);
      bar.renderOrder=10;frame.add(bar);
    }
  }
  return frame;
}

export class LayoutViewer {
  constructor(container, {top=false, readonly=false, boxes=false, onSelect=()=>{}, onMove=()=>{}, onTransform=()=>{}, onCamera=()=>{}}={}) {
    this.container=container; this.top=top; this.readonly=readonly; this.boxes=boxes;
    this.onSelect=onSelect; this.onMove=onMove; this.onTransform=onTransform; this.onCamera=onCamera; this.entries=new Map(); this.active=false;
    this.scene=new THREE.Scene(); this.scene.background=new THREE.Color(top?'#fafafa':'#f6f7f8');
    this.renderer=new THREE.WebGLRenderer({antialias:true, alpha:false});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
    this.renderer.outputColorSpace=THREE.SRGBColorSpace;
    if(boxes) {
      this.renderer.toneMapping=THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure=1.05;
      this.renderer.shadowMap.enabled=true;
      this.renderer.shadowMap.type=THREE.PCFSoftShadowMap;
    }
    // Drawing-buffer pixels include DPR; CSS pixels must match the projection and pointer bounds.
    this.renderer.domElement.style.cssText='position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none';
    this.renderer.domElement.setAttribute('aria-label', top?'Workspace top view':boxes?'Read-only reference layout':'3D placement workspace');
    if(!readonly&&!top)this.renderer.domElement.tabIndex=0;
    container.append(this.renderer.domElement);
    this.labels=document.createElement('div'); this.labels.style.cssText='position:absolute;inset:0;pointer-events:none;overflow:hidden'; container.append(this.labels);
    if(!boxes&&!top) {
      this.depthLegend=document.createElement('span');this.depthLegend.className='depth-cue-legend';
      this.depthLegend.textContent='Shadow: floor projection · Dashed line: height';container.append(this.depthLegend);
    }
    this.camera=new THREE.OrthographicCamera(-4,4,4,-4,0.05,100);
    this.scene.add(new THREE.HemisphereLight(0xffffff,0xa8adb3,boxes?0.95:2.4));
    const light=new THREE.DirectionalLight(0xffffff,boxes?3.0:2);
    light.position.set(...(boxes?[-3.5,7,5]:[4,8,6])); this.scene.add(light);
    if(boxes) {
      light.castShadow=true;
      light.shadow.mapSize.set(1024,1024);
      Object.assign(light.shadow.camera,{left:-4.5,right:4.5,top:4.5,bottom:-4.5,near:0.5,far:22});
      light.shadow.camera.updateProjectionMatrix();
      light.shadow.bias=-0.0003;light.shadow.normalBias=0.025;light.shadow.radius=2;
      const fill=new THREE.DirectionalLight(0xffffff,0.5);fill.position.set(5,3,-4);this.scene.add(fill);
    }
    if(!boxes) {
      const grid=new THREE.GridHelper(6,6,0xb4bac1,0xd8dce1); grid.position.y=-2.6;this.scene.add(grid);
    }
    const plane=new THREE.Mesh(new THREE.PlaneGeometry(6,6),new THREE.MeshStandardMaterial({color:0xe9ecef,roughness:1}));
    plane.rotation.x=-Math.PI/2; plane.position.y=-2.61;this.scene.add(plane);
    if(boxes) {
      const shadowPlane=new THREE.Mesh(new THREE.PlaneGeometry(6,6),
        new THREE.ShadowMaterial({color:0x405366,opacity:0.22,depthWrite:false}));
      shadowPlane.rotation.x=-Math.PI/2;shadowPlane.position.y=-2.605;
      shadowPlane.receiveShadow=true;this.scene.add(shadowPlane);

      // A dense dashed outline marks the valid [-2,2] reference volume.
      const limit=2,points=[];
      for(const a of [-limit,limit]) {
        for(const b of [-limit,limit]) {
          points.push(a,-limit,b,a,limit,b);
          points.push(-limit,a,b,limit,a,b);
          points.push(a,b,-limit,a,b,limit);
        }
      }
      const outlineGeometry=new THREE.BufferGeometry();
      outlineGeometry.setAttribute('position',new THREE.Float32BufferAttribute(points,3));
      const outline=new THREE.LineSegments(outlineGeometry,new THREE.LineDashedMaterial({
        color:0x8ea5b8,transparent:true,opacity:0.38,depthWrite:false,toneMapped:false,
        dashSize:0.08,gapSize:0.04
      }));
      outline.name='reference-grid-outline';outline.computeLineDistances();
      const crossPoints=[];
      for(const a of [-limit,0,limit]) {
        for(const b of [-limit,0,limit]) {
          if(a!==0&&b!==0)continue;
          crossPoints.push(a,-limit,b,a,limit,b);
          crossPoints.push(-limit,a,b,limit,a,b);
          crossPoints.push(a,b,-limit,a,b,limit);
        }
      }
      const crossGeometry=new THREE.BufferGeometry();
      crossGeometry.setAttribute('position',new THREE.Float32BufferAttribute(crossPoints,3));
      const cross=new THREE.LineSegments(crossGeometry,new THREE.LineDashedMaterial({
        color:0x8ea5b8,transparent:true,opacity:0.28,depthWrite:false,toneMapped:false,
        dashSize:0.08,gapSize:0.04
      }));
      cross.name='reference-grid-cross';cross.computeLineDistances();
      const volumeGrid=new THREE.Group();
      volumeGrid.name='reference-volume-grid';volumeGrid.add(outline,cross);
      this.scene.add(volumeGrid);
    }
    for (const [axis,end,color] of [['X',new THREE.Vector3(2.8,0,0),0x5c80b1],['Y',new THREE.Vector3(0,2.8,0),0x4d947a],['Z',new THREE.Vector3(0,0,-2.8),0xd83b45]]) {
      if(top&&axis==='Y')continue;
      const arrow=new THREE.ArrowHelper(end.clone().normalize(),new THREE.Vector3(),2.8,color,0.12,0.065);
      if(axis==='X'||axis==='Z') {
        arrow.line.material.toneMapped=false;arrow.cone.material.toneMapped=false;
      }
      this.scene.add(arrow);
      const tag=document.createElement('span'); tag.className='object-tag axis-label'; tag.textContent='+'+axis; tag.style.color='#'+color.toString(16); this.labels.append(tag);
      (this.axisTags??=[]).push({tag,position:end,axis});
    }
    const origin=new THREE.Mesh(new THREE.SphereGeometry(0.045,12,8),new THREE.MeshBasicMaterial({color:0x535a63})); this.scene.add(origin);
    if(!top){const tag=document.createElement('span');tag.className='object-tag';tag.textContent='O';this.labels.append(tag);this.axisTags.push({tag,position:new THREE.Vector3(0,-0.16,0)});}
    if (!top) {
      this.controls=new OrbitControls(this.camera,this.renderer.domElement);
      this.controls.enableDamping=false; this.controls.enablePan=true; this.controls.screenSpacePanning=true;
      this.controls.minZoom=0.7; this.controls.maxZoom=4;
      this.controls.minPolarAngle=0.15; this.controls.maxPolarAngle=Math.PI/2-0.04;
      this.controls.addEventListener('change',()=>this.requestRender());
      this.controls.addEventListener('end',()=>this.onCamera());
    }
    this.home(); this.observer=new ResizeObserver(()=>this.resize()); this.observer.observe(container);
    this.pointerDown=e=>this.down(e); this.pointerMove=e=>this.move(e); this.pointerUp=e=>this.up(e);
    this.cancelPointer=()=>{
      const id=this.drag?.id;this.drag=null;if(this.controls)this.controls.enabled=true;
      this.update(this.objects||[],this.selectedId,this.active);
      if(id)this.onTransform(id,this.objects.find(obj=>obj.id===id)?.position_code);
    };
    if (!readonly && !top) {
      this.renderer.domElement.addEventListener('pointerdown',this.pointerDown,true);
      this.renderer.domElement.addEventListener('pointermove',this.pointerMove);
      this.renderer.domElement.addEventListener('pointerup',this.pointerUp);
      this.renderer.domElement.addEventListener('pointercancel',this.cancelPointer);
    }
    this.resize();
  }

  home() {
    this.camera.zoom=1;
    // Center the visible work volume, including its floor, without shifting object coordinates.
    const target=new THREE.Vector3(0,this.top?0:-0.65,0);
    this.camera.position.set(...(this.top?[0,12,0]:[5.6,4.8,7.8])).add(target);
    this.camera.up.set(...(this.top?[0,0,-1]:[0,1,0]));
    this.camera.lookAt(target); this.controls?.target.copy(target); this.controls?.update();
    this.camera.updateProjectionMatrix(); this.requestRender();
  }

  resetDirection() {
    if(!this.controls||this.top)return;
    // Keep the orbit target (pan), orbit distance and orthographic zoom.
    const radius=this.camera.position.distanceTo(this.controls.target);
    const direction=new THREE.Vector3(5.6,4.8,7.8).normalize();
    this.camera.position.copy(this.controls.target).addScaledVector(direction,radius);
    this.camera.up.set(0,1,0);
    this.camera.lookAt(this.controls.target);this.controls.update();this.requestRender();
  }

  stopOrbit() {
    this.orbitJob?.finish(false);
  }

  orbitOnce({duration=4500,onProgress=()=>{}}={}) {
    if(!this.boxes||!this.controls||this.destroyed)return Promise.resolve(false);
    this.stopOrbit();
    const camera=this.camera,controls=this.controls;
    const initial={position:camera.position.clone(),quaternion:camera.quaternion.clone(),
      up:camera.up.clone(),target:controls.target.clone(),zoom:camera.zoom,enabled:controls.enabled};
    const offset=initial.position.clone().sub(initial.target),axis=new THREE.Vector3(0,1,0);
    controls.enabled=false;
    return new Promise(resolve=>{
      const job={frame:0,elapsed:0,last:null,finish:null};
      job.finish=complete=>{
        if(this.orbitJob!==job)return;
        cancelAnimationFrame(job.frame);this.orbitJob=null;
        camera.position.copy(initial.position);camera.up.copy(initial.up);camera.zoom=initial.zoom;
        controls.target.copy(initial.target);controls.enabled=initial.enabled;controls.update();
        camera.quaternion.copy(initial.quaternion);camera.updateProjectionMatrix();
        if(complete)onProgress(1);
        this.requestRender();resolve(complete);
      };
      this.orbitJob=job;onProgress(0);
      const tick=now=>{
        if(this.orbitJob!==job)return;
        if(this.destroyed){job.finish(false);return;}
        if(job.last!==null&&!document.hidden)job.elapsed+=Math.min(100,Math.max(0,now-job.last));
        job.last=now;
        const progress=Math.min(1,job.elapsed/Math.max(1,duration));
        const eased=progress*progress*(3-2*progress);
        camera.position.copy(offset).applyAxisAngle(axis,Math.PI*2*eased).add(initial.target);
        camera.up.copy(initial.up);camera.lookAt(initial.target);
        onProgress(progress);this.requestRender();
        if(progress===1)job.finish(true);
        else job.frame=requestAnimationFrame(tick);
      };
      job.frame=requestAnimationFrame(tick);
    });
  }

  resize() {
    const width=this.container.clientWidth, height=this.container.clientHeight;
    if (!width||!height) return;
    this.renderer.setSize(width,height,false);
    const half=this.top?3.4:4.15, aspect=width/height;
    this.camera.left=-half*Math.max(1,aspect); this.camera.right=-this.camera.left;
    this.camera.top=half*Math.max(1,1/aspect); this.camera.bottom=-this.camera.top;
    if(this.boxes)this.camera.top+=0.9; // Reserve headroom for category labels at the initial zoom.
    this.camera.updateProjectionMatrix(); this.requestRender();
  }

  update(objects,selectedId,active,placementOrder=this.placementOrder||[]) {
    this.objects=structuredClone(objects); this.selectedId=selectedId; this.active=active;
    this.placementOrder=[...placementOrder];
    const ranks=new Map(this.placementOrder.map((id,index)=>[id,index]));
    const present=new Set();
    for (const obj of objects) {
      if (!obj.position_code) continue;
      present.add(obj.id);
      let entry=this.entries.get(obj.id);
      const signature=JSON.stringify([obj.size_code,obj.heading_code,!!obj.locked]);
      if (entry && entry.signature!==signature) {this.removeEntry(obj.id);entry=null;}
      if (!entry) {
        const root=new THREE.Group(); root.userData.objectId=obj.id;root.userData.locked=!!obj.locked;
        const dims=this.boxes?new THREE.Vector3(obj.size_code.w,obj.size_code.h,obj.size_code.d).multiplyScalar(0.36):new THREE.Vector3(0.76,0.76,0.76);
        let model;
        if (this.boxes) {
          const geometry=new THREE.BoxGeometry(dims.x,dims.y,dims.z);
          const normals=geometry.getAttribute('normal'),colors=[];
          const baseColor=new THREE.Color(colorFor(obj.id));
          for(let index=0;index<normals.count;index++) {
            const shade=normals.getY(index)>0?1.12:normals.getY(index)<0?0.62:
              normals.getX(index)!==0?0.77:0.96;
            const faceColor=baseColor.clone().multiplyScalar(shade);
            colors.push(faceColor.r,faceColor.g,faceColor.b);
          }
          geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
          model=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({
            color:0xffffff,vertexColors:true,roughness:0.85,metalness:0,transparent:false,opacity:1
          }));
          model.castShadow=true;model.receiveShadow=true;
        } else {
          // Identical answer tokens in A/B/C/D: no source box shape or size.
          model=iconMarker(obj.label,colorFor(obj.id),()=>this.requestRender());
        }
        root.add(model);
        const highlight=this.boxes?null:selectionHalo();
        if(highlight){root.add(highlight);model.renderOrder=2;}
        const edge=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(dims.x+0.035,dims.y+0.035,dims.z+0.035)),new THREE.LineBasicMaterial({color:colorFor(obj.id),transparent:true,opacity:0.75}));
        root.add(edge);
        if (obj.heading_code) {
          const direction=codeVector(obj.heading_code).normalize();
          const arrowOrigin=this.boxes?new THREE.Vector3(0,dims.y/2+0.08,0):new THREE.Vector3();
          root.add(new THREE.ArrowHelper(direction,arrowOrigin,Math.max(dims.x,dims.z)*0.65+0.26,0x343a42,0.14,0.08));
        }
        const tag=document.createElement('span');
        tag.className='object-tag '+(this.boxes?'reference-object-tag':'placement-tag');
        tag.textContent=this.boxes?obj.id+' · '+obj.label:obj.id;
        tag.classList.toggle('fixed-object-tag',!!obj.locked);
        tag.dataset.objectId=obj.id;tag.style.setProperty('--object-color',colorFor(obj.id));this.labels.append(tag);
        const selectionFrame=this.boxes?referenceSelectionFrame(dims):null;
        if(selectionFrame)root.add(selectionFrame);
        const depth=!this.boxes&&!this.top?depthCue(colorFor(obj.id)):null;
        if(depth)root.add(depth.group);
        entry={root,model,edge,tag,dims,signature,highlight,depth,selectionFrame};this.entries.set(obj.id,entry);this.scene.add(root);
      }
      if(this.drag?.root!==entry.root)entry.root.position.copy(codeVector(obj.position_code));
      entry.edge.visible=this.boxes&&obj.id!==selectedId;
      entry.edge.material.color.set(obj.id===selectedId?0xd83c45:colorFor(obj.id));
      entry.tag?.classList.toggle('selected',obj.id===selectedId);
      if(entry.highlight){
        const rank=ranks.get(obj.id)??0;
        entry.model.renderOrder=rank*2+2;entry.highlight.renderOrder=rank*2+1;
        entry.tag.style.zIndex=String(rank+1);
        entry.highlight.visible=obj.id===selectedId;
        entry.model.material.color.set(obj.id===selectedId?0xffd7da:0xffffff);
      }
      if(this.boxes){
        const selected=obj.id===selectedId;
        entry.selectionFrame.visible=selected;
        entry.model.material.emissive.set(selected?colorFor(obj.id):0x000000);
        entry.model.material.emissiveIntensity=selected?0.07:0;
        entry.edge.material.opacity=selected?1:0.85;
      }
    }
    for (const id of this.entries.keys()) if (!present.has(id)) this.removeEntry(id);
    this.requestRender();
  }

  syncDepthCue(entry) {
    const cue=entry.depth;if(!cue)return;
    const p=entry.root.position,selected=entry.root.userData.objectId===this.selectedId;
    const stamp=[p.x,p.y,p.z,selected].join(',');if(cue.last===stamp)return;cue.last=stamp;
    const floor=PROJECTION_FLOOR-p.y;
    cue.shadow.position.set(0,floor,0);cue.footprint.position.set(0,floor+.005,0);
    const line=cue.line.geometry.getAttribute('position');
    line.setXYZ(0,0,0,0);line.setXYZ(1,0,floor,0);line.needsUpdate=true;cue.line.computeLineDistances();
    const guides=cue.guides.geometry.getAttribute('position');
    guides.setXYZ(0,0,floor+.01,0);guides.setXYZ(1,-p.x,floor+.01,0);
    guides.setXYZ(2,0,floor+.01,0);guides.setXYZ(3,0,floor+.01,-p.z);
    guides.needsUpdate=true;cue.guides.computeLineDistances();cue.guides.visible=selected;
    const color=selected?0xd83c45:cue.color;
    for(const item of [cue.shadow,cue.footprint,cue.line])item.material.color.set(color);
    cue.shadow.material.opacity=selected?0.65:0.35;cue.footprint.material.opacity=selected?0.8:0.35;
    cue.line.material.opacity=selected?0.7:0.28;
  }

  removeEntry(id) {const e=this.entries.get(id);this.scene.remove(e.root);disposeTree(e.root);e.tag?.remove();this.entries.delete(id);}
  ray(e) {
    const rect=this.renderer.domElement.getBoundingClientRect();
    const ray=new THREE.Raycaster(); ray.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),this.camera);return ray;
  }
  down(e) {
    if (!this.active||e.button!==0||e.ctrlKey||e.metaKey||e.shiftKey) return;
    this.renderer.domElement.focus({preventScroll:true});
    // Pick the latest placed token under the pointer; decoration is not a hit target.
    const ranks=new Map(this.placementOrder.map((id,index)=>[id,index]));
    const objectId=hit=>{let root=hit.object;while(root&&!root.userData.objectId)root=root.parent;return root?.userData.objectId;};
    const hits=this.ray(e).intersectObjects([...this.entries.values()].map(v=>v.model),true);
    const hit=hits.sort((a,b)=>(ranks.get(objectId(b))??-1)-(ranks.get(objectId(a))??-1)||a.distance-b.distance)[0];
    if (!hit) return;
    let root=hit.object;while(root&&!root.userData.objectId)root=root.parent;
    if (!root) return;
    if(root.userData.locked){e.stopImmediatePropagation();e.preventDefault();this.onSelect(root.userData.objectId,{toggle:true});return;}
    e.stopImmediatePropagation();e.preventDefault();this.controls.enabled=false;
    const plane=new THREE.Plane(new THREE.Vector3(0,1,0),-root.position.y);
    const point=this.ray(e).ray.intersectPlane(plane,new THREE.Vector3());
    if(!point){this.controls.enabled=true;return;}
    this.drag={id:root.userData.objectId,root,plane,offset:root.position.clone().sub(point),start:root.position.clone(),screen:[e.clientX,e.clientY],moved:false,wasSelected:root.userData.objectId===this.selectedId};
    this.renderer.domElement.setPointerCapture(e.pointerId);if(!this.drag.wasSelected)this.onSelect(root.userData.objectId,{toggle:false});this.onTransform(root.userData.objectId,{x:clamp(root.position.x),y:root.position.y,z:clamp(-root.position.z)});
  }
  move(e) {
    if (!this.drag) return;
    const d=this.drag, point=this.ray(e).ray.intersectPlane(d.plane,new THREE.Vector3()); if (!point) return;
    if(Math.hypot(e.clientX-d.screen[0],e.clientY-d.screen[1])>4)d.moved=true;
    if(d.moved){point.add(d.offset);d.root.position.set(clamp(point.x),d.start.y,-clamp(-point.z));this.onTransform(d.id,{x:clamp(d.root.position.x),y:d.start.y,z:clamp(-d.root.position.z)});this.requestRender();}
  }
  up(e) {
    if (!this.drag) return;
    const d=this.drag;this.drag=null;this.controls.enabled=true;
    this.onTransform(d.id,{x:clamp(d.root.position.x),y:d.start.y,z:clamp(-d.root.position.z)});
    if(this.renderer.domElement.hasPointerCapture(e.pointerId))this.renderer.domElement.releasePointerCapture(e.pointerId);
    if(d.moved&&!d.root.position.equals(d.start))this.onMove(d.id,{x:clamp(d.root.position.x),y:d.start.y,z:clamp(-d.root.position.z)});
    else {
      if(!d.moved&&d.wasSelected)this.onSelect(d.id,{toggle:true});
      this.requestRender();
    }
  }
  requestRender() {if(this.destroyed||this.scheduled)return;this.scheduled=requestAnimationFrame(()=>{this.scheduled=0;this.render();});}
  render() {
    if(this.destroyed||!this.container.clientWidth||!this.container.clientHeight)return;
    for(const entry of this.entries.values())this.syncDepthCue(entry);
    this.renderer.render(this.scene,this.camera);
    const width=this.container.clientWidth,height=this.container.clientHeight;
    const origin=new THREE.Vector3().project(this.camera);
    const place=(tag,point,outward=0,sideways=0)=>{
      const p=point.clone().project(this.camera);tag.hidden=p.z>1||p.z<-1||Math.abs(p.x)>1||Math.abs(p.y)>1;
      let x=(p.x+1)*width/2,y=(1-p.y)*height/2;
      if(outward||sideways) {
        const dx=(p.x-origin.x)*width/2,dy=(origin.y-p.y)*height/2,length=Math.hypot(dx,dy);
        // Keep a small screen-space gap beyond the arrow tip at any zoom or angle.
        if(length>1){x+=(dx*outward-dy*sideways)/length;y+=(dy*outward+dx*sideways)/length;}
      }
      tag.style.left=x+'px';tag.style.top=y+'px';
    };
    for(const {tag,position,axis} of this.axisTags) {
      // The compact top view needs its Z label beside the tip to stay within the frame.
      const topZ=this.top&&axis==='Z';
      const outward=axis?(this.top?(topZ?2:14):18):0;
      place(tag,position,outward,topZ?16:0);
    }
    for(const entry of this.entries.values()){
      let top=Infinity;
      for(const x of [-0.5,0.5])for(const y of [-0.5,0.5])for(const z of [-0.5,0.5]){
        const point=new THREE.Vector3(entry.dims.x*x,entry.dims.y*y,entry.dims.z*z).add(entry.root.position).project(this.camera);
        top=Math.min(top,(1-point.y)*height/2);
      }
      place(entry.tag,entry.root.position);
      // Each label stays centered above its own object with a fixed screen gap.
      entry.tag.style.top=(top-(this.boxes?18:6))+'px';
    }
  }

  dispose() {
    this.stopOrbit();
    this.destroyed=true;cancelAnimationFrame(this.scheduled);this.observer.disconnect();this.controls?.dispose();
    this.renderer.domElement.removeEventListener('pointerdown',this.pointerDown,true);
    this.renderer.domElement.removeEventListener('pointermove',this.pointerMove);
    this.renderer.domElement.removeEventListener('pointerup',this.pointerUp);
    this.renderer.domElement.removeEventListener('pointercancel',this.cancelPointer);
    disposeTree(this.scene);this.renderer.dispose();this.renderer.forceContextLoss();
    // Keep persistent panel UI; remove only the nodes owned by this viewer.
    this.renderer.domElement.remove();this.labels.remove();this.depthLegend?.remove();
  }
}
