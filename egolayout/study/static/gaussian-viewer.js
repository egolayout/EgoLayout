import * as THREE from 'three';
import {OrbitControls} from '/vendor/OrbitControls.js';
import {GaussianTargetHighlights} from './target-highlights.js';
import * as GaussianSplats3D from '/vendor/gaussian-splats-3d.module.js';

// Radiance field with identity-only boxes for the currently selected target.
export class GaussianViewer {
  constructor(container, config, {onCamera=()=>{}, onProgress=()=>{}, targets=[]}={}) {
    this.container=container;this.config=config;this.onCamera=onCamera;this.onProgress=onProgress;
    this.disposed=false;this.mounted=false;this.firstRendered=false;this.frame=0;
    // A hidden ancestor has zero dimensions. Warm up at a real size off screen
    // so shader compilation and initial sorting happen before the timed trial.
    this.host=document.createElement('div');
    this.host.className='gaussian-render-host';
    this.host.style.cssText='position:fixed;left:-10000px;top:0;width:640px;height:480px;visibility:hidden';
    document.body.append(this.host);
    this.renderer=new THREE.WebGLRenderer({antialias:false,precision:'highp'});
    // Keep the renderer and Gaussian shader focal lengths on the same DPR.
    this.renderer.setPixelRatio(window.devicePixelRatio||1);
    this.renderer.setClearColor('#edeff1',1);
    this.renderer.domElement.setAttribute('aria-label','Interactive 3D Gaussian Splatting scene');
    this.renderer.domElement.style.cssText='width:100%;height:100%;display:block;touch-action:none';
    this.host.append(this.renderer.domElement);
    this.camera=new THREE.PerspectiveCamera(config.camera.fov_y,4/3,config.camera.near||.1,200);
    this.camera.up.fromArray(config.camera.up);
    this.controls=new OrbitControls(this.camera,this.renderer.domElement);
    this.controls.enableDamping=false;this.controls.screenSpacePanning=true;
    this.controls.minPolarAngle=.05;this.controls.maxPolarAngle=Math.PI-.05;
    this.controls.minDistance=config.navigation.min_distance;
    this.controls.maxDistance=config.navigation.max_distance;
    this.controls.addEventListener('end',()=>this.onCamera());
    this.controls.addEventListener('change',()=>{this.needsSort=true;this.viewer?.forceRenderNextFrame();});
    this.viewer=new GaussianSplats3D.Viewer({
      rootElement:this.host,renderer:this.renderer,camera:this.camera,
      useBuiltInControls:false,selfDrivenMode:false,
      sharedMemoryForWorkers:false,gpuAcceleratedSort:false,integerBasedSort:false,
      renderMode:GaussianSplats3D.RenderMode.OnChange,
      sceneRevealMode:GaussianSplats3D.SceneRevealMode.Instant,
      sphericalHarmonicsDegree:config.spherical_harmonics_degree,
      antialiased:config.antialiased,dynamicScene:false,freeIntermediateSplatData:true
    });
    this.targetHighlight=new GaussianTargetHighlights(this.host,this.camera,config.target_highlights,targets);
    this.observer=new ResizeObserver(()=>this.resize());this.observer.observe(this.host);
    this.home();this.resize();
  }

  async load() {
    const c=this.config;
    await this.viewer.addSplatScene(c.url,{
      format:GaussianSplats3D.SceneFormat.KSplat,showLoadingUI:false,progressiveLoad:false,
      splatAlphaRemovalThreshold:1,...c.transform,
      onProgress:(percent,label,status)=>{
        if(!this.disposed)this.onProgress(status===0?
          `Loading 3D GS scene: ${Math.round(percent||0)}% (timer paused)`:
          'Preparing 3D GS rendering and sorting (timer paused)…');
      }
    });
    if(this.disposed)return;
    this.home();
    // Require at least one nonempty, sorted draw before acknowledging readiness.
    await new Promise((resolve,reject)=>{
      const deadline=performance.now()+120000;
      const warm=()=>{
        if(this.disposed){reject(new Error('Scene loading was cancelled'));return;}
        this.updateScene();
        if(this.viewer.splatRenderReady&&this.viewer.splatMesh.geometry.instanceCount>0&&!this.viewer.sortRunning) {
          this.viewer.render();this.renderer.getContext().finish();this.viewer.renderNextFrame=false;this.firstRendered=true;resolve();return;
        }
        if(performance.now()>deadline){reject(new Error('3D GS rendering timed out. Refresh or contact the researcher.'));return;}
        this.frame=requestAnimationFrame(warm);
      };warm();
    });
    if(this.disposed)return;
    this.host.dataset.ready='true';
    this.host.dataset.gaussians=String(c.gaussians);
    this.tick();
  }

  updateScene() {
    // The bundled viewer's default threshold ignores small pans and FOV changes.
    // Refresh the frustum and depth order after every actual camera/size change.
    if(this.needsSort&&this.viewer.splatRenderReady&&!this.viewer.sortRunning) {
      this.needsSort=false;this.camera.updateMatrixWorld();
      this.viewer.runSplatSort(true,true);
    }
    this.viewer.update();
  }

  tick() {
    if(this.disposed)return;
    this.updateScene();
    // Instant reveal needs no fade frames. Mirror the library's driven-loop
    // flag reset; otherwise a single resize causes continuous expensive draws.
    if(this.viewer.renderNextFrame) {
      this.viewer.render();this.viewer.renderNextFrame=false;
    }
    this.targetHighlight.update();
    this.frame=requestAnimationFrame(()=>this.tick());
  }

  selectTarget(id) {this.targetHighlight.select(id);}

  mount() {
    if(this.mounted||this.disposed)return;
    this.mounted=true;this.container.replaceChildren(this.host);
    this.host.style.cssText='position:absolute;inset:0;width:100%;height:100%';
    this.resize();
  }

  resize() {
    if(this.disposed)return;
    const width=this.host.clientWidth,height=this.host.clientHeight;
    if(!width||!height)return;
    this.renderer.setSize(width,height,false);
    const aspect=width/height,c=this.config.camera;
    this.camera.aspect=aspect;
    this.camera.fov=THREE.MathUtils.radToDeg(2*Math.atan(
      Math.tan(THREE.MathUtils.degToRad(c.fov_y)/2)*Math.max(1,c.reference_aspect/aspect)));
    this.camera.updateProjectionMatrix();this.needsSort=true;this.viewer?.forceRenderNextFrame();
  }

  home() {
    if(this.disposed)return;
    this.camera.position.fromArray(this.config.camera.position);
    this.camera.up.fromArray(this.config.camera.up);
    this.controls.target.fromArray(this.config.camera.look_at);
    this.camera.lookAt(this.controls.target);this.controls.update();
    this.needsSort=true;this.viewer?.forceRenderNextFrame();
  }

  resetDirection() {
    if(this.disposed)return;
    const radius=this.camera.position.distanceTo(this.controls.target);
    const direction=new THREE.Vector3().fromArray(this.config.camera.position)
      .sub(new THREE.Vector3().fromArray(this.config.camera.look_at)).normalize();
    this.camera.position.copy(this.controls.target).addScaledVector(direction,radius);
    this.camera.up.fromArray(this.config.camera.up);
    this.camera.lookAt(this.controls.target);this.controls.update();
    this.needsSort=true;this.viewer?.forceRenderNextFrame();
  }

  async dispose() {
    if(this.disposed)return;
    this.disposed=true;cancelAnimationFrame(this.frame);
    this.observer.disconnect();this.controls.dispose();this.targetHighlight.dispose();
    try{await this.viewer.dispose();}
    finally {
      this.renderer.dispose();this.renderer.forceContextLoss();this.host.remove();
    }
  }
}
