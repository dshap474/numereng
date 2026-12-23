const __vite__mapDeps=(i,m=__vite__mapDeps,d=(m.f||(m.f=["_app/immutable/createChartGPU3D-BcKKfBzM-D-L5bsLu.js","_app/immutable/index-DYak6iw_.js","_app/immutable/index-DC-o-uLy.css"])))=>i.map(i=>d[i]);
import{_ as Xp,j as _t,r as jt,aO as Hp,aP as Df,aQ as jp}from"./index-DYak6iw_.js";const qp=160,Kp=[.16,1,.3,1];let Zp=Number.NEGATIVE_INFINITY;function Qp(){const e=typeof document>"u"?null:document.timeline?.currentTime;return typeof e=="number"?e:performance.now()}let Jp=null;function eh(){return Vl()===null?null:Jp}function Vl(e=Qp()){const t=(e-Zp)/qp;return t>=1?null:th(t)}function Yu(e,t,n){return 3*(1-e)**2*e*t+3*(1-e)*e**2*n+e**3}function th(e){const[t,n,i,r]=Kp;if(e<=0)return 0;if(e>=1)return 1;let a=0,o=1;for(let s=0;s<24;s+=1){const l=(a+o)/2;Yu(l,t,i)<e?a=l:o=l}return Yu((a+o)/2,n,r)}let Us=null;const _l=new Map,Yl=new Map,$l=new Map;function nh(e){return!e.includes("var(")&&!e.includes("light-dark(")&&e!=="currentColor"&&e!=="currentcolor"&&e!=="inherit"}function Xl(){const e=document.documentElement;Us===null&&typeof window<"u"&&typeof window.matchMedia=="function"&&(Us=window.matchMedia("(prefers-color-scheme: light)"));const t=Us?.matches?"light":"dark",n=e.dataset;return`${t}:${e.className}:${n.theme??""}:${n.stylePreset??""}:${n.density??""}:${n.contrast??""}`}typeof window<"u"&&window.addEventListener("qf:chart-theme-change",()=>{_l.clear(),Yl.clear(),$l.clear()});let ir=null;function ih(){return ir?.isConnected||(ir=document.createElement("span"),ir.style.display="none",ir.setAttribute("aria-hidden","true"),document.body.appendChild(ir)),ir}function zf(e,t){if(typeof document>"u")return t;const n=`${Xl()}:${e}`,i=$l.get(n);if(i!=null)return i||t;const r=getComputedStyle(document.documentElement).getPropertyValue(e).trim();return $l.set(n,r),r||t}const rh=/^(#|[a-z-]+\()/i;function ai(e,t,n){const i=zf(e,t);return rh.test(i)?Xu(i):Xu(`hsl(${i})`)}const ah='"IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif';function oh(){return zf("--numereng-chart-font-sans",ah)}function ba(e){if(typeof document>"u")return e;const t=nh(e);if(t){const a=Yl.get(e);if(a!==void 0)return a}else{const a=`${Xl()}:${e}`,o=_l.get(a);if(o!==void 0)return o}const n=ih();n.style.color=e;const i=getComputedStyle(n).color||e,r=sh(i)??i;return t?Yl.set(e,r):_l.set(`${Xl()}:${e}`,r),r}let wr;function Uf(){if(wr!==void 0)return wr;if(wr=null,typeof document>"u")return null;try{const e=document.createElement("canvas");e.width=1,e.height=1,wr=e.getContext("2d",{willReadFrequently:!0})}catch{wr=null}return wr}const $u="#010203";function sh(e){const t=Uf();if(!t)return null;try{if(t.fillStyle=$u,t.fillStyle=e,t.fillStyle===$u)return null;t.clearRect(0,0,1,1),t.fillRect(0,0,1,1);const[n=0,i=0,r=0,a=0]=t.getImageData(0,0,1,1).data;return`rgba(${n}, ${i}, ${r}, ${Math.round(a/255*1e3)/1e3})`}catch{return null}}function Xu(e){return Uf()?ba(e):e}const Gs="rgba(0, 0, 0, 0)";function lh(e,{grid:t,series:n,xDomain:i=[0,1],yDomain:r=[0,1],annotations:a}){return{animation:!1,antialias:!0,performance:{lod:"strict"},legend:{show:!1},tooltip:{show:!1},grid:{...t},theme:{backgroundColor:ba(e.background),textColor:ba(e.axis),axisLineColor:Gs,axisTickColor:Gs,gridLineColor:Gs,colorPalette:e.palette.map(o=>ba(o)),fontFamily:e.fontFamily,fontSize:e.axisFontSize},gridLines:{show:!1},xAxis:{type:"value",min:i[0],max:i[1],tickLength:0,tickFormatter:()=>null},yAxis:{type:"value",min:r[0],max:r[1],tickLength:0,tickFormatter:()=>null},annotations:a??[],series:n}}const ls=Symbol("GPUContext.ownsDevice"),Gf=e=>e[ls]??!0;function uh(e){return typeof HTMLCanvasElement<"u"&&e instanceof HTMLCanvasElement}function ch(e){const t=e.clientWidth||e.width||0,n=e.clientHeight||e.height||0;if(!Number.isFinite(t)||!Number.isFinite(n))throw new Error(`GPUContext: Invalid canvas dimensions detected: width=${e.clientWidth||e.width}, height=${e.clientHeight||e.height}. Canvas must have finite dimensions. Ensure canvas is properly sized before initialization.`);return{width:t,height:n}}function dh(e,t){const n=t?.devicePixelRatio??(typeof window<"u"?window.devicePixelRatio:1),i=Number.isFinite(n)&&n>0?n:1,r=t?.alphaMode??"opaque",a=t?.powerPreference??"high-performance",o=!!(t!=null&&t.device&&t!=null&&t.adapter),s=o?t.adapter:null,l=o?t.device:null,c=!o;return{adapter:s,device:l,initialized:!1,canvas:e||null,canvasContext:null,preferredFormat:null,devicePixelRatio:i,alphaMode:r,powerPreference:a,[ls]:c}}async function fh(e){var t,n,i;if(e.initialized)throw new Error("GPUContext: already initialized. Call destroyGPUContext() before reinitializing.");const r=Number.isFinite(e.devicePixelRatio)&&e.devicePixelRatio>0?e.devicePixelRatio:1;if(!navigator.gpu)throw new Error("WebGPU is not available in this browser. Please use a browser that supports WebGPU (Chrome 113+, Edge 113+, or Safari 18+). Ensure WebGPU is enabled in browser flags if needed.");let a=null,o=null,s=Gf(e);try{if(e.adapter&&e.device){if(o=e.adapter,a=e.device,s=!1,typeof((t=navigator.gpu)==null?void 0:t.getPreferredCanvasFormat)!="function")throw new Error("GPUContext: Shared device requires navigator.gpu.getPreferredCanvasFormat() for canvas format selection, but it is not available in this environment. Use a browser with full WebGPU support.");const f=navigator.gpu.getPreferredCanvasFormat();if(f!=="bgra8unorm"&&f!=="rgba8unorm")throw new Error(`GPUContext: Shared device preferred canvas format is not supported by ChartGPU. Received navigator.gpu.getPreferredCanvasFormat()="${f}". Supported formats: "bgra8unorm", "rgba8unorm".`);const u=a.limits.maxBufferSize;if(u<33554432)throw new Error(`GPUContext: Injected device.limits.maxBufferSize is insufficient. Required >= 33554432 bytes, actual=${u} bytes.`);const d=a.limits.maxStorageBufferBindingSize;if(d<33554432)throw new Error(`GPUContext: Injected device.limits.maxStorageBufferBindingSize is insufficient. Required >= 33554432 bytes, actual=${d} bytes.`)}else{const f=await navigator.gpu.requestAdapter({powerPreference:e.powerPreference});if(!f)throw new Error("GPUContext: Failed to request WebGPU adapter. No compatible adapter found. This may occur if no GPU is available or WebGPU is disabled.");const u=await f.requestDevice();if(!u)throw new Error("GPUContext: Failed to request WebGPU device from adapter.");o=f,a=u,s=!0,a.addEventListener("uncapturederror",d=>{console.error("WebGPU uncaptured error:",d.error)})}let l=null,c=null;if(e.canvas){const f=e.canvas.getContext("webgpu");if(!f){if(s&&a)try{a.destroy()}catch(h){console.warn("Error destroying device during canvas setup failure:",h)}throw new Error("GPUContext: Failed to get WebGPU context from canvas.")}const{width:u,height:d}=ch(e.canvas),m=r,p=Math.floor(u*m),y=Math.floor(d*m),b=a.limits.maxTextureDimension2D;if(!s&&(p>b||y>b)){const h=Math.max(p,y);throw new Error(`GPUContext: Injected device.limits.maxTextureDimension2D is insufficient. Required >= ${h} (for ${p}x${y} at devicePixelRatio=${m}), actual=${b}.`)}const w=Math.max(1,Math.min(p,b)),M=Math.max(1,Math.min(y,b));e.canvas.width=w,e.canvas.height=M,c=((i=(n=navigator.gpu).getPreferredCanvasFormat)==null?void 0:i.call(n))||"bgra8unorm",f.configure({device:a,format:c,alphaMode:e.alphaMode}),l=f}return{adapter:o,device:a,initialized:!0,canvas:e.canvas,canvasContext:l,preferredFormat:c,devicePixelRatio:r,alphaMode:e.alphaMode,powerPreference:e.powerPreference,[ls]:s}}catch(l){if(s&&a)try{a.destroy()}catch(c){console.warn("Error destroying device during initialization failure:",c)}throw l instanceof Error?l:new Error(`Failed to initialize GPUContext: ${String(l)}`)}}function Of(e){if(!e.canvas)throw new Error("GPUContext: Canvas is not configured. Provide a canvas element when creating the context.");if(!e.initialized||!e.canvasContext)throw new Error("GPUContext: not initialized. Call initializeGPUContext() first.");return e.canvasContext.getCurrentTexture()}function mh(e,t,n,i,r){if(t<0||t>1||n<0||n>1||i<0||i>1||r<0||r>1)throw new Error("GPUContext: Color components must be in the range [0.0, 1.0]");if(!e.canvas)throw new Error("GPUContext: Canvas is not configured. Provide a canvas element when creating the context.");if(!e.initialized||!e.device||!e.canvasContext)throw new Error("GPUContext: not initialized. Call initializeGPUContext() first.");const a=Of(e),o=e.device.createCommandEncoder();o.beginRenderPass({colorAttachments:[{view:a.createView(),clearValue:{r:t,g:n,b:i,a:r},loadOp:"clear",storeOp:"store"}]}).end(),e.device.queue.submit([o.finish()])}function ph(e){if(e.canvasContext)try{e.canvasContext.unconfigure()}catch(t){console.warn("Error unconfiguring GPU canvas context:",t)}if(Gf(e)!==!1&&e.device)try{e.device.destroy()}catch(t){console.warn("Error destroying GPU device:",t)}return{adapter:null,device:null,initialized:!1,canvas:e.canvas,canvasContext:null,preferredFormat:null,devicePixelRatio:e.devicePixelRatio,alphaMode:e.alphaMode,powerPreference:e.powerPreference,[ls]:!1}}class yu{get adapter(){return this._state.adapter}get device(){return this._state.device}get initialized(){return this._state.initialized}get canvas(){return this._state.canvas}get canvasContext(){return this._state.canvasContext}get preferredFormat(){return this._state.preferredFormat}get devicePixelRatio(){return this._state.devicePixelRatio}setDevicePixelRatio(t){const n=Number.isFinite(t)&&t>0?t:1;if(this._state.devicePixelRatio===n)return;const i=this._state;this._state={...i,devicePixelRatio:n}}get alphaMode(){return this._state.alphaMode}get powerPreference(){return this._state.powerPreference}constructor(t,n){this._state=dh(t,n)}async initialize(){this._state=await fh(this._state)}static async create(t,n){const i=new yu(t,n);return await i.initialize(),i}getCanvasTexture(){return Of(this._state)}clearScreen(t,n,i,r){mh(this._state,t,n,i,r)}destroy(){this._state=ph(this._state)}}const hh={left:60,right:20,top:40,bottom:40},Os={leftNoLeftY:20,leftWithLeftY:60,right:80},vo=["#5470C6","#91CC75","#FAC858","#EE6666","#73C0DE","#3BA272","#FC8452","#9A60B4","#EA7CCC"],Ya={width:2,opacity:1},Ws={opacity:.25},oi={style:"classic",itemStyle:{upColor:"#22c55e",downColor:"#ef4444",upBorderColor:"#22c55e",downBorderColor:"#ef4444",borderWidth:1},barWidth:"80%",barMinWidth:1,barMaxWidth:50,sampling:"ohlc",samplingThreshold:5e3},Qn={itemStyle:{upColor:"#22c55e",downColor:"#ef4444",upBorderColor:"#22c55e",downBorderColor:"#ef4444",borderWidth:1},barWidth:"60%",barMinWidth:1,barMaxWidth:50,stemWidth:1,tickLength:"45%",sampling:"ohlc",samplingThreshold:5e3},Nr={itemStyle:{borderWidth:1.5,opacity:1},capWidth:"40%",errorMode:"both",direction:"vertical",symbolSize:6},$a={baseline:0,lineStyle:{width:2,opacity:1},symbolSize:6},Xa={mode:"points",binSize:2,densityColormap:"viridis",densityNormalization:"log"},Pa={colormap:"viridis",zScale:"linear",opacity:1,cellAnchor:"corner",nullHandling:"transparent"},Hu={pointSize:3,opacity:.9},rr={colormap:"viridis",opacity:1,lighting:.65,contoursLevels:12,contoursColor:"#e2e8f0",contoursWidth:1.5,contoursOpacity:.85},Wf={labelMode:"auto",tickCount:5},Mr={type:"perspective",fovY:Math.PI/4,near:.01,far:1e4,orthoSize:1,up:[0,1,0]},Ls={orbitSpeed:.005,zoomSpeed:1,panSpeed:1},ju={horizontal:{count:5},vertical:{count:6}},Rn={grid:hh,xAxis:{type:"value"},yAxis:{type:"value",autoBounds:"visible"},autoScroll:!1,palette:vo},qu=e=>Math.min(1,Math.max(0,e)),Ku=e=>Math.min(255,Math.max(0,e)),ar=e=>{const t=Number.parseInt(e,16);return Number.isFinite(t)?t:0},or=e=>{const t=Number.parseInt(e,16);return Number.isFinite(t)?t:0},yh=e=>{const t=e.trim();if(!t.startsWith("#"))return null;const n=t.slice(1);if(n.length===3){const i=ar(n[0]),r=ar(n[1]),a=ar(n[2]);return[i*17/255,r*17/255,a*17/255,1]}if(n.length===4){const i=ar(n[0]),r=ar(n[1]),a=ar(n[2]),o=ar(n[3]);return[i*17/255,r*17/255,a*17/255,o*17/255]}if(n.length===6){const i=or(n.slice(0,2)),r=or(n.slice(2,4)),a=or(n.slice(4,6));return[i/255,r/255,a/255,1]}if(n.length===8){const i=or(n.slice(0,2)),r=or(n.slice(2,4)),a=or(n.slice(4,6)),o=or(n.slice(6,8));return[i/255,r/255,a/255,o/255]}return null},Sr=e=>{const t=e.trim();if(t.length===0)return null;if(t.endsWith("%")){const i=Number.parseFloat(t.slice(0,-1));return Number.isFinite(i)?Ku(i/100*255):null}const n=Number.parseFloat(t);return Number.isFinite(n)?Ku(n):null},gh=e=>{const t=e.trim();if(t.length===0)return null;if(t.endsWith("%")){const i=Number.parseFloat(t.slice(0,-1));return Number.isFinite(i)?qu(i/100):null}const n=Number.parseFloat(t);return Number.isFinite(n)?qu(n):null},xh=e=>{const t=e.trim(),n=/^(rgba?|RGBA?)\(\s*([^\)]*)\s*\)$/.exec(t);if(!n)return null;const i=n[1].toLowerCase(),r=n[2].split(",").map(a=>a.trim());if(i==="rgb"){if(r.length!==3)return null;const a=Sr(r[0]),o=Sr(r[1]),s=Sr(r[2]);return a==null||o==null||s==null?null:[a/255,o/255,s/255,1]}if(i==="rgba"){if(r.length!==4)return null;const a=Sr(r[0]),o=Sr(r[1]),s=Sr(r[2]),l=gh(r[3]);return a==null||o==null||s==null||l==null?null:[a/255,o/255,s/255,l]}return null},Mn=e=>{if(typeof e!="string")return null;const t=e.trim();if(t.length===0)return null;const n=yh(t);return n||xh(t)||null},bh=(e,t={r:0,g:0,b:0,a:1})=>{const n=Mn(e);if(!n)return t;const[i,r,a,o]=n;return{r:i,g:r,b:a,a:o}},pa=e=>Math.min(1,Math.max(0,e)),ha=(e,t,n)=>Math.min(n,Math.max(t,e|0)),Ha=(e,t,n)=>e+(t-e)*n,vh=(e,t,n)=>[Ha(e[0],t[0],n),Ha(e[1],t[1],n),Ha(e[2],t[2],n),Ha(e[3],t[3],n)],wh=e=>Mn(e)??[0,0,0,1];function Zu(e){return e==="plasma"?["#0d0887","#6a00a8","#b12a90","#e16462","#fca636","#f0f921"]:e==="inferno"?["#000004","#420a68","#932667","#dd513a","#fca50a","#fcffa4"]:e==="magma"?["#000004","#3b0f70","#8c2981","#de4968","#fe9f6d","#fcfdbf"]:e==="grayscale"?["#000000","#ffffff"]:["#440154","#3b528b","#21918c","#5ec962","#fde725"]}function gu(e){return e==="viridis"||e==="plasma"||e==="inferno"||e==="magma"||e==="grayscale"}function Lf(e){if(typeof e=="string")return e;try{return JSON.stringify(e)}catch{return"custom"}}function xu(e){const t=(typeof e=="string"?Zu(e):Array.isArray(e)&&e.length>0?e:Zu("viridis")).map(wh),n=Math.max(2,t.length),i=new Uint8Array(new ArrayBuffer(256*4));for(let r=0;r<256;r++){const a=r/255*(n-1),o=Math.min(n-2,Math.max(0,Math.floor(a))),s=a-o,l=vh(t[o],t[o+1],s);i[r*4+0]=ha(Math.round(pa(l[0])*255),0,255),i[r*4+1]=ha(Math.round(pa(l[1])*255),0,255),i[r*4+2]=ha(Math.round(pa(l[2])*255),0,255),i[r*4+3]=ha(Math.round(pa(l[3])*255),0,255)}return i}function Nh(e,t){const n=xu(e),i=pa(Number.isFinite(t)?t:0),r=ha(Math.round(i*255),0,255)*4;return[n[r]/255,n[r+1]/255,n[r+2]/255,n[r+3]/255]}const _i=e=>typeof e=="number"&&Number.isFinite(e);function us(e,t="corner"){const n=Math.max(1,Math.floor(e.columns)||1),i=Math.max(1,Math.floor(e.rows)||1),r=e.xStep,a=e.yStep;let o=e.xStart,s=e.yStart;return t==="center"&&(o=e.xStart-r*.5,s=e.yStart-a*.5),{x0:o,y0:s,xExtent:n*r,yExtent:i*a,columns:n,rows:i,xStep:r,yStep:a}}function bu(e,t="corner"){const n=us(e,t),i=n.x0+n.xExtent,r=n.y0+n.yExtent;return{xMin:Math.min(n.x0,i),xMax:Math.max(n.x0,i),yMin:Math.min(n.y0,r),yMax:Math.max(n.y0,r)}}function Mh(e,t,n,i="corner"){if(!_i(t)||!_i(n)||!_i(e.xStep)||e.xStep===0||!_i(e.yStep)||e.yStep===0)return null;const r=Math.floor(e.columns),a=Math.floor(e.rows);if(!(r>=1)||!(a>=1))return null;const o=us(e,i),s=(t-o.x0)/o.xStep,l=(n-o.y0)/o.yStep;if(!Number.isFinite(s)||!Number.isFinite(l))return null;const c=Math.floor(s),f=Math.floor(l);return c<0||c>=r||f<0||f>=a?null:{i:c,j:f}}function Sh(e,t,n,i="corner"){const r=Mh(e,t,n,i);if(!r)return null;const a=us(e,i),{i:o,j:s}=r,l=s*a.columns+o,c=e.z,f=l<c.length?Number(c[l]):Number.NaN,u=a.x0+(o+.5)*a.xStep,d=a.y0+(s+.5)*a.yStep;return{i:o,j:s,z:f,x:u,y:d,dataIndex:l}}function Fh(e,t,n="linear"){const i=Math.max(0,Math.min(t,e.length));let r=Number.POSITIVE_INFINITY,a=Number.NEGATIVE_INFINITY;for(let o=0;o<i;o++){const s=Number(e[o]);Number.isFinite(s)&&(n==="log"&&!(s>0)||(s<r&&(r=s),s>a&&(a=s)))}if(!Number.isFinite(r)||!Number.isFinite(a))return{zMin:0,zMax:1};if(r===a){const o=r===0?1e-6:Math.abs(r)*1e-6;return{zMin:r-o,zMax:a+o}}return{zMin:r,zMax:a}}function Ch(e,t,n,i="linear"){if(!Number.isFinite(e)||!Number.isFinite(t)||!Number.isFinite(n))return Number.NaN;if(i==="log"){if(!(e>0)||!(t>0)||!(n>0))return Number.NaN;const a=Math.log(e),o=Math.log(t),s=Math.log(n);if(o===s)return 0;const l=(a-o)/(s-o);return Number.isFinite(l)?Math.min(1,Math.max(0,l)):Number.NaN}if(t===n)return 0;const r=(e-t)/(n-t);return Number.isFinite(r)?Math.min(1,Math.max(0,r)):Number.NaN}function Vs(e,t){const n=Math.max(0,Math.min(t,e.length));let i=2166136261;const r=new Float32Array(1),a=new Uint32Array(r.buffer);for(let o=0;o<n;o++){const s=Number(e[o]);let l;Number.isFinite(s)?(r[0]=s,l=a[0]):Number.isNaN(s)?l=2143289344:l=s>0?2139095040:4286578688,l=(l^Math.imul(o+1,2654435761))>>>0,i^=l,i=Math.imul(i,16777619)>>>0}return i^=n>>>0,i=Math.imul(i,16777619)>>>0,i>>>0}function cs(e){if(!e||typeof e!="object")return null;const t=Math.floor(Number(e.columns)),n=Math.floor(Number(e.rows));if(!(t>=1)||!(n>=1)||!_i(e.xStart)||!_i(e.yStart)||!_i(e.xStep)||e.xStep===0||!_i(e.yStep)||e.yStep===0)return null;const i=e.z,r=i&&typeof i.length=="number"?i.length:0,a=t*n,o=Math.min(r,a);return{columns:t,rows:n,xStart:e.xStart,xStep:e.xStep,yStart:e.yStart,yStep:e.yStep,zLength:r,drawCells:o}}function Ah(e){return e==="candlestick"||e==="ohlc"}function Ih(e){const t=(e.series??[])[0];return t!=null&&Ah(t.type)}const Qu=Object.freeze({show:!1,showLine:!1,intervalMs:null,showCountdown:!1,nowMs:null,formatter:null,outOfDomain:"clamp",color:null,lineColor:null,lineWidth:1});let Ju=!1;const Ph=()=>{Ju||(Ju=!0,console.warn("[ChartGPU] priceLabel.showCountdown requires a finite intervalMs > 0; countdown disabled."))},Bh=e=>typeof e!="number"||!Number.isFinite(e)||e<=0?null:e,kh=e=>typeof e=="number"&&Number.isFinite(e)&&e>0?e:1,ec=e=>typeof e=="string"?e:null;function tc(e,t){if(e===!1)return Qu;if(e===void 0)return t.candlePrimary?{show:!0,showLine:!0,intervalMs:null,showCountdown:!1,nowMs:null,formatter:null,outOfDomain:"clamp",color:null,lineColor:null,lineWidth:1}:Qu;if(e===!0)return{show:!0,showLine:!0,intervalMs:null,showCountdown:!1,nowMs:null,formatter:null,outOfDomain:"clamp",color:null,lineColor:null,lineWidth:1};const n=e.show??!0,i=Bh(e.intervalMs),r=n?e.showLine??n:!1;n&&e.showCountdown===!0&&i==null&&Ph();const a=n&&i!=null&&(e.showCountdown??!0),o=e.outOfDomain==="hide"?"hide":"clamp",s=typeof e.nowMs=="function"?e.nowMs:null,l=typeof e.formatter=="function"?e.formatter:null;return{show:n,showLine:r,intervalMs:i,showCountdown:a,nowMs:s,formatter:l,outOfDomain:o,color:ec(e.color),lineColor:ec(e.lineColor),lineWidth:kh(e.lineWidth)}}const Rh=["#00E5FF","#FF2D95","#B026FF","#00F5A0","#FFD300","#FF6B00","#4D5BFF","#FF3D3D"],Eh={backgroundColor:"#1a1a2e",textColor:"#e0e0e0",axisLineColor:"rgba(224,224,224,0.35)",axisTickColor:"rgba(224,224,224,0.55)",gridLineColor:"rgba(255,255,255,0.1)",colorPalette:[...Rh],fontFamily:'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji"',fontSize:12},Th=["#1F77B4","#FF7F0E","#2CA02C","#D62728","#9467BD","#8C564B","#E377C2","#17BECF"],Dh={backgroundColor:"#ffffff",textColor:"#333333",axisLineColor:"rgba(0,0,0,0.35)",axisTickColor:"rgba(0,0,0,0.55)",gridLineColor:"rgba(0,0,0,0.1)",colorPalette:[...Th],fontFamily:'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji"',fontSize:12};function nc(e){return e==="dark"?Eh:Dh}function gn(e){return typeof e=="object"&&e!==null&&e.__ring===!0&&typeof e.capacity=="number"}function vn(e){return typeof e=="object"&&e!==null&&e.__stagingRing===!0&&typeof e.count=="number"}function zh(e,t,n,i,r,a,o){let s;if(a&&a.__stagingRing?(a.staging=e,a.start=t,a.capacity=n,a.count=i,a.xOffset=r,a.contentEpoch=(a.contentEpoch|0)+1,s=a):s={__stagingRing:!0,staging:e,start:t,capacity:n,count:i,xOffset:r,contentEpoch:1},o?.newBatchAllFinite===!0){const l=Xn.get(s);(!l||l.hadGaps===!1)&&Xn.set(s,{hadGaps:!1,sticky:!1,count:s.count,contentEpoch:s.contentEpoch})}else o?.newBatchAllFinite===!1&&Xn.set(s,{hadGaps:!0,sticky:!1,count:s.count,contentEpoch:s.contentEpoch});return s}function Vf(e){const t=e.capacity>0?e.capacity:Math.max(1,e.count),n=va(t);for(let i=0;i<e.count;i++){const r=e.capacity>0?(e.start+i)%e.capacity:i;n.x[i]=e.staging[r*2]+e.xOffset,n.y[i]=e.staging[r*2+1]}return n.start=0,n.count=e.count,e.count>0&&(n.contentEpoch=(n.contentEpoch|0)+1),n}function Zi(e){return gn(e)||vn(e)?!1:typeof e=="object"&&e!==null&&!Array.isArray(e)&&"x"in e&&"y"in e&&typeof e.x=="object"&&typeof e.y=="object"&&"length"in e.x&&"length"in e.y}function va(e,t=!1){const n=Math.max(1,e|0),i={__ring:!0,x:new Float64Array(n),y:new Float64Array(n),start:0,count:0,capacity:n,contentEpoch:0,rewriteGen:0};return t&&(i.size=new Float64Array(n)),i}function Uh(e){if(e.size)return e.size;const t=new Float64Array(e.capacity);return t.fill(Number.NaN),e.size=t,t}function _f(e,t,n,i,r){const a=e.capacity;(r>0||i>0)&&(e.contentEpoch=(e.contentEpoch|0)+1);let o=!1;if(r>0&&(r>=e.count?(e.start=0,e.count=0,e.rewriteGen=(e.rewriteGen|0)+1,o=!0):(e.start=(e.start+r)%a,e.count-=r)),i<=0){if(r>0){const u=Xn.get(e);u&&u.hadGaps===!1&&!o?Xn.set(e,{hadGaps:!1,sticky:!1,count:e.count,contentEpoch:e.contentEpoch}):o&&Xn.set(e,{hadGaps:!1,sticky:!1,count:0,contentEpoch:e.contentEpoch})}return}let s=(e.start+e.count)%a,l=e.size,c=!1;for(let u=0;u<i;u++){const d=n+u,m=Pe(t,d),p=yt(t,d);e.x[s]=m,e.y[s]=p,(!Number.isFinite(m)||!Number.isFinite(p))&&(c=!0);const y=Cn(t,d);y!==void 0?(l||(l=Uh(e)),l[s]=y):l&&(l[s]=Number.NaN),s++,s>=a&&(s=0)}e.count=Math.min(a,e.count+i);const f=Xn.get(e);c?Xn.set(e,{hadGaps:!0,sticky:!1,count:e.count,contentEpoch:e.contentEpoch}):o||e.count===i?Xn.set(e,{hadGaps:!1,sticky:!1,count:e.count,contentEpoch:e.contentEpoch}):f&&f.hadGaps===!1&&Xn.set(e,{hadGaps:!1,sticky:!1,count:e.count,contentEpoch:e.contentEpoch})}function Qi(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&ArrayBuffer.isView(e)}function qi(e){return Array.isArray(e)}function He(e){if(gn(e)||vn(e))return e.count;if(Zi(e))return Math.min(e.x.length,e.y.length);if(Qi(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData. Use typed arrays (Float32Array, Float64Array, etc.).");return Math.floor(e.length/2)}return e.length}function Pe(e,t){if(gn(e))return t<0||t>=e.count?NaN:e.x[(e.start+t)%e.capacity];if(vn(e)){if(t<0||t>=e.count)return NaN;const i=e.capacity>0?(e.start+t)%e.capacity:t;return e.staging[i*2]+e.xOffset}if(Zi(e))return e.x[t];if(Qi(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData. Use typed arrays (Float32Array, Float64Array, etc.).");return e[t*2]}const n=e[t];return n==null||typeof n!="object"?NaN:qi(n)?n[0]:n.x}function yt(e,t){if(gn(e))return t<0||t>=e.count?NaN:e.y[(e.start+t)%e.capacity];if(vn(e)){if(t<0||t>=e.count)return NaN;const i=e.capacity>0?(e.start+t)%e.capacity:t;return e.staging[i*2+1]}if(Zi(e))return e.y[t];if(Qi(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData. Use typed arrays (Float32Array, Float64Array, etc.).");return e[t*2+1]}const n=e[t];return n==null||typeof n!="object"?NaN:qi(n)?n[1]:n.y}function Cn(e,t){var n;if(gn(e)){if(!e.size||t<0||t>=e.count)return;const r=e.size[(e.start+t)%e.capacity];return typeof r=="number"&&Number.isFinite(r)?r:void 0}if(vn(e))return;if(Zi(e))return(n=e.size)==null?void 0:n[t];if(Qi(e))return;const i=e[t];if(!(i==null||typeof i!="object"))return qi(i)?i[2]:i.size}const ic=new WeakMap;function Gh(e){if(e!=null&&typeof e=="object"){const n=ic.get(e);if(n!==void 0)return n}let t=!1;if(gn(e)){if(e.size){const n=e.count,i=e.capacity;let r=e.start;for(let a=0;a<n;a++){const o=e.size[r];if(typeof o=="number"&&Number.isFinite(o)){t=!0;break}r++,r>=i&&(r=0)}}}else if(Zi(e)){if(e.size){const n=Math.min(e.x.length,e.y.length,e.size.length);for(let i=0;i<n;i++)if(e.size[i]!==void 0){t=!0;break}}}else if(Qi(e))t=!1;else{const n=e;for(let i=0;i<n.length;i++){const r=n[i];if(!(r==null||typeof r!="object")){if(qi(r)){if(r.length>=3&&r[2]!==void 0){t=!0;break}}else if(r.size!==void 0){t=!0;break}}}}return e!=null&&typeof e=="object"&&ic.set(e,t),t}function ta(e,t,n,i,r,a){const o=He(n)-i,s=Math.min(r,o);if(s<=0)return;const l=t+s*2;if(l>e.length)throw new Error(`packXYInto: output buffer too small (need ${l} floats, have ${e.length})`);if(gn(n)){const u=n.capacity;let d=(n.start+i)%u;for(let m=0;m<s;m++){const p=t+m*2;e[p]=n.x[d]-a,e[p+1]=n.y[d],d++,d>=u&&(d=0)}return}if(vn(n)){const u=n.xOffset-a,d=n.capacity;let m=d>0?(n.start+i)%d:i;for(let p=0;p<s;p++){const y=t+p*2;e[y]=n.staging[m*2]+u,e[y+1]=n.staging[m*2+1],d>0?(m++,m>=d&&(m=0)):m++}return}if(Zi(n)){const u=n.x,d=n.y;let m=t,p=i;const y=i+s;if(a===0){const b=y-3;for(;p<b;p+=4,m+=8)e[m]=u[p],e[m+1]=d[p],e[m+2]=u[p+1],e[m+3]=d[p+1],e[m+4]=u[p+2],e[m+5]=d[p+2],e[m+6]=u[p+3],e[m+7]=d[p+3];for(;p<y;p++,m+=2)e[m]=u[p],e[m+1]=d[p]}else for(;p<y;p++,m+=2)e[m]=u[p]-a,e[m+1]=d[p];return}if(Qi(n)){if(n instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData. Use typed arrays (Float32Array, Float64Array, etc.).");const u=n;if(u instanceof Float32Array&&a===0&&Number.isFinite(t)&&t>=0){const d=i*2,m=d+s*2;e.set(u.subarray(d,m),t);return}for(let d=0;d<s;d++){const m=(i+d)*2,p=t+d*2;e[p]=u[m]-a,e[p+1]=u[m+1]}return}const c=n;let f=!1;for(let u=0;u<s;u++){const d=c[i+u];if(d!=null&&typeof d=="object"){f=Array.isArray(d);break}}if(f){let u=a===0&&s>0;if(u){const d=c[i],m=c[i+s-1];if(d==null||!Array.isArray(d)||m==null||!Array.isArray(m))u=!1;else for(let p=1;p<s-1;p++){const y=c[i+p];if(y==null||!Array.isArray(y)){u=!1;break}}}if(u){let d=t;const m=i+s;for(let p=i;p<m;p++,d+=2){const y=c[p];e[d]=y[0],e[d+1]=y[1]}return}for(let d=0;d<s;d++){const m=i+d,p=t+d*2,y=c[m];if(y==null||typeof y!="object"){e[p]=NaN,e[p+1]=NaN;continue}Array.isArray(y)?(e[p]=y[0]-a,e[p+1]=y[1]):(e[p]=y.x-a,e[p+1]=y.y)}return}for(let u=0;u<s;u++){const d=i+u,m=t+u*2,p=c[d];if(p==null||typeof p!="object"){e[m]=NaN,e[m+1]=NaN;continue}if(Array.isArray(p)){e[m]=p[0]-a,e[m+1]=p[1];continue}const y=p.x,b=p.y;e[m]=y-a,e[m+1]=b}}function En(e){let t=Number.POSITIVE_INFINITY,n=Number.NEGATIVE_INFINITY,i=Number.POSITIVE_INFINITY,r=Number.NEGATIVE_INFINITY;if(gn(e)){const a=e.count,o=e.capacity;let s=e.start;for(let l=0;l<a;l++){const c=e.x[s],f=e.y[s];s++,s>=o&&(s=0),!(!Number.isFinite(c)||!Number.isFinite(f))&&(c<t&&(t=c),c>n&&(n=c),f<i&&(i=f),f>r&&(r=f))}}else if(vn(e)){const a=e.count,o=e.capacity,s=e.xOffset;let l=o>0?e.start:0;for(let c=0;c<a;c++){const f=e.staging[l*2]+s,u=e.staging[l*2+1];o>0?(l++,l>=o&&(l=0)):l++,!(!Number.isFinite(f)||!Number.isFinite(u))&&(f<t&&(t=f),f>n&&(n=f),u<i&&(i=u),u>r&&(r=u))}}else if(Zi(e)){const a=Math.min(e.x.length,e.y.length);for(let o=0;o<a;o++){const s=e.x[o],l=e.y[o];!Number.isFinite(s)||!Number.isFinite(l)||(s<t&&(t=s),s>n&&(n=s),l<i&&(i=l),l>r&&(r=l))}}else if(Qi(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData. Use typed arrays (Float32Array, Float64Array, etc.).");const a=e,o=Math.floor(a.length/2);for(let s=0;s<o;s++){const l=a[s*2],c=a[s*2+1];!Number.isFinite(l)||!Number.isFinite(c)||(l<t&&(t=l),l>n&&(n=l),c<i&&(i=c),c>r&&(r=c))}}else{const a=e.length;for(let o=0;o<a;o++){const s=e[o];if(s==null||typeof s!="object")continue;let l,c;Array.isArray(s)?(l=s[0],c=s[1]):(l=s.x,c=s.y),!(!Number.isFinite(l)||!Number.isFinite(c))&&(l<t&&(t=l),l>n&&(n=l),c<i&&(i=c),c>r&&(r=c))}}return!Number.isFinite(t)||!Number.isFinite(n)||!Number.isFinite(i)||!Number.isFinite(r)?null:(t===n&&(n=t+1),i===r&&(r=i+1),{xMin:t,xMax:n,yMin:i,yMax:r})}function Oh(e){let t=Number.POSITIVE_INFINITY,n=Number.NEGATIVE_INFINITY;if(gn(e)){const i=e.count,r=e.capacity;let a=e.start;for(let o=0;o<i;o++){const s=e.x[a];a++,a>=r&&(a=0),Number.isFinite(s)&&(s<t&&(t=s),s>n&&(n=s))}}else if(vn(e)){const i=e.count,r=e.capacity,a=e.xOffset;let o=r>0?e.start:0;for(let s=0;s<i;s++){const l=e.staging[o*2]+a;r>0?(o++,o>=r&&(o=0)):o++,Number.isFinite(l)&&(l<t&&(t=l),l>n&&(n=l))}}else if(Zi(e)){const i=e.x.length;for(let r=0;r<i;r++){const a=e.x[r];Number.isFinite(a)&&(a<t&&(t=a),a>n&&(n=a))}}else if(Qi(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData. Use typed arrays (Float32Array, Float64Array, etc.).");const i=e,r=Math.floor(i.length/2);for(let a=0;a<r;a++){const o=i[a*2];Number.isFinite(o)&&(o<t&&(t=o),o>n&&(n=o))}}else{const i=e.length;for(let r=0;r<i;r++){const a=e[r];if(a==null||typeof a!="object")continue;const o=Array.isArray(a)?a[0]:a.x;Number.isFinite(o)&&(o<t&&(t=o),o>n&&(n=o))}}return!Number.isFinite(t)||!Number.isFinite(n)?null:(t===n&&(n=t+1),{xMin:t,xMax:n})}const Xn=new WeakMap;function Wh(e){if(gn(e)||vn(e)){const t=typeof e.contentEpoch=="number"&&Number.isFinite(e.contentEpoch)?e.contentEpoch|0:0;return{count:e.count,contentEpoch:t}}return{count:He(e),contentEpoch:0}}function Ba(e){if(e==null||typeof e!="object")return!1;const t=e,n=gn(e)||vn(e),i=Wh(e),r=Xn.get(t);if(n){if(r&&r.sticky===!1&&r.count===i.count&&r.contentEpoch===i.contentEpoch)return r.hadGaps}else if(r?.sticky===!0&&r.hadGaps===!0)return!0;const a=(()=>{if(Array.isArray(e)){for(let s=0;s<e.length;s++){const l=e[s];if(l==null||typeof l!="object")return!0;const c=qi(l)?l[0]:l.x,f=qi(l)?l[1]:l.y;if(!Number.isFinite(c)||!Number.isFinite(f))return!0}return!1}const o=i.count;for(let s=0;s<o;s++){const l=Pe(e,s),c=yt(e,s);if(!Number.isFinite(l)||!Number.isFinite(c))return!0}return!1})();return n?Xn.set(t,{hadGaps:a,sticky:!1,count:i.count,contentEpoch:i.contentEpoch}):a&&Xn.set(t,{hadGaps:!0,sticky:!0}),a}function Yf(e,t,n,i){if(!(n<=0)){if(n>=e.length){e.length=0,t.length=0,i&&(i.length=0);return}e.copyWithin(0,n),t.copyWithin(0,n),e.length-=n,t.length-=n,i&&(i.copyWithin(0,n),i.length-=n)}}function $f(e){if(Array.isArray(e))return e.filter(i=>{if(i==null||typeof i!="object")return!1;const r=qi(i)?i[0]:i.x,a=qi(i)?i[1]:i.y;return Number.isFinite(r)&&Number.isFinite(a)});const t=He(e),n=[];for(let i=0;i<t;i++){const r=Pe(e,i),a=yt(e,i);Number.isFinite(r)&&Number.isFinite(a)&&n.push([r,a])}return n}function Ei(e){return Array.isArray(e)}function Lh(e,t){const n=He(e),i=n-1;if(t<=0||n===0)return new Int32Array(0);if(t===1)return new Int32Array([0]);if(t===2)return n>=2?new Int32Array([0,i]):new Int32Array([0]);if(n<=t){const f=new Int32Array(n);for(let u=0;u<n;u++)f[u]=u;return f}const r=new Int32Array(t);r[0]=0,r[t-1]=i;const a=(n-2)/(t-2);let o=0,s=1;const l=Pe(e,i),c=yt(e,i);for(let f=0;f<t-2;f++){let u=Math.floor(a*f)+1,d=Math.min(Math.floor(a*(f+1))+1,i);u>=d&&(u=Math.min(u,i-1),d=Math.min(u+1,i));const m=Math.floor(a*(f+1))+1,p=Math.min(Math.floor(a*(f+2))+1,i);let y=l,b=c;if(m<p){let g=0,S=0,N=0;for(let v=m;v<p;v++)g+=Pe(e,v),S+=yt(e,v),N++;N>0&&(y=g/N,b=S/N)}const w=Pe(e,o),M=yt(e,o);let h=-1,x=u;for(let g=u;g<d;g++){const S=Pe(e,g),N=yt(e,g),v=(w-y)*(N-M)-(w-S)*(b-M),F=v<0?-v:v;F>h&&(h=F,x=g)}r[s++]=x,o=x}return r}function _s(e,t){const n=He(e),i=Math.floor(t);if(i<=0||n===0)return[];if(n<=i){const o=new Array(n);for(let s=0;s<n;s++){const l=Cn(e,s);o[s]=l!==void 0?[Pe(e,s),yt(e,s),l]:[Pe(e,s),yt(e,s)]}return o}const r=Lh(e,i),a=new Array(r.length);for(let o=0;o<r.length;o++){const s=r[o],l=Cn(e,s);a[o]=l!==void 0?[Pe(e,s),yt(e,s),l]:[Pe(e,s),yt(e,s)]}return a}function Vh(e,t){const n=e.length>>>1,i=n-1;if(t<=0||n===0)return new Int32Array(0);if(t===1)return new Int32Array([0]);if(t===2)return n>=2?new Int32Array([0,i]):new Int32Array([0]);if(n<=t){const f=new Int32Array(n);for(let u=0;u<n;u++)f[u]=u;return f}const r=new Int32Array(t);r[0]=0,r[t-1]=i;const a=(n-2)/(t-2);let o=0,s=1;const l=e[i*2+0],c=e[i*2+1];for(let f=0;f<t-2;f++){let u=Math.floor(a*f)+1,d=Math.min(Math.floor(a*(f+1))+1,i);u>=d&&(u=Math.min(u,i-1),d=Math.min(u+1,i));const m=Math.floor(a*(f+1))+1,p=Math.min(Math.floor(a*(f+2))+1,i);let y=l,b=c;if(m<p){let g=0,S=0,N=0;for(let v=m;v<p;v++)g+=e[v*2+0],S+=e[v*2+1],N++;N>0&&(y=g/N,b=S/N)}const w=e[o*2+0],M=e[o*2+1];let h=-1,x=u;for(let g=u;g<d;g++){const S=e[g*2+0],N=e[g*2+1],v=(w-y)*(N-M)-(w-S)*(b-M),F=v<0?-v:v;F>h&&(h=F,x=g)}r[s++]=x,o=x}return r}function _h(e,t){const n=e.length,i=n-1;if(t<=0||n===0)return new Int32Array(0);if(t===1)return new Int32Array([0]);if(t===2)return n>=2?new Int32Array([0,i]):new Int32Array([0]);if(n<=t){const u=new Int32Array(n);for(let d=0;d<n;d++)u[d]=d;return u}const r=new Int32Array(t);r[0]=0,r[t-1]=i;const a=(n-2)/(t-2);let o=0,s=1;const l=e[i],c=Ei(l)?l[0]:l.x,f=Ei(l)?l[1]:l.y;for(let u=0;u<t-2;u++){let d=Math.floor(a*u)+1,m=Math.min(Math.floor(a*(u+1))+1,i);d>=m&&(d=Math.min(d,i-1),m=Math.min(d+1,i));const p=Math.floor(a*(u+1))+1,y=Math.min(Math.floor(a*(u+2))+1,i);let b=c,w=f;if(p<y){let N=0,v=0,F=0;for(let P=p;P<y;P++){const B=e[P],R=Ei(B)?B[0]:B.x,C=Ei(B)?B[1]:B.y;N+=R,v+=C,F++}F>0&&(b=N/F,w=v/F)}const M=e[o],h=Ei(M)?M[0]:M.x,x=Ei(M)?M[1]:M.y;let g=-1,S=d;for(let N=d;N<m;N++){const v=e[N],F=Ei(v)?v[0]:v.x,P=Ei(v)?v[1]:v.y,B=(h-b)*(P-x)-(h-F)*(w-x),R=B<0?-B:B;R>g&&(g=R,S=N)}r[s++]=S,o=S}return r}function Yh(e,t){const n=Math.floor(t);if(e instanceof Float32Array){const o=e.length>>>1;if(n<=0||o===0)return new Float32Array(0);if(o<=n)return e;const s=Vh(e,n),l=new Float32Array(s.length*2);for(let c=0;c<s.length;c++){const f=s[c];l[c*2+0]=e[f*2+0],l[c*2+1]=e[f*2+1]}return l}const i=e.length;if(n<=0||i===0)return[];if(i<=n)return e;const r=_h(e,n),a=new Array(r.length);for(let o=0;o<r.length;o++)a[o]=e[r[o]];return a}function Xf(e){const t=Math.floor(e);return Number.isFinite(t)?t:0}function $h(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&"x"in e&&"y"in e&&typeof e.x=="object"&&typeof e.y=="object"&&"length"in e.x&&"length"in e.y}function Xh(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&ArrayBuffer.isView(e)}function Ys(e,t,n){const i=He(e),r=Xf(t);if(r<=0||i===0)return[];if(r===1){const l=Pe(e,0),c=yt(e,0),f=Cn(e,0);return f!==void 0?[[l,c,f]]:[[l,c]]}if(r===2)if(i>=2){const l=Pe(e,0),c=yt(e,0),f=Cn(e,0),u=Pe(e,i-1),d=yt(e,i-1),m=Cn(e,i-1);return[f!==void 0?[l,c,f]:[l,c],m!==void 0?[u,d,m]:[u,d]]}else{const l=Pe(e,0),c=yt(e,0),f=Cn(e,0);return f!==void 0?[[l,c,f]]:[[l,c]]}const a=i-1,o=new Array(r);{const l=Pe(e,0),c=yt(e,0),f=Cn(e,0);o[0]=f!==void 0?[l,c,f]:[l,c];const u=Pe(e,a),d=yt(e,a),m=Cn(e,a);o[r-1]=m!==void 0?[u,d,m]:[u,d]}const s=(i-2)/(r-2);for(let l=0;l<r-2;l++){let c=Math.floor(s*l)+1,f=Math.min(Math.floor(s*(l+1))+1,a);c>=f&&(c=Math.min(c,a-1),f=Math.min(c+1,a));let u=null;if(n==="average"){let d=0,m=0,p=0,y=0,b=0;for(let w=c;w<f;w++){const M=Pe(e,w),h=yt(e,w);if(!Number.isFinite(M)||!Number.isFinite(h))continue;d+=M,m+=h,y++;const x=Cn(e,w);typeof x=="number"&&Number.isFinite(x)&&(p+=x,b++)}if(y>0){const w=d/y,M=m/y;b>0?u=[w,M,p/b]:u=[w,M]}}else{let d=n==="max"?Number.NEGATIVE_INFINITY:Number.POSITIVE_INFINITY,m=c;for(let w=c;w<f;w++){const M=yt(e,w);Number.isFinite(M)&&(n==="max"?M>d&&(d=M,m=w):M<d&&(d=M,m=w))}const p=Pe(e,m),y=yt(e,m),b=Cn(e,m);u=b!==void 0?[p,y,b]:[p,y]}if(u===null){const d=Pe(e,c),m=yt(e,c),p=Cn(e,c);u=p!==void 0?[d,m,p]:[d,m]}o[l+1]=u}return o}function Ci(e,t,n){const i=Xf(n),r=He(e);if(t==="none"||!(i>0)||r<=i)return e;switch(t){case"lttb":{if(e instanceof Float32Array)return Yh(e,i);if(e instanceof Float64Array||Xh(e)||$h(e))return _s(e,i);const a=e;if(Ba(e)){const o=a.filter(s=>s!==null);return _s(o,i)}return _s(a,i)}case"average":return Ys(e,i,"average");case"max":return Ys(e,i,"max");case"min":return Ys(e,i,"min");default:return e}}function Hh(e){return Array.isArray(e)}function Hl(e,t){const n=Math.floor(t),i=e.length;if(n<2||i<=n)return e;const r=new Array(n);if(r[0]=e[0],r[n-1]=e[i-1],n===2)return r;const a=Hh(e[0]),o=(i-2)/(n-2);if(a){const s=e;for(let l=0;l<n-2;l++){let c=Math.floor(o*l)+1,f=Math.min(Math.floor(o*(l+1))+1,i-1);c>=f&&(c=Math.min(c,i-2),f=Math.min(c+1,i-1));const u=s[c],d=s[f-1],m=u[0],p=u[1],y=d[2];let b=-1/0,w=1/0;for(let M=c;M<f;M++){const h=s[M],x=h[3],g=h[4];g>b&&(b=g),x<w&&(w=x)}r[l+1]=[m,p,y,w,b]}}else{const s=e;for(let l=0;l<n-2;l++){let c=Math.floor(o*l)+1,f=Math.min(Math.floor(o*(l+1))+1,i-1);c>=f&&(c=Math.min(c,i-2),f=Math.min(c+1,i-1));const u=s[c],d=s[f-1],m=u.timestamp,p=u.open,y=d.close;let b=-1/0,w=1/0;for(let M=c;M<f;M++){const h=s[M],x=h.high,g=h.low;x>b&&(b=x),g<w&&(w=g)}r[l+1]={timestamp:m,open:p,close:y,low:w,high:b}}}return r}function ka(e){if(typeof e!="string")return"";const t=e.trim();return t.length>0?t:""}function $r(e){return ka(e.stack)===""?!1:e.type==="area"||e.type==="line"&&e.areaStyle!=null}function Hf(e){return e.sampling==="none"?e.rawData??e.data??[]:e.data??e.rawData??[]}function jh(e){const t=Hf(e);return e.connectNulls?$f(t):t}function qh(e){if(e.length<=1)return!0;const t=He(e[0].data);for(let n=1;n<e.length;n++)if(He(e[n].data)!==t)return!1;for(let n=0;n<t;n++){const i=Pe(e[0].data,n),r=Number.isFinite(i);for(let a=1;a<e.length;a++){const o=Pe(e[a].data,n),s=Number.isFinite(o);if(r!==s||r&&o!==i)return!1}}return!0}function Kh(e){const t=e.length===0?0:He(e[0].data),n=new Float64Array(t),i=new Float64Array(t),r=[];for(let a=0;a<e.length;a++){const o=e[a],s=o.data,l=new Float64Array(t),c=new Float64Array(t);for(let f=0;f<t;f++){const u=Pe(s,f),d=yt(s,f);if(!Number.isFinite(u)||!Number.isFinite(d)){l[f]=Number.NaN,c[f]=Number.NaN;continue}if(d>=0){const m=n[f];l[f]=m,c[f]=m+d,n[f]=c[f]}else{const m=i[f];l[f]=m,c[f]=m+d,i[f]=c[f]}}r.push({seriesIndex:o.seriesIndex,yBottom:l,yTop:c})}return r}function Zh(e){const t=new Map,n=new Map,i=[];for(let r=0;r<e.length;r++){const a=e[r],o=a.data,s=He(o),l=new Float64Array(s),c=new Float64Array(s);for(let f=0;f<s;f++){const u=Pe(o,f),d=yt(o,f);if(!Number.isFinite(u)||!Number.isFinite(d)){l[f]=Number.NaN,c[f]=Number.NaN;continue}if(d>=0){const m=t.get(u)??0;l[f]=m,c[f]=m+d,t.set(u,c[f])}else{const m=n.get(u)??0;l[f]=m,c[f]=m+d,n.set(u,c[f])}}i.push({seriesIndex:a.seriesIndex,yBottom:l,yTop:c})}return i}function ds(e){return e.length===0?[]:qh(e)?Kh(e):Zh(e)}function Qh(e){let t=Number.POSITIVE_INFINITY,n=Number.NEGATIVE_INFINITY;for(let i=0;i<e.length;i++){const{yBottom:r,yTop:a}=e[i],o=Math.min(r.length,a.length);for(let s=0;s<o;s++){const l=r[s],c=a[s];Number.isFinite(l)&&(l<t&&(t=l),l>n&&(n=l)),Number.isFinite(c)&&(c<t&&(t=c),c>n&&(n=c))}}return!Number.isFinite(t)||!Number.isFinite(n)?null:(t===n&&(n=t+1),{yMin:t,yMax:n})}function Jh(e,t,n){if(!Number.isFinite(n)||e.length===0)return null;let i=0,r=0,a=!1;for(let o=0;o<e.length;o++){const s=e[o].data,l=t[o];if(!l)continue;const c=He(s);for(let f=0;f<c;f++){const u=Pe(s,f);if(!Number.isFinite(u)||u!==n)continue;const d=l.yTop[f],m=l.yBottom[f];!Number.isFinite(d)||!Number.isFinite(m)||(a=!0,d>i&&(i=d),m<r&&(r=m),d<r&&(r=d),m>i&&(i=m))}}return a?i>0&&r<0?i+r:i>0?i:r<0?r:0:null}function e0(e){const{layers:t,geometries:n,xTarget:i,yTarget:r,xTolerance:a}=e;if(!Number.isFinite(i)||!Number.isFinite(r))return null;const o=Number.isFinite(a)&&a>=0?a:0;let s=null;for(let c=0;c<t.length;c++){const f=t[c].data,u=n[c];if(!u)continue;const d=He(f);for(let m=0;m<d;m++){const p=Pe(f,m),y=yt(f,m),b=u.yBottom[m],w=u.yTop[m];if(!Number.isFinite(p)||!Number.isFinite(y)||!Number.isFinite(b)||!Number.isFinite(w))continue;const M=Math.abs(p-i);if(M>o)continue;const h=Math.min(b,w),x=Math.max(b,w);if(r<h||r>x)continue;const g={seriesIndex:t[c].seriesIndex,dataIndex:m,contributionY:y,yBottom:b,yTop:w,x:p,layerOrder:c,dx:M};(s===null||g.dx<s.dx||g.dx===s.dx&&g.layerOrder>s.layerOrder)&&(s=g)}}if(!s)return null;const l=Jh(t,n,s.x);return{seriesIndex:s.seriesIndex,dataIndex:s.dataIndex,contributionY:s.contributionY,yBottom:s.yBottom,yTop:s.yTop,stackTotal:l??s.yTop,x:s.x}}function fs(e,t){const n=t?.includeHidden===!0,i=new Map;for(let r=0;r<e.length;r++){const a=e[r];if(!n&&a.visible===!1||!$r(a))continue;const o=ka(a.stack),s=`${a.yAxis??"y"}\0${o}`;let l=i.get(s);l||(l=[],i.set(s,l)),l.push({seriesIndex:r,series:a})}return i}function jf(e,t,n){const i=fs(e,{includeHidden:n?.includeHidden===!0});if(i.size===0)return null;const r=n?.xWindow!=null&&Number.isFinite(n.xWindow.min)&&Number.isFinite(n.xWindow.max),a=r?n.xWindow.min:0,o=r?n.xWindow.max:0;let s=Number.POSITIVE_INFINITY,l=Number.NEGATIVE_INFINITY,c=!1;for(const[f,u]of i){if((f.split("\0")[0]??"y")!==t)continue;const d=u.map(p=>{const y=p.series,b=n?.preferRawData===!0?y.rawData??y.data??[]:y.data??y.rawData??[];return{seriesIndex:p.seriesIndex,data:b}}),m=ds(d);for(let p=0;p<m.length;p++){const y=m[p],b=d[p].data,w=Math.min(y.yBottom.length,y.yTop.length,He(b));for(let M=0;M<w;M++){if(r){const g=Pe(b,M);if(!Number.isFinite(g)||g<a||g>o)continue}const h=y.yBottom[M],x=y.yTop[M];Number.isFinite(h)&&(c=!0,h<s&&(s=h),h>l&&(l=h)),Number.isFinite(x)&&(c=!0,x<s&&(s=x),x>l&&(l=x))}}}return!c||!Number.isFinite(s)||!Number.isFinite(l)?null:(s===l&&(l=s+1),{yMin:s,yMax:l})}const rc=new Set;function ac(e,t){rc.has(e)||(rc.add(e),console.warn(t))}function qf(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&!ArrayBuffer.isView(e)&&"x"in e&&"y"in e&&"y1"in e&&typeof e.x=="object"&&typeof e.y=="object"&&typeof e.y1=="object"&&"length"in e.x&&"length"in e.y&&"length"in e.y1}function Kf(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&ArrayBuffer.isView(e)}function t0(e){return Array.isArray(e)}function n0(e){return typeof e=="object"&&!!e&&!Array.isArray(e)&&"x"in e&&"y"in e&&"y1"in e}function xn(e){if(Array.isArray(e))return e.length;if(qf(e)){const t=e.x.length|0,n=e.y.length|0,i=e.y1.length|0,r=Math.min(t,n,i);return(t!==n||n!==i)&&ac("xyy-len",`ChartGPU band series: x/y/y1 length mismatch (x=${t}, y=${n}, y1=${i}); using min length ${r}.`),Math.max(0,r)}if(Kf(e)){const t=e.length|0;return t%3!==0&&ac("interleaved-stride",`ChartGPU band series: interleaved Xyy length ${t} is not a multiple of 3; truncating to ${Math.floor(t/3)} points.`),Math.max(0,Math.floor(t/3))}return 0}function un(e,t){if(t<0)return null;if(Array.isArray(e)){if(t>=e.length)return null;const n=e[t];if(n==null)return null;if(t0(n)){const i=n[0],r=n[1],a=n[2];return!Number.isFinite(i)&&!Number.isFinite(r)&&!Number.isFinite(a)?null:{x:i,y:r,y1:a}}return n0(n)?{x:n.x,y:n.y,y1:n.y1}:null}if(qf(e)){const n=xn(e);return t>=n?null:{x:Number(e.x[t]),y:Number(e.y[t]),y1:Number(e.y1[t])}}if(Kf(e)){const n=e,i=xn(e);if(t>=i)return null;const r=t*3;return{x:Number(n[r]),y:Number(n[r+1]),y1:Number(n[r+2])}}return null}function vu(e,t){const n=un(e,t);return n?n.x:Number.NaN}function jn(e){const t=xn(e);let n=Number.POSITIVE_INFINITY,i=Number.NEGATIVE_INFINITY,r=Number.POSITIVE_INFINITY,a=Number.NEGATIVE_INFINITY;for(let o=0;o<t;o++){const s=un(e,o);s&&(Number.isFinite(s.x)&&(s.x<n&&(n=s.x),s.x>i&&(i=s.x)),Number.isFinite(s.y)&&(s.y<r&&(r=s.y),s.y>a&&(a=s.y)),Number.isFinite(s.y1)&&(s.y1<r&&(r=s.y1),s.y1>a&&(a=s.y1)))}return!Number.isFinite(n)||!Number.isFinite(i)||!Number.isFinite(r)||!Number.isFinite(a)?null:(n===i&&(i=n+1),r===a&&(a=r+1),{xMin:n,xMax:i,yMin:r,yMax:a})}function i0(e,t){const n=xn(e);let i=Number.POSITIVE_INFINITY,r=Number.NEGATIVE_INFINITY;const a=t!=null&&Number.isFinite(t.min)&&Number.isFinite(t.max),o=a?t.min:0,s=a?t.max:0;for(let l=0;l<n;l++){const c=un(e,l);c&&(a&&(!Number.isFinite(c.x)||c.x<o||c.x>s)||(Number.isFinite(c.y)&&(c.y<i&&(i=c.y),c.y>r&&(r=c.y)),Number.isFinite(c.y1)&&(c.y1<i&&(i=c.y1),c.y1>r&&(r=c.y1))))}return!Number.isFinite(i)||!Number.isFinite(r)?null:(i===r&&(r=i+1),{yMin:i,yMax:r})}function r0(e,t){const n=xn(e);let i=Number.POSITIVE_INFINITY,r=Number.NEGATIVE_INFINITY;const a=t!=null&&Number.isFinite(t.min)&&Number.isFinite(t.max),o=a?t.min:0,s=a?t.max:0;for(let l=0;l<n;l++){const c=un(e,l);c&&(a&&(!Number.isFinite(c.x)||c.x<o||c.x>s)||(Number.isFinite(c.y)&&c.y>0&&(c.y<i&&(i=c.y),c.y>r&&(r=c.y)),Number.isFinite(c.y1)&&c.y1>0&&(c.y1<i&&(i=c.y1),c.y1>r&&(r=c.y1))))}return!Number.isFinite(i)||!Number.isFinite(r)||!(i>0)||!(r>0)?null:{yMin:i,yMax:r}}function wa(e){const t=xn(e),n=new Array(t),i=new Array(t),r=new Array(t);for(let a=0;a<t;a++){const o=un(e,a);n[a]=o?o.x:Number.NaN,i[a]=o?o.y:Number.NaN,r[a]=o?o.y1:Number.NaN}return{x:n,y:i,y1:r}}function wu(e){if(e==null)return!1;if(Array.isArray(e)){if(e.length===0)return!0;for(let t=0;t<e.length;t++){const n=e[t];if(n!=null)return Array.isArray(n)?n.length>=3:typeof n=="object"?"y1"in n:!1}return!0}if(ArrayBuffer.isView(e)){const t=e.length|0;return t===0||t%3===0}return typeof e=="object"&&"y1"in e&&"x"in e&&"y"in e}function a0(e,t,n){const i=n??xn(e),r=i*4;if(t.length<r)throw new Error(`packBandPoints: out length ${t.length} < required ${r}`);for(let a=0;a<i;a++){const o=un(e,a),s=a*4;if(!o){t[s]=Number.NaN,t[s+1]=Number.NaN,t[s+2]=Number.NaN,t[s+3]=0;continue}t[s]=Number.isFinite(o.x)?o.x:Number.NaN,t[s+1]=Number.isFinite(o.y)?o.y:Number.NaN,t[s+2]=Number.isFinite(o.y1)?o.y1:Number.NaN,t[s+3]=0}return i}function oc(e,t,n,i){const r=i??xn(e),a=r*2;if(t.length<a)throw new Error(`packBandStrokeXY: out length ${t.length} < required ${a}`);for(let o=0;o<r;o++){const s=un(e,o),l=o*2;if(!s){t[l]=Number.NaN,t[l+1]=Number.NaN;continue}const c=n===0?s.y:s.y1;!Number.isFinite(s.x)||!Number.isFinite(c)?(t[l]=Number.NaN,t[l+1]=Number.NaN):(t[l]=s.x,t[l+1]=c)}return r}function Zf(e){const t=xn(e);for(let n=0;n<t;n++){if(Array.isArray(e)&&e[n]==null)return!0;const i=un(e,n);if(!i||!Number.isFinite(i.x)||!Number.isFinite(i.y)||!Number.isFinite(i.y1))return!0}return!1}function o0(e){const t=xn(e),n=[],i=[],r=[];for(let a=0;a<t;a++){const o=un(e,a);o&&(!Number.isFinite(o.x)||!Number.isFinite(o.y)||!Number.isFinite(o.y1)||(n.push(o.x),i.push(o.y),r.push(o.y1)))}return{x:n,y:i,y1:r}}function Qf(e){const t=Math.floor(e);return Number.isFinite(t)?t:0}function s0(e,t){const n=xn(e),i=Qf(t);if(i<=0||n===0)return[];if(i===1){const u=un(e,0);return u?[[u.x,u.y,u.y1]]:[]}if(n<=i){const u=[];for(let d=0;d<n;d++){const m=un(e,d);m?u.push([m.x,m.y,m.y1]):u.push([Number.NaN,Number.NaN,Number.NaN])}return u}const r=n-1,a=new Int32Array(i);a[0]=0,a[i-1]=r;const o=(n-2)/(i-2);let s=0;const l=u=>{const d=un(e,u);if(!d||!Number.isFinite(d.x))return{x:Number.NaN,m:Number.NaN};const m=Number.isFinite(d.y)?d.y:0,p=Number.isFinite(d.y1)?d.y1:m;return{x:d.x,m:(m+p)/2}},c=l(r);for(let u=0;u<i-2;u++){let d=Math.floor(o*u)+1,m=Math.min(Math.floor(o*(u+1))+1,r);d>=m&&(d=Math.min(d,r-1),m=Math.min(d+1,r));const p=Math.floor(o*(u+1))+1,y=Math.min(Math.floor(o*(u+2))+1,r);let b=c.x,w=c.m;if(p<y){let g=0,S=0,N=0;for(let v=p;v<y;v++){const F=l(v);!Number.isFinite(F.x)||!Number.isFinite(F.m)||(g+=F.x,S+=F.m,N++)}N>0&&(b=g/N,w=S/N)}const M=l(s);let h=-1,x=d;for(let g=d;g<m;g++){const S=l(g),N=(M.x-b)*(S.m-M.m)-(M.x-S.x)*(w-M.m),v=N<0?-N:N;v>h&&(h=v,x=g)}a[u+1]=x,s=x}const f=new Array(i);for(let u=0;u<i;u++){const d=un(e,a[u]);f[u]=d?[d.x,d.y,d.y1]:[Number.NaN,Number.NaN,Number.NaN]}return f}function l0(e,t,n){const i=xn(e),r=Qf(t);if(r<=0||i===0)return[];if(i<=r){const s=[];for(let l=0;l<i;l++){const c=un(e,l);s.push(c?[c.x,c.y,c.y1]:[Number.NaN,Number.NaN,Number.NaN])}return s}const a=[],o=i/r;for(let s=0;s<r;s++){const l=Math.floor(s*o),c=Math.min(i,Math.floor((s+1)*o));if(!(l>=c))if(n==="average"){let f=0,u=0,d=0,m=0,p=0,y=0;for(let b=l;b<c;b++){const w=un(e,b);w&&(Number.isFinite(w.x)&&(f+=w.x,m++),Number.isFinite(w.y)&&(u+=w.y,p++),Number.isFinite(w.y1)&&(d+=w.y1,y++))}m===0&&p===0&&y===0?a.push([Number.NaN,Number.NaN,Number.NaN]):a.push([m>0?f/m:Number.NaN,p>0?u/p:Number.NaN,y>0?d/y:Number.NaN])}else{let f=Number.POSITIVE_INFINITY,u=Number.NEGATIVE_INFINITY;const d=l+c-1>>>1;for(let y=l;y<c;y++){const b=un(e,y);if(!b)continue;const w=Math.min(Number.isFinite(b.y)?b.y:Number.POSITIVE_INFINITY,Number.isFinite(b.y1)?b.y1:Number.POSITIVE_INFINITY),M=Math.max(Number.isFinite(b.y)?b.y:Number.NEGATIVE_INFINITY,Number.isFinite(b.y1)?b.y1:Number.NEGATIVE_INFINITY);Number.isFinite(w)&&w<f&&(f=w),Number.isFinite(M)&&M>u&&(u=M)}const m=un(e,d),p=m&&Number.isFinite(m.x)?m.x:Number.NaN;!Number.isFinite(f)||!Number.isFinite(u)?a.push([p,Number.NaN,Number.NaN]):a.push([p,f,u])}}return a}function Jf(e,t,n){const i=xn(e);return t==="none"||t==="ohlc"||i<=n||n<=0?e:t==="lttb"?s0(e,n):t==="average"||t==="max"||t==="min"?l0(e,n,t):e}function Oo(e,t,n){const i=xn(e),r=[],a=Math.min(t,n),o=Math.max(t,n);for(let s=0;s<i;s++){const l=un(e,s);!l||!Number.isFinite(l.x)||l.x<a||l.x>o||r.push([l.x,l.y,l.y1])}return r}function u0(e){let t=2166136261;return t=Math.imul(t^xn(e)>>>0,16777619)>>>0,t=Math.imul(t^762141,16777619)>>>0,t=Math.imul(t^723485,16777619)>>>0,t>>>0}function em(e,t,n){const i=xn(t),r=n?.newSrcOffset??0,a=n?.keepNewCount??i-r,o=Math.min(i,r+Math.max(0,a));for(let s=r;s<o;s++){const l=un(t,s);if(!l){e.x.push(Number.NaN),e.y.push(Number.NaN),e.y1.push(Number.NaN);continue}e.x.push(l.x),e.y.push(l.y),e.y1.push(l.y1)}return e.x.length}function tm(e,t){const n=jn(t);return e?n?{xMin:Math.min(e.xMin,n.xMin),xMax:Math.max(e.xMax,n.xMax),yMin:Math.min(e.yMin,n.yMin),yMax:Math.max(e.yMax,n.yMax)}:e:n}function ui(e){return{x:e.x,y:e.y,y1:e.y1}}const sc=new Set;function ki(e,t){sc.has(e)||(sc.add(e),console.warn(t))}function yr(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&!ArrayBuffer.isView(e)&&"x"in e&&"y"in e&&"high"in e&&"low"in e&&typeof e.x=="object"&&typeof e.y=="object"&&typeof e.high=="object"&&typeof e.low=="object"&&"length"in e.x&&"length"in e.y&&"length"in e.high&&"length"in e.low}function Nu(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&!ArrayBuffer.isView(e)&&"x"in e&&"y"in e&&"yError"in e&&!("high"in e)&&!("low"in e)}function nm(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&!ArrayBuffer.isView(e)&&"x"in e&&"y"in e&&"yErrorHigh"in e&&"yErrorLow"in e&&!("high"in e)&&!("low"in e)}function Xr(e){return Nu(e)||nm(e)}function im(e){if(e==null)return!1;if(Array.isArray(e)){if(e.length===0)return!0;for(let t=0;t<e.length;t++){const n=e[t];if(n!=null)return Array.isArray(n)?n.length>=4:typeof n=="object"?"high"in n&&"low"in n||"yError"in n||"yErrorHigh"in n&&"yErrorLow"in n:!1}return!0}return!!(yr(e)||Xr(e))}function rm(e){return Array.isArray(e)}function am(e){return typeof e=="object"&&!!e&&!Array.isArray(e)&&"x"in e&&"y"in e&&"high"in e&&"low"in e}function om(e){return typeof e!="object"||!e||Array.isArray(e)||!("x"in e)||!("y"in e)||"high"in e||"low"in e?!1:"yError"in e||"yErrorHigh"in e&&"yErrorLow"in e}function sm(e){const t=Number(e.x),n=Number(e.y);if(!Number.isFinite(n))return{x:t,y:n,high:Number.NaN,low:Number.NaN};if(typeof e.yError=="number"){const a=Math.abs(e.yError);return Number.isFinite(a)?{x:t,y:n,high:n+a,low:n-a}:{x:t,y:n,high:Number.NaN,low:Number.NaN}}const i=Math.abs(Number(e.yErrorHigh)),r=Math.abs(Number(e.yErrorLow));return!Number.isFinite(i)||!Number.isFinite(r)?{x:t,y:n,high:Number.NaN,low:Number.NaN}:{x:t,y:n,high:n+i,low:n-r}}function Na(e,t){return!Number.isFinite(e)||!Number.isFinite(t)?{high:e,low:t,swapped:!1}:t>e?(ki("low-gt-high","ChartGPU errorBar: low > high for at least one sample; swapping endpoints."),{high:t,low:e,swapped:!0}):{high:e,low:t,swapped:!1}}function $s(e,t){return typeof e=="number"?e:Number(e[t])}function lm(e){const t=e.x.length|0,n=e.y.length|0;let i=Math.min(t,n);if(Nu(e)){if(typeof e.yError!="number"){const p=e.yError.length|0;(p!==t||t!==n)&&ki("rel-sym-len",`ChartGPU errorBar: x/y/yError length mismatch (x=${t}, y=${n}, yError=${p}); using min length.`),i=Math.min(i,p)}else t!==n&&ki("rel-sym-xy",`ChartGPU errorBar: x/y length mismatch (x=${t}, y=${n}); using min length ${i}.`);const f=new Array(i),u=new Array(i),d=new Array(i),m=new Array(i);for(let p=0;p<i;p++){const y=Number(e.x[p]),b=Number(e.y[p]),w=Math.abs($s(e.yError,p));f[p]=y,u[p]=b,Number.isFinite(b)&&Number.isFinite(w)?(d[p]=b+w,m[p]=b-w):(d[p]=Number.NaN,m[p]=Number.NaN)}return{x:f,y:u,high:d,low:m}}const r=e.yErrorHigh,a=e.yErrorLow;if(typeof r!="number"&&(i=Math.min(i,r.length|0)),typeof a!="number"&&(i=Math.min(i,a.length|0)),t!==n||typeof r!="number"||typeof a!="number"){const f=typeof r=="number"?i:r.length|0,u=typeof a=="number"?i:a.length|0;(t!==n||f!==t||u!==t)&&ki("rel-asym-len",`ChartGPU errorBar: relative channel length mismatch (x=${t}, y=${n}, yErrorHigh=${f}, yErrorLow=${u}); using min length ${i}.`)}const o=new Array(i),s=new Array(i),l=new Array(i),c=new Array(i);for(let f=0;f<i;f++){const u=Number(e.x[f]),d=Number(e.y[f]),m=Math.abs($s(r,f)),p=Math.abs($s(a,f));o[f]=u,s[f]=d,Number.isFinite(d)&&Number.isFinite(m)&&Number.isFinite(p)?(l[f]=d+m,c[f]=d-p):(l[f]=Number.NaN,c[f]=Number.NaN)}return{x:o,y:s,high:l,low:c}}function Hr(e){if(Xr(e))return lm(e);if(yr(e))return Dr(e);const t=e,n=t.length,i=new Array(n),r=new Array(n),a=new Array(n),o=new Array(n);for(let s=0;s<n;s++){const l=t[s];if(l==null){i[s]=Number.NaN,r[s]=Number.NaN,a[s]=Number.NaN,o[s]=Number.NaN;continue}if(rm(l)){if(l.length<4){ki("tuple-short","ChartGPU errorBar: array tuples must be [x, y, high, low] (length ≥ 4); short tuples become gaps."),i[s]=Number.NaN,r[s]=Number.NaN,a[s]=Number.NaN,o[s]=Number.NaN;continue}const c=Na(Number(l[2]),Number(l[3]));i[s]=Number(l[0]),r[s]=Number(l[1]),a[s]=c.high,o[s]=c.low;continue}if(am(l)){const c=Na(Number(l.high),Number(l.low));i[s]=Number(l.x),r[s]=Number(l.y),a[s]=c.high,o[s]=c.low;continue}if(om(l)){const c=sm(l);i[s]=c.x,r[s]=c.y,a[s]=c.high,o[s]=c.low;continue}ki("array-shape","ChartGPU errorBar: unsupported array sample shape (need [x,y,high,low], {x,y,high,low}, or relative {x,y,yError*}); using NaN gap."),i[s]=Number.NaN,r[s]=Number.NaN,a[s]=Number.NaN,o[s]=Number.NaN}return{x:i,y:r,high:a,low:o}}function _n(e){if(Array.isArray(e))return e.length;if(yr(e)){const t=e.x.length|0,n=e.y.length|0,i=e.high.length|0,r=e.low.length|0,a=Math.min(t,n,i,r);return(t!==n||n!==i||i!==r)&&ki("hlc-len",`ChartGPU errorBar: x/y/high/low length mismatch (x=${t}, y=${n}, high=${i}, low=${r}); using min length ${a}.`),Math.max(0,a)}if(Nu(e)){const t=e.x.length|0,n=e.y.length|0;if(typeof e.yError=="number")return t!==n&&ki("rel-len-s",`ChartGPU errorBar: x/y length mismatch (x=${t}, y=${n}); using min.`),Math.max(0,Math.min(t,n));const i=e.yError.length|0,r=Math.min(t,n,i);return(t!==n||n!==i)&&ki("rel-len-s2",`ChartGPU errorBar: x/y/yError length mismatch (x=${t}, y=${n}, yError=${i}); using min ${r}.`),Math.max(0,r)}if(nm(e)){const t=e.x.length|0,n=e.y.length|0;let i=Math.min(t,n);return typeof e.yErrorHigh!="number"&&(i=Math.min(i,e.yErrorHigh.length|0)),typeof e.yErrorLow!="number"&&(i=Math.min(i,e.yErrorLow.length|0)),Math.max(0,i)}return 0}function zn(e,t){if(t<0)return null;if(Xr(e)){const n=lm(e);return zn(n,t)}if(Array.isArray(e)){if(t>=e.length)return null;const n=e[t];if(n==null)return null;if(rm(n)){if(n.length<4)return null;const i=Na(Number(n[2]),Number(n[3]));return{x:Number(n[0]),y:Number(n[1]),high:i.high,low:i.low}}if(am(n)){const i=Na(Number(n.high),Number(n.low));return{x:Number(n.x),y:Number(n.y),high:i.high,low:i.low}}return om(n)?sm(n):null}if(yr(e)){const n=_n(e);if(t>=n)return null;const i=Na(Number(e.high[t]),Number(e.low[t]));return{x:Number(e.x[t]),y:Number(e.y[t]),high:i.high,low:i.low}}return null}function um(e,t="both"){return!e||!Number.isFinite(e.x)||!Number.isFinite(e.y)?!1:t==="both"?Number.isFinite(e.high)&&Number.isFinite(e.low):t==="high"?Number.isFinite(e.high):Number.isFinite(e.low)}function gi(e,t="vertical"){const n=yr(e)&&!Xr(e)?e:Hr(e),i=_n(n);let r=Number.POSITIVE_INFINITY,a=Number.NEGATIVE_INFINITY,o=Number.POSITIVE_INFINITY,s=Number.NEGATIVE_INFINITY;for(let l=0;l<i;l++){const c=zn(n,l);c&&(t==="horizontal"?(Number.isFinite(c.x)&&(c.x<r&&(r=c.x),c.x>a&&(a=c.x)),Number.isFinite(c.high)&&(c.high<r&&(r=c.high),c.high>a&&(a=c.high)),Number.isFinite(c.low)&&(c.low<r&&(r=c.low),c.low>a&&(a=c.low)),Number.isFinite(c.y)&&(c.y<o&&(o=c.y),c.y>s&&(s=c.y))):(Number.isFinite(c.x)&&(c.x<r&&(r=c.x),c.x>a&&(a=c.x)),Number.isFinite(c.y)&&(c.y<o&&(o=c.y),c.y>s&&(s=c.y)),Number.isFinite(c.high)&&(c.high<o&&(o=c.high),c.high>s&&(s=c.high)),Number.isFinite(c.low)&&(c.low<o&&(o=c.low),c.low>s&&(s=c.low))))}return!Number.isFinite(r)||!Number.isFinite(a)||!Number.isFinite(o)||!Number.isFinite(s)?null:(r===a&&(a=r+1),o===s&&(s=o+1),{xMin:r,xMax:a,yMin:o,yMax:s})}function cm(e,t,n="vertical"){const i=gi(t,n);return e?i?{xMin:Math.min(e.xMin,i.xMin),xMax:Math.max(e.xMax,i.xMax),yMin:Math.min(e.yMin,i.yMin),yMax:Math.max(e.yMax,i.yMax)}:e:i}function Dr(e){const t=yr(e)?e:Hr(e),n=_n(t),i=new Array(n),r=new Array(n),a=new Array(n),o=new Array(n);for(let s=0;s<n;s++){const l=zn(t,s);l?(i[s]=l.x,r[s]=l.y,a[s]=l.high,o[s]=l.low):(i[s]=Number.NaN,r[s]=Number.NaN,a[s]=Number.NaN,o[s]=Number.NaN)}return{x:i,y:r,high:a,low:o}}function dm(e,t,n){const i=Hr(t),r=_n(i),a=n?.newSrcOffset??0,o=n?.keepNewCount??r-a,s=Math.min(r,a+Math.max(0,o));for(let l=a;l<s;l++){const c=zn(i,l);c?(e.x.push(c.x),e.y.push(c.y),e.high.push(c.high),e.low.push(c.low)):(e.x.push(Number.NaN),e.y.push(Number.NaN),e.high.push(Number.NaN),e.low.push(Number.NaN))}}function c0(e){const t=_n(e);if(t===0)return 0;const n=Xr(e)||Array.isArray(e)?Hr(e):e,i=zn(n,0),r=zn(n,t>>1),a=zn(n,t-1);let o=t*2654435761;const s=l=>{l&&(o^=Math.floor(l.x)|0,o=o*1664525+Math.floor(l.y)|0,o=o*1664525+Math.floor(l.high)|0,o=o*1664525+Math.floor(l.low)|0)};return s(i),s(r),s(a),o>>>0}function jl(e,t="vertical"){const n=yr(e)&&!Xr(e)?e:Hr(e),i=_n(n),r=[];for(let o=0;o<i;o++){const s=zn(n,o);if(!s)continue;const l=t==="horizontal"?s.y:s.x;Number.isFinite(l)&&r.push(l)}if(r.length<2)return 1;r.sort((o,s)=>o-s);let a=Number.POSITIVE_INFINITY;for(let o=1;o<r.length;o++){const s=r[o]-r[o-1];s>0&&s<a&&(a=s)}return Number.isFinite(a)&&a>0?a:1}const d0=1e-15;function f0(e,t,n){if(!Number.isFinite(e)||!Number.isFinite(t))return null;const i=Number.isFinite(n)?n:0,r=Math.abs(t-i)<=d0;return{x:e,y:t,baseline:i,zeroLength:r}}function m0(e,t){if(e.zeroLength)return null;const n=Math.max(0,t),i=Math.min(e.baseline,e.y),r=Math.max(e.baseline,e.y);return{minX:e.x-n,maxX:e.x+n,minY:i,maxY:r}}function Vr(e,t){const n=En(e),i=Number.isFinite(t)?t:0;if(!n)return Number.isFinite(i)?{xMin:0,xMax:1,yMin:i,yMax:i}:null;let r=n.yMin,a=n.yMax;return Number.isFinite(i)&&(i<r&&(r=i),i>a&&(a=i)),{xMin:n.xMin,xMax:n.xMax,yMin:r,yMax:a}}function lc(e,t,n){return e>=n.minX&&e<=n.maxX&&t>=n.minY&&t<=n.maxY}function uc(e,t,n){const i=Math.max(0,t),r=Math.max(0,n);return{minX:e.minX-i,maxX:e.maxX+i,minY:e.minY-r,maxY:e.maxY+r}}function p0(e,t,n){const i=Math.max(0,n);return{minX:e-i,maxX:e+i,minY:t-i,maxY:t+i}}const fm=new Set(["before","middle","after"]);function Wo(e){return e===!0?"after":e===!1||e==null?null:typeof e=="string"&&fm.has(e)?e:null}function h0(e){return e==null||e===!0||e===!1?!1:typeof e=="string"?!fm.has(e):typeof e!="boolean"}function y0(e,t){return Number.isFinite(e)&&Number.isFinite(t)}function mm(e,t){const n=Math.max(0,e|0);return n<=1?n:t==="middle"?3*n-2:2*n-1}function g0(e,t,n){const i=He(e);if(i<=0)return{x:new Float64Array(0),y:new Float64Array(0)};const r=mm(i,t),a=new Float64Array(r),o=new Float64Array(r);let s=0,l=Number.NaN,c=Number.NaN,f=!1;const u=(d,m)=>{a[s]=d,o[s]=m,s++};for(let d=0;d<i;d++){const m=Pe(e,d),p=yt(e,d);if(!y0(m,p)){f=!1;continue}if(!f){u(m,p),l=m,c=p,f=!0;continue}if(t==="after")u(m,c),u(m,p);else if(t==="before")u(l,p),u(m,p);else{const y=(l+m)*.5;u(y,c),u(y,p),u(m,p)}l=m,c=p}return s===r?{x:a,y:o}:{x:a.subarray(0,s),y:o.subarray(0,s)}}function x0(e,t,n,i,r){const a=He(e);if(a<=0)return{x:new Float64Array(0),yBottom:new Float64Array(0),yTop:new Float64Array(0)};const o=mm(a,i),s=new Float64Array(o),l=new Float64Array(o),c=new Float64Array(o);let f=0,u=Number.NaN,d=Number.NaN,m=Number.NaN,p=!1;const y=(b,w,M)=>{s[f]=b,l[f]=w,c[f]=M,f++};for(let b=0;b<a;b++){const w=Pe(e,b),M=t[b],h=n[b];if(!Number.isFinite(w)||!Number.isFinite(M)||!Number.isFinite(h)){p=!1;continue}if(!p){y(w,M,h),u=w,d=M,m=h,p=!0;continue}if(i==="after")y(w,d,m),y(w,M,h);else if(i==="before")y(u,M,h),y(w,M,h);else{const x=(u+w)*.5;y(x,d,m),y(x,M,h),y(w,M,h)}u=w,d=M,m=h}return f===o?{x:s,yBottom:l,yTop:c}:{x:s.subarray(0,f),yBottom:l.subarray(0,f),yTop:c.subarray(0,f)}}function b0(e){return{x:e.x,y:e.y}}const pm=2166136261,v0=16777619;let Gr=0;const Or=(e,t)=>Math.imul(e^t>>>0,v0)>>>0;function na(e){Gr=Gr+1>>>0;let t=pm>>>0;return t=Or(t,He(e)),t=Or(t,Gr),t=Or(t,12648430),t>>>0}function cc(e){Gr=Gr+1>>>0;let t=pm>>>0;return t=Or(t,e.length),t=Or(t,Gr),t=Or(t,61902),t>>>0}const Ra=1e-6;function ql(e){const t=He(e);if(t<=0)return!1;const n=t===1?[0]:t===2?[0,1]:[0,t/2|0,t-1];for(let i=0;i<n.length;i++){const r=n[i],a=Pe(e,r);if(!Number.isFinite(a)||Math.abs(a-r)>Ra)return!1}for(let i=0;i<t;i++){const r=Pe(e,i);if(!Number.isFinite(r)||Math.abs(r-i)>Ra)return!1}return!0}function Kl(e){const t=He(e);if(t<=0)return!1;const n=t===1?[0]:t===2?[0,1]:[0,t/4|0,t/2|0,3*t/4|0,t-1];for(let i=0;i<n.length;i++){const r=n[i],a=Pe(e,r);if(!Number.isFinite(a)||Math.abs(a-r)>Ra)return!1}return!0}function cr(e){const t=He(e);if(t<=0)return 0;let n=(t|0)*2654435761;for(let i=0;i<t;i++){const r=Pe(e,i),a=Number.isFinite(r)?Math.round(r*1e3)|0:2147483647;n=Math.imul(n^a,2246822507)+i}return n|0}function w0(e,t,n){if(e==null)return!1;const i=He(t);if(i<=0||He(e)!==i)return!1;const r=i===1?[0]:i===2?[0,1]:[0,i/4|0,i/2|0,3*i/4|0,i-1];let a=!0,o=!0;for(let s=0;s<r.length;s++){const l=r[s],c=Pe(t,l),f=Pe(e,l);if((!Number.isFinite(c)||Math.abs(c-l)>Ra)&&(a=!1),(!Number.isFinite(f)||Math.abs(f-l)>Ra)&&(o=!1),!a&&!o)break}if(a&&o){if(n!=null&&n.prevIndexSortedProven){const s=cr(t),l=n.prevIndexSortedFingerprint!==void 0?n.prevIndexSortedFingerprint:cr(e);if(s===l&&Kl(t))return"indexSorted"}if(ql(t))return"indexSorted"}for(let s=0;s<i;s++){const l=Pe(e,s),c=Pe(t,s);if(!Number.isFinite(l)||!Number.isFinite(c)||l!==c)return!1}return"equalX"}function N0(e,t,n,i){const r=He(e);if(r!==n||r<=0||t.length<r*2)return!1;for(let a=0;a<r;a++){const o=Pe(e,a),s=t[a*2]+i;if(!Number.isFinite(o)||!Number.isFinite(s)||o!==s)return!1}return!0}function M0(e,t,n){const i=He(e);if(i!==n||i<=0||t.length<i)return!1;const r=i===1?[0]:i===2?[0,1]:[0,i/4|0,i/2|0,3*i/4|0,i-1];for(let a=0;a<r.length;a++){const o=r[a],s=Pe(e,o),l=t[o];if(!Number.isFinite(s)||!Number.isFinite(l)||s!==l)return!1}for(let a=0;a<i;a++){const o=Pe(e,a),s=t[a];if(!Number.isFinite(o)||!Number.isFinite(s)||o!==s)return!1}return!0}function S0(e,t,n){const i=Math.min(n,He(t));let r=!1;for(let a=0;a<i;a++){const o=yt(t,a),s=e[a*2+1];o!==s&&!(Number.isNaN(o)&&Number.isNaN(s))&&(r=!0),e[a*2+1]=o}return r}function F0(e,t,n){const i=Math.min(n,He(t));let r=!1;for(let a=0;a<i;a++){const o=yt(t,a);if(!Number.isFinite(o))return null;const s=e[a];o!==s&&(r=!0),e[a]=o}return r}function C0(e,t){const n=He(e),i=He(t);if(n<=0||i<=0)return null;const r=new Array(n);for(let a=0;a<n;a++){const o=Pe(e,a);if(!Number.isFinite(o))return null;const s=Math.round(o);if(s<0||s>=i)return null;r[a]=[o,yt(t,s)]}return r}const wo=()=>({min:[1/0,1/0,1/0],max:[-1/0,-1/0,-1/0]}),A0=e=>Number.isFinite(e.min[0])&&Number.isFinite(e.min[1])&&Number.isFinite(e.min[2])&&Number.isFinite(e.max[0])&&Number.isFinite(e.max[1])&&Number.isFinite(e.max[2])&&e.min[0]<=e.max[0]&&e.min[1]<=e.max[1]&&e.min[2]<=e.max[2],Wr=(e,t,n,i)=>{!Number.isFinite(t)||!Number.isFinite(n)||!Number.isFinite(i)||(t<e.min[0]&&(e.min[0]=t),n<e.min[1]&&(e.min[1]=n),i<e.min[2]&&(e.min[2]=i),t>e.max[0]&&(e.max[0]=t),n>e.max[1]&&(e.max[1]=n),i>e.max[2]&&(e.max[2]=i))},UM=(e,t)=>{Wr(e,t.min[0],t.min[1],t.min[2]),Wr(e,t.max[0],t.max[1],t.max[2])},GM=e=>[(e.min[0]+e.max[0])*.5,(e.min[1]+e.max[1])*.5,(e.min[2]+e.max[2])*.5],I0=e=>[e.max[0]-e.min[0],e.max[1]-e.min[1],e.max[2]-e.min[2]],OM=e=>{const t=I0(e),n=Math.max(t[0],1e-6),i=Math.max(t[1],1e-6),r=Math.max(t[2],1e-6);return .5*Math.hypot(n,i,r)},WM=e=>{if(e&&A0(e)){const t=[e.min[0],e.min[1],e.min[2]],n=[e.max[0],e.max[1],e.max[2]];for(let i=0;i<3;i++)n[i]-t[i]<1e-9&&(t[i]=t[i]-.5,n[i]=n[i]+.5);return{min:t,max:n}}return{min:[-.5,-.5,-.5],max:[.5,.5,.5]}};function vi(e){if(!(e==null||!Number.isFinite(e)||e<=0))return Math.floor(e)}function P0(e){const t=Math.min(e.maxBufferSize,e.maxStorageBufferBindingSize);return Math.max(1,Math.floor(t/8))}function B0(e,t,n,i){const r=vi(e);if(!i)return r;const a=P0(i),o=Math.min(i.maxBufferSize,i.maxStorageBufferBindingSize),s=Math.max(0,t|0),l=Math.max(0,n|0),c=s+l,f=Math.max(4,c*2*4);return r==null?f>o||c>a?a:void 0:r<=a?r:a}function xi(e,t,n){const i=Math.max(0,e|0),r=Math.max(0,t|0);if(r===0){const s=vi(n);return{nextCount:i,dropPrevCount:0,newSrcOffset:0,keepNewCount:0,didWindow:!1,isStrictReplace:!1,ringCapacity:s??0,isRing:s!=null}}const a=vi(n);if(a==null)return{nextCount:i+r,dropPrevCount:0,newSrcOffset:0,keepNewCount:r,didWindow:!1,isStrictReplace:!1,ringCapacity:0,isRing:!1};if(r>=a)return{nextCount:a,dropPrevCount:i,newSrcOffset:r-a,keepNewCount:a,didWindow:!0,isStrictReplace:!0,ringCapacity:a,isRing:!0};const o=i+r;if(o>a){const s=o-a;return{nextCount:a,dropPrevCount:s,newSrcOffset:0,keepNewCount:r,didWindow:!0,isStrictReplace:!1,ringCapacity:a,isRing:!0}}return{nextCount:o,dropPrevCount:0,newSrcOffset:0,keepNewCount:r,didWindow:!1,isStrictReplace:!1,ringCapacity:a,isRing:!0}}const dc=16,k0=1.5,R0=e=>{if(e==null||typeof e!="object"||Array.isArray(e)||ArrayBuffer.isView(e))return!1;const t=e;return"x"in t&&"y"in t&&"z"in t},E0=e=>ArrayBuffer.isView(e),Ii=(e,t)=>{const n=e[t];return typeof n=="number"?n:Number.NaN},Xs=()=>({packed:new Float32Array(0),count:0,aabb:null,valueMin:0,valueMax:1,hasValue:!1});function T0(e,t){var n;if(e instanceof DataView)return t("ChartGPU pointCloud3d: DataView interleaved data is not supported."),null;if(e instanceof Float32Array)return{floats:e,floatCount:e.length};if(e instanceof Float64Array){const i=new Float32Array(e.length);for(let r=0;r<e.length;r++)i[r]=e[r];return{floats:i,floatCount:i.length}}return t(`ChartGPU pointCloud3d: interleaved typed array ${((n=e.constructor)==null?void 0:n.name)??"unknown"} is not supported (use Float32Array or Float64Array).`),null}function D0(e,t){const n=t?.warn??(r=>console.warn(r)),i=t?.valueOverride;if(e==null)return Xs();if(E0(e)){const r=T0(e,n);if(!r)return Xs();const{floats:a,floatCount:o}=r;(o<3||o%3!==0)&&o>0&&n(`ChartGPU pointCloud3d: interleaved XYZ length (${o}) must be a multiple of 3; truncating.`);const s=Math.floor(o/3),l=new Float32Array(s*4),c=wo();let f=1/0,u=-1/0,d=!1,m=0;for(let b=0;b<s;b++){const w=Number(a[b*3]),M=Number(a[b*3+1]),h=Number(a[b*3+2]);if(!Number.isFinite(w)||!Number.isFinite(M)||!Number.isFinite(h))continue;let x=0;if(i&&b<i.length){const S=Ii(i,b);Number.isFinite(S)&&(x=S,d=!0,x<f&&(f=x),x>u&&(u=x))}const g=m*4;l[g]=w,l[g+1]=M,l[g+2]=h,l[g+3]=x,Wr(c,w,M,h),m++}const p=m===s?l:l.subarray(0,m*4),y=m>0&&Number.isFinite(c.min[0])?{min:[c.min[0],c.min[1],c.min[2]],max:[c.max[0],c.max[1],c.max[2]]}:null;return{packed:p,count:m,aabb:y,valueMin:d?f:0,valueMax:d?u:1,hasValue:d}}if(R0(e)){e.size!=null&&n("ChartGPU pointCloud3d: data.size is reserved and ignored in v1; use pointStyle.size for billboard diameter (CSS px).");const r=e.x.length,a=e.y.length,o=e.z.length,s=Math.min(r,a,o);(r!==a||a!==o)&&n(`ChartGPU pointCloud3d: x/y/z length mismatch (${r},${a},${o}); using min length ${s}.`);const l=i??e.value;l&&l.length<s&&n(`ChartGPU pointCloud3d: value length (${l.length}) < point count (${s}); trailing values treated as 0.`);const c=new Float32Array(s*4),f=wo();let u=1/0,d=-1/0,m=!1,p=0;for(let w=0;w<s;w++){const M=Ii(e.x,w),h=Ii(e.y,w),x=Ii(e.z,w);if(!Number.isFinite(M)||!Number.isFinite(h)||!Number.isFinite(x))continue;let g=0;if(l&&w<l.length){const N=Ii(l,w);Number.isFinite(N)&&(g=N,m=!0,g<u&&(u=g),g>d&&(d=g))}const S=p*4;c[S]=M,c[S+1]=h,c[S+2]=x,c[S+3]=g,Wr(f,M,h,x),p++}const y=p===s?c:c.subarray(0,p*4),b=p>0&&Number.isFinite(f.min[0])?{min:[f.min[0],f.min[1],f.min[2]],max:[f.max[0],f.max[1],f.max[2]]}:null;return{packed:y,count:p,aabb:b,valueMin:m?u:0,valueMax:m?d:1,hasValue:m}}if(Array.isArray(e)){const r=e.length,a=new Float32Array(r*4),o=wo();let s=1/0,l=-1/0,c=!1,f=0;for(let m=0;m<r;m++){const p=e[m];if(p==null)continue;let y,b,w;if(Array.isArray(p))y=Number(p[0]),b=Number(p[1]),w=Number(p[2]);else if(typeof p=="object"){const x=p;y=Number(x.x),b=Number(x.y),w=Number(x.z)}else continue;if(!Number.isFinite(y)||!Number.isFinite(b)||!Number.isFinite(w))continue;let M=0;if(i&&m<i.length){const x=Ii(i,m);Number.isFinite(x)&&(M=x,c=!0,M<s&&(s=M),M>l&&(l=M))}const h=f*4;a[h]=y,a[h+1]=b,a[h+2]=w,a[h+3]=M,Wr(o,y,b,w),f++}const u=f===r?a:a.subarray(0,f*4),d=f>0&&Number.isFinite(o.min[0])?{min:[o.min[0],o.min[1],o.min[2]],max:[o.max[0],o.max[1],o.max[2]]}:null;return{packed:u,count:f,aabb:d,valueMin:c?s:0,valueMax:c?l:1,hasValue:c}}return n("ChartGPU pointCloud3d: unrecognized data format."),Xs()}const ja=(e,t,n,i,r)=>{const a=wo();let o=1/0,s=-1/0,l=!1;for(let c=0;c<t;c++){const f=e[c*4],u=e[c*4+1],d=e[c*4+2],m=e[c*4+3];Wr(a,f,u,d),Number.isFinite(m)&&(m!==0||r)&&(l=l||r||m!==0,m<o&&(o=m),m>s&&(s=m))}return{aabb:t>0&&Number.isFinite(a.min[0])?{min:[a.min[0],a.min[1],a.min[2]],max:[a.max[0],a.max[1],a.max[2]]}:null,valueMin:l&&Number.isFinite(o)?o:n,valueMax:l&&Number.isFinite(s)?s:i,hasValue:l||r}};function LM(e,t,n,i){const r=D0(n,i),a=vi(i?.maxPoints);if(r.count===0){if(a!=null&&t>a){const d=t-a,m=new Float32Array(a*4);m.set(e.subarray(d*4,t*4));const p=ja(m,a,0,1,!1);return{packed:m,count:a,...p}}const u=ja(e,t,0,1,!1);return{packed:e,count:t,...u}}const o=xi(t,r.count,a);if(o.isStrictReplace){const u=o.keepNewCount,d=o.newSrcOffset,m=Math.max(u,a??u),p=new Float32Array(m*4);p.set(r.packed.subarray(d*4,(d+u)*4),0);const y=ja(p,u,r.valueMin,r.valueMax,r.hasValue);return{packed:p,count:u,...y}}const s=t-o.dropPrevCount,l=o.nextCount;let c;if(o.dropPrevCount===0&&e.length>=l*4)c=e,c.set(r.packed.subarray(0,r.count*4),t*4);else{let u;if(a!=null)u=Math.max(a,l,dc);else for(u=Math.max(dc,e.length/4);u<l;)u=Math.ceil(u*k0);c=new Float32Array(u*4),s>0&&c.set(e.subarray(o.dropPrevCount*4,t*4),0),c.set(r.packed.subarray(o.newSrcOffset*4,(o.newSrcOffset+o.keepNewCount)*4),s*4)}const f=ja(c,l,r.valueMin,r.valueMax,r.hasValue);return{packed:c,count:l,...f}}function z0(e){if(e==null)return!1;if(ArrayBuffer.isView(e)){if(e instanceof DataView)return!1;if(e instanceof Float32Array||e instanceof Float64Array){const t=Math.floor(e.length/3);for(let n=0;n<t;n++){const i=e[n*3],r=e[n*3+1],a=e[n*3+2];if(Number.isFinite(i)&&Number.isFinite(r)&&Number.isFinite(a))return!0}return!1}return Math.floor(e.byteLength/4/3)>0}if(Array.isArray(e)){for(let t=0;t<e.length;t++){const n=e[t];if(n==null)continue;let i,r,a;if(Array.isArray(n))i=Number(n[0]),r=Number(n[1]),a=Number(n[2]);else if(typeof n=="object"){const o=n;i=Number(o.x),r=Number(o.y),a=Number(o.z)}else continue;if(Number.isFinite(i)&&Number.isFinite(r)&&Number.isFinite(a))return!0}return!1}if(typeof e=="object"&&"x"in e&&"y"in e&&"z"in e){const t=e,n=Math.min(t.x.length,t.y.length,t.z.length);for(let i=0;i<n;i++){const r=Ii(t.x,i),a=Ii(t.y,i),o=Ii(t.z,i);if(Number.isFinite(r)&&Number.isFinite(a)&&Number.isFinite(o))return!0}return!1}return!1}function Ki(e){return e.type!=="pointCloud3d"&&e.type!=="surface3d"}const U0=new Set(["line","area","bar","scatter","pie","candlestick","ohlc","heatmap","band","errorBar","impulse"]),G0=new Set(["pointCloud3d","surface3d"]);function O0(e){const t=e?.type==="orthographic"?"orthographic":Mr.type,n=typeof e?.fovY=="number"&&Number.isFinite(e.fovY)&&e.fovY>0?e.fovY:Mr.fovY,i=typeof e?.near=="number"&&Number.isFinite(e.near)&&e.near>0?e.near:Mr.near,r=typeof e?.far=="number"&&Number.isFinite(e.far)&&e.far>i?e.far:Mr.far,a=typeof e?.orthoSize=="number"&&Number.isFinite(e.orthoSize)&&e.orthoSize>0?e.orthoSize:Mr.orthoSize,o=Array.isArray(e?.up)&&e.up.length===3&&e.up.every(c=>typeof c=="number"&&Number.isFinite(c))?[e.up[0],e.up[1],e.up[2]]:Mr.up,s=Array.isArray(e?.eye)&&e.eye.length===3&&e.eye.every(c=>typeof c=="number"&&Number.isFinite(c))?[e.eye[0],e.eye[1],e.eye[2]]:void 0,l=Array.isArray(e?.target)&&e.target.length===3&&e.target.every(c=>typeof c=="number"&&Number.isFinite(c))?[e.target[0],e.target[1],e.target[2]]:void 0;return{type:t,fovY:n,near:i,far:r,eye:s,target:l,up:o,orthoSize:a}}function W0(e){return{orbit:e?.orbit!==!1,pan:e?.pan!==!1,zoom:e?.zoom!==!1,orbitSpeed:typeof e?.orbitSpeed=="number"&&Number.isFinite(e.orbitSpeed)?e.orbitSpeed:Ls.orbitSpeed,zoomSpeed:typeof e?.zoomSpeed=="number"&&Number.isFinite(e.zoomSpeed)?e.zoomSpeed:Ls.zoomSpeed,panSpeed:typeof e?.panSpeed=="number"&&Number.isFinite(e.panSpeed)?e.panSpeed:Ls.panSpeed}}function Hs(e,t){const n=typeof e?.name=="string"&&e.name.trim()?e.name:t,i=typeof e?.tickCount=="number"&&Number.isFinite(e.tickCount)&&e.tickCount>=2?Math.min(20,Math.floor(e.tickCount)):Wf.tickCount,r=typeof e?.min=="number"&&Number.isFinite(e.min)?e.min:void 0,a=typeof e?.max=="number"&&Number.isFinite(e.max)?e.max:void 0;return{name:n,type:"value",min:r,max:a,tickCount:i,visible:e?.visible!==!1}}function L0(e){const t=Hs(e?.x,"X"),n=Hs(e?.y,"Y"),i=Hs(e?.z,"Z"),r=e?.labelMode==="dom"||e?.labelMode==="gpu"||e?.labelMode==="auto"?e.labelMode:Wf.labelMode;return{x:t,y:n,z:i,xName:t.name,yName:n.name,zName:i.name,showBox:e?.showBox!==!1,showGrid:e?.showGrid!==!1,labelMode:r}}function V0(e,t){var n,i,r;const a=typeof((n=e.pointStyle)==null?void 0:n.size)=="number"&&Number.isFinite(e.pointStyle.size)&&e.pointStyle.size>0?e.pointStyle.size:Hu.pointSize,o=typeof((i=e.pointStyle)==null?void 0:i.opacity)=="number"&&Number.isFinite(e.pointStyle.opacity)?Math.min(1,Math.max(0,e.pointStyle.opacity)):Hu.opacity,s=typeof((r=e.pointStyle)==null?void 0:r.color)=="string"&&e.pointStyle.color.trim()?e.pointStyle.color:t.color;let l;if(e.colorBy!=null){const f=e.colorBy.colormap,u=typeof f=="string"&&gu(f)||Array.isArray(f)&&f.length>0?f:"viridis";l={values:e.colorBy.values,colormap:u,min:typeof e.colorBy.min=="number"&&Number.isFinite(e.colorBy.min)?e.colorBy.min:void 0,max:typeof e.colorBy.max=="number"&&Number.isFinite(e.colorBy.max)?e.colorBy.max:void 0}}const c=z0(e.data);return{type:"pointCloud3d",name:e.name,visible:t.visible,data:e.data,color:s,pointStyle:{size:a,color:s,opacity:o},colorBy:l,drawable:c}}function _0(e,t){var n,i;const r=e.colormap,a=typeof r=="string"&&gu(r)||Array.isArray(r)&&r.length>0?r:rr.colormap,o=typeof e.opacity=="number"&&Number.isFinite(e.opacity)?Math.min(1,Math.max(0,e.opacity)):rr.opacity,s=typeof e.lighting=="number"&&Number.isFinite(e.lighting)?Math.min(1,Math.max(0,e.lighting)):rr.lighting,l=e.wireframe===!0,c=Math.floor(Number((n=e.data)==null?void 0:n.columns)),f=Math.floor(Number((i=e.data)==null?void 0:i.rows)),u=e.data!=null&&c>=2&&f>=2&&Number.isFinite(e.data.xStep)&&e.data.xStep!==0&&Number.isFinite(e.data.zStep)&&e.data.zStep!==0&&e.data.y!=null&&e.data.y.length>0,d=typeof e.yMin=="number"&&Number.isFinite(e.yMin)&&typeof e.yMax=="number"&&Number.isFinite(e.yMax);let m=typeof e.yMin=="number"&&Number.isFinite(e.yMin)?e.yMin:0,p=typeof e.yMax=="number"&&Number.isFinite(e.yMax)?e.yMax:1;if(u&&(e.yMin==null||e.yMax==null)&&e.data.y){let g=1/0,S=-1/0;const N=Math.min(e.data.y.length,c*f);for(let v=0;v<N;v++){const F=Number(e.data.y[v]);Number.isFinite(F)&&(F<g&&(g=F),F>S&&(S=F))}Number.isFinite(g)&&(e.yMin==null&&(m=g),e.yMax==null&&(p=S>g?S:g+1))}p>m||(p=m+1);const y=e.contours,b=y?.show===!0;let w=rr.contoursLevels;y?.levels!=null&&(Array.isArray(y.levels)?w=y.levels.filter(g=>typeof g=="number"&&Number.isFinite(g)):typeof y.levels=="number"&&Number.isFinite(y.levels)&&y.levels>0&&(w=Math.min(64,Math.floor(y.levels))));const M=typeof y?.color=="string"&&y.color.trim()?y.color:rr.contoursColor,h=typeof y?.width=="number"&&Number.isFinite(y.width)&&y.width>0?y.width:rr.contoursWidth,x=typeof y?.opacity=="number"&&Number.isFinite(y.opacity)?Math.min(1,Math.max(0,y.opacity)):rr.contoursOpacity;return{type:"surface3d",name:e.name,visible:t.visible,data:e.data,colormap:a,yMin:m,yMax:p,yDomainExplicit:d,wireframe:l,opacity:o,lighting:s,color:t.color,drawable:!!u,contours:{show:b,levels:w,color:M,width:h,opacity:x}}}const Y0=e=>{if(!Array.isArray(e))return;const t=[];for(const n of e){if(n===null||typeof n!="object"||Array.isArray(n))continue;const i=n,r=i.type;if(r!=="inside"&&r!=="slider")continue;const a=i.xAxisIndex,o=i.start,s=i.end,l=i.minSpan,c=i.maxSpan,f=typeof a=="number"&&Number.isFinite(a)?a:void 0,u=typeof o=="number"&&Number.isFinite(o)?o:void 0,d=typeof s=="number"&&Number.isFinite(s)?s:void 0,m=typeof l=="number"&&Number.isFinite(l)?l:void 0,p=typeof c=="number"&&Number.isFinite(c)?c:void 0;t.push({type:r,xAxisIndex:f,start:u,end:d,minSpan:m,maxSpan:p})}return t},$0=e=>{if(!Array.isArray(e))return;const t=[],n=c=>c==="start"||c==="center"||c==="end",i=c=>c==="circle"||c==="rect"||c==="triangle",r=c=>{if(typeof c!="string")return;const f=c.trim();return f.length>0?f:void 0},a=c=>typeof c=="number"&&Number.isFinite(c)?c:void 0,o=c=>{const f=a(c);if(f!=null)return Math.min(1,Math.max(0,f))},s=c=>{if(!Array.isArray(c))return;const f=c.filter(u=>typeof u=="number"&&Number.isFinite(u)).map(u=>u);if(f.length!==0)return Object.freeze(f),f},l=c=>{if(typeof c=="number"&&Number.isFinite(c))return c;if(!Array.isArray(c)||c.length!==4)return;const f=a(c[0]),u=a(c[1]),d=a(c[2]),m=a(c[3]);if(!(f==null||u==null||d==null||m==null))return[f,u,d,m]};for(const c of e){if(c===null||typeof c!="object"||Array.isArray(c))continue;const f=c,u=f.type;if(u!=="lineX"&&u!=="lineY"&&u!=="point"&&u!=="text"&&u!=="bandX")continue;const d=r(f.id),m=f.layer,p=m==="belowSeries"||m==="aboveSeries"?m:void 0,y=f.style,b=y&&typeof y=="object"&&!Array.isArray(y)?(()=>{const h=y,x=r(h.color),g=a(h.lineWidth),S=s(h.lineDash),N=o(h.opacity),v={...x?{color:x}:{},...g!=null?{lineWidth:g}:{},...S?{lineDash:S}:{},...N!=null?{opacity:N}:{}};return Object.keys(v).length>0?v:void 0})():void 0,w=f.label,M=w&&typeof w=="object"&&!Array.isArray(w)?(()=>{const h=w,x=r(h.text),g=r(h.template),S=h.decimals,N=typeof S=="number"&&Number.isFinite(S)&&S>=0?Math.min(20,Math.floor(S)):void 0,v=h.offset,F=Array.isArray(v)&&v.length===2&&typeof v[0]=="number"&&Number.isFinite(v[0])&&typeof v[1]=="number"&&Number.isFinite(v[1])?[v[0],v[1]]:void 0,P=h.anchor,B=n(P)?P:void 0,R=h.background,C=R&&typeof R=="object"&&!Array.isArray(R)?(()=>{const O=R,T=r(O.color),A=o(O.opacity),G=l(O.padding),L=a(O.borderRadius),_={...T?{color:T}:{},...A!=null?{opacity:A}:{},...G!=null?{padding:G}:{},...L!=null?{borderRadius:L}:{}};return Object.keys(_).length>0?_:void 0})():void 0,I={...x?{text:x}:{},...g?{template:g}:{},...N!=null?{decimals:N}:{},...F?{offset:F}:{},...B?{anchor:B}:{},...C?{background:C}:{}};return Object.keys(I).length>0?I:void 0})():void 0;if(u==="bandX"){const h=a(f.from),x=a(f.to);if(h==null||x==null)continue;const g={type:"bandX",from:h,to:x,...d?{id:d}:{},...p?{layer:p}:{},...b?{style:b}:{}};t.push(g);continue}if(u==="lineX"){const h=a(f.x);if(h==null)continue;const x={type:"lineX",x:h,...d?{id:d}:{},...p?{layer:p}:{},...b?{style:b}:{},...M?{label:M}:{}};t.push(x);continue}if(u==="lineY"){const h=a(f.y);if(h==null)continue;const x={type:"lineY",y:h,...d?{id:d}:{},...p?{layer:p}:{},...b?{style:b}:{},...M?{label:M}:{}};t.push(x);continue}if(u==="point"){const h=a(f.x),x=a(f.y);if(h==null||x==null)continue;const g=f.marker,S=g&&typeof g=="object"&&!Array.isArray(g)?(()=>{const v=g,F=v.symbol,P=i(F)?F:void 0,B=a(v.size),R=v.style,C=R&&typeof R=="object"&&!Array.isArray(R)?(()=>{const O=R,T=r(O.color),A=o(O.opacity),G=a(O.lineWidth),L=s(O.lineDash),_={...T?{color:T}:{},...A!=null?{opacity:A}:{},...G!=null?{lineWidth:G}:{},...L?{lineDash:L}:{}};return Object.keys(_).length>0?_:void 0})():void 0,I={...P?{symbol:P}:{},...B!=null?{size:B}:{},...C?{style:C}:{}};return Object.keys(I).length>0?I:void 0})():void 0,N={type:"point",x:h,y:x,...S?{marker:S}:{},...d?{id:d}:{},...p?{layer:p}:{},...b?{style:b}:{},...M?{label:M}:{}};t.push(N);continue}{const h=f.position,x=r(f.text);if(!x||!h||typeof h!="object"||Array.isArray(h))continue;const g=h,S=g.space;if(S!=="data"&&S!=="plot")continue;const N=a(g.x),v=a(g.y);if(N==null||v==null)continue;const F={type:"text",position:{space:S,x:N,y:v},text:x,...d?{id:d}:{},...p?{layer:p}:{},...b?{style:b}:{},...M?{label:M}:{}};t.push(F);continue}}if(t.length!==0)return Object.freeze(t),t},ya=e=>Array.isArray(e)?e.filter(t=>typeof t=="string").map(t=>t.trim()).filter(t=>t.length>0):[],X0=e=>{const t=nc("dark");if(typeof e=="string"){const s=e.trim().toLowerCase();return nc(s==="light"?"light":"dark")}if(e===null||typeof e!="object"||Array.isArray(e))return t;const n=e,i=s=>{const l=n[s];if(typeof l!="string")return;const c=l.trim();return c.length>0?c:void 0},r=n.fontSize,a=typeof r=="number"&&Number.isFinite(r)?r:void 0,o=ya(n.colorPalette);return{backgroundColor:i("backgroundColor")??t.backgroundColor,textColor:i("textColor")??t.textColor,axisLineColor:i("axisLineColor")??t.axisLineColor,axisTickColor:i("axisTickColor")??t.axisTickColor,gridLineColor:i("gridLineColor")??t.gridLineColor,colorPalette:o.length>0?o:Array.from(t.colorPalette),fontFamily:i("fontFamily")??t.fontFamily,fontSize:a??t.fontSize}},In=e=>{if(typeof e!="string")return;const t=e.trim();return t.length>0?t:void 0},H0=e=>{if(typeof e!="string")return;const t=e.trim().toLowerCase();return t==="none"||t==="lttb"||t==="average"||t==="max"||t==="min"||t==="ohlc"?t:void 0},j0=e=>{if(typeof e!="string")return;const t=e.trim().toLowerCase();return t==="points"||t==="density"?t:void 0},q0=e=>{if(typeof e!="string")return;const t=e.trim().toLowerCase();return t==="linear"||t==="sqrt"||t==="log"?t:void 0},K0=e=>{if(typeof e!="number"||!Number.isFinite(e))return;const t=Math.floor(e);return t>0?Math.max(1,t):void 0},Z0=e=>{if(typeof e=="string"){const n=e.trim().toLowerCase();return n==="viridis"||n==="plasma"||n==="inferno"?n:void 0}if(!Array.isArray(e))return;if(e.length>0&&e.every(n=>typeof n=="string"&&n.length>0&&n===n.trim())){const n=e;return Object.isFrozen(n)||Object.freeze(n),n}const t=e.filter(n=>typeof n=="string").map(n=>n.trim()).filter(n=>n.length>0);if(t.length!==0)return Object.freeze(t),t},fc=e=>{if(typeof e!="string")return;const t=e.trim().toLowerCase();return t==="none"||t==="ohlc"?t:void 0},js=e=>{if(typeof e!="number"||!Number.isFinite(e))return;const t=Math.floor(e);return t>0?t:void 0},qs=e=>{if(typeof e!="string")return;const t=e.trim().toLowerCase();return t==="global"||t==="visible"?t:void 0},Q0=e=>{if(typeof e!="string")return;const t=e.trim().toLowerCase();return t==="sticky"||t==="continuous"||t==="animated"?t:void 0},J0=e=>{if(typeof e=="number"&&Number.isFinite(e)&&e>=0)return e;if(Array.isArray(e)&&e.length>=2){const t=e[0],n=e[1];if(typeof t=="number"&&Number.isFinite(t)&&t>=0&&typeof n=="number"&&Number.isFinite(n)&&n>=0)return[t,n]}},ey=e=>{if(typeof e!="number"||!Number.isFinite(e))return;const t=Math.floor(e);return t>=2?Math.min(20,t):void 0},ty=new Set(["value","time","category","log"]),No=(e,t)=>typeof e=="string"&&ty.has(e)?e:t,ny=(e,t)=>{if(e==="log")return t==null?10:typeof t=="number"&&Number.isFinite(t)&&t>0&&t!==1?t:(console.warn(`[ChartGPU] Invalid axis logBase (${String(t)}); falling back to 10.`),10)},Ks=e=>{const t=No(e.type,"value"),n=ny(t,e.logBase),i=Q0(e.autoRange),r=J0(e.growBy),a=ey(e.tickCount);let o=e;return(t!==e.type||n!==e.logBase)&&(o=n!==void 0?{...o,type:t,logBase:n}:{...o,type:t}),e.autoRange!==void 0&&(o={...o,autoRange:i??"sticky"}),e.growBy!==void 0&&(o=r!==void 0?{...o,growBy:r}:{...o,growBy:void 0}),e.tickCount!==void 0&&(o=a!==void 0?{...o,tickCount:a}:{...o,tickCount:void 0}),o},iy=e=>Array.isArray(e),mc=e=>{if(e.length===0)return;let t=Number.POSITIVE_INFINITY,n=Number.NEGATIVE_INFINITY,i=Number.POSITIVE_INFINITY,r=Number.NEGATIVE_INFINITY;if(iy(e[0])){const a=e;for(let o=0;o<a.length;o++){const s=a[o],l=s[0],c=s[3],f=s[4];if(!Number.isFinite(l)||!Number.isFinite(c)||!Number.isFinite(f))continue;const u=Math.min(c,f),d=Math.max(c,f);l<t&&(t=l),l>n&&(n=l),u<i&&(i=u),d>r&&(r=d)}}else{const a=e;for(let o=0;o<a.length;o++){const s=a[o],l=s.timestamp,c=s.low,f=s.high;if(!Number.isFinite(l)||!Number.isFinite(c)||!Number.isFinite(f))continue;const u=Math.min(c,f),d=Math.max(c,f);l<t&&(t=l),l>n&&(n=l),u<i&&(i=u),d>r&&(r=d)}}if(!(!Number.isFinite(t)||!Number.isFinite(n)||!Number.isFinite(i)||!Number.isFinite(r)))return t===n&&(n=t+1),i===r&&(r=i+1),{xMin:t,xMax:n,yMin:i,yMax:r}},ry=e=>{throw new Error(`Unhandled series type: ${e?.type??"unknown"}`)},pc=new Set;function ay(e,t){const n=`${e}:${String(t)}`;pc.has(n)||(pc.add(n),console.warn(`ChartGPU: series[${e}] step value ${JSON.stringify(t)} is invalid; using linear geometry. Valid: true | false | 'before' | 'middle' | 'after'.`))}function hc(e,t){if(!(e==null||e===!1)){if(h0(e)){ay(t,e);return}return Wo(e)??void 0}}const yc=new Set;function gc(e,t){t==="none"||yc.has(e)||(yc.add(e),console.warn(`ChartGPU: series[${e}] has step + sampling '${t}'; step is applied after sampling and is approximate for digital signals — prefer sampling: 'none'.`))}let xc=!1;const bc=new Set,oy=e=>{bc.has(e)||(bc.add(e),console.warn(`ChartGPU: series[${e}] has both stack and baseline; baseline is ignored for stacked mountain/area layout (cumulative floor from 0).`))},vc=new Set,sy=e=>{vc.has(e)||(vc.add(e),console.warn(`ChartGPU: series[${e}] has stack without areaStyle; stack has no fill effect on stroke-only lines.`))};function ly(e){const t=fs(e,{includeHidden:!1});if(t.size!==0)for(const n of t.values()){if(n.length===0)continue;const i=n.map(o=>({seriesIndex:o.seriesIndex,data:o.series.data??[]})),r=ds(i),a=Qh(r);if(a)for(const o of n){const s=e[o.seriesIndex];if(!s)continue;const l=s.rawBounds;if(!l){s.rawBounds={xMin:0,xMax:1,yMin:a.yMin,yMax:a.yMax};continue}s.rawBounds={xMin:l.xMin,xMax:l.xMax,yMin:a.yMin,yMax:a.yMax}}}}const uy=()=>{xc||(console.warn("ChartGPU: Candlestick series rendering is not yet implemented. Series will be skipped."),xc=!0)};function cy(e){const{previousResolvedSeries:t,previousUserOptions:n,userOptions:i,lastUserSeriesElements:r}=e;if(t==null||n==null)return!1;const a=i.series;if(a==null||n.theme!==i.theme||n.palette!==i.palette)return!1;const o=n.coordinateSystem??"cartesian2d",s=i.coordinateSystem??"cartesian2d";if(o!==s||t.length!==a.length)return!1;const l=n.series;if(l==null||l.length!==a.length||l===a&&r==null)return!1;const c=r??l;if(c.length!==a.length)return!1;for(let f=0;f<a.length;f++)if(c[f]!==a[f])return!1;return!0}function wi(e,t,n,i,r,a,o){if(!e||e.type!==t||e.type==="pie"||e.type==="heatmap")return!1;const s=e;return!((s.rawData??s.data)!==n||s.sampling!==i||s.samplingThreshold!==r||(s.connectNulls??!1)!==(a??!1)||typeof s.contentHash!="number"||s.contentHash!==o)}function Ni(e,t,n,i){if(e&&e.type===t&&e.type!=="pie"&&e.type!=="heatmap"){const r=e;if((r.rawData??r.data)===n&&typeof r.contentHash=="number")return r.contentHash}return i()}const wc=new Set;function Nc(e,t){wc.has(e)||(wc.add(e),console.warn(t))}function dy(e){return gu(e)||Array.isArray(e)&&e.length>0&&e.every(t=>typeof t=="string")?e:Pa.colormap}function fy(e){return e==="transparent"||e==="lowest"||e==="highest"?e:Pa.nullHandling}function my(e){return e==="corner"||e==="center"?e:Pa.cellAnchor}function py(e,t){const{sampling:n,samplingThreshold:i,color:r,...a}=e,o=cs(e.data),s=my(e.cellAnchor),l=dy(e.colormap),c=e.zScale==="log"?"log":Pa.zScale,f=fy(e.nullHandling),u=typeof e.opacity=="number"&&Number.isFinite(e.opacity)?e.opacity:Pa.opacity,d=Math.min(1,Math.max(0,u)),m=typeof e.cellGapPx=="number"&&Number.isFinite(e.cellGapPx)&&e.cellGapPx>0?e.cellGapPx:0;if(!o)return Nc(`geom:${t.seriesIndex}`,`ChartGPU: heatmap series[${t.seriesIndex}] has invalid dimensions or zero/non-finite steps; series will not draw.`),{...a,type:"heatmap",visible:t.visible,yAxis:t.yAxis,color:t.color,data:e.data,colormap:l,zMin:0,zMax:1,zDomainExplicit:!1,zScale:c,opacity:d,cellAnchor:s,nullHandling:f,cellGapPx:m,drawable:!1,cellCount:0};const p=o.columns*o.rows;o.zLength!==p&&Nc(`zlen:${t.seriesIndex}:${o.zLength}:${p}`,`ChartGPU: heatmap series[${t.seriesIndex}] z.length (${o.zLength}) !== columns*rows (${p}); drawing min(len, cols*rows) cells.`);const y=typeof e.zMin=="number"&&Number.isFinite(e.zMin)?e.zMin:void 0,b=typeof e.zMax=="number"&&Number.isFinite(e.zMax)?e.zMax:void 0,w=y!=null&&b!=null,M=Fh(e.data.z,p,c);let h=y??M.zMin,x=b??M.zMax;if(y!=null&&b==null&&(x=Math.max(y,M.zMax)),b!=null&&y==null&&(h=Math.min(b,M.zMin)),h===x){const N=h===0?1e-6:Math.abs(h)*1e-6;h-=N,x+=N}const g=bu({xStart:o.xStart,xStep:o.xStep,yStart:o.yStart,yStep:o.yStep,columns:o.columns,rows:o.rows},s),S={xStart:o.xStart,xStep:o.xStep,yStart:o.yStart,yStep:o.yStep,columns:o.columns,rows:o.rows,z:e.data.z};return{...a,type:"heatmap",visible:t.visible,yAxis:t.yAxis,color:t.color,data:S,colormap:l,zMin:h,zMax:x,zDomainExplicit:w,zScale:c,opacity:d,cellAnchor:s,nullHandling:f,cellGapPx:m,rawBounds:g,drawable:o.drawCells>0,cellCount:p}}function hy(e={},t){var n,i,r,a,o,s,l,c;const f=(n=t?.previousResolved)==null?void 0:n.series,u=(i=t?.previousResolved)==null?void 0:i.theme,d=t?.previousUserOptions,m=e.coordinateSystem==="cartesian3d"?"cartesian3d":"cartesian2d",p=O0(e.camera),y=W0(e.interaction3d),b=L0(e.axes3d),w=e.autoScroll,M=typeof w=="boolean"?w:Rn.autoScroll,h=((r=e.performance)==null?void 0:r.lod)==="strict"?"strict":"auto",x={lod:h},g=h==="strict",S=e.animation,N=(typeof S=="boolean"||S!==null&&typeof S=="object"&&!Array.isArray(S)?S:void 0)??!0,v=u!=null&&d!=null&&d.theme===e.theme&&d.palette===e.palette;let F;if(v)F=u;else{const D=X0(e.theme),J=ya(e.palette),se=J.length>0?{...D,colorPalette:J}:D,re=ya(se.colorPalette),H=re.length>0?re:ya(Rn.palette??vo).length>0?ya(Rn.palette??vo):Array.from(vo),xe=H.length>0?H:["#000000"];F={...se,colorPalette:xe.slice()}}const P=Ih(e),B=((D,J)=>{const se=D?.show!==!1,re=In(D?.color)??J.gridLineColor,H=typeof D?.opacity=="number"&&Number.isFinite(D.opacity)?Math.min(1,Math.max(0,D.opacity)):1,xe=(Ce,ze)=>{if(ze===1)return Ce;const Se=Mn(Ce);return Se?`rgba(${Math.round(Se[0]*255)}, ${Math.round(Se[1]*255)}, ${Math.round(Se[2]*255)}, ${Se[3]*ze})`:Ce},ge=xe(re,H),ve=(Ce,ze)=>{if(Ce===!1)return{show:!1,count:0,color:ge};if(Ce===!0||Ce===void 0)return{show:se,count:ze,color:ge};const Se=Ce.show!==!1&&se,we=typeof Ce.count=="number"&&Number.isFinite(Ce.count)&&Ce.count>=0?Math.floor(Ce.count):ze,de=In(Ce.color),Ae=de!=null?xe(de,H):ge;return{show:Se,count:we,color:Ae}};return{show:se,color:ge,opacity:H,horizontal:ve(D?.horizontal,ju.horizontal.count),vertical:ve(D?.vertical,ju.vertical.count)}})(e.gridLines,F),R=Ks(e.xAxis?{...Rn.xAxis,...e.xAxis,type:No(e.xAxis.type,Rn.xAxis.type),autoBounds:qs(e.xAxis.autoBounds)??Rn.xAxis.autoBounds}:{...Rn.xAxis}),C=P?"right":"left",I=[];if((a=e.axes)!=null&&a.y&&e.axes.y.length>0)for(let D=0;D<e.axes.y.length;D++){const J=e.axes.y[D],se=D===0?C:"left";I.push(Ks({...Rn.yAxis,...J,id:J.id??(D===0?"y":`y${D}`),position:J.position??se,type:No(J.type,Rn.yAxis.type),autoBounds:qs(J.autoBounds)??Rn.yAxis.autoBounds}))}else I.push(Ks(e.yAxis?{...Rn.yAxis,...e.yAxis,id:e.yAxis.id??"y",position:e.yAxis.position??C,type:No(e.yAxis.type,Rn.yAxis.type),autoBounds:qs(e.yAxis.autoBounds)??Rn.yAxis.autoBounds}:{...Rn.yAxis,id:"y",position:C}));const O=I.some(D=>(D.position??"left")==="left"),T=I.some(D=>(D.position??"left")==="right"),A=O?Os.leftWithLeftY:Os.leftNoLeftY,G=Os.right,L=()=>{var D;const J=(D=e.grid)==null?void 0:D.right;return J===void 0||T&&J>0&&J<G?G:J},_={left:((o=e.grid)==null?void 0:o.left)??(P?A:Rn.grid.left),right:P?L():((s=e.grid)==null?void 0:s.right)??Rn.grid.right,top:((l=e.grid)==null?void 0:l.top)??Rn.grid.top,bottom:((c=e.grid)==null?void 0:c.bottom)??Rn.grid.bottom},$=I[0].id??"y",U=D=>typeof D=="number"&&Number.isFinite(D),E=U(R.min)&&U(R.max),k=I.length>0&&I.every(D=>U(D.min)&&U(D.max)),V=E&&k?{xMin:R.min,xMax:R.max,yMin:I[0].min,yMax:I[0].max}:void 0,Y=k?{yMin:I[0].min,yMax:I[0].max}:void 0,q=(D,J,se,re)=>{if(V)return{bounds:V,mode:"synthetic"};if(Y){if(se&&D?.rawBoundsMode==="xDataYAxis"&&D.rawBounds)return{bounds:{xMin:D.rawBounds.xMin,xMax:D.rawBounds.xMax,yMin:Y.yMin,yMax:Y.yMax},mode:"xDataYAxis"};let H,xe,ge=!1;if(re!=null&&re.trustIndexSorted||ql(J)){const ve=He(J);H=0,xe=Math.max(1,ve-1),ge=!0}else{const ve=Oh(J);if(!ve)return{bounds:void 0,mode:"xDataYAxis"};H=ve.xMin,xe=ve.xMax}return{bounds:{xMin:H,xMax:xe,yMin:Y.yMin,yMax:Y.yMax},mode:"xDataYAxis",indexSortedHit:ge}}return se&&D?.rawBoundsMode==="data"&&D.rawBounds?{bounds:D.rawBounds,mode:"data"}:{bounds:En(J)??void 0,mode:"data"}},X=t?.previousUserOptions,K=cy({previousResolvedSeries:f,previousUserOptions:X,userOptions:e,lastUserSeriesElements:t?.lastUserSeriesElements}),te=K?f:(e.series??[]).map((D,J)=>{var se,re,H,xe,ge,ve,Ce,ze,Se,we,de,Ae,Ge,me,Ne,ae,ie,Fe,Ue,Oe,lt,Me,je;const Ye=D.type;if(m==="cartesian3d"&&U0.has(Ye))return console.warn(`ChartGPU: series[${J}] type '${Ye}' is not valid in coordinateSystem 'cartesian3d'; skipping.`),null;if(m==="cartesian2d"&&G0.has(Ye))return console.warn(`ChartGPU: series[${J}] type '${Ye}' requires coordinateSystem 'cartesian3d'; skipping.`),null;const rt=In(D.color),Nt=F.colorPalette[J%F.colorPalette.length],gt=rt??Nt,ut=f?.[J],zt=D.visible!==!1,Je=H0(D.sampling)??"lttb",At=js(D.samplingThreshold)??5e3,ct=D.yAxis??$;switch(D.type){case"pointCloud3d":return V0(D,{visible:zt,color:gt});case"surface3d":return _0(D,{visible:zt,color:gt});case"area":{const le=In((se=D.areaStyle)==null?void 0:se.color)??rt??Nt,Ie={opacity:((re=D.areaStyle)==null?void 0:re.opacity)??Ws.opacity,color:le},Re=ka(D.stack);Re!==""&&D.baseline!==void 0&&Number.isFinite(D.baseline)&&oy(J);const pt=D.connectNulls??!1,$e=Ni(ut,"area",D.data,()=>na(D.data)),vt=wi(ut,"area",D.data,Je,At,pt,$e),Ve=vt?ut:null,{bounds:wt,mode:Xe}=q(Ve,D.data,vt),ft=Ve?Ve.data:Je==="none"||Ba(D.data)?D.data:Ci(D.data,Je,At),xt=hc(D.step,J);return xt!=null&&gc(J,Je),{...D,visible:zt,rawData:D.data,data:ft,color:le,areaStyle:Ie,sampling:Je,samplingThreshold:At,rawBounds:wt,rawBoundsMode:Xe,connectNulls:pt,yAxis:ct,contentHash:$e,...Re!==""?{stack:Re}:{stack:void 0},...xt!=null?{step:xt}:{step:void 0}}}case"line":{const le=In((H=D.lineStyle)==null?void 0:H.color)??rt??Nt,Ie={width:((xe=D.lineStyle)==null?void 0:xe.width)??Ya.width,opacity:((ge=D.lineStyle)==null?void 0:ge.opacity)??Ya.opacity,color:le},{areaStyle:Re,stack:pt,step:$e,...vt}=D,Ve=ka(D.stack);Ve!==""&&D.areaStyle==null&&sy(J);const wt=D.connectNulls??!1,Xe=hc(D.step,J);Xe!=null&&gc(J,Je);const ft=Ni(ut,"line",D.data,()=>na(D.data)),xt=wi(ut,"line",D.data,Je,At,wt,ft),bt=xt?ut:null,{bounds:Ee,mode:We}=q(bt,D.data,xt),qe=bt?bt.data:Je==="none"||Ba(D.data)?D.data:Ci(D.data,Je,At);return{...vt,visible:zt,rawData:D.data,data:qe,color:le,lineStyle:Ie,...D.areaStyle?{areaStyle:{opacity:D.areaStyle.opacity??Ws.opacity,color:In(D.areaStyle.color)??le}}:{},sampling:Je,samplingThreshold:At,rawBounds:Ee,rawBoundsMode:We,connectNulls:wt,yAxis:ct,contentHash:ft,...Ve!==""?{stack:Ve}:{stack:void 0},...Xe!=null?{step:Xe}:{step:void 0}}}case"bar":{const le=Ni(ut,"bar",D.data,()=>na(D.data)),Ie=wi(ut,"bar",D.data,Je,At,void 0,le),Re=Ie?ut:null,{bounds:pt,mode:$e}=q(Re,D.data,Ie);return{...D,visible:zt,rawData:D.data,data:Re?Re.data:Ci(D.data,Je,At),color:gt,sampling:Je,samplingThreshold:At,rawBounds:pt,rawBoundsMode:$e,yAxis:ct,contentHash:le}}case"scatter":{const le=Ni(ut,"scatter",D.data,()=>na(D.data)),Ie=wi(ut,"scatter",D.data,Je,At,void 0,le),Re=ut?.type==="scatter"?ut:null,pt=Ie?ut:null,$e=He(D.data),vt=Re?.indexSortedProven===!0&&Re.indexSortedPointCount===$e;let Ve,wt=!1,Xe=vt&&Re?.indexSortedFingerprint!==void 0?Re.indexSortedFingerprint:void 0;if(pt)Ve=pt.data,wt=vt;else if(Je==="lttb"&&Re&&Re.sampling==="lttb"&&Re.samplingThreshold===At)w0(Re.rawData,D.data,{prevIndexSortedProven:vt,prevIndexSortedFingerprint:Re.indexSortedFingerprint})==="indexSorted"?(wt=!0,Xe=cr(D.data),g?Ve=Ci(D.data,Je,At):Ve=C0(Re.data,D.data)??Ci(D.data,Je,At)):Ve=Ci(D.data,Je,At);else if(vt&&Kl(D.data)){const Ft=cr(D.data),Ct=Re?.indexSortedFingerprint??(Re?.rawData!=null?cr(Re.rawData):Ft);Ft===Ct&&(wt=!0,Xe=Ft),Ve=Ci(D.data,Je,At)}else Ve=Ci(D.data,Je,At),Kl(D.data)&&ql(D.data)&&(wt=!0,Xe=cr(D.data));const{bounds:ft,mode:xt,indexSortedHit:bt}=q(pt,D.data,Ie,{trustIndexSorted:wt}),Ee=!!(wt||bt);Ee&&Xe===void 0&&(Xe=cr(D.data));const We=j0(D.mode)??Xa.mode,qe=K0(D.binSize)??Xa.binSize,Mt=Z0(D.densityColormap)??Xa.densityColormap,Et=q0(D.densityNormalization)??Xa.densityNormalization;return{...D,visible:zt,rawData:D.data,data:Ve,color:gt,mode:We,binSize:qe,densityColormap:Mt,densityNormalization:Et,sampling:Je,samplingThreshold:At,rawBounds:ft,rawBoundsMode:xt,yAxis:ct,contentHash:le,...Ee?{indexSortedProven:!0,indexSortedPointCount:$e,...Xe!==void 0?{indexSortedFingerprint:Xe}:{}}:{}}}case"pie":{const{sampling:le,samplingThreshold:Ie,...Re}=D,pt=(D.data??[]).map(($e,vt)=>{const Ve=In($e?.color),wt=F.colorPalette[(J+vt)%F.colorPalette.length],Xe=$e?.visible!==!1;return{...$e,color:Ve??wt,visible:Xe}});return{...Re,visible:zt,color:gt,data:pt}}case"heatmap":return py(D,{visible:zt,yAxis:ct,seriesIndex:J,color:gt});case"band":{const le=In((ve=D.areaStyle)==null?void 0:ve.color)??rt??Nt,Ie={opacity:((Ce=D.areaStyle)==null?void 0:Ce.opacity)??Ws.opacity,color:le};let Re;if(D.lineStyle!=null){const bt=In(D.lineStyle.color)??rt??Nt;Re={width:D.lineStyle.width??1,opacity:D.lineStyle.opacity??Ya.opacity,color:bt}}let pt;if(D.lineStyleY1!=null){const bt=In(D.lineStyleY1.color)??rt??Nt;pt={width:D.lineStyleY1.width??1,opacity:D.lineStyleY1.opacity??Ya.opacity,color:bt}}let $e=Je==="ohlc"?"lttb":Je;Je==="ohlc"&&console.warn(`ChartGPU band series[${J}]: sampling 'ohlc' is not supported; using 'lttb'.`);const vt=D.connectNulls??!1,Ve=Ni(ut,"band",D.data,()=>u0(D.data)),wt=wi(ut,"band",D.data,$e,At,vt,Ve)?ut:null;let Xe,ft;wt!=null&&wt.rawBounds&&wt.rawBoundsMode==="data"?(Xe=wt.rawBounds,ft="data"):(Xe=jn(D.data)??void 0,ft=Xe?"data":"synthetic"),xn(D.data);const xt=wt?wt.data:$e==="none"||Zf(D.data)?D.data:Jf(D.data,$e,At);return{type:"band",name:D.name,visible:zt,rawData:D.data,data:xt,color:le,areaStyle:Ie,...Re?{lineStyle:Re}:{},...pt?{lineStyleY1:pt}:{},sampling:$e,samplingThreshold:At,rawBounds:Xe,rawBoundsMode:ft,connectNulls:vt,yAxis:ct,contentHash:Ve}}case"candlestick":{uy();const le=fc(D.sampling)??oi.sampling,Ie=js(D.samplingThreshold)??oi.samplingThreshold,Re={upColor:In((ze=D.itemStyle)==null?void 0:ze.upColor)??oi.itemStyle.upColor,downColor:In((Se=D.itemStyle)==null?void 0:Se.downColor)??oi.itemStyle.downColor,upBorderColor:In((we=D.itemStyle)==null?void 0:we.upBorderColor)??oi.itemStyle.upBorderColor,downBorderColor:In((de=D.itemStyle)==null?void 0:de.downBorderColor)??oi.itemStyle.downBorderColor,borderWidth:typeof((Ae=D.itemStyle)==null?void 0:Ae.borderWidth)=="number"&&Number.isFinite(D.itemStyle.borderWidth)?D.itemStyle.borderWidth:oi.itemStyle.borderWidth},pt=Ni(ut,"candlestick",D.data,()=>cc(D.data)),$e=wi(ut,"candlestick",D.data,le,Ie,void 0,pt)?ut:null,vt=$e?.rawBounds??mc(D.data),Ve=$e?$e.data:le==="ohlc"&&D.data.length>Ie?Hl(D.data,Ie):D.data,wt=tc(D.priceLabel,{candlePrimary:P});return{...D,visible:zt,rawData:D.data,data:Ve,color:gt,style:D.style??oi.style,itemStyle:Re,barWidth:D.barWidth??oi.barWidth,barMinWidth:D.barMinWidth??oi.barMinWidth,barMaxWidth:D.barMaxWidth??oi.barMaxWidth,sampling:le,samplingThreshold:Ie,priceLabel:wt,rawBounds:vt,yAxis:ct,contentHash:pt}}case"ohlc":{const le=D,Ie=fc(le.sampling)??Qn.sampling,Re=js(le.samplingThreshold)??Qn.samplingThreshold,pt={upColor:In((Ge=le.itemStyle)==null?void 0:Ge.upColor)??Qn.itemStyle.upColor,downColor:In((me=le.itemStyle)==null?void 0:me.downColor)??Qn.itemStyle.downColor,upBorderColor:In((Ne=le.itemStyle)==null?void 0:Ne.upBorderColor)??Qn.itemStyle.upBorderColor,downBorderColor:In((ae=le.itemStyle)==null?void 0:ae.downBorderColor)??Qn.itemStyle.downBorderColor,borderWidth:typeof((ie=le.itemStyle)==null?void 0:ie.borderWidth)=="number"&&Number.isFinite(le.itemStyle.borderWidth)?le.itemStyle.borderWidth:Qn.itemStyle.borderWidth},$e=Ni(ut,"ohlc",le.data,()=>cc(le.data)),vt=wi(ut,"ohlc",le.data,Ie,Re,void 0,$e)?ut:null,Ve=vt?.rawBounds??mc(le.data),wt=vt?vt.data:Ie==="ohlc"&&le.data.length>Re?Hl(le.data,Re):le.data,Xe=tc(le.priceLabel,{candlePrimary:P}),ft=typeof le.stemWidth=="number"&&Number.isFinite(le.stemWidth)&&le.stemWidth>0?le.stemWidth:Qn.stemWidth,xt=le.tickLength??Qn.tickLength;return{type:"ohlc",name:le.name,visible:zt,rawData:le.data,data:wt,color:gt,itemStyle:pt,barWidth:le.barWidth??Qn.barWidth,barMinWidth:le.barMinWidth??Qn.barMinWidth,barMaxWidth:le.barMaxWidth??Qn.barMaxWidth,stemWidth:ft,tickLength:xt,sampling:Ie,samplingThreshold:Re,priceLabel:Xe,rawBounds:Ve,yAxis:ct,contentHash:$e}}case"errorBar":{const le=D,Ie=le.sampling;Ie!=null&&Ie!=="none"&&console.warn(`ChartGPU errorBar series[${J}]: sampling '${String(Ie)}' is not supported; using 'none'.`);const Re=In((Fe=le.itemStyle)==null?void 0:Fe.color)??rt??Nt,pt=typeof((Ue=le.itemStyle)==null?void 0:Ue.borderWidth)=="number"&&Number.isFinite(le.itemStyle.borderWidth)?le.itemStyle.borderWidth:Nr.itemStyle.borderWidth,$e=typeof((Oe=le.itemStyle)==null?void 0:Oe.opacity)=="number"&&Number.isFinite(le.itemStyle.opacity)?Math.min(1,Math.max(0,le.itemStyle.opacity)):Nr.itemStyle.opacity,vt=le.errorMode==="high"||le.errorMode==="low"||le.errorMode==="both"?le.errorMode:Nr.errorMode,Ve=le.direction==="horizontal"||le.direction==="vertical"?le.direction:Nr.direction,wt=Ni(ut,"errorBar",le.data,()=>c0(le.data)),Xe=wi(ut,"errorBar",le.data,"none",void 0,void 0,wt)?ut:null;_n(le.data);const ft=Xe?Xe.data:Hr(le.data);let xt,bt;Xe!=null&&Xe.rawBounds&&Xe.rawBoundsMode==="data"&&Xe.direction===Ve?(xt=Xe.rawBounds,bt="data"):(xt=gi(ft,Ve)??void 0,bt=xt?"data":"synthetic");const Ee=le.capWidth??Nr.capWidth,We=le.drawWhiskers!==!1,qe=le.drawConnector!==!1,Mt=le.showCenter===!0,Et=typeof le.symbolSize=="number"&&Number.isFinite(le.symbolSize)&&le.symbolSize>0?le.symbolSize:Nr.symbolSize;return{type:"errorBar",name:le.name,visible:zt,color:Re,itemStyle:{color:Re,borderWidth:pt,opacity:$e},capWidth:Ee,errorMode:vt,direction:Ve,drawWhiskers:We,drawConnector:qe,showCenter:Mt,symbolSize:Et,sampling:"none",rawData:le.data,data:ft,rawBounds:xt,rawBoundsMode:bt,yAxis:ct,contentHash:wt}}case"impulse":{const le=D,Ie=In((lt=le.lineStyle)==null?void 0:lt.color)??rt??Nt,Re=(Me=le.lineStyle)==null?void 0:Me.width,pt=typeof Re=="number"&&Number.isFinite(Re)&&Re>0?Re:$a.lineStyle.width,$e=pt>0?pt:1,vt=typeof((je=le.lineStyle)==null?void 0:je.opacity)=="number"&&Number.isFinite(le.lineStyle.opacity)?Math.min(1,Math.max(0,le.lineStyle.opacity)):$a.lineStyle.opacity;let Ve=$a.baseline;le.baseline!==void 0&&(Number.isFinite(le.baseline)?Ve=le.baseline:(console.warn(`ChartGPU impulse series[${J}]: non-finite baseline; using 0.`),Ve=0));const wt=le.showMarker!==!1,Xe=typeof le.symbolSize=="number"&&Number.isFinite(le.symbolSize)&&le.symbolSize>0?le.symbolSize:$a.symbolSize,ft=le.sampling;ft!=null&&ft!=="none"&&console.warn(`ChartGPU impulse series[${J}]: sampling '${String(ft)}' is not supported; using 'none'.`);const xt=Ni(ut,"impulse",le.data,()=>na(le.data)),bt=wi(ut,"impulse",le.data,"none",void 0,void 0,xt)?ut:null;let Ee,We;return bt!=null&&bt.rawBounds&&bt.rawBoundsMode==="data"&&bt.baseline===Ve?(Ee=bt.rawBounds,We="data"):(Ee=Vr(le.data,Ve)??void 0,We=Ee?"data":"synthetic"),{type:"impulse",name:le.name,visible:zt,color:Ie,baseline:Ve,lineStyle:{width:$e,opacity:vt,color:Ie},showMarker:wt,symbolSize:Xe,sampling:"none",rawData:le.data,data:bt?bt.data:le.data,rawBounds:Ee,rawBoundsMode:We,yAxis:ct,contentHash:xt}}default:return ry(D)}}).filter(D=>D!=null);return!K&&te.some(D=>$r(D))&&ly(te),{coordinateSystem:m,camera:p,interaction3d:y,axes3d:b,grid:_,gridLines:B,xAxis:R,yAxes:I,autoScroll:M,dataZoom:Y0(e.dataZoom),annotations:$0(e.annotations),animation:N,theme:F,palette:F.colorPalette,series:te,legend:e.legend,antialias:e.antialias!==!1,devicePixelRatio:e.devicePixelRatio,performance:x}}const yy=32,gy=8,xy=yy+gy,by=e=>{var t;return((t=e.dataZoom)==null?void 0:t.some(n=>n?.type==="slider"))??!1};function Mc(e={},t){const n={...hy(e,t),tooltip:e.tooltip};return by(e)?{...n,grid:{...n.grid,bottom:n.grid.bottom+xy}}:n}function vy(e,t){return e==null||t==null?!1:t!==e}const Bi=e=>{const t=Number(e);return Number.isFinite(t)?t:Number.NaN};let Sc=!1;const Mu=(e,t,n)=>{Sc||t<n&&(Sc=!0,console.warn(`ChartGPU.updateHeatmap(${e}): z.length (${t}) < required (${n}); missing cells filled with NaN.`))},Ma=(e,t)=>t<0||t>=e.length?Number.NaN:Bi(e[t]);function Fc(e,t){let n=1/0,i=-1/0;const r=Math.min(e.length,t);for(let a=0;a<r;a++){const o=Number(e[a]);Number.isFinite(o)&&(o<n&&(n=o),o>i&&(i=o))}return Number.isFinite(n)?i>n?{zMin:n,zMax:i}:{zMin:n,zMax:n+1}:{zMin:0,zMax:1}}function wy(e,t){const n=cs(e);if(!n)return{data:e,dimsChanged:!1,scrolled:!1,recomputeDomain:!0,ringAdvanceCols:0};const i=n.columns*n.rows,r=new Float32Array(i),a=t.z;Mu("replaceZ",a.length,i);for(let l=0;l<i;l++)r[l]=l<a.length?Bi(a[l]):Number.NaN;const o=typeof t.zMin=="number"&&Number.isFinite(t.zMin)?t.zMin:void 0,s=typeof t.zMax=="number"&&Number.isFinite(t.zMax)?t.zMax:void 0;return{data:{xStart:n.xStart,xStep:n.xStep,yStart:n.yStart,yStep:n.yStep,columns:n.columns,rows:n.rows,z:r},dimsChanged:!1,scrolled:!1,zMin:o,zMax:s,recomputeDomain:o==null||s==null,ringAdvanceCols:0}}function Ny(e,t){const n=cs(e);if(!n)return{data:e,dimsChanged:!1,scrolled:!1,recomputeDomain:!0,ringAdvanceCols:0};const i=Math.max(0,Math.floor(t.columns));if(i===0)return{data:{xStart:n.xStart,xStep:n.xStep,yStart:n.yStart,yStep:n.yStep,columns:n.columns,rows:n.rows,z:e.z},dimsChanged:!1,scrolled:!1,recomputeDomain:!1,ringAdvanceCols:0};const r=n.rows,a=n.columns,o=t.scrollX!==!1,s=t.z,l=e.z;if(Mu("appendColumns",s.length,i*r),o){const u=Math.max(0,a-i),d=a-u,m=new Float32Array(a*r);if(i===1&&u===a-1&&a>=2)for(let p=0;p<r;p++){const y=p*a;if(l instanceof Float32Array)m.set(l.subarray(y+1,y+a),y);else for(let b=0;b<u;b++)m[y+b]=Ma(l,y+b+1);m[y+u]=Bi(s[p])}else if(i>=a)for(let p=0;p<a;p++){const y=i-a+p;for(let b=0;b<r;b++)m[b*a+p]=Bi(s[y*r+b])}else{for(let y=0;y<u;y++){const b=y+(a-u);for(let w=0;w<r;w++)m[w*a+y]=Ma(l,w*a+b)}const p=u;for(let y=0;y<i;y++){const b=p+y;if(b>=a)break;for(let w=0;w<r;w++)m[w*a+b]=Bi(s[y*r+w])}}return{data:{xStart:n.xStart+d*n.xStep,xStep:n.xStep,yStart:n.yStart,yStep:n.yStep,columns:a,rows:r,z:m},dimsChanged:!1,scrolled:d>0||i>0,recomputeDomain:i!==1,ringAdvanceCols:i===1&&a>=1?1:0}}const c=a+i,f=new Float32Array(c*r);for(let u=0;u<r;u++)for(let d=0;d<a;d++)f[u*c+d]=Ma(l,u*a+d);for(let u=0;u<i;u++){const d=a+u;for(let m=0;m<r;m++)f[m*c+d]=Bi(s[u*r+m])}return{data:{xStart:n.xStart,xStep:n.xStep,yStart:n.yStart,yStep:n.yStep,columns:c,rows:r,z:f},dimsChanged:!0,scrolled:!1,recomputeDomain:!0,ringAdvanceCols:0}}function My(e,t){const n=cs(e);if(!n)return{data:e,dimsChanged:!1,scrolled:!1,recomputeDomain:!0,ringAdvanceCols:0};const i=Math.max(0,Math.floor(t.rows));if(i===0)return{data:{xStart:n.xStart,xStep:n.xStep,yStart:n.yStart,yStep:n.yStep,columns:n.columns,rows:n.rows,z:e.z},dimsChanged:!1,scrolled:!1,recomputeDomain:!1,ringAdvanceCols:0};const r=n.columns,a=n.rows,o=t.scrollY!==!1,s=t.z,l=e.z;if(Mu("appendRows",s.length,i*r),o){const u=Math.max(0,a-i),d=new Float32Array(r*a);for(let p=0;p<u;p++){const y=p+(a-u);for(let b=0;b<r;b++)d[p*r+b]=Ma(l,y*r+b)}if(i>=a)for(let p=0;p<a;p++){const y=i-a+p;for(let b=0;b<r;b++)d[p*r+b]=Bi(s[y*r+b])}else for(let p=0;p<i;p++){const y=u+p;for(let b=0;b<r;b++)d[y*r+b]=Bi(s[p*r+b])}const m=a-u;return{data:{xStart:n.xStart,xStep:n.xStep,yStart:n.yStart+m*n.yStep,yStep:n.yStep,columns:r,rows:a,z:d},dimsChanged:!1,scrolled:m>0||i>0,recomputeDomain:!0,ringAdvanceCols:0}}const c=a+i,f=new Float32Array(r*c);for(let u=0;u<a;u++)for(let d=0;d<r;d++)f[u*r+d]=Ma(l,u*r+d);for(let u=0;u<i;u++){const d=a+u;for(let m=0;m<r;m++)f[d*r+m]=Bi(s[u*r+m])}return{data:{xStart:n.xStart,xStep:n.xStep,yStart:n.yStart,yStep:n.yStep,columns:r,rows:c,z:f},dimsChanged:!0,scrolled:!1,recomputeDomain:!0,ringAdvanceCols:0}}function Sy(e,t){return t.mode==="replaceZ"?wy(e,t):t.mode==="appendColumns"?Ny(e,t):My(e,t)}function Fy(e){const{zDomainExplicit:t,seriesZMin:n,seriesZMax:i,prevOverride:r,result:a,update:o}=e;if(a.zMin!=null&&a.zMax!=null&&!a.recomputeDomain)return{zMin:a.zMin,zMax:a.zMax};if(t)return null;if(o.mode==="appendColumns"&&o.scrollX!==!1&&Math.floor(o.columns)===1&&!a.recomputeDomain){const s=r??{zMin:n,zMax:i},l=o.z;let c=s.zMin,f=s.zMax;const u=Math.min(l.length,a.data.rows);for(let d=0;d<u;d++){const m=Number(l[d]);Number.isFinite(m)&&(m<c&&(c=m),m>f&&(f=m))}if(!Number.isFinite(c)){const d=Fc(a.data.z,a.data.columns*a.data.rows);c=d.zMin,f=d.zMax}return{zMin:c,zMax:f>c?f:c+1}}if(a.recomputeDomain){const s=Fc(a.data.z,a.data.columns*a.data.rows),l=a.zMin??s.zMin,c=a.zMax??s.zMax;return{zMin:l,zMax:c>l?c:l+1}}return r}const dr=new WeakMap,Mo=new WeakMap,Lo=new WeakMap,Vo=new WeakMap;function Zl(e){const t=Vo.get(e);if(!t||t.length===0)return;Vo.delete(e);const n=new Set(t);for(const i of n)try{i.destroy()}catch{}}function Cy(e,t){let n=dr.get(e);if(n||(n=[],dr.set(e,n)),n.push(t),Mo.get(e))return;Mo.set(e,!0);const i=Lo.get(e)??0;queueMicrotask(()=>{if((Lo.get(e)??0)!==i)return;Mo.set(e,!1);const r=dr.get(e);if(!r||r.length===0){Zl(e);return}dr.set(e,[]),e.queue.submit(r),Zl(e)})}function hm(e){Lo.set(e,(Lo.get(e)??0)+1),Mo.set(e,!1);const t=dr.get(e);t&&t.length>0&&(dr.set(e,[]),e.queue.submit(t)),Zl(e)}function Ay(e,t){const n=dr.get(e);if(!n||n.length===0){try{t.destroy()}catch{}return}let i=Vo.get(e);i||(i=[],Vo.set(e,i)),i.push(t)}const Iy=`
struct Params {
  count : u32,
  _p0 : u32,
  _p1 : u32,
  _p2 : u32,
};
@group(0) @binding(0) var<storage, read_write> points : array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> yIn : array<f32>;
@group(0) @binding(2) var<uniform> params : Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let p = points[i];
  points[i] = vec2<f32>(p.x, yIn[i]);
}
`,Yi=4,Zs=()=>GPUBufferUsage.VERTEX|GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC;function Li(e){return e+3&-4}function So(e){if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))}function Cc(e,t){const n=Math.max(Yi,Li(t)),i=Math.max(Yi,So(n));return Math.max(e,i)}function Qs(e,t,n,i){const r=Math.max(Yi,Li(t)),a=Math.min(n,i);if(r>a)return r;const o=Math.max(Yi,Li(e));return Math.min(a,Math.max(r,o))}function Py(e,t){let n=e>>>0;for(let i=0;i<t.length;i++)n^=t[i],n=Math.imul(n,16777619)>>>0;return n>>>0}function Ac(e){const t=new Uint32Array(e.buffer,e.byteOffset,e.byteLength/4);return Py(2166136261,t)}function ia(e,t,n=0){let i=e+2654435769>>>0;return i=Math.imul(i^t>>>0,16777619)>>>0,n>0&&(i=i+2246822507>>>0),i===e>>>0&&(i=i+1>>>0),i}function Ic(e,t,n,i,r){if(r<=0)return;if(i<=0||n===0){e!==t&&e.set(t.subarray(0,r*2));return}const a=e===t,o=a?new Float32Array(r*2):e;for(let s=0;s<r;s++){const l=(n+s)%i;o[s*2]=t[l*2],o[s*2+1]=t[l*2+1]}a&&e.set(o)}function Js(e,t,n,i){if(i<=0)return;const r=n.subarray(0,i*2);r.byteLength!==0&&e.queue.writeBuffer(t,0,r.buffer,r.byteOffset,r.byteLength)}function By(e,t,n,i,r,a){if(a<=0)return;const o=8,s=e.createCommandEncoder({label:"DataStore/growCopy"});if(r<=0||i===0){const l=a*o;s.copyBufferToBuffer(t,0,n,0,l)}else{const l=Math.min(a,r-i);l>0&&s.copyBufferToBuffer(t,i*o,n,0,l*o);const c=a-l;c>0&&s.copyBufferToBuffer(t,0,n,l*o,c*o)}e.queue.submit([s.finish()])}function ky(e){const t=new Map;let n=!1,i=new Float32Array(0);const r=F=>{Ay(e,F)},a=F=>{const P=Math.max(0,F|0)*2;if(i.length>=P)return i;const B=Math.max(P,i.length>0?i.length*2:64);let R=64;for(;R<B;)R*=2;return i=new Float32Array(R),i},o=(F,P,B,R,C,I,O,T,A)=>{if(O<=0)return;const G=a(O);if(ta(G,0,C,I,O,T),A!=null){const U=O*2;F.set(G.subarray(0,U),A*2);const E=A*2*4,k=U*4;k>0&&e.queue.writeBuffer(P,E,G.buffer,G.byteOffset,k);return}const L=Math.min(O,R-B),_=L*2;L>0&&(F.set(G.subarray(0,_),B*2),e.queue.writeBuffer(P,B*2*4,G.buffer,G.byteOffset,_*4));const $=O-L;if($>0){const U=$*2;F.set(G.subarray(_,_+U),0),e.queue.writeBuffer(P,0,G.buffer,G.byteOffset+_*4,U*4)}};let s=null,l=null,c=null,f=0,u=new Float32Array(0),d=null;const m=new Uint32Array(4);let p=null,y=null,b=null;const w=()=>{if(s)return;const F=e.createShaderModule({label:"DataStore/yRewrite.wgsl",code:Iy});l=e.createBindGroupLayout({label:"DataStore/yRewriteBGL",entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}]});const P=e.createPipelineLayout({label:"DataStore/yRewritePL",bindGroupLayouts:[l]});s=e.createComputePipeline({label:"DataStore/yRewritePipeline",layout:P,compute:{module:F,entryPoint:"main"}}),d=e.createBuffer({label:"DataStore/yRewriteParams",size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})},M=F=>{const P=Math.max(4,Li(F*4));if(!c||f<P){if(c)try{c.destroy()}catch{}const B=Math.max(P,So(P));c=e.createBuffer({label:"DataStore/yChannelUpload",size:B,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),f=B,u=new Float32Array(B/4)}else u.length<F&&(u=new Float32Array(f/4))},h=(F,P,B)=>{if(B<=0)return;w(),M(B);for(let O=0;O<B;O++)u[O]=P[O*2+1];const R=B*4;e.queue.writeBuffer(c,0,u.buffer,u.byteOffset,R),m[0]=B>>>0,m[1]=0,m[2]=0,m[3]=0,e.queue.writeBuffer(d,0,m.buffer,m.byteOffset,16),(p==null||y!==F||b!==c)&&(p=e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:F}},{binding:1,resource:{buffer:c}},{binding:2,resource:{buffer:d}}]}),y=F,b=c);const C=e.createCommandEncoder({label:"DataStore/yRewrite"}),I=C.beginComputePass({label:"DataStore/yRewritePass"});I.setPipeline(s),I.setBindGroup(0,p),I.dispatchWorkgroups(Math.ceil(B/64)),I.end(),e.queue.submit([C.finish()])},x=()=>{if(n)throw new Error("DataStore is disposed.")},g=F=>{x();const P=t.get(F);if(!P)throw new Error(`Series ${F} has no data. Call setSeries(${F}, data) first.`);return P},S=1e6,N=(F,P,B,R,C)=>{if(P>=S){const I=C!=null?C>>>0:2166136261;return ia(I,B,R)}return Ac(F)},v=(F,P,B)=>{const R=He(P);if(R===0)return;const C=vi(B?.maxPoints);if(C==null)throw new Error(`Series ${F} has no data. Call setSeries(${F}, data) first.`);const I=xi(0,R,C),O=I.nextCount,T=I.newSrcOffset,A=I.keepNewCount,G=I.ringCapacity,L=Math.max(O,G),_=Li(L*2*4),$=Math.max(Yi,_),U=e.limits.maxBufferSize,E=e.limits.maxStorageBufferBindingSize,k=Math.min(U,E);if($>k)throw new Error(`DataStore.appendSeries(${F}): required buffer size ${$} exceeds min(maxBufferSize=${U}, maxStorageBufferBindingSize=${E}).`);const V=Qs($,$,U,E),Y=e.createBuffer({size:V,usage:Zs()}),q=new Float32Array(V/4),X=0;A>0&&ta(q,0,P,T,A,X),Js(e,Y,q,O);const K=O>0?q.subarray(0,O*2):new Float32Array(0),te=N(K,O,A,I.dropPrevCount,null);t.set(F,{buffer:Y,capacityBytes:V,pointCount:O,hash32:te,xOffset:X,stagingBuffer:q,ringStart:0,ringCapacityPoints:G>0?G:0})};return{setSeries:(F,P,B)=>{x();const R=B?.xOffset??0,C=He(P),I=Li(C*2*4),O=Math.max(Yi,I),T=t.get(F);let A=T?.buffer??null,G=T?.capacityBytes??0;if(!A||O>G){const Y=e.limits.maxBufferSize,q=e.limits.maxStorageBufferBindingSize,X=Math.min(Y,q);if(O>X)throw new Error(`DataStore.setSeries(${F}): required buffer size ${O} exceeds min(maxBufferSize=${Y}, maxStorageBufferBindingSize=${q}). Series buffers are storage-bound for line/decimation.`);A&&r(A);let K=Cc(G,O);if(C>=1e4){const te=So(O*2);K=Math.max(K,te)}G=Qs(K,O,Y,q),A=e.createBuffer({size:G,usage:Zs()})}else G=T.capacityBytes;const L=G/4;let _=T?.stagingBuffer;(!_||_.length<L)&&(_=new Float32Array(L));const $=T!=null&&T.pointCount===C&&T.xOffset===R&&T.ringStart===0&&T.ringCapacityPoints===0&&T.buffer===A&&N0(P,T.stagingBuffer,T.pointCount,T.xOffset);let U=!1;if($){if(U=S0(_,P,C),!U)return}else C>0&&ta(_,0,P,0,C,R);const E=C>0?_.subarray(0,C*2):new Float32Array(0),k=U||B?.skipContentHash===!0;let V;k&&T?V=T.hash32+2654435769>>>0:!T&&C>=S?V=ia(2166136261,C,0):V=Ac(E),!(!k&&T&&T.pointCount===C&&T.hash32===V&&T.ringStart===0&&T.buffer===A)&&(U&&C>0?h(A,_,C):E.byteLength>0&&e.queue.writeBuffer(A,0,E.buffer,E.byteOffset,E.byteLength),t.set(F,{buffer:A,capacityBytes:G,pointCount:C,hash32:V,xOffset:R,stagingBuffer:_,ringStart:0,ringCapacityPoints:0}))},appendSeries:(F,P,B)=>{x();const R=He(P);if(R===0)return;if(!t.has(F)){if(vi(B?.maxPoints)!=null){v(F,P,B);return}throw new Error(`Series ${F} has no data. Call setSeries(${F}, data) first.`)}const C=g(F),I=C.pointCount;let O=vi(B?.maxPoints),T=xi(I,R,O),A=T.nextCount,G=T.dropPrevCount,L=T.newSrcOffset,_=T.keepNewCount,$=T.isStrictReplace,U=T.ringCapacity,E=T.isRing,k=E&&U>0?Math.max(A,U):A,V=Li(k*2*4),Y=Math.max(Yi,V),q=C.buffer,X=C.capacityBytes,K=C.stagingBuffer,te=C.ringStart;const D=e.limits.maxBufferSize,J=e.limits.maxStorageBufferBindingSize,se=C.ringCapacityPoints,re=C.ringStart,H=se>0,xe=Math.min(D,J);Y>xe&&O==null&&(O=Math.max(1,Math.floor(xe/8)),T=xi(I,R,O),A=T.nextCount,G=T.dropPrevCount,L=T.newSrcOffset,_=T.keepNewCount,$=T.isStrictReplace,U=T.ringCapacity,E=T.isRing,k=E&&U>0?Math.max(A,U):A,V=Li(k*2*4),Y=Math.max(Yi,V));const ge=Y>X,ve=E&&!H&&U>0&&I<=U,Ce=E&&H&&se===U&&U>0&&I<=se,ze=(ve||Ce)&&!ge&&!$,Se=!E&&!H&&!ge&&!$&&G===0;if(ge){if(Y>xe)throw new Error(`DataStore.appendSeries(${F}): required buffer size ${Y} exceeds min(maxBufferSize=${D}, maxStorageBufferBindingSize=${J}).`);const Ae=C.buffer,Ge=C.stagingBuffer,me=C.ringStart,Ne=C.ringCapacityPoints,ae=C.pointCount;let ie=Cc(X,Y);if(!E&&A>=1e5){const Ue=So(Y*2),Oe=Math.min(Ue,2e6*2*4);ie=Math.max(ie,Math.max(Y,Oe))}X=Qs(ie,Y,D,J),q=e.createBuffer({size:X,usage:Zs()}),K=new Float32Array(X/4),Ic(K,Ge,me,Ne,ae);const Fe=!E&&!$&&G===0&&_===R;if(Fe&&ae>0&&By(e,Ae,q,me,Ne,ae),r(Ae),te=0,Fe){o(K,q,0,0,P,0,R,C.xOffset,ae),t.set(F,{buffer:q,capacityBytes:X,pointCount:A,hash32:ia(C.hash32,R,0),xOffset:C.xOffset,stagingBuffer:K,ringStart:0,ringCapacityPoints:0});return}}if($){ta(K,0,P,L,_,C.xOffset);const Ae=K.subarray(0,A*2);Js(e,q,K,A),t.set(F,{buffer:q,capacityBytes:X,pointCount:A,hash32:N(Ae,A,_,G,C.hash32),xOffset:C.xOffset,stagingBuffer:K,ringStart:0,ringCapacityPoints:E?U:0});return}if(ze){const Ae=U;H?te>=Ae&&(te=te%Ae):te=0;const Ge=I>=Ae?te:(te+I)%Ae;o(K,q,Ge,Ae,P,L,_,C.xOffset,null);const me=G>0?(te+G)%Ae:te;t.set(F,{buffer:q,capacityBytes:X,pointCount:A,hash32:ia(C.hash32,_,G),xOffset:C.xOffset,stagingBuffer:K,ringStart:me,ringCapacityPoints:Ae});return}if(Se){o(K,q,0,0,P,0,R,C.xOffset,I),t.set(F,{buffer:q,capacityBytes:X,pointCount:A,hash32:ia(C.hash32,R,0),xOffset:C.xOffset,stagingBuffer:K,ringStart:0,ringCapacityPoints:0});return}ge||se>0&&re!==0&&Ic(K,K,re,se,I),G>0&&G<I&&K.copyWithin(0,G*2,I*2);const we=G>=I?0:I-G;_>0&&ta(K,we*2,P,L,_,C.xOffset),Js(e,q,K,A);const de=K.subarray(0,A*2);t.set(F,{buffer:q,capacityBytes:X,pointCount:A,hash32:N(de,A,_,G,C.hash32),xOffset:C.xOffset,stagingBuffer:K,ringStart:0,ringCapacityPoints:E&&U>0?U:0})},removeSeries:F=>{x();const P=t.get(F);if(P){try{P.buffer.destroy()}catch{}t.delete(F)}},getSeriesBuffer:F=>g(F).buffer,getSeriesPointCount:F=>g(F).pointCount,getSeriesRingLayout:F=>{const P=g(F);return P.ringCapacityPoints>0?{start:P.ringStart,capacity:P.ringCapacityPoints}:{start:0,capacity:0}},isSeriesRingMode:F=>g(F).ringCapacityPoints>0,getSeriesEffectiveMaxPoints:F=>{const P=g(F).ringCapacityPoints;return P>0?P:null},getSeriesContentHash:F=>g(F).hash32,getSeriesStagingBuffer:F=>g(F).stagingBuffer,getSeriesXOffset:F=>g(F).xOffset,dispose:()=>{if(!n){n=!0;try{hm(e)}catch{}for(const F of t.values())try{F.buffer.destroy()}catch{}if(t.clear(),c){try{c.destroy()}catch{}c=null}if(d){try{d.destroy()}catch{}d=null}s=null,l=null,p=null,y=null,b=null,f=0,u=new Float32Array(0)}}}}const ym=new Set(["lttb","min","max"]);function Ry(e){switch(e){case"lttb":return"lttb";case"min":return"min";case"max":return"max";default:return null}}function Da(e,t){if(e.type!=="line"||t==null||typeof t!="object"||$r(e))return!1;const n=e.step;return!(n!=null&&n!==!1||!ym.has(e.sampling)||Ba(t))}function Ey(e){if(e.seriesType!=="line"&&e.seriesType!=="area"||e.series!=null&&$r(e.series))return!1;if(e.series!=null){const s=e.series.step;if(Wo(s)!=null)return!1}if(e.series!=null&&e.series.connectNulls===!0)return!1;const t=e.kind,n=t==="gpuDecimationRaw",i=e.sampling,r=e.series??{type:e.seriesType==="area"?"area":"line",sampling:i??"lttb"},a=e.rawData??null,o=e.seriesType==="line"&&a!=null&&Da(r,a);return t==="fullRawLine"||n||t==="unknown"&&(o||i==="none")?n||o||i==="none":!1}function Su(e){const{series:t,raw:n,mode:i,sampleTarget:r}=e;if(t.type==="pie"||t.type==="candlestick"||t.type==="ohlc"||t.type==="heatmap"||t.type==="band"||t.type==="errorBar"||t.type==="impulse"||t.type==="pointCloud3d"||t.type==="surface3d"||Da(t,n))return n;if(i==="setOptionsReuse")return t.data??n;const a="sampling"in t?t.sampling:"none",o="samplingThreshold"in t?t.samplingThreshold:5e3;if(a!=="none"&&Ba(n))return n;const s=r!=null&&Number.isFinite(r)?Math.max(2,r|0):o;return Ci(n,a,s)}function gm(e){const{sampling:t,samplingThreshold:n,rawOHLC:i,sampleTarget:r}=e,a=r!=null&&Number.isFinite(r)?Math.max(1,r|0):Math.max(1,n|0);return t==="ohlc"&&i.length>a?Hl(i,a):i}function Ty(e,t,n){const i=Math.max(.001,Math.min(1,t)),r=Number.isFinite(e)?Math.max(1,e|0):1,a=Math.min(2e5,Math.max(2,r*32)),o=Math.round(r/i);return Math.min(a,Math.max(2,o))}function xm(e,t,n){const i=e.sampling??"lttb";if(i==="none"||i==="ohlc"||Zf(t))return t;const r=n!=null&&Number.isFinite(n)?Math.max(2,n|0):Math.max(2,(e.samplingThreshold??5e3)|0);return Jf(t,i,r)}function Dy(e,t,n){if(e.type==="pie"||e.type==="heatmap")return e;if(e.type==="band"){const s=e,l=t??s.rawData??s.data,c=n??s.rawBounds??void 0,f=xm(s,l);return{...e,rawData:l,rawBounds:c,data:f}}if(e.type==="errorBar"){const s=e,l=t??s.rawData??s.data,c=n??s.rawBounds??void 0;return{...e,rawData:l,rawBounds:c,data:l}}if(e.type==="impulse"){const s=e,l=t??s.rawData??s.data,c=n??s.rawBounds??void 0;return{...e,rawData:l,rawBounds:c,data:l}}if(e.type==="candlestick"||e.type==="ohlc"){const s=e,l=t??s.rawData??s.data,c=n??s.rawBounds??void 0,f=gm({sampling:s.sampling,samplingThreshold:s.samplingThreshold??0,rawOHLC:l});return{...e,rawData:l,rawBounds:c,data:f}}const i=e,r=t??i.rawData??i.data,a=n??i.rawBounds??void 0,o=Su({series:e,raw:r,mode:"baseline"});return{...e,rawData:r,rawBounds:a,data:o}}function zy(e,t,n){const i=new Array(e.length);for(let r=0;r<e.length;r++)i[r]=Dy(e[r],t[r],n[r]);return i}function Uy(e,t,n){if(e.type==="pie"||e.type==="heatmap")return e;const i=e;if(e.type==="candlestick"||e.type==="ohlc"){const s=t??i.rawData??i.data;return{...e,rawData:s,rawBounds:n??i.rawBounds??void 0}}if(e.type==="band"){const s=t??i.rawData??i.data;return{...e,rawData:s,rawBounds:n??i.rawBounds??void 0,data:i.data??s}}if(e.type==="errorBar"){const s=t??i.rawData??i.data;return{...e,rawData:s,rawBounds:n??i.rawBounds??void 0,data:s??i.data}}if(e.type==="impulse"){const s=t??i.rawData??i.data;return{...e,rawData:s,rawBounds:n??i.rawBounds??void 0,data:s}}const r=t??i.rawData??i.data,a=n??i.rawBounds??void 0,o=Su({series:e,raw:r,mode:"setOptionsReuse"});return{...e,rawData:r,rawBounds:a,data:o}}function Gy(e,t,n){return e.map((i,r)=>Uy(i,t[r],n[r]))}function Oy(e){const t=e.series,n=t,i=Ty(n.samplingThreshold??0,e.spanFraction);if(t.type==="candlestick"||t.type==="ohlc"){const l=e.rawSlot??n.rawData??n.data,c=e.sliceOHLC(l,e.bufferedMin,e.bufferedMax),f=gm({sampling:n.sampling,samplingThreshold:n.samplingThreshold??0,rawOHLC:c,sampleTarget:i}),u=e.sliceOHLC(f,e.visibleMin,e.visibleMax);return{series:{...t,data:u},cacheEntry:{data:f,cachedRange:{min:e.bufferedMin,max:e.bufferedMax}}}}if(t.type==="band"){const l=e.rawSlot??n.rawData??n.data;if(n.sampling==="none")return{series:{...t,rawData:l,data:l},cacheEntry:null};const c=Oo(l,e.bufferedMin,e.bufferedMax),f=xm(n,c,i),u=Oo(f,e.visibleMin,e.visibleMax);return{series:{...t,data:u},cacheEntry:{data:f,cachedRange:{min:e.bufferedMin,max:e.bufferedMax}}}}if(t.type==="errorBar"){const l=e.rawSlot??n.rawData??n.data;return{series:{...t,rawData:l,data:l},cacheEntry:null}}if(t.type==="impulse"){const l=e.rawSlot??n.rawData??n.data;return{series:{...t,rawData:l,data:l},cacheEntry:null}}const r=e.rawSlot??n.rawData??n.data;if(n.sampling==="none")return{series:{...t,rawData:r,data:r},cacheEntry:null};if(Da(t,r))return{series:{...t,rawData:r,data:r},cacheEntry:null};const a=e.sliceX(r,e.bufferedMin,e.bufferedMax),o=Su({series:t,raw:a,mode:"zoomed",sampleTarget:i}),s=e.sliceX(o,e.visibleMin,e.visibleMax);return{series:{...t,data:s},cacheEntry:{data:o,cachedRange:{min:e.bufferedMin,max:e.bufferedMax}}}}function Wy(e,t,n){if(e.type!=="impulse")return n??void 0;const i=typeof e.baseline=="number"&&Number.isFinite(e.baseline)?e.baseline:0,r=Vr(t,i);if(r)return r;if(!n)return;let a=n.yMin,o=n.yMax;return i<a&&(a=i),i>o&&(o=i),{xMin:n.xMin,xMax:n.xMax,yMin:a,yMax:o}}function Ly(e){return Vy(e)}function Vy(e){var t,n,i;if(e.pendingAppendByIndex.size===0)return!1;e.appendedGpuThisFrame.clear(),typeof e.invalidateStackedMountainCache=="function"&&e.invalidateStackedMountainCache(),typeof e.invalidateStepExpandCache=="function"&&e.invalidateStepExpandCache();const r=((t=e.zoomState)==null?void 0:t.getRange())??null,a=e.currentOptions.autoScroll===!0&&e.zoomState!=null&&e.currentOptions.xAxis.min==null&&e.currentOptions.xAxis.max==null,o=e.computeBaseXDomain(e.currentOptions,e.runtimeRawBoundsByIndex),s=r?e.computeVisibleXDomain(o,r):null;let l=!1;for(const[u,d]of e.pendingAppendByIndex){if(d.length===0)continue;const m=e.currentOptions.series[u];if(!m||m.type==="pie"||m.type==="heatmap")continue;if(l=!0,m.type==="candlestick"||m.type==="ohlc"){let y=e.runtimeRawDataByIndex[u];if(!y){const w=m.rawData??m.data;y=w.length===0?[]:w.slice(),e.runtimeRawDataByIndex[u]=y,e.runtimeRawBoundsByIndex[u]=m.rawBounds??null}let b=!1;for(const w of d){const M=w.points,h=e.normalizeMaxPoints(w.maxPoints),x=y.length,g=e.planMaxPointsWindow(x,M.length,h);if(g.dropPrevCount>0&&(y.splice(0,g.dropPrevCount),b=!0),g.keepNewCount>0){const S=g.newSrcOffset,N=S+g.keepNewCount;for(let v=S;v<N;v++)y.push(M[v])}g.didWindow?b=!0:e.runtimeRawBoundsByIndex[u]=e.extendBoundsWithOHLCDataPoints(e.runtimeRawBoundsByIndex[u],M)}b&&(e.runtimeRawBoundsByIndex[u]=e.extendBoundsWithOHLCDataPoints(null,y))}else if(m.type==="band"){let y=e.runtimeRawDataByIndex[u];if(!y||!("y1"in y)){const w=m.rawData??m.data;y=wa(w),e.runtimeRawDataByIndex[u]=ui(y),e.runtimeRawBoundsByIndex[u]=m.rawBounds??jn(w)??null}else y={x:Array.isArray(y.x)?y.x:Array.from(y.x),y:Array.isArray(y.y)?y.y:Array.from(y.y),y1:Array.isArray(y.y1)?y.y1:Array.from(y.y1)},e.runtimeRawDataByIndex[u]=ui(y);let b=!1;for(const w of d){const M=w.points;if(!wu(M)){console.warn(`RenderCoordinator.appendData(${u}, ...): band series requires Xyy payloads. Skipping batch.`);continue}const h=e.normalizeMaxPoints(w.maxPoints),x=xn(M);if(x===0)continue;const g=y.x.length,S=e.planMaxPointsWindow(g,x,h);S.dropPrevCount>0&&(y.x.splice(0,S.dropPrevCount),y.y.splice(0,S.dropPrevCount),y.y1.splice(0,S.dropPrevCount),b=!0),em(y,M,{newSrcOffset:S.newSrcOffset,keepNewCount:S.keepNewCount}),S.didWindow?b=!0:e.runtimeRawBoundsByIndex[u]=tm(e.runtimeRawBoundsByIndex[u],M)}e.runtimeRawDataByIndex[u]=ui(y),b&&(e.runtimeRawBoundsByIndex[u]=jn(ui(y)))}else if(m.type==="errorBar"){let y=e.runtimeRawDataByIndex[u];const b=m.direction==="horizontal"?"horizontal":"vertical";if(!y||!("high"in y)||!("low"in y)){const M=m.rawData??m.data;y=Dr(M),e.runtimeRawDataByIndex[u]=y,e.runtimeRawBoundsByIndex[u]=m.rawBounds??gi(M,b)??null}else y={x:Array.isArray(y.x)?y.x:Array.from(y.x),y:Array.isArray(y.y)?y.y:Array.from(y.y),high:Array.isArray(y.high)?y.high:Array.from(y.high),low:Array.isArray(y.low)?y.low:Array.from(y.low)},e.runtimeRawDataByIndex[u]=y;let w=!1;for(const M of d){const h=M.points;if(!im(h)){console.warn(`RenderCoordinator.appendData(${u}, ...): errorBar series requires HLC or relative-error payloads. Skipping batch.`);continue}const x=e.normalizeMaxPoints(M.maxPoints),g=_n(h);if(g===0)continue;const S=y.x.length,N=e.planMaxPointsWindow(S,g,x);N.dropPrevCount>0&&(y.x.splice(0,N.dropPrevCount),y.y.splice(0,N.dropPrevCount),y.high.splice(0,N.dropPrevCount),y.low.splice(0,N.dropPrevCount),w=!0),dm(y,h,{newSrcOffset:N.newSrcOffset,keepNewCount:N.keepNewCount}),N.didWindow?w=!0:e.runtimeRawBoundsByIndex[u]=cm(e.runtimeRawBoundsByIndex[u],h,b)}e.runtimeRawDataByIndex[u]=y,w&&(e.runtimeRawBoundsByIndex[u]=gi(y,b))}else{const y=e.gpuSeriesKindByIndex[u]??"unknown",b=e.runtimeRawDataByIndex[u],w=b??m.rawData??m.data,M=e.canRangedAppendLine({seriesType:m.type,sampling:m.sampling,kind:y,rawData:w,series:m}),h=M;let x=null;h?(e.isStagingRingView(b)||e.isRingXYColumns(b))&&(x=b):x=e.ensureMutableRuntimeColumns(u,m);let g=!1;for(const S of d){const N=S.points,v=e.normalizeMaxPoints(S.maxPoints),F=v!=null?{maxPoints:v}:void 0;let P=0;if(e.isStagingRingView(x))P=x.count;else if(e.isRingXYColumns(x))P=x.count;else if(x!=null&&e.isOwnedMutableColumns(x))P=x.x.length;else try{P=e.dataStore.getSeriesPointCount(u)}catch{P=b?e.getPointCount(b):0}let B=v;if(M)try{if(e.dataStore.appendSeries(u,N,F),e.appendedGpuThisFrame.add(u),B==null)try{const A=e.dataStore.getSeriesEffectiveMaxPoints(u);A!=null&&A>0&&(B=A)}catch{}else try{const A=e.dataStore.getSeriesEffectiveMaxPoints(u);A!=null&&A>0&&A<B&&(B=A)}catch{}}catch(A){const G=A instanceof Error?A.message:String(A);if(/maxStorageBufferBindingSize|maxBufferSize|required buffer size/i.test(G)){typeof console<"u"&&typeof console.warn=="function"&&console.warn(`[ChartGPU] appendData() hit device buffer limit for series ${u}; skipping batch to keep domain in sync with GPU-resident data.`,A);continue}}else if((m.type==="line"||m.type==="area")&&m.sampling!=="none"&&!M&&!e.warnedSamplingDefeatsFastPath.has(u)){e.warnedSamplingDefeatsFastPath.add(u);const A=m.type==="area"?"For optimal streaming performance, use sampling='none'. ":"For optimal streaming performance, use sampling='none' or rely on GPU decimation for lttb/min/max. ";console.warn(`[ChartGPU] appendData() on series ${u} with sampling='${m.sampling}' causes full buffer re-upload every frame. `+A+"See docs/internal/INCREMENTAL_APPEND_OPTIMIZATION.md for details.")}if(h&&e.appendedGpuThisFrame.has(u)){const A=e.getPointCount(N),G=e.planMaxPointsWindow(P,A,B);try{const L=e.dataStore.getSeriesRingLayout(u),_=e.dataStore.getSeriesStagingBuffer(u),$=e.dataStore.getSeriesPointCount(u),U=e.dataStore.getSeriesXOffset(u),E=e.isStagingRingView(x)?x:null,k=e.runtimeRawBoundsByIndex[u];let V=k?.yMin??Number.POSITIVE_INFINITY,Y=k?.yMax??Number.NEGATIVE_INFINITY;const q=G.newSrcOffset+G.keepNewCount;let X=!0;const K=typeof N=="object"&&N!==null&&!Array.isArray(N)&&!e.isStagingRingView(N)&&!e.isRingXYColumns(N)&&"y"in N?N.y:null,te=typeof N=="object"&&N!==null&&!Array.isArray(N)&&!e.isStagingRingView(N)&&!e.isRingXYColumns(N)&&"x"in N?N.x:null;if(K!=null)for(let se=G.newSrcOffset;se<q;se++){const re=K[se],H=te!=null?te[se]:e.getX(N,se);(!Number.isFinite(H)||!Number.isFinite(re))&&(X=!1),Number.isFinite(re)&&(re<V&&(V=re),re>Y&&(Y=re))}else for(let se=G.newSrcOffset;se<q;se++){const re=e.getY(N,se),H=e.getX(N,se);(!Number.isFinite(H)||!Number.isFinite(re))&&(X=!1),Number.isFinite(re)&&(re<V&&(V=re),re>Y&&(Y=re))}x=e.createStagingRingView(_,L.start,L.capacity,$,U,E,{newBatchAllFinite:X}),e.runtimeRawDataByIndex[u]=x;const D=e.getX(x,0),J=e.getX(x,Math.max(0,$-1));if(Number.isFinite(D)&&Number.isFinite(J)&&Number.isFinite(V)&&Number.isFinite(Y)){let se=D,re=J;se===re&&(re=se+1),V===Y&&(Y=V+1),e.runtimeRawBoundsByIndex[u]={xMin:se,xMax:re,yMin:V,yMax:Y}}else G.didWindow&&(g=!0)}catch{x=e.demoteStagingViewAfterRebindFailure(x)}if(e.isStagingRingView(x))continue}(x==null||e.isStagingRingView(x))&&(x=e.ensureMutableRuntimeColumns(u,m));const R=e.getPointCount(N);let C=e.planMaxPointsWindow(P,R,B);if(e.isRingXYColumns(x)){const A=C.isRing&&C.ringCapacity>0&&x.capacity!==C.ringCapacity;if(!C.isRing||A){const G=x.size!=null,L=e.brandOwnedColumns({x:[],y:[],...G?{size:[]}:{}}),_=x.count;for(let $=0;$<_;$++)if(L.x.push(e.getX(x,$)),L.y.push(e.getY(x,$)),G&&L.size){const U=e.getSize(x,$);L.size.push(U)}x=L,e.runtimeRawDataByIndex[u]=L,P=L.x.length,C=e.planMaxPointsWindow(P,R,B)}}if(C.isRing&&C.ringCapacity>0&&!e.isRingXYColumns(x)){const A=x,G=Array.isArray(A.size)&&A.size.some(E=>typeof E=="number"&&Number.isFinite(E)),L=e.createRingXYColumns(C.ringCapacity,G),_=Math.min(A.x.length,C.ringCapacity),$=Math.max(0,A.x.length-_);for(let E=0;E<_;E++)if(L.x[E]=A.x[$+E],L.y[E]=A.y[$+E],L.size&&A.size){const k=A.size[$+E];L.size[E]=typeof k=="number"&&Number.isFinite(k)?k:Number.NaN}L.count=_,L.start=0,x=L,e.runtimeRawDataByIndex[u]=L;const U=e.planMaxPointsWindow(L.count,R,B);if(e.appendIntoRingXY(L,N,U.newSrcOffset,U.keepNewCount,U.dropPrevCount),U.didWindow){const E=e.getX(L,0),k=e.getX(L,L.count-1),V=e.runtimeRawBoundsByIndex[u];let Y=V?.yMin??Number.POSITIVE_INFINITY,q=V?.yMax??Number.NEGATIVE_INFINITY;const X=U.newSrcOffset+U.keepNewCount;for(let K=U.newSrcOffset;K<X;K++){const te=e.getY(N,K);Number.isFinite(te)&&(te<Y&&(Y=te),te>q&&(q=te))}if(Number.isFinite(E)&&Number.isFinite(k)&&Number.isFinite(Y)&&Number.isFinite(q)){let K=E,te=k;K===te&&(te=K+1),Y===q&&(q=Y+1),e.runtimeRawBoundsByIndex[u]={xMin:K,xMax:te,yMin:Y,yMax:q}}else g=!0}else e.runtimeRawBoundsByIndex[u]=e.extendBoundsWithCartesianData(e.runtimeRawBoundsByIndex[u],N);continue}if(e.isRingXYColumns(x)){if(e.appendIntoRingXY(x,N,C.newSrcOffset,C.keepNewCount,C.dropPrevCount),C.didWindow){const A=e.runtimeRawBoundsByIndex[u],G=e.getX(x,0),L=e.getX(x,x.count-1);let _=A?.yMin??Number.POSITIVE_INFINITY,$=A?.yMax??Number.NEGATIVE_INFINITY;const U=C.newSrcOffset+C.keepNewCount;for(let E=C.newSrcOffset;E<U;E++){const k=e.getY(N,E);Number.isFinite(k)&&(k<_&&(_=k),k>$&&($=k))}if(Number.isFinite(G)&&Number.isFinite(L)&&Number.isFinite(_)&&Number.isFinite($)){let E=G,k=L;E===k&&(k=E+1),_===$&&($=_+1),e.runtimeRawBoundsByIndex[u]={xMin:E,xMax:k,yMin:_,yMax:$}}else g=!0}else e.runtimeRawBoundsByIndex[u]=e.extendBoundsWithCartesianData(e.runtimeRawBoundsByIndex[u],N);continue}const I=x;C.dropPrevCount>0&&(e.dropPrefixXY(I.x,I.y,C.dropPrevCount,I.size),g=!0);const O=I.x.length,T=C.newSrcOffset+C.keepNewCount;for(let A=C.newSrcOffset;A<T;A++){I.x.push(e.getX(N,A)),I.y.push(e.getY(N,A));const G=e.getSize(N,A);G!==void 0?(I.size||(I.size=new Array(O+(A-C.newSrcOffset))),I.size.push(G)):I.size&&I.size.push(void 0)}C.didWindow?g=!0:e.runtimeRawBoundsByIndex[u]=e.extendBoundsWithCartesianData(e.runtimeRawBoundsByIndex[u],N)}g&&(e.runtimeRawBoundsByIndex[u]=e.computeRawBoundsFromCartesianData(x)),m.type==="impulse"&&(e.runtimeRawBoundsByIndex[u]=Wy(m,x,e.runtimeRawBoundsByIndex[u]))}e.lastSampledData[u]=null,e.filterGapsCache.delete(u);const p=e.runtimeRawDataByIndex[u];if(p!=null){let y=0;if(e.isStagingRingView(p))y=p.xOffset;else try{y=e.dataStore.getSeriesXOffset(u)}catch{y=0}e.lastSetSeriesCache.set(u,{data:p,xOffset:y})}else e.lastSetSeriesCache.delete(u)}if(e.pendingAppendByIndex.clear(),!l)return!1;if(a&&(e.pendingZoomSourceKind="auto-scroll"),e.zoomState){const u=e.computeEffectiveZoomSpanConstraints(),d=e.zoomState;(n=d.setSpanConstraints)==null||n.call(d,u.minSpan,u.maxSpan)}if(a&&r&&s){e.pendingZoomSourceKind="auto-scroll";const u=r;if(u.end>=99.5){const d=u.end-u.start,m=e.zoomState;m.setRangeAnchored?m.setRangeAnchored(100-d,100,"end"):e.zoomState.setRange(100-d,100)}else{const d=e.computeBaseXDomain(e.currentOptions,e.runtimeRawBoundsByIndex),m=d.max-d.min;if(Number.isFinite(m)&&m>0){const p=(s.min-d.min)/m*100,y=(s.max-d.min)/m*100,b=Math.max(0,Math.min(100,p)),w=Math.max(0,Math.min(100,y));e.zoomState.setRange(b,w)}}}a&&(e.pendingZoomSourceKind=void 0);let c=!1;if(e.runtimeBaseSeries.length===e.currentOptions.series.length&&e.runtimeBaseSeries.length>0){c=!0;for(let u=0;u<e.runtimeBaseSeries.length;u++){const d=e.runtimeBaseSeries[u],m=e.currentOptions.series[u];if(d.type==="pie"||m.type==="pie"||d.type==="heatmap"||m.type==="heatmap")continue;if(d.type==="candlestick"||d.type==="ohlc"||m.type==="candlestick"||m.type==="ohlc"){c=!1;break}const p=e.runtimeRawDataByIndex[u]??m.rawData??m.data;if(!e.isGpuDecimationEligible(m,p)||!e.isGpuDecimationEligible(d,p)){c=!1;break}const y=e.runtimeRawBoundsByIndex[u]??d.rawBounds??void 0;d.rawData=p,d.data=p,y&&(d.rawBounds=y)}}c||e.recomputeRuntimeBaseSeries();const f=((i=e.zoomState)==null?void 0:i.getRange())??null;return(f==null||e.isFullSpanZoomRange(f))&&(e.renderSeries=e.runtimeBaseSeries,e.recomputeCachedVisibleYBoundsIfNeeded()),!0}function _y(e){return()=>Ly(e())}function Ql(e){return e?e.clientWidth:0}function Ea(e,t,n){const i=e.getBoundingClientRect();if(!(i.width>0)||!(i.height>0))return null;const r=e.clientWidth,a=e.clientHeight;if(!(r>0)||!(a>0))return{x:t-i.left,y:n-i.top,layoutWidth:i.width,layoutHeight:i.height};const o=r/i.width,s=a/i.height;return{x:(t-i.left)*o,y:(n-i.top)*s,layoutWidth:r,layoutHeight:a}}function bm(e){return e?e.clientHeight:0}function Yy(e,t=typeof window<"u"?window.devicePixelRatio:1){if(!e)return{width:0,height:0};const n=Number.isFinite(t)&&t>0?t:1;return{width:e.width/n,height:e.height/n}}function ii(e,t,n){return Math.min(n,Math.max(t,e|0))}function qn(e){return Array.isArray(e)}const el=new WeakMap,tl=new WeakMap,_o=25e4;function vm(e,t){let n=Number.NEGATIVE_INFINITY;const i=Math.max(1,Math.floor(t/2048));for(let r=0;r<t;r+=i){const a=Pe(e,r);if(!Number.isFinite(a)||a<n)return!0;n=a}if(t>0){const r=Pe(e,t-1);if(!Number.isFinite(r)||r<n)return!0}return!1}const Pc=new WeakMap;function $y(e){let t=Number.NEGATIVE_INFINITY;const n=He(e);for(let i=0;i<n;i++){const r=Pe(e,i);if(!Number.isFinite(r)||r<t)return{mono:!1,lastX:t};t=r}return{mono:!0,lastX:t}}function Jl(e,t,n,i){let r=i;for(let a=t;a<n;a++){const o=Pe(e,a);if(!Number.isFinite(o)||o<r)return null;r=o}return r}function Xy(e){const t=e.contentEpoch;return typeof t=="number"&&Number.isFinite(t)?t|0:0}function Hy(e){if(vn(e))return 0;const t=e.rewriteGen;return typeof t=="number"&&Number.isFinite(t)?t|0:0}function jy(e){const t=e.start,n=e.count,i=e.capacity,r=vn(e)?e.xOffset:0,a=vn(e)?e.staging:null,o=Xy(e),s=Hy(e),l=Pc.get(e);if(l&&l.proven&&l.start===t&&l.count===n&&l.capacity===i&&l.xOffset===r&&l.staging===a&&l.contentEpoch===o&&l.rewriteGen===s)return l.mono;const c=(u,d,m)=>{const p=m?.proven??!0;return Pc.set(e,{mono:u,start:t,count:n,capacity:i,xOffset:r,contentEpoch:o,rewriteGen:s,staging:a,lastX:d,proven:p,scanNext:m?.scanNext??(p?n:0)}),p?u:!1},f=()=>{if(n<=_o){const y=$y(e);return c(y.mono,y.lastX,{proven:!0,scanNext:n})}const u=l&&!l.proven&&l.start===t&&l.count===n&&l.capacity===i&&l.xOffset===r&&l.staging===a&&l.contentEpoch===o&&l.rewriteGen===s;if(!u&&vm(e,n))return c(!1,Number.NEGATIVE_INFINITY,{proven:!0,scanNext:n});let d=u?l.scanNext:0,m=u?l.lastX:Number.NEGATIVE_INFINITY;const p=Math.min(n,d+_o);for(let y=d;y<p;y++){const b=Pe(e,y);if(!Number.isFinite(b)||b<m)return c(!1,m,{proven:!0,scanNext:n});m=b}return p>=n?c(!0,m,{proven:!0,scanNext:n}):c(!0,m,{proven:!1,scanNext:p})};if(l&&l.rewriteGen!==s)return f();if(l&&l.proven&&l.mono&&l.capacity===i&&l.xOffset===r&&l.staging===a&&l.start===t&&n>l.count&&o>l.contentEpoch){const u=Jl(e,l.count,n,l.lastX);return u==null?c(!1,l.lastX,{proven:!0}):c(!0,u,{proven:!0})}if(l&&l.proven&&l.mono&&l.capacity===i&&i>0&&l.xOffset===r&&l.staging===a&&n===l.count&&n===i&&t!==l.start&&o>l.contentEpoch&&s===l.rewriteGen){const u=(t-l.start+i)%i;if(u>0&&u<n){const d=n-u-1,m=Pe(e,d);if(!Number.isFinite(m))return c(!1,l.lastX,{proven:!0});const p=Jl(e,n-u,n,m);return p==null?c(!1,m,{proven:!0}):c(!0,p,{proven:!0})}}return f()}function Fu(e){if(gn(e)||vn(e))return jy(e);const t=typeof e=="object"&&e!==null?e:null,n=He(e),i=e,r=(f,u,d)=>(t&&el.set(t,{mono:f,count:n,lastX:u,proven:d.proven,scanNext:d.scanNext}),d.proven?f:!1);if(t){const f=el.get(t);if(f){if(f.count===n&&f.proven)return f.mono;if(f.proven&&f.mono&&n>f.count){const u=Jl(i,f.count,n,f.lastX);return u==null?r(!1,f.lastX,{proven:!0,scanNext:n}):r(!0,u,{proven:!0,scanNext:n})}}}if(n<=_o){let f=Number.NEGATIVE_INFINITY;for(let u=0;u<n;u++){const d=Pe(i,u);if(!Number.isFinite(d)||d<f)return r(!1,f,{proven:!0,scanNext:n});f=d}return r(!0,f,{proven:!0,scanNext:n})}const a=t?el.get(t):void 0,o=!!(a&&a.count===n&&!a.proven);if(!o&&vm(i,n))return r(!1,Number.NEGATIVE_INFINITY,{proven:!0,scanNext:n});let s=o?a.scanNext:0,l=o?a.lastX:Number.NEGATIVE_INFINITY;const c=Math.min(n,s+_o);for(let f=s;f<c;f++){const u=Pe(i,f);if(!Number.isFinite(u)||u<l)return r(!1,l,{proven:!0,scanNext:n});l=u}return c>=n?r(!0,l,{proven:!0,scanNext:n}):r(!0,l,{proven:!1,scanNext:c})}function qy(e){const t=tl.get(e);if(t!==void 0)return t;let n=Number.NEGATIVE_INFINITY;for(let i=0;i<e.length;i++){const r=e[i],a=qn(r)?r[0]:r.timestamp;if(!Number.isFinite(a)||a<n)return tl.set(e,!1),!1;n=a}return tl.set(e,!0),!0}function wm(e,t){let n=0,i=He(e);for(;n<i;){const r=n+i>>>1;Pe(e,r)<t?n=r+1:i=r}return n}function Nm(e,t){let n=0,i=He(e);for(;n<i;){const r=n+i>>>1;Pe(e,r)<=t?n=r+1:i=r}return n}function Ky(e,t){let n=0,i=e.length;for(;n<i;){const r=n+i>>>1;e[r][0]<t?n=r+1:i=r}return n}function Zy(e,t){let n=0,i=e.length;for(;n<i;){const r=n+i>>>1;e[r][0]<=t?n=r+1:i=r}return n}function Qy(e,t){let n=0,i=e.length;for(;n<i;){const r=n+i>>>1;e[r].timestamp<t?n=r+1:i=r}return n}function Jy(e,t){let n=0,i=e.length;for(;n<i;){const r=n+i>>>1;e[r].timestamp<=t?n=r+1:i=r}return n}function Bc(e){return gn(e)||vn(e)?!1:typeof e=="object"&&e!==null&&!Array.isArray(e)&&"x"in e&&"y"in e&&typeof e.x=="object"&&typeof e.y=="object"&&"length"in e.x&&"length"in e.y}function kc(e){return typeof e=="object"&&e!==null&&!Array.isArray(e)&&ArrayBuffer.isView(e)}function Rc(e,t,n){const i=new Array(Math.max(0,n-t));for(let r=t,a=0;r<n;r++,a++)i[a]=[Pe(e,r),yt(e,r)];return i}function eg(e,t,n){const i=He(e),r=Math.max(0,Math.min(t,i)),a=Math.max(r,Math.min(n,i));if(r===0&&a===i)return e;if(a<=r){if(Bc(e))return{x:[],y:[],...e.size?{size:[]}:{}};if(kc(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData");const o=e.constructor;return new o(0)}return[]}if(gn(e)||vn(e))return Rc(e,r,a);if(Bc(e)){const o=Array.isArray(e.x)?e.x.slice(r,a):"subarray"in e.x?e.x.subarray(r,a):Array.from(e.x).slice(r,a),s=Array.isArray(e.y)?e.y.slice(r,a):"subarray"in e.y?e.y.subarray(r,a):Array.from(e.y).slice(r,a),l={x:o,y:s};if(e.size){const c=Array.isArray(e.size)?e.size.slice(r,a):"subarray"in e.size?e.size.subarray(r,a):Array.from(e.size).slice(r,a);l.size=c}return l}if(kc(e)){if(e instanceof DataView)throw new Error("DataView is not supported for InterleavedXYData");return e.subarray(r*2,a*2)}return Array.isArray(e)?e.slice(r,a):Rc(e,r,a)}function nl(e,t,n){const i=He(e);if(i===0||!Number.isFinite(t)||!Number.isFinite(n))return e;if(Fu(e)){const a=wm(e,t),o=Nm(e,n);return a<=0&&o>=i?e:eg(e,a,o)}if(Array.isArray(e)){const a=e;let o=-1,s=-1;for(let c=0;c<i;c++){if(a[c]==null)continue;const u=Pe(e,c);Number.isFinite(u)&&u>=t&&u<=n&&(o<0&&(o=c),s=c)}if(o<0)return[];const l=[];for(let c=o;c<=s;c++){const f=a[c];if(f===null){l.push(null);continue}if(f===void 0)continue;const u=Pe(e,c);Number.isFinite(u)&&u>=t&&u<=n&&l.push([u,yt(e,c)])}return l}const r=[];for(let a=0;a<i;a++){const o=Pe(e,a);if(Number.isFinite(o)&&o>=t&&o<=n){const s=yt(e,a);r.push([o,s])}}return r}function Ec(e,t,n){const i=He(e);if(i===0)return{start:0,end:0};if(!Number.isFinite(t)||!Number.isFinite(n))return{start:0,end:i};if(!Fu(e))return{start:0,end:i};const r=wm(e,t),a=Nm(e,n),o=ii(r,0,i),s=ii(a,0,i);return s<=o?{start:o,end:o}:{start:o,end:s}}function il(e,t,n){const i=e.length;if(i===0||!Number.isFinite(t)||!Number.isFinite(n))return e;const r=qy(e),a=i>0&&qn(e[0]);if(r){const s=a?Ky(e,t):Qy(e,t),l=a?Zy(e,n):Jy(e,n);return s<=0&&l>=i?e:l<=s?[]:e.slice(s,l)}const o=[];for(let s=0;s<i;s++){const l=e[s],c=qn(l)?l[0]:l.timestamp;Number.isFinite(c)&&c>=t&&c<=n&&o.push(l)}return o}function tg(){return{kind:"immediate"}}function ng(e,t,n){{t.zoomResampleDue=!0,n();return}}function ig(e){return e!=null&&vn(e)?null:e}const $i=(e,t)=>{if(!Number.isFinite(t))throw new Error(`${e} must be a finite number. Received: ${String(t)}`)},pr=10;function hr(e){return e==null||!Number.isFinite(e)||e<=0||e===1?pr:e}function rg(){let e=0,t=1,n=0,i=1;const r={kind:"linear",domain(a,o){return $i("domain min",a),$i("domain max",o),e=a,t=o,r},range(a,o){return $i("range min",a),$i("range max",o),n=a,i=o,r},getDomain(){return{min:e,max:t}},getRange(){return{min:n,max:i}},scale(a){if(!Number.isFinite(a))return Number.NaN;if(e===t)return(n+i)/2;const o=(a-e)/(t-e);return n+o*(i-n)},invert(a){if(!Number.isFinite(a))return Number.NaN;if(e===t)return e;if(n===i)return(e+t)/2;const o=(a-n)/(i-n);return e+o*(t-e)}};return r}function ag(e){let t=hr(e),n=1,i=t,r=0,a=1;const o=()=>Math.log(t),s=c=>Math.log(c)/o(),l={kind:"log",get base(){return t},domain(c,f){$i("domain min",c),$i("domain max",f);const u=t>1?t:10;let d=Number.isFinite(c)&&c>0?c:1,m=Number.isFinite(f)&&f>0?f:u;if(d===m)m=d*t;else if(d>m){const p=d;d=m,m=p}return n=d,i=m,l},range(c,f){return $i("range min",c),$i("range max",f),r=c,a=f,l},getDomain(){return{min:n,max:i}},getRange(){return{min:r,max:a}},scale(c){if(!Number.isFinite(c)||c<=0)return Number.NaN;const f=s(n),u=s(i);if(f===u)return(r+a)/2;const d=(s(c)-f)/(u-f);return r+d*(a-r)},invert(c){if(!Number.isFinite(c))return Number.NaN;const f=s(n),u=s(i);if(f===u)return n;if(r===a)return Math.sqrt(n*i);const d=(c-r)/(a-r),m=f+d*(u-f);return t**m}};return l}function Pi(e){return e.type==="log"?ag(e.logBase):rg()}function Tc(e,t){if(!(e>0)||!Number.isFinite(e))return 1;const n=Math.floor(Math.log10(e)),i=e/10**n;let r;return t?i<1.5?r=1:i<3?r=2:i<7?r=5:r=10:i<=1?r=1:i<=2?r=2:i<=5?r=5:r=10,r*10**n}function Mm(e,t,n=5,i){const r=i?.clampToDomain!==!1,a=Math.max(2,Math.min(20,Math.floor(n)||5));let o=e,s=t;if(!Number.isFinite(o)||!Number.isFinite(s))return[0,1];const l=o,c=s;if(o===s){const g=Math.abs(o)>1e-6?Math.abs(o)*.1:.5;o-=g,s+=g}if(o>s){const g=o;o=s,s=g}const f=s-o,u=Tc(r?f/(a-1):Tc(f,!1)/(a-1),!0);if(!(u>0)||!Number.isFinite(u))return[o,s];const d=Math.floor(o/u)*u,m=Math.ceil(s/u)*u,p=[],y=64;let b=d;const w=u*1e-9,M=l===c?o:Math.min(l,c),h=l===c?s:Math.max(l,c);for(let g=0;g<y&&b<=m+u*.5;g++){const S=Math.abs(b)<u*1e-12?0:b;r?S>=M-w&&S<=h+w&&p.push(S):(S>=o-w&&S<=s+w||S>=d-w&&S<=m+w)&&p.push(S),b+=u}if(p.length<2)return r&&M!==h?[M,h]:[o,s];const x=[];for(const g of p)(x.length===0||Math.abs(x[x.length-1]-g)>w)&&x.push(g);return x.length>=2?x:r&&M!==h?[M,h]:[o,s]}const og=8;function Yo(e,t,n){const i=Math.max(1,Math.floor(n)),r=new Array(i);for(let a=0;a<i;a++){const o=i===1?.5:a/(i-1),s=e+o*(t-e);r[a]=s}return r}function $o(e,t,n=5){const i=Mm(e,t,n,{clampToDomain:!0});return i.length>=2?i:Yo(e,t,Math.max(2,Math.floor(n)||5))}function sg(e,t,n=pr){const i=hr(n);let r=Math.min(e,t),a=Math.max(e,t);(!Number.isFinite(r)||!Number.isFinite(a)||!(r>0)||!(a>0))&&(r=1,a=i>1?i:10),r===a&&(a=r*i);const o=Math.log(r)/Math.log(i),s=Math.log(a)/Math.log(i),l=Math.ceil(o-1e-12),c=Math.floor(s+1e-12);if(l>c)return[r,a];const f=[];for(let d=l;d<=c;d++){const m=i**d;m>=r*(1-1e-12)&&m<=a*(1+1e-12)&&f.push(m)}f.sort((d,m)=>d-m);const u=[];for(let d=0;d<f.length;d++){const m=f[d];(u.length===0||Math.abs(u[u.length-1]-m)>Math.abs(m)*1e-12)&&u.push(m)}if(u.length===0)return[r,a];if(u.length===1){const d=u[0];return d>r?[r,d]:[d,a]}return u}function Xo(e,t,n=pr,i){const r=Math.max(2,Math.floor(12)),a=hr(n);let o=Math.min(e,t),s=Math.max(e,t);(!Number.isFinite(o)||!Number.isFinite(s)||!(o>0)||!(s>0))&&(o=1,s=a>1?a:10),o===s&&(s=o*a);const l=Math.log(o)/Math.log(a),c=Math.log(s)/Math.log(a),f=c-l,u=Math.ceil(l-1e-12),d=Math.floor(c+1e-12),m=[];for(let p=u;p<=d;p++){const y=a**p;eu(y,o,s)&&m.push(y)}return m.length>=3||m.length>=2&&f>=1.2?m.length<=r?m:tu(m,m,r):lg(o,s,a,m,r)}function eu(e,t,n){return e>=t*(1-1e-12)&&e<=n*(1+1e-12)}function fr(e){e.sort((n,i)=>n-i);const t=[];for(let n=0;n<e.length;n++){const i=e[n];(t.length===0||Math.abs(t[t.length-1]-i)>Math.abs(i)*1e-12)&&t.push(i)}return t}function tu(e,t,n){if(e.length<=n)return e;const i=new Set;for(const o of t)e.includes(o)&&i.add(o);if(e.length>0&&(i.add(e[0]),i.add(e[e.length-1])),i.size>=n){const o=fr([...i]);if(o.length<=n)return o;const s=[];for(let l=0;l<n;l++){const c=n===1?0:Math.round(l*(o.length-1)/(n-1));s.push(o[c])}return fr(s)}const r=n-i.size,a=e.filter(o=>!i.has(o));if(a.length>0&&r>0)for(let o=0;o<r;o++){const s=r===1?Math.floor(a.length/2):Math.round(o*(a.length-1)/(r-1));i.add(a[Math.min(s,a.length-1)])}return fr([...i]).slice(0,n)}function lg(e,t,n,i,r){if(Math.abs(n-10)<1e-9){const u=[[1,2,5],[1,2,3,5,7],[1,2,3,4,5,6,7,8,9]],d=Math.log10(e),m=Math.log10(t),p=Math.floor(d-1e-12),y=Math.ceil(m+1e-12);let b=i.length>0?[...i]:[e,t];for(let w=0;w<u.length;w++){const M=u[w],h=[];for(let g=p;g<=y;g++){const S=10**g;for(let N=0;N<M.length;N++){const v=M[N]*S;eu(v,e,t)&&h.push(v)}}const x=fr(h);if(x.length!==0&&(b=x,x.length>=3||w===u.length-1))break}b=fr([...b,e,t]);for(const w of i)b.some(M=>Math.abs(M-w)<=Math.abs(w)*1e-12)||b.push(w);return b=fr(b),b.length>r?tu(b,i,r):b}const a=Math.log(e)/Math.log(n),o=Math.log(t)/Math.log(n),s=o-a,l=Math.min(r,Math.max(3,!Number.isFinite(s)||!(s>0)?3:Math.round(s*4)+1)),c=[...i];for(let u=0;u<l;u++){const d=l===1?.5:u/(l-1),m=n**(a+d*(o-a));eu(m,e,t)&&c.push(m)}c.push(e,t);const f=fr(c);return f.length>r?tu(f,i,r):f.length>0?f:[e,t]}function Sm(e,t=pr){if(!Number.isFinite(e)||e<=0)return null;const n=hr(t),i=Math.log(e)/Math.log(n),r=Math.round(i),a=Math.abs(i-r)<1e-9*Math.max(1,Math.abs(r));if(a&&n===10){if(Math.abs(r)>=3)return`1e${r}`;if(r>=0)return String(10**r);const s=-r;return(10**r).toFixed(s)}if(a&&n!==10)return`${ug(n)}^${r}`;const o=Math.abs(e);return o>=1e3||o<.01?e.toExponential(2).replace(/\.?0+e/,"e"):String(Number(e.toPrecision(6)))}function ug(e){return Number.isInteger(e)?String(e):String(Number(e.toPrecision(6)))}function cg(e,t=og){const n=Math.abs(e);if(!Number.isFinite(n)||n===0)return 0;for(let i=0;i<=t;i++){const r=n*10**i,a=Math.round(r),o=Math.abs(r-a),s=1e-9*Math.max(1,Math.abs(r));if(o<=s)return i}return Math.max(0,Math.min(t,1-Math.floor(Math.log10(n))+1))}function Fm(e){const t=cg(e);return new Intl.NumberFormat("en-US",{maximumFractionDigits:t})}function Cm(e,t){if(!Number.isFinite(t))return null;const n=Math.abs(t)<1e-12?0:t,i=e.format(n);return i==="NaN"?null:i}const Ho=e=>typeof e=="number"&&Number.isFinite(e)?e:null,yi=e=>typeof e=="number"&&Number.isFinite(e)?e:void 0,nu=e=>{throw new Error(`RenderCoordinator: unreachable value: ${String(e)}`)},Am=e=>Array.isArray(e),Im=e=>Am(e)?{x:e[0],y:e[1]}:{x:e.x,y:e.y},Hn=e=>Array.isArray(e);function hn(e){return Math.max(0,Math.min(1,e))}function dg(e,t){if(e===!1||e==null)return null;const n=e===!0?{}:e;if(!n)return null;const i=n.duration??300,r=n.delay??0,a=Number.isFinite(i)?Math.max(0,i):300,o=Number.isFinite(r)?Math.max(0,r):0,s=n.easing??"cubicOut",l=typeof s=="string"?t(s):s;return{durationMs:a,delayMs:o,easing:l}}function fg(e,t,n){return i=>{const r=hn(i),a=e+t;if(!(a>0))return 1;const o=r*a;if(o<e)return 0;if(!(t>0))return 1;const s=(o-e)/t;return n(s)}}function mg(e){return e==="heatmap"||e==="band"||e==="errorBar"}function pg(e){switch(e.type){case"pie":return e.data.some(t=>typeof t?.value=="number"&&Number.isFinite(t.value)&&t.value>0);case"heatmap":{const t=e.data,n=Math.floor(Number(t?.columns)),i=Math.floor(Number(t?.rows)),r=t!=null&&t.z&&typeof t.z.length=="number"?t.z.length:0;return n>=1&&i>=1&&r>0}case"band":{const t=e.data;return Array.isArray(e.data)?e.data.length>0:t&&typeof t=="object"&&"x"in t&&t.x&&typeof t.x.length=="number"?t.x.length>0:ArrayBuffer.isView(e.data)?e.data.byteLength>0:!1}case"errorBar":{const t=e.data;return Array.isArray(e.data)?e.data.length>0:t&&typeof t=="object"&&"x"in t&&t.x&&typeof t.x.length=="number"?t.x.length>0:!1}case"line":case"area":case"bar":case"scatter":return He(e.data)>0;case"candlestick":case"ohlc":return Array.isArray(e.data)?e.data.length>0:He(e.data)>0;default:return!1}}function hg(e){for(let t=0;t<e.length;t++)if(pg(e[t]))return!0;return!1}function ga(e,t,n){const i=hn(n);return{min:e.min+(t.min-e.min)*i,max:e.max+(t.max-e.max)*i}}function qa(e,t,n){const i=hn(n);return i===0?{min:e.min,max:e.max}:i===1?{min:t.min,max:t.max}:!(e.min>0)||!(e.max>0)||!(t.min>0)||!(t.max>0)||!Number.isFinite(e.min)||!Number.isFinite(e.max)||!Number.isFinite(t.min)||!Number.isFinite(t.max)?ga(e,t,i):{min:Math.exp(Math.log(e.min)+(Math.log(t.min)-Math.log(e.min))*i),max:Math.exp(Math.log(e.max)+(Math.log(t.max)-Math.log(e.max))*i)}}function jo(e,t,n){return e+(t-e)*hn(n)}function yg(e,t,n,i){const r=He(t);if(He(e)!==r)return null;if(r===0)return i??[];const a=i&&i.length===r?i:(()=>{const s=new Array(r);for(let l=0;l<r;l++)s[l]=[Pe(t,l),0];return s})(),o=hn(n);for(let s=0;s<r;s++){const l=Pe(e,s),c=Pe(t,s),f=yt(e,s),u=yt(t,s),d=Number.isFinite(l)&&Number.isFinite(c)?jo(l,c,o):c,m=Number.isFinite(f)&&Number.isFinite(u)?jo(f,u,o):u,p=a[s];Am(p)?(p[0]=d,p[1]=m):(p.x=d,p.y=m)}return a}function gg(e,t){return{...e,data:t,rawData:t,rawBounds:null}}function xg(e,t,n,i){var r,a;const o=e.data,s=t.data;if(o.length!==s.length)return t;const l=s.length;if(l===0)return t;const c=i&&i.length===l?i:(()=>{const u=new Array(l);for(let d=0;d<l;d++)u[d]={...s[d],value:0};return u})(),f=hn(n);for(let u=0;u<l;u++){const d=(r=o[u])==null?void 0:r.value,m=(a=s[u])==null?void 0:a.value,p=typeof d=="number"&&typeof m=="number"&&Number.isFinite(d)&&Number.isFinite(m)?Math.max(0,jo(d,m,f)):typeof m=="number"&&Number.isFinite(m)?m:0;c[u].value=p}return{...t,data:c}}function Dc(e,t){return e.min===t.min&&e.max===t.max}function bg(e,t,n,i=!1){return i&&e==="done"?"pending":e==="pending"&&t&&n?"running":e}function vg(e,t,n,i){const r=hn(i),a=t<=0&&n>=0?0:t;return jo(a,e,r)}const zc=(e,t)=>{const n=e.canvas;if(!n)throw new Error("RenderCoordinator: gpuContext.canvas is required.");const i=e.devicePixelRatio??1,r=Number.isFinite(i)&&i>0?i:1,a=n.width,o=n.height;if(!Number.isFinite(a)||!Number.isFinite(o))throw new Error(`RenderCoordinator: Invalid canvas dimensions: width=${a}, height=${o}. Canvas must be initialized with finite dimensions before rendering.`);const s=Math.max(1,Math.floor(a)),l=Math.max(1,Math.floor(o)),c=Number.isFinite(t.grid.left)?t.grid.left:0,f=Number.isFinite(t.grid.right)?t.grid.right:0,u=Number.isFinite(t.grid.top)?t.grid.top:0,d=Number.isFinite(t.grid.bottom)?t.grid.bottom:0,m=Math.max(0,c),p=Math.max(0,f),y=Math.max(0,u),b=Math.max(0,d);return{left:m,right:p,top:y,bottom:b,canvasWidth:s,canvasHeight:l,devicePixelRatio:r}},wg=e=>{const t=Math.max(0,Math.min(255,Math.round(e[0]*255))),n=Math.max(0,Math.min(255,Math.round(e[1]*255))),i=Math.max(0,Math.min(255,Math.round(e[2]*255))),r=Math.max(0,Math.min(1,e[3]));return`rgba(${t},${n},${i},${r})`},Uc=(e,t)=>{const n=Mn(e);if(!n)return e;const i=Math.max(0,Math.min(1,n[3]*t));return wg([n[0],n[1],n[2],i])},Ng=e=>{const{left:t,right:n,top:i,bottom:r,canvasWidth:a,canvasHeight:o,devicePixelRatio:s}=e,l=t*s,c=a-n*s,f=i*s,u=o-r*s,d=l/a*2-1,m=c/a*2-1,p=1-f/o*2,y=1-u/o*2;return{left:d,right:m,top:p,bottom:y}},Pm=e=>{const{canvasWidth:t,canvasHeight:n,devicePixelRatio:i}=e,r=e.left*i,a=t-e.right*i,o=e.top*i,s=n-e.bottom*i,l=ii(Math.floor(r),0,Math.max(0,t)),c=ii(Math.floor(o),0,Math.max(0,n)),f=ii(Math.ceil(a),0,Math.max(0,t)),u=ii(Math.ceil(s),0,Math.max(0,n)),d=Math.max(0,f-l),m=Math.max(0,u-c);return{x:l,y:c,w:d,h:m}},ti=(e,t)=>(e+1)/2*t,ci=(e,t)=>(1-e)/2*t,Mg=1e3,Sg=6e4,Fg=36e5,qo=24*Fg,Cg=30*qo,Ag=365*qo,Vi=[1,2,5,10,20,50,100,200,500,1e3,2e3,5e3,1e4,15e3,3e4,6e4,12e4,3e5,6e5,9e5,18e5,36e5,72e5,108e5,216e5,432e5,864e5,2*864e5,7*864e5,14*864e5,30*864e5,90*864e5,365*864e5],Lr=9,Ka=1,Ig=6,Fo=5,Pg=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],Sa=(e,t)=>{if(typeof e=="number")return Number.isFinite(e)?e:null;if(typeof e!="string")return null;const n=e.trim();if(n.length===0)return null;if(n.endsWith("%")){const r=Number.parseFloat(n.slice(0,-1));return Number.isFinite(r)?r/100*t:null}const i=Number.parseFloat(n);return Number.isFinite(i)?i:null},Bg=(e,t,n)=>{const i=e?.[0]??"50%",r=e?.[1]??"50%",a=Sa(i,t),o=Sa(r,n);return{x:Number.isFinite(a)?a:t*.5,y:Number.isFinite(o)?o:n*.5}},kg=e=>Array.isArray(e),Bm=(e,t)=>{if(e==null)return{inner:0,outer:t*.7};if(kg(e)){const r=Sa(e[0],t),a=Sa(e[1],t),o=Math.max(0,Number.isFinite(r)?r:0),s=Math.max(o,Number.isFinite(a)?a:t*.7);return{inner:o,outer:Math.min(t,s)}}const n=Sa(e,t),i=Math.max(0,Number.isFinite(n)?n:t*.7);return{inner:0,outer:Math.min(t,i)}},Dn=e=>String(Math.trunc(e)).padStart(2,"0"),Rg=e=>String(Math.trunc(e)).padStart(3,"0"),km=(e,t)=>{if(!Number.isFinite(e))return null;(!Number.isFinite(t)||t<0)&&(t=0);const n=new Date(e);if(!Number.isFinite(n.getTime()))return null;const i=n.getFullYear(),r=n.getMonth()+1,a=n.getDate(),o=n.getHours(),s=n.getMinutes(),l=n.getSeconds(),c=n.getMilliseconds();return t<2*Mg?`${Dn(o)}:${Dn(s)}:${Dn(l)}.${Rg(c)}`:t<5*Sg?`${Dn(o)}:${Dn(s)}:${Dn(l)}`:t<qo?`${Dn(o)}:${Dn(s)}`:t<=7*qo?`${Dn(r)}/${Dn(a)} ${Dn(o)}:${Dn(s)}`:t<3*Cg?`${Dn(r)}/${Dn(a)}`:t<=Ag?`${Pg[n.getMonth()]??Dn(r)} ${Dn(a)}`:`${i}/${Dn(r)}`},Eg=(e,t)=>{if(!Number.isFinite(e)||e<=0)return Vi[0];const n=Math.max(1,Math.floor(t)-1),i=e/n;for(let r=0;r<Vi.length;r++){const a=Vi[r];if(a>=i)return a}return Vi[Vi.length-1]},Tg=(e,t,n)=>{let i=Math.ceil(e/n)*n;return i<e&&(i+=n),i<=t?i:null},Dg=(e,t,n,i)=>{const r=Math.ceil(i/Lr)*n,a=[];for(let o=0;a.length<Lr;o++){const s=e+o*r;if(s>t)break;a.push(s)}return a},rl=(e,t,n)=>{if(!Number.isFinite(e)||!Number.isFinite(t))return[];let i=e,r=t;if(r<i){const l=i;i=r,r=l}if(r===i)return[i];const a=r-i;let o=Eg(a,n),s=Vi.indexOf(o);for(s<0&&(s=0);;){const l=Tg(i,r,o);if(l==null)return[i,r];if(s>=Vi.length-1){const u=Math.floor((r-l)/o)+1;if(u<=Lr){const d=[];for(let m=0;m<u;m++)d.push(l+m*o);return d}return Dg(l,r,o,u)}const c=[];let f=l;for(;f<=r&&(c.push(f),f+=o,!(c.length>Lr+2)););if(c.length<=Lr)return c;s+=1,o=Vi[s]}},zg=(e,t)=>{if(t<=1)return e.slice();const n=[];for(let i=0;i<e.length;i+=t)n.push(e[i]);return n},Ug=e=>{const{axisMin:t,axisMax:n,xScale:i,plotClipLeft:r,plotClipRight:a,canvasCssWidth:o,visibleRangeMs:s,measureCtx:l,measureCache:c,fontSize:f,fontFamily:u,tickFormatter:d}=e,m=Ho(t)??i.invert(r),p=Ho(n)??i.invert(a);if(!l||o<=0){const h=rl(m,p,Fo);return{tickCount:h.length>0?h.length:Fo,tickValues:h.length>0?h:Yo(m,p,Fo)}}l.font=`${f}px ${u}`,c&&c.size>2e3&&c.clear();const y=c?`${f}px ${u}@@`:null,b=h=>{let x=Number.NEGATIVE_INFINITY;const g=h.length;for(let S=0;S<g;S++){const N=h[S],v=d?d(N):km(N,s);if(v==null)continue;const F=(()=>{if(!y)return l.measureText(v).width;const O=y+v,T=c.get(O);if(T!=null)return T;const A=l.measureText(v).width;return c.set(O,A),A})(),P=i.scale(N),B=ti(P,o),R=g===1?"middle":S===0?"start":S===g-1?"end":"middle",C=R==="start"?B:R==="end"?B-F:B-F*.5,I=R==="start"?B+F:R==="end"?B:B+F*.5;if(C<x+Ig)return!1;x=I}return!0};let w=null;for(let h=Lr;h>=Ka;h--){const x=rl(m,p,h);if(x.length===0)continue;const g=x.join(",");if(g===w)continue;w=g;const S=Math.max(1,x.length-1);for(let N=1;N<=S&&N<=3;N++){const v=N===1?x:zg(x,N);if(v.length!==0&&b(v))return{tickCount:v.length,tickValues:v}}}const M=rl(m,p,Ka);return{tickCount:M.length>0?M.length:Ka,tickValues:M.length>0?M:Yo(m,p,Ka)}};function Rm(e){return Math.max(e+1,Math.round(e*1.15))}const Ko="600";function Fa(e,t,n){e.dir="auto",e.style.fontFamily=n.fontFamily,e.style.fontWeight=t?Ko:"400",e.style.userSelect="none",e.style.pointerEvents="none"}const ms=4,Gc=12;function Gg(e,t){return e-t-ms}function Og(e,t){return e+t+ms}function Wg(e,t,n){return e-t-ms-n*.5}function Lg(e,t,n){return e+t+ms+n*.5}function Vg(e,t,n,i=Gc){if(!Number.isFinite(e)||!Number.isFinite(t)||!Number.isFinite(n))return"middle";const r=Math.min(t,n),a=Math.max(t,n),o=Number.isFinite(i)?Math.max(0,i):Gc;return e<=r+o?"start":e>=a-o?"end":"middle"}const Em=6,iu=4,_g=5;let al=null,Za=null,Oc="";function Yg(e,t){if(typeof document>"u")return null;try{if(al||(al=document.createElement("canvas"),Za=al.getContext("2d")),!Za)return null;const n=`${e}|${t}`;return n!==Oc&&(Za.font=`${e}px ${t}`,Oc=n),Za}catch{return null}}function Ca(e,t){return(e+1)/2*t}function Co(e,t){return(1-e)/2*t}function $g(e,t,n){var i,r;const{gpuContext:a,currentOptions:o,xScale:s,xTickValues:l,plotClipRect:c,visibleXRangeMs:f}=n;if(!o.series.some(I=>I.type!=="pie")||!e||!t)return;const u=a.canvas;if(!u)return;const d=Ql(u),m=bm(u);if(d<=0||m<=0)return;const p=u.offsetLeft||0,y=u.offsetTop||0,b=Ca(c.left,d),w=Ca(c.right,d),M=Co(c.bottom,m);e.clear();const h=o.xAxis.tickLength??Em,x=o.theme.fontSize,g=m-x*.5-1,S=Math.min(M+h+iu+x*.5,g),N=o.xAxis.type==="time",v=o.xAxis.type==="log",F=o.xAxis.logBase??10,P=(()=>{if(N||v)return null;const I=l.length;let O=0;if(I>=2)O=Math.abs(l[1]-l[0]);else{const T=s.getDomain();O=Math.abs(T.max-T.min)}return Fm(O)})(),B=o.xAxis.tickFormatter;for(let I=0;I<l.length;I++){const O=l[I],T=s.scale(O),A=Ca(T,d),G=l.length===1?"middle":Vg(A,b,w),L=B?B(O):N?km(O,f):v?Sm(O,F):Cm(P,O);if(L==null)continue;const _=e.addLabel(L,p+A,y+S,{fontSize:x,color:o.theme.textColor,fontFamily:o.theme.fontFamily,anchor:G});Fa(_,!1,o.theme)}const R=Rm(x),C=((i=o.xAxis.name)==null?void 0:i.trim())??"";if(C.length>0){const I=(b+w)/2,O=S+x*.5,T=((r=o.dataZoom)==null?void 0:r.some(_=>_?.type==="slider"))??!1?m-32:m,A=T-R*.5-1,G=Math.min(Math.max(O+iu+R*.5,(O+T)/2),A),L=e.addLabel(C,p+I,y+G,{fontSize:R,color:o.theme.textColor,fontFamily:o.theme.fontFamily,fontWeight:Ko,anchor:"middle"});Fa(L,!0,o.theme)}}function Xg(e){var t,n;const{axisLabelOverlay:i,overlayContainer:r,yAxisConfig:a,yScale:o,plotClipRect:s,canvasCssWidth:l,canvasCssHeight:c,offsetX:f,offsetY:u,theme:d,yTickValues:m}=e;if(!i||!r||l<=0||c<=0)return;const p=Ca(s.left,l),y=Ca(s.right,l),b=Co(s.top,c),w=Co(s.bottom,c),M=a.position==="right",h=a.tickLength??Em,x=o.getDomain(),g=x.min,S=x.max,N=a.type==="log",v=a.logBase??10,F=m!=null&&m.length>0?m:N?Xo(g,S,v):$o(g,S,a.tickCount??_g),P=F.length,B=P<=1?0:Math.abs(F[Math.min(1,P-1)]-F[0]),R=N?null:Fm(B),C=M?Og(y,h):Gg(p,h),I=a.tickFormatter,O=Yg(d.fontSize,d.fontFamily);let T=0;for(let _=0;_<P;_++){const $=F[_],U=o.scale($),E=Co(U,c),k=I?I($):N?Sm($,v):Cm(R,$);if(k==null)continue;O?T=Math.max(T,O.measureText(k).width):T=Math.max(T,k.length*d.fontSize*.6);const V=i.addLabel(k,f+C,u+E,{fontSize:d.fontSize,color:d.textColor,fontFamily:d.fontFamily,anchor:M?"start":"end"});Fa(V,!1,d)}const A=((t=a.header)==null?void 0:t.trim())??"";if(A.length>0){const _=b-iu-d.fontSize,$=i.addLabel(A,f+C,u+_,{fontSize:d.fontSize,color:d.textColor,fontFamily:d.fontFamily,fontWeight:Ko,anchor:M?"start":"end"});Fa($,!0,d)}const G=Rm(d.fontSize),L=((n=a.name)==null?void 0:n.trim())??"";if(L.length>0){const _=(b+w)/2,$=M?Lg(C,T,G):Wg(C,T,G),U=i.addLabel(L,f+$,u+_,{fontSize:G,color:d.textColor,fontFamily:d.fontFamily,fontWeight:Ko,anchor:"middle",rotation:M?90:-90});Fa(U,!0,d)}}function Tm(e,t){const n=Mn(e)??[0,0,0,1],i=hn(n[3]*hn(t)),r=Math.round(hn(n[0])*255),a=Math.round(hn(n[1])*255),o=Math.round(hn(n[2])*255);return`rgba(${r}, ${a}, ${o}, ${i})`}function Hg(e,t){if(!Number.isFinite(e))return"";if(t==null)return String(e);const n=Math.min(20,Math.max(0,Math.floor(t)));return e.toFixed(n)}const Wc=/\{(x|y|value|name)\}/g;function Zo(e,t,n){return Wc.lastIndex=0,e.replace(Wc,(i,r)=>{if(r==="name")return t.name??"";const a=t[r];return a==null?"":Hg(a,n)})}function Dm(e){switch(e){case"center":return"middle";case"end":return"end";default:return"start"}}function Lc(e){return"offsetLeft"in e}function ol(e,t){return(e+1)/2*t}function sl(e,t){return(1-e)/2*t}function jg(e,t,n){var i,r,a;const{currentOptions:o,xScale:s,yScales:l,canvasCssWidthForAnnotations:c,canvasCssHeightForAnnotations:f,plotLeftCss:u,plotTopCss:d,plotWidthCss:m,plotHeightCss:p,canvas:y}=n,b=l.values().next().value??s;if(!o.series.some(x=>x.type!=="pie")||!e||!t)return;if(!y||c<=0||f<=0||m<=0||p<=0){e.clear();return}const w=Lc(y)?y.offsetLeft:0,M=Lc(y)?y.offsetTop:0;e.clear();const h=o.annotations??[];if(h.length!==0)for(let x=0;x<h.length;x++){const g=h[x],S=g.label;if(!(S!=null||g.type==="text")||g.type==="bandX")continue;let N=null,v=null,F={name:g.id??""};switch(g.type){case"lineX":{const Y=s.scale(g.x);N=ol(Y,c),v=d,F={...F,x:g.x,value:g.x};break}case"lineY":{const Y=b.scale(g.y),q=sl(Y,f);N=u,v=q-8,F={...F,y:g.y,value:g.y};break}case"point":{const Y=s.scale(g.x),q=b.scale(g.y),X=ol(Y,c),K=sl(q,f);N=X,v=K,F={...F,x:g.x,y:g.y,value:g.y};break}case"text":{if(g.position.space==="data"){const Y=s.scale(g.position.x),q=b.scale(g.position.y),X=ol(Y,c),K=sl(q,f);N=X,v=K,F={...F,x:g.position.x,y:g.position.y,value:g.position.y}}else{const Y=u+g.position.x*m,q=d+g.position.y*p;N=Y,v=q,F={...F,x:g.position.x,y:g.position.y,value:g.position.y}}break}default:nu(g)}if(N==null||v==null||!Number.isFinite(N)||!Number.isFinite(v))continue;const P=200;if(N<u-P||N>u+m+P||v<d-P||v>d+p+P)continue;const B=((i=S?.offset)==null?void 0:i[0])??0,R=((r=S?.offset)==null?void 0:r[1])??0,C=N+B,I=v+R,O=S?.text??(S!=null&&S.template?Zo(S.template,F,S.decimals):S?(()=>{const Y=g.type==="lineX"?"x={x}":g.type==="lineY"?"y={y}":g.type==="point"?"({x}, {y})":g.type==="text"?g.text:"";return Y.includes("{")?Zo(Y,F,S.decimals):Y})():g.type==="text"?g.text:""),T=typeof O=="string"?O.trim():"";if(T.length===0)continue;const A=Dm(S?.anchor),G=((a=g.style)==null?void 0:a.color)??o.theme.textColor,L=o.theme.fontSize,_=S?.background,$=_?.color!=null?Tm(_.color,_.opacity??1):void 0,U=(()=>{const Y=_?.padding;return typeof Y=="number"&&Number.isFinite(Y)?[Y,Y,Y,Y]:Array.isArray(Y)&&Y.length===4&&Y.every(q=>typeof q=="number"&&Number.isFinite(q))?[Y[0],Y[1],Y[2],Y[3]]:_?[2,4,2,4]:void 0})(),E=typeof _?.borderRadius=="number"&&Number.isFinite(_.borderRadius)?_.borderRadius:void 0,k={x:w+C,y:M+I,...$?{background:{backgroundColor:$,...U?{padding:U}:{},...E!=null?{borderRadius:E}:{}}}:{}},V=e.addLabel(T,k.x,k.y,{fontSize:L,color:G,anchor:A});if(k.background){if(V.style.backgroundColor=k.background.backgroundColor,V.style.display="inline-block",V.style.boxSizing="border-box",k.background.padding){const[Y,q,X,K]=k.background.padding;V.style.padding=`${Y}px ${q}px ${X}px ${K}px`}k.background.borderRadius!=null&&(V.style.borderRadius=`${k.background.borderRadius}px`)}}}function zm(e,t,n,i){return Number.isFinite(i)&&i>0&&Number.isFinite(n)?Math.round(n/i):Number.isFinite(t)&&t>0&&Number.isFinite(e)?Math.round(e/t):Math.round(n*1e6)}const Vc=20,qg=.01,Kg=.2,Ao=4,Zg=8192,_c=4096;function ll(e,t){let n=0,i=He(e);for(;n<i;){const r=n+i>>>1;Pe(e,r)<t?n=r+1:i=r}return n}function Qg(e,t,n){return e>=n.left&&e<=n.right&&t>=n.top&&t<=n.bottom}const ul=e=>Math.min(1,Math.max(0,e)),Jg=e=>{const t=e.trim().match(/^(\d+(?:\.\d+)?)%$/);if(!t)return null;const n=Number(t[1])/100;return Number.isFinite(n)?n:null},Um=e=>{if(typeof e!="string")return"";const t=e.trim();return t.length>0?t:""},Gm=e=>Array.isArray(e),ex=e=>{if(Gm(e)){const n=e[2];return typeof n=="number"&&Number.isFinite(n)?n:null}const t=e.size;return typeof t=="number"&&Number.isFinite(t)?t:null},tx=e=>Gm(e)?e:[e.x,e.y,e.size],nx=(e,t)=>{try{const n=e(t);return typeof n=="number"&&Number.isFinite(n)?n:null}catch{return null}},ix=(e,t)=>{const n=ex(t);if(n!=null)return Math.max(0,n);const i=e.symbolSize;if(typeof i=="number")return Number.isFinite(i)?Math.max(0,i):Ao;if(typeof i=="function"){const r=nx(i,tx(t));return r==null?Ao:Math.max(0,r)}return Ao};function rx(e){const t=new Map,n=new Array(e.length),i=new Array(e.length);let r=0;for(let a=0;a<e.length;a++){const o=Um(e[a].stack);if(i[a]=o,o!==""){const s=t.get(o);if(s!==void 0)n[a]=s;else{const l=r++;t.set(o,l),n[a]=l}}else n[a]=r++}return{clusterIndexBySeries:n,clusterCount:Math.max(1,r),stackIdBySeries:i}}function ax(e){const t=[];for(let i=0;i<e.length;i++){const r=e[i].data,a=He(r);for(let o=0;o<a;o++){const s=Pe(r,o);Number.isFinite(s)&&t.push(s)}}if(t.length<2)return 1;t.sort((i,r)=>i-r);let n=Number.POSITIVE_INFINITY;for(let i=1;i<t.length;i++){const r=t[i]-t[i-1];r>0&&r<n&&(n=r)}return Number.isFinite(n)&&n>0?n:1}function ox(e,t,n){if(Number.isFinite(n)&&n>0){const a=t.scale(0),o=t.scale(0+n),s=Math.abs(o-a);if(Number.isFinite(s)&&s>0)return s}const i=[];for(let a=0;a<e.length;a++){const o=e[a].data,s=He(o);for(let l=0;l<s;l++){const c=Pe(o,l);if(!Number.isFinite(c))continue;const f=t.scale(c);Number.isFinite(f)&&i.push(f)}}if(i.length<2)return 0;i.sort((a,o)=>a-o);let r=Number.POSITIVE_INFINITY;for(let a=1;a<i.length;a++){const o=i[a]-i[a-1];o>0&&o<r&&(r=o)}return Number.isFinite(r)&&r>0?r:0}const sx=e=>{let t,n,i;for(let r=0;r<e.length;r++){const a=e[r];t===void 0&&a.barWidth!==void 0&&(t=a.barWidth),n===void 0&&a.barGap!==void 0&&(n=a.barGap),i===void 0&&a.barCategoryGap!==void 0&&(i=a.barCategoryGap)}return{barWidth:t,barGap:n,barCategoryGap:i}};function Om(e,t){const n=rx(e),i=n.clusterCount,r=ax(e),a=ox(e,t,r),o=sx(e),s=ul(o.barGap??qg),l=ul(o.barCategoryGap??Kg),c=Math.max(0,a*(1-l)),f=i+Math.max(0,i-1)*s,u=f>0?c/f:0;let d=0;const m=o.barWidth;if(typeof m=="number")d=Math.max(0,m),d=Math.min(d,u);else if(typeof m=="string"){const b=Jg(m);d=b==null?0:u*ul(b)}d>0||(d=u);const p=d*s,y=i*d+Math.max(0,i-1)*p;return{categoryStep:r,categoryWidthPx:a,barWidthPx:d,gapPx:p,clusterWidthPx:y,clusterSlots:n}}const cl=e=>{let t=Number.POSITIVE_INFINITY,n=Number.NEGATIVE_INFINITY;for(let i=0;i<e.length;i++){const r=e[i].data,a=He(r);for(let o=0;o<a;o++){const s=yt(r,o);Number.isFinite(s)&&(s<t&&(t=s),s>n&&(n=s))}}return!Number.isFinite(t)||!Number.isFinite(n)||t<=0&&0<=n?0:Math.abs(t)<Math.abs(n)?t:n};function lx(e,t){let n=0;for(let i=0;i<e.length;i++){const r=e[i].data,a=He(r);for(let o=0;o<a;o++){const s=yt(r,o);if(!Number.isFinite(s))continue;const l=t.scale(s);Number.isFinite(l)&&l>n&&(n=l)}}return Math.max(0,n)}function ux(e,t,n){const i=t.invert(n),r=t.invert(0),a=Math.min(i,r),o=Math.max(i,r);let s;!Number.isFinite(a)||!Number.isFinite(o)?s=cl(e):a<=0&&0<=o?s=0:a>0?s=a:o<0?s=o:s=cl(e);let l=t.scale(s);return Number.isFinite(l)||(s=cl(e),l=t.scale(s)),Number.isFinite(l)||(s=0,l=t.scale(0)),{baselineDomain:s,baselinePx:l}}function Qo(e,t,n,i,r,a=Vc,o){var s,l,c;if(!Number.isFinite(t)||!Number.isFinite(n))return null;const f=Number.isFinite(a)?Math.max(0,a):Vc,u=f*f,d=i.invert(t);if(!Number.isFinite(d))return null;const m=S=>{if(!o||o.size===0)return r;const N=e[S],v=N?.yAxis??"y";return o.get(v)??r};let p=-1,y=-1,b=null,w=Number.POSITIVE_INFINITY;const M=[],h=[];for(let S=0;S<e.length;S++){const N=e[S];N?.type==="bar"&&N.visible!==!1&&(M.push(N),h.push(S))}{const S=fs(e,{includeHidden:!1});if(S.size>0){const N=i.invert(t-f),v=i.invert(t+f),F=Number.isFinite(N)&&Number.isFinite(v)?Math.abs(v-N)/2:0;let P=null;for(const B of S.values()){if(B.length===0)continue;const R=m(B[0].seriesIndex).invert(n);if(!Number.isFinite(R))continue;const C=B.map(G=>({seriesIndex:G.seriesIndex,data:jh(G.series)})),I=ds(C),O=e0({layers:C,geometries:I,xTarget:d,yTarget:R,xTolerance:F});if(!O)continue;const T=Um((s=e[O.seriesIndex])==null?void 0:s.stack),A={seriesIndex:O.seriesIndex,dataIndex:O.dataIndex,point:[O.x,O.contributionY],distance:0,highlightY:O.yTop,...T!==""?{stack:T}:{},stackTotal:O.stackTotal};(P===null||A.seriesIndex>P.seriesIndex||A.seriesIndex===P.seriesIndex&&A.dataIndex<P.dataIndex)&&(P=A)}if(P)return P}}if(M.length>0){const S=Om(M,i);if(S.barWidthPx>0&&S.clusterWidthPx>=0){const N=lx(M,r),{baselineDomain:v,baselinePx:F}=ux(M,r,N),{clusterSlots:P,barWidthPx:B,gapPx:R,clusterWidthPx:C,categoryWidthPx:I,categoryStep:O}=S,T=new Map;let A=null;for(let G=0;G<M.length;G++){const L=M[G],_=h[G]??-1;if(_<0)continue;const $=L.data,U=He($),E=P.clusterIndexBySeries[G]??0,k=P.stackIdBySeries[G]??"";for(let V=0;V<U;V++){const Y=Pe($,V),q=yt($,V);if(!Number.isFinite(Y)||!Number.isFinite(q))continue;const X=i.scale(Y);if(!Number.isFinite(X))continue;const K=X-C/2+E*(B+R),te=K+B;let D=v,J=q;if(k!==""){let xe=T.get(k);xe||(xe=new Map,T.set(k,xe));const ge=zm(X,I,Y,O);let ve=xe.get(ge);ve||(ve={posSum:v,negSum:v},xe.set(ge,ve)),q>=0?(D=ve.posSum,J=D+q,ve.posSum=J):(D=ve.negSum,J=D+q,ve.negSum=J)}else D=v,J=q;const se=k!==""?r.scale(D):F,re=r.scale(J);if(!Number.isFinite(se)||!Number.isFinite(re))continue;const H={left:K,right:te,top:Math.min(se,re),bottom:Math.max(se,re)};Qg(t,n,H)&&(A===null||H.top<A.top||H.top===A.top&&_>A.seriesIndex)&&(A={seriesIndex:_,dataIndex:V,top:H.top})}}if(A){const G=(l=e[A.seriesIndex])==null?void 0:l.data;if(G){const L=Pe(G,A.dataIndex),_=yt(G,A.dataIndex),$=Cn(G,A.dataIndex),U=$!==void 0?[L,_,$]:[L,_];return{seriesIndex:A.seriesIndex,dataIndex:A.dataIndex,point:U,distance:0}}}}}for(let S=0;S<e.length;S++){const N=e[S];if(N.type!=="band"||N.visible===!1)continue;const v=N.data,F=xn(v);if(F===0)continue;let P=!0,B=Number.NEGATIVE_INFINITY;for(let C=0;C<F;C++){const I=un(v,C);if(!I||!Number.isFinite(I.x)){P=!1;break}if(I.x<B){P=!1;break}B=I.x}const R=C=>{const I=un(v,C);if(!I||!Number.isFinite(I.x))return;const O=Number.isFinite(I.y)?I.y:Number.NaN,T=Number.isFinite(I.y1)?I.y1:Number.NaN;if(!Number.isFinite(O)&&!Number.isFinite(T))return;const A=Number.isFinite(O)&&Number.isFinite(T)?(O+T)/2:Number.isFinite(O)?O:T,G=i.scale(I.x),L=r.scale(A);if(!Number.isFinite(G)||!Number.isFinite(L))return;const _=G-t,$=L-n,U=_*_+$*$;U>u||(U<w||U===w&&(b===null||S<p||S===p&&C<y))&&(w=U,p=S,y=C,b=[I.x,Number.isFinite(O)?O:A])};if(P){let C=0,I=F;for(;C<I;){const T=C+I>>>1;(((c=un(v,T))==null?void 0:c.x)??Number.NaN)<d?C=T+1:I=T}const O=C;for(let T=O;T<F;T++){const A=un(v,T);if(!A||!Number.isFinite(A.x))continue;const G=i.scale(A.x);if(!Number.isFinite(G))continue;const L=G-t;if(L*L>w&&b!==null)break;R(T)}for(let T=O-1;T>=0;T--){const A=un(v,T);if(!A||!Number.isFinite(A.x))continue;const G=i.scale(A.x);if(!Number.isFinite(G))continue;const L=G-t;if(L*L>w&&b!==null)break;R(T)}}else{let C=-1,I=Number.POSITIVE_INFINITY;for(let O=0;O<F;O++){const T=un(v,O);if(!T||!Number.isFinite(T.x)||!Number.isFinite(T.y)&&!Number.isFinite(T.y1))continue;const A=i.scale(T.x);if(!Number.isFinite(A))continue;const G=Math.abs(A-t);(G<I||G===I&&(C<0||O<C))&&(I=G,C=O)}C>=0&&R(C)}}const x=[],g=[];for(let S=0;S<e.length;S++){const N=e[S];N.type==="pie"||N.type==="candlestick"||N.type==="ohlc"||N.type==="heatmap"||N.type==="band"||N.type==="errorBar"||N.type==="impulse"||N.visible!==!1&&(x.push(N),g.push(S))}for(let S=0;S<x.length;S++){const N=x[S],v=g[S]??-1;if(v<0)continue;const F=N.data,P=He(F);if(P===0)continue;const B=N.type==="scatter"?N:null,R=P>=Zg||Fu(F),C=I=>{const O=Pe(F,I),T=yt(F,I);if(!Number.isFinite(O)||!Number.isFinite(T))return!1;const A=i.scale(O),G=r.scale(T);if(!Number.isFinite(A)||!Number.isFinite(G))return!1;const L=A-t,_=G-n,$=L*L;let U=u;if(B){const k=Cn(F,I),V=ix(B,k!==void 0?[O,T,k]:[O,T]),Y=f+V;U=Y*Y}if($>U)return!0;const E=$+_*_;if($>w)return!0;if(E>U)return!1;if(E<w||E===w&&(b===null||v<p||v===p&&I<y)){w=E,p=v,y=I;const k=Cn(F,I);b=k!==void 0?[O,T,k]:[O,T]}return!1};if(R){const I=ll(F,d),O=B?f+Ao*4:f,T=i.invert(t-O),A=i.invert(t+O);let G=0,L=P;if(Number.isFinite(T)&&Number.isFinite(A)){const $=Math.min(T,A),U=Math.max(T,A);for(G=ll(F,$),L=ll(F,U);L<P&&Pe(F,L)<=U;)L++}G=Math.max(0,Math.min(G,I>0?I-1:0)),L=Math.min(P,Math.max(L,Math.min(P,I+1)));const _=L-G;if(!(_<=0))if(_<=_c){for(let $=I;$<L&&!C($);$++);for(let $=I-1;$>=G&&!C($);$--);}else{const $=Math.max(1,Math.ceil(_/_c));for(let V=G;V<L;V+=$)C(V);I<P&&C(I),I>0&&C(I-1);const U=p===v&&y>=0?y:I,E=Math.max(G,U-$),k=Math.min(L,U+$+1);for(let V=E;V<k;V++)C(V)}}else for(let I=0;I<P;I++)C(I)}return b===null||!Number.isFinite(w)?null:{seriesIndex:p,dataIndex:y,point:b,distance:Math.sqrt(w)}}function cx(){return{grid:null,xAxis:null,yAxes:new Map}}function dx(e){e.grid=null,e.xAxis=null,e.yAxes.clear()}const Yc=(e,t)=>{if(e.length!==t.length)return!1;for(let n=0;n<e.length;n++)if(e[n]!==t[n])return!1;return!0};function fx(e){const{gridArea:t}=e;return{left:t.left,right:t.right,top:t.top,bottom:t.bottom,canvasWidth:t.canvasWidth,canvasHeight:t.canvasHeight,devicePixelRatio:t.devicePixelRatio,horizontalCount:e.horizontalCount,verticalCount:e.verticalCount,horizontalColor:e.horizontalColor,verticalColor:e.verticalColor,show:e.show,horizontalClipYs:e.horizontalClipYs!=null?e.horizontalClipYs.slice():[],verticalClipXs:e.verticalClipXs!=null?e.verticalClipXs.slice():[],xScaleKind:e.xScaleKind??"linear",yScaleKind:e.yScaleKind??"linear",logBase:e.logBase??10}}function mx(e,t){return e==null?!1:e.left===t.left&&e.right===t.right&&e.top===t.top&&e.bottom===t.bottom&&e.canvasWidth===t.canvasWidth&&e.canvasHeight===t.canvasHeight&&e.devicePixelRatio===t.devicePixelRatio&&e.horizontalCount===t.horizontalCount&&e.verticalCount===t.verticalCount&&e.horizontalColor===t.horizontalColor&&e.verticalColor===t.verticalColor&&e.show===t.show&&Yc(e.horizontalClipYs,t.horizontalClipYs)&&Yc(e.verticalClipXs,t.verticalClipXs)&&e.xScaleKind===t.xScaleKind&&e.yScaleKind===t.yScaleKind&&e.logBase===t.logBase}const px=(e,t)=>{if(e.length!==t.length)return!1;for(let n=0;n<e.length;n++)if(e[n]!==t[n])return!1;return!0};function $c(e){const{gridArea:t,scale:n,axisConfig:i}=e,r=e.tickValues!=null&&e.tickValues.length>0?e.tickValues.slice():[],a=typeof n.getDomain=="function"?n.getDomain():{min:Number.NaN,max:Number.NaN},o=n.kind==="log"?n.scale(a.min):n.scale(0),s=n.kind==="log"?n.scale(a.max):n.scale(1);return{orientation:e.orientation,axisId:e.axisId,left:t.left,right:t.right,top:t.top,bottom:t.bottom,canvasWidth:t.canvasWidth,canvasHeight:t.canvasHeight,devicePixelRatio:t.devicePixelRatio,scaleAt0:o,scaleAt1:s,scaleKind:n.kind??"linear",scaleBase:n.base??10,domainMin:a.min,domainMax:a.max,tickCount:e.tickCount,tickValues:r,tickLength:i.tickLength,position:i.position,min:i.min,max:i.max,axisLineColor:e.axisLineColor,axisTickColor:e.axisTickColor}}function Xc(e,t){return e==null?!1:e.orientation===t.orientation&&e.axisId===t.axisId&&e.left===t.left&&e.right===t.right&&e.top===t.top&&e.bottom===t.bottom&&e.canvasWidth===t.canvasWidth&&e.canvasHeight===t.canvasHeight&&e.devicePixelRatio===t.devicePixelRatio&&e.scaleAt0===t.scaleAt0&&e.scaleAt1===t.scaleAt1&&e.scaleKind===t.scaleKind&&e.scaleBase===t.scaleBase&&e.domainMin===t.domainMin&&e.domainMax===t.domainMax&&e.tickCount===t.tickCount&&px(e.tickValues,t.tickValues)&&e.tickLength===t.tickLength&&e.position===t.position&&e.min===t.min&&e.max===t.max&&e.axisLineColor===t.axisLineColor&&e.axisTickColor===t.axisTickColor}const Hc=5,hx=1,yx=4;function gx(e,t){var n,i;const{currentOptions:r,xScale:a,yScales:o,gridArea:s,xTickCount:l,xTickValues:c,yTickValuesByAxis:f,hasCartesianSeries:u,effectivePointer:d,interactionScales:m,seriesForRender:p,withAlpha:y,overlayPrepareMemo:b}=t,w=new Map;for(const C of r.yAxes){const I=C.id,O=o.get(I)??o.values().next().value;if(!O)continue;const T=f?.get(I);if(T!=null&&T.length>0){w.set(I,T);continue}const{min:A,max:G}=O.getDomain();if(C.type==="log")w.set(I,Xo(A,G,C.logBase??10));else{const L=C.tickCount??Hc;w.set(I,$o(A,G,L))}}const M=((n=r.yAxes[0])==null?void 0:n.id)??"y",h=w.get(M)??[],x=o.get(M)??o.values().next().value,g=r.gridLines,S=g.show&&g.horizontal.show,N=g.show&&g.vertical.show,v=[];if(S&&x&&h.length>0)for(let C=0;C<h.length;C++){const I=x.scale(h[C]);Number.isFinite(I)&&v.push(I)}const F=[];if(N&&c!=null&&c.length>0)for(let C=0;C<c.length;C++){const I=a.scale(c[C]);Number.isFinite(I)&&F.push(I)}const P=S?v.length>0?v.length:g.horizontal.count:0,B=N?F.length>0?F.length:g.vertical.count:0,R=fx({gridArea:s,show:g.show,horizontalCount:P,verticalCount:B,horizontalColor:g.horizontal.color,verticalColor:g.vertical.color,horizontalClipYs:v,verticalClipXs:F,xScaleKind:a.kind,yScaleKind:x?.kind??"linear",logBase:x?.kind==="log"?x.base??10:a.kind==="log"?a.base??10:10});if(!(b!=null&&mx(b.grid,R))){const C=I=>{if(P===0&&B===0)I.prepare(s,{lineCount:{horizontal:0,vertical:0}});else if(P>0&&B>0&&g.horizontal.color!==g.vertical.color)I.prepare(s,{lineCount:{horizontal:P,vertical:0},color:g.horizontal.color,horizontalClipYs:v.length>0?v:void 0}),I.prepare(s,{lineCount:{horizontal:0,vertical:B},color:g.vertical.color,verticalClipXs:F.length>0?F:void 0,append:!0});else{const O=P>0?g.horizontal.color:g.vertical.color;I.prepare(s,{lineCount:{horizontal:P,vertical:B},color:O,horizontalClipYs:v.length>0?v:void 0,verticalClipXs:F.length>0?F:void 0})}};C(e.gridRenderer),e.gridRendererSS1&&C(e.gridRendererSS1),b&&(b.grid=R)}if(u){const C=r.theme.axisLineColor,I=r.theme.axisTickColor,O=$c({axisConfig:r.xAxis,scale:a,orientation:"x",axisId:"x",gridArea:s,axisLineColor:C,axisTickColor:I,tickCount:l,tickValues:c});b!=null&&Xc(b.xAxis,O)||(e.xAxisRenderer.prepare(r.xAxis,a,"x",s,C,I,l,c),b&&(b.xAxis=O));const T=new Set;for(const A of r.yAxes){const G=A.id;T.add(G);const L=e.yAxisRenderers.get(G);if(!L)continue;const _=o.get(G)??o.values().next().value,$=w.get(G)??[],U=$.length>0?$.length:A.tickCount??Hc,E=$c({axisConfig:A,scale:_,orientation:"y",axisId:G,gridArea:s,axisLineColor:C,axisTickColor:I,tickCount:U,tickValues:$});b!=null&&Xc(b.yAxes.get(G),E)||(L.prepare(A,_,"y",s,C,I,U,$),b&&b.yAxes.set(G,E))}if(b)for(const A of[...b.yAxes.keys()])T.has(A)||b.yAxes.delete(A)}if(d.hasPointer&&d.isInGrid){const C={showX:!0,showY:d.source!=="sync",color:y(r.theme.axisLineColor,.6),lineWidth:hx};e.crosshairRenderer.prepare(d.x,d.y,s,C),e.crosshairRenderer.setVisible(!0)}else e.crosshairRenderer.setVisible(!1);if(d.source==="mouse"&&d.hasPointer&&d.isInGrid)if(m){const C=t.nearestMatch!==void 0?t.nearestMatch:Qo(p,d.gridX,d.gridY,m.xScale,m.yScales.values().next().value,void 0,m.yScales);if(C){const{x:I,y:O}=Im(C.point),T=typeof C.highlightY=="number"&&Number.isFinite(C.highlightY)?C.highlightY:O,A=m.xScale.scale(I),G=p[C.seriesIndex],L=G?.yAxis||"y",_=(m.yScales.get(L)??m.yScales.values().next().value).scale(T);if(Number.isFinite(A)&&Number.isFinite(_)){const $=s.left+A,U=s.top+_,E=Pm(s),k={centerDeviceX:$*s.devicePixelRatio,centerDeviceY:U*s.devicePixelRatio,devicePixelRatio:s.devicePixelRatio,canvasWidth:s.canvasWidth,canvasHeight:s.canvasHeight,scissor:E},V=((i=r.series[C.seriesIndex])==null?void 0:i.color)??"#888";e.highlightRenderer.prepare(k,V,yx),e.highlightRenderer.setVisible(!0)}else e.highlightRenderer.setVisible(!1)}else e.highlightRenderer.setVisible(!1)}else e.highlightRenderer.setVisible(!1);else e.highlightRenderer.setVisible(!1)}function xx(){return new Map}function dl(e,t,n){const i=He(n),r=e.get(t);if(r&&r.data===n&&r.pointCount===i)return r.filtered;const a=$f(n);return e.set(t,{data:n,pointCount:i,filtered:a}),a}function Wm(e,t){var n,i,r,a,o,s;if(e.length!==t.length)return!0;for(let l=0;l<e.length;l++){const c=e[l],f=t[l];if(c.type!==f.type)return!0;if(c.type==="pie"){const u=c,d=f;if(u.data!==d.data||u.data.length!==d.data.length)return!0}else if(c.type==="heatmap"){const u=c,d=f;if(u.data!==d.data||((n=u.data)==null?void 0:n.z)!==((i=d.data)==null?void 0:i.z)||((r=u.data)==null?void 0:r.columns)!==((a=d.data)==null?void 0:a.columns)||((o=u.data)==null?void 0:o.rows)!==((s=d.data)==null?void 0:s.rows))return!0}else{const u=c,d=f,m=u.rawData??u.data,p=d.rawData??d.data;if(m!==p||typeof u.contentHash=="number"&&typeof d.contentHash=="number"&&u.contentHash!==d.contentHash||Array.isArray(m)&&Array.isArray(p)&&m.length!==p.length)return!0}}return!1}function jc(e){if(!e||typeof e!="object")return!1;const t=e;return t.type==="line"&&t.areaStyle!=null}function bx(e,t){if(e.length!==t.length)return!0;for(let n=0;n<e.length;n++){const i=e[n],r=t[n];if(i.sampling!==r.sampling||i.samplingThreshold!==r.samplingThreshold||(i.connectNulls??!1)!==(r.connectNulls??!1)||jc(i)!==jc(r))return!0}return!1}function vx(e,t){return Wm(e,t)||bx(e,t)}function qc(e,t){if(e.length===t.length&&e.length>0&&e[0]===t[0]){let i=!0;for(let r=1;r<e.length;r++)if(e[r]!==t[r]){i=!1;break}if(i)return t}const n=new Array(e.length);for(let i=0;i<e.length;i++){const r=e[i],a=t[i];if(!a||a.type!==r.type||r.type==="pie"||r.type==="heatmap"){n[i]=r;continue}if(r===a){n[i]=a;continue}const o=a,s=r,l=s.rawBoundsMode!=null&&s.rawBoundsMode!==o.rawBoundsMode,c=r.type==="impulse"&&(typeof s.baseline=="number"?s.baseline:0)!==(typeof o.baseline=="number"?o.baseline:0),f=l||c,u=f?s.rawBounds??o.rawBounds:o.rawBounds??s.rawBounds,d=f?s.rawBoundsMode??o.rawBoundsMode:o.rawBoundsMode??s.rawBoundsMode;n[i]={...r,rawData:o.rawData??s.rawData,rawBounds:u,...d!=null?{rawBoundsMode:d}:{},data:o.data??s.data,...typeof o.contentHash=="number"?{contentHash:o.contentHash}:typeof s.contentHash=="number"?{contentHash:s.contentHash}:{}}}return n}function wx(e){const{prev:t,next:n,runtimeRawDataByIndex:i,runtimeRawBoundsByIndex:r}=e;let a=!1;const o=Math.min(t.length,n.length,r.length);for(let s=0;s<o;s++){const l=n[s],c=t[s];if(l.type!=="impulse"||!c||c.type!=="impulse")continue;const f=typeof l.baseline=="number"&&Number.isFinite(l.baseline)?l.baseline:0,u=typeof c.baseline=="number"&&Number.isFinite(c.baseline)?c.baseline:0;if(f===u)continue;const d=i[s];if(d!=null)r[s]=Vr(d,f);else{const m=l.rawData??l.data;r[s]=Vr(m,f)??l.rawBounds??null}a=!0}return a}function Nx(e,t){const n=Math.min(e.length,t.length);for(let i=0;i<n;i++){const r=e[i],a=t[i];if(!r||!a||r.type==="pie"||a.type==="pie"||r.type==="heatmap"||a.type==="heatmap")continue;const o=r,s=a;if(s.rawBoundsMode!=null&&o.rawBoundsMode!=null&&s.rawBoundsMode!==o.rawBoundsMode)return!0}return!1}const Kc=(e,t)=>{if(e===t)return!0;if(Hn(e)&&Hn(t))return e[0]===t[0]&&e[1]===t[1]&&e[2]===t[2]&&e[3]===t[3]&&e[4]===t[4];if(!Hn(e)&&!Hn(t))return e.timestamp===t.timestamp&&e.open===t.open&&e.close===t.close&&e.low===t.low&&e.high===t.high;const n=Hn(e)?e:[e.timestamp,e.open,e.close,e.low,e.high],i=Hn(t)?t:[t.timestamp,t.open,t.close,t.low,t.high];return n[0]===i[0]&&n[1]===i[1]&&n[2]===i[2]&&n[3]===i[3]&&n[4]===i[4]};function Mx(e){const{series:t,runtimeRawDataByIndex:n,runtimeRawBoundsByIndex:i,extendBounds:r}=e,a=[];let o=!1,s=!1;for(let l=0;l<t.length;l++){const c=t[l];if(!(c.type==="candlestick"||c.type==="ohlc"))continue;const f=c.rawData??c.data;if(f==null||!Array.isArray(f))continue;const u=n[l];if(u===f)continue;if(u==null||!Array.isArray(u)){n[l]=f.slice(),i[l]=r(null,f),o=!0,s=!0,a.push(l);continue}const d=u;if(d.length!==f.length){if(f.length>d.length){for(let b=0;b<d.length;b++)Kc(d[b],f[b])||(d[b]=f[b]);for(let b=d.length;b<f.length;b++)d.push(f[b])}else{d.length=f.length;for(let b=0;b<f.length;b++)d[b]=f[b]}i[l]=r(null,d),o=!0,a.push(l);continue}if(f.length===0)continue;const m=f.length-1,p=f[m],y=d[m];Kc(y,p)||(d[m]=p,i[l]=r(i[l],[p]),o=!0,a.push(l))}return{didMutate:o,didReplaceRef:s,indices:a}}function Zc(e,t,n){const i=Mn(e??n)??Mn(n)??[1,1,1,1],r=t==null?1:hn(t);return[hn(i[0]),hn(i[1]),hn(i[2]),hn(i[3]*r)]}function Sx(e){var t,n,i,r,a,o,s,l,c,f,u,d,m,p;const{annotations:y,xScale:b,yScales:w,plotBounds:M,canvasCssWidth:h,canvasCssHeight:x,theme:g,offsetX:S=0,offsetY:N=0}=e,v=w.values().next().value??b,{leftCss:F,topCss:P,widthCss:B,heightCss:R}=M,C=[],I=[],O=[],T=[],A=[];if(y.length===0||h<=0||x<=0||B<=0||R<=0)return{linesBelow:C,linesAbove:I,markersBelow:O,markersAbove:T,labels:A};for(let G=0;G<y.length;G++){const L=y[G],_=L.layer??"aboveSeries",$=_==="belowSeries"?C:I,U=_==="belowSeries"?O:T,E=(t=L.style)==null?void 0:t.color,k=(n=L.style)==null?void 0:n.opacity,V=typeof((i=L.style)==null?void 0:i.lineWidth)=="number"&&Number.isFinite(L.style.lineWidth)?Math.max(0,L.style.lineWidth):1,Y=(r=L.style)==null?void 0:r.lineDash,q=Zc(E,k,g.textColor);switch(L.type){case"lineX":{const Ne=b.scale(L.x),ae=ti(Ne,h);if(!Number.isFinite(ae))break;$.push({axis:"vertical",positionCssPx:ae,lineWidth:V,lineDash:Y,rgba:q});break}case"lineY":{const Ne=v.scale(L.y),ae=ci(Ne,x);if(!Number.isFinite(ae))break;$.push({axis:"horizontal",positionCssPx:ae,lineWidth:V,lineDash:Y,rgba:q});break}case"point":{const Ne=b.scale(L.x),ae=v.scale(L.y),ie=ti(Ne,h),Fe=ci(ae,x);if(!Number.isFinite(ie)||!Number.isFinite(Fe))break;const Ue=typeof((a=L.marker)==null?void 0:a.size)=="number"&&Number.isFinite(L.marker.size)?Math.max(1,L.marker.size):6,Oe=((s=(o=L.marker)==null?void 0:o.style)==null?void 0:s.color)??((l=L.style)==null?void 0:l.color),lt=((f=(c=L.marker)==null?void 0:c.style)==null?void 0:f.opacity)??((u=L.style)==null?void 0:u.opacity),Me=Zc(Oe,lt,g.textColor);U.push({xCssPx:ie,yCssPx:Fe,sizeCssPx:Ue,fillRgba:Me});break}case"text":break;case"bandX":{const Ne=ti(b.scale(L.from),h),ae=ti(b.scale(L.to),h);if(!Number.isFinite(Ne)||!Number.isFinite(ae))break;const ie=Math.abs(ae-Ne);if(!(ie>0))break;$.push({axis:"vertical",positionCssPx:(Ne+ae)/2,lineWidth:ie,lineDash:void 0,rgba:q});break}default:nu(L)}if(L.type==="bandX")continue;const X=L.label;if(!(X!=null||L.type==="text"))continue;let K=null,te=null,D={name:L.id??""};switch(L.type){case"lineX":{const Ne=b.scale(L.x);K=ti(Ne,h),te=P,D={...D,x:L.x,value:L.x};break}case"lineY":{const Ne=v.scale(L.y),ae=ci(Ne,x);K=F,te=ae-8,D={...D,y:L.y,value:L.y};break}case"point":{const Ne=b.scale(L.x),ae=v.scale(L.y),ie=ti(Ne,h),Fe=ci(ae,x);K=ie,te=Fe,D={...D,x:L.x,y:L.y,value:L.y};break}case"text":{if(L.position.space==="data"){const Ne=b.scale(L.position.x),ae=v.scale(L.position.y),ie=ti(Ne,h),Fe=ci(ae,x);K=ie,te=Fe,D={...D,x:L.position.x,y:L.position.y,value:L.position.y}}else{const Ne=F+L.position.x*B,ae=P+L.position.y*R;K=Ne,te=ae,D={...D,x:L.position.x,y:L.position.y,value:L.position.y}}break}default:nu(L)}if(K==null||te==null||!Number.isFinite(K)||!Number.isFinite(te))continue;const J=200;if(K<M.leftCss-J||K>M.leftCss+M.widthCss+J||te<M.topCss-J||te>M.topCss+M.heightCss+J)continue;const se=((d=X?.offset)==null?void 0:d[0])??0,re=((m=X?.offset)==null?void 0:m[1])??0,H=K+se,xe=te+re,ge=X?.text??(X!=null&&X.template?Zo(X.template,D,X.decimals):X?(()=>{const Ne=L.type==="lineX"?"x={x}":L.type==="lineY"?"y={y}":L.type==="point"?"({x}, {y})":L.type==="text"?L.text:"";return Ne.includes("{")?Zo(Ne,D,X.decimals):Ne})():L.type==="text"?L.text:""),ve=typeof ge=="string"?ge.trim():"";if(ve.length===0)continue;const Ce=Dm(X?.anchor),ze=((p=L.style)==null?void 0:p.color)??g.textColor,Se=g.fontSize,we=X?.background,de=we?.color!=null?Tm(we.color,we.opacity??1):void 0,Ae=(()=>{const Ne=we?.padding;return typeof Ne=="number"&&Number.isFinite(Ne)?[Ne,Ne,Ne,Ne]:Array.isArray(Ne)&&Ne.length===4&&Ne.every(ae=>typeof ae=="number"&&Number.isFinite(ae))?[Ne[0],Ne[1],Ne[2],Ne[3]]:we?[2,4,2,4]:void 0})(),Ge=typeof we?.borderRadius=="number"&&Number.isFinite(we.borderRadius)?we.borderRadius:void 0,me={text:ve,x:S+H,y:N+xe,anchor:Ce,color:ze,fontSize:Se,...de?{background:{backgroundColor:de,...Ae?{padding:Ae}:{},...Ge!=null?{borderRadius:Ge}:{}}}:{}};A.push(me)}return{linesBelow:C,linesAbove:I,markersBelow:O,markersAbove:T,labels:A}}function jr(e){return e.appendedThisFrame?"rangedAppend":e.needsGrowth?"growWithGpuCopy":e.geometryCacheHit&&e.residency.lastRef===e.dataRef?"skip":e.yOnlyRewrite?"yOnlyRewrite":"fullRewrite"}function Qa(e){const{data:t,dataStore:n,seriesIndex:i,xAxisType:r}=e;if(r!=="time")return{packingXOffset:0,xOffset:0};if(vn(t)){const l=t.xOffset;return{packingXOffset:l,xOffset:l}}const a=(()=>{const l=He(t);for(let c=0;c<l;c++){const f=Pe(t,c);if(Number.isFinite(f))return f}return 0})();let o=null;try{o=n.getSeriesXOffset(i)}catch{o=null}const s=o??a;return{packingXOffset:s,xOffset:o??s}}function Fx(e,t,n){return n!=null&&n.hasStackGeometry||n?.stepMode!=null?!1:Da(e,t)}function Cx(){return{fingerprint:null,byIndex:null,refIds:new WeakMap,nextRefId:1}}function Rr(e){e.fingerprint=null,e.byIndex=null}function Ax(e,t,n){const i=[String(e.length)];for(let r=0;r<e.length;r++){const a=e[r];if(!$r(a)){i.push(`${r}:-`);continue}const o=ka(a.stack),s=a.yAxis??"y",l=!!a.connectNulls,c=a.visible!==!1,f=t[r];let u="0";if(f!=null&&typeof f=="object"){let m=n.refIds.get(f);m==null&&(m=n.nextRefId++,n.refIds.set(f,m)),u=String(m)}const d=f!=null?He(f):0;i.push(`${r}:${o}|${s}|${u}|${d}|${l?1:0}|${c?1:0}`)}return i.join(";")}function Ix(e,t,n){const i=e,r=Hf(i);return i.connectNulls?n(t,r):r}function Px(e,t,n){const i=fs(e,{includeHidden:!1});if(i.size===0)return Rr(t),new Map;const r=new Array(e.length).fill(null);for(let s=0;s<e.length;s++){const l=e[s];!$r(l)||l.visible===!1||(r[s]=Ix(l,s,n))}const a=Ax(e,r,t);if(t.byIndex&&t.fingerprint===a)return t.byIndex;const o=new Map;for(const s of i.values()){const l=s.map(f=>({seriesIndex:f.seriesIndex,data:r[f.seriesIndex]??f.series.data??[]})),c=ds(l);for(let f=0;f<c.length;f++){const u=c[f],d=l[f].data,m=He(d),p=new Float64Array(m),y=new Float64Array(m);for(let b=0;b<m;b++)p[b]=Pe(d,b),y[b]=u.yTop[b];o.set(u.seriesIndex,{...u,strokeData:{x:p,y},packData:d})}}return t.fingerprint=a,t.byIndex=o,o}function Bx(){return{byIndex:new Map}}function ra(e){e.byIndex.clear()}function Qc(e,t,n,i,r){const a=e?.byIndex.get(t);if(a&&a.source===n&&a.mode===i&&a.connectNulls===r&&a.poly&&a.cartesian)return{poly:a.poly,cartesian:a.cartesian};const o=g0(n,i),s=b0(o);return e&&e.byIndex.set(t,{source:n,mode:i,connectNulls:r,poly:o,cartesian:s}),{poly:o,cartesian:s}}function Jc(e,t,n,i,r,a,o){const s=e?.byIndex.get(t);if(s&&s.source===n&&s.mode===a&&s.connectNulls===o&&s.stackYBottom===i&&s.stackYTop===r&&s.stacked&&s.stackedPack)return{stacked:s.stacked,stackedPack:s.stackedPack,strokeData:s.stackedPack};const l=x0(n,i,r,a),c={x:l.x,y:l.yTop};return e&&e.byIndex.set(t,{source:n,mode:a,connectNulls:o,poly:{x:l.x,y:l.yTop},cartesian:c,stacked:l,stackedPack:c,stackYBottom:i,stackYTop:r}),{stacked:l,stackedPack:c,strokeData:c}}const ed=new Set;function kx(e){ed.has(e)||(ed.add(e),console.warn(`ChartGPU: line series ${e} is GPU-decimation eligible but decimationComputes[${e}] is missing; drawing raw undecimated stroke. Ensure ensureRendererPoolsForSeries sizes the decimation pool for lttb/min/max sampling.`))}function ps(e){return e.type==="area"||e.type==="line"&&!!e.areaStyle}function Rx(e,t){var n,i,r,a,o;const{currentOptions:s,seriesForRender:l,xScale:c,yScales:f,gridArea:u,dataStore:d,appendedGpuThisFrame:m,gpuSeriesKindByIndex:p,visibleXDomain:y,introPhase:b,introProgress01:w,withAlpha:M,maxRadiusCss:h,lastSetSeriesCache:x,filterGapsCache:g,stackedMountainCache:S,stepExpandCache:N}=t,v=U=>{const E=U.yAxis||"y";return f.get(E)??f.values().next().value},F=(U,E,k)=>{if(vn(E))return;const V=k?.xOffset??0,Y=x.get(U);if(jr({residency:{kind:"dataStore",gpuBuffer:null,pointCount:0,contentVersion:0,lastRef:Y?.data??null},dataRef:E,geometryCacheHit:!!(Y&&Y.data===E&&Y.xOffset===V),appendedThisFrame:!1,needsGrowth:!1})!=="skip"){if(gn(E))try{if(d.isSeriesRingMode(U)){x.set(U,{data:E,xOffset:V});return}}catch{}d.setSeries(U,E,{...k,skipContentHash:!0}),x.set(U,{data:E,xOffset:V})}},P=(U,E)=>{const k=U.baseline;if(k!==void 0&&Number.isFinite(k))return k;const V=U.yAxis||"y",Y=s.yAxes.find(X=>X.id===V)??s.yAxes[0],q=Y?.min;if(q!==void 0&&Number.isFinite(q))return q;if(E.kind!=="log")return 0},B=[],R=b==="running"?hn(w):1,C=((n=s.performance)==null?void 0:n.lod)==="strict",I=Number.isFinite(u.devicePixelRatio)&&u.devicePixelRatio>0?u.devicePixelRatio:1,O=Math.max(1,Math.floor(u.canvasWidth-(u.left+u.right)*I)),T={plotWidthDevicePx:O,forceStandardDraw:C};let A=0;for(let U=0;U<l.length;U++){const E=l[U];E.type==="line"&&E.visible!==!1&&A++}const G=A===0,L=Px(l,S,(U,E)=>dl(g,U,E));for(let U=0;U<l.length;U++){const E=l[U];switch(E.type){case"area":{const k=P(E,v(E)),V=L.get(U),Y=Wo(E.step),q=E.sampling==="none"?E.rawData??E.data:E.data,X=E.connectNulls?dl(g,U,q):q;if(V){if(Y){const{stacked:H,stackedPack:xe}=Jc(N,U,V.packData,V.yBottom,V.yTop,Y,!!E.connectNulls);e.areaRenderers[U].prepare(E,xe,c,v(E),0,void 0,void 0,0,{yBottom:H.yBottom,yTop:H.yTop},T)}else e.areaRenderers[U].prepare(E,V.packData,c,v(E),0,void 0,void 0,0,{yBottom:V.yBottom,yTop:V.yTop},T);p[U]="other";break}if(Y){const{cartesian:H}=Qc(N,U,X,Y,!!E.connectNulls);e.areaRenderers[U].prepare(E,H,c,v(E),k,void 0,void 0,0,void 0,T),p[U]="other";break}const{packingXOffset:K,xOffset:te}=Qa({data:X,dataStore:d,seriesIndex:U,xAxisType:s.xAxis.type}),D=!!E.connectNulls;(!m.has(U)||D)&&F(U,X,{xOffset:K});const J=d.getSeriesBuffer(U),se=D?{start:0,capacity:0}:d.getSeriesRingLayout(U),re=He(X);se.capacity===0||se.start===0?e.areaRenderers[U].prepare(E,X,c,v(E),k,J,D?re:d.getSeriesPointCount(U),te,void 0,T):e.areaRenderers[U].prepare(E,X,c,v(E),k,void 0,void 0,0,void 0,T),D?p[U]="other":E.sampling==="none"?p[U]="fullRawLine":p[U]="other";break}case"line":{const k=L.get(U),V=E.rawData,Y=Wo(E.step),q=C||Y!=null,X=Fx(E,V,{hasStackGeometry:!!k,stepMode:Y});if(k&&E.areaStyle){let ze=k.strokeData,Se=k.packData,we=k.yBottom,de=k.yTop;if(Y){const{stacked:Fe,strokeData:Ue,stackedPack:Oe}=Jc(N,U,Se,we,de,Y,!!E.connectNulls);ze=Ue,Se=Oe,we=Fe.yBottom,de=Fe.yTop}const{packingXOffset:Ae,xOffset:Ge}=Qa({data:ze,dataStore:d,seriesIndex:U,xAxisType:s.xAxis.type});m.has(U)||F(U,ze,{xOffset:Ae});const me=d.getSeriesBuffer(U),Ne={...E,data:ze};e.lineRenderers[U].prepare(Ne,me,c,v(E),Ge,u.devicePixelRatio,u.canvasWidth,u.canvasHeight,void 0,A,d.getSeriesRingLayout(U),q,O);const ae=v(E),ie={type:"area",name:E.name,rawData:Se,data:Se,color:E.areaStyle.color,areaStyle:E.areaStyle,sampling:E.sampling,samplingThreshold:E.samplingThreshold,connectNulls:E.connectNulls,yAxis:E.yAxis??"y",rawBounds:E.rawBounds,stack:E.stack};e.areaRenderers[U].prepare(ie,Se,c,ae,0,void 0,void 0,0,{yBottom:we,yTop:de},T),p[U]="other";break}if(X){const{packingXOffset:ze,xOffset:Se}=Qa({data:V,dataStore:d,seriesIndex:U,xAxisType:s.xAxis.type});m.has(U)||F(U,V,{xOffset:ze});const we=d.getSeriesBuffer(U),de=d.getSeriesPointCount(U),Ae=Math.max(1e-6,u.devicePixelRatio||1),Ge=Math.max(1,u.canvasWidth/Ae-u.left-u.right),me=Math.max(1,Math.floor(Ge*Ae)),Ne=Math.max(128,me*2),ae=Number.isFinite(E.samplingThreshold)?Math.max(2,E.samplingThreshold|0):Math.max(2,Ne),ie=Math.min(ae,Ne,Math.max(2,de)),Fe=d.getSeriesRingLayout(U),Ue=E.rawBounds,Oe=Ue!=null&&Number.isFinite(Ue.xMin)&&Number.isFinite(Ue.xMax)&&y.min<=Ue.xMin&&y.max>=Ue.xMax,lt=V==null||Oe?{start:0,end:de}:Ec(V,y.min,y.max),Me=Ry(E.sampling);let je=we,Ye=de;if(de<=ie||Me===null)e.lineRenderers[U].prepare(E,we,c,v(E),Se,u.devicePixelRatio,u.canvasWidth,u.canvasHeight,de,A,Fe,q,O),p[U]="gpuDecimationRaw";else{const rt=e.decimationComputes[U];if(!rt){kx(U),e.lineRenderers[U].prepare(E,we,c,v(E),Se,u.devicePixelRatio,u.canvasWidth,u.canvasHeight,de,A,Fe,q,O),p[U]="gpuDecimationRaw";break}const Nt=rt.prepare({algorithm:Me,rawBuffer:we,rawPointCount:de,visibleStart:lt.start,visibleEnd:lt.end,targetBuckets:ie,contentVersion:d.getSeriesContentHash(U),ringStart:Fe.start,ringCapacity:Fe.capacity}),gt=rt.getOutputBuffer();je=gt,Ye=Nt,e.lineRenderers[U].prepare(E,gt,c,v(E),Se,u.devicePixelRatio,u.canvasWidth,u.canvasHeight,Nt,A,void 0,q,O,de),p[U]="gpuDecimationRaw"}if(E.areaStyle){const rt=v(E),Nt=P(E,rt),gt={type:"area",name:E.name,rawData:V,data:E.data??V,color:E.areaStyle.color,areaStyle:E.areaStyle,sampling:E.sampling,samplingThreshold:E.samplingThreshold,connectNulls:E.connectNulls,yAxis:E.yAxis??"y",rawBounds:E.rawBounds},ut=je!==we,zt=Fe.capacity===0||Fe.start===0;ut||zt?e.areaRenderers[U].prepare(gt,gt.data,c,rt,Nt,je,Ye,Se,void 0,T):e.areaRenderers[U].prepare(gt,gt.data,c,rt,Nt,void 0,void 0,0,void 0,T)}break}const K=E.sampling==="none"?E.rawData??E.data:E.data,te=!!E.connectNulls,D=te?dl(g,U,K):K,J=te||Y!=null,se=Y?Qc(N,U,D,Y,te).cartesian:D,{packingXOffset:re,xOffset:H}=Qa({data:se,dataStore:d,seriesIndex:U,xAxisType:s.xAxis.type});(!m.has(U)||J)&&F(U,se,{xOffset:re});const xe=d.getSeriesBuffer(U),ge=se!==E.data?{...E,data:se}:E,ve=J?{start:0,capacity:0}:d.getSeriesRingLayout(U),Ce=He(se);if(e.lineRenderers[U].prepare(ge,xe,c,v(E),H,u.devicePixelRatio,u.canvasWidth,u.canvasHeight,J?Ce:void 0,A,ve,q,O),J?p[U]="other":E.sampling==="none"?p[U]="fullRawLine":p[U]="other",E.areaStyle){const ze=v(E),Se=P(E,ze),we={type:"area",name:E.name,rawData:E.data,data:se,color:E.areaStyle.color,areaStyle:E.areaStyle,sampling:E.sampling,samplingThreshold:E.samplingThreshold,connectNulls:E.connectNulls,yAxis:E.yAxis??"y",rawBounds:E.rawBounds},de=J?{start:0,capacity:0}:d.getSeriesRingLayout(U);de.capacity===0||de.start===0?e.areaRenderers[U].prepare(we,we.data,c,ze,Se,xe,J?Ce:d.getSeriesPointCount(U),H,void 0,T):e.areaRenderers[U].prepare(we,we.data,c,ze,Se,void 0,void 0,0,void 0,T)}break}case"bar":{B.push(E);break}case"scatter":{if(E.mode==="density"){const k=E.rawData??E.data,V=Ec(k,y.min,y.max);m.has(U)||F(U,k);const Y=d.getSeriesBuffer(U),q=d.getSeriesPointCount(U);let X=0;try{X=d.getSeriesContentHash(U)}catch{X=0}e.scatterDensityRenderers[U].prepare(E,Y,q,V.start,V.end,c,v(E),u,E.rawBounds,X),p[U]="other"}else{const k=R<1?{...E,color:M(E.color,R)}:E;e.scatterRenderers[U].prepare(k,E.data,c,v(E),u,C,G)}break}case"pie":{if(R<1&&h>0){const k=Bm(E.radius,h),V=Math.max(0,k.inner)*R,Y=Math.max(V,k.outer)*R,q={...E,radius:[V,Y]};e.pieRenderers[U].prepare(q,u);break}e.pieRenderers[U].prepare(E,u);break}case"heatmap":{const k=E;(i=e.heatmapRenderers[U])==null||i.prepare(k,c,v(E),u,R<1?{opacityOverride:R}:void 0),p[U]="other";break}case"band":{const k=E,V=k.data,Y=Math.max(1e-6,u.devicePixelRatio||1);(r=e.bandRenderers[U])==null||r.prepare(k,V,c,v(E),Y,u.canvasWidth,u.canvasHeight),p[U]="other";break}case"candlestick":{e.candlestickRenderers[U].prepare(E,E.data,c,v(E),u,s.theme.backgroundColor);break}case"ohlc":{const k=E;e.ohlcRenderers[U].prepare(k,k.data,c,v(E),u);break}case"errorBar":{const k=E;(a=e.errorBarRenderers[U])==null||a.prepare(k,k.data,c,v(E),u),p[U]="other";break}case"impulse":{const k=E;(o=e.impulseRenderers[U])==null||o.prepare(k,k.data,c,v(E),u),p[U]="other";break}case"pointCloud3d":case"surface3d":break;default:{const k=E;throw new Error(`Unhandled series type: ${k.type}`)}}}const _=l.map((U,E)=>({series:U,originalIndex:E})).filter(({series:U})=>U.visible!==!1),$=B.filter(U=>U.visible!==!1);return{visibleSeriesForRender:_,barSeriesConfigs:B,visibleBarSeriesConfigs:$}}function Ex(e,t,n){for(let i=0;i<t.length;i++){const r=t[i];r.visible!==!1&&r.type==="scatter"&&r.mode==="density"&&e.scatterDensityRenderers[i].encodeCompute(n)}}function Tx(e,t,n){if(e.decimationComputes.length===0)return;let i=null;for(let r=0;r<t.length;r++){const a=t[r];if(a.visible===!1||a.type!=="line")continue;const o=e.decimationComputes[r];o!=null&&o.needsEncode()&&(i==null&&(i=n.beginComputePass({label:"decimationCompute/batchPass"})),o.encodeCompute(n,i))}i?.end()}function Dx(e,t,n,i){var r,a,o,s,l,c,f;const{hasCartesianSeries:u,gridArea:d,mainPass:m,plotScissor:p,introPhase:y,introProgress01:b,referenceLineBelowCount:w,markerBelowCount:M}=n,{visibleSeriesForRender:h}=i,x=y==="running"?hn(b):1;for(let g=0;g<h.length;g++){const{series:S,originalIndex:N}=h[g];S.type==="pie"&&e.pieRenderers[N].render(m)}if(u&&p.w>0&&p.h>0&&(w>0||M>0)&&(m.setScissorRect(p.x,p.y,p.w,p.h),w>0&&t.referenceLineRenderer.render(m,0,w),M>0&&t.annotationMarkerRenderer.render(m,0,M),m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)),p.w>0&&p.h>0){let g=!1;for(let S=0;S<h.length;S++)if(h[S].series.type==="heatmap"){g=!0;break}if(g){m.setScissorRect(p.x,p.y,p.w,p.h);for(let S=0;S<h.length;S++){const{series:N,originalIndex:v}=h[S];N.type==="heatmap"&&((r=e.heatmapRenderers[v])==null||r.render(m))}m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}}if(p.w>0&&p.h>0){let g=!1;for(let S=0;S<h.length;S++)if(h[S].series.type==="band"){g=!0;break}if(g){m.setScissorRect(p.x,p.y,p.w,p.h);for(let S=0;S<h.length;S++){const{series:N,originalIndex:v}=h[S];if(N.type==="band")if(x<1){const F=ii(Math.floor(p.w*x),0,p.w);F>0&&p.h>0&&(m.setScissorRect(p.x,p.y,F,p.h),(a=e.bandRenderers[v])==null||a.render(m),m.setScissorRect(p.x,p.y,p.w,p.h))}else(o=e.bandRenderers[v])==null||o.render(m)}m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}}if(p.w>0&&p.h>0){let g=!1;for(let S=0;S<h.length;S++)if(h[S].series.type==="errorBar"){g=!0;break}if(g){m.setScissorRect(p.x,p.y,p.w,p.h);for(let S=0;S<h.length;S++){const{series:N,originalIndex:v}=h[S];N.type==="errorBar"&&((s=e.errorBarRenderers[v])==null||s.render(m))}m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}}if(p.w>0&&p.h>0){let g=!1;for(let S=0;S<h.length;S++)if(h[S].series.type==="impulse"){g=!0;break}if(g){m.setScissorRect(p.x,p.y,p.w,p.h);for(let S=0;S<h.length;S++){const{series:N,originalIndex:v}=h[S];N.type==="impulse"&&((l=e.impulseRenderers[v])==null||l.render(m))}m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}}for(let g=0;g<h.length;g++){const{series:S,originalIndex:N}=h[g];if(ps(S))if(x<1){const v=ii(Math.floor(p.w*x),0,p.w);v>0&&p.h>0&&(m.setScissorRect(p.x,p.y,v,p.h),e.areaRenderers[N].render(m),m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight))}else m.setScissorRect(p.x,p.y,p.w,p.h),e.areaRenderers[N].render(m),m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}p.w>0&&p.h>0&&(m.setScissorRect(p.x,p.y,p.w,p.h),e.barRenderer.render(m),m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight));for(let g=0;g<h.length;g++){const{series:S,originalIndex:N}=h[g];S.type==="candlestick"?e.candlestickRenderers[N].render(m):S.type==="ohlc"&&e.ohlcRenderers[N].render(m)}for(let g=0;g<h.length;g++){const{series:S,originalIndex:N}=h[g];S.type==="scatter"&&(S.mode==="density"?e.scatterDensityRenderers[N].render(m):e.scatterRenderers[N].render(m))}if(x<1){const g=ii(Math.floor(p.w*x),0,p.w);if(g>0&&p.h>0){m.setScissorRect(p.x,p.y,g,p.h);for(let S=0;S<h.length;S++){const{series:N,originalIndex:v}=h[S];N.type==="line"&&((c=e.lineRenderers[v])==null||c.render(m))}m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}}else if(p.w>0&&p.h>0){m.setScissorRect(p.x,p.y,p.w,p.h);for(let g=0;g<h.length;g++){const{series:S,originalIndex:N}=h[g];S.type==="line"&&((f=e.lineRenderers[N])==null||f.render(m))}m.setScissorRect(0,0,d.canvasWidth,d.canvasHeight)}}function zx(e,t){const{visibleSeriesForRender:n}=t;for(let i=0;i<n.length;i++){const{series:r,originalIndex:a}=n[i];if(r.type!=="line")continue;const o=e.lineRenderers[a];if(o!=null&&o.isDenseHairline())return!0}return!1}function Ux(e,t){var n;const{visibleSeriesForRender:i}=t;for(let r=0;r<i.length;r++){const{series:a,originalIndex:o}=i[r];if(!ps(a))continue;const s=e.areaRenderers[o];if((n=s?.isDenseDeferred)!=null&&n.call(s))return!0}return!1}function Gx(e,t){var n;const{visibleSeriesForRender:i}=t;for(let r=0;r<i.length;r++){const{series:a,originalIndex:o}=i[r],s=a.type;if(s==="pie"||s==="heatmap"||s==="band"||s==="errorBar"||s==="impulse"||s==="bar"||s==="candlestick"||s==="ohlc")return!0;if(s==="scatter"){if(a.mode==="density")return!0;const l=e.scatterRenderers[o];if(!(l!=null&&l.isDenseDeferred()))return!0;continue}if(ps(a)){const l=e.areaRenderers[o];if(!((n=l?.isDenseDeferred)!=null&&n.call(l)))return!0;if(a.type==="area")continue}if(s==="line"){const l=e.lineRenderers[o];if(!(l!=null&&l.isDenseHairline()))return!0;continue}if(s!=="area")return!0}return!1}function Ox(e,t){const{visibleSeriesForRender:n}=t;for(let i=0;i<n.length;i++){const{series:r,originalIndex:a}=n[i];if(r.type!=="scatter"||r.mode==="density")continue;const o=e.scatterRenderers[a];if(o!=null&&o.isDenseDeferred())return!0}return!1}function td(e,t,n){const{gridArea:i,densePass:r,plotScissor:a,introPhase:o,introProgress01:s}=t,{visibleSeriesForRender:l}=n,c=o==="running"?hn(s):1,f=u=>{var d;for(let m=0;m<l.length;m++){const{series:p,originalIndex:y}=l[m];if(!ps(p))continue;const b=e.areaRenderers[y];(d=b?.isDenseDeferred)!=null&&d.call(b)&&b.renderDense(u)}};if(c<1){const u=ii(Math.floor(a.w*c),0,a.w);u>0&&a.h>0&&(r.setScissorRect(a.x,a.y,u,a.h),f(r),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}else a.w>0&&a.h>0&&(r.setScissorRect(a.x,a.y,a.w,a.h),f(r),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}function nd(e,t,n){const{gridArea:i,hairlinePass:r,plotScissor:a,introPhase:o,introProgress01:s}=t,{visibleSeriesForRender:l}=n,c=o==="running"?hn(s):1,f=u=>{let d=!1;for(let m=0;m<l.length;m++){const{series:p,originalIndex:y}=l[m];if(p.type!=="line")continue;const b=e.lineRenderers[y];b!=null&&b.isDenseHairline()&&(d||(b.bindHairlinePipeline(u),d=!0),b.renderHairline(u,{skipSetPipeline:!0}))}};if(c<1){const u=ii(Math.floor(a.w*c),0,a.w);u>0&&a.h>0&&(r.setScissorRect(a.x,a.y,u,a.h),f(r),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}else a.w>0&&a.h>0&&(r.setScissorRect(a.x,a.y,a.w,a.h),f(r),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}function id(e,t,n){const{gridArea:i,densePass:r,plotScissor:a,introPhase:o,introProgress01:s}=t,{visibleSeriesForRender:l}=n,c=o==="running"?hn(s):1,f=u=>{for(let d=0;d<l.length;d++){const{series:m,originalIndex:p}=l[d];if(m.type!=="scatter"||m.mode==="density")continue;const y=e.scatterRenderers[p];y!=null&&y.isDenseDeferred()&&y.renderDense(u)}};if(c<1){const u=ii(Math.floor(a.w*c),0,a.w);u>0&&a.h>0&&(r.setScissorRect(a.x,a.y,u,a.h),f(r),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}else a.w>0&&a.h>0&&(r.setScissorRect(a.x,a.y,a.w,a.h),f(r),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}function rd(e,t){const{hasCartesianSeries:n,gridArea:i,overlayPass:r,plotScissor:a,referenceLineAboveCount:o,markerAboveCount:s}=t;n&&a.w>0&&a.h>0&&(o>0||s>0)&&(r.setScissorRect(a.x,a.y,a.w,a.h),o>0&&e.referenceLineRendererMsaa.render(r,0,o),s>0&&e.annotationMarkerRendererMsaa.render(r,0,s),r.setScissorRect(0,0,i.canvasWidth,i.canvasHeight))}function Wx(e){return e?["main","denseHairline","annotationOverlay"]:["main","annotationOverlay"]}function Lx(e){return!e.needsPostResolveDensePass}function Vx(e){const t=e.msaaSampleCount>1&&(e.hasDenseHairline||!!e.hasDenseScatter||!!e.hasDenseArea),n=Wx(t),i=Lx({needsPostResolveDensePass:t}),r=i&&e.msaaSampleCount===1;return{passOrder:n,needsDenseHairlinePass:t,useDirectSwapchainResolve:i,useSwapchainAsMainView:r,needResolveAndOverlay:!i,needMainColor:!r}}function _x(e,t,n){Ex(e,t,n),Tx(e,t,n)}function ad(e,t,n,i){Dx(e,t,n,i)}function Yx(e){return e.passOrder.includes("denseHairline")}function $x(e){return e.passOrder.includes("annotationOverlay")&&!e.useDirectSwapchainResolve}const Jo=`// grid.wgsl
// Minimal grid line shader:
// - Vertex input: vec2<f32> position in clip-space coordinates
// - Uniforms: identity transform + solid RGBA color

struct VSUniforms {
  transform: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct FSUniforms {
  color: vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms: FSUniforms;

struct VSIn {
  @location(0) position: vec2<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
};

@vertex
fn vsMain(in: VSIn) -> VSOut {
  var out: VSOut;
  out.clipPosition = vsUniforms.transform * vec4<f32>(in.position, 0.0, 1.0);
  return out;
}

@fragment
fn fsMain() -> @location(0) vec4<f32> {
  return fsUniforms.color;
}
`,Xx="vsMain",Hx="fsMain",jx=e=>Number.isInteger(e)&&e>0&&(e&e-1)===0,qx=(e,t)=>{if(!Number.isFinite(e)||e<0)throw new Error(`alignTo(value): value must be a finite non-negative number. Received: ${String(e)}`);if(!jx(t))throw new Error(`alignTo(alignment): alignment must be a positive power of two. Received: ${String(t)}`);return Math.floor(e)+t-1&~(t-1)},od=(e,t,n)=>{if(n&&n.device!==e)throw new Error("getStageModule(pipelineCache): cache.device must match the provided GPUDevice.");return"module"in t?{module:t.module,entryPoint:t.entryPoint||"",constants:t.constants}:{module:es(e,t.code,t.label,n),entryPoint:t.entryPoint||"",constants:t.constants}};function es(e,t,n,i){if(typeof t!="string"||t.length===0)throw new Error("createShaderModule(code): WGSL code must be a non-empty string.");if(i){if(i.device!==e)throw new Error("createShaderModule(pipelineCache): cache.device must match the provided GPUDevice.");return i.getOrCreateShaderModule(t,n)}return e.createShaderModule({code:t,label:n})}function Nn(e,t,n){if(n&&n.device!==e)throw new Error("createRenderPipeline(pipelineCache): cache.device must match the provided GPUDevice.");const i=od(e,t.vertex,n),r=i.entryPoint||Xx;let a;if(t.fragment){const f=od(e,t.fragment,n),u=f.entryPoint||Hx;let d;if(t.fragment.targets)d=[...t.fragment.targets];else{const m=t.fragment.formats;if(!m)throw new Error("createRenderPipeline(fragment): provide either `fragment.targets` or `fragment.formats` when a fragment stage is present.");if(typeof m=="string")d=[{format:m,blend:t.fragment.blend,writeMask:t.fragment.writeMask}];else{d=new Array(m.length);for(let p=0;p<m.length;p++)d[p]={format:m[p],blend:t.fragment.blend,writeMask:t.fragment.writeMask}}}a={module:f.module,entryPoint:u,targets:d,constants:f.constants}}const o=t.primitive??{topology:"triangle-list"},s=t.multisample??{count:1};let l;t.layout!=null?l=t.layout:t.bindGroupLayouts?l=e.createPipelineLayout({bindGroupLayouts:[...t.bindGroupLayouts]}):l="auto";const c={label:t.label,layout:l,vertex:{module:i.module,entryPoint:r,buffers:t.vertex.buffers?[...t.vertex.buffers]:[],constants:i.constants},fragment:a,primitive:o,depthStencil:t.depthStencil,multisample:s};return n?n.getOrCreateRenderPipeline(c):e.createRenderPipeline(c)}function Ai(e,t,n){if(n&&n.device!==e)throw new Error("createComputePipeline(pipelineCache): cache.device must match the provided GPUDevice.");return n?n.getOrCreateComputePipeline(t):e.createComputePipeline(t)}function cn(e,t,n){if(!Number.isFinite(t)||t<=0)throw new Error(`createUniformBuffer(size): size must be a positive number. Received: ${String(t)}`);const i=n?.alignment??16,r=qx(t,Math.max(4,i)),a=e.limits.maxUniformBufferBindingSize;if(r>a)throw new Error(`createUniformBuffer(size): requested size ${r} exceeds device.limits.maxUniformBufferBindingSize (${a}).`);return e.createBuffer({label:n?.label,size:r,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST})}function fn(e,t,n){const i=n instanceof ArrayBuffer?{arrayBuffer:n,offset:0,size:n.byteLength}:{arrayBuffer:n.buffer,offset:n.byteOffset,size:n.byteLength};if(i.size!==0){if(i.offset&3||i.size&3)throw new Error(`writeUniformBuffer(data): data byteOffset (${i.offset}) and byteLength (${i.size}) must be multiples of 4 for queue.writeBuffer().`);if(i.size>t.size)throw new Error(`writeUniformBuffer(data): data byteLength (${i.size}) exceeds buffer.size (${t.size}).`);e.queue.writeBuffer(t,0,i.arrayBuffer,i.offset,i.size)}}const Kx="bgra8unorm",Zx=5,Qx=6,Jx=[1,1,1,.8],eb=(()=>{const e=new ArrayBuffer(64);return new Float32Array(e).set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),e})(),tb=e=>Number.isFinite(e.left)&&Number.isFinite(e.right)&&Number.isFinite(e.top)&&Number.isFinite(e.bottom)&&Number.isFinite(e.canvasWidth)&&Number.isFinite(e.canvasHeight),sd=e=>typeof e=="number"&&Number.isFinite(e)?e:void 0,nb=(e,t)=>{let n=e,i=t;if((!Number.isFinite(n)||!Number.isFinite(i))&&(n=0,i=1),n===i)i=n+1;else if(n>i){const r=n;n=i,i=r}return{min:n,max:i}},ib=(e,t,n,i)=>{if(i!=null&&i.length>0){const o=[];for(let s=0;s<i.length;s++){const l=i[s];Number.isFinite(l)&&o.push(l)}if(o.length>0)return o}const r=e??Zx,a=Math.max(1,Math.floor(r));if(!Number.isFinite(r)||a<1)throw new Error("AxisRenderer.prepare: tickCount must be a finite number >= 1.");return Mm(t,n,a,{clampToDomain:!0})},rb=(e,t,n,i,r,a)=>{const{left:o,right:s,top:l,bottom:c,canvasWidth:f,canvasHeight:u}=i,d=Number.isFinite(i.devicePixelRatio)&&i.devicePixelRatio>0?i.devicePixelRatio:1;if(!tb(i))throw new Error("AxisRenderer.prepare: gridArea dimensions must be finite numbers.");if(f<=0||u<=0)throw new Error("AxisRenderer.prepare: canvas dimensions must be positive.");if(o<0||s<0||l<0||c<0)throw new Error("AxisRenderer.prepare: gridArea margins must be non-negative.");const m=o*d,p=f-s*d,y=l*d,b=u-c*d,w=m/f*2-1,M=p/f*2-1,h=1-y/u*2,x=1-b/u*2,g=e.tickLength??Qx;if(!Number.isFinite(g)||g<0)throw new Error("AxisRenderer.prepare: tickLength must be a finite non-negative number.");const S=g*d,N=S/f*2,v=S/u*2,F=sd(e.min)??(n==="x"?t.invert(w):t.invert(x)),P=sd(e.max)??(n==="x"?t.invert(M):t.invert(h)),B=nb(F,P),R=B.min,C=B.max,I=ib(r,R,C,a),O=I.length,T=1+O,A=new Float32Array(T*2*2);let G=0;if(n==="x"){A[G++]=w,A[G++]=x,A[G++]=M,A[G++]=x;const L=x,_=L-v;for(let $=0;$<O;$++){const U=t.scale(I[$]);A[G++]=U,A[G++]=L,A[G++]=U,A[G++]=_}}else{const L=e.position==="right",_=L?M:w;A[G++]=_,A[G++]=x,A[G++]=_,A[G++]=h;const $=_,U=L?$+N:$-N;for(let E=0;E<O;E++){const k=t.scale(I[E]);A[G++]=$,A[G++]=k,A[G++]=U,A[G++]=k}}return A};function fl(e,t){let n=!1;const i=t?.targetFormat??Kx,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}}]}),l=cn(e,64,{label:"axisRenderer/vsUniforms"}),c=cn(e,16,{label:"axisRenderer/fsUniformsLine"}),f=cn(e,16,{label:"axisRenderer/fsUniformsTick"}),u=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}},{binding:1,resource:{buffer:c}}]}),d=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}},{binding:1,resource:{buffer:f}}]}),m=Nn(e,{label:"axisRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:Jo,label:"grid.wgsl",buffers:[{arrayStride:8,stepMode:"vertex",attributes:[{shaderLocation:0,format:"float32x2",offset:0}]}]},fragment:{code:Jo,label:"grid.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"line-list",cullMode:"none"},multisample:{count:a}},o);let p=null,y=0;const b=()=>{if(n)throw new Error("AxisRenderer is disposed.")};return{prepare:(w,M,h,x,g,S,N,v)=>{if(b(),h!=="x"&&h!=="y")throw new Error("AxisRenderer.prepare: orientation must be 'x' or 'y'.");const F=rb(w,M,h,x,N,v),P=F.byteLength,B=Math.max(4,P);if(!p||p.size<B){if(p)try{p.destroy()}catch{}p=e.createBuffer({label:"axisRenderer/vertexBuffer",size:B,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}e.queue.writeBuffer(p,0,F.buffer,0,F.byteLength),y=F.length/2,fn(e,l,eb);const R=g??"rgba(255,255,255,0.8)",C=S??R,I=Mn(R)??Jx,O=Mn(C)??I,T=new ArrayBuffer(16);new Float32Array(T).set([I[0],I[1],I[2],I[3]]),fn(e,c,T);const A=new ArrayBuffer(16);new Float32Array(A).set([O[0],O[1],O[2],O[3]]),fn(e,f,A)},render:w=>{b(),!(y===0||!p)&&(w.setPipeline(m),w.setVertexBuffer(0,p),w.setBindGroup(0,u),w.draw(Math.min(2,y)),y>2&&(w.setBindGroup(0,d),w.draw(y-2,1,2,0)))},dispose:()=>{if(!n){n=!0;try{l.destroy()}catch{}try{c.destroy()}catch{}try{f.destroy()}catch{}if(p)try{p.destroy()}catch{}p=null,y=0}}}}const ab="bgra8unorm",ob=5,sb=6,lb="rgba(255,255,255,0.15)",ub=[1,1,1,.15],cb=4,db=(()=>{const e=new ArrayBuffer(64);return new Float32Array(e).set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),e})(),fb=(e,t,n,i,r)=>{const{left:a,right:o,top:s,bottom:l,canvasWidth:c,canvasHeight:f}=e,u=Number.isFinite(e.devicePixelRatio)&&e.devicePixelRatio>0?e.devicePixelRatio:1,d=a*u,m=c-o*u,p=s*u,y=f-l*u,b=m-d,w=y-p,M=i!=null&&i.length>0,h=r!=null&&r.length>0,x=M?i.length:t,g=h?r.length:n,S=x+g,N=new Float32Array(S*2*2);let v=0;const F=d/c*2-1,P=m/c*2-1,B=1-p/f*2,R=1-y/f*2;for(let C=0;C<x;C++){let I;if(M)I=i[C];else{const O=x===1?.5:C/(x-1);I=1-(p+O*w)/f*2}N[v++]=F,N[v++]=I,N[v++]=P,N[v++]=I}for(let C=0;C<g;C++){let I;if(h)I=r[C];else{const O=g===1?.5:C/(g-1);I=(d+O*b)/c*2-1}N[v++]=I,N[v++]=B,N[v++]=I,N[v++]=R}return N};function ld(e,t){let n=!1;const i=t?.targetFormat??ab,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.limits.minUniformBufferOffsetAlignment,l=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform",hasDynamicOffset:!0}}]}),c=cn(e,64,{label:"gridRenderer/vsUniforms"});let f=cb,u=e.createBuffer({label:"gridRenderer/fsUniforms",size:f*s,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),d=e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:u,offset:0,size:16}}]});const m=Nn(e,{label:"gridRenderer/pipeline",bindGroupLayouts:[l],vertex:{code:Jo,label:"grid.wgsl",buffers:[{arrayStride:8,stepMode:"vertex",attributes:[{shaderLocation:0,format:"float32x2",offset:0}]}]},fragment:{code:Jo,label:"grid.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"line-list",cullMode:"none"},multisample:{count:a}},o);let p=null,y=null,b=[];const w=new Float32Array(4),M=()=>{if(n)throw new Error("GridRenderer is disposed.")},h=g=>{if(g<=f)return;let S=f;for(;S<g;)S*=2;try{u.destroy()}catch{}f=S,u=e.createBuffer({label:"gridRenderer/fsUniforms",size:f*s,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),d=e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:u,offset:0,size:16}}]})},x=(g,S)=>{const N=g*s;w[0]=S[0],w[1]=S[1],w[2]=S[2],w[3]=S[3],e.queue.writeBuffer(u,N,w.buffer,0,w.byteLength)};return{prepare:(g,S)=>{M();const N=S!=null&&typeof S=="object"&&("lineCount"in S||"color"in S||"append"in S||"horizontalClipYs"in S||"verticalClipXs"in S),v=N?S:void 0,F=N?v?.lineCount:S,P=v?.horizontalClipYs,B=v?.verticalClipXs,R=P!=null&&P.length>0?P.length:F?.horizontal??ob,C=B!=null&&B.length>0?B.length:F?.vertical??sb,I=v?.color??lb,O=v?.append===!0;if(R<0||C<0)throw new Error("GridRenderer.prepare: line counts must be non-negative.");if(!Number.isFinite(g.left)||!Number.isFinite(g.right)||!Number.isFinite(g.top)||!Number.isFinite(g.bottom)||!Number.isFinite(g.canvasWidth)||!Number.isFinite(g.canvasHeight))throw new Error("GridRenderer.prepare: gridArea dimensions must be finite numbers.");if(g.canvasWidth<=0||g.canvasHeight<=0)throw new Error("GridRenderer.prepare: canvas dimensions must be positive.");if(R===0&&C===0){O||(y=null,b=[]);return}const T=fb(g,R,C,P,B),A=(R+C)*2,G=Mn(I)??ub,L=O&&y&&b.length>0?b.length:0;h(L+1),x(L,G);let _=0;if(O&&y&&y.byteLength>0&&b.length>0){_=y.byteLength;const E=new Float32Array(y.length+T.length);E.set(y,0),E.set(T,y.length),y=E,b=b.concat([{vertexOffsetBytes:_,vertexCount:A,fsDynamicOffset:L*s}])}else y=T,b=[{vertexOffsetBytes:0,vertexCount:A,fsDynamicOffset:0}];const $=y.byteLength,U=Math.max(4,$);if(!p||p.size<U){if(p)try{p.destroy()}catch{}p=e.createBuffer({label:"gridRenderer/vertexBuffer",size:U,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}e.queue.writeBuffer(p,0,y.buffer,0,y.byteLength),fn(e,c,db)},render:g=>{if(M(),!(b.length===0||!p)){g.setPipeline(m);for(const S of b)g.setBindGroup(0,d,[S.fsDynamicOffset]),g.setVertexBuffer(0,p,S.vertexOffsetBytes),g.draw(S.vertexCount)}},dispose:()=>{if(!n){n=!0;try{c.destroy()}catch{}try{u.destroy()}catch{}if(p)try{p.destroy()}catch{}p=null,y=null,b=[]}}}}const Ja=`// area.wgsl
// Area-fill from a storage buffer of domain points (shared with line stroke):
// - points[i] = vec2(x, y) in data coords (optionally x - xOffset packed)
// - Draw triangle-list with 6 vertices × drawSegmentCount instances
//   (one trapezoid per consecutive pair; optional dense LOD stride)
// - instance_index selects the segment; vertex_index selects the 6 quad corners
// - Dual-endpoint NaN check collapses gap-spanning segments (matches line.wgsl).
//   Continuous triangle-strip collapse to clip origin does NOT restart a strip
//   and incorrectly fans through (0,0,0,0) — see GitHub issue #153.
// - Dense LOD (performance.lod auto): lodStride > 1 samples every Nth point so
//   multi-M raw residency still draws ~plot-pixel budget (group 8 mountain).

struct VSUniforms {
  transform: mat4x4<f32>,
  baseline: f32,
  // Independent bases so dual-log X/Y project correctly.
  logBaseX: f32,
  logBaseY: f32,
  // bit0 = log X, bit1 = log Y (DataStore stays data-space; log before mat4).
  logFlags: u32,
  // Dense draw LOD: instance i connects points[i0] → points[i1] where
  //   i0 = min(i * lodStride, lastPointIndex)
  //   i1 = min(i0 + lodStride, lastPointIndex)
  // lodStride == 1 → classic consecutive segments.
  lodStride: u32,
  lastPointIndex: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct FSUniforms {
  color: vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms: FSUniforms;

@group(0) @binding(2) var<storage, read> points: array<vec2<f32>>;

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
};

// 6 vertices of a segment quad (2 triangles = trapezoid to baseline):
//   0: A top, 1: B top, 2: A baseline
//   3: A baseline, 4: B top, 5: B baseline
// uv.x: 0 → endpoint A, 1 → endpoint B
// uv.y: 0 → series y (top), 1 → baseline
fn segmentUv(vid: u32) -> vec2<f32> {
  switch (vid) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

// Chrome Tint rejects NaN constants — use explicit positive checks instead.
fn canLogProject(p: vec2<f32>) -> bool {
  let flags = vsUniforms.logFlags;
  if ((flags & 1u) != 0u && p.x <= 0.0) {
    return false;
  }
  if ((flags & 2u) != 0u && p.y <= 0.0) {
    return false;
  }
  return true;
}

fn projectData(p: vec2<f32>) -> vec2<f32> {
  let flags = vsUniforms.logFlags;
  if (flags == 0u) {
    return p;
  }
  var x = p.x;
  var y = p.y;
  if ((flags & 1u) != 0u) {
    x = log(x) / log(vsUniforms.logBaseX);
  }
  if ((flags & 2u) != 0u) {
    y = log(y) / log(vsUniforms.logBaseY);
  }
  return vec2<f32>(x, y);
}

@vertex
fn vsMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VSOut {
  var out: VSOut;
  let stride = max(vsUniforms.lodStride, 1u);
  let last = vsUniforms.lastPointIndex;
  let i0 = min(instanceIndex * stride, last);
  let i1 = min(i0 + stride, last);
  // Degenerate (no advance) — collapse (should not happen with correct draw count).
  if (i0 == i1) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }
  let pA = points[i0];
  let pB = points[i1];

  // Dual-endpoint gap detection (same contract as line.wgsl).
  // Null entries are packed as NaN by the CPU. WGSL has no isnan(); use NaN != NaN.
  // Collapsing only one vertex of a continuous strip fans finite neighbors through
  // clip origin — per-segment instances fully discard when either endpoint is NaN.
  if (pA.x != pA.x || pA.y != pA.y || pB.x != pB.x || pB.y != pB.y) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }

  let uv = segmentUv(vertexIndex);
  let p = select(pA, pB, uv.x > 0.5);
  // Baseline is data-space; log projection applies after select so fill-to-min works on log Y.
  let y = select(p.y, vsUniforms.baseline, uv.y > 0.5);
  let domainPos = vec2<f32>(p.x, y);
  if (!canLogProject(domainPos)) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }
  let pos = projectData(domainPos);
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  return out;
}

@fragment
fn fsMain() -> @location(0) vec4<f32> {
  return fsUniforms.color;
}
`,eo=`// areaStacked.wgsl
// Stacked mountain/area fill: per-point yTop and yBottom (composition baselines).
// - points[i] = AreaPoint { x, y (top), y0 (bottom), _pad }
// - Triangle-list 6 verts × drawSegmentCount instances (same topology as area.wgsl)
// - Dual-endpoint NaN discard on x/y/y0
// - Dense LOD lodStride matches area.wgsl (performance.lod auto multi-M)

struct VSUniforms {
  transform: mat4x4<f32>,
  // Unused scalar baseline slot (layout parity with area.wgsl / affine helpers).
  _padBaseline: f32,
  logBaseX: f32,
  logBaseY: f32,
  logFlags: u32,
  lodStride: u32,
  lastPointIndex: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct FSUniforms {
  color: vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms: FSUniforms;

struct AreaPoint {
  x: f32,
  y: f32,
  y0: f32,
  _pad: f32,
};

@group(0) @binding(2) var<storage, read> points: array<AreaPoint>;

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
};

// 6 vertices of a segment quad between yTop and yBottom:
//   0: A top, 1: B top, 2: A bottom
//   3: A bottom, 4: B top, 5: B bottom
fn segmentUv(vid: u32) -> vec2<f32> {
  switch (vid) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

fn canLogProject(p: vec2<f32>) -> bool {
  let flags = vsUniforms.logFlags;
  if ((flags & 1u) != 0u && p.x <= 0.0) {
    return false;
  }
  if ((flags & 2u) != 0u && p.y <= 0.0) {
    return false;
  }
  return true;
}

fn projectData(p: vec2<f32>) -> vec2<f32> {
  let flags = vsUniforms.logFlags;
  if (flags == 0u) {
    return p;
  }
  var x = p.x;
  var y = p.y;
  if ((flags & 1u) != 0u) {
    x = log(x) / log(vsUniforms.logBaseX);
  }
  if ((flags & 2u) != 0u) {
    y = log(y) / log(vsUniforms.logBaseY);
  }
  return vec2<f32>(x, y);
}

@vertex
fn vsMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VSOut {
  var out: VSOut;
  let stride = max(vsUniforms.lodStride, 1u);
  let last = vsUniforms.lastPointIndex;
  let i0 = min(instanceIndex * stride, last);
  let i1 = min(i0 + stride, last);
  if (i0 == i1) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }
  let pA = points[i0];
  let pB = points[i1];

  if (
    pA.x != pA.x || pA.y != pA.y || pA.y0 != pA.y0 ||
    pB.x != pB.x || pB.y != pB.y || pB.y0 != pB.y0
  ) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }

  let uv = segmentUv(vertexIndex);
  let x = select(pA.x, pB.x, uv.x > 0.5);
  let yTop = select(pA.y, pB.y, uv.x > 0.5);
  let yBot = select(pA.y0, pB.y0, uv.x > 0.5);
  let y = select(yTop, yBot, uv.y > 0.5);
  let domainPos = vec2<f32>(x, y);
  if (!canLogProject(domainPos)) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }
  let pos = projectData(domainPos);
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  return out;
}

@fragment
fn fsMain() -> @location(0) vec4<f32> {
  return fsUniforms.color;
}
`;function Lm(e,t){if(e.kind==="log")return bn(e);const n=Number.isFinite(t)?t:0,i=e.scale(n),r=e.scale(n+1);if(!Number.isFinite(i))return{a:0,b:0};if(!Number.isFinite(r))return{a:0,b:i};const a=r-i;return{a:Number.isFinite(a)?a:0,b:i}}function di(e,t,n){const i=e.scale(t),r=e.scale(n);if(!Number.isFinite(t)||!Number.isFinite(n)||t===n||!Number.isFinite(i)||!Number.isFinite(r))return{a:0,b:Number.isFinite(i)?i:0};const a=(r-i)/(n-t),o=i-a*t;return{a:Number.isFinite(a)?a:0,b:Number.isFinite(o)?o:0}}function bn(e){if(e.kind!=="log")return di(e,0,1);const t=hr(e.base??pr),{min:n,max:i}=e.getDomain();let r=n,a=i;if((!(r>0)||!(a>0)||!Number.isFinite(r)||!Number.isFinite(a))&&(r=1,a=t>1?t:10),r===a)a=r*t;else if(r>a){const m=r;r=a,a=m}const o=Math.log(t),s=Math.log(r)/o,l=Math.log(a)/o,c=e.scale(r),f=e.scale(a);if(!Number.isFinite(s)||!Number.isFinite(l)||s===l||!Number.isFinite(c)||!Number.isFinite(f))return{a:0,b:Number.isFinite(c)?c:0};const u=(f-c)/(l-s),d=c-u*s;return{a:Number.isFinite(u)?u:0,b:Number.isFinite(d)?d:0}}function mb(e,t){return(e?1:0)|(t?2:0)}function Kn(e,t){const n=e.kind==="log",i=t.kind==="log",r=n&&e.base!=null?hr(e.base):pr,a=i&&t.base!=null?hr(t.base):pr;return{logFlags:mb(n,i),logBaseX:r,logBaseY:a}}const pb=8192,hb=4,Vm=1e6;function yb(e){const t=Number.isFinite(e)&&e>0?Math.floor(e):0,n=t>0?t*hb:0;return Math.max(pb,n)}function _m(e){const t=Number.isFinite(e.pointCount)&&e.pointCount>0?Math.floor(e.pointCount):0;if(t<2)return{stride:1,drawSegmentCount:0,lastPointIndex:0,dense:!1};const n=t-1,i=n;if(e.forceStandard===!0||t<Vm)return{stride:1,drawSegmentCount:i,lastPointIndex:n,dense:!1};const r=Number.isFinite(e.maxDrawSegments)&&e.maxDrawSegments>0?Math.floor(e.maxDrawSegments):yb(e.plotWidthDevicePx);if(i<=r)return{stride:1,drawSegmentCount:i,lastPointIndex:n,dense:!1};const a=Math.max(1,Math.ceil(i/r)),o=Math.max(1,Math.ceil(i/a));return{stride:a,drawSegmentCount:o,lastPointIndex:n,dense:a>1}}function gb(e){const t=_m({pointCount:e.pointCount,plotWidthDevicePx:e.plotWidthDevicePx,forceStandard:e.forceStandard});return{policy:t.dense?"denseLod":"standard",stride:t.stride,drawSegmentCount:t.drawSegmentCount,lastPointIndex:t.lastPointIndex}}const xb="bgra8unorm",ud=e=>Math.min(1,Math.max(0,e)),bb=e=>Mn(e)??[0,0,0,1],cd=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},vb=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1};function wb(e,t,n){for(let i=0;i<n;i++){const r=Pe(t,i),a=yt(t,i);!Number.isFinite(r)||!Number.isFinite(a)?(e[i*2]=Number.NaN,e[i*2+1]=Number.NaN):(e[i*2]=r,e[i*2+1]=a)}}function Nb(e,t,n,i,r=0){if(n<2)return n;const a=n-1,o=Math.max(1,i|0);let s=0;for(let f=0;f<a;f+=o){const u=Pe(t,f),d=yt(t,f);!Number.isFinite(u)||!Number.isFinite(d)?(e[s*2]=Number.NaN,e[s*2+1]=Number.NaN):(e[s*2]=r!==0?u-r:u,e[s*2+1]=d),s++}const l=Pe(t,a),c=yt(t,a);return!Number.isFinite(l)||!Number.isFinite(c)?(e[s*2]=Number.NaN,e[s*2+1]=Number.NaN):(e[s*2]=r!==0?l-r:l,e[s*2+1]=c),s++,s}function Mb(e,t,n,i,r){for(let a=0;a<n;a++){const o=Pe(t,a),s=yt(t,a),l=r!=null?r[a]:s,c=i[a],f=a*4;!Number.isFinite(o)||!Number.isFinite(l)||!Number.isFinite(c)?(e[f]=Number.NaN,e[f+1]=Number.NaN,e[f+2]=Number.NaN,e[f+3]=0):(e[f]=o,e[f+1]=l,e[f+2]=c,e[f+3]=0)}}function Sb(e,t){let n=!1;const i=t?.targetFormat??xb,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}}]}),l=cn(e,96,{label:"areaRenderer/vsUniforms"}),c=cn(e,16,{label:"areaRenderer/fsUniforms"}),f=new ArrayBuffer(96),u=new Float32Array(f),d=new Float32Array(4),m={color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}},p=Nn(e,{label:"areaRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:Ja,label:"area.wgsl"},fragment:{code:Ja,label:"area.wgsl",formats:i,blend:m},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o),y=Nn(e,{label:"areaRenderer/pipelineStacked",bindGroupLayouts:[s],vertex:{code:eo,label:"areaStacked.wgsl"},fragment:{code:eo,label:"areaStacked.wgsl",formats:i,blend:m},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o),b=a>1?Nn(e,{label:"areaRenderer/pipelineDenseSS1",bindGroupLayouts:[s],vertex:{code:Ja,label:"area.wgsl"},fragment:{code:Ja,label:"area.wgsl",formats:i,blend:m},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:1}},o):null,w=a>1?Nn(e,{label:"areaRenderer/pipelineStackedDenseSS1",bindGroupLayouts:[s],vertex:{code:eo,label:"areaStacked.wgsl"},fragment:{code:eo,label:"areaStacked.wgsl",formats:i,blend:m},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:1}},o):null;let M=null,h=null,x=null,g=0,S=0,N=1,v=0,F=!1,P=0,B=0,R=null,C=0,I=Number.NaN,O=-1,T=null,A=null,G=null,L=!1,_=null,$=new Float32Array(0);const U=()=>{if(n)throw new Error("AreaRenderer is disposed.")},E=ae=>{if(ae<=$.length)return;const ie=Math.max(8,cd(ae));$=new Float32Array(ie)},k=ae=>{const ie=Math.max(4,ae);if(M&&M.size>=ie)return;const Fe=Math.max(Math.max(4,cd(ie)),M?M.size:0);if(M)try{M.destroy()}catch{}M=e.createBuffer({label:"areaRenderer/privatePoints",size:Fe,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})},V=ae=>{x&&h===ae||(x=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}},{binding:1,resource:{buffer:c}},{binding:2,resource:{buffer:ae}}]}),h=ae)};let Y=Number.NaN,q=Number.NaN,X=Number.NaN,K=Number.NaN,te=Number.NaN,D=0,J=Number.NaN,se=Number.NaN,re=-1,H=-1,xe=Number.NaN,ge=Number.NaN,ve=Number.NaN,Ce=Number.NaN;const ze=new Uint32Array(f),Se=(ae,ie,Fe,Ue,Oe,lt,Me,je,Ye,rt)=>{(Y!==ae||q!==ie||X!==Fe||K!==Ue||te!==Oe||D!==lt||J!==Me||se!==je||re!==Ye||H!==rt)&&(vb(u,ae,ie,Fe,Ue),u[16]=Oe,u[17]=Me,u[18]=je,ze[19]=lt>>>0,ze[20]=Ye>>>0,ze[21]=rt>>>0,ze[22]=0,ze[23]=0,fn(e,l,f),Y=ae,q=ie,X=Fe,K=Ue,te=Oe,D=lt,J=Me,se=je,re=Ye,H=rt)},we=(ae,ie)=>{const Fe=gb({pointCount:ae,plotWidthDevicePx:ie?.plotWidthDevicePx,forceStandard:ie?.forceStandardDraw===!0});N=Fe.stride,S=Fe.drawSegmentCount,v=Fe.lastPointIndex,F=Fe.policy==="denseLod"&&a>1&&b!=null},de=(ae,ie,Fe)=>{if(N<=1||ie<2||vn(ae)||gn(ae))return!1;if(!(R===ae&&C===ie&&B===N&&I===Fe&&P>=2&&M!=null)){const Ue=S+1;E(Math.max(Ue,8)*2);const Oe=Nb($,ae,ie,N,Fe),lt=Math.max(4,Oe*8);k(lt),Oe>0&&M&&e.queue.writeBuffer(M,0,$.buffer,$.byteOffset,Oe*8),P=Oe,B=N,R=ae,C=ie,I=Fe}return!M||P<2?!1:(V(M),N=1,v=P-1,S=P-1,!0)},Ae=(ae,ie,Fe,Ue,Oe,lt,Me,je=0,Ye,rt)=>{if(U(),Ye){L=!0;const ct=He(ie),le=vn(ie)||gn(ie);if(T!==ie||ct!==g||le||A!==Ye.yBottom||G!==(Ye.yTop??null)){E(ct*4),Mb($,ie,ct,Ye.yBottom,Ye.yTop);const Ee=Math.max(4,ct*16);k(Ee),ct>0&&M&&e.queue.writeBuffer(M,0,$.buffer,$.byteOffset,ct*16),g=ct,T=ie,A=Ye.yBottom,G=Ye.yTop??null;const We=ae.rawBounds;if(We)_=We;else{let qe=Number.POSITIVE_INFINITY,Mt=Number.NEGATIVE_INFINITY,Et=Number.POSITIVE_INFINITY,Ft=Number.NEGATIVE_INFINITY;for(let Ct=0;Ct<ct;Ct++){const Kt=Pe(ie,Ct),Zt=Ye.yTop!=null?Ye.yTop[Ct]:yt(ie,Ct),Ot=Ye.yBottom[Ct];if(!Number.isFinite(Kt)||!Number.isFinite(Zt)||!Number.isFinite(Ot))continue;Kt<qe&&(qe=Kt),Kt>Mt&&(Mt=Kt);const Gt=Math.min(Ot,Zt),$t=Math.max(Ot,Zt);Gt<Et&&(Et=Gt),$t>Ft&&(Ft=$t)}Number.isFinite(qe)&&Number.isFinite(Et)?(qe===Mt&&(Mt=qe+1),Et===Ft&&(Ft=Et+1),_={xMin:qe,xMax:Mt,yMin:Et,yMax:Ft}):_=null}}M&&V(M),we(g,rt);const{xMin:Ie,xMax:Re,yMin:pt,yMax:$e}=_??{xMin:0,xMax:1,yMin:0,yMax:1},{a:vt,b:Ve}=Fe.kind==="log"?bn(Fe):di(Fe,Ie,Re),{a:wt,b:Xe}=Ue.kind==="log"?bn(Ue):di(Ue,pt,$e),{logFlags:ft,logBaseX:xt,logBaseY:bt}=Kn(Fe,Ue);Se(vt,Ve,wt,Xe,0,ft,xt,bt,N,v)}else if(lt){if(L=!1,A=null,G=null,typeof Me!="number"||!Number.isFinite(Me)||Me<0)throw new Error("AreaRenderer.prepare(storageBuffer): pointCountOverride must be a finite non-negative number.");g=Math.floor(Me),T=null,we(g,rt),de(ie,g,je)||V(lt);const{a:ct,b:le}=Lm(Fe,je),{a:Ie,b:Re}=bn(Ue),{logFlags:pt,logBaseX:$e,logBaseY:vt}=Kn(Fe,Ue),Ve=Ue.kind==="log"?Ue.getDomain().min:0,wt=Ue.kind==="log"?Number.isFinite(Oe??Number.NaN)&&Oe>0?Oe:Ve:Number.isFinite(Oe??Number.NaN)?Oe:Ve;Se(ct,le,Ie,Re,wt,pt,$e,vt,N,v)}else{L=!1,A=null,G=null;const ct=He(ie),le=vn(ie)||gn(ie);if(g=ct,we(g,rt),!le&&de(ie,ct,0)){T=ie,O=-1;const qe=ae.rawBounds;qe?_=qe:_||(_=En(ie)??null)}else{if(T!==ie||O!==ct||P>0||le){E(ct*2),wb($,ie,ct);const qe=Math.max(4,ct*8);k(qe),ct>0&&M&&e.queue.writeBuffer(M,0,$.buffer,$.byteOffset,ct*8),T=ie,O=ct,P=0,R=null,C=0,B=0,_=ae.rawBounds??En(ie)??null}M&&V(M)}const{xMin:Ie,xMax:Re,yMin:pt,yMax:$e}=_??{xMin:0,xMax:1,yMin:0,yMax:1},{a:vt,b:Ve}=Fe.kind==="log"?bn(Fe):di(Fe,Ie,Re),{a:wt,b:Xe}=Ue.kind==="log"?bn(Ue):di(Ue,pt,$e),{logFlags:ft,logBaseX:xt,logBaseY:bt}=Kn(Fe,Ue),Ee=Ue.kind==="log"?Ue.getDomain().min:Number.isFinite(pt)?pt:0,We=Ue.kind==="log"?Number.isFinite(Oe??Number.NaN)&&Oe>0?Oe:Ee:Number.isFinite(Oe??Number.NaN)?Oe:Ee;Se(vt,Ve,wt,Xe,We,ft,xt,bt,N,v)}const[Nt,gt,ut,zt]=bb(ae.areaStyle.color),Je=ud(ae.areaStyle.opacity),At=ud(zt*Je);(xe!==Nt||ge!==gt||ve!==ut||Ce!==At)&&(d[0]=Nt,d[1]=gt,d[2]=ut,d[3]=At,fn(e,c,d),xe=Nt,ge=gt,ve=ut,Ce=At)},Ge=()=>{T=null,A=null,G=null,_=null,P=0,R=null,C=0,B=0,I=Number.NaN,O=-1},me=ae=>{U(),!(!x||g<2||S<1)&&(F||(ae.setPipeline(L?y:p),ae.setBindGroup(0,x),ae.draw(6,S)))},Ne=()=>(U(),F&&x!=null&&g>=2&&S>=1);return{prepare:Ae,invalidateGeometry:Ge,render:me,isDenseDeferred:Ne,renderDense:ae=>{if(U(),!Ne()||!x)return;const ie=L?w:b;ie&&(ae.setPipeline(ie),ae.setBindGroup(0,x),ae.draw(6,S))},dispose:()=>{if(!n){if(n=!0,T=null,A=null,G=null,_=null,x=null,h=null,g=0,S=0,N=1,v=0,F=!1,P=0,R=null,C=0,B=0,I=Number.NaN,O=-1,$=new Float32Array(0),M)try{M.destroy()}catch{}M=null;try{l.destroy()}catch{}try{c.destroy()}catch{}}}}}const to=`// line.wgsl — Screen-space quad expansion with SDF-based anti-aliasing.
//
// Each "instance" draws one line segment (point[i] → point[i+1]).
// 6 vertices per instance (2 triangles = 1 quad per segment).
//
// The vertex shader:
//   1. Reads endpoints from a storage buffer.
//   2. Transforms both to clip space using the mat4x4 transform.
//   3. Converts clip→screen (NDC * canvasSize * 0.5).
//   4. Computes the perpendicular direction in screen space.
//   5. Offsets vertices by ±(halfWidth + AA_PADDING) along the perpendicular.
//   6. Converts back to clip space.
//   7. Outputs \`acrossDevice\` varying for SDF-based AA.
//
// The fragment shader applies smoothstep AA on the distance-from-edge.

const AA_PADDING: f32 = 1.5;

struct VSUniforms {
  transform       : mat4x4<f32>,  // 64 bytes: (log-)data-coord → clip-space
  canvasSize      : vec2<f32>,     //  8 bytes: device pixels (width, height)
  devicePixelRatio: f32,           //  4 bytes
  lineWidthCssPx  : f32,           //  4 bytes: line width in CSS pixels
  // Fixed-capacity ring FIFO (matches decimation.wgsl): physical index of oldest
  // logical point. When ringCapacity == 0, storage is linear chronological.
  ringStart       : u32,           //  4 bytes
  ringCapacity    : u32,           //  4 bytes
  // Log projection (DataStore stays data-space): bit0 = log X, bit1 = log Y.
  // When set, VS applies log_b(v) before the mat4. Non-positive → degenerate gap.
  // Bases are independent so dual-log X/Y can use different bases.
  logBaseX        : f32,           //  4 bytes
  logBaseY        : f32,           //  4 bytes
  logFlags        : u32,           //  4 bytes
  // Dense draw LOD (hairline multi-M / mountain stroke): instance i connects
  // pointAt(i0) → pointAt(i1) with i0 = min(i*lodStride, lastPointIndex).
  // lodStride == 1 → classic consecutive segments.
  lodStride       : u32,           //  4 bytes
  lastPointIndex  : u32,           //  4 bytes
  _pad0           : u32,           //  4 bytes
};
// Total: 112 bytes (aligned to 16).

@group(0) @binding(0) var<uniform> vsUniforms : VSUniforms;

struct FSUniforms {
  color : vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms : FSUniforms;

@group(0) @binding(2) var<storage, read> points : array<vec2<f32>>;

struct VSOut {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0) acrossDevice       : f32,
  @location(1) @interpolate(flat) widthDevice : f32,
};

// Map chronological (logical) index → physical storage. After maxPoints wrap,
// DataStore keeps modular physical order; drawing must connect logical neighbors
// (same contract as decimation.wgsl rawAt).
fn pointAt(logicalIdx : u32) -> vec2<f32> {
  if (vsUniforms.ringCapacity == 0u) {
    return points[logicalIdx];
  }
  let phys = (vsUniforms.ringStart + logicalIdx) % vsUniforms.ringCapacity;
  return points[phys];
}

// True when log-enabled axes have strictly positive values (required for log).
// Chrome Tint rejects NaN constants (\`0.0/0.0\`, bitcast quiet-NaN), so gaps are
// handled by canLogProject + degenerate verts — never by synthesizing NaN in WGSL.
fn canLogProject(p : vec2<f32>) -> bool {
  let flags = vsUniforms.logFlags;
  if ((flags & 1u) != 0u && p.x <= 0.0) {
    return false;
  }
  if ((flags & 2u) != 0u && p.y <= 0.0) {
    return false;
  }
  return true;
}

// Optional log projection in data space before the clip affine (mat4).
// Flags off → identity. Precondition: canLogProject(p) when flags != 0.
fn projectData(p : vec2<f32>) -> vec2<f32> {
  let flags = vsUniforms.logFlags;
  if (flags == 0u) {
    return p;
  }
  var x = p.x;
  var y = p.y;
  if ((flags & 1u) != 0u) {
    x = log(x) / log(vsUniforms.logBaseX);
  }
  if ((flags & 2u) != 0u) {
    y = log(y) / log(vsUniforms.logBaseY);
  }
  return vec2<f32>(x, y);
}

// Returns UV for the 6 vertices of a quad (2 triangles):
//   uv.x: 0 → endpoint A, 1 → endpoint B
//   uv.y: 0 → +side, 1 → −side
fn quadUv(vid : u32) -> vec2<f32> {
  switch (vid) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

@vertex
fn vsMain(
  @builtin(vertex_index) vid : u32,
  @builtin(instance_index) iid : u32,
) -> VSOut {
  let uv = quadUv(vid);

  // Dense LOD stride (usually 1 for AA quads; multi-M hairline may stride).
  let stride = max(vsUniforms.lodStride, 1u);
  let last = vsUniforms.lastPointIndex;
  let i0 = min(iid * stride, last);
  let i1 = min(i0 + stride, last);
  // Read segment endpoints in data coordinates (logical order under ring mode).
  let pA_raw = pointAt(i0);
  let pB_raw = pointAt(i1);

  // ── Gap detection ──────────────────────────────────────────────
  // Null entries in the data array are packed as NaN by the CPU.
  // Collapse the quad to a degenerate point so the rasterizer discards it.
  // WGSL has no isnan(); use the IEEE 754 property that NaN != NaN.
  if (pA_raw.x != pA_raw.x || pA_raw.y != pA_raw.y ||
      pB_raw.x != pB_raw.x || pB_raw.y != pB_raw.y ||
      !canLogProject(pA_raw) || !canLogProject(pB_raw)) {
    var out: VSOut;
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.acrossDevice = 0.0;
    out.widthDevice = 0.0;
    return out;
  }

  // Log axes: project data → log space, then affine (mat4) is in transformed space.
  let pA_data = projectData(pA_raw);
  let pB_data = projectData(pB_raw);

  // Transform to clip space.
  let clipA = vsUniforms.transform * vec4<f32>(pA_data, 0.0, 1.0);
  let clipB = vsUniforms.transform * vec4<f32>(pB_data, 0.0, 1.0);

  // Convert clip → screen (device pixels). 
  // screen = (ndc * 0.5 + 0.5) * canvasSize, but Y is flipped.
  let ndcA = clipA.xy / clipA.w;
  let ndcB = clipB.xy / clipB.w;
  let screenA = vec2<f32>(
    (ndcA.x * 0.5 + 0.5) * vsUniforms.canvasSize.x,
    (1.0 - (ndcA.y * 0.5 + 0.5)) * vsUniforms.canvasSize.y,
  );
  let screenB = vec2<f32>(
    (ndcB.x * 0.5 + 0.5) * vsUniforms.canvasSize.x,
    (1.0 - (ndcB.y * 0.5 + 0.5)) * vsUniforms.canvasSize.y,
  );

  // Segment direction and perpendicular in screen space.
  let delta = screenB - screenA;
  let segLen = length(delta);

  // Degenerate segment: collapse quad to a degenerate triangle.
  if (segLen < 1e-6) {
    var out : VSOut;
    out.clipPosition = clipA;
    out.acrossDevice = 0.0;
    out.widthDevice = 0.0;
    return out;
  }

  let dir = delta / segLen;
  // Perpendicular: rotate 90° CW → (dy, -dx).
  let perp = vec2<f32>(dir.y, -dir.x);

  // Compute line width in device pixels + AA padding.
  let dpr = max(vsUniforms.devicePixelRatio, 1e-6);
  let widthDevice = max(1.0, vsUniforms.lineWidthCssPx * dpr);
  let halfExtent = widthDevice * 0.5 + AA_PADDING;

  // Select endpoint: uv.x=0 → A, uv.x=1 → B.
  let baseScreen = mix(screenA, screenB, uv.x);

  // Offset perpendicular: uv.y selects +side (0) vs −side (1).
  let side = mix(1.0, -1.0, uv.y);
  let screenPos = baseScreen + perp * halfExtent * side;

  // acrossDevice: 0 at −side edge, widthDevice at +side edge.
  // Map from [−halfExtent, +halfExtent] to [0, widthDevice + 2*AA_PADDING].
  let totalExtent = 2.0 * halfExtent;
  let acrossDevice = (side * halfExtent + halfExtent) / totalExtent * totalExtent;
  // Simplified: acrossDevice = halfExtent * (1 + side) = halfExtent + halfExtent * side
  // But for the fragment shader we want [0, totalExtent]:
  // Let's define it properly:
  // At side=+1: screenPos is at +halfExtent from center → acrossDevice = totalExtent
  // At side=-1: screenPos is at -halfExtent from center → acrossDevice = 0
  let acrossDeviceVal = halfExtent * (1.0 + side);

  // Convert screen → clip.
  let clipX = (screenPos.x / vsUniforms.canvasSize.x) * 2.0 - 1.0;
  let clipY = 1.0 - (screenPos.y / vsUniforms.canvasSize.y) * 2.0;

  var out : VSOut;
  out.clipPosition = vec4<f32>(clipX, clipY, 0.0, 1.0);
  out.acrossDevice = acrossDeviceVal;
  out.widthDevice = widthDevice;
  return out;
}

@fragment
fn fsMain(in : VSOut) -> @location(0) vec4<f32> {
  let totalExtent = in.widthDevice + 2.0 * AA_PADDING;
  let edgeDist = min(in.acrossDevice, totalExtent - in.acrossDevice);

  // Smooth step from 0 to AA zone for anti-aliased edges.
  let aa = max(fwidth(in.acrossDevice), 1e-3) * 1.25;
  let edgeCoverage = smoothstep(0.0, aa, edgeDist);

  // Also fade out in the AA_PADDING region (beyond the nominal half-width).
  // The padding zone is [0, AA_PADDING] at each edge.
  // Distance from the nominal edge = edgeDist - AA_PADDING (negative means inside).
  // Actually, remap: the nominal line occupies [AA_PADDING, AA_PADDING + widthDevice].
  let nominalDist = min(in.acrossDevice - AA_PADDING, (AA_PADDING + in.widthDevice) - in.acrossDevice);
  let paddingCoverage = smoothstep(0.0, aa, nominalDist);

  // Combine: paddingCoverage handles the SDF fade, edgeCoverage handles the outer trim.
  // For thin lines (< 1 device px), paddingCoverage alone provides the desired fade.
  let coverage = min(edgeCoverage, paddingCoverage);

  var color = fsUniforms.color;
  color = vec4<f32>(color.rgb, color.a * coverage);
  return color;
}

// ── Dense hairline path (group 3 @ ≥DENSE_HAIRLINE_POINT_THRESHOLD) ─────────
// WebGPU line-list: 2 vertices per instance, native 1 device-px stroke.
// Avoids AA-quad expansion (6 verts + SDF fill) that cliffs ~50k under 4× MSAA.
// Used only when resolveLineDrawPolicy returns denseHairline; does not change data/sampling.

@vertex
fn vsMainHairline(
  @builtin(vertex_index) vid : u32,
  @builtin(instance_index) iid : u32,
) -> VSOut {
  // Dual-endpoint gap check (matches AA path): if either endpoint is NaN, collapse
  // the whole segment so one-sided nulls cannot draw a spur to clip origin.
  // Modular ring remap matches vsMain / decimation so wrap does not draw physical
  // newest→oldest edges.
  // Dense LOD: multi-M mountain/unsorted stroke caps instances toward pixel budget.
  let stride = max(vsUniforms.lodStride, 1u);
  let last = vsUniforms.lastPointIndex;
  let i0 = min(iid * stride, last);
  let i1 = min(i0 + stride, last);
  let pA_raw = pointAt(i0);
  let pB_raw = pointAt(i1);
  if (pA_raw.x != pA_raw.x || pA_raw.y != pA_raw.y || pB_raw.x != pB_raw.x || pB_raw.y != pB_raw.y ||
      !canLogProject(pA_raw) || !canLogProject(pB_raw)) {
    var out: VSOut;
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.acrossDevice = 0.0;
    out.widthDevice = 0.0;
    return out;
  }
  let pA = projectData(pA_raw);
  let pB = projectData(pB_raw);

  // vid is 0 or 1 for line-list topology.
  let p = select(pA, pB, vid != 0u);
  let clip = vsUniforms.transform * vec4<f32>(p, 0.0, 1.0);
  var out: VSOut;
  out.clipPosition = clip;
  // Solid coverage for fsMainHairline (varyings unused except color path).
  out.acrossDevice = 1.0;
  out.widthDevice = 1.0;
  return out;
}

@fragment
fn fsMainHairline(_in : VSOut) -> @location(0) vec4<f32> {
  return fsUniforms.color;
}
`,Fb=25e3,Cb=5e5,Ab=1;function Ib(e){const t=Number.isFinite(e.lineWidthCssPx)&&e.lineWidthCssPx>0?e.lineWidthCssPx:2,n=Number.isFinite(e.pointCount)&&e.pointCount>0?Math.floor(e.pointCount):0,i=Number.isFinite(e.lineSeriesCount)&&e.lineSeriesCount>0?Math.floor(e.lineSeriesCount):1;if(e.forceStandard===!0)return{policy:"standard",effectiveLineWidthCssPx:t};if((Number.isFinite(e.msaaSampleCount)&&e.msaaSampleCount>0?Math.floor(e.msaaSampleCount):4)<=1)return{policy:"standard",effectiveLineWidthCssPx:t};const r=n>=Fb,a=Math.max(0,n-1),o=i*a,s=i>=2&&o>=Cb;return!r&&!s?{policy:"standard",effectiveLineWidthCssPx:t}:{policy:"denseHairline",effectiveLineWidthCssPx:Math.min(t,Ab)}}const Pb="bgra8unorm",Bb=2,dd=e=>Math.min(1,Math.max(0,e)),kb=e=>Mn(e)??[0,0,0,1],Rb=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1},fd=new WeakMap;function Eb(e){let t=fd.get(e);return t||(t=e.createBindGroupLayout({label:"lineRenderer/bindGroupLayout",entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}}]}),fd.set(e,t),t)}function ru(e,t){let n=!1;const i=t?.targetFormat??Pb,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=Eb(e),l=cn(e,112,{label:"lineRenderer/vsUniforms"}),c=cn(e,16,{label:"lineRenderer/fsUniforms"}),f=new ArrayBuffer(112),u=new Float32Array(f),d=new Uint32Array(f),m=new Float32Array(4);let p=null,y=null,b=Number.NaN,w=Number.NaN,M=Number.NaN,h=Number.NaN,x=null,g=Number.NaN,S=Number.NaN,N=Number.NaN,v=Number.NaN,F=Number.NaN,P=Number.NaN,B=Number.NaN,R=Number.NaN,C=Number.NaN,I=Number.NaN,O=Number.NaN,T=Number.NaN,A=0,G=0,L=0,_=Number.NaN,$=Number.NaN,U=-1,E=-1,k=l;const V={color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}},Y=Nn(e,{label:"lineRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:to,label:"line.wgsl",buffers:[]},fragment:{code:to,label:"line.wgsl",formats:i,blend:V},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o),q=Nn(e,{label:"lineRenderer/hairlinePipeline",bindGroupLayouts:[s],vertex:{code:to,label:"line.wgsl",entryPoint:"vsMainHairline",buffers:[]},fragment:{code:to,label:"line.wgsl",entryPoint:"fsMainHairline",formats:i,blend:V},primitive:{topology:"line-list",cullMode:"none"},multisample:{count:1}},o);let X=0,K="standard",te=0,D=1,J=0,se=null,re=new Float32Array(0),H=0,xe=0,ge=null,ve=0,Ce=Number.NaN;const ze=()=>{if(n)throw new Error("LineRenderer is disposed.")},Se=me=>{if(me<=re.length)return;let Ne=8;for(;Ne<me;)Ne*=2;re=new Float32Array(Ne)},we=me=>{const Ne=Math.max(4,me);if(se&&se.size>=Ne)return;if(se)try{se.destroy()}catch{}let ae=256;for(;ae<Ne;)ae*=2;se=e.createBuffer({label:"lineRenderer/lodCompactPoints",size:ae,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})},de=(me,Ne,ae,ie,Fe)=>{if(ie<=1||ae<2||me==null||vn(me)||gn(me))return Ne;if(!(ge===me&&ve===ae&&xe===ie&&Ce===Fe&&H>=2&&se!=null)){const Ue=ae-1,Oe=Math.ceil(Ue/ie)+1;Se(Oe*2);let lt=0;for(let Ye=0;Ye<Ue;Ye+=ie){const rt=Pe(me,Ye),Nt=yt(me,Ye);!Number.isFinite(rt)||!Number.isFinite(Nt)?(re[lt*2]=Number.NaN,re[lt*2+1]=Number.NaN):(re[lt*2]=Fe!==0?rt-Fe:rt,re[lt*2+1]=Nt),lt++}const Me=Pe(me,Ue),je=yt(me,Ue);!Number.isFinite(Me)||!Number.isFinite(je)?(re[lt*2]=Number.NaN,re[lt*2+1]=Number.NaN):(re[lt*2]=Fe!==0?Me-Fe:Me,re[lt*2+1]=je),lt++,we(lt*8),se&&lt>0&&e.queue.writeBuffer(se,0,re.buffer,re.byteOffset,lt*8),H=lt,xe=ie,ge=me,ve=ae,Ce=Fe}return!se||H<2?Ne:(D=1,J=H-1,te=H-1,se)},Ae=(me,Ne,ae,ie,Fe=0,Ue=1,Oe=1,lt=1,Me,je,Ye,rt,Nt,gt)=>{ze(),X=typeof Me=="number"&&Number.isFinite(Me)&&Me>=0?Math.floor(Me):He(me.data);const{a:ut,b:zt}=Lm(ae,Fe),{a:Je,b:At}=bn(ie),{logFlags:ct,logBaseX:le,logBaseY:Ie}=Kn(ae,ie);Rb(u,ut,zt,Je,At);const Re=Number.isFinite(Ue)&&Ue>0?Ue:1,pt=Number.isFinite(Oe)&&Oe>0?Oe:1,$e=Number.isFinite(lt)&&lt>0?lt:1,vt=Number.isFinite(me.lineStyle.width)&&me.lineStyle.width>0?me.lineStyle.width:Bb,Ve=typeof gt=="number"&&Number.isFinite(gt)&&gt>0?Math.floor(gt):0,wt=Ve>=Vm?Math.max(X,Ve):X,Xe=Ib({pointCount:wt,lineWidthCssPx:vt,lineSeriesCount:je,msaaSampleCount:a,forceStandard:rt===!0});K=Xe.policy;const ft=Xe.effectiveLineWidthCssPx,xt=Number.isFinite(Nt)&&Nt>0?Math.floor(Nt):pt,bt=_m({pointCount:X,plotWidthDevicePx:xt,forceStandard:rt===!0||Xe.policy!=="denseHairline"});D=bt.stride,te=bt.drawSegmentCount,J=bt.lastPointIndex;let Ee=Ye&&Number.isFinite(Ye.capacity)&&Ye.capacity>0?Math.floor(Ye.capacity):0,We=Ee>0&&Ye&&Number.isFinite(Ye.start)&&Ye.start>=0?Math.floor(Ye.start):0,qe=Ne;Xe.policy==="denseHairline"&&bt.stride>1&&Ee===0&&(qe=de(me.data,Ne,X,bt.stride,Fe),qe!==Ne&&(Ee=0,We=0)),u[16]=pt,u[17]=$e,u[18]=Re,u[19]=ft,d[20]=We>>>0,d[21]=Ee>>>0,u[22]=le,u[23]=Ie,d[24]=ct>>>0,d[25]=D>>>0,d[26]=J>>>0,d[27]=0;let Mt=l;(F!==ut||P!==zt||B!==Je||R!==At||C!==pt||I!==$e||O!==Re||T!==ft||A!==We||G!==Ee||L!==ct||_!==le||$!==Ie||U!==D||E!==J)&&(fn(e,l,f),F=ut,P=zt,B=Je,R=At,C=pt,I=$e,O=Re,T=ft,A=We,G=Ee,L=ct,_=le,$=Ie,U=D,E=J);const Et=me.color,Ft=dd(me.lineStyle.opacity);if(x!==Et){const[Gt,$t,Sn,z]=kb(Et);g=Gt,S=$t,N=Sn,v=z,x=Et}const Ct=g,Kt=S,Zt=N,Ot=dd(v*Ft);(b!==Ct||w!==Kt||M!==Zt||h!==Ot)&&(m[0]=Ct,m[1]=Kt,m[2]=Zt,m[3]=Ot,fn(e,c,m),b=Ct,w=Kt,M=Zt,h=Ot),(p===null||y!==qe||k!==Mt)&&(p=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:Mt}},{binding:1,resource:{buffer:c}},{binding:2,resource:{buffer:qe}}]}),y=qe,k=Mt)},Ge=()=>K==="denseHairline";return{prepare:Ae,invalidateGeometry:()=>{H=0,ge=null,ve=0,xe=0,Ce=Number.NaN},render:me=>{ze(),!(!p||X<2||te<1)&&(Ge()||(me.setPipeline(Y),me.setBindGroup(0,p),me.draw(6,te)))},isDenseHairline:()=>(ze(),Ge()&&X>=2&&p!=null),renderHairline:(me,Ne)=>{ze(),!(!Ge()||!p||X<2||te<1)&&(Ne!=null&&Ne.skipSetPipeline||me.setPipeline(q),me.setBindGroup(0,p),me.draw(2,te))},bindHairlinePipeline:me=>{ze(),me.setPipeline(q)},dispose:()=>{if(!n){if(n=!0,p=null,y=null,X=0,te=0,D=1,J=0,K="standard",H=0,ge=null,ve=0,xe=0,Ce=Number.NaN,re=new Float32Array(0),se)try{se.destroy()}catch{}se=null;try{l.destroy()}catch{}try{c.destroy()}catch{}}}}}const Fr=`// scatter.wgsl
// Instanced anti-aliased circle shader (SDF):
// - Variable-radius path (vsMain): per-instance center (vec2) + radiusPx.
// - Const-radius dual-buffer (vsMainConstRadiusSplit, production Option A):
//   separate float32 x and y instance buffers (shaderLocation 0/1); radius from
//   VSUniforms.radiusPx. Enables equal-N y-only upload of N×4 y bytes only.
// - Legacy interleaved const-radius entry (vsMainConstRadius): float32x2 centers
//   in one buffer — kept for shader completeness; renderer uses split path.
// - Draw call: draw(6, instanceCount) using triangle-list expansion in VS
// - Uniforms:
//   - @group(0) @binding(0): VSUniforms { transform, viewportPx, radiusPx }
//   - @group(0) @binding(1): FSUniforms { color }
//
// Notes:
// - \`viewportPx\` is the current render target size in pixels (width, height).
// - The quad is expanded in clip space using \`radiusPx\` and \`viewportPx\`.

struct VSUniforms {
  transform: mat4x4<f32>,
  viewportPx: vec2<f32>,
  // Constant-radius path: used by vsMainConstRadius. Per-instance path ignores this.
  radiusPx: f32,
  // Independent bases so dual-log X/Y project correctly.
  logBaseX: f32,
  logBaseY: f32,
  // bit0 = log X, bit1 = log Y. Pad to 16-byte trailing alignment.
  logFlags: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct FSUniforms {
  color: vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms: FSUniforms;

struct VSIn {
  @location(0) center: vec2<f32>,
  @location(1) radiusPx: f32,
};

struct VSInCenterOnly {
  @location(0) center: vec2<f32>,
};

// Dual-buffer const-radius: x and y in separate instance buffers so equal-N
// y-only rewrites upload only the y channel (N×4 bytes).
struct VSInXYSplit {
  @location(0) x: f32,
  @location(1) y: f32,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) localPx: vec2<f32>,
  @location(1) radiusPx: f32,
};

// Chrome Tint rejects NaN constants — use explicit positive checks instead.
fn canLogProject(p: vec2<f32>) -> bool {
  let flags = vsUniforms.logFlags;
  if ((flags & 1u) != 0u && p.x <= 0.0) {
    return false;
  }
  if ((flags & 2u) != 0u && p.y <= 0.0) {
    return false;
  }
  return true;
}

fn projectData(p: vec2<f32>) -> vec2<f32> {
  let flags = vsUniforms.logFlags;
  if (flags == 0u) {
    return p;
  }
  var x = p.x;
  var y = p.y;
  if ((flags & 1u) != 0u) {
    x = log(x) / log(vsUniforms.logBaseX);
  }
  if ((flags & 2u) != 0u) {
    y = log(y) / log(vsUniforms.logBaseY);
  }
  return vec2<f32>(x, y);
}

fn expandCircle(center: vec2<f32>, radiusPx: f32, vertexIndex: u32) -> VSOut {
  // Fixed local corners for 2 triangles (triangle-list).
  // \`localNdc\` is a quad in [-1, 1]^2; we convert it to pixel offsets via radiusPx.
  let localNdc = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );

  let corner = localNdc[vertexIndex];
  let localPx = corner * radiusPx;

  // Convert pixel offset to clip-space offset.
  // Clip space spans [-1, 1] across the viewport, so px -> clip is (2 / viewportPx).
  let localClip = localPx * (2.0 / vsUniforms.viewportPx);

  // Non-positive on log axis: collapse marker (omit).
  if (!canLogProject(center)) {
    var out: VSOut;
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.localPx = vec2<f32>(0.0, 0.0);
    out.radiusPx = 0.0;
    return out;
  }
  let projected = projectData(center);

  let centerClip = (vsUniforms.transform * vec4<f32>(projected, 0.0, 1.0)).xy;

  var out: VSOut;
  out.clipPosition = vec4<f32>(centerClip + localClip, 0.0, 1.0);
  out.localPx = localPx;
  out.radiusPx = radiusPx;
  return out;
}

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  return expandCircle(in.center, in.radiusPx, vertexIndex);
}

@vertex
fn vsMainConstRadius(in: VSInCenterOnly, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  return expandCircle(in.center, vsUniforms.radiusPx, vertexIndex);
}

@vertex
fn vsMainConstRadiusSplit(in: VSInXYSplit, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  return expandCircle(vec2<f32>(in.x, in.y), vsUniforms.radiusPx, vertexIndex);
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  // Signed distance to the circle boundary (negative inside).
  let dist = length(in.localPx) - in.radiusPx;

  // Analytic-ish AA: smooth edge based on derivative of dist in screen space.
  let w = fwidth(dist);
  let a = 1.0 - smoothstep(0.0, w, dist);

  // Discard fully outside to avoid unnecessary blending work.
  if (a <= 0.0) {
    discard;
  }

  return vec4<f32>(fsUniforms.color.rgb, fsUniforms.color.a * a);
}
`,ml=.08,Tb=.3,Db=25e4,zb=1;function Ub(e){const t=Number.isFinite(e.radiusDevicePx)&&e.radiusDevicePx>0?e.radiusDevicePx:0;if(e.pointCount<=0||t<=0)return{policy:"standard",effectiveRadiusDevicePx:t,fullyCompact:!1};if(e.forceStandard===!0)return{policy:"standard",effectiveRadiusDevicePx:t,fullyCompact:!1};const n=Math.max(1,e.plotWidthDevicePx|0),i=Math.max(1,e.plotHeightDevicePx|0),r=e.pointCount/(n*i),a=Math.min(t,zb);if(e.pointCount>=Db)return{policy:"denseCompact",effectiveRadiusDevicePx:a,fullyCompact:!0};if(r<ml)return{policy:"standard",effectiveRadiusDevicePx:t,fullyCompact:!1};const o=Math.max(1e-6,Tb-ml),s=Math.min(1,Math.max(0,(r-ml)/o)),l=t*(1-s)+a*s,c=s>=1;return{policy:s>.05?"denseCompact":"standard",effectiveRadiusDevicePx:l,fullyCompact:c}}const Gb="bgra8unorm",no=4,Io=16,pl=Io/4,Mi=4,Ob=e=>Math.min(1,Math.max(0,e)),io=(e,t,n)=>Math.min(n,Math.max(t,e|0)),Wb=e=>Mn(e)??[0,0,0,1],Cr=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},Lb=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1},Vb=e=>{const{canvasWidth:t,canvasHeight:n,devicePixelRatio:i}=e,r=e.left*i,a=t-e.right*i,o=e.top*i,s=n-e.bottom*i,l=io(Math.floor(r),0,Math.max(0,t)),c=io(Math.floor(o),0,Math.max(0,n)),f=io(Math.ceil(a),0,Math.max(0,t)),u=io(Math.ceil(s),0,Math.max(0,n)),d=Math.max(0,f-l),m=Math.max(0,u-c);return{x:l,y:c,w:d,h:m}};function _b(e,t){let n=!1;const i=t?.targetFormat??Gb,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}}]}),l=cn(e,96,{label:"scatterRenderer/vsUniforms"}),c=cn(e,16,{label:"scatterRenderer/fsUniforms"}),f=new ArrayBuffer(96),u=new Float32Array(f),d=new Uint32Array(f),m=new Float32Array(4),p=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}},{binding:1,resource:{buffer:c}}]}),y={color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}},b=Nn(e,{label:"scatterRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:Fr,label:"scatter.wgsl",entryPoint:"vsMain",buffers:[{arrayStride:Io,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32x2",offset:0},{shaderLocation:1,format:"float32",offset:8}]}]},fragment:{code:Fr,label:"scatter.wgsl",formats:i,blend:y},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o),w=Nn(e,{label:"scatterRenderer/pipelineConstRadiusSplit",bindGroupLayouts:[s],vertex:{code:Fr,label:"scatter.wgsl",entryPoint:"vsMainConstRadiusSplit",buffers:[{arrayStride:Mi,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32",offset:0}]},{arrayStride:Mi,stepMode:"instance",attributes:[{shaderLocation:1,format:"float32",offset:0}]}]},fragment:{code:Fr,label:"scatter.wgsl",formats:i,blend:y},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o),M=a>1?Nn(e,{label:"scatterRenderer/pipelineConstRadiusDenseSS1",bindGroupLayouts:[s],vertex:{code:Fr,label:"scatter.wgsl",entryPoint:"vsMainConstRadiusSplit",buffers:[{arrayStride:Mi,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32",offset:0}]},{arrayStride:Mi,stepMode:"instance",attributes:[{shaderLocation:1,format:"float32",offset:0}]}]},fragment:{code:Fr,label:"scatter.wgsl",formats:i,blend:y},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:1}},o):null;let h=null,x=null,g=null,S=0,N=!1,v=0,F=!1,P=new ArrayBuffer(0),B=new Float32Array(P),R=new ArrayBuffer(0),C=new Float32Array(R),I=new ArrayBuffer(0),O=new Float32Array(I),T=null,A=null,G=null,L=Number.NaN,_=0,$=0,U=0,E=[1,1],k=null;const V=()=>{if(n)throw new Error("ScatterRenderer is disposed.")},Y=re=>{if(re<=B.length)return;const H=Math.max(8,Cr(re));P=new ArrayBuffer(H*4),B=new Float32Array(P)},q=re=>{if(re>C.length){const H=Math.max(8,Cr(re));R=new ArrayBuffer(H*4),C=new Float32Array(R)}if(re>O.length){const H=Math.max(8,Cr(re));I=new ArrayBuffer(H*4),O=new Float32Array(I)}},X=re=>{const H=Math.max(Math.max(4,Cr(re)),x?x.size:0);if(!x||x.size<re){if(x)try{x.destroy()}catch{}x=e.createBuffer({label:"scatterRenderer/xInstanceBuffer",size:H,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}if(!g||g.size<re){const xe=Math.max(Math.max(4,Cr(re)),g?g.size:0);if(g)try{g.destroy()}catch{}g=e.createBuffer({label:"scatterRenderer/yInstanceBuffer",size:xe,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}},K=(re,H,xe,ge,ve,Ce,ze,Se,we,de)=>{const Ae=Number.isFinite(ve)&&ve>0?ve:1,Ge=Number.isFinite(Ce)&&Ce>0?Ce:1;Lb(u,re,H,xe,ge),u[16]=Ae,u[17]=Ge,u[18]=ze,u[19]=we,u[20]=de,d[21]=Se>>>0,d[22]=0,d[23]=0,fn(e,l,f),E=[Ae,Ge]},te=(re,H,xe,ge,ve,Ce,ze)=>{V();const{a:Se,b:we}=bn(xe),{a:de,b:Ae}=bn(ge),{logFlags:Ge,logBaseX:me,logBaseY:Ne}=Kn(xe,ge),ae=ve?.devicePixelRatio??1,ie=ae>0&&Number.isFinite(ae),Fe=re.symbolSize,Ue=[0,0,void 0],Oe=typeof Fe=="number"&&Number.isFinite(Fe)?Fe:typeof Fe=="function"?null:no,lt=typeof Fe=="function"?($e,vt,Ve)=>{Ue[0]=$e,Ue[1]=vt,Ue[2]=Ve;const wt=Fe(Ue);return typeof wt=="number"&&Number.isFinite(wt)?wt:no}:Oe!=null?($e,vt,Ve)=>Oe:($e,vt,Ve)=>no,Me=He(H),je=Oe!=null?ie?Oe*ae:Oe:null,Ye=je!=null&&je>0&&!Gh(H);N=Ye,v=Ye?je:0;const rt=ve?.canvasWidth??E[0],Nt=ve?.canvasHeight??E[1];ve?($=ve.canvasWidth,U=ve.canvasHeight,k=Vb(ve)):k=null;let gt=v;if(F=!1,Ye&&v>0){const $e=k?.w??rt,vt=k?.h??Nt,Ve=Ub({pointCount:Me,plotWidthDevicePx:$e,plotHeightDevicePx:vt,radiusDevicePx:v,forceStandard:Ce===!0});gt=Ve.effectiveRadiusDevicePx,F=Ve.fullyCompact&&a>1&&ze!==!1}K(Se,we,de,Ae,rt,Nt,gt,Ge,me,Ne);const[ut,zt,Je,At]=Wb(re.color);m[0]=ut,m[1]=zt,m[2]=Je,m[3]=Ob(At),fn(e,c,m);const ct=Ye?"const":"variable",le=Ye?x!=null&&g!=null:h!=null,Ie=T===H&&A===ct&&le&&(Ye?G===Oe:L===ae),Re=Ye&&A==="const"&&le&&_>0&&Me===_&&Me===S&&M0(H,C,_),pt=jr({residency:{kind:"privateInstance",gpuBuffer:Ye?g:h,pointCount:S,contentVersion:0,lastRef:T},dataRef:H,geometryCacheHit:Ie,appendedThisFrame:!1,needsGrowth:!1,yOnlyRewrite:Re});if(pt!=="skip"){if(pt==="yOnlyRewrite"&&Ye){q(Me);const $e=F0(O,H,Me);if($e!==null){$e&&g&&Me>0&&e.queue.writeBuffer(g,0,I,0,Me*Mi),T=H,A=ct,G=Oe,L=ae,_=Me;return}}if(Ye){q(Me);const $e=C,vt=O;let Ve=!0;if(Array.isArray(H)){const Xe=H;for(let ft=0;ft<Me;ft++){const xt=Xe[ft];if(xt==null||typeof xt!="object"){Ve=!1;break}let bt,Ee;if(Array.isArray(xt)?(bt=xt[0],Ee=xt[1]):(bt=xt.x,Ee=xt.y),!Number.isFinite(bt)||!Number.isFinite(Ee)){Ve=!1;break}$e[ft]=bt,vt[ft]=Ee}}else if(H instanceof Float32Array){Math.floor(H.length/2)!==Me&&(Ve=!1);for(let Xe=0;Xe<Me&&Ve;Xe++){const ft=H[Xe*2],xt=H[Xe*2+1];if(!Number.isFinite(ft)||!Number.isFinite(xt)){Ve=!1;break}$e[Xe]=ft,vt[Xe]=xt}}else if(typeof H=="object"&&H!==null&&!Array.isArray(H)&&"x"in H&&"y"in H&&!H.__ring&&!H.__stagingRing){const Xe=H.x,ft=H.y;if(Xe instanceof Float32Array&&ft instanceof Float32Array&&Xe.length>=Me&&ft.length>=Me){let xt=!0;for(let bt=0;bt<Me;bt++)if(!Number.isFinite(Xe[bt])||!Number.isFinite(ft[bt])){xt=!1;break}if(xt){q(Me),C.set(Xe.subarray(0,Me)),O.set(ft.subarray(0,Me)),S=Me,_=Me;const bt=Math.max(4,Me*Mi);if(X(bt),x&&g&&Me>0){const Ee=Me*Mi;e.queue.writeBuffer(x,0,Xe.buffer,Xe.byteOffset,Ee),e.queue.writeBuffer(g,0,ft.buffer,ft.byteOffset,Ee)}T=H,A=ct,G=Oe,L=ae;return}}for(let xt=0;xt<Me;xt++){const bt=Xe[xt],Ee=ft[xt];if(!Number.isFinite(bt)||!Number.isFinite(Ee)){Ve=!1;break}$e[xt]=bt,vt[xt]=Ee}}else for(let Xe=0;Xe<Me;Xe++){const ft=Pe(H,Xe),xt=yt(H,Xe);if(!Number.isFinite(ft)||!Number.isFinite(xt)){Ve=!1;break}$e[Xe]=ft,vt[Xe]=xt}if(Ve)S=Me,_=Me;else{let Xe=0;for(let ft=0;ft<Me;ft++){const xt=Pe(H,ft),bt=yt(H,ft);!Number.isFinite(xt)||!Number.isFinite(bt)||($e[Xe]=xt,vt[Xe]=bt,Xe++)}S=Xe,_=0}const wt=Math.max(4,S*Mi);if(X(wt),x&&g&&S>0){const Xe=S*Mi;e.queue.writeBuffer(x,0,R,0,Xe),e.queue.writeBuffer(g,0,I,0,Xe)}}else{Y(Me*pl);const $e=B;let vt=0;for(let wt=0;wt<Me;wt++){const Xe=Pe(H,wt),ft=yt(H,wt);if(!Number.isFinite(Xe)||!Number.isFinite(ft))continue;const xt=Cn(H,wt),bt=xt??lt(Xe,ft,xt),Ee=Number.isFinite(bt)?Math.max(0,bt):no,We=ie?Ee*ae:Ee;We>0&&($e[vt+0]=Xe,$e[vt+1]=ft,$e[vt+2]=We,$e[vt+3]=0,vt+=pl)}S=vt/pl,_=0;const Ve=Math.max(4,S*Io);if(!h||h.size<Ve){const wt=Math.max(Math.max(4,Cr(Ve)),h?h.size:0);if(h)try{h.destroy()}catch{}h=e.createBuffer({label:"scatterRenderer/instanceBuffer",size:wt,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}h&&S>0&&e.queue.writeBuffer(h,0,P,0,S*Io)}T=H,A=ct,G=Ye?Oe:null,L=ae}},D=()=>{T=null,A=null,G=null,L=Number.NaN,_=0},J=()=>(V(),F&&N&&S>0&&x!=null&&g!=null),se=(re,H,xe)=>{if(!x||!g||S===0)return;const ge=xe?.manageScissor!==!1;ge&&k&&$>0&&U>0&&re.setScissorRect(k.x,k.y,k.w,k.h),re.setPipeline(H),re.setBindGroup(0,p),re.setVertexBuffer(0,x),re.setVertexBuffer(1,g),re.draw(6,S),ge&&k&&$>0&&U>0&&re.setScissorRect(0,0,$,U)};return{prepare:te,invalidateGeometry:D,render:re=>{if(V(),S!==0&&!(F&&N)){if(N){se(re,w);return}h&&(k&&$>0&&U>0&&re.setScissorRect(k.x,k.y,k.w,k.h),re.setPipeline(b),re.setBindGroup(0,p),re.setVertexBuffer(0,h),re.draw(6,S),k&&$>0&&U>0&&re.setScissorRect(0,0,$,U))}},isDenseDeferred:J,renderDense:re=>{V(),!(!J()||!M)&&se(re,M,{manageScissor:!1})},dispose:()=>{if(!n){if(n=!0,h)try{h.destroy()}catch{}if(h=null,x)try{x.destroy()}catch{}if(x=null,g)try{g.destroy()}catch{}g=null,S=0;try{l.destroy()}catch{}try{c.destroy()}catch{}$=0,U=0,E=[1,1],k=null,T=null,A=null,G=null,L=Number.NaN,_=0,F=!1}}}}const Yb=`struct ComputeUniforms {
  transform: mat4x4<f32>,
  viewportPx: vec2f,
  // Log projection before transform (bins still accumulate in screen space).
  // Independent bases so dual-log X/Y project correctly.
  logBaseX: f32,
  logBaseY: f32,
  logFlags: u32, // bit0 = log X, bit1 = log Y
  _padLog: u32,
  plotOriginPx: vec2<u32>,
  plotSizePx: vec2<u32>,
  binSizePx: u32,
  binCountX: u32,
  binCountY: u32,
  visibleStart: u32,
  visibleEnd: u32,
  normalization: u32,
};

@group(0) @binding(0) var<uniform> u: ComputeUniforms;
@group(0) @binding(1) var<storage, read> points: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> bins: array<atomic<u32>>;

struct MaxBuffer {
  value: atomic<u32>,
};
@group(0) @binding(3) var<storage, read_write> maxBuf: MaxBuffer;

fn clipToDevicePx(clip: vec2f) -> vec2f {
  // clip in [-1,1] -> device pixel in [0, viewport]
  return vec2f(
    (clip.x * 0.5 + 0.5) * u.viewportPx.x,
    (-clip.y * 0.5 + 0.5) * u.viewportPx.y
  );
}

@compute @workgroup_size(256)
fn binPoints(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = u.visibleStart + gid.x;
  if (idx >= u.visibleEnd) {
    return;
  }

  var p = points[idx];
  // Non-positive on log axes: skip (omit from bins).
  let flags = u.logFlags;
  if (flags != 0u) {
    if ((flags & 1u) != 0u) {
      if (p.x <= 0.0) {
        return;
      }
      p.x = log(p.x) / log(u.logBaseX);
    }
    if ((flags & 2u) != 0u) {
      if (p.y <= 0.0) {
        return;
      }
      p.y = log(p.y) / log(u.logBaseY);
    }
  }
  let clip4 = u.transform * vec4f(p.x, p.y, 0.0, 1.0);
  let clip = clip4.xy / max(1e-9, clip4.w);
  let px = clipToDevicePx(clip);

  // Scissor bounds in device px
  let left = f32(u.plotOriginPx.x);
  let top = f32(u.plotOriginPx.y);
  let right = left + f32(u.plotSizePx.x);
  let bottom = top + f32(u.plotSizePx.y);

  if (px.x < left || px.x >= right || px.y < top || px.y >= bottom) {
    return;
  }

  let localX = u32((px.x - left) / f32(u.binSizePx));
  let localY = u32((px.y - top) / f32(u.binSizePx));
  if (localX >= u.binCountX || localY >= u.binCountY) {
    return;
  }

  let binIndex = localY * u.binCountX + localX;
  atomicAdd(&bins[binIndex], 1u);
}

@compute @workgroup_size(256)
fn reduceMax(@builtin(global_invocation_id) gid: vec3<u32>) {
  let binTotal = u.binCountX * u.binCountY;
  let i = gid.x;
  if (i >= binTotal) {
    return;
  }

  let v = atomicLoad(&bins[i]);
  atomicMax(&maxBuf.value, v);
}

`,md=`struct RenderUniforms {
  plotOriginPx: vec2<u32>,
  plotSizePx: vec2<u32>,
  binSizePx: u32,
  binCountX: u32,
  binCountY: u32,
  normalization: u32,
  _pad: vec2<u32>,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> bins: array<u32>;
@group(0) @binding(2) var<storage, read> maxBuf: array<u32>;
@group(0) @binding(3) var lutTex: texture_2d<f32>;

struct VsOut {
  @builtin(position) position: vec4f,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  // Fullscreen triangle (covers clip space).
  // (0,0)->(-1,-1), (2,0)->(3,-1), (0,2)->(-1,3)
  var pos = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f(3.0, -1.0),
    vec2f(-1.0, 3.0)
  );
  var out: VsOut;
  out.position = vec4f(pos[vid], 0.0, 1.0);
  return out;
}

fn applyNormalization(count: f32, maxCount: f32, mode: u32) -> f32 {
  if (maxCount <= 0.0) {
    return 0.0;
  }
  let t = clamp(count / maxCount, 0.0, 1.0);
  if (mode == 1u) { // sqrt
    return sqrt(t);
  }
  if (mode == 2u) { // log
    // log1p(count) / log1p(max)
    return clamp(log(1.0 + count) / max(1e-9, log(1.0 + maxCount)), 0.0, 1.0);
  }
  return t; // linear
}

@fragment
fn fsMain(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  // pos.xy is framebuffer pixel coords (device px) with origin top-left.
  let x = pos.x;
  let y = pos.y;

  let left = f32(u.plotOriginPx.x);
  let top = f32(u.plotOriginPx.y);
  // plot scissor also applied on CPU; keep a guard anyway.
  if (x < left || y < top) {
    return vec4f(0.0);
  }

  let localX = u32((x - left) / f32(u.binSizePx));
  let localY = u32((y - top) / f32(u.binSizePx));
  if (localX >= u.binCountX || localY >= u.binCountY) {
    return vec4f(0.0);
  }

  let idx = localY * u.binCountX + localX;
  let c = f32(bins[idx]);
  let maxC = f32(maxBuf[0]);

  let t = applyNormalization(c, maxC, u.normalization);
  let lutX = i32(round(t * 255.0));
  let lut = textureLoad(lutTex, vec2<i32>(lutX, 0), 0);
  return vec4f(lut.rgb, 1.0);
}

`,$b="bgra8unorm",ro=(e,t,n)=>Math.min(n,Math.max(t,e|0)),Xb=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},Hb=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1},jb=e=>{const{canvasWidth:t,canvasHeight:n,devicePixelRatio:i}=e,r=e.left*i,a=t-e.right*i,o=e.top*i,s=n-e.bottom*i,l=ro(Math.floor(r),0,Math.max(0,t)),c=ro(Math.floor(o),0,Math.max(0,n)),f=ro(Math.ceil(a),0,Math.max(0,t)),u=ro(Math.ceil(s),0,Math.max(0,n)),d=Math.max(0,f-l),m=Math.max(0,u-c);return{x:l,y:c,w:d,h:m}},qb=e=>e==="sqrt"?1:e==="log"?2:0,pd=new Uint32Array([0]).buffer;function Kb(e,t){let n=!1;const i=t?.targetFormat??$b,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]}),l=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"read-only-storage"}},{binding:3,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float"}}]}),c=cn(e,128,{label:"scatterDensity/computeUniforms"}),f=new ArrayBuffer(128),u=new Float32Array(f,0,20),d=new Uint32Array(f),m=cn(e,48,{label:"scatterDensity/renderUniforms"}),p=new ArrayBuffer(48),y=new Uint32Array(p),b=es(e,Yb,"scatterDensityBinning.wgsl",o),w=e.createPipelineLayout({bindGroupLayouts:[s]}),M=Ai(e,{label:"scatterDensity/binPointsPipeline",layout:w,compute:{module:b,entryPoint:"binPoints"}},o),h=Ai(e,{label:"scatterDensity/reduceMaxPipeline",layout:w,compute:{module:b,entryPoint:"reduceMax"}},o),x=Nn(e,{label:"scatterDensity/renderPipeline",bindGroupLayouts:[l],vertex:{code:md,label:"scatterDensityColormap.wgsl"},fragment:{code:md,label:"scatterDensityColormap.wgsl",formats:i,blend:void 0},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let g=null,S=null,N=0,v=null,F=null,P="",B=null,R=null,C=null,I=-1,O=0,T=0,A=0,G=0,L=0,_=null,$=0,U=0,E=2,k=0,V=Number.NaN,Y=Number.NaN,q=Number.NaN,X=Number.NaN,K=Number.NaN,te=Number.NaN,D=Number.NaN,J=!0,se=!1,re=new Uint32Array(0);const H=()=>{if(n)throw new Error("ScatterDensityRenderer is disposed.")},xe=Ce=>{const ze=Lf(Ce.densityColormap);if(v||(v=e.createTexture({label:"scatterDensity/lutTexture",size:{width:256,height:1,depthOrArrayLayers:1},format:"rgba8unorm",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST}),F=v.createView(),P=""),ze===P)return;const Se=xu(Ce.densityColormap);e.queue.writeTexture({texture:v},Se,{bytesPerRow:256*4,rowsPerImage:1},{width:256,height:1,depthOrArrayLayers:1}),P=ze},ge=(Ce,ze)=>{const Se=Math.max(1,Ce|0)*Math.max(1,ze|0);if(g&&S&&Se<=N)return;const we=Math.max(1,Se);if(N=Math.max(256,Xb(we)),g){try{g.destroy()}catch{}g=null}if(S){try{S.destroy()}catch{}S=null}g=e.createBuffer({label:"scatterDensity/binsBuffer",size:N*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),S=e.createBuffer({label:"scatterDensity/maxBuffer",size:4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),re=new Uint32Array(N),B=null,R=null,J=!0},ve=()=>{!g||!S||!F||!C||(B||(B=e.createBindGroup({label:"scatterDensity/computeBindGroup",layout:s,entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:C}},{binding:2,resource:{buffer:g}},{binding:3,resource:{buffer:S}}]})),R||(R=e.createBindGroup({label:"scatterDensity/renderBindGroup",layout:l,entries:[{binding:0,resource:{buffer:m}},{binding:1,resource:{buffer:g}},{binding:2,resource:{buffer:S}},{binding:3,resource:F}]})))};return{prepare:(Ce,ze,Se,we,de,Ae,Ge,me,Ne,ae)=>{H(),se=!0;const ie=jb(me),Fe=me.devicePixelRatio,Ue=Number.isFinite(Ce.binSize)?Math.max(1e-6,Ce.binSize):2,Oe=Math.max(1,Math.round(Ue*(Number.isFinite(Fe)&&Fe>0?Fe:1))),lt=Math.max(1,Math.ceil(ie.w/Oe)),Me=Math.max(1,Math.ceil(ie.h/Oe));ge(lt,Me),xe(Ce);const je=qb(Ce.densityNormalization),Ye=Ne,rt=Ye?.xMin??0,Nt=Ye?.xMax??1,gt=Ye?.yMin??0,ut=Ye?.yMax??1,{a:zt,b:Je}=Ae.kind==="log"?bn(Ae):di(Ae,rt,Nt),{a:At,b:ct}=Ge.kind==="log"?bn(Ge):di(Ge,gt,ut),{logFlags:le,logBaseX:Ie,logBaseY:Re}=Kn(Ae,Ge);C!==ze&&(C=ze,B=null,R=null,J=!0),I!==Se&&(I=Se,J=!0),(O!==we||T!==de)&&(O=we,T=de,J=!0),(A!==Oe||G!==lt||L!==Me)&&(A=Oe,G=lt,L=Me,J=!0),(!_||_.x!==ie.x||_.y!==ie.y||_.w!==ie.w||_.h!==ie.h)&&(_=ie,J=!0),($!==me.canvasWidth||U!==me.canvasHeight)&&($=me.canvasWidth,U=me.canvasHeight,J=!0),E!==je&&(E=je,J=!0),(q!==zt||X!==Je||K!==At||te!==ct||k!==le||V!==Ie||Y!==Re)&&(q=zt,X=Je,K=At,te=ct,k=le,V=Ie,Y=Re,J=!0),ae!==void 0&&D!==ae&&(D=ae,J=!0),Hb(u,zt,Je,At,ct),u[16]=me.canvasWidth>0?me.canvasWidth:1,u[17]=me.canvasHeight>0?me.canvasHeight:1,u[18]=Ie,u[19]=Re,d[20]=le>>>0,d[21]=0,d[22]=ie.x>>>0,d[23]=ie.y>>>0,d[24]=ie.w>>>0,d[25]=ie.h>>>0,d[26]=Oe>>>0,d[27]=lt>>>0,d[28]=Me>>>0,d[29]=(Math.max(0,we)|0)>>>0,d[30]=(Math.max(0,de)|0)>>>0,d[31]=je>>>0,fn(e,c,f),y[0]=ie.x>>>0,y[1]=ie.y>>>0,y[2]=ie.w>>>0,y[3]=ie.h>>>0,y[4]=Oe>>>0,y[5]=lt>>>0,y[6]=Me>>>0,y[7]=je>>>0,fn(e,m,p),ve()},encodeCompute:Ce=>{if(H(),!se||!J)return;if(!g||!S){J=!1;return}if(I<=0){re&&N>0&&(e.queue.writeBuffer(g,0,re.buffer,0,N*4),e.queue.writeBuffer(S,0,pd)),J=!1;return}if(!B){J=!1;return}if(!_||_.w<=0||_.h<=0){J=!1;return}e.queue.writeBuffer(g,0,re.buffer,0,N*4),e.queue.writeBuffer(S,0,pd);const ze=G*L|0,Se=Math.max(0,T-O|0),we=Ce.beginComputePass({label:"scatterDensity/computePass"});we.setBindGroup(0,B),we.setPipeline(M);const de=256,Ae=Math.ceil(Se/de);Ae>0&&we.dispatchWorkgroups(Ae),we.setPipeline(h);const Ge=Math.ceil(ze/de);Ge>0&&we.dispatchWorkgroups(Ge),we.end(),J=!1},render:Ce=>{H(),se&&(I<=0||!R||!_||!F||_.w<=0||_.h<=0||(Ce.setScissorRect(_.x,_.y,_.w,_.h),Ce.setPipeline(x),Ce.setBindGroup(0,R),Ce.draw(3),$>0&&U>0&&Ce.setScissorRect(0,0,$,U)))},dispose:()=>{if(!n){n=!0;try{c.destroy()}catch{}try{m.destroy()}catch{}if(g)try{g.destroy()}catch{}if(S)try{S.destroy()}catch{}if(g=null,S=null,N=0,v)try{v.destroy()}catch{}v=null,F=null,B=null,R=null,C=null}}}}const hd=`// pie.wgsl
// Instanced anti-aliased pie-slice shader (instanced quad + SDF mask).
//
// - Per-instance vertex input:
//   - center        = vec2<f32> slice center (transformed by VSUniforms.transform)
//   - startAngleRad = f32 start angle in radians
//   - endAngleRad   = f32 end angle in radians
//   - radiiPx       = vec2<f32>(innerRadiusPx, outerRadiusPx) in *device pixels*
//   - color         = vec4<f32> RGBA color in [0..1]
//
// - Draw call: draw(6, instanceCount) using triangle-list expansion in VS
//
// - Uniforms:
//   - @group(0) @binding(0): VSUniforms { transform, viewportPx }
//
// Notes:
// - The quad is expanded in clip space using \`radiusPx\` and \`viewportPx\`.
// - Fragment uses an SDF mask for the circle boundary + an angular wedge mask.
// - Fully outside fragments are discarded to avoid unnecessary blending work.
//
// Conventions: matches other shaders in this repo (vsMain/fsMain, group 0 bindings,
// and explicit uniform padding/alignment where needed).

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586; // 2*pi

struct VSUniforms {
  transform: mat4x4<f32>,
  viewportPx: vec2<f32>,
  // Pad to 16-byte alignment (mat4x4 is 64B; vec2 adds 8B; pad to 80B).
  _pad0: vec2<f32>,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct VSIn {
  @location(0) center: vec2<f32>,
  @location(1) startAngleRad: f32,
  @location(2) endAngleRad: f32,
  @location(3) radiiPx: vec2<f32>, // (innerPx, outerPx)
  @location(4) color: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) localPx: vec2<f32>,
  @location(1) startAngleRad: f32,
  @location(2) endAngleRad: f32,
  @location(3) radiiPx: vec2<f32>,
  @location(4) color: vec4<f32>,
};

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  // Fixed local corners for 2 triangles (triangle-list).
  // \`localNdc\` is a quad in [-1, 1]^2; we convert it to pixel offsets via radiusPx.
  let localNdc = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );

  let corner = localNdc[vertexIndex];
  let outerPx = in.radiiPx.y;
  let localPx = corner * outerPx;

  // Convert pixel offset to clip-space offset.
  // Clip space spans [-1, 1] across the viewport, so px -> clip is (2 / viewportPx).
  let localClip = localPx * (2.0 / vsUniforms.viewportPx);

  let centerClip = (vsUniforms.transform * vec4<f32>(in.center, 0.0, 1.0)).xy;

  var out: VSOut;
  out.clipPosition = vec4<f32>(centerClip + localClip, 0.0, 1.0);
  out.localPx = localPx;
  out.startAngleRad = in.startAngleRad;
  out.endAngleRad = in.endAngleRad;
  out.radiiPx = in.radiiPx;
  out.color = in.color;
  return out;
}

fn wrapToTau(theta: f32) -> f32 {
  // Maps theta to [0, TAU). (Input often comes from atan2 in [-PI, PI].)
  return select(theta, theta + TAU, theta < 0.0);
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  let p = in.localPx;
  let r = length(p);

  let innerPx = in.radiiPx.x;
  let outerPx = in.radiiPx.y;

  // --- Radial mask: ring between inner and outer radii (inner==0 => pie) ---
  // Positive inside the ring, negative outside.
  let radialDist = min(r - innerPx, outerPx - r);
  let radialW = fwidth(radialDist);
  let radialA = smoothstep(-radialW, radialW, radialDist);

  if (radialA <= 0.0) {
    discard;
  }

  // Compute fragment angle in [0, TAU).
  let angle = wrapToTau(atan2(p.y, p.x));

  // --- Angular mask: wedge between start/end angles with wrap ---
  let start = in.startAngleRad;
  let end = in.endAngleRad;

  // Compute span in [0, 2π) with wrap.
  var span = end - start;
  span = span + select(0.0, TAU, span < 0.0);

  // Compute rel in [0, 2π) with wrap.
  var rel = angle - start;
  rel = rel + select(0.0, TAU, rel < 0.0);

  let inside = rel <= span;

  // Signed angular distance (in radians) to nearest boundary.
  // - Inside: +min(rel, span-rel)
  // - Outside: -min(rel-span, 2π-rel)
  let dIn = min(rel, max(span - rel, 0.0));
  let dOutA = max(rel - span, 0.0);
  let dOutB = max(TAU - rel, 0.0);
  let dOut = min(dOutA, dOutB);

  let signedAngleDist = select(-dOut, dIn, inside);

  // Convert to approximate pixel distance to the boundary ray.
  // (For small angles, perpendicular distance to a ray ≈ r * angle.)
  let angleDistPx = signedAngleDist * max(r, 1.0);

  let angW = fwidth(angleDistPx);
  let angularA = smoothstep(-angW, angW, angleDistPx);

  let aOut = radialA * angularA;
  if (aOut <= 0.0) {
    discard;
  }

  return vec4<f32>(in.color.rgb, in.color.a * aOut);
}

`,Zb="bgra8unorm",Po=40,hl=Po/4,zr=Math.PI*2,yd=e=>Math.min(1,Math.max(0,e)),ao=(e,t,n)=>Math.min(n,Math.max(t,e|0)),gd=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},yl=e=>{if(!Number.isFinite(e))return 0;const t=e%zr;return t<0?t+zr:t},Qb=(e,t)=>{const n=Mn(e);if(n)return[n[0],n[1],n[2],yd(n[3])];const i=Mn(t);return i?[i[0],i[1],i[2],yd(i[3])]:[0,0,0,1]},Aa=(e,t)=>{if(typeof e=="number")return Number.isFinite(e)?e:null;if(typeof e!="string")return null;const n=e.trim();if(n.length===0)return null;if(n.endsWith("%")){const r=Number.parseFloat(n.slice(0,-1));return Number.isFinite(r)?r/100*t:null}const i=Number.parseFloat(n);return Number.isFinite(i)?i:null},Jb=(e,t,n)=>{const i=e?.[0]??"50%",r=e?.[1]??"50%",a=Aa(i,t),o=Aa(r,n);return{x:Number.isFinite(a)?a:t*.5,y:Number.isFinite(o)?o:n*.5}},ev=e=>Array.isArray(e),tv=(e,t)=>{if(e==null)return{inner:0,outer:t*.7};if(ev(e)){const r=Aa(e[0],t),a=Aa(e[1],t),o=Math.max(0,Number.isFinite(r)?r:0),s=Math.max(o,Number.isFinite(a)?a:t*.7);return{inner:o,outer:Math.min(t,s)}}const n=Aa(e,t),i=Math.max(0,Number.isFinite(n)?n:t*.7);return{inner:0,outer:Math.min(t,i)}},nv=e=>{const{canvasWidth:t,canvasHeight:n,devicePixelRatio:i}=e,r=e.left*i,a=t-e.right*i,o=e.top*i,s=n-e.bottom*i,l=ao(Math.floor(r),0,Math.max(0,t)),c=ao(Math.floor(o),0,Math.max(0,n)),f=ao(Math.ceil(a),0,Math.max(0,t)),u=ao(Math.ceil(s),0,Math.max(0,n)),d=Math.max(0,f-l),m=Math.max(0,u-c);return{x:l,y:c,w:d,h:m}},iv=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);function rv(e,t){let n=!1;const i=t?.targetFormat??Zb,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,80,{label:"pieRenderer/vsUniforms"}),c=new ArrayBuffer(80),f=new Float32Array(c),u=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),d=Nn(e,{label:"pieRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:hd,label:"pie.wgsl",buffers:[{arrayStride:Po,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32x2",offset:0},{shaderLocation:1,format:"float32",offset:8},{shaderLocation:2,format:"float32",offset:12},{shaderLocation:3,format:"float32x2",offset:16},{shaderLocation:4,format:"float32x4",offset:24}]}]},fragment:{code:hd,label:"pie.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let m=null,p=0,y=new ArrayBuffer(0),b=new Float32Array(y),w=0,M=0,h=null;const x=()=>{if(n)throw new Error("PieRenderer is disposed.")},g=N=>{if(N<=b.length)return;const v=Math.max(8,gd(N));y=new ArrayBuffer(v*4),b=new Float32Array(y)},S=(N,v)=>{const F=Number.isFinite(N)&&N>0?N:1,P=Number.isFinite(v)&&v>0?v:1;f.set(iv,0),f[16]=F,f[17]=P,f[18]=0,f[19]=0,fn(e,l,c)};return{prepare:(N,v)=>{x();const F=v.devicePixelRatio,P=F>0&&Number.isFinite(F)?F:1;w=v.canvasWidth,M=v.canvasHeight,S(v.canvasWidth,v.canvasHeight),h=nv(v);const B=v.canvasWidth/P,R=v.canvasHeight/P;if(!(B>0)||!(R>0)){p=0;return}const C=B-v.left-v.right,I=R-v.top-v.bottom;if(!(C>0)||!(I>0)){p=0;return}const O=.5*Math.min(C,I);if(!(O>0)){p=0;return}const T=Jb(N.center,C,I),A=v.left+T.x,G=v.top+T.y,L=A/B*2-1,_=1-G/R*2;if(!Number.isFinite(L)||!Number.isFinite(_)){p=0;return}const $=tv(N.radius,O),U=Math.max(0,Math.min($.inner,$.outer)),E=Math.max(U,$.outer),k=U*P,V=E*P;if(!(V>0)){p=0;return}let Y=0,q=0;for(let H=0;H<N.data.length;H++){const xe=N.data[H],ge=xe?.value;typeof ge=="number"&&Number.isFinite(ge)&&ge>0&&xe.visible!==!1&&(Y+=ge,q++)}if(!(Y>0)||q===0){p=0;return}g(q*hl);const X=b,K=typeof N.startAngle=="number"&&Number.isFinite(N.startAngle)?N.startAngle:90;let te=yl(K*Math.PI/180),D=0,J=0,se=0;for(let H=0;H<N.data.length;H++){const xe=N.data[H],ge=xe?.value;if(typeof ge!="number"||!Number.isFinite(ge)||ge<=0||xe.visible===!1)continue;se++;const ve=se===q;let Ce=ge/Y*zr;if(ve?Ce=Math.max(0,zr-D):Ce=Math.max(0,Math.min(zr,Ce)),D+=Ce,!(Ce>0))continue;const ze=te,Se=q===1?te+zr:yl(te+Ce);te=yl(te+Ce);const[we,de,Ae,Ge]=Qb(xe.color,N.color);X[J+0]=L,X[J+1]=_,X[J+2]=ze,X[J+3]=Se,X[J+4]=k,X[J+5]=V,X[J+6]=we,X[J+7]=de,X[J+8]=Ae,X[J+9]=Ge,J+=hl}p=J/hl;const re=Math.max(4,p*Po);if(!m||m.size<re){const H=Math.max(Math.max(4,gd(re)),m?m.size:0);if(m)try{m.destroy()}catch{}m=e.createBuffer({label:"pieRenderer/instanceBuffer",size:H,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}m&&p>0&&e.queue.writeBuffer(m,0,y,0,p*Po)},render:N=>{x(),!(!m||p===0)&&(h&&w>0&&M>0&&N.setScissorRect(h.x,h.y,h.w,h.h),N.setPipeline(d),N.setBindGroup(0,u),N.setVertexBuffer(0,m),N.draw(6,p),h&&w>0&&M>0&&N.setScissorRect(0,0,w,M))},dispose:()=>{if(!n){if(n=!0,m)try{m.destroy()}catch{}m=null,p=0;try{l.destroy()}catch{}w=0,M=0,h=null}}}}const xd=`// heatmap.wgsl — Uniform data-space heatmap (texture + colormap LUT).
//
// One data-space quad (6 verts). VS places corners via signed origin+extent so
// UV (0,0) always maps to cell (0,0) even when xStep/yStep are negative (matches
// heatmapCellIndex / heatmapHitTest on CPU).
// FS: textureLoad raw z (r32float) → normalize → sample 1D LUT.
// ringStart: modular column ring for spectrogram streaming (strategy C).

struct VSUniforms {
  transform  : mat4x4<f32>, // (log-)data-coord → clip-space
  // Signed grid placement (not sorted AABB):
  //   p = gridOrigin + uv * gridExtent
  gridOrigin : vec2<f32>,   // cell (0,0) min-corner after cellAnchor
  gridExtent : vec2<f32>,   // (columns*xStep, rows*yStep) — may be negative
  logBaseX   : f32,
  logBaseY   : f32,
  logFlags   : u32,         // bit0 = log X, bit1 = log Y
  _pad0      : u32,
};
// layout: mat4=64 + origin=8 + extent=8 + 4+4+4+4 = 96 bytes

struct FSUniforms {
  zMin         : f32,
  zMax         : f32,
  opacity      : f32,
  // 0 = linear, 1 = log
  zScaleMode   : u32,
  // 0 = transparent, 1 = lowest, 2 = highest
  nullHandling : u32,
  columns      : u32,
  rows         : u32,
  // Oldest logical column lives at this texel X (modular ring). 0 = linear.
  ringStart    : u32,
  // UV inset for cellGap (0 = none)
  gapTexels    : f32,
  _pad1        : f32,
  _pad2        : f32,
  _pad3        : f32,
};
// 48 bytes

@group(0) @binding(0) var<uniform> vsUniforms : VSUniforms;
@group(0) @binding(1) var<uniform> fsUniforms : FSUniforms;
@group(0) @binding(2) var zTex : texture_2d<f32>;
@group(0) @binding(3) var lutTex : texture_2d<f32>;

struct VSOut {
  @builtin(position) clipPosition : vec4<f32>,
  @location(0) uv : vec2<f32>, // 0..1 across grid (u = col index frac, v = row)
};

fn canLogProject(p : vec2<f32>) -> bool {
  let flags = vsUniforms.logFlags;
  if ((flags & 1u) != 0u && p.x <= 0.0) {
    return false;
  }
  if ((flags & 2u) != 0u && p.y <= 0.0) {
    return false;
  }
  return true;
}

fn projectData(p : vec2<f32>) -> vec2<f32> {
  let flags = vsUniforms.logFlags;
  if (flags == 0u) {
    return p;
  }
  var x = p.x;
  var y = p.y;
  if ((flags & 1u) != 0u) {
    x = log(x) / log(vsUniforms.logBaseX);
  }
  if ((flags & 2u) != 0u) {
    y = log(y) / log(vsUniforms.logBaseY);
  }
  return vec2<f32>(x, y);
}

// 6-vertex unit quad: uv in [0,1]^2 covering the grid.
fn quadUv(vid : u32) -> vec2<f32> {
  switch (vid) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

@vertex
fn vsMain(@builtin(vertex_index) vid : u32) -> VSOut {
  let uv = quadUv(vid);
  // Signed placement: u=0 is always column 0 (not axis-sorted left edge).
  let p = vsUniforms.gridOrigin + uv * vsUniforms.gridExtent;

  var out : VSOut;
  out.uv = uv;

  if (!canLogProject(p)) {
    // Degenerate off-screen for log-invalid corners.
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }

  let pp = projectData(p);
  out.clipPosition = vsUniforms.transform * vec4<f32>(pp.x, pp.y, 0.0, 1.0);
  return out;
}

fn normalizeZ(z : f32) -> f32 {
  let zMin = fsUniforms.zMin;
  let zMax = fsUniforms.zMax;
  if (fsUniforms.zScaleMode == 1u) {
    // log
    if (!(z > 0.0) || !(zMin > 0.0) || !(zMax > 0.0)) {
      return -1.0; // sentinel → nullHandling
    }
    let lz = log(z);
    let l0 = log(zMin);
    let l1 = log(zMax);
    if (l0 == l1) {
      return 0.0;
    }
    return clamp((lz - l0) / (l1 - l0), 0.0, 1.0);
  }
  if (zMin == zMax) {
    return 0.0;
  }
  return clamp((z - zMin) / (zMax - zMin), 0.0, 1.0);
}

@fragment
fn fsMain(in : VSOut) -> @location(0) vec4f {
  let cols = fsUniforms.columns;
  let rows = fsUniforms.rows;
  if (cols == 0u || rows == 0u) {
    return vec4f(0.0);
  }

  // UV → logical texel: u=0 → column 0, v=0 → row 0 (matches heatmapCellIndex).
  let u = in.uv.x;
  let v = in.uv.y;

  let gap = fsUniforms.gapTexels;
  if (gap > 0.0) {
    let fx = u * f32(cols);
    let fy = v * f32(rows);
    let localX = fract(fx);
    let localY = fract(fy);
    // Approximate: discard near cell borders in UV space
    let border = clamp(gap * 0.5 / max(f32(cols), 1.0), 0.0, 0.45);
    if (localX < border || localX > (1.0 - border) || localY < border || localY > (1.0 - border)) {
      return vec4f(0.0);
    }
  }

  let logicalIx = u32(clamp(floor(u * f32(cols)), 0.0, f32(cols - 1u)));
  let iy = i32(clamp(floor(v * f32(rows)), 0.0, f32(rows - 1u)));
  // Modular ring: logical col 0 (oldest after scroll) is at texture ringStart.
  let texIx = i32((logicalIx + fsUniforms.ringStart) % cols);

  let zSample = textureLoad(zTex, vec2<i32>(texIx, iy), 0).r;

  // Non-finite detection: compare with self (NaN != NaN).
  if (zSample != zSample) {
    if (fsUniforms.nullHandling == 1u) {
      let lut = textureLoad(lutTex, vec2<i32>(0, 0), 0);
      return vec4f(lut.rgb, lut.a * fsUniforms.opacity);
    }
    if (fsUniforms.nullHandling == 2u) {
      let lut = textureLoad(lutTex, vec2<i32>(255, 0), 0);
      return vec4f(lut.rgb, lut.a * fsUniforms.opacity);
    }
    return vec4f(0.0);
  }

  var t = normalizeZ(zSample);
  if (t < 0.0) {
    if (fsUniforms.nullHandling == 1u) {
      t = 0.0;
    } else if (fsUniforms.nullHandling == 2u) {
      t = 1.0;
    } else {
      return vec4f(0.0);
    }
  }

  let lutX = i32(round(t * 255.0));
  let lut = textureLoad(lutTex, vec2<i32>(lutX, 0), 0);
  return vec4f(lut.rgb, lut.a * fsUniforms.opacity);
}
`,av="bgra8unorm",bd=256,vd=e=>Math.min(1,Math.max(0,e)),ov=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1},sv=e=>e==="lowest"?1:e==="highest"?2:0;function lv(e,t,n,i){const r=new Float32Array(new ArrayBuffer(i*n*4)),a=e.length;for(let o=0;o<n;o++){const s=o*t,l=o*i;for(let c=0;c<t;c++){const f=s+c;r[l+c]=f<a?Number(e[f]):Number.NaN}}return r}function uv(e,t,n){const i=au(1),r=new Float32Array(new ArrayBuffer(i*n*4));for(let a=0;a<n;a++){const o=t*n+a,s=o<e.length?Number(e[o]):Number.NaN;r[a*i]=Number.isFinite(s)?s:Number.NaN}return{data:r,paddedColumns:i,bytesPerRow:i*4}}function au(e){const t=e*4,n=Math.ceil(t/bd)*bd;return Math.max(e,n/4)}function cv(e,t){let n=!1;const i=t?.targetFormat??av,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=cn(e,96,{label:"heatmap/vsUniforms"}),l=new Float32Array(24),c=new Uint32Array(l.buffer),f=cn(e,48,{label:"heatmap/fsUniforms"}),u=new Float32Array(12),d=new Uint32Array(u.buffer),m=e.createBindGroupLayout({label:"heatmap/bindGroupLayout",entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:2,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"unfilterable-float",viewDimension:"2d"}},{binding:3,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float",viewDimension:"2d"}}]}),p=Nn(e,{label:"heatmap/pipeline",bindGroupLayouts:[m],vertex:{code:xd,label:"heatmap.wgsl"},fragment:{code:xd,label:"heatmap.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let y=null,b=null,w=null,M=null,h=null,x=0,g=0,S=0,N=null,v=0,F=null,P=0,B=0,R=0,C=0,I="",O=!1,T=!1,A=0;const G=()=>{if(n)throw new Error("HeatmapRenderer is disposed.")},L=()=>{if(y)try{y.destroy()}catch{}y=null,b=null,h=null,x=0,g=0,S=0,A=0},_=k=>{const V=Lf(k.colormap);if(w||(w=e.createTexture({label:"heatmap/lutTexture",size:{width:256,height:1,depthOrArrayLayers:1},format:"rgba8unorm",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST}),M=w.createView(),I=""),V===I)return;const Y=xu(k.colormap);e.queue.writeTexture({texture:w},Y,{bytesPerRow:256*4,rowsPerImage:1},{width:256,height:1,depthOrArrayLayers:1}),I=V,C+=1},$=(k,V)=>{if(y&&x===k&&g===V)return!1;L();const Y=au(k);return y=e.createTexture({label:"heatmap/zTexture",size:{width:k,height:V,depthOrArrayLayers:1},format:"r32float",usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST}),b=y.createView(),x=k,g=V,S=Y,N=null,v=0,A=0,h=null,!0},U=(k,V,Y,q)=>{if(!y)return;const X=S>0?S:au(V),K=lv(k,V,Y,X);e.queue.writeTexture({texture:y},K,{bytesPerRow:X*4,rowsPerImage:Y},{width:V,height:Y,depthOrArrayLayers:1}),P+=1,N=k,v=q,A=0},E=()=>{!b||!M||h||(h=e.createBindGroup({label:"heatmap/bindGroup",layout:m,entries:[{binding:0,resource:{buffer:s}},{binding:1,resource:{buffer:f}},{binding:2,resource:b},{binding:3,resource:M}]}))};return{prepare:(k,V,Y,q,X)=>{if(G(),O=!0,T=!1,!k.drawable||k.visible===!1){F=k;return}const{data:K}=k,te=K.columns|0,D=K.rows|0;if(te<1||D<1){F=k;return}_(k);const J=$(te,D),se=K.z,re=te*D,H=F!==k;let xe=J||N!==se;if(!xe&&H){const Fe=Vs(se,re);Fe!==v?U(se,te,D,Fe):v=Fe}else xe&&U(se,te,D,Vs(se,re));F=k;const ge=k.rawBounds??bu(K,k.cellAnchor),ve=us(K,k.cellAnchor),{a:Ce,b:ze}=V.kind==="log"?bn(V):di(V,ge.xMin,ge.xMax),{a:Se,b:we}=Y.kind==="log"?bn(Y):di(Y,ge.yMin,ge.yMax),{logFlags:de,logBaseX:Ae,logBaseY:Ge}=Kn(V,Y);ov(l,Ce,ze,Se,we),l[16]=ve.x0,l[17]=ve.y0,l[18]=ve.xExtent,l[19]=ve.yExtent,l[20]=Ae,l[21]=Ge,c[22]=de>>>0,c[23]=0,fn(e,s,l);const me=vd(k.opacity),Ne=X?.opacityOverride!==void 0?vd(me*X.opacityOverride):me;u[0]=k.zMin,u[1]=k.zMax,u[2]=Ne,d[3]=k.zScale==="log"?1:0,d[4]=sv(k.nullHandling),d[5]=te>>>0,d[6]=D>>>0,d[7]=A>>>0;const ae=Math.max(1,q.canvasWidth/Math.max(1e-6,q.devicePixelRatio)-q.left-q.right),ie=k.cellGapPx>0&&ae>0?Math.min(.4,k.cellGapPx/ae*te):0;u[8]=ie,u[9]=0,u[10]=0,u[11]=0,fn(e,f,u),E(),T=h!=null},render:k=>{n||!O||!T||!h||(k.setPipeline(p),k.setBindGroup(0,h),k.draw(6,1,0,0))},dispose:()=>{if(!n){if(n=!0,L(),w){try{w.destroy()}catch{}w=null,M=null}try{s.destroy()}catch{}try{f.destroy()}catch{}h=null}},uploadColumnStrip:(k,V,Y,q,X)=>{G();const K=Math.max(0,Math.floor(V)),te=Math.max(0,Math.floor(Y)),D=Math.max(0,Math.floor(q));if(K<1||te<1||D<1||!y||x!==D||g!==te)return!1;for(let J=0;J<K;J++){const se=(A+J)%D,{data:re,bytesPerRow:H}=uv(k,J,te);e.queue.writeTexture({texture:y,origin:{x:se,y:0,z:0}},re,{bytesPerRow:H,rowsPerImage:te},{width:1,height:te,depthOrArrayLayers:1}),B+=1,R+=te}return A=(A+K)%D,N=X,v=Vs(X,D*te),!0},resetRing:()=>{G(),A=0,N=null,v=0},getRingStart:()=>A,getZUploadCount:()=>P,getZStripUploadCount:()=>B,getZStripUploadFloats:()=>R,getLutUploadCount:()=>C,hasZTexture:()=>y!=null}}const wd=`// candlestick.wgsl
// Instanced candlestick shader (bodies + wicks):
// - Per-instance vertex input is in **relative domain space** (issue 1.3):
//   - x = timestamp - packingOrigin (f32-safe; ms epoch collapses as absolute f32)
//   - open, close, low, high, bodyWidthDomain (5 more floats)
//   - bodyColor rgba (4 floats)
// - Geometry is expanded in relative domain; VSUniforms.transform maps →clip
//   with origin baked into the translation column (bx' = bx + ax * packingOrigin).
// - wickWidth is also domain units (CSS px converted each frame) so pan/zoom
//   updates uniforms only when instance layout is stable.
// - Draw call: draw(18, instanceCount) using triangle-list expansion in VS
//   - vertices 0-5: body quad (2 triangles)
//   - vertices 6-11: upper wick (2 triangles)
//   - vertices 12-17: lower wick (2 triangles)

struct VSUniforms {
  transform: mat4x4<f32>,
  wickWidth: f32,
  // Independent bases so dual-log X/Y project correctly.
  logBaseX: f32,
  logBaseY: f32,
  // bit0 = log X, bit1 = log Y
  logFlags: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct VSIn {
  @location(0) x: f32,
  @location(1) open: f32,
  @location(2) close: f32,
  @location(3) low: f32,
  @location(4) high: f32,
  @location(5) bodyWidth: f32,
  @location(6) bodyColor: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  // Domain-space body bounds (transform maps to clip)
  let bodyTop = max(in.open, in.close);
  let bodyBottom = min(in.open, in.close);
  let bodyLeft = in.x - in.bodyWidth * 0.5;
  let bodyRight = in.x + in.bodyWidth * 0.5;

  // Wick bounds (wickWidth is domain units converted from CSS px each frame)
  let wickLeft = in.x - vsUniforms.wickWidth * 0.5;
  let wickRight = in.x + vsUniforms.wickWidth * 0.5;

  var pos: vec2<f32>;

  if (vertexIndex < 6u) {
    // Body quad (vertices 0-5)
    let corners = array<vec2<f32>, 6>(
      vec2<f32>(0.0, 0.0),
      vec2<f32>(1.0, 0.0),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(1.0, 0.0),
      vec2<f32>(1.0, 1.0)
    );
    let corner = corners[vertexIndex];
    let bodyMin = vec2<f32>(bodyLeft, bodyBottom);
    let bodyMax = vec2<f32>(bodyRight, bodyTop);
    pos = bodyMin + corner * (bodyMax - bodyMin);
  } else if (vertexIndex < 12u) {
    // Upper wick (vertices 6-11): from bodyTop to high
    let idx = vertexIndex - 6u;
    let corners = array<vec2<f32>, 6>(
      vec2<f32>(0.0, 0.0),
      vec2<f32>(1.0, 0.0),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(1.0, 0.0),
      vec2<f32>(1.0, 1.0)
    );
    let corner = corners[idx];
    let wickMin = vec2<f32>(wickLeft, bodyTop);
    let wickMax = vec2<f32>(wickRight, in.high);
    pos = wickMin + corner * (wickMax - wickMin);
  } else {
    // Lower wick (vertices 12-17): from low to bodyBottom
    let idx = vertexIndex - 12u;
    let corners = array<vec2<f32>, 6>(
      vec2<f32>(0.0, 0.0),
      vec2<f32>(1.0, 0.0),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(0.0, 1.0),
      vec2<f32>(1.0, 0.0),
      vec2<f32>(1.0, 1.0)
    );
    let corner = corners[idx];
    let wickMin = vec2<f32>(wickLeft, in.low);
    let wickMax = vec2<f32>(wickRight, bodyBottom);
    pos = wickMin + corner * (wickMax - wickMin);
  }

  // Log projection per-corner (OHLC stay data-space in instance buffer).
  let flags = vsUniforms.logFlags;
  if (flags != 0u) {
    if ((flags & 1u) != 0u) {
      if (pos.x <= 0.0) {
        var outBad: VSOut;
        outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return outBad;
      }
      pos.x = log(pos.x) / log(vsUniforms.logBaseX);
    }
    if ((flags & 2u) != 0u) {
      if (pos.y <= 0.0) {
        var outBad: VSOut;
        outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return outBad;
      }
      pos.y = log(pos.y) / log(vsUniforms.logBaseY);
    }
  }

  var out: VSOut;
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  out.color = in.bodyColor;
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  return in.color;
}
`,Ym=e=>{const t=e.trim().match(/^(\d+(?:\.\d+)?)%$/);if(!t)return null;const n=Number(t[1])/100;return Number.isFinite(n)?n:null},dv=e=>Array.isArray(e),gr=e=>dv(e)?{timestamp:e[0],open:e[1],close:e[2],low:e[3],high:e[4]}:{timestamp:e.timestamp,open:e.open,close:e.close,low:e.low,high:e.high},$m=e=>{const t=[];for(let i=0;i<e.length;i++){const{timestamp:r}=gr(e[i]);Number.isFinite(r)&&t.push(r)}if(t.length<2)return 1;t.sort((i,r)=>i-r);let n=Number.POSITIVE_INFINITY;for(let i=1;i<t.length;i++){const r=t[i]-t[i-1];r>0&&r<n&&(n=r)}return Number.isFinite(n)&&n>0?n:1};function fv(e,t){return t>e?"up":"down"}function mv(e){const t=e.defaultFraction??.45,n=Number.isFinite(e.bodyWidthDomain)?Math.max(0,e.bodyWidthDomain):0;if(typeof e.tickLength=="number"){const i=e.tickLengthAsDomain;return typeof i=="number"&&Number.isFinite(i)?Math.max(0,i):Number.isFinite(e.tickLength)?Math.max(0,e.tickLength):0}if(typeof e.tickLength=="string"){const i=e.tickLength.trim().match(/^(\d+(?:\.\d+)?)%$/);if(i){const r=Number(i[1])/100;if(Number.isFinite(r))return n*Math.min(1,Math.max(0,r))}return pv(e.tickLength),n*t}return n*t}let Nd=!1;function pv(e){Nd||(Nd=!0,console.warn(`ChartGPU: ohlc tickLength "${e}" is not a percent string (e.g. "45%") or CSS-px number; using default ${.45*100}% of body width.`))}const _r=e=>Math.min(1,Math.max(0,e)),oo=(e,t,n)=>Math.min(n,Math.max(t,e|0)),bi=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},tn=(e,t)=>Math.abs(e-t)<=1e-9*Math.max(1,Math.abs(e),Math.abs(t));function hs(e){const t=e.devicePixelRatio;if(!(t>0))return null;const n=e.canvasWidth/t,i=e.canvasHeight/t,r=n-e.left-e.right,a=i-e.top-e.bottom;return!(r>0)||!(a>0)?null:{plotWidthCss:r,plotHeightCss:a}}function ys(e){const{left:t,right:n,top:i,bottom:r,canvasWidth:a,canvasHeight:o,devicePixelRatio:s}=e,l=t*s,c=a-n*s,f=i*s,u=o-r*s,d=l/a*2-1,m=c/a*2-1,p=1-f/o*2,y=1-u/o*2;return{left:d,right:m,top:p,bottom:y,width:m-d,height:p-y}}function gs(e){const{canvasWidth:t,canvasHeight:n,devicePixelRatio:i}=e,r=e.left*i,a=t-e.right*i,o=e.top*i,s=n-e.bottom*i,l=oo(Math.floor(r),0,Math.max(0,t)),c=oo(Math.floor(o),0,Math.max(0,n)),f=oo(Math.ceil(a),0,Math.max(0,t)),u=oo(Math.ceil(s),0,Math.max(0,n)),d=Math.max(0,f-l),m=Math.max(0,u-c);return{x:l,y:c,w:d,h:m}}function xs(e,t,n,i,r){e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1}function bs(e){const{xScale:t,yScale:n,ax:i,ay:r,clipPerCssX:a,clipPerCssY:o}=e;return{cssWidthToDomainX:s=>{const l=Math.max(0,s)*a;if(!(l>0))return 0;if(t.kind==="log"){const{min:f,max:u}=t.getDomain(),d=Math.sqrt(Math.max(f,Number.MIN_VALUE)*Math.max(u,Number.MIN_VALUE)),m=t.scale(d),p=t.invert(m-l*.5),y=t.invert(m+l*.5);return Number.isFinite(p)&&Number.isFinite(y)?Math.abs(y-p):0}const c=Math.abs(i);return c>1e-20?l/c:0},cssHeightToDomainY:s=>{const l=Math.max(0,s)*Math.abs(o);if(!(l>0))return 0;if(n.kind==="log"){const{min:f,max:u}=n.getDomain(),d=Math.sqrt(Math.max(f,Number.MIN_VALUE)*Math.max(u,Number.MIN_VALUE)),m=n.scale(d),p=n.invert(m-l*.5),y=n.invert(m+l*.5);return Number.isFinite(p)&&Number.isFinite(y)?Math.abs(y-p):0}const c=Math.abs(r);return c>1e-20?l/c:0}}}const hv="bgra8unorm",yv=1,Er=40,sr=Er/4,aa=e=>Mn(e)??[0,0,0,1],gv=$m,xv=e=>e.length===0?{timestamp:Number.NaN,open:Number.NaN,close:Number.NaN,low:Number.NaN,high:Number.NaN}:gr(e[e.length-1]),bv=e=>{for(let t=0;t<e.length;t++){const{timestamp:n}=gr(e[t]);if(Number.isFinite(n))return n}return 0};function vv(e,t){let n=!1;const i=t?.targetFormat??hv,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,80,{label:"candlestickRenderer/vsUniforms"}),c=new ArrayBuffer(80),f=new Float32Array(c),u=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),d=Nn(e,{label:"candlestickRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:wd,label:"candlestick.wgsl",buffers:[{arrayStride:Er,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32",offset:0},{shaderLocation:1,format:"float32",offset:4},{shaderLocation:2,format:"float32",offset:8},{shaderLocation:3,format:"float32",offset:12},{shaderLocation:4,format:"float32",offset:16},{shaderLocation:5,format:"float32",offset:20},{shaderLocation:6,format:"float32x4",offset:24}]}]},fragment:{code:wd,label:"candlestick.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let m=null,p=0,y=new ArrayBuffer(0),b=new Float32Array(y),w=0,M=0,h=null,x=!1,g=null,S=0,N=new ArrayBuffer(0),v=new Float32Array(N),F=null;const P=()=>{if(n)throw new Error("CandlestickRenderer is disposed.")},B=C=>{if(C<=b.length)return;const I=Math.max(8,bi(C));y=new ArrayBuffer(I*4),b=new Float32Array(y)},R=C=>{if(C<=v.length)return;const I=Math.max(8,bi(C));N=new ArrayBuffer(I*4),v=new Float32Array(N)};return{prepare:(C,I,O,T,A,G)=>{if(P(),I.length===0){p=0,S=0,F=null;return}const L=hs(A);if(!L){p=0,S=0,F=null;return}const _=ys(A),$=L.plotWidthCss>0?_.width/L.plotWidthCss:0;w=A.canvasWidth,M=A.canvasHeight,h=gs(A),x=C.style==="hollow";const U=F&&F.data===I?F.categoryStep:gv(I),E=O.kind==="log"?0:F&&F.data===I?F.packingOrigin:bv(I);let k,V;if(O.kind==="log"){const gt=bn(O);k=gt.a,V=gt.b}else{const gt=Number.isFinite(U)&&U>0?U:1,ut=O.scale(E),zt=O.scale(E+gt);k=Number.isFinite(ut)&&Number.isFinite(zt)&&gt!==0?(zt-ut)/gt:0,V=Number.isFinite(ut)?ut:0}const{a:Y,b:q}=bn(T),{logFlags:X,logBaseX:K,logBaseY:te}=Kn(O,T),D=L.plotHeightCss>0?_.height/L.plotHeightCss:0,{cssWidthToDomainX:J}=bs({xScale:O,yScale:T,ax:k,ay:Y,clipPerCssX:$,clipPerCssY:D});let se=0;const re=C.barWidth;if(typeof re=="number")se=J(re);else if(typeof re=="string"){const gt=Ym(re);se=gt==null?0:U*_r(gt)}const H=J(C.barMinWidth),xe=J(C.barMaxWidth);se=Math.min(Math.max(se,H),xe);const ge=C.itemStyle.borderWidth??yv,ve=J(ge),Ce=x?J(C.itemStyle.borderWidth):0,ze=C.itemStyle.upColor,Se=C.itemStyle.downColor,we=C.itemStyle.upBorderColor,de=C.itemStyle.downBorderColor,Ae=xv(I),Ge=F!=null&&m!=null&&F.data===I&&F.dataLength===I.length&&tn(F.lastTimestamp,Ae.timestamp)&&tn(F.lastOpen,Ae.open)&&tn(F.lastClose,Ae.close)&&tn(F.lastLow,Ae.low)&&tn(F.lastHigh,Ae.high)&&tn(F.packingOrigin,E)&&tn(F.categoryStep,U)&&tn(F.bodyWidthDomain,se)&&tn(F.hollowBorderDomain,Ce)&&F.hollowMode===x&&F.upColor===ze&&F.downColor===Se&&F.upBorderColor===we&&F.downBorderColor===de&&F.backgroundColor===G,me=jr({residency:{kind:"privateInstance",gpuBuffer:m,pointCount:F?.instanceCount??0,contentVersion:0,lastRef:F?.data??null},dataRef:I,geometryCacheHit:Ge,appendedThisFrame:!1,needsGrowth:!1}),Ne=new Uint32Array(c),ae=()=>{xs(f,k,V,Y,q),f[16]=ve,f[17]=K,f[18]=te,Ne[19]=X>>>0,fn(e,l,c)};if(me==="skip"&&F){p=F.instanceCount,S=F.hollowInstanceCount,ae();return}const ie=aa(ze),Fe=aa(Se),Ue=aa(we),Oe=aa(de),lt=G?aa(G):[0,0,0,1];ae(),B(I.length*sr);const Me=b;let je=0;x&&R(I.length*sr);const Ye=v;let rt=0;for(let gt=0;gt<I.length;gt++){const{timestamp:ut,open:zt,close:Je,low:At,high:ct}=gr(I[gt]);if(!Number.isFinite(ut)||!Number.isFinite(zt)||!Number.isFinite(Je)||!Number.isFinite(At)||!Number.isFinite(ct))continue;const le=Je>zt,Ie=ut-E;if(x){const Re=le?Ue:Oe;if(Me[je+0]=Ie,Me[je+1]=zt,Me[je+2]=Je,Me[je+3]=At,Me[je+4]=ct,Me[je+5]=se,Me[je+6]=Re[0],Me[je+7]=Re[1],Me[je+8]=Re[2],Me[je+9]=Re[3],je+=sr,le){const pt=Math.max(0,se-2*Ce);Ye[rt+0]=Ie,Ye[rt+1]=zt,Ye[rt+2]=Je,Ye[rt+3]=At,Ye[rt+4]=ct,Ye[rt+5]=pt,Ye[rt+6]=lt[0],Ye[rt+7]=lt[1],Ye[rt+8]=lt[2],Ye[rt+9]=lt[3],rt+=sr}}else{const Re=le?ie:Fe;Me[je+0]=Ie,Me[je+1]=zt,Me[je+2]=Je,Me[je+3]=At,Me[je+4]=ct,Me[je+5]=se,Me[je+6]=Re[0],Me[je+7]=Re[1],Me[je+8]=Re[2],Me[je+9]=Re[3],je+=sr}}p=je/sr,S=rt/sr;const Nt=Math.max(4,p*Er);if(!m||m.size<Nt){const gt=Math.max(Math.max(4,bi(Nt)),m?m.size:0);if(m)try{m.destroy()}catch{}m=e.createBuffer({label:"candlestickRenderer/instanceBuffer",size:gt,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}if(p>0&&e.queue.writeBuffer(m,0,y,0,p*Er),x&&S>0){const gt=Math.max(4,S*Er);if(!g||g.size<gt){const ut=Math.max(Math.max(4,bi(gt)),g?g.size:0);if(g)try{g.destroy()}catch{}g=e.createBuffer({label:"candlestickRenderer/hollowInstanceBuffer",size:ut,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}e.queue.writeBuffer(g,0,N,0,S*Er)}F={data:I,dataLength:I.length,lastTimestamp:Ae.timestamp,lastOpen:Ae.open,lastClose:Ae.close,lastLow:Ae.low,lastHigh:Ae.high,packingOrigin:E,categoryStep:U,bodyWidthDomain:se,hollowBorderDomain:Ce,hollowMode:x,upColor:ze,downColor:Se,upBorderColor:we,downBorderColor:de,backgroundColor:G,instanceCount:p,hollowInstanceCount:S}},invalidateGeometry:()=>{F=null},render:C=>{P(),!(!m||p===0)&&(h&&w>0&&M>0&&C.setScissorRect(h.x,h.y,h.w,h.h),C.setPipeline(d),C.setBindGroup(0,u),C.setVertexBuffer(0,m),C.draw(18,p),x&&g&&S>0&&(C.setVertexBuffer(0,g),C.draw(6,S)),h&&w>0&&M>0&&C.setScissorRect(0,0,w,M))},dispose:()=>{if(!n){if(n=!0,m)try{m.destroy()}catch{}if(m=null,p=0,g)try{g.destroy()}catch{}g=null,S=0;try{l.destroy()}catch{}w=0,M=0,h=null,F=null}}}}const Md=`// ohlc.wgsl
// Instanced thin OHLC bars (stem + open tick + close tick):
// - Per-instance vertex input is in **relative domain space** (same as candlestick):
//   - x = timestamp - packingOrigin (f32-safe; ms epoch collapses as absolute f32)
//   - open, close, low, high, tickLengthDomain (5 more floats)
//   - bodyColor rgba (4 floats)
// - Geometry expanded in relative domain; VSUniforms.transform maps →clip
//   with origin baked into the translation column (bx' = bx + ax * packingOrigin).
// - stemWidth is domain **X** units (CSS px → X) for vertical stem thickness.
// - tickThicknessY is domain **Y** units (CSS px → Y) for open/close tick thickness.
//   These must not share the X conversion: timestamp-scale X widths are huge in price Y
//   and would paint full-height slabs.
// - Draw call: draw(18, instanceCount) using triangle-list expansion in VS
//   - vertices 0-5: vertical stem (low → high)
//   - vertices 6-11: open tick (left of center)
//   - vertices 12-17: close tick (right of center)

struct VSUniforms {
  transform: mat4x4<f32>,
  stemWidth: f32,       // domain X
  tickThicknessY: f32,  // domain Y (full thickness; half applied in VS)
  logBaseX: f32,
  logBaseY: f32,
  // bit0 = log X, bit1 = log Y
  logFlags: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct VSIn {
  @location(0) x: f32,
  @location(1) open: f32,
  @location(2) close: f32,
  @location(3) low: f32,
  @location(4) high: f32,
  @location(5) tickLength: f32,
  @location(6) bodyColor: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) color: vec4<f32>,
};

fn quadCorners(idx: u32) -> vec2<f32> {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0)
  );
  return corners[idx];
}

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  let stemHalf = vsUniforms.stemWidth * 0.5;
  // Horizontal tick thickness in **Y** domain (not stemWidth / domain X).
  let tickHalfH = vsUniforms.tickThicknessY * 0.5;

  var pos: vec2<f32>;

  if (vertexIndex < 6u) {
    // Vertical stem: (x ± stemHalf, low → high)
    let corner = quadCorners(vertexIndex);
    let minP = vec2<f32>(in.x - stemHalf, in.low);
    let maxP = vec2<f32>(in.x + stemHalf, in.high);
    pos = minP + corner * (maxP - minP);
  } else if (vertexIndex < 12u) {
    // Open tick: left of center at y = open
    let idx = vertexIndex - 6u;
    let corner = quadCorners(idx);
    let minP = vec2<f32>(in.x - in.tickLength, in.open - tickHalfH);
    let maxP = vec2<f32>(in.x, in.open + tickHalfH);
    pos = minP + corner * (maxP - minP);
  } else {
    // Close tick: right of center at y = close
    let idx = vertexIndex - 12u;
    let corner = quadCorners(idx);
    let minP = vec2<f32>(in.x, in.close - tickHalfH);
    let maxP = vec2<f32>(in.x + in.tickLength, in.close + tickHalfH);
    pos = minP + corner * (maxP - minP);
  }

  // Log projection per-corner (OHLC stay data-space in instance buffer).
  let flags = vsUniforms.logFlags;
  if (flags != 0u) {
    if ((flags & 1u) != 0u) {
      if (pos.x <= 0.0) {
        var outBad: VSOut;
        outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return outBad;
      }
      pos.x = log(pos.x) / log(vsUniforms.logBaseX);
    }
    if ((flags & 2u) != 0u) {
      if (pos.y <= 0.0) {
        var outBad: VSOut;
        outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return outBad;
      }
      pos.y = log(pos.y) / log(vsUniforms.logBaseY);
    }
  }

  var out: VSOut;
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  out.color = in.bodyColor;
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  return in.color;
}
`,wv="bgra8unorm",Nv=1,Bo=40,gl=Bo/4,Sd=e=>Mn(e)??[0,0,0,1],Mv=$m,Sv=e=>e.length===0?{timestamp:Number.NaN,open:Number.NaN,close:Number.NaN,low:Number.NaN,high:Number.NaN}:gr(e[e.length-1]),Fv=e=>{for(let t=0;t<e.length;t++){const{timestamp:n}=gr(e[t]);if(Number.isFinite(n))return n}return 0};function Cv(e,t){let n=!1;const i=t?.targetFormat??wv,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,96,{label:"ohlcRenderer/vsUniforms"}),c=new ArrayBuffer(96),f=new Float32Array(c),u=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),d=Nn(e,{label:"ohlcRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:Md,label:"ohlc.wgsl",buffers:[{arrayStride:Bo,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32",offset:0},{shaderLocation:1,format:"float32",offset:4},{shaderLocation:2,format:"float32",offset:8},{shaderLocation:3,format:"float32",offset:12},{shaderLocation:4,format:"float32",offset:16},{shaderLocation:5,format:"float32",offset:20},{shaderLocation:6,format:"float32x4",offset:24}]}]},fragment:{code:Md,label:"ohlc.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let m=null,p=0,y=new ArrayBuffer(0),b=new Float32Array(y),w=0,M=0,h=null,x=null;const g=()=>{if(n)throw new Error("OhlcRenderer is disposed.")},S=N=>{if(N<=b.length)return;const v=Math.max(8,bi(N));y=new ArrayBuffer(v*4),b=new Float32Array(y)};return{prepare:(N,v,F,P,B)=>{if(g(),v.length===0){p=0,x=null;return}const R=hs(B);if(!R){p=0,x=null;return}const C=ys(B),I=R.plotWidthCss>0?C.width/R.plotWidthCss:0;w=B.canvasWidth,M=B.canvasHeight,h=gs(B);const O=x&&x.data===v?x.categoryStep:Mv(v),T=F.kind==="log"?0:x&&x.data===v?x.packingOrigin:Fv(v);let A,G;if(F.kind==="log"){const ae=bn(F);A=ae.a,G=ae.b}else{const ae=Number.isFinite(O)&&O>0?O:1,ie=F.scale(T),Fe=F.scale(T+ae);A=Number.isFinite(ie)&&Number.isFinite(Fe)&&ae!==0?(Fe-ie)/ae:0,G=Number.isFinite(ie)?ie:0}const{a:L,b:_}=bn(P),{logFlags:$,logBaseX:U,logBaseY:E}=Kn(F,P),k=R.plotHeightCss>0?C.height/R.plotHeightCss:0,{cssWidthToDomainX:V,cssHeightToDomainY:Y}=bs({xScale:F,yScale:P,ax:A,ay:L,clipPerCssX:I,clipPerCssY:k});let q=0;const X=N.barWidth;if(typeof X=="number")q=V(X);else if(typeof X=="string"){const ae=Ym(X);q=ae==null?0:O*_r(ae)}const K=V(N.barMinWidth),te=V(N.barMaxWidth);q=Math.min(Math.max(q,K),te);const D=typeof N.stemWidth=="number"&&Number.isFinite(N.stemWidth)&&N.stemWidth>0?N.stemWidth:Nv,J=V(D),se=Y(D);let re;typeof N.tickLength=="number"&&Number.isFinite(N.tickLength)&&(re=V(N.tickLength));const H=mv({tickLength:N.tickLength,bodyWidthDomain:q,tickLengthAsDomain:re}),xe=N.itemStyle.upColor,ge=N.itemStyle.downColor,ve=Sv(v),Ce=x!=null&&m!=null&&x.data===v&&x.dataLength===v.length&&tn(x.lastTimestamp,ve.timestamp)&&tn(x.lastOpen,ve.open)&&tn(x.lastClose,ve.close)&&tn(x.lastLow,ve.low)&&tn(x.lastHigh,ve.high)&&tn(x.packingOrigin,T)&&tn(x.categoryStep,O)&&tn(x.bodyWidthDomain,q)&&tn(x.tickLengthDomain,H)&&x.upColor===xe&&x.downColor===ge,ze=jr({residency:{kind:"privateInstance",gpuBuffer:m,pointCount:x?.instanceCount??0,contentVersion:0,lastRef:x?.data??null},dataRef:v,geometryCacheHit:Ce,appendedThisFrame:!1,needsGrowth:!1}),Se=new Uint32Array(c),we=()=>{xs(f,A,G,L,_),f[16]=J,f[17]=se,f[18]=U,f[19]=E,Se[20]=$>>>0,Se[21]=0,Se[22]=0,Se[23]=0,fn(e,l,c)};if(ze==="skip"&&x){p=x.instanceCount,we();return}const de=Sd(xe),Ae=Sd(ge);we(),S(v.length*gl);const Ge=b;let me=0;for(let ae=0;ae<v.length;ae++){const{timestamp:ie,open:Fe,close:Ue,low:Oe,high:lt}=gr(v[ae]);if(!Number.isFinite(ie)||!Number.isFinite(Fe)||!Number.isFinite(Ue)||!Number.isFinite(Oe)||!Number.isFinite(lt))continue;const Me=fv(Fe,Ue)==="up",je=ie-T,Ye=Me?de:Ae;Ge[me+0]=je,Ge[me+1]=Fe,Ge[me+2]=Ue,Ge[me+3]=Oe,Ge[me+4]=lt,Ge[me+5]=H,Ge[me+6]=Ye[0],Ge[me+7]=Ye[1],Ge[me+8]=Ye[2],Ge[me+9]=Ye[3],me+=gl}p=me/gl;const Ne=Math.max(4,p*Bo);if(!m||m.size<Ne){const ae=Math.max(Math.max(4,bi(Ne)),m?m.size:0);if(m)try{m.destroy()}catch{}m=e.createBuffer({label:"ohlcRenderer/instanceBuffer",size:ae,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}p>0&&e.queue.writeBuffer(m,0,y,0,p*Bo),x={data:v,dataLength:v.length,lastTimestamp:ve.timestamp,lastOpen:ve.open,lastClose:ve.close,lastLow:ve.low,lastHigh:ve.high,packingOrigin:T,categoryStep:O,bodyWidthDomain:q,tickLengthDomain:H,upColor:xe,downColor:ge,instanceCount:p}},invalidateGeometry:()=>{x=null},render:N=>{g(),!(!m||p===0)&&(h&&w>0&&M>0&&N.setScissorRect(h.x,h.y,h.w,h.h),N.setPipeline(d),N.setBindGroup(0,u),N.setVertexBuffer(0,m),N.draw(18,p),h&&w>0&&M>0&&N.setScissorRect(0,0,w,M))},dispose:()=>{if(!n){if(n=!0,m)try{m.destroy()}catch{}m=null,p=0;try{l.destroy()}catch{}w=0,M=0,h=null,x=null}}}}const Fd=`// bar.wgsl
// Instanced bar/rect shader:
// - Per-instance vertex input:
//   - rect  = vec4<f32>(x, y, width, height) in DATA DOMAIN space
//   - color = vec4<f32>(r, g, b, a) in [0..1]
// - Draw call: draw(6, instanceCount) using triangle-list expansion in VS
// - Uniforms:
//   - @group(0) @binding(0): VSUniforms { transform }  // domain → clip affine mat4
//
// Rect corners are expanded in domain space, then mapped to clip via:
//   clip = transform * vec4(domainPos, 0, 1)
// where transform encodes xClip = ax*x + bx, yClip = ay*y + by.

struct VSUniforms {
  transform: mat4x4<f32>,
  // Independent bases so dual-log X/Y project correctly.
  logBaseX: f32,
  logBaseY: f32,
  // bit0 = log X, bit1 = log Y
  logFlags: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct VSIn {
  // rect.xy = origin (domain), rect.zw = size (domain width, domain height)
  @location(0) rect: vec4<f32>,
  @location(1) color: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  // Fixed local corners for 2 triangles (triangle-list).
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0)
  );

  // Normalize negative width/height by computing min/max extents (domain space).
  let p0 = in.rect.xy;
  let p1 = in.rect.xy + in.rect.zw;
  let rectMin = min(p0, p1);
  let rectMax = max(p0, p1);
  let rectSize = rectMax - rectMin;

  let corner = corners[vertexIndex];
  let domainPos = rectMin + corner * rectSize;

  // Log projection per-corner (data-space rect → log space → clip affine).
  var pos = domainPos;
  let flags = vsUniforms.logFlags;
  if (flags != 0u) {
    if ((flags & 1u) != 0u) {
      if (pos.x <= 0.0) {
        var outBad: VSOut;
        outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return outBad;
      }
      pos.x = log(pos.x) / log(vsUniforms.logBaseX);
    }
    if ((flags & 2u) != 0u) {
      if (pos.y <= 0.0) {
        var outBad: VSOut;
        outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return outBad;
      }
      pos.y = log(pos.y) / log(vsUniforms.logBaseY);
    }
  }

  var out: VSOut;
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  out.color = in.color;
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  return in.color;
}
`,Av="bgra8unorm",Iv=.01,Pv=.2,ur=32,oa=ur/4,xl=e=>Math.min(1,Math.max(0,e)),Bv=e=>Mn(e)??[0,0,0,1],Cd=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},kv=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1},Rv=e=>{const t=e.trim().match(/^(\d+(?:\.\d+)?)%$/);if(!t)return null;const n=Number(t[1])/100;return Number.isFinite(n)?n:null},sa=e=>{if(typeof e!="string")return"";const t=e.trim();return t.length>0?t:""},Ev=e=>{const t=e.devicePixelRatio;if(!(t>0))return null;const n=e.canvasWidth/t,i=e.canvasHeight/t,r=n-e.left-e.right,a=i-e.top-e.bottom;return!(r>0)||!(a>0)?null:{plotWidthCss:r,plotHeightCss:a}},Tv=e=>{const{left:t,right:n,top:i,bottom:r,canvasWidth:a,canvasHeight:o,devicePixelRatio:s}=e,l=t*s,c=a-n*s,f=i*s,u=o-r*s,d=l/a*2-1,m=c/a*2-1,p=1-f/o*2,y=1-u/o*2;return{left:d,right:m,top:p,bottom:y}},Dv=(e,t)=>{const n=Math.max(1,Math.abs(e),Math.abs(t));return Math.abs(e-t)<=1e-9*n};function zv(e,t){var n;let i=!1;const r=t?.targetFormat??Av,a=t?.sampleCount??1,o=Number.isFinite(a)?Math.max(1,Math.floor(a)):1,s=t?.pipelineCache,l=(n=e.limits)==null?void 0:n.maxBufferSize,c=typeof l=="number"&&Number.isFinite(l)&&l>0?l:256*1024*1024,f=Math.max(1,Math.floor(c/ur)),u=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),d=cn(e,80,{label:"barRenderer/vsUniforms"}),m=new ArrayBuffer(80),p=new Float32Array(m),y=new Uint32Array(m),b=e.createBindGroup({layout:u,entries:[{binding:0,resource:{buffer:d}}]}),w=Nn(e,{label:"barRenderer/pipeline",bindGroupLayouts:[u],vertex:{code:Fd,label:"bar.wgsl",buffers:[{arrayStride:ur,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32x4",offset:0},{shaderLocation:1,format:"float32x4",offset:16}]}]},fragment:{code:Fd,label:"bar.wgsl",formats:r,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:o}},s);let M=null,h=0,x=new ArrayBuffer(0),g=new Float32Array(x);const S=[];let N=null;const v=()=>{if(i)throw new Error("BarRenderer is disposed.")},F=k=>{if(k<=g.length)return;const V=Math.max(8,Cd(k));x=new ArrayBuffer(V*4),g=new Float32Array(x)};let P=Number.NaN,B=Number.NaN,R=Number.NaN,C=Number.NaN,I=0,O=Number.NaN,T=Number.NaN;const A=(k,V,Y,q,X,K,te)=>{P===k&&B===V&&R===Y&&C===q&&I===X&&O===K&&T===te||(kv(p,k,V,Y,q),p[16]=K,p[17]=te,y[18]=X>>>0,y[19]=0,fn(e,d,m),P=k,B=V,R=Y,C=q,I=X,O=K,T=te)},G=k=>{let V=Number.POSITIVE_INFINITY,Y=0,q=!1;for(let K=0;K<k.length;K++){const te=k[K].data,D=He(te);let J=Number.NaN;for(let se=0;se<D;se++){const re=Pe(te,se);if(Number.isFinite(re)){if(Y++,Number.isFinite(J)){const H=re-J;H>0&&H<V?V=H:H<0&&(q=!0)}J=re}}}if(Y<2)return 1;if(!q)return Number.isFinite(V)&&V>0?V:1;S.length=0;const X=5e4;for(let K=0;K<k.length;K++){const te=k[K].data,D=He(te),J=D>X?Math.ceil(D/X):1;for(let se=0;se<D&&S.length<X;se+=J){const re=Pe(te,se);Number.isFinite(re)&&S.push(re)}}if(S.length<2)return Number.isFinite(V)&&V>0?V:1;S.sort((K,te)=>K-te);for(let K=1;K<S.length;K++){const te=S[K]-S[K-1];te>0&&te<V&&(V=te)}return Number.isFinite(V)&&V>0?V:1},L=k=>{let V,Y,q;for(let X=0;X<k.length;X++){const K=k[X];V===void 0&&K.barWidth!==void 0&&(V=K.barWidth),Y===void 0&&K.barGap!==void 0&&(Y=K.barGap),q===void 0&&K.barCategoryGap!==void 0&&(q=K.barCategoryGap)}return{barWidth:V,barGap:Y,barCategoryGap:q}},_=k=>{let V=Number.POSITIVE_INFINITY,Y=Number.NEGATIVE_INFINITY;for(let q=0;q<k.length;q++){const X=k[q].data,K=He(X);for(let te=0;te<K;te++){const D=yt(X,te);Number.isFinite(D)&&(D<V&&(V=D),D>Y&&(Y=D))}}return!Number.isFinite(V)||!Number.isFinite(Y)||V<=0&&0<=Y?0:Math.abs(V)<Math.abs(Y)?V:Y},$=(k,V,Y)=>{const q=V.invert(Y.bottom),X=V.invert(Y.top),K=Math.min(q,X),te=Math.max(q,X);return!Number.isFinite(K)||!Number.isFinite(te)?_(k):K<=0&&0<=te?0:K>0?K:te<0?te:_(k)},U=(k,V,Y,q,X,K,te)=>{const D=xl(V.barGap??Iv),J=xl(V.barCategoryGap??Pv);let se=0;if(Number.isFinite(k)&&k>0)se=k;else{const Se=q.invert(K.left),we=q.invert(K.right),de=Math.abs(we-Se),Ae=Math.max(1,Math.floor(te));se=de>0?de/Ae:1}const re=Math.max(0,se*(1-J)),H=Y+Math.max(0,Y-1)*D,xe=H>0?re/H:0;let ge=0;const ve=V.barWidth;if(typeof ve=="number"){const Se=K.right-K.left,we=X.plotWidthCss>0?Se/X.plotWidthCss:0,de=Math.max(0,ve)*we;if(q.kind==="log"){const{min:Ae,max:Ge}=q.getDomain(),me=Math.sqrt(Math.max(Ae,Number.MIN_VALUE)*Math.max(Ge,Number.MIN_VALUE)),Ne=q.scale(me),ae=q.invert(Ne-de*.5),ie=q.invert(Ne+de*.5);ge=Number.isFinite(ae)&&Number.isFinite(ie)?Math.abs(ie-ae):0}else{const{a:Ae}=bn(q),Ge=Math.abs(Ae);ge=Ge>0&&Number.isFinite(Ge)?de/Ge:0}ge=Math.min(ge,xe)}else if(typeof ve=="string"){const Se=Rv(ve);ge=Se==null?0:xe*xl(Se)}ge>0||(ge=xe);const Ce=ge*D,ze=Y*ge+Math.max(0,Y-1)*Ce;return{barWidthDomain:ge,gapDomain:Ce,clusterWidthDomain:ze}},E=(k,V)=>{if(k.length!==V.seriesCount)return!1;for(let Y=0;Y<k.length;Y++){const q=k[Y];if(q.data!==V.dataRefs[Y]||He(q.data)!==V.dataLengths[Y]||q.color!==V.colors[Y]||sa(q.stack)!==V.stacks[Y])return!1}return!0};return{prepare:(k,V,Y,q)=>{v();const X=()=>{if(h=0,N=null,M){try{M.destroy()}catch{}M=null}};if(k.length===0){X();return}const K=Ev(q);if(!K){X();return}const te=Tv(q),{a:D,b:J}=bn(V),{a:se,b:re}=bn(Y),{logFlags:H,logBaseX:xe,logBaseY:ge}=Kn(V,Y);A(D,J,se,re,H,xe,ge);const ve=D<0?-1:1,Ce=new Map,ze=new Array(k.length);let Se=0;for(let Ie=0;Ie<k.length;Ie++){const Re=sa(k[Ie].stack);if(Re!==""){const pt=Ce.get(Re);if(pt!==void 0)ze[Ie]=pt;else{const $e=Se++;Ce.set(Re,$e),ze[Ie]=$e}}else ze[Ie]=Se++}Se=Math.max(1,Se);const we=L(k);let de=$(k,Y,te),Ae=Y.scale(de);if((!Number.isFinite(de)||!Number.isFinite(Ae))&&(de=_(k),Ae=Y.scale(de)),(!Number.isFinite(de)||!Number.isFinite(Ae))&&(de=0,Ae=Y.scale(0)),!Number.isFinite(de)||!Number.isFinite(Ae)){X();return}const Ge=N!=null&&E(k,N);if(N&&M&&Ge&&N.barWidth===we.barWidth&&N.barGap===we.barGap&&N.barCategoryGap===we.barCategoryGap&&N.clusterCount===Se&&N.baselineDomain===de&&N.xDir===ve){let Ie=!0;if(typeof we.barWidth=="number"){const Re=U(N.categoryStep,we,Se,V,K,te,1);Ie=Dv(Re.barWidthDomain,N.barWidthDomain)}if(Ie){h=N.instanceCount;return}}let me=1;for(let Ie=0;Ie<k.length;Ie++){const Re=He(k[Ie].data);me=Math.max(me,Math.floor(Re))}const Ne=N&&Ge?N.categoryStep:G(k),{barWidthDomain:ae,gapDomain:ie,clusterWidthDomain:Fe}=U(Ne,we,Se,V,K,te,me),Ue=Math.max(1,k.length),Oe=Math.max(1,Math.floor(f/Ue)),lt=Math.min(f,Ue*Oe),Me=new Array(k.length),je=new Map;for(let Ie=0;Ie<k.length;Ie++){const Re=Math.max(0,He(k[Ie].data));Me[Ie]=Re;const pt=sa(k[Ie].stack);if(pt!==""){const $e=je.get(pt)??0;Re>$e&&je.set(pt,Re)}}const Ye=new Array(k.length);for(let Ie=0;Ie<k.length;Ie++){const Re=sa(k[Ie].stack),pt=Re!==""?je.get(Re)??Me[Ie]:Me[Ie];Ye[Ie]=pt>Oe?Math.ceil(pt/Oe):1}F(lt*oa);const rt=g;let Nt=0;const gt=lt*oa,ut=new Map,zt=new Array(k.length),Je=new Array(k.length),At=new Array(k.length),ct=new Array(k.length);for(let Ie=0;Ie<k.length;Ie++){const Re=k[Ie],pt=Re.data;zt[Ie]=pt,Je[Ie]=Me[Ie],At[Ie]=Re.color;const $e=sa(Re.stack);ct[Ie]=$e;const[vt,Ve,wt,Xe]=Bv(Re.color),ft=ze[Ie]??0,xt=Me[Ie],bt=Ye[Ie],Ee=ae*bt,We=ie*bt,qe=Fe*bt,Mt=Math.min(gt,Nt+Oe*oa);for(let Et=0;Et<xt&&!(Nt>=Mt);Et+=bt){const Ft=Pe(pt,Et),Ct=yt(pt,Et);if(!Number.isFinite(Ft)||!Number.isFinite(Ct))continue;const Kt=ve<0?Se-1-ft:ft,Zt=Ft-qe/2+Kt*(Ee+We);let Ot=de,Gt=0;if($e!==""){let $t=ut.get($e);$t||($t=new Map,ut.set($e,$t));const Sn=zm(0,0,Ft,Ne);let z=$t.get(Sn);z||(z={posSum:de,negSum:de},$t.set(Sn,z));let Q,ce;Ct>=0?(Q=z.posSum,ce=Q+Ct,z.posSum=ce):(Q=z.negSum,ce=Q+Ct,z.negSum=ce),Ot=Q,Gt=ce-Q}else Gt=Ct-de;rt[Nt+0]=Zt,rt[Nt+1]=Ot,rt[Nt+2]=Ee,rt[Nt+3]=Gt,rt[Nt+4]=vt,rt[Nt+5]=Ve,rt[Nt+6]=wt,rt[Nt+7]=Xe,Nt+=oa}}h=Nt/oa,h>f&&(h=f);const le=Math.max(4,h*ur);if(!M||M.size<le){let Ie=Math.max(Math.max(4,Cd(le)),M?M.size:0);if(Ie>c&&(Ie=Math.min(c,Math.max(4,le))),Ie=Math.max(4,Math.ceil(Ie/4)*4),Ie>c&&(Ie=Math.floor(c/4)*4),h*ur>Ie&&(h=Math.floor(Ie/ur)),M)try{M.destroy()}catch{}M=e.createBuffer({label:"barRenderer/instanceBuffer",size:Ie,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}h>0&&e.queue.writeBuffer(M,0,x,0,h*ur),N={seriesCount:k.length,dataRefs:zt,dataLengths:Je,colors:At,stacks:ct,barWidth:we.barWidth,barGap:we.barGap,barCategoryGap:we.barCategoryGap,baselineDomain:de,barWidthDomain:ae,categoryStep:Ne,clusterCount:Se,xDir:ve,instanceCount:h}},invalidateGeometry:()=>{N=null},render:k=>{v(),!(!M||h===0)&&(k.setPipeline(w),k.setBindGroup(0,b),k.setVertexBuffer(0,M),k.draw(6,h))},dispose:()=>{if(!i){if(i=!0,N=null,M)try{M.destroy()}catch{}M=null,h=0;try{d.destroy()}catch{}}}}}const Ad=`// band.wgsl
// Band fill between two curves sharing x:
// - points[i] = BandPoint { x, y, y1, _pad } in data coords
// - Draw triangle-list with 6 vertices × (pointCount - 1) instances
//   (one trapezoid per consecutive pair between y and y1 curves)
// - Dual-endpoint NaN check collapses gap-spanning segments (matches area.wgsl).

struct VSUniforms {
  transform: mat4x4<f32>,
  // Unused pad kept so layout matches area VS for shared affine helpers.
  _padBaseline: f32,
  logBaseX: f32,
  logBaseY: f32,
  logFlags: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct FSUniforms {
  color: vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms: FSUniforms;

struct BandPoint {
  x: f32,
  y: f32,
  y1: f32,
  _pad: f32,
};

@group(0) @binding(2) var<storage, read> points: array<BandPoint>;

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
};

// 6 vertices of a segment quad between the two curves:
//   0: A y,  1: B y,  2: A y1
//   3: A y1, 4: B y,  5: B y1
// uv.x: 0 → endpoint A, 1 → endpoint B
// uv.y: 0 → y curve, 1 → y1 curve
fn segmentUv(vid: u32) -> vec2<f32> {
  switch (vid) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

fn canLogProject(p: vec2<f32>) -> bool {
  let flags = vsUniforms.logFlags;
  if ((flags & 1u) != 0u && p.x <= 0.0) {
    return false;
  }
  if ((flags & 2u) != 0u && p.y <= 0.0) {
    return false;
  }
  return true;
}

fn projectData(p: vec2<f32>) -> vec2<f32> {
  let flags = vsUniforms.logFlags;
  if (flags == 0u) {
    return p;
  }
  var x = p.x;
  var y = p.y;
  if ((flags & 1u) != 0u) {
    x = log(x) / log(vsUniforms.logBaseX);
  }
  if ((flags & 2u) != 0u) {
    y = log(y) / log(vsUniforms.logBaseY);
  }
  return vec2<f32>(x, y);
}

@vertex
fn vsMain(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32,
) -> VSOut {
  var out: VSOut;
  let pA = points[instanceIndex];
  let pB = points[instanceIndex + 1u];

  // Dual-endpoint gap detection: any NaN in x/y/y1 at A or B discards the segment.
  // WGSL has no isnan(); use NaN != NaN.
  if (
    pA.x != pA.x || pA.y != pA.y || pA.y1 != pA.y1 ||
    pB.x != pB.x || pB.y != pB.y || pB.y1 != pB.y1
  ) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }

  let uv = segmentUv(vertexIndex);
  let x = select(pA.x, pB.x, uv.x > 0.5);
  let yCurve = select(pA.y, pB.y, uv.x > 0.5);
  let y1Curve = select(pA.y1, pB.y1, uv.x > 0.5);
  let y = select(yCurve, y1Curve, uv.y > 0.5);
  let domainPos = vec2<f32>(x, y);
  if (!canLogProject(domainPos)) {
    out.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
  }
  let pos = projectData(domainPos);
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  return out;
}

@fragment
fn fsMain() -> @location(0) vec4<f32> {
  return fsUniforms.color;
}
`,Uv="bgra8unorm",Id=e=>Math.min(1,Math.max(0,e)),Gv=e=>Mn(e)??[0,0,0,1],so=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},Ov=(e,t,n,i,r)=>{e[0]=t,e[1]=0,e[2]=0,e[3]=0,e[4]=0,e[5]=i,e[6]=0,e[7]=0,e[8]=0,e[9]=0,e[10]=1,e[11]=0,e[12]=n,e[13]=r,e[14]=0,e[15]=1};function Pd(e){return e?e.width>0&&e.opacity>0:!1}function Wv(e,t){let n=!1;const i=t?.targetFormat??Uv,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}},{binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:"read-only-storage"}}]}),l=cn(e,80,{label:"bandRenderer/vsUniforms"}),c=cn(e,16,{label:"bandRenderer/fsUniforms"}),f=new ArrayBuffer(80),u=new Float32Array(f),d=new Uint32Array(f),m=new Float32Array(4),p=Nn(e,{label:"bandRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:Ad,label:"band.wgsl"},fragment:{code:Ad,label:"band.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let y=null,b=null,w=null,M=0,h=null,x=null,g=new Float32Array(0),S=!1,N=null,v=null,F=null,P=null,B=new Float32Array(0),R=!1,C=!1;const I=()=>(N||(N=ru(e,{targetFormat:i,pipelineCache:o,sampleCount:a})),N),O=()=>(v||(v=ru(e,{targetFormat:i,pipelineCache:o,sampleCount:a})),v),T=()=>{if(n)throw new Error("BandRenderer is disposed.")},A=H=>{H<=g.length||(g=new Float32Array(Math.max(8,so(H))))},G=H=>{H<=B.length||(B=new Float32Array(Math.max(8,so(H))))},L=H=>{const xe=Math.max(4,H);if(y&&y.size>=xe)return;const ge=Math.max(Math.max(4,so(xe)),y?y.size:0);if(y)try{y.destroy()}catch{}y=e.createBuffer({label:"bandRenderer/privatePoints",size:ge,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST})},_=(H,xe)=>{const ge=Math.max(4,xe),ve=H==="y"?F:P;if(ve&&ve.size>=ge)return ve;const Ce=Math.max(Math.max(4,so(ge)),ve?ve.size:0);if(ve)try{ve.destroy()}catch{}const ze=e.createBuffer({label:H==="y"?"bandRenderer/strokeY":"bandRenderer/strokeY1",size:Ce,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.VERTEX});return H==="y"?F=ze:P=ze,ze},$=H=>{w&&b===H||(w=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}},{binding:1,resource:{buffer:c}},{binding:2,resource:{buffer:H}}]}),b=H)};let U=Number.NaN,E=Number.NaN,k=Number.NaN,V=Number.NaN,Y=0,q=Number.NaN,X=Number.NaN,K=Number.NaN,te=Number.NaN,D=Number.NaN,J=Number.NaN;const se=(H,xe,ge,ve,Ce,ze,Se)=>{(U!==H||E!==xe||k!==ge||V!==ve||Y!==Ce||q!==ze||X!==Se)&&(Ov(u,H,xe,ge,ve),u[16]=0,u[17]=ze,u[18]=Se,d[19]=Ce>>>0,fn(e,l,f),U=H,E=xe,k=ge,V=ve,Y=Ce,q=ze,X=Se)},re=(H,xe)=>{const ge=xe==="y"?H.lineStyle:H.lineStyleY1;return{type:"line",name:H.name,color:ge.color,lineStyle:ge,sampling:"none",samplingThreshold:H.samplingThreshold,connectNulls:H.connectNulls,data:[],rawData:[],yAxis:H.yAxis,visible:H.visible}};return{prepare:(H,xe,ge,ve,Ce=1,ze,Se)=>{T(),S=!1;const we=H.connectNulls?o0(xe):xe,de=xn(we),Ae=Pd(H.lineStyle),Ge=Pd(H.lineStyleY1);if(h!==xe||de!==M){A(de*4),a0(we,g,de);const At=Math.max(4,de*16);L(At),de>0&&y&&e.queue.writeBuffer(y,0,g.buffer,g.byteOffset,de*16),M=de,h=xe,S=!0,x=H.rawBounds??jn(we)??null}if(R=Ae,C=Ge,(R||C)&&de>0){const At=R&&(!F||S),ct=C&&(!P||S);if(At||ct){if(G(de*2),At){oc(we,B,0,de);const le=_("y",de*8);e.queue.writeBuffer(le,0,B.buffer,B.byteOffset,de*8)}if(ct){oc(we,B,1,de);const le=_("y1",de*8);e.queue.writeBuffer(le,0,B.buffer,B.byteOffset,de*8)}}}y&&$(y);const{xMin:me,xMax:Ne,yMin:ae,yMax:ie}=x??{xMin:0,xMax:1,yMin:0,yMax:1},{a:Fe,b:Ue}=ge.kind==="log"?bn(ge):di(ge,me,Ne),{a:Oe,b:lt}=ve.kind==="log"?bn(ve):di(ve,ae,ie),{logFlags:Me,logBaseX:je,logBaseY:Ye}=Kn(ge,ve);se(Fe,Ue,Oe,lt,Me,je,Ye);const[rt,Nt,gt,ut]=Gv(H.areaStyle.color),zt=Id(H.areaStyle.opacity),Je=Id(ut*zt);(K!==rt||te!==Nt||D!==gt||J!==Je)&&(m[0]=rt,m[1]=Nt,m[2]=gt,m[3]=Je,fn(e,c,m),K=rt,te=Nt,D=gt,J=Je),R&&F&&M>=2&&I().prepare(re(H,"y"),F,ge,ve,0,Ce,ze,Se,M,1,{start:0,capacity:0},!0),C&&P&&M>=2&&O().prepare(re(H,"y1"),P,ge,ve,0,Ce,ze,Se,M,1,{start:0,capacity:0},!0)},invalidateGeometry:()=>{h=null,x=null},render:H=>{if(T(),w&&M>=2){const xe=M-1;H.setPipeline(p),H.setBindGroup(0,w),H.draw(6,xe)}R&&M>=2&&N&&N.render(H),C&&M>=2&&v&&v.render(H)},dispose:()=>{if(!n){n=!0,h=null,x=null,w=null,b=null,M=0,g=new Float32Array(0),B=new Float32Array(0),N?.dispose(),v?.dispose(),N=null,v=null;for(const H of[y,F,P,l,c])if(H)try{H.destroy()}catch{}y=null,F=null,P=null}},didRewritePointsLastPrepare:()=>S}}const ts=`// errorBar.wgsl
// Instanced error bars (stem + high/low whisker caps + optional center marker):
// - Per-instance vertex input is in **relative domain space** (x = domainX - packingOrigin):
//   - x, y (center), high, low (4 floats)
//   - bodyColor rgba (4 floats)
// - Geometry expanded in relative domain; VSUniforms.transform maps → clip
//   with origin baked into the translation column (bx' = bx + ax * packingOrigin).
// - Vertical: stem thickness stemWidth in domain **X**; cap thickness capThickness in domain **Y**.
// - Horizontal: stem thickness stemWidth in domain **Y**; cap thickness capThickness in domain **X**.
// - Never reuse domain-X units as Y thickness (OHLC lesson).
// - Draw: draw(24, instanceCount) triangle-list
//   - vertices 0-5: stem
//   - vertices 6-11: high cap
//   - vertices 12-17: low cap
//   - vertices 18-23: center marker (square)

struct VSUniforms {
  transform: mat4x4<f32>,
  stemWidth: f32,       // full thickness (domain cross-axis of stem)
  capThickness: f32,    // full thickness of caps (domain along stem axis)
  capHalfLength: f32,   // half tip-to-tip cap length (domain along cap)
  symbolHalf: f32,      // half center marker size (domain square)
  logBaseX: f32,
  logBaseY: f32,
  // bit0 = log X, bit1 = log Y
  logFlags: u32,
  // bit0-1: errorMode 0=both 1=high 2=low
  // bit2: drawWhiskers
  // bit3: drawConnector
  // bit4: showCenter
  // bit5: direction horizontal (0=vertical)
  drawFlags: u32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct VSIn {
  @location(0) x: f32,
  @location(1) y: f32,
  @location(2) high: f32,
  @location(3) low: f32,
  @location(4) bodyColor: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) color: vec4<f32>,
};

fn quadCorners(idx: u32) -> vec2<f32> {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0)
  );
  return corners[idx];
}

fn discardOut() -> VSOut {
  var outBad: VSOut;
  outBad.clipPosition = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  outBad.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  return outBad;
}

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  let flags = vsUniforms.drawFlags;
  let errorMode = flags & 3u;
  let drawWhiskers = (flags & 4u) != 0u;
  let drawConnector = (flags & 8u) != 0u;
  let showCenter = (flags & 16u) != 0u;
  let horizontal = (flags & 32u) != 0u;

  let stemHalf = vsUniforms.stemWidth * 0.5;
  let capHalfT = vsUniforms.capThickness * 0.5;
  let capHalfL = vsUniforms.capHalfLength;
  let symHalf = vsUniforms.symbolHalf;

  // Stem range by errorMode
  var stemA: f32;
  var stemB: f32;
  if (errorMode == 1u) {
    // high only: y → high
    stemA = in.y;
    stemB = in.high;
  } else if (errorMode == 2u) {
    // low only: low → y
    stemA = in.low;
    stemB = in.y;
  } else {
    stemA = in.low;
    stemB = in.high;
  }
  let stemLo = min(stemA, stemB);
  let stemHi = max(stemA, stemB);

  var pos: vec2<f32>;
  // Note: \`active\` is a WGSL reserved keyword — use drawPart.
  var drawPart = false;

  if (vertexIndex < 6u) {
    // Stem
    if (drawConnector) {
      drawPart = true;
      let corner = quadCorners(vertexIndex);
      if (horizontal) {
        let minP = vec2<f32>(stemLo, in.y - stemHalf);
        let maxP = vec2<f32>(stemHi, in.y + stemHalf);
        pos = minP + corner * (maxP - minP);
      } else {
        let minP = vec2<f32>(in.x - stemHalf, stemLo);
        let maxP = vec2<f32>(in.x + stemHalf, stemHi);
        pos = minP + corner * (maxP - minP);
      }
    }
  } else if (vertexIndex < 12u) {
    // High cap
    let drawHigh = drawWhiskers && (errorMode == 0u || errorMode == 1u);
    if (drawHigh) {
      drawPart = true;
      let idx = vertexIndex - 6u;
      let corner = quadCorners(idx);
      if (horizontal) {
        let minP = vec2<f32>(in.high - capHalfT, in.y - capHalfL);
        let maxP = vec2<f32>(in.high + capHalfT, in.y + capHalfL);
        pos = minP + corner * (maxP - minP);
      } else {
        let minP = vec2<f32>(in.x - capHalfL, in.high - capHalfT);
        let maxP = vec2<f32>(in.x + capHalfL, in.high + capHalfT);
        pos = minP + corner * (maxP - minP);
      }
    }
  } else if (vertexIndex < 18u) {
    // Low cap
    let drawLow = drawWhiskers && (errorMode == 0u || errorMode == 2u);
    if (drawLow) {
      drawPart = true;
      let idx = vertexIndex - 12u;
      let corner = quadCorners(idx);
      if (horizontal) {
        let minP = vec2<f32>(in.low - capHalfT, in.y - capHalfL);
        let maxP = vec2<f32>(in.low + capHalfT, in.y + capHalfL);
        pos = minP + corner * (maxP - minP);
      } else {
        let minP = vec2<f32>(in.x - capHalfL, in.low - capHalfT);
        let maxP = vec2<f32>(in.x + capHalfL, in.low + capHalfT);
        pos = minP + corner * (maxP - minP);
      }
    }
  } else {
    // Center marker (square)
    if (showCenter) {
      drawPart = true;
      let idx = vertexIndex - 18u;
      let corner = quadCorners(idx);
      let minP = vec2<f32>(in.x - symHalf, in.y - symHalf);
      let maxP = vec2<f32>(in.x + symHalf, in.y + symHalf);
      pos = minP + corner * (maxP - minP);
    }
  }

  if (!drawPart) {
    return discardOut();
  }

  let logF = vsUniforms.logFlags;
  if (logF != 0u) {
    if ((logF & 1u) != 0u) {
      if (pos.x <= 0.0) {
        return discardOut();
      }
      pos.x = log(pos.x) / log(vsUniforms.logBaseX);
    }
    if ((logF & 2u) != 0u) {
      if (pos.y <= 0.0) {
        return discardOut();
      }
      pos.y = log(pos.y) / log(vsUniforms.logBaseY);
    }
  }

  var out: VSOut;
  out.clipPosition = vsUniforms.transform * vec4<f32>(pos, 0.0, 1.0);
  out.color = in.bodyColor;
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  return in.color;
}
`;function Xm(e){const t=e.defaultFraction??.4,n=Number.isFinite(e.categoryStep)?Math.max(0,e.categoryStep):0;if(typeof e.capWidth=="number"){const i=e.capWidthAsDomain;return typeof i=="number"&&Number.isFinite(i)?Math.max(0,i):Number.isFinite(e.capWidth)?Math.max(0,e.capWidth):0}if(typeof e.capWidth=="string"){const i=e.capWidth.trim().match(/^(\d+(?:\.\d+)?)%$/);if(i){const r=Number(i[1])/100;if(Number.isFinite(r))return n*Math.min(1,Math.max(0,r))}return Lv(e.capWidth),n*t}return n*t}let Bd=!1;function Lv(e){Bd||(Bd=!0,console.warn(`ChartGPU: errorBar capWidth "${e}" is not a percent string (e.g. "40%") or CSS-px number; using default ${.4*100}% of category step.`))}function Vv(e){return!Number.isFinite(e)||e<=0?0:e}function _v(e){return Vv(e)*.5}function Yv(e,t){return t==="high"?{a:e.y,b:e.high}:t==="low"?{a:e.low,b:e.y}:{a:e.low,b:e.high}}function $v(e){const t=e.errorMode??"both",n=e.drawWhiskers!==!1,i=e.drawConnector!==!1,r=e.direction??"vertical",a=Math.max(0,e.stemHalf),o=Math.max(0,e.capHalf),s=Math.max(0,e.capHalfThick),l={x:e.x,y:e.y,high:e.high,low:e.low},c=Yv(l,t),f=Math.min(c.a,c.b),u=Math.max(c.a,c.b);let d=null,m=null,p=null;return r==="horizontal"?(i&&(d={minX:f,maxX:u,minY:e.y-a,maxY:e.y+a}),n&&((t==="both"||t==="high")&&(m={minX:e.high-s,maxX:e.high+s,minY:e.y-o,maxY:e.y+o}),(t==="both"||t==="low")&&(p={minX:e.low-s,maxX:e.low+s,minY:e.y-o,maxY:e.y+o}))):(i&&(d={minX:e.x-a,maxX:e.x+a,minY:f,maxY:u}),n&&((t==="both"||t==="high")&&(m={minX:e.x-o,maxX:e.x+o,minY:e.high-s,maxY:e.high+s}),(t==="both"||t==="low")&&(p={minX:e.x-o,maxX:e.x+o,minY:e.low-s,maxY:e.low+s}))),{stem:d,highCap:m,lowCap:p}}function bl(e,t,n){return{minX:e.minX-t,maxX:e.maxX+t,minY:e.minY-n,maxY:e.maxY+n}}function Xv(e,t,n){return e>=n.minX&&e<=n.maxX&&t>=n.minY&&t<=n.maxY}const Hv="bgra8unorm",jv=1.5,ko=32,vl=ko/4,kd=96,qv=(e,t)=>{const n=Mn(e)??[0,0,0,1],i=_r(n[3]*_r(t));return[n[0],n[1],n[2],i]},Kv=e=>{const t=_n(e);if(t===0)return{x:Number.NaN,y:Number.NaN,high:Number.NaN,low:Number.NaN};const n=zn(e,t-1);return n?{x:n.x,y:n.y,high:n.high,low:n.low}:{x:Number.NaN,y:Number.NaN,high:Number.NaN,low:Number.NaN}},Zv=e=>{const t=_n(e);for(let n=0;n<t;n++){const i=zn(e,n);if(i&&Number.isFinite(i.x))return i.x}return 0};function Qv(e){return e==="high"?1:e==="low"?2:0}function Jv(e,t){let n=!1;const i=t?.targetFormat??Hv,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,kd,{label:"errorBarRenderer/vsUniforms"}),c=new ArrayBuffer(kd),f=new Float32Array(c),u=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),d=Nn(e,{label:"errorBarRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:ts,label:"errorBar.wgsl",buffers:[{arrayStride:ko,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32",offset:0},{shaderLocation:1,format:"float32",offset:4},{shaderLocation:2,format:"float32",offset:8},{shaderLocation:3,format:"float32",offset:12},{shaderLocation:4,format:"float32x4",offset:16}]}]},fragment:{code:ts,label:"errorBar.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let m=null,p=0,y=new ArrayBuffer(0),b=new Float32Array(y),w=0,M=0,h=null,x=null,g=!1;const S=()=>{if(n)throw new Error("ErrorBarRenderer is disposed.")},N=v=>{if(v<=b.length)return;const F=Math.max(8,bi(v));y=new ArrayBuffer(F*4),b=new Float32Array(y)};return{prepare:(v,F,P,B,R)=>{S();const C=_n(F);if(C===0){p=0,x=null;return}const I=hs(R);if(!I){p=0,x=null;return}const O=ys(R),T=I.plotWidthCss>0?O.width/I.plotWidthCss:0,A=I.plotHeightCss>0?O.height/I.plotHeightCss:0;w=R.canvasWidth,M=R.canvasHeight,h=gs(R);const G=v.direction==="horizontal",L=x&&x.data===F&&x.direction===v.direction?x.categoryStep:jl(F,v.direction),_=G?jl(F,"vertical"):L,$=P.kind==="log"?0:x&&x.data===F?x.packingOrigin:Zv(F);let U,E;if(P.kind==="log"){const Ue=bn(P);U=Ue.a,E=Ue.b}else{const Ue=Number.isFinite(_)&&_>0?_:1,Oe=P.scale($),lt=P.scale($+Ue);U=Number.isFinite(Oe)&&Number.isFinite(lt)&&Ue!==0?(lt-Oe)/Ue:0,E=Number.isFinite(Oe)?Oe:0}const{a:k,b:V}=bn(B),{logFlags:Y,logBaseX:q,logBaseY:X}=Kn(P,B),{cssWidthToDomainX:K,cssHeightToDomainY:te}=bs({xScale:P,yScale:B,ax:U,ay:k,clipPerCssX:T,clipPerCssY:A}),D=typeof v.itemStyle.borderWidth=="number"&&Number.isFinite(v.itemStyle.borderWidth)&&v.itemStyle.borderWidth>0?v.itemStyle.borderWidth:jv,J=G?te(D):K(D),se=G?K(D):te(D);let re;typeof v.capWidth=="number"&&Number.isFinite(v.capWidth)&&(re=G?te(v.capWidth):K(v.capWidth));const H=Xm({capWidth:v.capWidth,categoryStep:L,capWidthAsDomain:re})*.5,xe=v.capWidth??"40%",ge=typeof v.symbolSize=="number"&&Number.isFinite(v.symbolSize)&&v.symbolSize>0?v.symbolSize:6,ve=Math.max(K(ge),te(ge))*.5,Ce=v.itemStyle.color,ze=v.itemStyle.opacity,Se=Kv(F),we=x!=null&&m!=null&&x.data===F&&x.dataLength===C&&tn(x.lastX,Se.x)&&tn(x.lastY,Se.y)&&tn(x.lastHigh,Se.high)&&tn(x.lastLow,Se.low)&&tn(x.packingOrigin,$)&&tn(x.categoryStep,L)&&x.capWidthKey===xe&&x.color===Ce&&tn(x.opacity,ze)&&tn(x.borderWidth,D)&&x.errorMode===v.errorMode&&x.direction===v.direction&&x.drawWhiskers===v.drawWhiskers&&x.drawConnector===v.drawConnector&&x.showCenter===v.showCenter&&tn(x.symbolSize,ge),de=jr({residency:{kind:"privateInstance",gpuBuffer:m,pointCount:x?.instanceCount??0,contentVersion:0,lastRef:x?.data??null},dataRef:F,geometryCacheHit:we,appendedThisFrame:!1,needsGrowth:!1});let Ae=Qv(v.errorMode);v.drawWhiskers&&(Ae|=4),v.drawConnector&&(Ae|=8),v.showCenter&&(Ae|=16),G&&(Ae|=32);const Ge=new Uint32Array(c),me=()=>{xs(f,U,E,k,V),f[16]=J,f[17]=se,f[18]=H,f[19]=ve,f[20]=q,f[21]=X,Ge[22]=Y>>>0,Ge[23]=Ae>>>0,fn(e,l,c)};if(de==="skip"&&x){p=x.instanceCount,g=!1,me();return}g=!0;const Ne=qv(Ce,ze);me(),N(C*vl);const ae=b;let ie=0;for(let Ue=0;Ue<C;Ue++){const Oe=zn(F,Ue);if(!um(Oe,v.errorMode))continue;const lt=Oe.x-$,Me=G?Oe.high-$:Oe.high,je=G?Oe.low-$:Oe.low;ae[ie+0]=lt,ae[ie+1]=Oe.y,ae[ie+2]=Me,ae[ie+3]=je,ae[ie+4]=Ne[0],ae[ie+5]=Ne[1],ae[ie+6]=Ne[2],ae[ie+7]=Ne[3],ie+=vl}p=ie/vl;const Fe=Math.max(4,p*ko);if(!m||m.size<Fe){const Ue=Math.max(Math.max(4,bi(Fe)),m?m.size:0);if(m)try{m.destroy()}catch{}m=e.createBuffer({label:"errorBarRenderer/instanceBuffer",size:Ue,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}p>0&&e.queue.writeBuffer(m,0,y,0,p*ko),x={data:F,dataLength:C,lastX:Se.x,lastY:Se.y,lastHigh:Se.high,lastLow:Se.low,packingOrigin:$,categoryStep:L,capWidthKey:xe,color:Ce,opacity:ze,borderWidth:D,errorMode:v.errorMode,direction:v.direction,drawWhiskers:v.drawWhiskers,drawConnector:v.drawConnector,showCenter:v.showCenter,symbolSize:ge,instanceCount:p}},invalidateGeometry:()=>{x=null},render:v=>{S(),!(!m||p===0)&&(h&&w>0&&M>0&&v.setScissorRect(h.x,h.y,h.w,h.h),v.setPipeline(d),v.setBindGroup(0,u),v.setVertexBuffer(0,m),v.draw(24,p),h&&w>0&&M>0&&v.setScissorRect(0,0,w,M))},dispose:()=>{if(!n){if(n=!0,m)try{m.destroy()}catch{}m=null,p=0;try{l.destroy()}catch{}w=0,M=0,h=null,x=null}},didRewritePointsLastPrepare:()=>g}}const ew="bgra8unorm",tw=2,Ro=32,wl=Ro/4,Rd=96,nw=(e,t)=>{const n=Mn(e)??[0,0,0,1],i=_r(n[3]*_r(t));return[n[0],n[1],n[2],i]},iw=e=>{const t=He(e);return t===0?{x:Number.NaN,y:Number.NaN}:{x:Pe(e,t-1),y:yt(e,t-1)}},rw=e=>{const t=He(e);for(let n=0;n<t;n++){const i=Pe(e,n);if(Number.isFinite(i))return i}return 0};function aw(e){return e?24:8}function ow(e,t){let n=!1;const i=t?.targetFormat??ew,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,Rd,{label:"impulseRenderer/vsUniforms"}),c=new ArrayBuffer(Rd),f=new Float32Array(c),u=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),d=Nn(e,{label:"impulseRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:ts,label:"errorBar.wgsl",buffers:[{arrayStride:Ro,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32",offset:0},{shaderLocation:1,format:"float32",offset:4},{shaderLocation:2,format:"float32",offset:8},{shaderLocation:3,format:"float32",offset:12},{shaderLocation:4,format:"float32x4",offset:16}]}]},fragment:{code:ts,label:"errorBar.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let m=null,p=0,y=new ArrayBuffer(0),b=new Float32Array(y),w=0,M=0,h=null,x=null,g=!1;const S=()=>{if(n)throw new Error("ImpulseRenderer is disposed.")},N=v=>{if(v<=b.length)return;const F=Math.max(8,bi(v));y=new ArrayBuffer(F*4),b=new Float32Array(y)};return{prepare:(v,F,P,B,R)=>{S();const C=He(F);if(C===0){p=0,x=null;return}const I=hs(R);if(!I){p=0,x=null;return}const O=ys(R),T=I.plotWidthCss>0?O.width/I.plotWidthCss:0,A=I.plotHeightCss>0?O.height/I.plotHeightCss:0;w=R.canvasWidth,M=R.canvasHeight,h=gs(R);const G=P.kind==="log"?0:x&&x.data===F?x.packingOrigin:rw(F);let L,_;if(P.kind==="log"){const ie=bn(P);L=ie.a,_=ie.b}else{const ie=P.scale(G),Fe=P.scale(G+1);L=Number.isFinite(ie)&&Number.isFinite(Fe)?Fe-ie:0,_=Number.isFinite(ie)?ie:0}const{a:$,b:U}=bn(B),{logFlags:E,logBaseX:k,logBaseY:V}=Kn(P,B),{cssWidthToDomainX:Y,cssHeightToDomainY:q}=bs({xScale:P,yScale:B,ax:L,ay:$,clipPerCssX:T,clipPerCssY:A}),X=typeof v.lineStyle.width=="number"&&Number.isFinite(v.lineStyle.width)&&v.lineStyle.width>0?v.lineStyle.width:tw,K=Y(X),te=q(X),D=0,J=typeof v.symbolSize=="number"&&Number.isFinite(v.symbolSize)&&v.symbolSize>0?v.symbolSize:6,se=Math.max(Y(J),q(J))*.5,re=v.lineStyle.color,H=v.lineStyle.opacity,xe=Number.isFinite(v.baseline)?v.baseline:0,ge=v.showMarker!==!1,ve=iw(F),Ce=x!=null&&m!=null&&x.data===F&&x.dataLength===C&&tn(x.lastX,ve.x)&&tn(x.lastY,ve.y)&&tn(x.packingOrigin,G)&&x.color===re&&tn(x.opacity,H)&&tn(x.borderWidth,X)&&tn(x.baseline,xe)&&x.showMarker===ge&&tn(x.symbolSize,J),ze=jr({residency:{kind:"privateInstance",gpuBuffer:m,pointCount:x?.instanceCount??0,contentVersion:0,lastRef:x?.data??null},dataRef:F,geometryCacheHit:Ce,appendedThisFrame:!1,needsGrowth:!1}),Se=aw(ge),we=new Uint32Array(c),de=()=>{xs(f,L,_,$,U),f[16]=K,f[17]=te,f[18]=D,f[19]=se,f[20]=k,f[21]=V,we[22]=E>>>0,we[23]=Se>>>0,fn(e,l,c)};if(ze==="skip"&&x){p=x.instanceCount,g=!1,de();return}g=!0;const Ae=nw(re,H);de(),N(C*wl);const Ge=b;let me=0;const Ne=1e-15;for(let ie=0;ie<C;ie++){const Fe=Pe(F,ie),Ue=yt(F,ie);if(!Number.isFinite(Fe)||!Number.isFinite(Ue)||Math.abs(Ue-xe)<=Ne&&!ge)continue;const Oe=Fe-G;Ge[me+0]=Oe,Ge[me+1]=Ue,Ge[me+2]=Ue,Ge[me+3]=xe,Ge[me+4]=Ae[0],Ge[me+5]=Ae[1],Ge[me+6]=Ae[2],Ge[me+7]=Ae[3],me+=wl}p=me/wl;const ae=Math.max(4,p*Ro);if(!m||m.size<ae){const ie=Math.max(Math.max(4,bi(ae)),m?m.size:0);if(m)try{m.destroy()}catch{}m=e.createBuffer({label:"impulseRenderer/instanceBuffer",size:ie,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}p>0&&e.queue.writeBuffer(m,0,y,0,p*Ro),x={data:F,dataLength:C,lastX:ve.x,lastY:ve.y,packingOrigin:G,color:re,opacity:H,borderWidth:X,baseline:xe,showMarker:ge,symbolSize:J,instanceCount:p}},invalidateGeometry:()=>{x=null},render:v=>{S(),!(!m||p===0)&&(h&&w>0&&M>0&&v.setScissorRect(h.x,h.y,h.w,h.h),v.setPipeline(d),v.setBindGroup(0,u),v.setVertexBuffer(0,m),v.draw(24,p),h&&w>0&&M>0&&v.setScissorRect(0,0,w,M))},dispose:()=>{if(!n){if(n=!0,m)try{m.destroy()}catch{}m=null,p=0;try{l.destroy()}catch{}w=0,M=0,h=null,x=null}},didRewritePointsLastPrepare:()=>g}}const sw=`// decimation.wgsl — GPU-side line-series decimation (downsampling).
//
// Three compute entry points, all at \`@workgroup_size(64)\` (the portable
// sweet-spot recommended by the WebGPU fundamentals compute-shader lesson).
//
// Output contract (shared across entry points):
//   output[0]               = raw[visibleStart]                  (first anchor, fixed)
//   output[targetBuckets-1] = raw[visibleEnd - 1]                (last anchor, fixed)
//   output[1..targetBuckets-2] = one decimated point per interior bucket
//
// Total output point count = \`targetBuckets\`. The caller draws \`targetBuckets\`
// vertices as a connected line strip of segments.
//
// Interior bucket index convention:
//   "interior bucket b" ∈ [0, targetBuckets - 2), covering raw index range
//     rangeStart = visibleStart + 1 + floor(span * b       / (targetBuckets - 2))
//     rangeEnd   = visibleStart + 1 + floor(span * (b + 1) / (targetBuckets - 2))
//   where \`span = (visibleEnd - visibleStart) - 2\`.
//
// Entry points:
//   1. \`minMaxDecimate\` — per-bucket argmin or argmax on y, mode bit 0 picks
//      min (0) vs max (1). Emits one point per bucket.
//   2. \`computeBucketAverages\` — per-bucket mean written into \`averages\`, used
//      as the stable anchor set for the parallel-LTTB pass.
//   3. \`parallelLttbDecimate\` — per-bucket triangle-area maximization where
//      the anchor is \`averages[b - 1]\` and the next reference is
//      \`averages[b + 1]\`. Standard "parallel LTTB" variant.
//
// Uniformity notes (Tint is strict):
//   - \`workgroup_id.x\` is uniform within a workgroup; it's safe to use as a
//     condition that gates a barrier.
//   - Every \`workgroupBarrier()\` in this file is reached by ALL threads of the
//     workgroup (no partial-workgroup returns before a barrier).

struct DecimationUniforms {
  rawPointCount : u32,
  visibleStart  : u32,
  visibleEnd    : u32,
  targetBuckets : u32,
  // Mode bit 0: 0 = min, 1 = max. Only consulted by min/max entry points.
  mode          : u32,
  // Fixed-capacity ring FIFO: physical index of the oldest logical point.
  // When ringCapacity == 0, raw storage is linear chronological (raw[i] = logical i).
  ringStart     : u32,
  ringCapacity  : u32,
  // Bit 0: hierarchy present path is active for this encode (TS sets from policy).
  hierarchyFlags : u32,
  // Number of valid physical tiles in \`tiles\` storage (ceil(physicalCap / 1024)).
  tileCount     : u32,
  // Physical capacity used to bound tile physical ranges (ringCapacity or N).
  physicalCapacity : u32,
  pad1          : u32,
  pad2          : u32,
};

// Physical tile aggregate (matches decimationHierarchy.wgsl \`Tile\`, 32 bytes).
struct HierarchyTile {
  minY   : f32,
  maxY   : f32,
  minIdx : u32,
  maxIdx : u32,
  sumX   : f32,
  sumY   : f32,
  count  : u32,
  pad    : u32,
};

@group(0) @binding(0) var<uniform> uni : DecimationUniforms;
@group(0) @binding(1) var<storage, read> rawPoints : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> output : array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> averages : array<vec2<f32>>;
// Hierarchy tiles (physical). Always bound; legacy entry points ignore them.
@group(0) @binding(4) var<storage, read> tiles : array<HierarchyTile>;

// Map a chronological (logical) raw index into physical storage. Ring mode
// stores points modularly after FIFO wrap; linear mode is a no-op.
//
// Full-ring FIFO (suite G7 steady state): logicalIdx < ringCapacity, so
// ringStart + logicalIdx wraps **at most once**. Prefer a compare + subtract
// over \`%\` — integer modulo is expensive in the dense LTTB candidate loop
// (Phase B multi-M).
fn rawAt(logicalIdx : u32) -> vec2<f32> {
  if (uni.ringCapacity == 0u) {
    return rawPoints[logicalIdx];
  }
  let sum = uni.ringStart + logicalIdx;
  let phys = select(sum, sum - uni.ringCapacity, sum >= uni.ringCapacity);
  return rawPoints[phys];
}

// Shared-memory scratchpads for the intra-workgroup reductions. Sized to the
// literal workgroup width (64) so WGSL front-ends don't have to resolve a
// module-scope \`const\` into the array size.
var<workgroup> sharedIdx   : array<u32, 64>;
var<workgroup> sharedScore : array<f32, 64>;
var<workgroup> sharedSumX  : array<f32, 64>;
var<workgroup> sharedSumY  : array<f32, 64>;
var<workgroup> sharedCount : array<u32, 64>;

// floor(a * b / denom) for u32 without intermediate overflow.
//
// Direct \`(span * bucketId) / interior\` wraps at 2^32 when the product exceeds
// ~4.29e9. With default samplingThreshold=5000 (interior=4998) that first
// hits around visible span ≈ 859k points — the ultimate-benchmark "cut":
// early buckets stay correct (dense band on the left) while later buckets
// map to the wrong raw indices (thin wrong stroke on the right).
//
// Identity: floor(a*b/d) = floor(a/d)*b + floor((a%d)*b/d).
// Call sites pass b ≤ denom (bucketId ≤ interior), so floor(a/d)*b ≤ a.
fn umul64(a : u32, b : u32) -> vec2<u32> {
  // Returns (hi, lo) of the full 64-bit product a*b.
  let aLo = a & 0xFFFFu;
  let aHi = a >> 16u;
  let bLo = b & 0xFFFFu;
  let bHi = b >> 16u;
  let p0 = aLo * bLo;
  let p1 = aLo * bHi;
  let p2 = aHi * bLo;
  let p3 = aHi * bHi;
  let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
  let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
  return vec2<u32>(hi, lo);
}

// floor((hi<<32 | lo) / d) as u32. Requires the true quotient to fit in 32 bits.
// Uses 32-step restoring division with remainder always < d (so rem*2 fits
// whenever d ≤ 2^31 — true for all ChartGPU bucket counts).
fn udiv64by32(hi : u32, lo : u32, d : u32) -> u32 {
  if (d == 0u) {
    return 0u;
  }
  var rem = hi % d;
  var quot : u32 = 0u;
  for (var i = 0u; i < 32u; i = i + 1u) {
    let bit = 31u - i;
    let loBit = (lo >> bit) & 1u;
    // rem < d ⇒ rem*2 + loBit < 2*d ≤ 2^32 when d ≤ 2^31.
    let candidate = rem * 2u + loBit;
    quot = quot << 1u;
    if (candidate >= d) {
      rem = candidate - d;
      quot = quot | 1u;
    } else {
      rem = candidate;
    }
  }
  return quot;
}

fn mulDivU32(a : u32, b : u32, denom : u32) -> u32 {
  if (denom == 0u || a == 0u || b == 0u) {
    return 0u;
  }
  // Fast path: a*b fits in u32.
  if (a <= 0xFFFFFFFFu / b) {
    return (a * b) / denom;
  }
  let q = a / denom;
  let r = a % denom;
  let main = q * b;
  if (r == 0u) {
    return main;
  }
  // Remainder term: floor(r*b/denom). Prefer direct mul when it fits.
  if (r <= 0xFFFFFFFFu / b) {
    return main + (r * b) / denom;
  }
  let prod = umul64(r, b);
  return main + udiv64by32(prod.x, prod.y, denom);
}

// Max raw points examined per interior bucket. When the bucket range is
// larger, candidates are uniformly subsampled (including endpoints).
//
// Rationale (FIFO extreme-N, e.g. 5M–10M × 5 series, samplingThreshold=2500):
//   Parallel LTTB otherwise full-scans the visible span twice per series
//   (~100M raw reads/frame at 10M×5). Cap keeps quality on dense waveforms
//   while bounding GPU bandwidth so period=1 (G2) stays interactive.
//
// At 1M × 2500 buckets ≈ 400 pts/bucket → full scan (exact; no 1M×5 regression).
// At 5M ≈ 2000 pts/bucket → DENSE_MAX candidates (~4× less bandwidth than a
//   512-cap; ~16× less than an uncapped scan).
// At 10M ≈ 4000 pts/bucket → same DENSE_MAX cap.
//
// **Approximation (all three entry points when rangeLen > 512):**
//   - LTTB / averages: triangle-area / mean over the uniform candidate set.
//   - min/max: argmin/argmax over candidates only — not the true bucket
//     extremum. Dense ECG/noise still preserves peaks well at 128 samples.
//   - Averages at extreme density use an even tighter set (see
//     bucketAverageCandidateCount) — coarse anchors are enough for parallel
//     LTTB while nearly free vs a second full candidate scan.
//
// Literal (not module const) so Chrome's WGSL front-end never couples this
// to workgroup_size / array-size resolution (see AGENTS.md WG_SIZE note).
//
// Map candidate index s ∈ [0, candCount) → raw index in [rangeStart, rangeEnd).
fn candidateRawIndex(rangeStart : u32, rangeLen : u32, s : u32, candCount : u32) -> u32 {
  if (candCount <= 1u || rangeLen <= 1u) {
    return rangeStart;
  }
  if (candCount >= rangeLen) {
    return rangeStart + s;
  }
  // Uniform including endpoints: floor(s * (rangeLen - 1) / (candCount - 1)).
  return rangeStart + mulDivU32(rangeLen - 1u, s, candCount - 1u);
}

// Exact scan while pts/bucket ≤ 512 (covers 1M×2500 ≈ 400). Above that,
// Phase B tight cap (128) for honest every-frame LTTB bandwidth.
// Shared by min/max + LTTB selection. Averages use bucketAverageCandidateCount.
fn bucketCandidateCount(rangeLen : u32) -> u32 {
  if (rangeLen > 512u) {
    return 128u;
  }
  return rangeLen;
}

// Averages only need coarse triangle anchors. At extreme density, scan far
// fewer points than LTTB selection (still endpoint-inclusive via candidateRawIndex).
fn bucketAverageCandidateCount(rangeLen : u32) -> u32 {
  if (rangeLen > 512u) {
    return 64u;
  }
  return rangeLen;
}

// Interior-bucket raw-index range, exclusive upper bound. Guarantees a
// non-empty range so reductions always have at least one candidate.
fn interiorBucketRange(bucketId : u32) -> vec2<u32> {
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;
  let buckets  = uni.targetBuckets;

  var result : vec2<u32> = vec2<u32>(visStart, visStart);

  if (buckets >= 3u && visEnd >= visStart + 2u) {
    let span     = visEnd - visStart - 2u;
    let interior = buckets - 2u;
    // Overflow-safe: see mulDivU32 (span*bucket u32 wrap).
    let lo       = visStart + 1u + mulDivU32(span, bucketId, interior);
    let hi       = visStart + 1u + mulDivU32(span, bucketId + 1u, interior);

    let maxIdx = visEnd - 1u;
    var loClamped = lo;
    if (loClamped > maxIdx) {
      loClamped = maxIdx;
    }
    var hiClamped = hi;
    if (hiClamped > maxIdx) {
      hiClamped = maxIdx;
    }
    if (hiClamped <= loClamped) {
      hiClamped = loClamped + 1u;
    }
    result = vec2<u32>(loClamped, hiClamped);
  }

  return result;
}

// WGSL has no isnan(); x != x is the IEEE-754 way to detect NaN.
fn isFiniteVec2(v : vec2<f32>) -> bool {
  return v.x == v.x && v.y == v.y;
}

// ─────────────────────────────────────────────────────────────────────────────
// Entry point 1: min/max per-bucket (argmin or argmax on y).
// Dispatched with \`max(targetBuckets - 2, 1)\` workgroups.
// ─────────────────────────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn minMaxDecimate(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid      = lid.x;
  let bucketId = wgid.x;
  let buckets  = uni.targetBuckets;
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;

  // Thread 0 of workgroup 0 writes the two fixed anchors (first/last points).
  // Writes are scalar; no barrier interaction.
  if (bucketId == 0u && tid == 0u && buckets >= 1u && visEnd > visStart) {
    output[0] = rawAt(visStart);
    if (buckets >= 2u) {
      output[buckets - 1u] = rawAt(visEnd - 1u);
    }
  }

  let range      = interiorBucketRange(bucketId);
  let rangeStart = range.x;
  let rangeEnd   = range.y;
  let wantMax    = (uni.mode & 1u) == 1u;

  // Sentinel initialization: start at opposite extreme of what we're seeking.
  var bestY   : f32 = 3.4e38;
  if (wantMax) {
    bestY = -3.4e38;
  }
  var bestIdx : u32 = rangeStart;

  // Stride over candidates in workgroup-sized chunks (64 threads each).
  // Oversized buckets are uniformly subsampled (see bucketCandidateCount).
  // Degenerate empty range → candCount 0 → every thread skips; reduction safe.
  let rangeLenMm = rangeEnd - rangeStart;
  let candCountMm = bucketCandidateCount(rangeLenMm);
  var sMm : u32 = tid;
  while (sMm < candCountMm) {
    let i = candidateRawIndex(rangeStart, rangeLenMm, sMm, candCountMm);
    let p = rawAt(i);
    if (isFiniteVec2(p)) {
      if (wantMax) {
        if (p.y > bestY) {
          bestY = p.y;
          bestIdx = i;
        }
      } else {
        if (p.y < bestY) {
          bestY = p.y;
          bestIdx = i;
        }
      }
    }
    sMm = sMm + 64u;
  }

  sharedScore[tid] = bestY;
  sharedIdx[tid]   = bestIdx;
  workgroupBarrier();

  // Tree reduction (workgroup size is a power of two — 64).
  var stride : u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      let otherScore = sharedScore[tid + stride];
      let otherIdx   = sharedIdx[tid + stride];
      let mine       = sharedScore[tid];
      var take : bool = false;
      if (wantMax) {
        take = otherScore > mine;
      } else {
        take = otherScore < mine;
      }
      if (take) {
        sharedScore[tid] = otherScore;
        sharedIdx[tid]   = otherIdx;
      }
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  // Only workgroups that correspond to actual interior buckets write an output.
  // Workgroup id 0 maps to interior bucket 0 → output slot 1. The last
  // dispatched workgroup maps to interior bucket (buckets - 3) → slot buckets-2.
  if (tid == 0u && buckets >= 3u && bucketId <= buckets - 3u) {
    output[bucketId + 1u] = rawAt(sharedIdx[0]);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Entry point 2: per-bucket averages (pre-pass for parallel LTTB).
// Dispatched with \`targetBuckets\` workgroups.
//
// Workgroup 0 writes averages[0] = raw[visibleStart] (first anchor).
// Workgroup (targetBuckets - 1) writes averages[last] = raw[visibleEnd - 1].
// Interior workgroups compute the mean of raw points in their interior bucket.
// ─────────────────────────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn computeBucketAverages(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid      = lid.x;
  let bucketId = wgid.x;
  let buckets  = uni.targetBuckets;
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;

  // Partition: isFirstAnchor (bucket 0), isLastAnchor (bucket last), else
  // interior. All three branches are uniform per workgroup because \`bucketId\`
  // and \`buckets\` are both workgroup-uniform.
  let isFirstAnchor = buckets >= 1u && bucketId == 0u;
  let isLastAnchor  = buckets >= 2u && bucketId + 1u == buckets;
  let isInterior    = buckets >= 3u && bucketId >= 1u && bucketId + 1u < buckets;

  // Anchor writes are single-scalar, so a non-uniform guard on tid is fine.
  if (isFirstAnchor && tid == 0u && visEnd > visStart) {
    averages[0] = rawAt(visStart);
  }
  if (isLastAnchor && tid == 0u && visEnd > visStart) {
    averages[buckets - 1u] = rawAt(visEnd - 1u);
  }

  // Interior bucket reduction. Even when !isInterior, all threads participate
  // in the shared-memory writes + barriers so the barrier is unconditionally
  // reached by the whole workgroup (single-exit uniform control flow).
  let range      = interiorBucketRange(bucketId - select(0u, 1u, isInterior));
  var rangeStart = range.x;
  var rangeEnd   = range.y;
  if (!isInterior) {
    // Collapse the range to zero so the accumulation loop is a no-op but the
    // barrier structure still fires for the whole workgroup.
    rangeStart = 0u;
    rangeEnd   = 0u;
  }

  var sumX : f32 = 0.0;
  var sumY : f32 = 0.0;
  var cnt  : u32 = 0u;

  // Uniform subsample when range is huge. Extreme density uses a tighter
  // average-only cap (bucketAverageCandidateCount) — anchors need less
  // precision than LTTB selection (Phase B bandwidth).
  let rangeLenAvg = rangeEnd - rangeStart;
  let candCountAvg = bucketAverageCandidateCount(rangeLenAvg);
  var sAvg : u32 = tid;
  while (sAvg < candCountAvg) {
    let i = candidateRawIndex(rangeStart, rangeLenAvg, sAvg, candCountAvg);
    let p = rawAt(i);
    if (isFiniteVec2(p)) {
      sumX = sumX + p.x;
      sumY = sumY + p.y;
      cnt  = cnt + 1u;
    }
    sAvg = sAvg + 64u;
  }

  sharedSumX[tid]  = sumX;
  sharedSumY[tid]  = sumY;
  sharedCount[tid] = cnt;
  workgroupBarrier();

  var stride : u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      sharedSumX[tid]  = sharedSumX[tid]  + sharedSumX[tid + stride];
      sharedSumY[tid]  = sharedSumY[tid]  + sharedSumY[tid + stride];
      sharedCount[tid] = sharedCount[tid] + sharedCount[tid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (isInterior && tid == 0u) {
    let totalCount = sharedCount[0];
    if (totalCount == 0u) {
      // Defensive fallback: empty bucket (all NaN). Use first raw point in the
      // nominal range so the downstream LTTB pass has a usable anchor.
      averages[bucketId] = rawAt(range.x);
    } else {
      let inv = 1.0 / f32(totalCount);
      averages[bucketId] = vec2<f32>(sharedSumX[0] * inv, sharedSumY[0] * inv);
    }
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Entry point 3: parallel LTTB.
// Dispatched with \`targetBuckets\` workgroups (one per output slot).
//
// Workgroup 0 writes output[0] = first anchor.
// Workgroup (targetBuckets - 1) writes output[last] = last anchor.
// Interior workgroups maximize triangle area against (averages[b-1], averages[b+1]).
// ─────────────────────────────────────────────────────────────────────────────

@compute @workgroup_size(64)
fn parallelLttbDecimate(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid      = lid.x;
  let bucketId = wgid.x;
  let buckets  = uni.targetBuckets;
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;

  let isFirstAnchor = buckets >= 1u && bucketId == 0u;
  let isLastAnchor  = buckets >= 2u && bucketId + 1u == buckets;
  let isInterior    = buckets >= 3u && bucketId >= 1u && bucketId + 1u < buckets;

  if (isFirstAnchor && tid == 0u && visEnd > visStart) {
    output[0] = rawAt(visStart);
  }
  if (isLastAnchor && tid == 0u && visEnd > visStart) {
    output[buckets - 1u] = rawAt(visEnd - 1u);
  }

  // Interior reduction — same uniform-barrier structure as computeBucketAverages.
  let range      = interiorBucketRange(bucketId - select(0u, 1u, isInterior));
  var rangeStart = range.x;
  var rangeEnd   = range.y;
  if (!isInterior) {
    rangeStart = 0u;
    rangeEnd   = 0u;
  }

  // Safe to read \`averages[bucketId ± 1]\` only when interior; otherwise we read
  // a zeroed slot (harmless since we won't write output in those workgroups).
  var anchor  : vec2<f32> = vec2<f32>(0.0, 0.0);
  var nextRef : vec2<f32> = vec2<f32>(0.0, 0.0);
  if (isInterior) {
    anchor  = averages[bucketId - 1u];
    nextRef = averages[bucketId + 1u];
  }

  var bestScore : f32 = -1.0;
  var bestIdx   : u32 = rangeStart;

  // Cap candidates on oversized buckets (see bucketCandidateCount).
  let rangeLenLttb = rangeEnd - rangeStart;
  let candCountLttb = bucketCandidateCount(rangeLenLttb);
  var sLttb : u32 = tid;
  while (sLttb < candCountLttb) {
    let i = candidateRawIndex(rangeStart, rangeLenLttb, sLttb, candCountLttb);
    let c = rawAt(i);
    if (isFiniteVec2(c)) {
      // Unsigned triangle area (scaled by 2) via the cross product.
      let area2 = abs((anchor.x - nextRef.x) * (c.y - anchor.y)
                    - (anchor.x - c.x)     * (nextRef.y - anchor.y));
      if (area2 > bestScore) {
        bestScore = area2;
        bestIdx   = i;
      }
    }
    sLttb = sLttb + 64u;
  }

  sharedScore[tid] = bestScore;
  sharedIdx[tid]   = bestIdx;
  workgroupBarrier();

  var stride : u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      let otherScore = sharedScore[tid + stride];
      if (otherScore > sharedScore[tid]) {
        sharedScore[tid] = otherScore;
        sharedIdx[tid]   = sharedIdx[tid + stride];
      }
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (isInterior && tid == 0u) {
    output[bucketId] = rawAt(sharedIdx[0]);
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Hierarchy-backed present (Phase B multi‑M FIFO)
//
// Tiles are physical (buffer index). Logical bucket ranges map to ≤2 physical
// spans via ringStart. Full tiles contribute aggregates without raw re-scan;
// partial edge tiles scan raw on tid 0 (≤ TILE points per edge).
//
// Present kernels are **tid-0 only** and **O(tiles per bucket)** — never
// full-scan partial tiles (that path was as expensive as legacy at 1M×2500
// where each bucket is ~1 partial tile). Candidates:
//   - tile min/max when arg index falls in the bucket physical range
//   - else tile min/max y still used as shape proxy for LTTB (G4 residual)
//   - partial edges: ≤8 uniform raw samples + endpoints (not ≤128/full)
//
// This is the G4 hierarchy residual class: approximate extrema/shape vs full
// scan, same intent as the 128-candidate dense cap, but much cheaper at multi‑M.
// ─────────────────────────────────────────────────────────────────────────────

fn physicalAt(physIdx : u32) -> vec2<f32> {
  return rawPoints[physIdx];
}

fn logicalToPhysical(logicalIdx : u32) -> u32 {
  if (uni.ringCapacity == 0u) {
    return logicalIdx;
  }
  let sum = uni.ringStart + logicalIdx;
  return select(sum, sum - uni.ringCapacity, sum >= uni.ringCapacity);
}

fn logicalSpanPhysical(rangeStart : u32, rangeEnd : u32, spanIdx : u32) -> vec3<u32> {
  let logLen = rangeEnd - rangeStart;
  if (logLen == 0u) {
    return vec3<u32>(0u, 0u, 0u);
  }
  if (uni.ringCapacity == 0u) {
    if (spanIdx == 0u) {
      return vec3<u32>(rangeStart, rangeEnd, 1u);
    }
    return vec3<u32>(0u, 0u, 0u);
  }
  let phys0 = logicalToPhysical(rangeStart);
  if (phys0 + logLen <= uni.ringCapacity) {
    if (spanIdx == 0u) {
      return vec3<u32>(phys0, phys0 + logLen, 1u);
    }
    return vec3<u32>(0u, 0u, 0u);
  }
  let firstLen = uni.ringCapacity - phys0;
  if (spanIdx == 0u) {
    return vec3<u32>(phys0, uni.ringCapacity, 1u);
  }
  if (spanIdx == 1u) {
    return vec3<u32>(0u, logLen - firstLen, 1u);
  }
  return vec3<u32>(0u, 0u, 0u);
}

@compute @workgroup_size(64)
fn hierarchyMinMaxDecimate(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid      = lid.x;
  let bucketId = wgid.x;
  let buckets  = uni.targetBuckets;
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;

  if (tid != 0u) {
    return;
  }

  if (bucketId == 0u && buckets >= 1u && visEnd > visStart) {
    output[0] = rawAt(visStart);
    if (buckets >= 2u) {
      output[buckets - 1u] = rawAt(visEnd - 1u);
    }
  }

  if (buckets < 3u || bucketId > buckets - 3u) {
    return;
  }

  let range      = interiorBucketRange(bucketId);
  let rangeStart = range.x;
  let rangeEnd   = range.y;
  let wantMax    = (uni.mode & 1u) == 1u;

  var bestY : f32 = 3.4e38;
  if (wantMax) {
    bestY = -3.4e38;
  }
  var bestPhys : u32 = logicalToPhysical(rangeStart);

  let cap = select(uni.rawPointCount, uni.ringCapacity, uni.ringCapacity > 0u);
  let tileCap = uni.tileCount;

  for (var spanIdx = 0u; spanIdx < 2u; spanIdx = spanIdx + 1u) {
    let sp = logicalSpanPhysical(rangeStart, rangeEnd, spanIdx);
    if (sp.z == 0u) { continue; }
    let pLo = sp.x;
    let pHi = sp.y;
    if (pHi <= pLo) { continue; }

    var tStart = pLo / 1024u;
    var tEnd = (pHi - 1u) / 1024u + 1u;
    if (tEnd > tileCap) { tEnd = tileCap; }
    var t = tStart;
    while (t < tEnd) {
      let tilePhys0 = t * 1024u;
      var tilePhys1 = tilePhys0 + 1024u;
      if (tilePhys1 > cap) { tilePhys1 = cap; }
      let fullyCovered = tilePhys0 >= pLo && tilePhys1 <= pHi;
      let tile = tiles[t];
      if (tile.count > 0u) {
        // Prefer tile arg if it lands in this bucket's physical span.
        if (wantMax) {
          if (tile.maxIdx >= pLo && tile.maxIdx < pHi && tile.maxY > bestY) {
            bestY = tile.maxY;
            bestPhys = tile.maxIdx;
          } else if (fullyCovered && tile.maxY > bestY) {
            bestY = tile.maxY;
            bestPhys = tile.maxIdx;
          }
        } else {
          if (tile.minIdx >= pLo && tile.minIdx < pHi && tile.minY < bestY) {
            bestY = tile.minY;
            bestPhys = tile.minIdx;
          } else if (fullyCovered && tile.minY < bestY) {
            bestY = tile.minY;
            bestPhys = tile.minIdx;
          }
        }
      }
      if (!fullyCovered) {
        let sLo = select(pLo, tilePhys0, tilePhys0 > pLo);
        let sHi = select(pHi, tilePhys1, tilePhys1 < pHi);
        if (sHi > sLo) {
          let rangeLen = sHi - sLo;
          var candCount = rangeLen;
          if (candCount > 8u) { candCount = 8u; }
          var s = 0u;
          while (s < candCount) {
            var i = sLo;
            if (candCount > 1u && rangeLen > 1u) {
              i = sLo + mulDivU32(rangeLen - 1u, s, candCount - 1u);
            }
            let p = physicalAt(i);
            if (isFiniteVec2(p)) {
              if (wantMax) {
                if (p.y > bestY) { bestY = p.y; bestPhys = i; }
              } else {
                if (p.y < bestY) { bestY = p.y; bestPhys = i; }
              }
            }
            s = s + 1u;
          }
        }
      }
      t = t + 1u;
    }
  }

  output[bucketId + 1u] = physicalAt(bestPhys);
}

@compute @workgroup_size(64)
fn hierarchyBucketAverages(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid      = lid.x;
  let bucketId = wgid.x;
  let buckets  = uni.targetBuckets;
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;

  if (tid != 0u) {
    return;
  }

  let isFirstAnchor = buckets >= 1u && bucketId == 0u;
  let isLastAnchor  = buckets >= 2u && bucketId + 1u == buckets;
  let isInterior    = buckets >= 3u && bucketId >= 1u && bucketId + 1u < buckets;

  if (isFirstAnchor && visEnd > visStart) {
    averages[0] = rawAt(visStart);
  }
  if (isLastAnchor && visEnd > visStart) {
    averages[buckets - 1u] = rawAt(visEnd - 1u);
  }
  if (!isInterior) {
    return;
  }

  let range      = interiorBucketRange(bucketId - 1u);
  let rangeStart = range.x;
  let rangeEnd   = range.y;

  var sumX : f32 = 0.0;
  var sumY : f32 = 0.0;
  var cnt  : u32 = 0u;

  let cap = select(uni.rawPointCount, uni.ringCapacity, uni.ringCapacity > 0u);
  let tileCap = uni.tileCount;

  for (var spanIdx = 0u; spanIdx < 2u; spanIdx = spanIdx + 1u) {
    let sp = logicalSpanPhysical(rangeStart, rangeEnd, spanIdx);
    if (sp.z == 0u) { continue; }
    let pLo = sp.x;
    let pHi = sp.y;
    if (pHi <= pLo) { continue; }

    var tStart = pLo / 1024u;
    var tEnd = (pHi - 1u) / 1024u + 1u;
    if (tEnd > tileCap) { tEnd = tileCap; }
    var t = tStart;
    while (t < tEnd) {
      let tilePhys0 = t * 1024u;
      var tilePhys1 = tilePhys0 + 1024u;
      if (tilePhys1 > cap) { tilePhys1 = cap; }
      let fullyCovered = tilePhys0 >= pLo && tilePhys1 <= pHi;
      let tile = tiles[t];
      if (fullyCovered) {
        sumX = sumX + tile.sumX;
        sumY = sumY + tile.sumY;
        cnt = cnt + tile.count;
      } else if (tile.count > 0u) {
        // Partial: scale tile mean by overlap count estimate (no full raw scan).
        let sLo = select(pLo, tilePhys0, tilePhys0 > pLo);
        let sHi = select(pHi, tilePhys1, tilePhys1 < pHi);
        let overlap = sHi - sLo;
        let tileLen = tilePhys1 - tilePhys0;
        if (tileLen > 0u && overlap > 0u) {
          let frac = f32(overlap) / f32(tileLen);
          let estCount = u32(f32(tile.count) * frac + 0.5);
          let useCount = select(1u, estCount, estCount > 0u);
          let inv = 1.0 / f32(tile.count);
          let meanX = tile.sumX * inv;
          let meanY = tile.sumY * inv;
          sumX = sumX + meanX * f32(useCount);
          sumY = sumY + meanY * f32(useCount);
          cnt = cnt + useCount;
        }
      }
      t = t + 1u;
    }
  }

  if (cnt == 0u) {
    averages[bucketId] = rawAt(rangeStart);
  } else {
    let inv = 1.0 / f32(cnt);
    averages[bucketId] = vec2<f32>(sumX * inv, sumY * inv);
  }
}

@compute @workgroup_size(64)
fn hierarchyParallelLttb(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid      = lid.x;
  let bucketId = wgid.x;
  let buckets  = uni.targetBuckets;
  let visStart = uni.visibleStart;
  let visEnd   = uni.visibleEnd;

  if (tid != 0u) {
    return;
  }

  let isFirstAnchor = buckets >= 1u && bucketId == 0u;
  let isLastAnchor  = buckets >= 2u && bucketId + 1u == buckets;
  let isInterior    = buckets >= 3u && bucketId >= 1u && bucketId + 1u < buckets;

  if (isFirstAnchor && visEnd > visStart) {
    output[0] = rawAt(visStart);
  }
  if (isLastAnchor && visEnd > visStart) {
    output[buckets - 1u] = rawAt(visEnd - 1u);
  }
  if (!isInterior) {
    return;
  }

  let range      = interiorBucketRange(bucketId - 1u);
  let rangeStart = range.x;
  let rangeEnd   = range.y;
  let anchor     = averages[bucketId - 1u];
  let nextRef    = averages[bucketId + 1u];

  var bestScore : f32 = -1.0;
  var bestPhys  : u32 = logicalToPhysical(rangeStart);

  let cap = select(uni.rawPointCount, uni.ringCapacity, uni.ringCapacity > 0u);
  let tileCap = uni.tileCount;

  for (var spanIdx = 0u; spanIdx < 2u; spanIdx = spanIdx + 1u) {
    let sp = logicalSpanPhysical(rangeStart, rangeEnd, spanIdx);
    if (sp.z == 0u) { continue; }
    let pLo = sp.x;
    let pHi = sp.y;
    if (pHi <= pLo) { continue; }

    var tStart = pLo / 1024u;
    var tEnd = (pHi - 1u) / 1024u + 1u;
    if (tEnd > tileCap) { tEnd = tileCap; }
    var t = tStart;
    while (t < tEnd) {
      let tilePhys0 = t * 1024u;
      var tilePhys1 = tilePhys0 + 1024u;
      if (tilePhys1 > cap) { tilePhys1 = cap; }
      let fullyCovered = tilePhys0 >= pLo && tilePhys1 <= pHi;
      let tile = tiles[t];
      if (tile.count > 0u) {
        // Always score tile min/max as LTTB candidates (O(1) per tile).
        // If arg is outside the bucket span, still use it as a shape proxy (G4)
        // but prefer clamping pick to an in-range endpoint when needed.
        var i0 = tile.minIdx;
        var i1 = tile.maxIdx;
        if (i0 < pLo || i0 >= pHi) {
          i0 = pLo;
        }
        if (i1 < pLo || i1 >= pHi) {
          i1 = select(pLo, pHi - 1u, pHi > pLo);
        }
        let c0 = physicalAt(i0);
        let c1 = physicalAt(i1);
        // Also score true tile extrema samples when in range (already handled)
        // and tile mean snapped to mid physical of overlap.
        let sLo = select(pLo, tilePhys0, tilePhys0 > pLo);
        let sHi = select(pHi, tilePhys1, tilePhys1 < pHi);
        let mid = sLo + (sHi - sLo) / 2u;
        let cMid = physicalAt(mid);

        let candidates = array<vec2<f32>, 3>(c0, c1, cMid);
        let candIdx = array<u32, 3>(i0, i1, mid);
        for (var ci = 0u; ci < 3u; ci = ci + 1u) {
          let c = candidates[ci];
          if (isFiniteVec2(c)) {
            let area2 = abs((anchor.x - nextRef.x) * (c.y - anchor.y)
                          - (anchor.x - c.x) * (nextRef.y - anchor.y));
            if (area2 > bestScore) {
              bestScore = area2;
              bestPhys = candIdx[ci];
            }
          }
        }

        // When tile arg is inside range, also score the exact tile extreme point
        // (may differ from clamped i0/i1 when we replaced out-of-range args).
        if (tile.minIdx >= pLo && tile.minIdx < pHi) {
          let c = physicalAt(tile.minIdx);
          let area2 = abs((anchor.x - nextRef.x) * (c.y - anchor.y)
                        - (anchor.x - c.x) * (nextRef.y - anchor.y));
          if (area2 > bestScore) {
            bestScore = area2;
            bestPhys = tile.minIdx;
          }
        }
        if (tile.maxIdx >= pLo && tile.maxIdx < pHi) {
          let c = physicalAt(tile.maxIdx);
          let area2 = abs((anchor.x - nextRef.x) * (c.y - anchor.y)
                        - (anchor.x - c.x) * (nextRef.y - anchor.y));
          if (area2 > bestScore) {
            bestScore = area2;
            bestPhys = tile.maxIdx;
          }
        }
      }
      if (!fullyCovered) {
        // Bounded edge refine: ≤8 samples (not 128 / not full tile).
        let sLo = select(pLo, tilePhys0, tilePhys0 > pLo);
        let sHi = select(pHi, tilePhys1, tilePhys1 < pHi);
        let rangeLen = sHi - sLo;
        var candCount = rangeLen;
        if (candCount > 8u) { candCount = 8u; }
        var s = 0u;
        while (s < candCount) {
          var i = sLo;
          if (candCount > 1u && rangeLen > 1u) {
            i = sLo + mulDivU32(rangeLen - 1u, s, candCount - 1u);
          }
          let c = physicalAt(i);
          if (isFiniteVec2(c)) {
            let area2 = abs((anchor.x - nextRef.x) * (c.y - anchor.y)
                          - (anchor.x - c.x) * (nextRef.y - anchor.y));
            if (area2 > bestScore) {
              bestScore = area2;
              bestPhys = i;
            }
          }
          s = s + 1u;
        }
      }
      t = t + 1u;
    }
  }

  output[bucketId] = physicalAt(bestPhys);
}
`,lw=`// decimationHierarchy.wgsl — GPU tile hierarchy maintain for streaming decimation.
//
// Physical-index tiles of size 1024 store min/max/sum aggregates over the raw
// storage buffer. Maintain is O(touched tiles): full rebuild on cold / equal-N
// rewrite, range invalidate on modular FIFO append overwrite or linear growth.
//
// Present path (hierarchyMinMax / hierarchyAverages / hierarchyLttb) lives in
// decimation.wgsl and reads these tiles. Tile layout is **physical** so ring
// wrap only rebuilds the overwritten physical range (not a full logical shift).
//
// Tile struct (32 bytes, 8 × u32/f32):
//   minY, maxY : f32
//   minIdx, maxIdx : u32   (physical indices of argmin/argmax y)
//   sumX, sumY : f32
//   count : u32
//   pad : u32
//
// Workgroup size is the literal 64 (Chrome WGSL lesson — do not use a shared
// const for both @workgroup_size and workgroup array sizes).

struct HierarchyMaintainUniforms {
  // Logical point count currently valid in the ring / linear buffer.
  rawPointCount    : u32,
  ringStart        : u32,
  // 0 = linear chronological; else fixed physical capacity of the ring.
  ringCapacity     : u32,
  // Physical indices that exist in raw storage (ringCapacity or rawPointCount).
  physicalCapacity : u32,
  // Inclusive-start tile index for this maintain dispatch.
  maintainStartTile : u32,
  // Number of tiles this dispatch rebuilds (workgroup count).
  maintainTileCount : u32,
  pad0 : u32,
  pad1 : u32,
};

struct Tile {
  minY   : f32,
  maxY   : f32,
  minIdx : u32,
  maxIdx : u32,
  sumX   : f32,
  sumY   : f32,
  count  : u32,
  pad    : u32,
};

@group(0) @binding(0) var<uniform> uni : HierarchyMaintainUniforms;
@group(0) @binding(1) var<storage, read> rawPoints : array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> tiles : array<Tile>;

var<workgroup> sharedMinY   : array<f32, 64>;
var<workgroup> sharedMaxY   : array<f32, 64>;
var<workgroup> sharedMinIdx : array<u32, 64>;
var<workgroup> sharedMaxIdx : array<u32, 64>;
var<workgroup> sharedSumX   : array<f32, 64>;
var<workgroup> sharedSumY   : array<f32, 64>;
var<workgroup> sharedCount  : array<u32, 64>;

fn isFiniteVec2(v : vec2<f32>) -> bool {
  return v.x == v.x && v.y == v.y;
}

// Rebuild one physical tile per workgroup. Tile size is literal 1024.
@compute @workgroup_size(64)
fn maintainTiles(
  @builtin(workgroup_id) wgid : vec3<u32>,
  @builtin(local_invocation_id) lid : vec3<u32>,
) {
  let tid = lid.x;
  let localTile = wgid.x;
  if (localTile >= uni.maintainTileCount) {
    // Still participate in barriers via zeroed reduction below.
  }

  let tileId = uni.maintainStartTile + localTile;
  // TILE = 1024 (literal).
  let physStart = tileId * 1024u;
  var physEnd = physStart + 1024u;
  if (physEnd > uni.physicalCapacity) {
    physEnd = uni.physicalCapacity;
  }

  // Only physical indices that currently hold live points contribute.
  // Linear: live = [0, rawPointCount).
  // Ring full (rawPointCount == ringCapacity): all physical indices live.
  // Ring filling (ringStart == 0, N < cap): live = [0, N).
  // After wrap, all physical slots hold live data when N == ringCapacity.
  var liveEnd = uni.rawPointCount;
  if (uni.ringCapacity > 0u && uni.rawPointCount >= uni.ringCapacity) {
    liveEnd = uni.ringCapacity;
  }
  if (physEnd > liveEnd && uni.ringCapacity == 0u) {
    physEnd = liveEnd;
  }
  // Ring mode after wrap: entire physicalCapacity is live when full.
  // During fill (ringStart==0): live is [0, rawPointCount).
  if (uni.ringCapacity > 0u && uni.rawPointCount < uni.ringCapacity) {
    if (physEnd > uni.rawPointCount) {
      physEnd = uni.rawPointCount;
    }
  }

  var bestMinY : f32 = 3.4e38;
  var bestMaxY : f32 = -3.4e38;
  var bestMinIdx : u32 = physStart;
  var bestMaxIdx : u32 = physStart;
  var sumX : f32 = 0.0;
  var sumY : f32 = 0.0;
  var cnt  : u32 = 0u;

  if (localTile < uni.maintainTileCount && physStart < physEnd) {
    var i = physStart + tid;
    while (i < physEnd) {
      let p = rawPoints[i];
      if (isFiniteVec2(p)) {
        if (p.y < bestMinY) {
          bestMinY = p.y;
          bestMinIdx = i;
        }
        if (p.y > bestMaxY) {
          bestMaxY = p.y;
          bestMaxIdx = i;
        }
        sumX = sumX + p.x;
        sumY = sumY + p.y;
        cnt = cnt + 1u;
      }
      i = i + 64u;
    }
  }

  sharedMinY[tid] = bestMinY;
  sharedMaxY[tid] = bestMaxY;
  sharedMinIdx[tid] = bestMinIdx;
  sharedMaxIdx[tid] = bestMaxIdx;
  sharedSumX[tid] = sumX;
  sharedSumY[tid] = sumY;
  sharedCount[tid] = cnt;
  workgroupBarrier();

  var stride : u32 = 32u;
  while (stride > 0u) {
    if (tid < stride) {
      let oMinY = sharedMinY[tid + stride];
      if (oMinY < sharedMinY[tid]) {
        sharedMinY[tid] = oMinY;
        sharedMinIdx[tid] = sharedMinIdx[tid + stride];
      }
      let oMaxY = sharedMaxY[tid + stride];
      if (oMaxY > sharedMaxY[tid]) {
        sharedMaxY[tid] = oMaxY;
        sharedMaxIdx[tid] = sharedMaxIdx[tid + stride];
      }
      sharedSumX[tid] = sharedSumX[tid] + sharedSumX[tid + stride];
      sharedSumY[tid] = sharedSumY[tid] + sharedSumY[tid + stride];
      sharedCount[tid] = sharedCount[tid] + sharedCount[tid + stride];
    }
    workgroupBarrier();
    stride = stride / 2u;
  }

  if (tid == 0u && localTile < uni.maintainTileCount) {
    var t : Tile;
    let total = sharedCount[0];
    if (total == 0u) {
      t.minY = 0.0;
      t.maxY = 0.0;
      t.minIdx = physStart;
      t.maxIdx = physStart;
      t.sumX = 0.0;
      t.sumY = 0.0;
      t.count = 0u;
      t.pad = 0u;
    } else {
      t.minY = sharedMinY[0];
      t.maxY = sharedMaxY[0];
      t.minIdx = sharedMinIdx[0];
      t.maxIdx = sharedMaxIdx[0];
      t.sumX = sharedSumX[0];
      t.sumY = sharedSumY[0];
      t.count = total;
      t.pad = 0u;
    }
    tiles[tileId] = t;
  }
}
`,ns=1024,uw=8192,cw=32;function Ar(e,t=ns){const n=Math.max(0,e|0);return n<=0?0:Math.ceil(n/t)}function Nl(e,t,n=ns){const i=Math.max(0,e|0),r=Math.max(i,t|0);if(r<=i)return null;const a=Math.floor(i/n),o=Math.floor((r-1)/n)+1;return{startTile:a,endTileExclusive:o}}function Ed(e,t,n){const i=n|0;if(i<=0)return[];const r=(e%i+i)%i,a=(t%i+i)%i;if(r===a)return[];if(a>r)return[{start:r,end:a}];const o=[{start:r,end:i}];return a>0&&o.push({start:0,end:a}),o}function dw(e){if(!e.hierarchyReady)return!1;const t=e.rawPointCount|0;if(t<uw)return!1;const n=Math.max(2,e.targetBuckets|0),i=Math.max(0,(e.visibleEnd|0)-(e.visibleStart|0)),r=Math.max(1,n-2);return i/r>512||(e.ringCapacity|0)>0||t>=25e4||t>=512*n}const Ml=64,fw=8,Td=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))},Dd=48,Sl=32,mw=0,pw=1;function hw(e,t){let n=!1;const i=t?.pipelineCache,r=e.createBindGroupLayout({label:"decimationCompute/bindGroupLayout",entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}},{binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}}]}),a=e.createBindGroupLayout({label:"decimationCompute/maintainBindGroupLayout",entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:"read-only-storage"}},{binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:"storage"}}]}),o=es(e,sw,"decimation.wgsl",i),s=es(e,lw,"decimationHierarchy.wgsl",i),l=(Ee,We)=>{var qe;const Mt=(qe=Ee.getCompilationInfo)==null?void 0:qe.bind(Ee);Mt&&Mt().then(Et=>{for(const Ft of Et.messages)Ft.type==="error"?console.error(`[${We}:${Ft.lineNum??0}:${Ft.linePos??0}] ${Ft.message}`):Ft.type==="warning"&&console.warn(`[${We}:${Ft.lineNum??0}:${Ft.linePos??0}] ${Ft.message}`)}).catch(()=>{})};l(o,"decimation.wgsl"),l(s,"decimationHierarchy.wgsl");const c=e.createPipelineLayout({bindGroupLayouts:[r]}),f=e.createPipelineLayout({bindGroupLayouts:[a]}),u=Ai(e,{label:"decimationCompute/minMaxPipeline",layout:c,compute:{module:o,entryPoint:"minMaxDecimate"}},i),d=Ai(e,{label:"decimationCompute/averagesPipeline",layout:c,compute:{module:o,entryPoint:"computeBucketAverages"}},i),m=Ai(e,{label:"decimationCompute/lttbPipeline",layout:c,compute:{module:o,entryPoint:"parallelLttbDecimate"}},i),p=Ai(e,{label:"decimationCompute/hierarchyMinMaxPipeline",layout:c,compute:{module:o,entryPoint:"hierarchyMinMaxDecimate"}},i),y=Ai(e,{label:"decimationCompute/hierarchyAveragesPipeline",layout:c,compute:{module:o,entryPoint:"hierarchyBucketAverages"}},i),b=Ai(e,{label:"decimationCompute/hierarchyLttbPipeline",layout:c,compute:{module:o,entryPoint:"hierarchyParallelLttb"}},i),w=Ai(e,{label:"decimationCompute/maintainPipeline",layout:f,compute:{module:s,entryPoint:"maintainTiles"}},i),M=cn(e,Dd,{label:"decimationCompute/uniforms"}),h=new ArrayBuffer(Dd),x=new Uint32Array(h),g=cn(e,Sl,{label:"decimationCompute/maintainUniforms0"}),S=cn(e,Sl,{label:"decimationCompute/maintainUniforms1"}),N=new ArrayBuffer(Sl),v=new Uint32Array(N);let F=null,P=null,B=0,R=null,C=null,I=null,O=0,T=null,A=null,G=null,L=!1,_=!1,$=null,U=null,E=-1,k=-1,V=-1,Y=-1,q,X=0,K=0,te=!1,D=0,J=!1,se=null,re=null,H=-1,xe=-1,ge=-1,ve=-1,Ce,ze=0,Se=0,we=!1,de=!1,Ae=!0,Ge=0,me=[],Ne=null,ae=-1,ie=0,Fe=0,Ue,Oe=!1,lt=0;const Me=2048,je=(Ee,We)=>We>0?We:Math.max(0,Ee),Ye=Ee=>{Ae=!0,Ge=0,me=[],de=!1,Ee<=0&&(Ge=0)},rt=(Ee,We,qe)=>{const Mt=Math.max(0,Math.min(qe,Ee)),Et=Math.max(Mt,Math.min(qe,We));if(Et<=Mt)return;if(Ae){Mt<Ge&&(Ge=Mt);return}const Ft=[];let Ct=Mt,Kt=Et;for(const Ot of me){if(Kt<Ot.start||Ct>Ot.endExclusive){Ft.push(Ot);continue}Ct=Math.min(Ct,Ot.start),Kt=Math.max(Kt,Ot.endExclusive)}Ft.push({start:Ct,endExclusive:Kt}),Ft.sort((Ot,Gt)=>Ot.start-Gt.start);const Zt=[];for(const Ot of Ft){const Gt=Zt[Zt.length-1];!Gt||Ot.start>Gt.endExclusive?Zt.push({...Ot}):Gt.endExclusive=Math.max(Gt.endExclusive,Ot.endExclusive)}Zt.length<=2?me=Zt:Ye(qe)},Nt=Ee=>{if(Ee<=0)return 0;if(Ae)return Math.max(0,Ee-Ge);let We=0;for(const qe of me)We+=Math.max(0,qe.endExclusive-qe.start);return We},gt=Ee=>{const We=Math.max(Ml,Ee);if(F&&P&&We<=B)return;B=Math.max(B,Math.max(Ml,Td(We)));const qe=B*2*4;if(F)try{F.destroy()}catch{}if(P)try{P.destroy()}catch{}F=e.createBuffer({label:"decimationCompute/outputBuffer",size:qe,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),P=e.createBuffer({label:"decimationCompute/averagesBuffer",size:qe,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),R=null,C=null,we=!0},ut=Ee=>{const We=Math.max(fw,Ar(Math.max(Ee,ns)));if(I&&We<=O)return;O=Math.max(O,Td(We));const qe=O*cw;if(I)try{I.destroy()}catch{}I=e.createBuffer({label:"decimationCompute/tilesBuffer",size:qe,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST}),Ye(O>0?O:We),R=null,C=null,T=null,A=null,G=null,we=!0},zt=Ee=>{R&&C===Ee||!F||!P||!I||(R=e.createBindGroup({label:"decimationCompute/bindGroup",layout:r,entries:[{binding:0,resource:{buffer:M}},{binding:1,resource:{buffer:Ee}},{binding:2,resource:{buffer:F}},{binding:3,resource:{buffer:P}},{binding:4,resource:{buffer:I}}]}),C=Ee,we=!0)},Je=Ee=>{T&&A&&G===Ee||I&&(T=e.createBindGroup({label:"decimationCompute/maintainBindGroup0",layout:a,entries:[{binding:0,resource:{buffer:g}},{binding:1,resource:{buffer:Ee}},{binding:2,resource:{buffer:I}}]}),A=e.createBindGroup({label:"decimationCompute/maintainBindGroup1",layout:a,entries:[{binding:0,resource:{buffer:S}},{binding:1,resource:{buffer:Ee}},{binding:2,resource:{buffer:I}}]}),G=Ee)},At=(Ee,We,qe,Mt,Et)=>{const Ft=je(We,Mt);ut(Ft);const Ct=Ar(Ft),Kt=Ne!=null,Zt=Kt&&Ne!==Ee,Ot=Kt&&Fe!==Mt,Gt=Kt&&de&&!Zt&&!Ot&&ae===We&&ie===qe&&Ue!==Et;if(Ct===0){Ye(0);return}if(Zt||Ot||Gt){Ye(Ct);return}if(!de&&Ae){if(Ge>Ct&&(Ge=0),pt&&Re!==Et&&We===Ie&&qe===ct&&Mt===le){Ye(Ct);return}return}if(!de){Ye(Ct);return}if(We>ae&&qe===ie){const $t=Nl(ae,We);$t&&rt($t.startTile,Math.min(Ct,$t.endTileExclusive),Ct);return}if(Mt>0&&We>=Mt&&ae>=Mt&&qe!==ie){const $t=Ed(ie,qe,Mt);for(const Sn of $t){const z=Nl(Sn.start,Sn.end);z&&rt(z.startTile,Math.min(Ct,z.endTileExclusive),Ct)}return}if(We!==ae||qe!==ie){Ye(Ct);return}};let ct=0,le=0,Ie=-1,Re,pt=!1;const $e=(Ee,We,qe)=>{if(!Ae||de||!pt||qe<=0||le<=0||Ee<qe||Ie<le||We===ct)return;const Mt=Ed(ct,We,qe);for(const Et of Mt){const Ft=Nl(Et.start,Et.end);Ft&&Ft.startTile<Ge&&(Ge=Ft.startTile)}},vt=()=>{if(!I)return!1;const Ee=E>=0?Ar(je(E,K)):O;return Ae?Ge<Math.max(Ee,1)||!de:me.some(We=>We.endExclusive>We.start)},Ve=()=>{if(n)throw new Error("DecimationCompute is disposed.")},wt=Ee=>{Ve();const{algorithm:We,rawBuffer:qe,rawPointCount:Mt,visibleStart:Et,visibleEnd:Ft,targetBuckets:Ct,contentVersion:Kt,ringStart:Zt,ringCapacity:Ot}=Ee,Gt=Math.max(0,Mt|0),$t=Math.min(Gt,Math.max(0,Et|0)),Sn=Math.min(Gt,Math.max($t,Ft|0)),z=Math.max(2,Ct|0),Q=Kt,ce=Math.max(0,(Ot??0)|0),ye=ce>0?Math.max(0,(Zt??0)|0)%ce:0;we=!1,gt(z);const Ke=je(Gt,ce);ut(Math.max(Ke,1)),zt(qe),Je(qe);const Te=we,be=Math.max(0,Sn-$t);if(Te&&(J=!1,se=null,re=null,H=-1,xe=-1,ge=-1,ve=-1,Ce=void 0,ze=0,Se=0),At(qe,Gt,ye,ce,Q),$e(Gt,ye,ce),$=We,U=qe,E=Gt,k=$t,V=Sn,Y=z,q=Q,X=ye,K=ce,ct=ye,le=ce,Ie=Gt,Re=Q,pt=!0,be<=0)return L=!0,_=!1,te=!1,D=0,0;const Qe=J&&se===We&&re===qe&&H===Gt&&xe===$t&&ge===Sn&&ve===z&&Ce===Q&&ze===ye&&Se===ce,dt=Ar(je(Gt,ce)),at=Nt(dt),it=Ae&&at>0&&at<=Me,_e=!Ae&&at>0,et=dw({rawPointCount:Gt,targetBuckets:z,visibleStart:$t,visibleEnd:Sn,ringCapacity:ce,hierarchyReady:de||it||_e});if(Qe)_=!1,te=et,D=ve;else{_=!0,te=et;const oe=je(Gt,ce),fe=Ar(oe);x[0]=Gt>>>0,x[1]=$t>>>0,x[2]=Sn>>>0,x[3]=z>>>0,x[4]=We==="max"?pw:We==="min"?mw:0,x[5]=ye>>>0,x[6]=ce>>>0,x[7]=0,x[8]=fe>>>0,x[9]=oe>>>0,x[10]=0,x[11]=0,fn(e,M,h),D=z}return L=!0,D},Xe=()=>{if(n||!L||!R)return!1;const Ee=Y,We=V-k;return Ee<2||We<=0?!1:_?!0:vt()},ft=(Ee,We,qe,Mt,Et,Ft,Ct,Kt)=>{if(Mt<=0||!U)return;Je(U);const Zt=We===0?g:S,Ot=We===0?T:A;Ot&&(v[0]=Et>>>0,v[1]=Ft>>>0,v[2]=Ct>>>0,v[3]=Kt>>>0,v[4]=qe>>>0,v[5]=Mt>>>0,v[6]=0,v[7]=0,fn(e,Zt,N),Ee.setPipeline(w),Ee.setBindGroup(0,Ot),Ee.dispatchWorkgroups(Mt))},xt=Ee=>{if(!U||!I||!vt())return 0;const We=E,qe=K,Mt=X,Et=je(We,qe),Ft=Ar(Et);if(Ft<=0)return 0;let Ct=0;if(Ae){let Ot=Math.max(0,Math.min(Ft,Ge)),Gt=Ft,$t=Gt-Ot;return $t<=0?(Ae=!1,me=[],Ge=0,de=!0,Ne=U,ae=We,ie=Mt,Fe=qe,Ue=q,0):($t>Me&&(Gt=Ot+Me,$t=Me),ft(Ee,0,Ot,$t,We,Mt,qe,Et),Ct=$t,Ge=Gt,Ge<Ft?(de=!1,Ae=!0,Ct):(Ae=!1,Ge=0,me=[],de=!0,Ne=U,ae=We,ie=Mt,Fe=qe,Ue=q,Ct))}const Kt=me.slice();me=[];let Zt=0;for(const Ot of Kt){const Gt=Math.max(0,Math.min(Ft,Ot.start)),$t=Math.max(Gt,Math.min(Ft,Ot.endExclusive))-Gt;$t<=0||(ft(Ee,Zt,Gt,$t,We,Mt,qe,Et),Ct+=$t,Zt=1)}return de=!0,Ne=U,ae=We,ie=Mt,Fe=qe,Ue=q,Ct},bt=Ee=>{if(!R)return;const We=Y,qe=te&&de;if(Ee.setBindGroup(0,R),$==="min"||$==="max"){Ee.setPipeline(qe?p:u);const Mt=Math.max(1,We-2);Ee.dispatchWorkgroups(Mt)}else Ee.setPipeline(qe?y:d),Ee.dispatchWorkgroups(We),Ee.setPipeline(qe?b:m),Ee.dispatchWorkgroups(We)};return{prepare:wt,needsEncode:Xe,encodeCompute:(Ee,We)=>{if(Ve(),!L||!R)return;const qe=Y,Mt=V-k;if(qe<2||Mt<=0){_=!1;return}const Et=vt(),Ft=_;if(!Et&&!Ft)return;const Ct=Ft,Kt=We==null,Zt=We??Ee.beginComputePass({label:"decimationCompute/computePass"});lt=Et?xt(Zt):0,te&&!de&&(te=!1),Ct&&(Oe=te&&de,bt(Zt),_=!1,J=!0,se=$,re=U,H=E,xe=k,ge=V,ve=Y,Ce=q,ze=X,Se=K),Kt&&Zt.end()},getOutputBuffer:()=>(F||(gt(Ml),ut(ns)),F),getOutputPointCount:()=>D,getHierarchyDebug:()=>({hierarchyReady:de,lastPresentHierarchy:Oe,lastMaintainTileCount:lt,preparedRawPointCount:E,preparedRingCapacity:K}),dispose:()=>{if(!n){n=!0;try{M.destroy()}catch{}try{g.destroy()}catch{}try{S.destroy()}catch{}if(F)try{F.destroy()}catch{}if(P)try{P.destroy()}catch{}if(I)try{I.destroy()}catch{}F=null,P=null,I=null,R=null,T=null,A=null,C=null,G=null,B=0,O=0,L=!1,_=!1,J=!1,de=!1,Ae=!0,Ge=0,me=[],pt=!1,Re=void 0,se=null,re=null,H=-1,xe=-1,ge=-1,ve=-1,Ce=void 0,ze=0,Se=0,$=null,U=null,E=-1,k=-1,V=-1,Y=-1,q=void 0,X=0,K=0,D=0,Ne=null,ae=-1,ie=0,Fe=0,Ue=void 0}}}}function yw(e){const t=e.length;let n=!1,i=!1,r=!1,a=!1,o=!1,s=!1,l=!1,c=!1,f=!1,u=!1,d=!1,m=!1;for(let p=0;p<t;p++){const y=e[p];switch(y.type){case"line":{i=!0,y.areaStyle&&(n=!0),ym.has(y.sampling)&&(m=!0);break}case"area":n=!0;break;case"scatter":y.mode==="density"?a=!0:r=!0;break;case"pie":o=!0;break;case"heatmap":s=!0;break;case"band":l=!0;break;case"candlestick":c=!0;break;case"ohlc":f=!0;break;case"errorBar":u=!0;break;case"impulse":d=!0;break}}return{seriesCount:t,area:n?t:0,line:i?t:0,scatter:r?t:0,scatterDensity:a?t:0,pie:o?t:0,heatmap:s?t:0,band:l?t:0,candlestick:c?t:0,ohlc:f?t:0,errorBar:u?t:0,impulse:d?t:0,decimation:m?t:0}}function zd(e,t){const n=yw(t);return e.ensureAreaRendererCount(n.area),e.ensureLineRendererCount(n.line),e.ensureDecimationComputeCount(n.decimation),e.ensureScatterRendererCount(n.scatter),e.ensureScatterDensityRendererCount(n.scatterDensity),e.ensurePieRendererCount(n.pie),e.ensureHeatmapRendererCount(n.heatmap),e.ensureBandRendererCount(n.band),e.ensureCandlestickRendererCount(n.candlestick),e.ensureOhlcRendererCount(n.ohlc),e.ensureErrorBarRendererCount(n.errorBar),e.ensureImpulseRendererCount(n.impulse),n}function gw(e){const{device:t,targetFormat:n,pipelineCache:i,sampleCount:r}=e,a=[],o=[],s=[],l=[],c=[],f=[],u=[],d=[],m=[],p=[],y=[],b=[],w=zv(t,{targetFormat:n,pipelineCache:i,sampleCount:r});function M(A){for(;a.length>A;){const G=a.pop();G?.dispose()}for(;a.length<A;)a.push(Sb(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function h(A){for(;o.length>A;){const G=o.pop();G?.dispose()}for(;o.length<A;)o.push(ru(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function x(A){for(;s.length>A;){const G=s.pop();G?.dispose()}for(;s.length<A;)s.push(_b(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function g(A){for(;l.length>A;){const G=l.pop();G?.dispose()}for(;l.length<A;)l.push(Kb(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function S(A){for(;c.length>A;){const G=c.pop();G?.dispose()}for(;c.length<A;)c.push(rv(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function N(A){for(;f.length>A;){const G=f.pop();G?.dispose()}for(;f.length<A;)f.push(cv(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function v(A){for(;u.length>A;){const G=u.pop();G?.dispose()}for(;u.length<A;)u.push(Wv(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function F(A){for(;d.length>A;){const G=d.pop();G?.dispose()}for(;d.length<A;)d.push(vv(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function P(A){for(;m.length>A;){const G=m.pop();G?.dispose()}for(;m.length<A;)m.push(Cv(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function B(A){for(;p.length>A;){const G=p.pop();G?.dispose()}for(;p.length<A;)p.push(Jv(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function R(A){for(;y.length>A;){const G=y.pop();G?.dispose()}for(;y.length<A;)y.push(ow(t,{targetFormat:n,pipelineCache:i,sampleCount:r}))}function C(A){for(;b.length>A;){const G=b.pop();G?.dispose()}for(;b.length<A;)b.push(hw(t,{pipelineCache:i}))}let I=null;function O(){return I||(I={areaRenderers:a,lineRenderers:o,scatterRenderers:s,scatterDensityRenderers:l,pieRenderers:c,heatmapRenderers:f,bandRenderers:u,candlestickRenderers:d,ohlcRenderers:m,errorBarRenderers:p,impulseRenderers:y,decimationComputes:b,barRenderer:w}),I}function T(){for(let A=0;A<a.length;A++)a[A].dispose();a.length=0;for(let A=0;A<o.length;A++)o[A].dispose();o.length=0;for(let A=0;A<s.length;A++)s[A].dispose();s.length=0;for(let A=0;A<l.length;A++)l[A].dispose();l.length=0;for(let A=0;A<c.length;A++)c[A].dispose();c.length=0;for(let A=0;A<f.length;A++)f[A].dispose();f.length=0;for(let A=0;A<u.length;A++)u[A].dispose();u.length=0;for(let A=0;A<d.length;A++)d[A].dispose();d.length=0;for(let A=0;A<m.length;A++)m[A].dispose();m.length=0;for(let A=0;A<p.length;A++)p[A].dispose();p.length=0;for(let A=0;A<y.length;A++)y[A].dispose();y.length=0;for(let A=0;A<b.length;A++)b[A].dispose();b.length=0,w.dispose()}return{ensureAreaRendererCount:M,ensureLineRendererCount:h,ensureScatterRendererCount:x,ensureScatterDensityRendererCount:g,ensurePieRendererCount:S,ensureHeatmapRendererCount:N,ensureBandRendererCount:v,ensureCandlestickRendererCount:F,ensureOhlcRendererCount:P,ensureErrorBarRendererCount:B,ensureImpulseRendererCount:R,ensureDecimationComputeCount:C,getState:O,dispose:T}}const xw=4,bw=4,Ud=`
struct VSOut { @builtin(position) pos: vec4f };

@vertex
fn vsMain(@builtin(vertex_index) i: u32) -> VSOut {
  var positions = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  var o: VSOut;
  o.pos = vec4f(positions[i], 0.0, 1.0);
  return o;
}

// Using textureLoad (no filtering) for pixel-exact blit into the MSAA overlay pass.
@group(0) @binding(0) var srcTex: texture_2d<f32>;

@fragment
fn fsMain(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let xy = vec2<i32>(pos.xy);
  return textureLoad(srcTex, xy, 0);
}
`;function Si(e){if(e)try{e.destroy()}catch{}}function vw(e){const{device:t,targetFormat:n}=e,i=e.sampleCount===1?1:4,r={mainColorTexture:null,mainColorView:null,mainResolveTexture:null,mainResolveView:null,overlayMsaaTexture:null,overlayMsaaView:null,overlayBlitBindGroup:null,overlayTargetsWidth:0,overlayTargetsHeight:0,overlayTargetsFormat:null},a=t.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:"float",viewDimension:"2d"}}]}),o=Nn(t,{label:"textureManager/overlayBlitPipeline",bindGroupLayouts:[a],vertex:{code:Ud,label:"textureManager/overlayBlit.wgsl"},fragment:{code:Ud,label:"textureManager/overlayBlit.wgsl",formats:n},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:i}},e.pipelineCache);function s(u,d,m){const p=Number.isFinite(u)?Math.max(1,Math.floor(u)):1,y=Number.isFinite(d)?Math.max(1,Math.floor(d)):1,b=m?.needResolveAndOverlay!==!1,w=m?.needMainColor!==!1,M=r.overlayTargetsWidth===p&&r.overlayTargetsHeight===y&&r.overlayTargetsFormat===n,h=!w||!!r.mainColorTexture,x=!b||r.mainResolveTexture&&r.overlayMsaaTexture&&r.overlayBlitBindGroup;if(M&&h&&x){let g=!1;!w&&r.mainColorTexture&&(Si(r.mainColorTexture),r.mainColorTexture=null,r.mainColorView=null,g=!0),!b&&(r.mainResolveTexture||r.overlayMsaaTexture)&&(Si(r.mainResolveTexture),Si(r.overlayMsaaTexture),r.mainResolveTexture=null,r.mainResolveView=null,r.overlayMsaaTexture=null,r.overlayMsaaView=null,r.overlayBlitBindGroup=null,g=!0),g&&(l=null);return}Si(r.mainColorTexture),Si(r.mainResolveTexture),Si(r.overlayMsaaTexture),r.mainColorTexture=null,r.mainColorView=null,r.mainResolveTexture=null,r.mainResolveView=null,r.overlayMsaaTexture=null,r.overlayMsaaView=null,r.overlayBlitBindGroup=null,w&&(r.mainColorTexture=t.createTexture({label:"textureManager/mainColorTexture",size:{width:p,height:y},sampleCount:i,format:n,usage:GPUTextureUsage.RENDER_ATTACHMENT}),r.mainColorView=r.mainColorTexture.createView()),b&&(r.mainResolveTexture=t.createTexture({label:"textureManager/mainResolveTexture",size:{width:p,height:y},format:n,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING}),r.mainResolveView=r.mainResolveTexture.createView(),r.overlayMsaaTexture=t.createTexture({label:"textureManager/annotationOverlayMsaaTexture",size:{width:p,height:y},sampleCount:i,format:n,usage:GPUTextureUsage.RENDER_ATTACHMENT}),r.overlayMsaaView=r.overlayMsaaTexture.createView(),r.overlayBlitBindGroup=t.createBindGroup({label:"textureManager/overlayBlitBindGroup",layout:a,entries:[{binding:0,resource:r.mainResolveView}]})),r.overlayTargetsWidth=p,r.overlayTargetsHeight=y,r.overlayTargetsFormat=n,l=null}let l=null;function c(){return l||(l={mainColorView:r.mainColorView,mainResolveView:r.mainResolveView,overlayMsaaView:r.overlayMsaaView,overlayBlitBindGroup:r.overlayBlitBindGroup,overlayBlitPipeline:o,msaaSampleCount:i,mainSceneMsaaSampleCount:i}),l}function f(){Si(r.mainColorTexture),Si(r.mainResolveTexture),Si(r.overlayMsaaTexture),r.mainColorTexture=null,r.mainColorView=null,r.mainResolveTexture=null,r.mainResolveView=null,r.overlayMsaaTexture=null,r.overlayMsaaView=null,r.overlayBlitBindGroup=null,r.overlayTargetsWidth=0,r.overlayTargetsHeight=0,r.overlayTargetsFormat=null,l=null}return{ensureTextures:s,getState:c,dispose:f}}const is=.1,Gd=0,rs=.05;function Hm(e,t){return e===void 0&&t===void 0}function ww(e){return e==="continuous"||e==="animated"||e==="sticky"?e:"sticky"}function Nw(e,t=rs){const n=Number.isFinite(t)&&t>=0?t:rs;if(e==null)return{min:n,max:n};if(typeof e=="number"){const i=Number.isFinite(e)&&e>=0?e:n;return{min:i,max:i}}if(Array.isArray(e)&&e.length>=2){const i=e[0],r=e[1],a=typeof i=="number"&&Number.isFinite(i)&&i>=0?i:n,o=typeof r=="number"&&Number.isFinite(r)&&r>=0?r:n;return{min:a,max:o}}return{min:n,max:n}}function jm(e,t){if(e===t)t=e+1;else if(e>t){const n=e;e=t,t=n}return{min:e,max:t}}function ou(e,t,n=rs){const{min:i,max:r}=e;if(!Number.isFinite(i)||!Number.isFinite(r))return{min:i,max:r};const a=Math.max(Math.abs(r-i),Number.EPSILON),o=Nw(t,n);return jm(i-a*o.min,r+a*o.max)}function Od(e,t=10,n,i=rs){const{min:r,max:a}=e;if(!Number.isFinite(r)||!Number.isFinite(a)||!(r>0)||!(a>0))return{min:r,max:a};const o=Number.isFinite(t)&&t>0&&t!==1?t:10,s=Math.log(o),l=ou({min:Math.log(r)/s,max:Math.log(a)/s},n,i);return{min:o**l.min,max:o**l.max}}function Mw(e,t,n){const i=Number.isFinite(n)?Math.min(1,Math.max(0,n)):1;if(e==null||!Number.isFinite(e.min)||!Number.isFinite(e.max))return{domain:{min:t.min,max:t.max},settled:!0};if(i>=1)return{domain:{min:t.min,max:t.max},settled:!0};const r=e.min+(t.min-e.min)*i,a=e.max+(t.max-e.max)*i,o=jm(r,a),s=Math.max(Math.abs(t.max-t.min),Number.EPSILON)*1e-4,l=Math.abs(o.min-t.min)<=s&&Math.abs(o.max-t.max)<=s;return{domain:l?{min:t.min,max:t.max}:o,settled:l}}function Sw(e,t,n){return e===!0||!Hm(t,n)}function Fw(e,t,n){return n.skipSticky?{min:e.min,max:e.max}:t!=null&&Number.isFinite(t.min)&&Number.isFinite(t.max)?t:{min:e.min,max:e.max}}function Cu(e,t,n=is){const{min:i,max:r}=e;if(!Number.isFinite(i)||!Number.isFinite(r))return{min:i,max:r};const a=Math.max(r-i,Number.EPSILON),o=a*n,s=Math.max(a*1e-9,Number.EPSILON),l=(u,d)=>{if(u===d)d=u+1;else if(u>d){const m=u;u=d,d=m}return{min:u,max:d}};if(!t||!Number.isFinite(t.min)||!Number.isFinite(t.max))return l(i,r);if(i>=t.min&&r<=t.max)return i>t.min+s?l(i,r):t;let c,f;return i>t.min+s&&r>t.max?(c=i,f=r+o):(c=i<t.min?i-o:t.min,i>t.min+s&&(c=i),f=r>t.max?r+o:t.max),l(c,f)}function qm(e,t,n=10,i=is){const{min:r,max:a}=e;if(!Number.isFinite(r)||!Number.isFinite(a)||!(r>0)||!(a>0))return{min:r,max:a};const o=Number.isFinite(n)&&n>0&&n!==1?n:10,s=Math.log(o),l=Math.log(r)/s,c=Math.log(a)/s,f=t!=null&&t.min>0&&t.max>0&&Number.isFinite(t.min)&&Number.isFinite(t.max)?{min:Math.log(t.min)/s,max:Math.log(t.max)/s}:null,u=Cu({min:l,max:c},f,i);return{min:o**u.min,max:o**u.max}}function Wd(e){if(e.updateTransitionActive){const a=e.transitionDomain??e.dataDomain;return{domain:{min:a.min,max:a.max},mode:"transition",nextSticky:null,nextAnimatedDisplay:null,needsFrame:!1}}if(!Hm(e.explicitMin,e.explicitMax))return{domain:{min:e.dataDomain.min,max:e.dataDomain.max},mode:"explicit",nextSticky:null,nextAnimatedDisplay:null,needsFrame:!1};const t=e.axisType==="log",n=e.logBase??10,i=ww(e.autoRange);if(i==="continuous")return{domain:t?Od(e.dataDomain,n,e.growBy):ou(e.dataDomain,e.growBy),mode:"continuous",nextSticky:null,nextAnimatedDisplay:null,needsFrame:!1};if(i==="animated"){const a=t?Od(e.dataDomain,n,e.growBy):ou(e.dataDomain,e.growBy),o=typeof e.animatedAlpha=="number"&&Number.isFinite(e.animatedAlpha)?e.animatedAlpha:.22,s=Mw(e.animatedDisplay,a,o);return{domain:s.domain,mode:"animated",nextSticky:null,nextAnimatedDisplay:s.domain,needsFrame:!s.settled}}if(t){const a=qm(e.dataDomain,e.sticky,n,is);return{domain:a,mode:"sticky",nextSticky:a,nextAnimatedDisplay:null,needsFrame:!1}}const r=Cu(e.dataDomain,e.sticky,is);return{domain:r,mode:"sticky",nextSticky:r,nextAnimatedDisplay:null,needsFrame:!1}}function Cw(e,t=120){if(!Number.isFinite(e)||e<=0)return 1;const n=Number.isFinite(t)&&t>0?t:120,i=1-Math.exp(-e/n);return i>=1?1:i}const Aw=50;function Ld(e){const t=e.indexOf("epoch:");return t<0?"":e.slice(t,t+24)}function Vd(e){const t=e.indexOf("th:");if(t<0)return"";const n=e.indexOf("|",t);return n<0?e.slice(t):e.slice(t,n+1)}function Iw(e){if(e.nextFullSignature===e.lastFullSignature&&e.lastFullSignature!=="")return{shouldUpdate:!1,positionOnly:!1,contentChanged:!1,epochChanged:!1,tickSetChanged:!1,reason:"unchanged"};if(e.lastFullSignature==="")return{shouldUpdate:!0,positionOnly:!1,contentChanged:!0,epochChanged:!0,tickSetChanged:!0,reason:"first"};const t=e.nextContentSignature!==e.lastContentSignature,n=Ld(e.lastContentSignature)!==Ld(e.nextContentSignature),i=e.lastTickHashSegment??Vd(e.lastContentSignature),r=e.nextTickHashSegment??Vd(e.nextContentSignature),a=i!==r&&r!=="";return t?n?{shouldUpdate:!0,positionOnly:!1,contentChanged:!0,epochChanged:!0,tickSetChanged:a,reason:"epoch"}:a?{shouldUpdate:!0,positionOnly:!1,contentChanged:!0,epochChanged:!1,tickSetChanged:!0,reason:"tick-set"}:e.nowMs-e.lastUpdateMs>=Aw?{shouldUpdate:!0,positionOnly:!1,contentChanged:!0,epochChanged:!1,tickSetChanged:!1,reason:"structural-throttle"}:{shouldUpdate:!1,positionOnly:!1,contentChanged:!0,epochChanged:!1,tickSetChanged:!1,reason:"skip-throttle"}:{shouldUpdate:!0,positionOnly:!0,contentChanged:!1,epochChanged:!1,tickSetChanged:!1,reason:"position-only"}}function Pw(e){if(e==null)return!0;const{start:t,end:n}=e;if(!Number.isFinite(t)||!Number.isFinite(n))return!0;const i=.5;return t<=i&&n>=100-i}const _d=Pw;function Km(e,t){const n=t?.xWindow,i=t?.positiveOnly===!0,r=t?.expandEqual??!i;let a=Number.POSITIVE_INFINITY,o=Number.NEGATIVE_INFINITY;const s=n!=null&&Number.isFinite(n.min)&&Number.isFinite(n.max),l=s?n.min:0,c=s?n.max:0,f=He(e);for(let u=0;u<f;u++){if(s){const m=Pe(e,u);if(!Number.isFinite(m)||m<l||m>c)continue}const d=yt(e,u);Number.isFinite(d)&&(i&&!(d>0)||(d<a&&(a=d),d>o&&(o=d)))}return!Number.isFinite(a)||!Number.isFinite(o)||i&&(!(a>0)||!(o>0))?null:(r&&a===o&&(o=a+1),{yMin:a,yMax:o})}function Bw(e,t){return Km(e,{xWindow:t,positiveOnly:!1,expandEqual:!0})}function kw(e,t){return Km(e,{xWindow:t,positiveOnly:!0,expandEqual:!1})}const Yd=`// crosshair.wgsl
// Minimal crosshair line shader:
// - Vertex input: vec2<f32> position in clip-space coordinates
// - VS uniform: transform mat4 (identity)
// - FS uniform: solid RGBA color

struct VSUniforms {
  transform: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct FSUniforms {
  color: vec4<f32>,
};

@group(0) @binding(1) var<uniform> fsUniforms: FSUniforms;

struct VSIn {
  @location(0) position: vec2<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
};

@vertex
fn vsMain(in: VSIn) -> VSOut {
  var out: VSOut;
  out.clipPosition = vsUniforms.transform * vec4<f32>(in.position, 0.0, 1.0);
  return out;
}

@fragment
fn fsMain() -> @location(0) vec4<f32> {
  return fsUniforms.color;
}

`,Rw=e=>e+3&-4,Ew=1024,Tw=128,Dw=16384,zw=e=>{if(e.byteOffset&3)throw new Error("createStreamBuffer.write: data.byteOffset must be 4-byte aligned.");return new Uint32Array(e.buffer,e.byteOffset,e.byteLength>>>2)};function Uw(e,t){if(!Number.isFinite(t)||t<=0)throw new Error(`createStreamBuffer(maxSize): maxSize (bytes) must be a positive number. Received: ${String(t)}`);const n=Math.max(4,Math.floor(t)),i=Rw(n),r=e.limits.maxBufferSize;if(i>r)throw new Error(`createStreamBuffer(maxSize): requested size ${i} bytes exceeds device.limits.maxBufferSize (${r}).`);const a=i>>>2,o=p=>({buffer:e.createBuffer({label:p,size:i,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST}),mirror:new Uint32Array(a)}),s=[o("streamBuffer/a"),o("streamBuffer/b")];let l=!1,c=0,f=0;const u=()=>{if(l)throw new Error("createStreamBuffer: StreamBuffer is disposed.")},d=(p,y,b)=>{const w=s[p],M=w.mirror;if(b<0||b>y.length)throw new Error("createStreamBuffer.write: internal error (invalid usedWords).");if(b===0)return;const h=b<<2;e.queue.writeBuffer(w.buffer,0,y.buffer,y.byteOffset,h),M.set(y.subarray(0,b),0)},m=(p,y,b)=>{const w=s[p],M=w.mirror;if(b<0||b>y.length)throw new Error("createStreamBuffer.write: internal error (invalid usedWords).");const h=b<<2;if(h>0&&h<=Ew){d(p,y,b);return}const x=[];let g=0,S=0,N=0;for(;N<b;){for(;N<b&&M[N]===y[N];)N++;if(N>=b)break;const v=N;for(N++;N<b&&M[N]!==y[N];)N++;const F=N;if(x.push([v,F]),g++,S+=F-v,g>Tw||S>Dw){d(p,y,b);return}}for(let v=0;v<x.length;v++){const[F,P]=x[v],B=F<<2,R=P-F<<2;e.queue.writeBuffer(w.buffer,B,y.buffer,y.byteOffset+B,R),M.set(y.subarray(F,P),F)}};return{write:p=>{if(u(),p.length&1)throw new Error("createStreamBuffer.write: data length must be even (vec2<f32> vertices).");const y=p.byteLength;if(y>i)throw new Error(`createStreamBuffer.write: data.byteLength (${y}) exceeds capacity (${i}). Increase maxSize.`);const b=p.length>>>1;if(y===0){f=b;return}const w=zw(p),M=1-c;m(M,w,w.length),c=M,f=b},getBuffer:()=>(u(),s[c].buffer),getVertexCount:()=>(u(),f),dispose:()=>{if(!l){l=!0,f=0;for(const p of s)try{p.buffer.destroy()}catch{}}}}}const Gw="bgra8unorm",Ow=[1,1,1,.8],Ww=8,Lw=6,Vw=4,Zm=8192,_w=(()=>{const e=new ArrayBuffer(64);return new Float32Array(e).set([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),e})(),Yw=e=>Number.isFinite(e.left)&&Number.isFinite(e.right)&&Number.isFinite(e.top)&&Number.isFinite(e.bottom)&&Number.isFinite(e.canvasWidth)&&Number.isFinite(e.canvasHeight),lo=(e,t,n)=>Math.min(n,Math.max(t,e|0)),$w=(e,t)=>{if(!Number.isFinite(e)||e<0)throw new Error("CrosshairRenderer.prepare: lineWidth must be a finite non-negative number.");if(e===0)return[];const n=e*t,i=Math.max(1,Math.min(Ww,Math.round(n))),r=(i-1)/2,a=[];for(let o=0;o<i;o++)a.push(o-r);return a},Ir=(e,t)=>e/t*2-1,Pr=(e,t)=>1-e/t*2,uo=(e,t)=>{e.push(t[0],t[1],t[2],t[3])},$d=(e,t)=>{if(!Number.isFinite(e)||!Number.isFinite(t))return[];const n=Math.min(e,t),i=Math.max(e,t);if(i<=n)return[];const r=Lw,a=r+Vw;if(!Number.isFinite(a))return[];const o=Math.ceil((i-n)/a);if(!Number.isFinite(o)||o<=0)return[];const s=[];let l=n;for(;l<i;){const c=l,f=Math.min(l+r,i);f>c&&s.push([c,f]),l+=a}return s},Xw=(e,t,n,i)=>{if(!Number.isFinite(e)||!Number.isFinite(t))throw new Error("CrosshairRenderer.prepare: x and y must be finite numbers.");if(!Yw(n))throw new Error("CrosshairRenderer.prepare: gridArea dimensions must be finite numbers.");if(n.canvasWidth<=0||n.canvasHeight<=0)throw new Error("CrosshairRenderer.prepare: canvas dimensions must be positive.");if(n.left<0||n.right<0||n.top<0||n.bottom<0)throw new Error("CrosshairRenderer.prepare: gridArea margins must be non-negative.");const{canvasWidth:r,canvasHeight:a}=n,o=Number.isFinite(n.devicePixelRatio)&&n.devicePixelRatio>0?n.devicePixelRatio:1,s=n.left*o,l=r-n.right*o,c=n.top*o,f=a-n.bottom*o,u=lo(Math.floor(s),0,Math.max(0,r)),d=lo(Math.floor(c),0,Math.max(0,a)),m=lo(Math.ceil(l),0,Math.max(0,r)),p=lo(Math.ceil(f),0,Math.max(0,a)),y=Math.max(0,m-u),b=Math.max(0,p-d),w=e*o,M=t*o,h=$w(i.lineWidth,o);if(h.length===0||!i.showX&&!i.showY)return{vertices:new Float32Array(0),scissor:{x:u,y:d,w:y,h:b}};const x=[],g=i.showX?$d(c,f):[],S=i.showY?$d(s,l):[],N=((i.showX?g.length:0)+(i.showY?S.length:0))*h.length*2,v=N>0&&N<=Zm,F=B=>{const R=Ir(B,r),C=Pr(c,a),I=Pr(f,a);uo(x,[R,C,R,I])},P=B=>{const R=Pr(B,a),C=Ir(s,r),I=Ir(l,r);uo(x,[C,R,I,R])};if(i.showX)for(let B=0;B<h.length;B++){const R=w+h[B];if(!v){F(R);continue}const C=Ir(R,r);for(let I=0;I<g.length;I++){const[O,T]=g[I],A=Pr(O,a),G=Pr(T,a);uo(x,[C,A,C,G])}}if(i.showY)for(let B=0;B<h.length;B++){const R=M+h[B];if(!v){P(R);continue}const C=Pr(R,a);for(let I=0;I<S.length;I++){const[O,T]=S[I],A=Ir(O,r),G=Ir(T,r);uo(x,[A,C,G,C])}}return{vertices:new Float32Array(x),scissor:{x:u,y:d,w:y,h:b}}};function Hw(e,t){let n=!1,i=!0;const r=t?.targetFormat??Gw,a=t?.sampleCount??1,o=Number.isFinite(a)?Math.max(1,Math.floor(a)):1,s=t?.pipelineCache,l=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}},{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}}]}),c=cn(e,64,{label:"crosshairRenderer/vsUniforms"}),f=cn(e,16,{label:"crosshairRenderer/fsUniforms"}),u=e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:c}},{binding:1,resource:{buffer:f}}]}),d=Nn(e,{label:"crosshairRenderer/pipeline",bindGroupLayouts:[l],vertex:{code:Yd,label:"crosshair.wgsl",buffers:[{arrayStride:8,stepMode:"vertex",attributes:[{shaderLocation:0,format:"float32x2",offset:0}]}]},fragment:{code:Yd,label:"crosshair.wgsl",formats:r,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"line-list",cullMode:"none"},multisample:{count:o}},s),m=Uw(e,Zm*8);let p=0,y=0,b=0,w={x:0,y:0,w:0,h:0};const M=()=>{if(n)throw new Error("CrosshairRenderer is disposed.")};return{prepare:(h,x,g,S)=>{if(M(),typeof S.showX!="boolean"||typeof S.showY!="boolean")throw new Error("CrosshairRenderer.prepare: showX/showY must be boolean.");if(typeof S.color!="string")throw new Error("CrosshairRenderer.prepare: color must be a string.");if(!Number.isFinite(S.lineWidth)||S.lineWidth<0)throw new Error("CrosshairRenderer.prepare: lineWidth must be a finite non-negative number.");const{vertices:N,scissor:v}=Xw(h,x,g,S);N.byteLength===0?p=0:(m.write(N),p=m.getVertexCount()),fn(e,c,_w);const F=Mn(S.color)??Ow,P=new ArrayBuffer(16);new Float32Array(P).set([F[0],F[1],F[2],F[3]]),fn(e,f,P),y=g.canvasWidth,b=g.canvasHeight,w=v},render:h=>{M(),i&&p!==0&&(y<=0||b<=0||(h.setScissorRect(w.x,w.y,w.w,w.h),h.setPipeline(d),h.setBindGroup(0,u),h.setVertexBuffer(0,m.getBuffer()),h.draw(p),h.setScissorRect(0,0,y,b)))},setVisible:h=>{M(),i=!!h},dispose:()=>{if(!n){n=!0;try{c.destroy()}catch{}try{f.destroy()}catch{}m.dispose(),p=0,y=0,b=0,w={x:0,y:0,w:0,h:0}}}}}const Xd=`// highlight.wgsl
// Draws an anti-aliased ring highlight around a point.
//
// Contract:
// - \`@builtin(position)\` in the fragment stage is framebuffer-space pixels.
// - The renderer supplies \`center\` and ring sizes in *device pixels*.

struct Uniforms {
  center: vec2<f32>,
  radius: f32,
  thickness: f32,
  color: vec4<f32>,
  outlineColor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VSOut {
  @builtin(position) position: vec4<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vertexIndex: u32) -> VSOut {
  // Fullscreen triangle.
  // Covers clip-space [-1,1] with 3 verts: (-1,-1), (3,-1), (-1,3)
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );

  var out: VSOut;
  out.position = vec4<f32>(positions[vertexIndex], 0.0, 1.0);
  return out;
}

fn ringCoverage(distancePx: f32, radiusPx: f32, thicknessPx: f32) -> f32 {
  let aa = 1.0; // ~1px antialias band (device pixels)
  let halfT = max(0.5, thicknessPx * 0.5);
  let a0 = smoothstep(radiusPx - halfT - aa, radiusPx - halfT + aa, distancePx);
  let a1 = smoothstep(radiusPx + halfT - aa, radiusPx + halfT + aa, distancePx);
  return clamp(a0 - a1, 0.0, 1.0);
}

@fragment
fn fsMain(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let d = distance(fragPos.xy, u.center);

  let ring = ringCoverage(d, u.radius, u.thickness);
  let outline = ringCoverage(d, u.radius, u.thickness + 2.0);

  let cover = max(ring, outline);
  if (cover <= 0.0) {
    discard;
  }

  // Blend between outline and ring color based on relative coverage,
  // then apply total coverage as alpha.
  let t = clamp(select(0.0, ring / cover, cover > 0.0), 0.0, 1.0);
  let rgb = mix(u.outlineColor.rgb, u.color.rgb, t);
  let a = mix(u.outlineColor.a, u.color.a, t) * cover;
  return vec4<f32>(rgb, a);
}

`,jw="bgra8unorm",qw=[1,1,1,1],co=e=>Math.min(1,Math.max(0,e)),fo=(e,t,n)=>Math.min(n,Math.max(t,e|0)),Kw=e=>Number.isFinite(e.x)&&Number.isFinite(e.y)&&Number.isFinite(e.w)&&Number.isFinite(e.h),Zw=(e,t)=>{const n=Number.isFinite(t)?t:1;return[co(e[0]*n),co(e[1]*n),co(e[2]*n),co(e[3])]},Qw=e=>.2126*e[0]+.7152*e[1]+.0722*e[2];function Jw(e,t){let n=!1,i=!0;const r=t?.targetFormat??jw,a=t?.sampleCount??1,o=Number.isFinite(a)?Math.max(1,Math.floor(a)):1,s=t?.pipelineCache,l=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:"uniform"}}]}),c=cn(e,48,{label:"highlightRenderer/uniforms"}),f=e.createBindGroup({layout:l,entries:[{binding:0,resource:{buffer:c}}]}),u=Nn(e,{label:"highlightRenderer/pipeline",bindGroupLayouts:[l],vertex:{code:Xd,label:"highlight.wgsl"},fragment:{code:Xd,label:"highlight.wgsl",formats:r,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:o}},s);let d=0,m=0,p={x:0,y:0,w:0,h:0},y=!1;const b=()=>{if(n)throw new Error("HighlightRenderer is disposed.")};return{prepare:(w,M,h)=>{if(b(),!Number.isFinite(w.centerDeviceX)||!Number.isFinite(w.centerDeviceY))throw new Error("HighlightRenderer.prepare: point center must be finite.");if(!Number.isFinite(w.canvasWidth)||!Number.isFinite(w.canvasHeight)||w.canvasWidth<=0||w.canvasHeight<=0)throw new Error("HighlightRenderer.prepare: canvasWidth/canvasHeight must be positive finite numbers.");if(!Kw(w.scissor))throw new Error("HighlightRenderer.prepare: scissor must be finite.");if(!Number.isFinite(h)||h<0)throw new Error("HighlightRenderer.prepare: size must be a finite non-negative number.");const x=w.devicePixelRatio,g=Number.isFinite(x)&&x>0?x:1,S=h*g,N=Math.max(1,S*1.5),v=Math.max(1,Math.round(Math.max(2,N*.25))),F=Mn(M)??qw,P=Zw(F,1.25),B=Qw(F)>.7?[0,0,0,.9]:[1,1,1,.9],R=new ArrayBuffer(48);new Float32Array(R).set([w.centerDeviceX,w.centerDeviceY,N,v,P[0],P[1],P[2],1,B[0],B[1],B[2],B[3]]),fn(e,c,R),d=w.canvasWidth,m=w.canvasHeight;const C=fo(Math.floor(w.scissor.x),0,Math.max(0,w.canvasWidth)),I=fo(Math.floor(w.scissor.y),0,Math.max(0,w.canvasHeight)),O=fo(Math.ceil(w.scissor.x+w.scissor.w),0,Math.max(0,w.canvasWidth)),T=fo(Math.ceil(w.scissor.y+w.scissor.h),0,Math.max(0,w.canvasHeight));p={x:C,y:I,w:Math.max(0,O-C),h:Math.max(0,T-I)},y=!0},render:w=>{b(),i&&y&&(d<=0||m<=0||p.w===0||p.h===0||(w.setScissorRect(p.x,p.y,p.w,p.h),w.setPipeline(u),w.setBindGroup(0,f),w.draw(3),w.setScissorRect(0,0,d,m)))},setVisible:w=>{b(),i=!!w},dispose:()=>{if(!n){n=!0;try{c.destroy()}catch{}d=0,m=0,p={x:0,y:0,w:0,h:0},y=!1}}}}const Hd=`// Reference line renderer (axis-aligned, instanced quads).
//
// Coordinate conventions:
// - Instance position is provided in CANVAS-LOCAL CSS pixels (same coordinate space as pointer events).
// - Plot rect is provided in DEVICE pixels (computed from grid margins + DPR).
// - Line width and dash lengths are provided in CSS pixels and converted in-shader using DPR.
//
// Scissoring/clipping:
// - The render coordinator is expected to set a scissor rect for the plot area before drawing.
// - This shader simply draws full-height/full-width quads; clipping is handled by scissor.
//
// Dash semantics:
// - lineDash is a repeating on/off sequence in CSS pixels, starting with "on" at t=0.
// - Up to 8 dash entries are supported per line (truncated on CPU).
//
// Performance:
// - Vertex stage expands each instance into a quad (2 triangles, 6 vertices).
// - We intentionally avoid snapping to integer device pixels to prevent visible stepping/jiggle
//   while zooming; edge AA is handled in the fragment stage.

struct VSUniforms {
  canvasSize : vec2<f32>,     // device pixels (canvas.width, canvas.height)
  plotOrigin : vec2<f32>,     // device pixels (plotLeft, plotTop)
  plotSize : vec2<f32>,       // device pixels (plotWidth, plotHeight)
  devicePixelRatio : f32,
  _pad0 : f32,
};

@group(0) @binding(0) var<uniform> u : VSUniforms;

struct VSIn {
  // axisPos.x = axis (0 = vertical, 1 = horizontal)
  // axisPos.y = position in CANVAS-LOCAL CSS pixels (x for vertical, y for horizontal)
  @location(0) axisPos : vec2<f32>,

  // widthDashCount.x = lineWidth in CSS px
  // widthDashCount.y = dashCount (float, cast to u32)
  @location(1) widthDashCount : vec2<f32>,

  // dashMeta.x = dashTotal (CSS px)
  // dashMeta.y = reserved (unused)
  @location(2) dashMeta : vec2<f32>,

  @location(3) dash0_3 : vec4<f32>,
  @location(4) dash4_7 : vec4<f32>,

  // Premultiplied or straight alpha is fine; blending is handled by pipeline state.
  @location(5) color : vec4<f32>,
};

struct VSOut {
  @builtin(position) position : vec4<f32>,

  // Distance along the line in CSS pixels (0..plotLengthCss).
  @location(0) alongCss : f32,

  // Packed dash metadata to avoid extra varyings.
  // dashInfo.x = dashCount (float, cast to u32)
  // dashInfo.y = dashTotal (CSS px)
  @location(1) @interpolate(flat) dashInfo : vec2<f32>,

  @location(2) @interpolate(flat) dash0_3 : vec4<f32>,
  @location(3) @interpolate(flat) dash4_7 : vec4<f32>,
  @location(4) @interpolate(flat) color : vec4<f32>,

  // Axis-aligned quad anti-aliasing (device pixels).
  // acrossDevice ranges [0..widthDevice] across the stroke thickness.
  @location(5) acrossDevice : f32,
  @location(6) @interpolate(flat) widthDevice : f32,
};

fn quadUv(vid : u32) -> vec2<f32> {
  // Two triangles covering [0,1]x[0,1].
  // 0: (0,0) 1:(1,0) 2:(0,1) 3:(0,1) 4:(1,0) 5:(1,1)
  switch (vid) {
    case 0u: { return vec2<f32>(0.0, 0.0); }
    case 1u: { return vec2<f32>(1.0, 0.0); }
    case 2u: { return vec2<f32>(0.0, 1.0); }
    case 3u: { return vec2<f32>(0.0, 1.0); }
    case 4u: { return vec2<f32>(1.0, 0.0); }
    default: { return vec2<f32>(1.0, 1.0); }
  }
}

@vertex
fn vsMain(in : VSIn, @builtin(vertex_index) vid : u32) -> VSOut {
  let uv = quadUv(vid);
  let dpr = max(1e-6, u.devicePixelRatio);
  // IMPORTANT: Do NOT snap reference lines to integer device pixels.
  // Snapping looks crisp at rest but causes visible "jiggle" / stepping while zooming because
  // the line position is continuously changing (data-space → screen-space), and rounding
  // quantizes that motion to adjacent pixels. We rely on analytic AA in the fragment stage
  // to keep strokes stable and reasonably crisp across DPRs.

  let axis = in.axisPos.x;
  let posCss = in.axisPos.y;
  let widthCss = max(0.0, in.widthDashCount.x);
  let widthDevice = max(1.0, widthCss * dpr);

  var xDevice : f32;
  var yDevice : f32;
  var alongCss : f32;
  var acrossDevice : f32;

  if (axis < 0.5) {
    // Vertical line at x = posCss (canvas-local CSS px), spanning plot height.
    let centerX = posCss * dpr;
    let startX = centerX - 0.5 * widthDevice;
    xDevice = startX + uv.x * widthDevice;
    yDevice = u.plotOrigin.y + uv.y * u.plotSize.y;
    alongCss = (uv.y * u.plotSize.y) / dpr;
    acrossDevice = uv.x * widthDevice;
  } else {
    // Horizontal line at y = posCss (canvas-local CSS px), spanning plot width.
    let centerY = posCss * dpr;
    let startY = centerY - 0.5 * widthDevice;
    xDevice = u.plotOrigin.x + uv.x * u.plotSize.x;
    yDevice = startY + uv.y * widthDevice;
    alongCss = (uv.x * u.plotSize.x) / dpr;
    acrossDevice = uv.y * widthDevice;
  }

  let clipX = (xDevice / u.canvasSize.x) * 2.0 - 1.0;
  let clipY = 1.0 - (yDevice / u.canvasSize.y) * 2.0;

  var out : VSOut;
  out.position = vec4<f32>(clipX, clipY, 0.0, 1.0);
  out.alongCss = alongCss;
  out.dashInfo = vec2<f32>(in.widthDashCount.y, in.dashMeta.x);
  out.dash0_3 = in.dash0_3;
  out.dash4_7 = in.dash4_7;
  out.color = in.color;
  out.acrossDevice = acrossDevice;
  out.widthDevice = widthDevice;
  return out;
}

fn dashValue(i : u32, d0 : vec4<f32>, d1 : vec4<f32>) -> f32 {
  switch (i) {
    case 0u: { return d0.x; }
    case 1u: { return d0.y; }
    case 2u: { return d0.z; }
    case 3u: { return d0.w; }
    case 4u: { return d1.x; }
    case 5u: { return d1.y; }
    case 6u: { return d1.z; }
    default: { return d1.w; }
  }
}

@fragment
fn fsMain(in : VSOut) -> @location(0) vec4<f32> {
  // Analytic edge anti-aliasing for axis-aligned quads (reduces shimmering during zoom).
  // This is a lightweight alternative to full MSAA for thin strokes.
  let edgeDist = min(in.acrossDevice, in.widthDevice - in.acrossDevice);
  // Slightly widen AA to reduce temporal shimmer on moving 1-2px strokes.
  // Keep conservative so lines remain reasonably crisp.
  let aa = max(fwidth(in.acrossDevice), 1e-3) * 1.25;
  let edgeCoverage = smoothstep(0.0, aa, edgeDist);
  var color = in.color;
  color.a = color.a * edgeCoverage;

  let dashCount = u32(round(in.dashInfo.x));
  let dashTotal = in.dashInfo.y;

  // IMPORTANT: derivative ops (fwidth) must execute in uniform control flow.
  // So compute the dash parameterization unconditionally (using a safe total) BEFORE any early-return.
  let dashTotalSafe = max(dashTotal, 1.0);
  let t = in.alongCss - floor(in.alongCss / dashTotalSafe) * dashTotalSafe;
  // Anti-alias dash edges along the line axis (CSS pixels).
  // This reduces shimmer during zoom for dashed reference lines without requiring MSAA.
  let dashAa = max(fwidth(t), 1e-3);

  // Solid line (no dash pattern).
  if (dashCount == 0u || dashTotal <= 0.0) {
    return color;
  }

  var acc = 0.0;
  var on = true;

  for (var i : u32 = 0u; i < 8u; i = i + 1u) {
    if (i >= dashCount) { break; }
    let seg = dashValue(i, in.dash0_3, in.dash4_7);
    if (seg <= 0.0) { continue; }

    if (t < acc + seg) {
      // IMPORTANT: Avoid \`discard\` for off segments.
      // Discard can cause temporal popping on moving dashed edges; prefer a smooth alpha mask.
      //
      // Fade in/out near dash boundaries for smooth edges. This produces coverage in [0..1]
      // within the current segment, going to 0 at segment boundaries.
      let inFromStart = smoothstep(0.0, dashAa, t - acc);
      let inFromEnd = smoothstep(0.0, dashAa, (acc + seg) - t);
      let segCoverage = min(inFromStart, inFromEnd);

      // On segments contribute alpha; off segments contribute 0 alpha (no discard).
      let dashMask = select(0.0, segCoverage, on);
      color.a = color.a * dashMask;
      return color;
    }

    acc = acc + seg;
    on = !on;
  }

  // Defensive fallback if the dash list is degenerate.
  // If we didn't find a segment (shouldn't happen), default to transparent (safer than solid).
  color.a = 0.0;
  return color;
}
`,Tr=8,eN="bgra8unorm",tN=e=>Number.isFinite(e.left)&&Number.isFinite(e.right)&&Number.isFinite(e.top)&&Number.isFinite(e.bottom)&&Number.isFinite(e.canvasWidth)&&Number.isFinite(e.canvasHeight),nN=e=>{if(!e||e.length===0)return{dashCount:0,dashTotal:0,values:new Array(Tr).fill(0)};const t=[];for(let o=0;o<e.length;o++){const s=e[o];typeof s=="number"&&Number.isFinite(s)&&s>0&&t.push(s)}if(t.length===0)return{dashCount:0,dashTotal:0,values:new Array(Tr).fill(0)};const n=t.length%2===1?t.concat(t):t,i=Math.min(Tr,n.length),r=new Array(Tr).fill(0);let a=0;for(let o=0;o<i;o++)r[o]=n[o],a+=n[o];return!Number.isFinite(a)||a<=0?{dashCount:0,dashTotal:0,values:new Array(Tr).fill(0)}:{dashCount:i,dashTotal:a,values:r}};function jd(e,t){let n=!1;const i=t?.targetFormat??eN,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,32,{label:"referenceLineRenderer/vsUniforms"}),c=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),f=72,u=f/4,d=Nn(e,{label:"referenceLineRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:Hd,label:"referenceLine.wgsl",buffers:[{arrayStride:f,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32x2",offset:0},{shaderLocation:1,format:"float32x2",offset:8},{shaderLocation:2,format:"float32x2",offset:16},{shaderLocation:3,format:"float32x4",offset:24},{shaderLocation:4,format:"float32x4",offset:40},{shaderLocation:5,format:"float32x4",offset:56}]}]},fragment:{code:Hd,label:"referenceLine.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let m=null,p=0,y=0;const b=()=>{if(n)throw new Error("ReferenceLineRenderer is disposed.")};return{prepare:(w,M)=>{if(b(),!Array.isArray(M))throw new Error("ReferenceLineRenderer.prepare: lines must be an array.");if(!tN(w))throw new Error("ReferenceLineRenderer.prepare: gridArea dimensions must be finite numbers.");if(w.canvasWidth<=0||w.canvasHeight<=0)throw new Error("ReferenceLineRenderer.prepare: canvas dimensions must be positive.");if(w.left<0||w.right<0||w.top<0||w.bottom<0)throw new Error("ReferenceLineRenderer.prepare: gridArea margins must be non-negative.");const h=Number.isFinite(w.devicePixelRatio)&&w.devicePixelRatio>0?w.devicePixelRatio:1,x=w.left*h,g=w.top*h,S=w.canvasWidth-w.right*h,N=w.canvasHeight-w.bottom*h,v=S-x,F=N-g;if(!(v>0)||!(F>0)){y=0;return}const P=new Float32Array(8);if(P[0]=w.canvasWidth,P[1]=w.canvasHeight,P[2]=x,P[3]=g,P[4]=v,P[5]=F,P[6]=h,P[7]=0,fn(e,l,P),M.length===0){y=0;return}if(!m||p<M.length){const R=Math.max(1,Math.ceil(M.length*1.5)),C=Math.max(4,R*f);if(m)try{m.destroy()}catch{}m=e.createBuffer({label:"referenceLineRenderer/instanceBuffer",size:C,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST}),p=R}const B=new Float32Array(M.length*u);for(let R=0;R<M.length;R++){const C=M[R],I=R*u;if(C.axis!=="vertical"&&C.axis!=="horizontal")throw new Error("ReferenceLineRenderer.prepare: line.axis must be 'vertical' or 'horizontal'.");if(!Number.isFinite(C.positionCssPx))throw new Error("ReferenceLineRenderer.prepare: line.positionCssPx must be a finite number.");if(!Number.isFinite(C.lineWidth)||C.lineWidth<0)throw new Error("ReferenceLineRenderer.prepare: line.lineWidth must be a finite non-negative number.");const O=C.rgba;if(!Array.isArray(O)||O.length!==4)throw new Error("ReferenceLineRenderer.prepare: line.rgba must be a tuple [r,g,b,a].");const T=nN(C.lineDash);B[I+0]=C.axis==="vertical"?0:1,B[I+1]=C.positionCssPx,B[I+2]=C.lineWidth,B[I+3]=T.dashCount,B[I+4]=T.dashTotal,B[I+5]=0;for(let A=0;A<Tr;A++)B[I+6+A]=T.values[A];B[I+14]=O[0],B[I+15]=O[1],B[I+16]=O[2],B[I+17]=O[3]}e.queue.writeBuffer(m,0,B.buffer,B.byteOffset,B.byteLength),y=M.length},render:(w,M=0,h)=>{if(b(),y===0||!m)return;const x=Number.isFinite(M)?Math.max(0,Math.floor(M)):0,g=Math.max(0,y-x),S=h==null?g:Number.isFinite(h)?Math.max(0,Math.min(g,Math.floor(h))):g;S!==0&&(w.setPipeline(d),w.setBindGroup(0,c),w.setVertexBuffer(0,m),w.draw(6,S,0,x))},dispose:()=>{if(!n){n=!0;try{l.destroy()}catch{}if(m)try{m.destroy()}catch{}m=null,p=0,y=0}}}}const qd=`// annotationMarker.wgsl
// Instanced annotation marker shader (circle SDF with optional stroke).
//
// Coordinate contract:
// - Instance center is CANVAS-LOCAL CSS pixels (xCssPx, yCssPx)
// - Instance size is diameter in CSS pixels (sizeCssPx)
// - Uniform provides render target size in *device* pixels and DPR for CSS→device conversion.
//
// Draw call: draw(6, instanceCount) using triangle-list quad expansion in VS.

struct VSUniforms {
  viewportPx: vec2<f32>, // render target size in device pixels (width, height)
  dpr: f32,              // device pixel ratio (CSS px -> device px)
  _pad0: f32,
};

@group(0) @binding(0) var<uniform> vsUniforms: VSUniforms;

struct VSIn {
  // Center in CANVAS-LOCAL CSS pixels.
  @location(0) centerCssPx: vec2<f32>,
  // Marker diameter in CSS pixels.
  @location(1) sizeCssPx: f32,
  // Stroke width in CSS pixels (0 disables stroke).
  @location(2) strokeWidthCssPx: f32,
  // Colors are straight-alpha RGBA in 0..1.
  @location(3) fillRgba: vec4<f32>,
  @location(4) strokeRgba: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPosition: vec4<f32>,
  // Local quad coordinates in [-1, 1]^2 (used for circle SDF).
  @location(0) local: vec2<f32>,
  // Half-size in device pixels (radius in screen space).
  @location(1) halfSizePx: f32,
  @location(2) strokeWidthPx: f32,
  @location(3) fillRgba: vec4<f32>,
  @location(4) strokeRgba: vec4<f32>,
};

@vertex
fn vsMain(in: VSIn, @builtin(vertex_index) vertexIndex: u32) -> VSOut {
  // Fixed local corners for 2 triangles (triangle-list).
  let localCorners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0)
  );

  let corner = localCorners[vertexIndex];

  let dpr = select(1.0, vsUniforms.dpr, vsUniforms.dpr > 0.0);
  let centerPx = in.centerCssPx * dpr;
  let halfSizePx = 0.5 * max(0.0, in.sizeCssPx) * dpr;
  let strokeWidthPx = max(0.0, in.strokeWidthCssPx) * dpr;

  let posPx = centerPx + corner * halfSizePx;

  // Convert device pixels to clip-space with origin at top-left:
  // x: [0..w] -> [-1..1], y: [0..h] -> [1..-1]
  let clipX = (posPx.x / vsUniforms.viewportPx.x) * 2.0 - 1.0;
  let clipY = 1.0 - (posPx.y / vsUniforms.viewportPx.y) * 2.0;

  var out: VSOut;
  out.clipPosition = vec4<f32>(clipX, clipY, 0.0, 1.0);
  out.local = corner;
  out.halfSizePx = halfSizePx;
  out.strokeWidthPx = strokeWidthPx;
  out.fillRgba = in.fillRgba;
  out.strokeRgba = in.strokeRgba;
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  if (in.halfSizePx <= 0.0) {
    discard;
  }

  // Circle SDF in normalized space: dist == 1 at the circle boundary.
  let dist = length(in.local);
  let aa = max(1e-6, fwidth(dist));

  // Coverage inside the circle.
  let outerCoverage = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, dist);
  if (outerCoverage <= 0.0) {
    discard;
  }

  // Optional stroke: compute inner radius in normalized units.
  let strokeNorm = clamp(in.strokeWidthPx / max(1e-6, in.halfSizePx), 0.0, 1.0);
  let inner = max(0.0, 1.0 - strokeNorm);
  let innerCoverage = 1.0 - smoothstep(inner - aa, inner + aa, dist);

  let fillCoverage = clamp(innerCoverage, 0.0, 1.0);
  let strokeCoverage = clamp(outerCoverage - innerCoverage, 0.0, 1.0);

  let fillA = clamp(in.fillRgba.a, 0.0, 1.0) * fillCoverage;
  let strokeA = clamp(in.strokeRgba.a, 0.0, 1.0) * strokeCoverage;
  let outA = fillA + strokeA;
  if (outA <= 0.0) {
    discard;
  }

  // Straight-alpha output: compute a weighted average RGB for correct blending.
  let rgb = (in.fillRgba.rgb * fillA + in.strokeRgba.rgb * strokeA) / outA;
  return vec4<f32>(rgb, outA);
}

`,iN="bgra8unorm",Eo=12,Fl=Eo*4,Ti=e=>Math.min(1,Math.max(0,e)),Kd=e=>{if(!Number.isFinite(e)||e<=0)return 1;const t=Math.ceil(e);return 2**Math.ceil(Math.log2(t))};function Zd(e,t){let n=!1;const i=t?.targetFormat??iN,r=t?.sampleCount??1,a=Number.isFinite(r)?Math.max(1,Math.floor(r)):1,o=t?.pipelineCache,s=e.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX,buffer:{type:"uniform"}}]}),l=cn(e,16,{label:"annotationMarkerRenderer/vsUniforms"}),c=new Float32Array(4),f=e.createBindGroup({layout:s,entries:[{binding:0,resource:{buffer:l}}]}),u=Nn(e,{label:"annotationMarkerRenderer/pipeline",bindGroupLayouts:[s],vertex:{code:qd,label:"annotationMarker.wgsl",buffers:[{arrayStride:Fl,stepMode:"instance",attributes:[{shaderLocation:0,format:"float32x2",offset:0},{shaderLocation:1,format:"float32",offset:8},{shaderLocation:2,format:"float32",offset:12},{shaderLocation:3,format:"float32x4",offset:16},{shaderLocation:4,format:"float32x4",offset:32}]}]},fragment:{code:qd,label:"annotationMarker.wgsl",formats:i,blend:{color:{operation:"add",srcFactor:"src-alpha",dstFactor:"one-minus-src-alpha"},alpha:{operation:"add",srcFactor:"one",dstFactor:"one-minus-src-alpha"}}},primitive:{topology:"triangle-list",cullMode:"none"},multisample:{count:a}},o);let d=null,m=0,p=new ArrayBuffer(0),y=new Float32Array(p);const b=()=>{if(n)throw new Error("AnnotationMarkerRenderer is disposed.")},w=h=>{if(h<=y.length)return;const x=Math.max(32,Kd(h));p=new ArrayBuffer(x*4),y=new Float32Array(p)},M=(h,x,g)=>{const S=Number.isFinite(h)&&h>0?h:1,N=Number.isFinite(x)&&x>0?x:1,v=Number.isFinite(g)&&g>0?g:1;c[0]=S,c[1]=N,c[2]=v,c[3]=0,fn(e,l,c)};return{prepare:({canvasWidth:h,canvasHeight:x,devicePixelRatio:g,instances:S})=>{if(b(),!Number.isFinite(h)||!Number.isFinite(x)||h<=0||x<=0)throw new Error("AnnotationMarkerRenderer.prepare: canvasWidth/canvasHeight must be positive finite numbers.");if(!Array.isArray(S))throw new Error("AnnotationMarkerRenderer.prepare: instances must be an array.");M(h,x,g),w(S.length*Eo);const N=y;let v=0;for(let P=0;P<S.length;P++){const B=S[P];if(!Number.isFinite(B.xCssPx)||!Number.isFinite(B.yCssPx)||!Number.isFinite(B.sizeCssPx)||B.sizeCssPx<=0)continue;const R=B.strokeWidthCssPx??0,C=B.strokeRgba??[0,0,0,0],I=Ti(B.fillRgba[0]),O=Ti(B.fillRgba[1]),T=Ti(B.fillRgba[2]),A=Ti(B.fillRgba[3]),G=Ti(C[0]),L=Ti(C[1]),_=Ti(C[2]),$=Ti(C[3]);N[v+0]=B.xCssPx,N[v+1]=B.yCssPx,N[v+2]=B.sizeCssPx,N[v+3]=Number.isFinite(R)?Math.max(0,R):0,N[v+4]=I,N[v+5]=O,N[v+6]=T,N[v+7]=A,N[v+8]=G,N[v+9]=L,N[v+10]=_,N[v+11]=$,v+=Eo}if(m=v/Eo,m===0)return;const F=Math.max(4,m*Fl);if(!d||d.size<F){const P=Math.max(Math.max(4,Kd(F)),d?d.size:0);if(d)try{d.destroy()}catch{}d=e.createBuffer({label:"annotationMarkerRenderer/instanceBuffer",size:P,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST})}e.queue.writeBuffer(d,0,p,0,m*Fl)},render:(h,x=0,g)=>{if(b(),!d||m===0)return;const S=Number.isFinite(x)?Math.max(0,Math.floor(x)):0,N=Math.max(0,m-S),v=g==null?N:Number.isFinite(g)?Math.max(0,Math.min(N,Math.floor(g))):N;v!==0&&(h.setPipeline(u),h.setBindGroup(0,f),h.setVertexBuffer(0,d),h.draw(6,v,0,S))},dispose:()=>{if(!n){if(n=!0,d)try{d.destroy()}catch{}d=null,m=0;try{l.destroy()}catch{}}}}}const rN=6,aN=500;function oN(e,t){let n=!1,i=t;const r={mousemove:new Set,click:new Set,mouseleave:new Set};let a=null,o=null;const s=b=>{const w=Ea(e,b.clientX,b.clientY);if(!w)return null;const M=w.x,h=w.y,x=i.left,g=i.top,S=w.layoutWidth-i.left-i.right,N=w.layoutHeight-i.top-i.bottom,v=M-x,F=h-g,P=v>=0&&v<=S&&F>=0&&F<=N;return{x:M,y:h,gridX:v,gridY:F,plotWidthCss:S,plotHeightCss:N,isInGrid:P,originalEvent:b}},l=(b,w)=>{const M=s(w);if(M)for(const h of r[b])h(M)},c=b=>{a&&b.isPrimary&&b.pointerId===a.pointerId&&(a=null)},f=b=>{n||l("mousemove",b)},u=b=>{n||(c(b),l("mouseleave",b))},d=b=>{n||(c(b),l("mouseleave",b))},m=b=>{if(!n){if(o===b.pointerId){o=null;return}c(b),l("mouseleave",b)}},p=b=>{if(n||!b.isPrimary||b.pointerType==="mouse"&&b.button!==0)return;const w=e.getBoundingClientRect();if(!(w.width===0||w.height===0)){a={pointerId:b.pointerId,startClientX:b.clientX,startClientY:b.clientY,startTimeMs:b.timeStamp};try{e.setPointerCapture(b.pointerId)}catch{}}},y=b=>{if(n||!b.isPrimary||!a||b.pointerId!==a.pointerId)return;const w=b.timeStamp-a.startTimeMs,M=b.clientX-a.startClientX,h=b.clientY-a.startClientY,x=M*M+h*h;a=null;try{e.hasPointerCapture(b.pointerId)&&(o=b.pointerId,e.releasePointerCapture(b.pointerId))}catch{}const g=rN;w<=aN&&x<=g*g&&l("click",b)};return e.addEventListener("pointermove",f,{passive:!0}),e.addEventListener("pointerleave",u,{passive:!0}),e.addEventListener("pointercancel",d,{passive:!0}),e.addEventListener("lostpointercapture",m,{passive:!0}),e.addEventListener("pointerdown",p,{passive:!0}),e.addEventListener("pointerup",y,{passive:!0}),{canvas:e,on:(b,w)=>{n||r[b].add(w)},off:(b,w)=>{r[b].delete(w)},updateGridArea:b=>{i=b},dispose:()=>{n||(n=!0,a=null,o=null,e.removeEventListener("pointermove",f),e.removeEventListener("pointerleave",u),e.removeEventListener("pointercancel",d),e.removeEventListener("lostpointercapture",m),e.removeEventListener("pointerdown",p),e.removeEventListener("pointerup",y),r.mousemove.clear(),r.click.clear(),r.mouseleave.clear())}}}const mo=(e,t,n)=>Math.min(n,Math.max(t,e)),sN=(e,t)=>{const n=e.deltaY;if(!Number.isFinite(n)||n===0)return 0;switch(e.deltaMode){case WheelEvent.DOM_DELTA_PIXEL:return n;case WheelEvent.DOM_DELTA_LINE:return n*16;case WheelEvent.DOM_DELTA_PAGE:return n*(Number.isFinite(t)&&t>0?t:800);default:return n}},lN=(e,t)=>{const n=e.deltaX;if(!Number.isFinite(n)||n===0)return 0;switch(e.deltaMode){case WheelEvent.DOM_DELTA_PIXEL:return n;case WheelEvent.DOM_DELTA_LINE:return n*16;case WheelEvent.DOM_DELTA_PAGE:return n*(Number.isFinite(t)&&t>0?t:800);default:return n}},uN=e=>{const t=Math.abs(e);if(!Number.isFinite(t)||t===0)return 1;const n=Math.min(t,200);return Math.exp(n*.002)},cN=e=>e.pointerType==="mouse"&&(e.buttons&4)!==0,dN=e=>e.pointerType==="mouse"&&e.shiftKey&&(e.buttons&1)!==0;function fN(e,t){let n=!1,i=!1,r=null,a=!1,o=0;const s=typeof navigator<"u"&&navigator.maxTouchPoints>0,l=new Map;let c=0,f="";const u=()=>{c=0},d=()=>{a=!1,o=0},m=v=>{if(r=v,!i)return;const F=v.originalEvent;if(!(v.isInGrid&&(dN(F)||cN(F)))){d();return}const P=v.plotWidthCss;if(!(P>0)||!Number.isFinite(P)){d();return}if(!a){a=!0,o=v.gridX;return}const B=v.gridX-o;if(o=v.gridX,!Number.isFinite(B)||B===0)return;const{start:R,end:C}=t.getRange(),I=C-R;if(!Number.isFinite(I)||I===0)return;const O=-(B/P)*I;!Number.isFinite(O)||O===0||t.pan(O)},p=v=>{r=null,d()},y=v=>{if(!i||n)return;const F=r;if(!F||!F.isInGrid)return;const P=F.plotWidthCss,B=F.plotHeightCss;if(!(P>0)||!(B>0))return;const R=sN(v,B),C=lN(v,P);if(Math.abs(C)>Math.abs(R)&&C!==0){const{start:_,end:$}=t.getRange(),U=$-_;if(!Number.isFinite(U)||U===0)return;const E=C/P*U;if(!Number.isFinite(E)||E===0)return;v.preventDefault(),t.pan(E);return}if(R===0)return;const I=uN(R);if(!(I>1))return;const{start:O,end:T}=t.getRange(),A=T-O;if(!Number.isFinite(A)||A===0)return;const G=mo(F.gridX/P,0,1),L=mo(O+G*A,0,100);v.preventDefault(),R<0?t.zoomIn(L,I):t.zoomOut(L,I)},b=(v,F)=>{const P=Ea(F,v.clientX,v.clientY);return P?P.x>=0&&P.x<=P.layoutWidth&&P.y>=0&&P.y<=P.layoutHeight:!1},w=(v,F)=>{const P=Ea(F,v.clientX,v.clientY);return P?{x:P.x,y:P.y}:null},M=v=>{if(!i||n||v.pointerType!=="touch"||(v.preventDefault(),!(r?r.isInGrid:b(v,e.canvas)))||l.size>=2)return;const F=w(v,e.canvas);F&&(l.set(v.pointerId,F),e.canvas.setPointerCapture(v.pointerId),u())},h=v=>{if(!i||n||v.pointerType!=="touch"||!l.has(v.pointerId))return;const F=l.size;if(F===1){const P=l.get(v.pointerId);if(!P)return;const B=w(v,e.canvas);if(!B)return;const R=B.x-P.x;if(l.set(v.pointerId,B),!Number.isFinite(R)||R===0)return;const C=r?.plotWidthCss??0;if(!(C>0))return;const{start:I,end:O}=t.getRange(),T=O-I;if(!Number.isFinite(T)||T===0)return;const A=-(R/C)*T;if(!Number.isFinite(A)||A===0)return;t.pan(A)}else if(F===2){const P=w(v,e.canvas);if(!P)return;l.set(v.pointerId,P);const B=l.values(),R=B.next().value,C=B.next().value,I=Math.hypot(R.x-C.x,R.y-C.y),O=(R.x+C.x)/2;if(!Number.isFinite(I)||I===0)return;if(c>0&&Number.isFinite(c)){const T=c/I,A=r?.plotWidthCss??0;if(!(A>0)){c=I;return}const G=r?r.x-r.gridX:0,L=O-G,_=mo(L/A,0,1),{start:$,end:U}=t.getRange(),E=U-$;if(!Number.isFinite(E)||E===0){c=I;return}const k=mo($+_*E,0,100);T>1?t.zoomOut(k,T):T>0&&T<1&&t.zoomIn(k,1/T)}c=I}},x=v=>{!i||n||v.pointerType==="touch"&&(l.delete(v.pointerId),u())},g=v=>{!i||n||v.pointerType==="touch"&&(l.delete(v.pointerId),u())},S=()=>{if(!(n||i)&&(i=!0,e.on("mousemove",m),e.on("mouseleave",p),e.canvas.addEventListener("wheel",y,{passive:!1}),s)){const v=e.canvas;f=v.style.touchAction,v.style.touchAction="none",v.addEventListener("pointerdown",M,{passive:!1}),v.addEventListener("pointermove",h,{passive:!1}),v.addEventListener("pointerup",x),v.addEventListener("pointercancel",g)}},N=()=>{if(!(n||!i)){if(i=!1,e.off("mousemove",m),e.off("mouseleave",p),e.canvas.removeEventListener("wheel",y),s){const v=e.canvas;v.style.touchAction=f,v.removeEventListener("pointerdown",M),v.removeEventListener("pointermove",h),v.removeEventListener("pointerup",x),v.removeEventListener("pointercancel",g)}l.clear(),u(),r=null,d()}};return{enable:S,disable:N,dispose:()=>{n||(N(),n=!0)}}}const mN=.5,pN=100,li=(e,t,n)=>Math.min(n,Math.max(t,e)),Cl=e=>li(e,0,1),Qd=e=>Object.is(e,-0)?0:e,hN=e=>({start:e.start,end:e.end});function yN(e,t,n){let i=0,r=100,a=null;const o=new Set;let s=(()=>{const p=Number.isFinite(n?.minSpan)?n.minSpan:mN;return li(Number.isFinite(p)?p:0,0,100)})(),l=(()=>{const p=Number.isFinite(n?.maxSpan)?n.maxSpan:pN;return li(Number.isFinite(p)?p:100,0,100)})(),c=Math.min(s,l),f=Math.max(s,l);const u=()=>{const p={start:i,end:r};if(a!==null&&a.start===p.start&&a.end===p.end)return;a=hN(p);const y=Array.from(o);for(const b of y)b({start:i,end:r})},d=(p,y,b)=>{if(b){if(typeof b=="string")switch(b){case"start":return{center:p,ratio:0};case"end":return{center:y,ratio:1};case"center":return{center:(p+y)*.5,ratio:.5}}if(b&&Number.isFinite(b.center)&&Number.isFinite(b.ratio))return{center:b.center,ratio:b.ratio}}},m=(p,y,b)=>{if(!Number.isFinite(p)||!Number.isFinite(y))return;let w=p,M=y;if(w>M){const g=w;w=M,M=g}let h=M-w;if(!Number.isFinite(h)||h<0)return;const x=li(h,c,f);if(x!==h){const g=b!=null&&b.anchor&&Number.isFinite(b.anchor.center)?li(b.anchor.center,0,100):(w+M)*.5,S=b!=null&&b.anchor&&Number.isFinite(b.anchor.ratio)?Cl(b.anchor.ratio):.5;w=g-S*x,M=w+x,h=x}if(h>100&&(w=0,M=100,h=100),w<0){const g=-w;w+=g,M+=g}if(M>100){const g=M-100;w-=g,M-=g}w=li(w,0,100),M=li(M,0,100),w=Qd(w),M=Qd(M),!(w===i&&M===r)&&(i=w,r=M,b?.emit!==!1&&u())};return m(e,t,{emit:!1}),{getRange:()=>({start:i,end:r}),setRange:(p,y)=>{m(p,y)},setRangeAnchored:(p,y,b)=>{m(p,y,{anchor:d(p,y,b)})},setSpanConstraints:(p,y)=>{const b=typeof p=="number"&&Number.isFinite(p)?li(p,0,100):s,w=typeof y=="number"&&Number.isFinite(y)?li(y,0,100):l;if(b===s&&w===l)return;s=b,l=w,c=Math.min(s,l),f=Math.max(s,l);const M=i,h=r,x=1e-6,g=h>=100-x?"end":M<=0+x?"start":"center";m(M,h,{anchor:d(M,h,g)})},zoomIn:(p,y)=>{if(!Number.isFinite(p)||!Number.isFinite(y)||y<=1)return;const b=li(p,0,100),w=r-i,M=w===0?.5:Cl((b-i)/w),h=w/y,x=b-M*h,g=x+h;m(x,g,{anchor:{center:b,ratio:M}})},zoomOut:(p,y)=>{if(!Number.isFinite(p)||!Number.isFinite(y)||y<=1)return;const b=li(p,0,100),w=r-i,M=w===0?.5:Cl((b-i)/w),h=w*y,x=b-M*h,g=x+h;m(x,g,{anchor:{center:b,ratio:M}})},pan:p=>{Number.isFinite(p)&&m(i+p,r+p)},onChange:p=>(o.add(p),()=>{o.delete(p)})}}const Al=new WeakMap,Jd=e=>{const t=typeof e=="object"&&e!==null?e:null;if(t&&Al.has(t))return Al.get(t);let n=!1;const i=He(e);for(let r=0;r<i;r++){const a=Pe(e,r);if(Number.isNaN(a)){n=!0;break}}return t&&Al.set(t,n),n},gN=(e,t)=>{const n=[];for(let l=0;l<e.length;l++){const c=e[l];c?.type==="bar"&&n.push({globalSeriesIndex:l,s:c})}if(n.length===0)return null;const i=Om(n.map(l=>l.s),t),r=i.barWidthPx,a=i.gapPx,o=i.clusterWidthPx;if(!Number.isFinite(r)||!(r>0))return null;const s=new Map;for(let l=0;l<n.length;l++){const c=n[l].globalSeriesIndex,f=i.clusterSlots.clusterIndexBySeries[l]??0;s.set(c,f)}return{barWidth:r,gap:a,clusterWidth:o,clusterIndexByGlobalSeriesIndex:s}},ef=(e,t)=>{let n=0,i=He(e);for(;n<i;){const r=n+i>>>1;Pe(e,r)<t?n=r+1:i=r}return n};function tf(e,t,n,i){if(!Number.isFinite(t))return[];const r=Number.POSITIVE_INFINITY,a=r*r,o=n.invert(t);if(!Number.isFinite(o))return[];const s=[],l=gN(e,n);for(let c=0;c<e.length;c++){const f=e[c];if(f.type==="pie"||f.type==="candlestick"||f.type==="ohlc"||f.type==="heatmap"||f.visible===!1)continue;if(f.type==="impulse"){const w=f.data,M=He(w);if(M===0)continue;let h=-1,x=Number.POSITIVE_INFINITY;for(let g=0;g<M;g++){const S=Pe(w,g);if(!Number.isFinite(S))continue;const N=n.scale(S);if(!Number.isFinite(N))continue;const v=Math.abs(N-t);if(v<x||v===x&&(h<0||g<h)){if(v>r)continue;x=v,h=g}}h>=0&&s.push({seriesIndex:c,dataIndex:h,point:[Pe(w,h),yt(w,h)]});continue}if(f.type==="errorBar"){const w=f.data,M=_n(w);if(M===0)continue;let h=-1,x=Number.POSITIVE_INFINITY;for(let g=0;g<M;g++){const S=zn(w,g);if(!S||!Number.isFinite(S.x))continue;const N=n.scale(S.x);if(!Number.isFinite(N))continue;const v=Math.abs(N-t);if(v<x||v===x&&(h<0||g<h)){if(v>r)continue;x=v,h=g}}if(h>=0){const g=zn(w,h);s.push({seriesIndex:c,dataIndex:h,point:[g.x,g.y]})}continue}if(f.type==="band"){const w=f.data,M=xn(w);if(M===0)continue;let h=-1,x=Number.POSITIVE_INFINITY;for(let g=0;g<M;g++){const S=un(w,g);if(!S||!Number.isFinite(S.x))continue;const N=n.scale(S.x);if(!Number.isFinite(N))continue;const v=Math.abs(N-t);if(v<x||v===x&&(h<0||g<h)){if(v>r)continue;x=v,h=g}}if(h>=0){const g=un(w,h);s.push({seriesIndex:c,dataIndex:h,point:[g.x,g.y]})}continue}const u=f.data,d=He(u);if(d===0)continue;if(f.type==="bar"&&l){const w=l.clusterIndexByGlobalSeriesIndex.get(c);if(w!==void 0){const{barWidth:M,gap:h,clusterWidth:x}=l,g=-x/2+w*(M+h),S=0;if(Number.isFinite(M)&&M>0&&Number.isFinite(g)){let N=-1;const v=F=>{if(!Number.isFinite(F))return!1;const P=F+g,B=P+M;return t>=P-S&&t<B+S};if(Jd(u))for(let F=0;F<d;F++){const P=Pe(u,F);if(!Number.isFinite(P))continue;const B=n.scale(P);v(B)&&(N=N<0?F:Math.min(N,F))}else{const F=n.invert(t-g);if(Number.isFinite(F)){const P=ef(u,F),B=R=>{if(R<0||R>=d)return null;const C=Pe(u,R);if(!Number.isFinite(C))return null;const I=n.scale(C);return Number.isFinite(I)?I:null};for(let R=P-1;R>=0;R--){const C=B(R);if(C===null)continue;const I=C+g,O=I+M;if(O+S<=t)break;t>=I-S&&t<O+S&&(N=N<0?R:Math.min(N,R))}for(let R=P;R<d;R++){const C=B(R);if(C===null)continue;const I=C+g;if(I-S>t)break;const O=I+M;t<O+S&&(N=N<0?R:Math.min(N,R))}}}if(N>=0){const F=Pe(u,N),P=yt(u,N),B=Cn(u,N),R=B!==void 0?[F,P,B]:[F,P];s.push({seriesIndex:c,dataIndex:N,point:R});continue}}}}let m=-1,p=null,y=a;const b=(w,M)=>{if(!Number.isFinite(M)||!(M<y||M===y&&(m<0||w<m)))return;y=M,m=w;const h=Pe(u,w),x=yt(u,w),g=Cn(u,w);p=g!==void 0?[h,x,g]:[h,x]};if(Jd(u))for(let w=0;w<d;w++){const M=Pe(u,w);if(!Number.isFinite(M))continue;const h=n.scale(M);if(!Number.isFinite(h))continue;const x=h-t;b(w,x*x)}else{const w=ef(u,o);let M=w-1,h=w;const x=g=>{const S=Pe(u,g);if(!Number.isFinite(S))return null;const N=n.scale(S);if(!Number.isFinite(N))return null;const v=N-t;return v*v};for(;M>=0||h<d;){for(;M>=0&&x(M)===null;)M--;for(;h<d&&x(h)===null;)h++;if(M<0&&h>=d)break;const g=M>=0?x(M)??Number.POSITIVE_INFINITY:Number.POSITIVE_INFINITY,S=h<d?x(h)??Number.POSITIVE_INFINITY:Number.POSITIVE_INFINITY;if(g>y&&S>y)break;g<=S?(M>=0&&g<=y&&b(M,g),M--,h<d&&S<=y&&S===g&&(b(h,S),h++)):(h<d&&S<=y&&b(h,S),h++)}}p!==null&&s.push({seriesIndex:c,dataIndex:m,point:p})}return s}const Au=16,xN=.75,Iu={throttleMs:Au,moveEpsPx:xN};function bN(){return{lastMs:Number.NEGATIVE_INFINITY,lastGridX:Number.NaN,lastGridY:Number.NaN,cachedMatch:void 0}}function vN(e,t,n,i,r=Iu){if(e.cachedMatch===void 0||!Number.isFinite(e.lastGridX)||!Number.isFinite(e.lastGridY))return!0;const a=r.throttleMs;return!(t-e.lastMs<a)}function wN(e,t,n,i,r){e.lastMs=t,e.lastGridX=n,e.lastGridY=i,e.cachedMatch=r}function nf(e){e.cachedMatch=void 0,e.lastGridX=Number.NaN,e.lastGridY=Number.NaN}function NN(e){const t=e.options??Iu;if(vN(e.state,e.nowMs,e.gridX,e.gridY,t)){const r=e.findNearest();return wN(e.state,e.nowMs,e.gridX,e.gridY,r),{match:r,recomputed:!0,scheduleFollowupMs:null}}const n=e.state.cachedMatch??null,i=e.nowMs-e.state.lastMs;return{match:n,recomputed:!1,scheduleFollowupMs:Math.max(0,t.throttleMs-i)}}function MN(e,t,n=Au){const i=t-e;return Number.isFinite(e)&&i<n?{allowed:!1,nextLastSyncMs:e,scheduleFollowupMs:Math.max(0,n-i)}:{allowed:!0,nextLastSyncMs:t,scheduleFollowupMs:null}}const SN=e=>Math.min(1,Math.max(0,e)),FN=e=>{const t=e.trim().match(/^(\d+(?:\.\d+)?)%$/);if(!t)return null;const n=Number(t[1])/100;return Number.isFinite(n)?n:null},za=e=>Array.isArray(e),mr=e=>za(e)?e[0]:e.timestamp,CN=e=>za(e)?e[1]:e.open,AN=e=>za(e)?e[2]:e.close,IN=e=>za(e)?e[3]:e.low,PN=e=>za(e)?e[4]:e.high,rf=new WeakMap,BN=e=>{const t=rf.get(e);if(t!==void 0)return t;const n=[];for(let a=0;a<e.length;a++){const o=mr(e[a]);Number.isFinite(o)&&n.push(o)}if(n.length<2)return 1;n.sort((a,o)=>a-o);let i=Number.POSITIVE_INFINITY;for(let a=1;a<n.length;a++){const o=n[a]-n[a-1];o>0&&o<i&&(i=o)}const r=Number.isFinite(i)&&i>0?i:1;return rf.set(e,r),r};function su(e,t,n,i){if(t.length===0)return 0;const r=BN(t);let a=0;if(Number.isFinite(r)&&r>0){let u=null;for(let d=0;d<t.length;d++){const m=mr(t[d]);if(Number.isFinite(m)){u=m;break}}if(u!=null){const d=n.scale(u),m=n.scale(u+r),p=Math.abs(m-d);Number.isFinite(p)&&p>0&&(a=p)}}(!(a>0)||!Number.isFinite(a))&&(a=(Number.isFinite(i??Number.NaN)?i:0)/Math.max(1,t.length));let o=0;const s=e.barWidth;if(typeof s=="number")o=Number.isFinite(s)?Math.max(0,s):0;else if(typeof s=="string"){const u=FN(s);o=u==null?0:a*SN(u)}const l=Number.isFinite(e.barMinWidth)?Math.max(0,e.barMinWidth):0,c=Number.isFinite(e.barMaxWidth)?Math.max(0,e.barMaxWidth):Number.POSITIVE_INFINITY,f=Math.max(l,c);return o=Math.min(Math.max(o,l),f),Number.isFinite(o)?o:0}const Il=new WeakMap,kN=e=>{const t=Il.get(e);if(t!==void 0)return t;let n=Number.NEGATIVE_INFINITY;for(let i=0;i<e.length;i++){const r=mr(e[i]);if(!Number.isFinite(r)||r<n)return Il.set(e,!1),!1;n=r}return Il.set(e,!0),!0},RN=(e,t)=>{let n=0,i=e.length;for(;n<i;){const r=n+i>>>1;mr(e[r])<t?n=r+1:i=r}return n};function lu(e,t,n,i,r,a,o){if(!Number.isFinite(t)||!Number.isFinite(n)||!Number.isFinite(a)||!(a>0))return null;const s=i.invert(t);if(!Number.isFinite(s))return null;const l=a/2,c=o?.yHitMode==="lowHigh"?"lowHigh":"openClose";let f=null,u=Number.POSITIVE_INFINITY;const d=(p,y,b,w)=>{if(Number.isFinite(w)){if(w<u){u=w,f={seriesIndex:p,dataIndex:y,point:b};return}w===u&&f&&(y<f.dataIndex?f={seriesIndex:p,dataIndex:y,point:b}:y===f.dataIndex&&p<f.seriesIndex&&(f={seriesIndex:p,dataIndex:y,point:b}))}},m=p=>{if(c==="lowHigh"){const g=IN(p),S=PN(p);if(!Number.isFinite(g)||!Number.isFinite(S))return!1;const N=r.scale(g),v=r.scale(S);if(!Number.isFinite(N)||!Number.isFinite(v))return!1;const F=Math.min(N,v),P=Math.max(N,v);return n>=F&&n<=P}const y=CN(p),b=AN(p);if(!Number.isFinite(y)||!Number.isFinite(b))return!1;const w=r.scale(y),M=r.scale(b);if(!Number.isFinite(w)||!Number.isFinite(M))return!1;const h=Math.min(w,M),x=Math.max(w,M);return n>=h&&n<=x};for(let p=0;p<e.length;p++){const y=e[p].data,b=y.length;if(b===0)continue;if(!kN(y)){for(let M=0;M<b;M++){const h=y[M],x=mr(h);if(!Number.isFinite(x))continue;const g=i.scale(x);if(!Number.isFinite(g))continue;const S=Math.abs(t-g);S>l||m(h)&&d(p,M,h,S)}continue}const w=RN(y,s);for(let M=w-1;M>=0;M--){const h=y[M],x=mr(h),g=i.scale(x);if(!Number.isFinite(g))continue;if(g<t-l)break;const S=Math.abs(t-g);S>l||m(h)&&d(p,M,h,S)}for(let M=w;M<b;M++){const h=y[M],x=mr(h),g=i.scale(x);if(!Number.isFinite(g))continue;if(g>t+l)break;const S=Math.abs(t-g);S>l||m(h)&&d(p,M,h,S)}}return f}const Wi=Math.PI*2,po=e=>{if(!Number.isFinite(e))return 0;const t=e%Wi;return t<0?t+Wi:t};function uu(e,t,n,i,r){if(!Number.isFinite(e)||!Number.isFinite(t)||!Number.isFinite(i.x)||!Number.isFinite(i.y))return null;const a=Number.isFinite(r.inner)?Math.max(0,r.inner):0,o=Number.isFinite(r.outer)?Math.max(0,r.outer):0;if(!(o>0))return null;const s=e-i.x,l=i.y-t,c=Math.hypot(s,l);if(!Number.isFinite(c)||c<=a||c>o)return null;const f=po(Math.atan2(l,s)),u=n.series,d=u.data;let m=0,p=0;for(let h=0;h<d.length;h++){const x=d[h],g=x?.value;typeof g=="number"&&Number.isFinite(g)&&g>0&&x.visible!==!1&&(m+=g,p++)}if(!(m>0)||p===0)return null;const y=typeof u.startAngle=="number"&&Number.isFinite(u.startAngle)?u.startAngle:90;let b=po(y*Math.PI/180),w=0,M=0;for(let h=0;h<d.length;h++){const x=d[h],g=x?.value;if(typeof g!="number"||!Number.isFinite(g)||g<=0||x?.visible===!1)continue;M++;const S=M===p;let N=g/m*Wi;if(S?N=Math.max(0,Wi-w):N=Math.max(0,Math.min(Wi,N)),w+=N,!(N>0))continue;const v=b,F=p===1?b+Wi:po(b+N);b=po(b+N);let P=F-v;P<0&&(P+=Wi);let B=f-v;if(B<0&&(B+=Wi),B<=P)return{seriesIndex:n.seriesIndex,dataIndex:h,slice:x}}return null}function EN(e,t,n,i){if(e.visible===!1||e.drawable===!1||!Number.isFinite(n)||!Number.isFinite(i))return null;const r=Sh(e.data,n,i,e.cellAnchor);if(!r||e.nullHandling==="transparent"&&!Number.isFinite(r.z))return null;const a=Ch(r.z,e.zMin,e.zMax,e.zScale),o=Nh(e.colormap,Number.isFinite(a)?a:e.nullHandling==="highest"?1:0),s=`rgba(${Math.round(o[0]*255)},${Math.round(o[1]*255)},${Math.round(o[2]*255)},${o[3]})`;return{seriesName:e.name??"",seriesIndex:t,dataIndex:r.dataIndex,value:[r.x,r.y],color:s,z:r.z}}const TN=5;function la(e,t,n){if(!(n>0)||!(e>0))return 0;const{min:i,max:r}=t.getDomain(),a=Math.abs(r-i);return a>0?a/n*e:0}function ua(e,t,n){if(!(n>0)||!(e>0))return 0;const{min:i,max:r}=t.getDomain(),a=Math.abs(r-i);return a>0?a/n*e:0}function af(e,t){return typeof e.invert=="function"?e.invert(t):t}function Qm(e,t,n,i,r,a,o){const s=TN,l=af(i,t),c=af(r,n);if(!Number.isFinite(l)||!Number.isFinite(c))return null;for(let f=e.length-1;f>=0;f--){const u=e[f],d=u.series;if(d.visible===!1)continue;const m=d.data,p=_n(m);if(p===0)continue;const y=d.direction==="horizontal",b=jl(m,d.direction),w=typeof d.itemStyle.borderWidth=="number"&&Number.isFinite(d.itemStyle.borderWidth)?Math.max(1,d.itemStyle.borderWidth):1.5,M=y?ua(w,r,a.height):la(w,i,a.width),h=_v(M),x=(y?la(w,i,a.width):ua(w,r,a.height))*.5;let g;typeof d.capWidth=="number"&&Number.isFinite(d.capWidth)&&(g=y?ua(d.capWidth,r,a.height):la(d.capWidth,i,a.width));const S=Xm({capWidth:d.capWidth,categoryStep:b,capWidthAsDomain:g})*.5,N=la(s,i,a.width),v=ua(s,r,a.height),F=y?v:N,P=y?N:v;let B=null,R=Number.POSITIVE_INFINITY;for(let C=0;C<p;C++){const I=zn(m,C);if(!um(I,d.errorMode))continue;const O=$v({x:I.x,y:I.y,high:I.high,low:I.low,stemHalf:Math.max(h,F*.25),capHalf:S,capHalfThick:Math.max(x,P*.25),errorMode:d.errorMode,drawWhiskers:d.drawWhiskers,drawConnector:d.drawConnector,direction:d.direction}),T=[];O.stem&&T.push(bl(O.stem,N,v)),O.highCap&&T.push(bl(O.highCap,N,v)),O.lowCap&&T.push(bl(O.lowCap,N,v));let A=!1;for(let $=0;$<T.length;$++)if(Xv(l,c,T[$])){A=!0;break}if(!A&&d.showCenter){const $=la(d.symbolSize*.5+s,i,a.width),U=ua(d.symbolSize*.5+s,r,a.height);Math.abs(l-I.x)<=$&&Math.abs(c-I.y)<=U&&(A=!0)}if(!A)continue;const G=l-I.x,L=c-I.y,_=G*G+L*L;_<R&&(R=_,B={seriesIndex:u.seriesIndex,dataIndex:C,point:I,series:d})}if(B)return B}return null}const DN=5;function Pl(e,t,n){if(!(n>0)||!(e>0))return 0;const{min:i,max:r}=t.getDomain(),a=Math.abs(r-i);return a>0?a/n*e:0}function of(e,t,n){if(!(n>0)||!(e>0))return 0;const{min:i,max:r}=t.getDomain(),a=Math.abs(r-i);return a>0?a/n*e:0}function sf(e,t){return typeof e.invert=="function"?e.invert(t):t}function Jm(e,t,n,i,r,a,o){const s=DN,l=sf(i,t),c=sf(r,n);if(!Number.isFinite(l)||!Number.isFinite(c))return null;for(let f=e.length-1;f>=0;f--){const u=e[f],d=u.series;if(d.visible===!1)continue;const m=d.data,p=He(m);if(p===0)continue;const y=typeof d.lineStyle.width=="number"&&Number.isFinite(d.lineStyle.width)?Math.max(1,d.lineStyle.width):2,b=Pl(y,i,a.width)*.5,w=Pl(s,i,a.width),M=of(s,r,a.height),h=typeof d.symbolSize=="number"&&Number.isFinite(d.symbolSize)&&d.symbolSize>0?d.symbolSize:6,x=Math.max(Pl(h,i,a.width),of(h,r,a.height))*.5,g=Number.isFinite(d.baseline)?d.baseline:0,S=d.showMarker!==!1;for(let N=p-1;N>=0;N--){const v=Pe(m,N),F=yt(m,N),P=f0(v,F,g);if(!P)continue;let B=!1;const R=m0(P,b);if(R){const C=uc(R,w,M);lc(l,c,C)&&(B=!0)}if(!B&&S){const C=uc(p0(P.x,P.y,x),w,M);lc(l,c,C)&&(B=!0)}if(B)return{seriesIndex:u.seriesIndex,dataIndex:N,x:P.x,y:P.y,baseline:P.baseline,series:d}}}return null}function lf(e,t){const n=getComputedStyle(e),i=n.position,r=n.overflow,a=t?.clip??!1,o=t?.devicePixelRatio!=null&&Number.isFinite(t.devicePixelRatio)&&t.devicePixelRatio>0?t.devicePixelRatio:null,s=i==="static",l=!a&&(r==="hidden"||r==="scroll"||r==="auto"),c=s?e.style.position:null,f=l?e.style.overflow:null;s&&(e.style.position="relative"),l&&(e.style.overflow="visible");const u=document.createElement("canvas");u.style.position="absolute",u.style.inset="0",u.style.width="100%",u.style.height="100%",u.style.pointerEvents="none",u.style.zIndex="10",a&&(u.style.overflow="hidden"),e.appendChild(u);const d=u.getContext("2d");let m=!1,p=o??(typeof window<"u"&&window.devicePixelRatio||1);const y=[],b=typeof document<"u"?document.createElement("span"):{},w=typeof window<"u"&&getComputedStyle(e).fontFamily||"system-ui, sans-serif",M=()=>{if(!d)return;const S=e.clientWidth||0,N=e.clientHeight||0;p=o??(typeof window<"u"&&window.devicePixelRatio||1);const v=Math.max(1,Math.round(S*p)),F=Math.max(1,Math.round(N*p));(u.width!==v||u.height!==F)&&(u.width=v,u.height=F),d.setTransform(p,0,0,p,0,0)},h=()=>{if(m||!d)return;M();const S=u.width/p,N=u.height/p;d.clearRect(0,0,S,N);for(let v=0;v<y.length;v++){const F=y[v];d.save();const P=F.fontWeight!==void 0&&F.fontWeight!==""?`${F.fontWeight} `:"";d.font=`${P}${F.fontSize}px ${F.fontFamily}`,d.fillStyle=F.color,d.textBaseline="middle",F.anchor==="middle"?d.textAlign="center":F.anchor==="end"?d.textAlign="right":d.textAlign="left",F.rotation!==0?(d.translate(F.x,F.y),d.rotate(F.rotation*Math.PI/180),d.fillText(F.text,0,0)):d.fillText(F.text,F.x,F.y),d.restore()}};let x=!1;const g=()=>{x||(x=!0,queueMicrotask(()=>{x=!1,m||h()}))};return{clear:()=>{m||(y.length=0,g())},addLabel:(S,N,v,F)=>(m||(y.push({text:S,x:N,y:v,fontSize:F?.fontSize??12,color:F?.color??"#000",fontFamily:F?.fontFamily??w,fontWeight:F?.fontWeight,anchor:F?.anchor??"start",rotation:F?.rotation??0}),g()),b),dispose:()=>{if(!m){m=!0,y.length=0;try{u.remove()}finally{c!==null&&(e.style.position=c),f!==null&&(e.style.overflow=f)}}}}}const uf=(e,t)=>{var n;return((n=e.name)==null?void 0:n.trim())||`Series ${t+1}`},zN=(e,t,n)=>{var i,r,a,o,s;const l=(i=e.color)==null?void 0:i.trim();if(l)return l;if(e.type==="candlestick"||e.type==="ohlc"){const f=(a=(r=e.itemStyle)==null?void 0:r.upColor)==null?void 0:a.trim();if(f)return f}if(e.type==="errorBar"){const f=(s=(o=e.itemStyle)==null?void 0:o.color)==null?void 0:s.trim();if(f)return f}const c=n.colorPalette;return c.length>0?c[t%c.length]??"#000000":"#000000"},cf=(e,t)=>e?.trim()||`Slice ${t+1}`,UN=(e,t,n,i)=>{const r=e?.trim();if(r)return r;const a=i.colorPalette,o=a.length;return o>0?a[(t+n)%o]??"#000000":"#000000"};function GN(e,t="right",n){const i=getComputedStyle(e).position==="static",r=i?e.style.position:null;i&&(e.style.position="relative");const a=document.createElement("div");a.style.position="absolute",a.style.pointerEvents="auto",a.style.userSelect="none",a.style.boxSizing="border-box",a.style.zIndex="15",a.style.padding="8px",a.style.borderRadius="8px",a.style.borderStyle="solid",a.style.borderWidth="1px",a.style.maxHeight="calc(100% - 16px)",a.style.overflow="auto";const o=document.createElement("div");o.style.display="flex",o.style.gap="8px",a.appendChild(o),n&&(o.addEventListener("click",u=>{const d=u.target.closest("[data-series-index]");if(d){const m=parseInt(d.dataset.seriesIndex,10);if(!isNaN(m)){const p=d.dataset.sliceIndex;if(p!==void 0){const y=parseInt(p,10);if(!isNaN(y)){n(m,y);return}}n(m)}}}),o.addEventListener("keydown",u=>{if(u.key==="Enter"||u.key===" "){const d=u.target.closest("[data-series-index]");if(d){u.preventDefault();const m=parseInt(d.dataset.seriesIndex,10);if(!isNaN(m)){const p=d.dataset.sliceIndex;if(p!==void 0){const y=parseInt(p,10);if(!isNaN(y)){n(m,y);return}}n(m)}}}})),(u=>{switch(a.style.top="",a.style.right="",a.style.bottom="",a.style.left="",a.style.maxWidth="",o.style.flexDirection="",o.style.flexWrap="",o.style.alignItems="",u){case"right":{a.style.top="8px",a.style.right="8px",a.style.maxWidth="40%",o.style.flexDirection="column",o.style.flexWrap="nowrap",o.style.alignItems="flex-start";return}case"left":{a.style.top="8px",a.style.left="8px",a.style.maxWidth="40%",o.style.flexDirection="column",o.style.flexWrap="nowrap",o.style.alignItems="flex-start";return}case"top":{a.style.top="8px",a.style.left="8px",a.style.right="8px",o.style.flexDirection="row",o.style.flexWrap="wrap",o.style.alignItems="center";return}case"bottom":{a.style.bottom="8px",a.style.left="8px",a.style.right="8px",o.style.flexDirection="row",o.style.flexWrap="wrap",o.style.alignItems="center";return}}})(t),e.appendChild(a);let s=!1,l=null,c=null,f=-1;return{update:(u,d)=>{if(s||(a.style.color=d.textColor,a.style.background=d.backgroundColor,a.style.borderColor=d.axisLineColor,a.style.fontFamily=d.fontFamily,a.style.fontSize=`${d.fontSize}px`,l===u&&c===d&&f===u.length))return;l=u,c=d,f=u.length;const m=[];for(let p=0;p<u.length;p++){const y=u[p];if(y.type==="pie")for(let b=0;b<y.data.length;b++){const w=y.data[b],M=w?.visible!==!1,h=document.createElement("div");h.style.display="flex",h.style.alignItems="center",h.style.gap="6px",h.style.lineHeight="1.1",h.style.whiteSpace="nowrap",h.style.cursor=n?"pointer":"default",h.style.opacity=M?"1":"0.5",h.style.transition="opacity 0.2s",n&&(h.setAttribute("role","button"),h.setAttribute("aria-pressed",String(M)),h.setAttribute("aria-label",`Toggle ${cf(w?.name,b)} visibility`),h.tabIndex=0,h.dataset.seriesIndex=String(p),h.dataset.sliceIndex=String(b));const x=document.createElement("div");x.style.width="10px",x.style.height="10px",x.style.borderRadius="2px",x.style.flex="0 0 auto",x.style.background=UN(w?.color,p,b,d),x.style.border=`1px solid ${d.axisLineColor}`;const g=document.createElement("span");g.textContent=cf(w?.name,b),g.style.textDecoration=M?"none":"line-through",h.appendChild(x),h.appendChild(g),m.push(h)}else{const b=y.visible!==!1,w=document.createElement("div");w.style.display="flex",w.style.alignItems="center",w.style.gap="6px",w.style.lineHeight="1.1",w.style.whiteSpace="nowrap",w.style.cursor=n?"pointer":"default",w.style.opacity=b?"1":"0.5",w.style.transition="opacity 0.2s",n&&(w.setAttribute("role","button"),w.setAttribute("aria-pressed",String(b)),w.setAttribute("aria-label",`Toggle ${uf(y,p)} visibility`),w.tabIndex=0,w.dataset.seriesIndex=String(p));const M=document.createElement("div");M.style.width="10px",M.style.height="10px",M.style.borderRadius="2px",M.style.flex="0 0 auto",M.style.background=zN(y,p,d),M.style.border=`1px solid ${d.axisLineColor}`;const h=document.createElement("span");h.textContent=uf(y,p),h.style.textDecoration=b?"none":"line-through",w.appendChild(M),w.appendChild(h),m.push(w)}}o.replaceChildren(...m)},dispose:()=>{if(!s){s=!0;try{a.remove()}finally{r!==null&&(e.style.position=r)}}}}}const df=(e,t,n)=>n<t||e<t?t:e>n?n:e;function ff(e){const t=getComputedStyle(e).position==="static",n=t?e.style.position:null;t&&(e.style.position="relative");const i=document.createElement("div");i.style.position="absolute",i.style.left="0",i.style.top="0",i.style.pointerEvents="none",i.style.userSelect="none",i.style.boxSizing="border-box",i.style.zIndex="var(--chartgpu-tooltip-z, 20)",i.style.padding="var(--chartgpu-tooltip-padding, 6px 8px)",i.style.borderRadius="var(--chartgpu-tooltip-radius, 8px)",i.style.borderStyle="solid",i.style.borderWidth="var(--chartgpu-tooltip-border-width, 1px)",i.style.borderColor="var(--chartgpu-tooltip-border, rgba(224,224,224,0.35))",i.style.boxShadow="var(--chartgpu-tooltip-shadow, 0 6px 18px rgba(0,0,0,0.35))",i.style.maxWidth="var(--chartgpu-tooltip-max-width, min(320px, 100%))",i.style.overflow="hidden",i.style.fontFamily='var(--chartgpu-tooltip-font-family, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji")',i.style.fontSize="var(--chartgpu-tooltip-font-size, 12px)",i.style.lineHeight="var(--chartgpu-tooltip-line-height, 1.2)",i.style.color="var(--chartgpu-tooltip-color, #e0e0e0)",i.style.background="var(--chartgpu-tooltip-bg, rgba(26,26,46,0.95))",i.style.whiteSpace="normal",i.style.opacity="0",i.style.transitionProperty="opacity";const r=140;i.style.transitionDuration=`${r}ms`,i.style.transitionTimingFunction="ease",i.style.willChange="opacity",i.style.display="none",i.style.visibility="hidden",i.setAttribute("role","tooltip"),e.appendChild(i);let a=!1,o=0,s=null,l=null;const c=()=>{s!=null&&(window.clearTimeout(s),s=null),l!=null&&(window.cancelAnimationFrame(l),l=null)},f=()=>i.style.display==="none"||i.style.visibility==="hidden",u=()=>{const d=i.style.visibility;i.style.visibility="hidden";const m=i.offsetWidth,p=i.offsetHeight;return i.style.visibility=d,{width:m,height:p}};return{show:(d,m,p)=>{if(a)return;o+=1,c();const y=f();i.innerHTML=p;const b=12,w=12,M=8;i.style.display="block",i.style.visibility="hidden";const{width:h,height:x}=u(),g=e.clientWidth,S=e.clientHeight;let N=d+b,v=m+w;if(N+h>g-M&&(N=d-b-h),v+x>S-M&&(v=m-w-x),N=df(N,M,g-M-h),v=df(v,M,S-M-x),i.style.left=`${N}px`,i.style.top=`${v}px`,i.style.visibility="visible",y){i.style.opacity="0";const F=o;l=window.requestAnimationFrame(()=>{l=null,!a&&F===o&&(i.style.opacity="1")})}else i.style.opacity="1"},hide:()=>{if(a)return;if(o+=1,c(),i.style.display==="none"||i.style.visibility==="hidden"){i.style.opacity="0",i.style.visibility="hidden",i.style.display="none";return}i.style.opacity="0";const d=o;s=window.setTimeout(()=>{s=null,!a&&d===o&&(i.style.visibility="hidden",i.style.display="none")},r+50)},dispose:()=>{if(!a){a=!0;try{c(),i.remove()}finally{n!==null&&(e.style.position=n)}}}}}function mf(e){const t=getComputedStyle(e).position,n=t==="static"||t==="",i=n?e.style.position:null;n&&(e.style.position="relative");const r=document.createElement("div");r.style.position="absolute",r.style.left="0",r.style.top="0",r.style.pointerEvents="none",r.style.userSelect="none",r.style.boxSizing="border-box",r.style.zIndex="12",r.style.padding="2px 6px",r.style.borderRadius="2px",r.style.fontFamily='system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',r.style.fontSize="11px",r.style.lineHeight="1.25",r.style.fontVariantNumeric="tabular-nums",r.style.whiteSpace="nowrap",r.style.overflow="visible",r.style.textOverflow="clip",r.style.display="none",r.style.visibility="hidden",r.setAttribute("role","status"),r.setAttribute("aria-live","polite");const a=document.createElement("div");a.style.fontWeight="600",a.style.whiteSpace="nowrap";const o=document.createElement("div");o.style.fontWeight="400",o.style.fontSize="10px",o.style.opacity="0.95",o.style.whiteSpace="nowrap",o.style.display="none",r.appendChild(a),r.appendChild(o),e.appendChild(r);let s=!1,l=null,c=!1,f=Number.NaN,u=Number.NaN,d="",m="",p="",y=null,b=Number.NaN;const w=x=>x==null||x.length===0?null:x,M=x=>{if(x==null){o.textContent="",o.style.display="none",l=null;return}o.textContent=x,o.style.display="block",l=x},h=x=>{r.style.transform=x==="left"?"translate(-100%, -50%)":"translateY(-50%)"};return{update:x=>{if(s)return;if(!x.visible){c&&(r.style.display="none",r.style.visibility="hidden",c=!1);return}const g=x.opacity??1,S=w(x.countdownText);c&&f===x.x&&u===x.y&&d===x.priceText&&m===x.background&&p===x.color&&y===x.side&&b===g&&l===S||(r.style.display="block",r.style.visibility="visible",r.style.left=`${x.x}px`,r.style.top=`${x.y}px`,r.style.background=x.background,r.style.color=x.color,r.style.opacity=String(g),h(x.side),d!==x.priceText&&(a.textContent=x.priceText,d=x.priceText),l!==S&&M(S),c=!0,f=x.x,u=x.y,m=x.background,p=x.color,y=x.side,b=g)},setCountdown:x=>{if(s)return;const g=w(x);g!==l&&M(g)},dispose:()=>{if(!s){s=!0;try{r.remove()}finally{i!==null&&(e.style.position=i)}}}}}const cu="—";function Bn(e){return e.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function ln(e){if(!Number.isFinite(e))return cu;const t=(Object.is(e,-0)?0:e).toFixed(2).replace(/\.?0+$/,"");return t==="-0"?"0":t}function ep(e){const t=e.seriesName.trim();return t.length>0?t:`Series ${e.seriesIndex+1}`}function tp(e){const t=e.trim();return t.length===0?"#888":/^#[0-9a-fA-F]{3}$/.test(t)||/^#[0-9a-fA-F]{6}$/.test(t)||/^#[0-9a-fA-F]{8}$/.test(t)||/^rgba?\(\s*\d{1,3}\s*(?:,\s*|\s+)\d{1,3}\s*(?:,\s*|\s+)\d{1,3}(?:\s*(?:,\s*|\/\s*)(?:0|1|0?\.\d+))?\s*\)$/.test(t)||/^[a-zA-Z]+$/.test(t)?t:"#888"}function np(e){return e.length===5}function ON(e,t){if(!Number.isFinite(e)||!Number.isFinite(t)||e===0)return cu;const n=(t-e)/e*100;return Number.isFinite(n)?`${n>0?"+":""}${n.toFixed(2)}%`:cu}function ni(e,t,n){const i=Bn(ep(e)),r=n??Bn(t);return['<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">','<span style="display:flex;align-items:center;gap:8px;min-width:0;">',`<span style="width:8px;height:8px;border-radius:999px;flex:0 0 auto;background-color:${Bn(tp(e.color))};"></span>`,`<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${i}</span>`,"</span>",`<span style="font-variant-numeric:tabular-nums;white-space:nowrap;">${r}</span>`,"</div>"].join("")}function Xi(e){return`<span style="opacity:0.7">${Bn(e)}</span>`}function ip(e){const[,t,n,i,r]=e.value,a=Bn(ep(e)),o=Bn(tp(e.color)),s=ln(t),l=ln(r),c=ln(i),f=ln(n),u=n>t,d=u?"▲":"▼",m=u?"#22c55e":"#ef4444",p=ON(t,n),y=`O: ${s} H: ${l} L: ${c} C: ${f}`,b=Bn(y),w=Bn(d),M=Bn(p),h=Bn(m);return['<div style="display:flex;flex-direction:column;gap:4px;">','<div style="display:flex;align-items:center;gap:8px;">',`<span style="width:8px;height:8px;border-radius:999px;flex:0 0 auto;background-color:${o};"></span>`,`<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600;">${a}</span>`,"</div>",`<div style="font-variant-numeric:tabular-nums;white-space:nowrap;font-size:0.9em;">${b}</div>`,'<div style="display:flex;align-items:center;gap:6px;font-variant-numeric:tabular-nums;">',`<span style="color:${h};font-weight:700;">${w}</span>`,`<span style="color:${h};font-weight:600;">${M}</span>`,"</div>","</div>"].join("")}function WN(e){return ip(e)}function Di(e){if(np(e.value))return WN(e);if(typeof e.z=="number"){const t=ln(e.z),n=`x=${ln(e.value[0])} y=${ln(e.value[1])}`;return ni(e,`${t} (${n})`,`${Bn(t)} ${Xi(`(${n})`)}`)}if(typeof e.y1=="number"&&Number.isFinite(e.y1)){const t=e.value[1],n=e.y1,i=ln(Math.min(t,n)),r=ln(Math.max(t,n));return ni(e,`${i} … ${r}`)}if(typeof e.stackTotal=="number"&&Number.isFinite(e.stackTotal)){const t=ln(e.value[1]),n=ln(e.stackTotal);return ni(e,`${t} (total ${n})`,`${Bn(t)} ${Xi(`total ${n}`)}`)}if(typeof e.high=="number"&&typeof e.low=="number"){const t=ln(e.value[1]),n=ln(e.high),i=ln(e.low),r=`${t} [${i} … ${n}]`;return ni(e,r,`${Bn(t)} ${Xi(`[${i} … ${n}]`)}`)}if(typeof e.baseline=="number"&&Number.isFinite(e.baseline)){const t=ln(e.value[1]),n=ln(e.baseline);return ni(e,`${t} (base ${n})`,`${Bn(t)} ${Xi(`base ${n}`)}`)}return ni(e,ln(e.value[1]))}function ho(e){if(e.length===0)return"";const t=`x: ${ln(e[0].value[0])}`,n=`<div style="margin:0 0 6px 0;font-weight:600;font-variant-numeric:tabular-nums;white-space:nowrap;">${Bn(t)}</div>`,i=e.map(r=>{if(np(r.value))return ip(r);if(typeof r.z=="number"){const a=ln(r.z),o=`x=${ln(r.value[0])} y=${ln(r.value[1])}`;return ni(r,`${a} (${o})`,`${Bn(a)} ${Xi(`(${o})`)}`)}if(typeof r.y1=="number"&&Number.isFinite(r.y1)){const a=r.value[1],o=r.y1,s=ln(Math.min(a,o)),l=ln(Math.max(a,o));return ni(r,`${s} … ${l}`)}if(typeof r.stackTotal=="number"&&Number.isFinite(r.stackTotal)){const a=ln(r.value[1]),o=ln(r.stackTotal);return ni(r,`${a} (total ${o})`,`${Bn(a)} ${Xi(`total ${o}`)}`)}if(typeof r.high=="number"&&typeof r.low=="number"){const a=ln(r.value[1]),o=ln(r.high),s=ln(r.low);return ni(r,`${a} [${s} … ${o}]`,`${Bn(a)} ${Xi(`[${s} … ${o}]`)}`)}if(typeof r.baseline=="number"&&Number.isFinite(r.baseline)){const a=ln(r.value[1]),o=ln(r.baseline);return ni(r,`${a} (base ${o})`,`${Bn(a)} ${Xi(`base ${o}`)}`)}return ni(r,ln(r.value[1]))}).join('<div style="height:4px;"></div>');return`${n}${i}`}const LN=e=>Number.isFinite(e)?e:0,VN=e=>Number.isFinite(e)?e:null;function pf(){const e=new Map;function t(a,o,s,l,c,f){const u=Symbol("Animation");if(Array.isArray(a)||Array.isArray(o)){if(!Array.isArray(a)||!Array.isArray(o))throw new Error('Array animation requires both "from" and "to" to be arrays');if(a.length!==o.length)throw new Error(`Array animation length mismatch: from.length=${a.length}, to.length=${o.length}`);const d=new Array(a.length);return e.set(u,{kind:"array",from:a,to:o,duration:s,easing:l,onUpdate:c,onComplete:f,startTime:null,out:d}),u}return e.set(u,{kind:"scalar",from:a,to:o,duration:s,easing:l,onUpdate:c,onComplete:f,startTime:null}),u}function n(a){e.delete(a)}function i(){e.clear()}function r(a){var o;const s=VN(a);if(s===null)return;const l=Array.from(e.keys());for(const c of l){const f=e.get(c);if(!f)continue;const u=f.startTime??s;f.startTime===null&&e.set(c,{...f,startTime:u});const d=LN(f.duration),m=Math.max(0,s-u),p=d<=0||m>=d,y=d<=0?1:m/d,b=p?1:f.easing(y);if(f.kind==="scalar"){const w=f.from+(f.to-f.from)*b;if(f.onUpdate(w),!e.has(c))continue}else{const w=f.out.length;for(let M=0;M<w;M++){const h=f.from[M]??0,x=f.to[M]??0;f.out[M]=h+(x-h)*b}if(f.onUpdate(f.out),!e.has(c))continue}p&&((o=f.onComplete)==null||o.call(f),e.delete(c))}}return{animate:t,cancel:n,cancelAll:i,update:r}}const vs=e=>Number.isNaN(e)||e<=0?0:e>=1?1:e;function hf(e){return vs(e)}function _N(e){const t=1-vs(e);return 1-t*t*t}function YN(e){const t=vs(e);if(t<.5)return 4*t*t*t;const n=-2*t+2;return 1-n*n*n/2}function $N(e){const t=vs(e),n=7.5625,i=2.75;if(t<1/i)return n*t*t;if(t<2/i){const a=t-1.5/i;return n*a*a+.75}if(t<2.5/i){const a=t-2.25/i;return n*a*a+.9375}const r=t-2.625/i;return n*r*r+.984375}function XN(e){switch(e){case"linear":return hf;case"cubicOut":return _N;case"cubicInOut":return YN;case"bounceOut":return $N;default:return hf}}const Bl=(e,t)=>{if(t.length===0)return e;let n=e?.xMin??Number.POSITIVE_INFINITY,i=e?.xMax??Number.NEGATIVE_INFINITY,r=e?.yMin??Number.POSITIVE_INFINITY,a=e?.yMax??Number.NEGATIVE_INFINITY;for(let o=0;o<t.length;o++){const s=t[o],l=Hn(s)?s[0]:s.timestamp,c=Hn(s)?s[3]:s.low,f=Hn(s)?s[4]:s.high;!Number.isFinite(l)||!Number.isFinite(c)||!Number.isFinite(f)||(l<n&&(n=l),l>i&&(i=l),c<r&&(r=c),f>a&&(a=f))}return!Number.isFinite(n)||!Number.isFinite(i)||!Number.isFinite(r)||!Number.isFinite(a)?e:(n===i&&(i=n+1),r===a&&(a=r+1),{xMin:n,xMax:i,yMin:r,yMax:a})},Ta=(e,t)=>{let n=e,i=t;if((!Number.isFinite(n)||!Number.isFinite(i))&&(n=0,i=1),n===i)i=n+1;else if(n>i){const r=n;n=i,i=r}return{min:n,max:i}},yf=new Map;function Hi(e,t,n){const i=n?.base!=null&&Number.isFinite(n.base)&&n.base>0&&n.base!==1?n.base:10,r=i>1?i:10;let a=!1,o=e,s=t;const l=(c,f)=>{if(Number.isFinite(c)&&c>0)return c;a=!0;const u=n?.positiveDataMin;if(u!=null&&Number.isFinite(u)&&u>0){const d=u*.5,m=Math.log(Math.max(d,Number.MIN_VALUE))/Math.log(i),p=i**Math.floor(m);return Math.max(p,Number.MIN_VALUE)}return f==="min"?1:r};if(o=l(o,"min"),s=l(s,"max"),o===s)s=o*i;else if(o>s){const c=o;o=s,s=c}if((!Number.isFinite(o)||!Number.isFinite(s)||!(o>0)||!(s>0))&&(a=!0,o=1,s=r),a&&n?.warn!==!1){const c=n?.warnKey??"default",f=`${o}|${s}|${i}`;yf.get(c)!==f&&(yf.set(c,f),console.warn(`[ChartGPU] Log axis domain was non-positive or invalid; using [${o}, ${s}]. Log axes require strictly positive min/max.`))}return{min:o,max:s,warned:a}}function HN(){return{content:null,x:null,y:null}}function Jn(e,t,n,i){return e.content!==t||e.x!==n||e.y!==i}function ei(e,t,n,i){e.content=t,e.x=n,e.y=i}function gf(e){e.content=null,e.x=null,e.y=null}function jN(e){return Array.isArray(e)?e.length===5:e&&typeof e=="object"?"timestamp"in e&&"open"in e&&"close"in e&&"low"in e&&"high"in e:!1}function qN(e,t){if(t){const n=e.get(t);if(n)return n}for(const n of["price","y","default"]){const i=e.get(n);if(i)return i}return e.values().next().value}function KN(e,t,n,i,r){const a=e.point,o=Hn(a)?a[0]:a.timestamp,s=Hn(a)?a[1]:a.open,l=Hn(a)?a[2]:a.close;if(!Number.isFinite(o)||!Number.isFinite(s)||!Number.isFinite(l))return null;const c=(s+l)/2,f=t.scale(o),u=qN(n,e.yAxisId),d=u?u.scale(c):0;if(!Number.isFinite(f)||!Number.isFinite(d))return null;const m=i.left+f,p=i.top+d,y=typeof r.offsetLeft=="number"?r.offsetLeft+m:m,b=typeof r.offsetLeft=="number"?r.offsetTop+p:p;return!Number.isFinite(y)||!Number.isFinite(b)?null:{x:y,y:b}}function ZN(){return{source:"mouse",x:0,y:0,gridX:0,gridY:0,isInGrid:!1,hasPointer:!1}}function QN(e,t,n,i,r){return{source:"mouse",x:e,y:t,gridX:n,gridY:i,isInGrid:r,hasPointer:!0}}function JN(e){return{...e,isInGrid:!1,hasPointer:!1}}function e1(e,t){const n=t.scale(e);return Number.isFinite(n)?n:null}function t1(e,t){const n=t.invert(e);return Number.isFinite(n)?n:null}function n1(e,t,n){if(e===null)return null;const i=e1(e,t.xScale);if(i===null)return null;const r=t.plotHeightCss*.5,a=i>=0&&i<=t.plotWidthCss&&r>=0&&r<=t.plotHeightCss;return{source:"sync",gridX:i,gridY:r,x:n.left+i,y:n.top+r,isInGrid:a,hasPointer:a}}function i1(e,t,n,i){return e.source==="mouse"?e:n?n1(t,n,i)||{...e,hasPointer:!1,isInGrid:!1}:{...e,hasPointer:!1,isInGrid:!1}}function r1(e){return e!==null&&Number.isFinite(e)?e:null}function a1(){const e=new Set;return{add:t=>{e.add(t)},remove:t=>{e.delete(t)},emit:(t,n)=>{const i=Array.from(e);for(const r of i)r(t,n)},clear:()=>{e.clear()}}}function o1(e,t,n,i){return e!==n||t!==i}function s1(e){if(!Number.isFinite(e))return"";const t=Object.is(e,-0)?0:e,n=Math.abs(t);return n>=1e3?t.toLocaleString("en-US",{maximumFractionDigits:2}):n>=1?t.toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2}):t.toLocaleString("en-US",{maximumSignificantDigits:6})}function rp(e){const t=Math.max(0,Math.floor(Number.isFinite(e)?e:0)),n=Math.floor(t/1e3),i=Math.floor(n/3600),r=Math.floor(n%3600/60),a=n%60,o=s=>s<10?`0${s}`:String(s);return`${o(i)}:${o(r)}:${o(a)}`}function ap(e,t){return e==null||!Number.isFinite(e)||!Number.isFinite(t)?0:Math.max(0,e-t)}function l1(e){if(Hn(e)){const t=e;return{timestamp:t[0],open:t[1],close:t[2]}}return{timestamp:e.timestamp,open:e.open,close:e.close}}function op(e){const t=e.raw;if(t==null||t.length===0)return null;const n=t[t.length-1],{timestamp:i,open:r,close:a}=l1(n);if(!Number.isFinite(r)||!Number.isFinite(a))return null;const o=a>=r,s=o?e.upColor:e.downColor,l=e.intervalMs,c=l!=null&&Number.isFinite(i)?i+l:null;return{seriesIndex:e.seriesIndex,yAxisId:e.yAxisId,open:r,close:a,timestamp:Number.isFinite(i)?i:Number.NaN,isUp:o,upColor:e.upColor,downColor:e.downColor,directionColor:s,barEndMs:c}}function u1(e,t){if(!(e.type==="candlestick"||e.type==="ohlc")||e.visible===!1)return!1;const n=e.priceLabel;return n===!1||n===null?!1:n===!0?!0:n===void 0?t:typeof n=="object"?n.show??!0:!1}function as(e,t){var n;const i=t?.candlePrimary??!1;let r=null,a=!1;for(let o=0;o<e.length;o++){const s=e[o];if(u1(s,i)){if(r==null){r=o;continue}a||(a=!0,(n=t?.onWarn)==null||n.call(t,"ChartGPU: multiple candlestick series have priceLabel.show; only the first is used (v1)."))}}return r}const c1=250,ca=Object.freeze({active:!1,intervalMs:null,nowMs:null});function d1(e,t){return typeof window>"u"||typeof window.setInterval!="function"?null:window.setInterval(e,t)}function f1(e){typeof window<"u"&&typeof window.clearInterval=="function"?window.clearInterval(e):typeof clearInterval=="function"&&clearInterval(e)}function xf(e){const t=e.setCountdown,n=typeof e.tickMs=="number"&&Number.isFinite(e.tickMs)&&e.tickMs>0?e.tickMs:c1,i=e.setIntervalFn??((m,p)=>d1(m,p)),r=e.clearIntervalFn??f1;let a=null,o=null,s=ca,l=!1;const c=()=>{const m=s.nowMs;return typeof m=="function"?m():Date.now()},f=()=>{if(l)return;if(o==null){t(null);return}const m=ap(o,c());t(rp(m))},u=()=>{a!=null&&(r(a),a=null)},d=()=>{u(),f(),a=i(f,n)??null};return{setDesired:m=>{if(l)return;const p=m??ca;if(!p.active){u(),t(null),s=ca;return}const y=a!=null&&s.active&&s.intervalMs===p.intervalMs&&s.nowMs===p.nowMs;s=p,!y&&d()},setBarEndMs:m=>{if(l)return;const p=m!=null&&Number.isFinite(m)?m:null;o!==p&&(o=p,(a!=null||s.active)&&a!=null&&f())},clear:m=>{u(),s=ca,m?.clearText!==!1&&t(null)},dispose:()=>{l||(l=!0,u(),o=null,s=ca,t(null))},isRunning:()=>a!=null}}function sp(e){const t=e.show===!0&&e.showCountdown===!0&&e.intervalMs!=null&&Number.isFinite(e.intervalMs)&&e.intervalMs>0;return{active:t,intervalMs:t?e.intervalMs:null,nowMs:t?e.nowMs:null}}const m1=6,bf=2,p1=.85,lp="#ffffff",ji=Object.freeze({countdownDesired:Object.freeze({active:!1,intervalMs:null,nowMs:null}),barEndMs:null});function h1(e,t,n){if(!t||e.barEndMs==null)return null;const i=typeof n=="function"?n():Date.now();return rp(ap(e.barEndMs,i))}const y1={visible:!1,x:0,y:0,priceText:"",countdownText:null,background:"#000000",color:lp,side:"right"};function zi(e){e.update(y1)}function g1(e,t){const n=as(e,{candlePrimary:!1,onWarn:t?.onWarn});if(n==null)return ji.countdownDesired;const i=e[n];if(!i||!(i.type==="candlestick"||i.type==="ohlc"))return ji.countdownDesired;const r=i.priceLabel;return r?sp({show:r.show,showCountdown:r.showCountdown,intervalMs:r.intervalMs,nowMs:r.nowMs}):ji.countdownDesired}function x1(e){const t=e.priceLabel;return t?sp({show:t.show,showCountdown:t.showCountdown,intervalMs:t.intervalMs,nowMs:t.nowMs}):ji.countdownDesired}function b1(e){const t=e.priceLabelUi;if(!t)return ji;const{series:n,runtimeRawDataByIndex:i,yScales:r,yAxes:a,plotClipRect:o,canvasCssWidth:s,canvasCssHeight:l,offsetX:c,offsetY:f,onWarn:u}=e,d=as(n,{candlePrimary:!1,onWarn:u});if(d==null)return zi(t),ji;const m=n[d];if(!m||!(m.type==="candlestick"||m.type==="ohlc"))return zi(t),ji;const p=m,y=p.priceLabel,b=x1(p);if(!(y!=null&&y.show))return zi(t),ji;if(!(s>0)||!(l>0))return zi(t),{countdownDesired:b,barEndMs:null};const w=p.yAxis,M=r.get(w);if(!M)return zi(t),{countdownDesired:b,barEndMs:null};const h=a.find(k=>(k.id??"y")===w)??a[0]??null,x=h?.position==="right"?"right":"left",g=typeof h?.tickLength=="number"&&Number.isFinite(h.tickLength)&&h.tickLength>=0?h.tickLength:m1,S=i[d],N=op({seriesIndex:d,yAxisId:w,raw:S,upColor:p.itemStyle.upColor,downColor:p.itemStyle.downColor,intervalMs:y.intervalMs});if(!N)return zi(t),{countdownDesired:b,barEndMs:null};const v=M.scale(N.close);if(!Number.isFinite(v))return zi(t),{countdownDesired:b,barEndMs:N.barEndMs};const F=ci(v,l),P=ci(o.top,l),B=ci(o.bottom,l),R=ti(o.left,s),C=ti(o.right,s),I=M.getDomain(),O=Math.min(I.min,I.max),T=Math.max(I.min,I.max),A=N.close>=O&&N.close<=T;if(!A&&y.outOfDomain==="hide")return zi(t),{countdownDesired:b,barEndMs:N.barEndMs};let G=F,L=1;if(!A){const k=Math.min(P,B),V=Math.max(P,B);G=Math.min(V,Math.max(k,F)),L=p1}const _=x==="right"?c+C+g+bf:c+R-g-bf,$=f+G,U=typeof y.formatter=="function"?y.formatter(N.close):s1(N.close),E=h1(N,y.showCountdown,y.nowMs);return t.update({visible:!0,x:_,y:$,priceText:U,countdownText:E,background:N.directionColor,color:y.color??lp,side:x,opacity:L}),{countdownDesired:b,barEndMs:N.barEndMs}}const v1=[1,1,1,1];function w1(e){const{last:t,outOfDomain:n,yScale:i,canvasCssHeight:r,lineWidth:a,lineColor:o}=e;if(t==null)return[];if(!(r>0))return[];if(!(typeof a=="number"&&Number.isFinite(a)&&a>0))return[];const s=i.getDomain(),l=Math.min(s.min,s.max),c=Math.max(s.min,s.max);if(!(t.close>=l&&t.close<=c)&&n==="hide")return[];const f=i.scale(t.close);if(!Number.isFinite(f))return[];const u=ci(f,r);if(!Number.isFinite(u))return[];const d=o??t.directionColor,m=Mn(d)??Mn(t.directionColor)??v1;return[{axis:"horizontal",positionCssPx:u,lineWidth:a,rgba:m}]}const kl=KN,Br=uh,N1="bgra8unorm",M1=2166136261,S1=16777619,up=new Float64Array(1),vf=new Uint32Array(up.buffer),os=(e,t)=>Math.imul(e^t>>>0,S1)>>>0,yo=(e,t)=>{up[0]=t;let n=os(e,vf[0]);return n=os(n,vf[1]),n},F1=2e4,cp=Symbol.for("chartgpu.ownedMutableXYColumns"),du=e=>(e[cp]=!0,e),C1=e=>{const t=He(e);if(t===0)return du({x:[],y:[]});const n=new Array(t),i=new Array(t);let r=!1,a;for(let o=0;o<t;o++){n[o]=Pe(e,o),i[o]=yt(e,o);const s=Cn(e,o);s!==void 0?(r=!0,a||(a=new Array(o)),a[o]=s):a&&(a[o]=void 0)}return du(r&&a?{x:n,y:i,size:a}:{x:n,y:i})},A1=(e,t)=>{const n=En(t);if(!n)return e;if(!e)return n;let i=Math.min(e.xMin,n.xMin),r=Math.max(e.xMax,n.xMax),a=Math.min(e.yMin,n.yMin),o=Math.max(e.yMax,n.yMax);return i===r&&(r=i+1),a===o&&(o=a+1),{xMin:i,xMax:r,yMin:a,yMax:o}},I1=(e,t)=>{let n=Number.POSITIVE_INFINITY,i=Number.NEGATIVE_INFINITY;for(let r=0;r<e.length;r++){const a=e[r];if(a.type==="pie"||!Ki(a))continue;const o=t?.[r]??null;if(o){const f=o;if(Number.isFinite(f.xMin)&&Number.isFinite(f.xMax)){f.xMin<n&&(n=f.xMin),f.xMax>i&&(i=f.xMax);continue}}const s=a.rawBounds;if(s){const f=s;if(Number.isFinite(f.xMin)&&Number.isFinite(f.xMax)){f.xMin<n&&(n=f.xMin),f.xMax>i&&(i=f.xMax);continue}}if(a.type==="candlestick"||a.type==="ohlc"){const f=a.rawData??a.data;for(let u=0;u<f.length;u++){const d=f[u],m=qn(d)?d[0]:d.timestamp;Number.isFinite(m)&&(m<n&&(n=m),m>i&&(i=m))}continue}if(a.type==="band"){const f=a.rawData??a.data,u=xn(f);for(let d=0;d<u;d++){const m=vu(f,d);Number.isFinite(m)&&(m<n&&(n=m),m>i&&(i=m))}continue}const l=a.data,c=He(l);for(let f=0;f<c;f++){const u=Pe(l,f);Number.isFinite(u)&&(u<n&&(n=u),u>i&&(i=u))}}return!Number.isFinite(n)||!Number.isFinite(i)?{xMin:0,xMax:1}:(n===i&&(i=n+1),{xMin:n,xMax:i})},dp=(e,t,n)=>{let i=Number.POSITIVE_INFINITY,r=Number.NEGATIVE_INFINITY;for(let o=0;o<e.length;o++){const s=e[o];if(s.type==="pie"||!Ki(s)||s.yAxis!==t)continue;const l=n?.[o]??null;if(l){const d=l;if(Number.isFinite(d.yMin)&&Number.isFinite(d.yMax)){d.yMin<i&&(i=d.yMin),d.yMax>r&&(r=d.yMax);continue}}const c=s.rawBounds;if(c){const d=c;if(Number.isFinite(d.yMin)&&Number.isFinite(d.yMax)){d.yMin<i&&(i=d.yMin),d.yMax>r&&(r=d.yMax);continue}}if(s.type==="candlestick"||s.type==="ohlc"){const d=s.rawData??s.data;for(let m=0;m<d.length;m++){const p=d[m],y=qn(p)?p[3]:p.low,b=qn(p)?p[4]:p.high;if(!Number.isFinite(y)||!Number.isFinite(b))continue;const w=Math.min(y,b),M=Math.max(y,b);w<i&&(i=w),M>r&&(r=M)}continue}if(s.type==="band"){const d=s.rawData??s.data,m=jn(d);m&&(m.yMin<i&&(i=m.yMin),m.yMax>r&&(r=m.yMax));continue}const f=s.data,u=He(f);for(let d=0;d<u;d++){const m=yt(f,d);Number.isFinite(m)&&(m<i&&(i=m),m>r&&(r=m))}}const a=jf(e,t,{includeHidden:!1,preferRawData:!0});return a&&(a.yMin<i&&(i=a.yMin),a.yMax>r&&(r=a.yMax)),!Number.isFinite(i)||!Number.isFinite(r)?{yMin:0,yMax:1}:(i===r&&(r=i+1),{yMin:i,yMax:r})},wf=(e,t,n,i,r)=>{if(i&&i.yMin>0&&i.yMax>0&&Number.isFinite(i.yMin)&&Number.isFinite(i.yMax))return i;let a=Number.POSITIVE_INFINITY,o=Number.NEGATIVE_INFINITY;const s=r!=null&&Number.isFinite(r.min)&&Number.isFinite(r.max),l=s?r.min:0,c=s?r.max:0,f=i!=null;for(let u=0;u<e.length;u++){const d=e[u];if(d.type==="pie"||!Ki(d)||d.yAxis!==t)continue;if(d.type==="heatmap"){const y=d.rawBounds;y&&y.yMin>0&&y.yMax>0&&(y.yMin<a&&(a=y.yMin),y.yMax>o&&(o=y.yMax));continue}if(d.type==="candlestick"||d.type==="ohlc"){const y=d.rawData??d.data;for(let b=0;b<y.length;b++){const w=y[b],M=qn(w)?w[0]:w.timestamp;if(s&&Number.isFinite(M)&&(M<l||M>c))continue;const h=qn(w)?w[3]:w.low,x=qn(w)?w[4]:w.high;if(!Number.isFinite(h)||!Number.isFinite(x))continue;const g=Math.min(h,x),S=Math.max(h,x);g>0&&g<a&&(a=g),S>0&&S>o&&(o=S)}continue}if(d.type==="band"){const y=d.rawData??d.data,b=r0(y,s?r:null);b&&(b.yMin<a&&(a=b.yMin),b.yMax>o&&(o=b.yMax));continue}const m=d.rawData??d.data,p=kw(m,s?r:null);p&&(p.yMin<a&&(a=p.yMin),p.yMax>o&&(o=p.yMax))}if((!(a>0)||!(o>0))&&!(f&&s))for(let u=0;u<e.length;u++){const d=e[u];if(d.type==="pie"||!Ki(d)||d.yAxis!==t)continue;const m=n?.[u]??d.rawBounds??null;m&&m.yMin>0&&m.yMax>0&&(m.yMin<a&&(a=m.yMin),m.yMax>o&&(o=m.yMax))}return!(a>0)||!(o>0)||!Number.isFinite(a)||!Number.isFinite(o)?{yMin:1,yMax:10}:(a===o&&(o=a*10),{yMin:a,yMax:o})},Nf=e=>{let t=Number.POSITIVE_INFINITY,n=Number.NEGATIVE_INFINITY;for(let i=0;i<e.length;i++){const r=e[i];if(r.type==="pie"||r.type==="candlestick"||r.type==="ohlc"||!Ki(r))continue;if(r.type==="heatmap"){const s=r.rawBounds;s&&s.xMin>0&&s.xMax>0&&(s.xMin<t&&(t=s.xMin),s.xMax>n&&(n=s.xMax));continue}if(r.type==="band"){const s=r.rawData??r.data,l=xn(s);for(let c=0;c<l;c++){const f=vu(s,c);!Number.isFinite(f)||!(f>0)||(f<t&&(t=f),f>n&&(n=f))}continue}if(r.type!=="line"&&r.type!=="area"&&r.type!=="bar"&&r.type!=="scatter")continue;const a=r.rawData??r.data,o=He(a);for(let s=0;s<o;s++){const l=Pe(a,s);!Number.isFinite(l)||!(l>0)||(l<t&&(t=l),l>n&&(n=l))}}return!(t>0)||!(n>0)||!Number.isFinite(t)||!Number.isFinite(n)?{xMin:Number.NaN,xMax:Number.NaN}:{xMin:t,xMax:n}},da=(e,t)=>{const n=yi(e.xAxis.min),i=yi(e.xAxis.max),r=e.xAxis.type==="log",a=e.xAxis.logBase??10;if(n!==void 0&&i!==void 0){const c=Ta(n,i);if(!r)return c;const f=Nf(e.series);return Hi(c.min,c.max,{base:a,positiveDataMin:f.xMin>0?f.xMin:void 0,warn:!0,warnKey:"x"})}const o=I1(e.series,t);let s=n??o.xMin,l=i??o.xMax;if(r){const c=Nf(e.series);return(!(s>0)||!(l>0))&&c.xMin>0&&c.xMax>0&&(s=n??c.xMin,l=i??c.xMax),Hi(s,l,{base:a,positiveDataMin:c.xMin>0?c.xMin:void 0,warn:!0,warnKey:"x"})}return Ta(s,l)},P1=(e,t,n)=>{let i=Number.POSITIVE_INFINITY,r=Number.NEGATIVE_INFINITY;const a=n!=null&&Number.isFinite(n.min)&&Number.isFinite(n.max),o=a?n.min:0,s=a?n.max:0;for(let c=0;c<e.length;c++){const f=e[c];if(f.type==="pie"||!Ki(f)||f.yAxis!==t)continue;if(f.type==="heatmap"){const d=f.rawBounds;d&&Number.isFinite(d.yMin)&&Number.isFinite(d.yMax)&&(!a||Number.isFinite(d.xMin)&&Number.isFinite(d.xMax)&&d.xMax>=o&&d.xMin<=s)&&(d.yMin<i&&(i=d.yMin),d.yMax>r&&(r=d.yMax));continue}if(f.type==="band"){const d=i0(f.data,n);d&&(d.yMin<i&&(i=d.yMin),d.yMax>r&&(r=d.yMax));continue}if(f.type==="candlestick"||f.type==="ohlc"){const d=f.data;for(let m=0;m<d.length;m++){const p=d[m],y=qn(p)?p[0]:p.timestamp;if(a&&Number.isFinite(y)&&(y<o||y>s))continue;const b=qn(p)?p[3]:p.low,w=qn(p)?p[4]:p.high;if(!Number.isFinite(b)||!Number.isFinite(w))continue;const M=Math.min(b,w),h=Math.max(b,w);M<i&&(i=M),h>r&&(r=h)}continue}const u=Bw(f.data,n);u&&(u.yMin<i&&(i=u.yMin),u.yMax>r&&(r=u.yMax))}const l=jf(e,t,{includeHidden:!1,xWindow:a?n:null});return l&&(l.yMin<i&&(i=l.yMin),l.yMax>r&&(r=l.yMax)),!Number.isFinite(i)||!Number.isFinite(r)||i===Number.POSITIVE_INFINITY?{yMin:0,yMax:1}:(i===r&&(r=i+1),{yMin:i,yMax:r})},Rl=(e,t,n,i,r)=>{const a=e.yAxes.find(p=>p.id===t)||e.yAxes[0],o=yi(a.min),s=yi(a.max),l=a.type==="log",c=a.logBase??10;if(o!==void 0&&s!==void 0){const p=Ta(o,s);if(!l)return p;const y=wf(e.series,t,n,i,r);return Hi(p.min,p.max,{base:c,positiveDataMin:y.yMin>0?y.yMin:void 0,warn:!0,warnKey:`y:${t}`})}const f=a.autoBounds??"visible";let u;f==="visible"&&i?u=i:u=dp(e.series,t,n);let d=o??u.yMin,m=s??u.yMax;if(l){const p=wf(e.series,t,n,i,r);return(!(d>0)||!(m>0))&&(d=o??p.yMin,m=s??p.yMax),Hi(d,m,{base:c,positiveDataMin:p.yMin>0?p.yMin:void 0,warn:!0,warnKey:`y:${t}`})}return Ta(d,m)},Ui=(e,t)=>{if(!t)return{...e,spanFraction:1};const n=e.max-e.min;if(!Number.isFinite(n)||n===0)return{...e,spanFraction:1};const i=t.start,r=t.end,a=e.min+i/100*n,o=e.min+r/100*n,s=Ta(a,o),l=(r-i)/100,c=Number.isFinite(l)?Math.max(0,Math.min(1,l)):1;return{min:s.min,max:s.max,spanFraction:c}},B1=(e,t,n)=>{const i=hn(n);if(i>=1)return e;const r=e.invert(t.bottom),a=e.invert(t.top),o=Math.min(r,a),s=Math.max(r,a),l={kind:e.kind,base:e.base,domain(c,f){return e.domain(c,f),l},range(c,f){return e.range(c,f),l},getDomain(){return e.getDomain()},getRange(){return e.getRange()},scale(c){const f=vg(c,o,s,i);return e.scale(f)},invert(c){return e.invert(c)}};return l},fp=e=>dg(e,XN),k1=e=>fp(e),R1=e=>fp(e),El=Fo;function E1(e,t,n){var i,r,a;if(!e.initialized)throw new Error("RenderCoordinator: gpuContext must be initialized.");const o=e.device;if(!o)throw new Error("RenderCoordinator: gpuContext.device is required.");if(!e.canvas)throw new Error("RenderCoordinator: gpuContext.canvas is required.");if(!e.canvasContext)throw new Error("RenderCoordinator: gpuContext.canvasContext is required.");const s=e.preferredFormat??N1,l=n?.pipelineCache,c=typeof t.devicePixelRatio=="number"&&Number.isFinite(t.devicePixelRatio)&&t.devicePixelRatio>0?t.devicePixelRatio:void 0,f=c!=null?{devicePixelRatio:c}:void 0,u=Br(e.canvas)?e.canvas.parentElement:null,d=u?lf(u,f):null,m=u?lf(u,{clip:!0,...f}):null,p=(W,ee)=>{if(M)return;const j=h.series;if(W<0||W>=j.length)return;const Z=j[W];if(!Z)return;if(ee!==void 0&&Z.type==="pie"){const ne=Z.data;if(ee<0||ee>=ne.length)return;const De=ne.map((It,Ut)=>Ut===ee?{...It,visible:It.visible===!1}:It),he=j.map((It,Ut)=>Ut===W?{...It,data:De}:It);Ms({...h,series:he});return}const ue=j.map((ne,De)=>De===W?{...ne,visible:ne.visible===!1}:ne);Ms({...h,series:ue})},y=u&&((i=t.legend)==null?void 0:i.show)!==!1?GN(u,(r=t.legend)==null?void 0:r.position,p):null,b=(()=>{if(typeof document>"u")return null;try{return document.createElement("canvas").getContext("2d")}catch{return null}})(),w=b?new Map:null;let M=!1,h=t,x=t.series.length,g="pending",S=0;const N=pf();let v=null,F=!1;const P=pf();let B=null,R=1,C=null;const I={cartesianDataBySeriesIndex:[],pieDataBySeriesIndex:[]},O=()=>{I.cartesianDataBySeriesIndex.length=0,I.pieDataBySeriesIndex.length=0},T=(W,ee,j,Z,ue)=>yg(W,ee,Z,ue),A=(W,ee,j,Z)=>xg(W,ee,j,Z),G=(W,ee,j,Z)=>{if(W.length!==ee.length)return ee;const ue=new Array(ee.length);for(let ne=0;ne<ee.length;ne++){const De=W[ne],he=ee[ne];if(De.type!==he.type){ue[ne]=he;continue}if(he.type==="pie"){const An=Z?.pieDataBySeriesIndex[ne]??null,dn=A(De,he,j,An);Z&&(Z.pieDataBySeriesIndex[ne]=dn.data),ue[ne]=dn;continue}if(mg(he.type)){ue[ne]=he;continue}const It=De.data,Ut=he.data,mn=He(It),Jt=He(Ut);if(mn!==Jt){ue[ne]=he;continue}if(Jt>F1){ue[ne]=he;continue}const sn=Z?.cartesianDataBySeriesIndex[ne]??null,Qt=T(It,Ut,mn,j,sn);if(!Qt){ue[ne]=he;continue}Z&&(Z.cartesianDataBySeriesIndex[ne]=Qt),ue[ne]=gg(he,Qt)}return ue},L=(W,ee,j)=>{let Z=h.xAxis.type==="log"?qa(W.from.xBaseDomain,W.to.xBaseDomain,ee):ga(W.from.xBaseDomain,W.to.xBaseDomain,ee);h.xAxis.type==="log"&&(Z=Hi(Z.min,Z.max,{base:h.xAxis.logBase??10,warn:!1}));const ue=Ui(Z,j),ne=new Map;for(const he of W.from.series[0]?h.yAxes:[]){const It=he.id,Ut=W.from.yBaseDomains.get(It)||{min:0,max:1},mn=W.to.yBaseDomains.get(It)||{min:0,max:1};if(he.type==="log"){const Jt=qa(Ut,mn,ee);ne.set(It,Hi(Jt.min,Jt.max,{base:he.logBase??10,warn:!1}))}else ne.set(It,ga(Ut,mn,ee))}const De=G(W.from.series,W.to.series,ee,null);return{xBaseDomain:Z,xVisibleDomain:{min:ue.min,max:ue.max},yBaseDomains:ne,series:De}},_=new Set,$=new Set,U=new Set;let E=new Array(t.series.length).fill(null),k=new Array(t.series.length).fill(null);const V=new Array(t.series.length).fill(null),Y=new Array(t.series.length).fill(null),q=new Array(t.series.length).fill(null);let X=h.series,K=h.series,te=new Map,D=null;const J=new Map,se=new Map;let re=!1,H=0,xe=null;function ge(W,ee){const j=ee?.dataXDomain??da(h,k);if(ee!=null&&ee.updateTransitionActive)return W==="paint"&&(D=null),j;const Z=yi(h.xAxis.min),ue=yi(h.xAxis.max),ne=Sw(h.autoScroll,Z,ue);if(W==="paint"){if(ne)return D=null,j;if(h.xAxis.type==="log"){const he=qm(j,D,h.xAxis.logBase??10,Gd);return D=he,he}const De=Cu(j,D,Gd);return D=De,De}return Fw(j,D,{skipSticky:ne})}const ve=(W,ee)=>{const j=W.yAxes.find(ne=>ne.id===ee)||W.yAxes[0];if((j.autoBounds??"visible")!=="visible")return!1;const Z=yi(j.min),ue=yi(j.max);return!(Z!==void 0&&ue!==void 0)},Ce=()=>{te.clear();const W=qt?.getRange()??null,ee=_d(W),j=X.length>0?X:h.series;let Z=null;if(!ee&&W){const ue=ge("read"),ne=Ui(ue,W);Z={min:ne.min,max:ne.max}}xe=Z;for(const ue of h.yAxes)ve(h,ue.id)&&(ee?te.set(ue.id,dp(j,ue.id,k)):te.set(ue.id,P1(K,ue.id,Z)))};let ze=[],Se=!1,we=null,de=null,Ae=!1,Ge=!1;const me=new Map;let Ne=new Array(h.series.length).fill("unknown");const ae=new Set,ie=new Map,Fe=Cx(),Ue=Bx(),Oe=xx(),lt=cx();let Me=u&&((a=h.tooltip)==null?void 0:a.show)!==!1?ff(u):null,je=u?mf(u):null,Ye=!1;const rt=W=>{Ye||(Ye=!0,console.warn(W))};let Nt=je?xf({setCountdown:W=>{je?.setCountdown(W)}}):null;const gt=()=>{Nt?.dispose(),Nt=null},ut=()=>je?(Nt||(Nt=xf({setCountdown:W=>{je?.setCountdown(W)}})),Nt):(gt(),null),zt=()=>{const W=ut();if(!W)return;const ee=g1(h.series,{onWarn:rt});W.setDesired(ee)},Je=HN(),At=Au,ct=bN();let le=Number.NEGATIVE_INFINITY,Ie=null;const Re=()=>{Ie!==null&&(clearTimeout(Ie),Ie=null)},pt=W=>{if(Ie!==null)return;const ee=Math.max(0,W);Ie=setTimeout(()=>{Ie=null,it()},ee)},$e=(W,ee,j,Z)=>{Me?.show(W,ee,j)},vt=()=>{Me?.hide()},Ve=()=>{gf(Je),vt()};((W,ee)=>{y?.update(W,ee)})(h.series,h.theme);let wt=ky(o),Xe="",ft="",xt=0,bt=0;const Ee=h.antialias===!1?1:xw,We=h.antialias===!1?1:bw,qe=ld(o,{targetFormat:s,sampleCount:Ee,pipelineCache:l}),Mt=Ee>1?ld(o,{targetFormat:s,sampleCount:1,pipelineCache:l}):null,Et=fl(o,{targetFormat:s,sampleCount:We,pipelineCache:l}),Ft=new Map,Ct=Hw(o,{targetFormat:s,sampleCount:We,pipelineCache:l});Ct.setVisible(!1);const Kt=Jw(o,{targetFormat:s,sampleCount:We,pipelineCache:l});Kt.setVisible(!1);const Zt=We>1?fl(o,{targetFormat:s,sampleCount:1,pipelineCache:l}):null,Ot=new Map,Gt=jd(o,{targetFormat:s,sampleCount:Ee,pipelineCache:l}),$t=Zd(o,{targetFormat:s,sampleCount:Ee,pipelineCache:l}),Sn=jd(o,{targetFormat:s,sampleCount:We,pipelineCache:l}),z=Zd(o,{targetFormat:s,sampleCount:We,pipelineCache:l}),Q=vw({device:o,targetFormat:s,pipelineCache:l,sampleCount:Ee}),ce=zc(e,h),ye=Br(e.canvas)?oN(e.canvas,ce):null;let Ke=ZN(),Te=null,be;const Qe=a1();let dt=null;const at=(W,ee)=>{const j=r1(W);o1(Te,be,j,ee)&&(Te=j,be=ee,Qe.emit(Te,be))},it=()=>{var W;(W=n?.onRequestRender)==null||W.call(n)},_e=W=>_d(W),et=()=>{we!==null&&(cancelAnimationFrame(we),we=null),de!==null&&(clearTimeout(de),de=null),Se=!1},oe=_y(()=>({pendingAppendByIndex:me,appendedGpuThisFrame:ae,zoomState:qt,currentOptions:h,dataStore:wt,runtimeRawDataByIndex:E,runtimeRawBoundsByIndex:k,gpuSeriesKindByIndex:Ne,lastSetSeriesCache:ie,filterGapsCache:Oe,invalidateStackedMountainCache:()=>Rr(Fe),invalidateStepExpandCache:()=>ra(Ue),lastSampledData:ze,warnedSamplingDefeatsFastPath:$,recomputeRuntimeBaseSeries:Oa,recomputeCachedVisibleYBoundsIfNeeded:Ce,ensureMutableRuntimeColumns:Ap,isOwnedMutableColumns:Ru,brandOwnedColumns:du,computeBaseXDomain:da,computeVisibleXDomain:Ui,isFullSpanZoomRange:_e,computeEffectiveZoomSpanConstraints:ws,extendBoundsWithCartesianData:A1,extendBoundsWithOHLCDataPoints:Bl,canRangedAppendLine:Ey,isGpuDecimationEligible:Da,normalizeMaxPoints:vi,planMaxPointsWindow:xi,getPointCount:He,getX:Pe,getY:yt,getSize:Cn,createRingXYColumns:va,appendIntoRingXY:_f,dropPrefixXY:Yf,createStagingRingView:zh,isRingXYColumns:gn,isStagingRingView:vn,demoteStagingViewAfterRebindFailure:ig,computeRawBoundsFromCartesianData:En,get runtimeBaseSeries(){return X},set runtimeBaseSeries(W){X=W},get renderSeries(){return K},set renderSeries(W){K=W},get pendingZoomSourceKind(){return Ua},set pendingZoomSourceKind(W){Ua=W}})),fe=W=>{if(M)return;const ee=W?.requestRenderAfter??!0,j=oe(),Z=qt?.getRange()??null,ue=_e(Z),ne=Z!=null&&!ue;let De=!1;Ae?(Ae=!1,!Z||ue?(K=X,Ce()):Kr(),De=!0):j&&ne&&(Ae=!1,Kr(),De=!0),(j||De)&&ee&&it()},ot=W=>{M||Se&&!(W!=null&&W.immediate)||(we!==null&&(cancelAnimationFrame(we),we=null),de!==null&&(clearTimeout(de),de=null),Se=!0,we=requestAnimationFrame(()=>{if(we=null,M){et();return}de!==null&&(clearTimeout(de),de=null),Se=!1,fe()}),de=(typeof self<"u"?self:window).setTimeout(()=>{if(M){et();return}Se&&(we!==null&&(cancelAnimationFrame(we),we=null),Se=!1,de=null,fe())},16))},Le=()=>{if(M)return;const W={zoomResampleDue:Ae};ng(tg(),W,ot),Ae=W.zoomResampleDue},St=(W,ee)=>{const j=W.clientWidth,Z=W.clientHeight;if(!(j>0)||!(Z>0))return null;const ue=j-ee.left-ee.right,ne=Z-ee.top-ee.bottom;return!(ue>0)||!(ne>0)?null:{plotWidthCss:ue,plotHeightCss:ne}},mt=(W,ee)=>{const j=e.canvas;if(!j)return null;const Z=St(j,W);if(!Z)return null;const ue=Pi(h.xAxis).domain(ee.xDomain.min,ee.xDomain.max).range(0,Z.plotWidthCss),ne=new Map;for(const[De,he]of ee.yDomains){const It=h.yAxes.find(Ut=>Ut.id===De)??h.yAxes[0];ne.set(De,Pi(It).domain(he.min,he.max).range(Z.plotHeightCss,0))}return{xScale:ue,yScales:ne,plotWidthCss:Z.plotWidthCss,plotHeightCss:Z.plotHeightCss}},tt=(W,ee,j,Z)=>{var ue,ne;const De=h.series[W],{x:he,y:It}=Im(j);if(De?.type==="band"){const Jt=un(De.data,ee),sn=Jt&&Number.isFinite(Jt.y1)?Jt.y1:void 0,Qt=Jt&&Number.isFinite(Jt.y)?Jt.y:It,An=sn!==void 0&&Number.isFinite(Qt)?(Qt+sn)/2:void 0,dn=sn!==void 0&&Number.isFinite(Qt)?Math.abs(sn-Qt):void 0;return{seriesName:De?.name??"",seriesIndex:W,dataIndex:ee,value:[he,Qt],color:De?.color??"#888",...sn!==void 0?{y1:sn}:{},...An!==void 0?{yMid:An}:{},...dn!==void 0?{yRange:dn}:{}}}if(De?.type==="errorBar"){const Jt=zn(De.data,ee),sn=Jt&&Number.isFinite(Jt.y)?Jt.y:It,Qt=Jt&&Number.isFinite(Jt.high)?Jt.high:void 0,An=Jt&&Number.isFinite(Jt.low)?Jt.low:void 0,dn=Qt!==void 0&&Number.isFinite(sn)?Qt-sn:void 0,Tn=An!==void 0&&Number.isFinite(sn)?sn-An:void 0;return{seriesName:De?.name??"",seriesIndex:W,dataIndex:ee,value:[Jt&&Number.isFinite(Jt.x)?Jt.x:he,sn],color:((ue=De.itemStyle)==null?void 0:ue.color)??De.color??"#888",...Qt!==void 0?{high:Qt}:{},...An!==void 0?{low:An}:{},...dn!==void 0?{yErrorHigh:dn}:{},...Tn!==void 0?{yErrorLow:Tn}:{}}}if(De?.type==="impulse"){const Jt=typeof De.baseline=="number"&&Number.isFinite(De.baseline)?De.baseline:0;return{seriesName:De?.name??"",seriesIndex:W,dataIndex:ee,value:[he,It],color:((ne=De.lineStyle)==null?void 0:ne.color)??De.color??"#888",baseline:Jt}}const Ut=Z?.stack??(typeof De?.stack=="string"?De.stack:void 0),mn=Z?.stackTotal;return{seriesName:De?.name??"",seriesIndex:W,dataIndex:ee,value:[he,It],color:De?.color??"#888",...Ut!=null&&Ut!==""?{stack:Ut}:{},...typeof mn=="number"&&Number.isFinite(mn)?{stackTotal:mn}:{}}},Tt=(W,ee,j)=>{var Z;const ue=h.series[W],ne=Number.isFinite(j.high)&&Number.isFinite(j.y)?j.high-j.y:void 0,De=Number.isFinite(j.low)&&Number.isFinite(j.y)?j.y-j.low:void 0,he=ue&&ue.type==="errorBar"?((Z=ue.itemStyle)==null?void 0:Z.color)??ue.color??"#888":ue?.color??"#888";return{seriesName:ue?.name??"",seriesIndex:W,dataIndex:ee,value:[j.x,j.y],color:he,high:j.high,low:j.low,...ne!==void 0?{yErrorHigh:ne}:{},...De!==void 0?{yErrorLow:De}:{}}},nn=(W,ee,j,Z)=>{for(let ue=W.length-1;ue>=0;ue--){const ne=W[ue];if(ne.type!=="errorBar"||ne.visible===!1)continue;const De=Z.yScales.get(ne.yAxis||"y")??Z.yScales.values().next().value;if(!De)continue;const he=Qm([{seriesIndex:ue,series:ne}],ee,j,Z.xScale,De,{width:Z.plotWidthCss,height:Z.plotHeightCss});if(he)return{params:Tt(he.seriesIndex,he.dataIndex,he.point),seriesIndex:he.seriesIndex}}return null},Yt=(W,ee,j)=>{var Z;const ue=h.series[W],ne=ue&&ue.type==="impulse"?((Z=ue.lineStyle)==null?void 0:Z.color)??ue.color??"#888":ue?.color??"#888";return{seriesName:ue?.name??"",seriesIndex:W,dataIndex:ee,value:[j.x,j.y],color:ne,baseline:j.baseline}},pe=(W,ee,j,Z)=>{for(let ue=W.length-1;ue>=0;ue--){const ne=W[ue];if(ne.type!=="impulse"||ne.visible===!1)continue;const De=Z.yScales.get(ne.yAxis||"y")??Z.yScales.values().next().value;if(!De)continue;const he=Jm([{seriesIndex:ue,series:ne}],ee,j,Z.xScale,De,{width:Z.plotWidthCss,height:Z.plotHeightCss});if(he)return{params:Yt(he.seriesIndex,he.dataIndex,{x:he.x,y:he.y,baseline:he.baseline}),seriesIndex:he.seriesIndex}}return null},nt=(W,ee,j)=>{const Z=h.series[W];return jN(j)?qn(j)?{seriesName:Z?.name??"",seriesIndex:W,dataIndex:ee,value:[j[0],j[1],j[2],j[3],j[4]],color:Z?.color??"#888"}:{seriesName:Z?.name??"",seriesIndex:W,dataIndex:ee,value:[j.timestamp,j.open,j.close,j.low,j.high],color:Z?.color??"#888"}:{seriesName:Z?.name??"",seriesIndex:W,dataIndex:ee,value:[0,0,0,0,0],color:Z?.color??"#888"}},st=(W,ee,j,Z,ue)=>{const ne=.5*Math.min(Z,ue);if(!(ne>0))return null;for(let De=W.length-1;De>=0;De--){const he=W[De];if(he.type!=="pie"||he.visible===!1)continue;const It=he,Ut=Bg(It.center,Z,ue),mn=Bm(It.radius,ne),Jt=uu(ee,j,{seriesIndex:De,series:It},Ut,mn);if(Jt)return Jt}return null},Vt=(W,ee,j,Z)=>{const ue=Z.xScale.invert(ee);if(!Number.isFinite(ue))return null;for(let ne=W.length-1;ne>=0;ne--){const De=W[ne];if(De.type!=="heatmap")continue;const he=De,It=Z.yScales.get(he.yAxis||"y")??Z.yScales.values().next().value;if(!It)continue;const Ut=It.invert(j),mn=EN(he,ne,ue,Ut);if(mn)return mn}return null},Fn=(W,ee,j,Z)=>{for(let ue=W.length-1;ue>=0;ue--){const ne=W[ue];if(!(ne.type==="candlestick"||ne.type==="ohlc")||ne.visible===!1)continue;const De=ne,he=typeof ne.yAxis=="string"&&ne.yAxis||(Z.yScales.has("price")?"price":"y"),It=Z.yScales.get(he)??Z.yScales.get("price")??Z.yScales.get("y")??Z.yScales.values().next().value;if(!It)continue;const Ut=su(De,De.data,Z.xScale,Z.plotWidthCss),mn=lu([De],ee,j,Z.xScale,It,Ut,{yHitMode:ne.type==="ohlc"?"lowHigh":"openClose"});if(mn)return{params:nt(ue,mn.dataIndex,mn.point),match:{point:mn.point,yAxisId:he},seriesIndex:ue}}return null},Zn=W=>{if(Ke=QN(W.x,W.y,W.gridX,W.gridY,W.isInGrid),W.isInGrid&&dt){const ee=dt.xScale.invert(W.gridX);at(Number.isFinite(ee)?ee:null,"mouse")}else W.isInGrid||at(null,"mouse");Ct.setVisible(W.isInGrid),it()},kn=W=>{Ke.source==="mouse"&&(Ke=JN(Ke),Ct.setVisible(!1),Ve(),at(null,"mouse"),it())};ye&&(ye.on("mousemove",Zn),ye.on("mouseleave",kn));let qt=null,Un=null,Ji=null,er=null,Ua;const Ga=new Set,Mp=(W,ee)=>{const j=Array.from(Ga);for(const Z of j)Z(W,ee)},Sp=W=>{var ee,j;const Z=(ee=W.dataZoom)==null?void 0:ee.find(It=>It?.type==="inside"),ue=(j=W.dataZoom)==null?void 0:j.find(It=>It?.type==="slider"),ne=Z??ue;if(!ne)return null;const De=Number.isFinite(ne.start)?ne.start:0,he=Number.isFinite(ne.end)?ne.end:100;return{start:De,end:he,hasInside:!!Z}},qr=W=>Math.min(100,Math.max(0,W)),Fp=W=>{let ee=null,j=null;const Z=W.dataZoom??[];for(const ue of Z)if(ue&&!(ue.type!=="inside"&&ue.type!=="slider")){if(Number.isFinite(ue.minSpan)){const ne=qr(ue.minSpan);ee=ee==null?ne:Math.max(ee,ne)}if(Number.isFinite(ue.maxSpan)){const ne=qr(ue.maxSpan);j=j==null?ne:Math.min(j,ne)}}return{minSpan:ee??void 0,maxSpan:j??void 0}},Cp=()=>{if(h.xAxis.type==="category")return null;let W=0;for(let j=0;j<h.series.length;j++){const Z=h.series[j];if(Z.type==="pie")continue;if(Z.type==="heatmap"){W=Math.max(W,Z.data.columns*Z.data.rows);continue}if(Z.type==="band"){const De=E[j]??Z.rawData??Z.data;W=Math.max(W,xn(De));continue}if(Z.type==="candlestick"||Z.type==="ohlc"){const De=E[j]??Z.rawData??Z.data;W=Math.max(W,De.length);continue}if(!Ki(Z)||Z.type!=="line"&&Z.type!=="area"&&Z.type!=="bar"&&Z.type!=="scatter")continue;const ue=E[j],ne=He(ue||(Z.rawData??Z.data));W=Math.max(W,ne)}if(W<2)return null;const ee=100/(W-1);return Number.isFinite(ee)?qr(ee):null},ws=()=>{const W=Fp(h),ee=Cp(),j=Number.isFinite(W.minSpan)?qr(W.minSpan):ee??.5,Z=Number.isFinite(W.maxSpan)?qr(W.maxSpan):100;return{minSpan:j,maxSpan:Z}},Ns=()=>{var W;const ee=Sp(h);if(!ee){Un?.dispose(),Un=null,Ji?.(),Ji=null,qt=null,er=null;return}if(qt){const j=ws(),Z=qt;(W=Z.setSpanConstraints)==null||W.call(Z,j.minSpan,j.maxSpan),(er==null||er.start!==ee.start||er.end!==ee.end)&&(qt.setRange(ee.start,ee.end),er={start:ee.start,end:ee.end})}else{const j=ws();qt=yN(ee.start,ee.end,j),er={start:ee.start,end:ee.end},Ji=qt.onChange(Z=>{Ge=!0,it(),Le();const ue=Ua;Mp({start:Z.start,end:Z.end},ue),Ua=void 0})}ee.hasInside&&ye?Un||(Un=fN(ye,qt),Un.enable()):(Un?.dispose(),Un=null)},ku=()=>{const W=h.series.length;E=new Array(W).fill(null),k=new Array(W).fill(null),me.clear(),ie.clear(),Oe.clear(),Rr(Fe),ra(Ue);for(let ee=0;ee<W;ee++){const j=h.series[ee];if(j.type==="pie")continue;if(j.type==="heatmap"){E[ee]=null,k[ee]=j.rawBounds??null;continue}if(j.type==="band"){const ue=j.rawData??j.data;E[ee]=ui(wa(ue)),k[ee]=j.rawBounds??jn(ue)??null;continue}if(j.type==="candlestick"||j.type==="ohlc"){const ue=j.rawData??j.data,ne=ue.length===0?[]:ue.slice();E[ee]=ne,k[ee]=j.rawBounds??null;continue}if(!Ki(j)){E[ee]=null,k[ee]=null;continue}if(j.type!=="line"&&j.type!=="area"&&j.type!=="bar"&&j.type!=="scatter"&&j.type!=="impulse"&&j.type!=="errorBar"){E[ee]=null,k[ee]=null;continue}if(j.type==="errorBar"){E[ee]=null,k[ee]=j.rawBounds??null;continue}const Z=j.rawData??j.data;if(E[ee]=Z,j.type==="impulse"){const ue=typeof j.baseline=="number"&&Number.isFinite(j.baseline)?j.baseline:0;k[ee]=j.rawBounds??Vr(Z,ue)}else k[ee]=j.rawBounds??En(Z)}},Ru=W=>W==null||typeof W!="object"||Array.isArray(W)||gn(W)?!1:W[cp]===!0,Ap=(W,ee)=>{const j=E[W];if(gn(j)||Ru(j))return j;if(vn(j)){const De=Vf(j);return E[W]=De,k[W]==null&&(k[W]=En(De)),De}const Z=ee,ue=j??Z.rawData??Z.data,ne=C1(ue);return E[W]=ne,k[W]==null&&(k[W]=Z.rawBounds??En(ue)),ne},Oa=()=>{X=zy(h.series,E,k)};function Ip(){const W=qt?.getRange()??null,ee=ge("read"),j=Ui(ee,W);if(_e(W)){K=X,Ce();return}const Z=new Array(X.length);for(let ue=0;ue<X.length;ue++){const ne=X[ue];if(ne.type==="pie"||ne.type==="heatmap"||ne.type==="pointCloud3d"||ne.type==="surface3d"){Z[ue]=ne;continue}if(ne.type==="errorBar"||ne.type==="impulse"){Z[ue]=ne;continue}if(ne.sampling==="none"&&ne.type!=="candlestick"&&ne.type!=="ohlc"){Z[ue]=ne;continue}const De=ze[ue];if(De&&j.min>=De.cachedRange.min&&j.max<=De.cachedRange.max){ne.type==="candlestick"||ne.type==="ohlc"?Z[ue]={...ne,data:il(De.data,j.min,j.max)}:ne.type==="band"?Z[ue]={...ne,data:Oo(De.data,j.min,j.max)}:Z[ue]={...ne,data:nl(De.data,j.min,j.max)};continue}ne.type==="candlestick"||ne.type==="ohlc"?Z[ue]={...ne,data:il(ne.data,j.min,j.max)}:ne.type==="band"?Z[ue]={...ne,data:Oo(ne.data,j.min,j.max)}:Z[ue]={...ne,data:nl(ne.data,j.min,j.max)}}K=Z,Ce()}function Kr(){const W=qt?.getRange()??null,ee=ge("read"),j=Ui(ee,W),Z=(j.max-j.min)*.1,ue=j.min-Z,ne=j.max+Z,De=Math.max(.001,Math.min(1,j.spanFraction)),he=new Array(X.length);for(let It=0;It<X.length;It++){const Ut=X[It];if(Ut.type==="pie"||Ut.type==="heatmap"){he[It]=Ut;continue}if(_e(W)){he[It]=Ut;continue}if(Ut.type==="candlestick"||Ut.type==="ohlc"||Ut.type==="line"||Ut.type==="area"||Ut.type==="bar"||Ut.type==="scatter"||Ut.type==="band"){const mn=Oy({series:Ut,rawSlot:E[It],bufferedMin:ue,bufferedMax:ne,visibleMin:j.min,visibleMax:j.max,spanFraction:De,sliceX:nl,sliceOHLC:il});he[It]=mn.series,mn.cacheEntry&&(ze[It]={data:mn.cacheEntry.data,cachedRange:mn.cacheEntry.cachedRange,timestamp:Date.now()});continue}he[It]=Ut}K=he,Ce()}ku(),Oa(),Ns(),Kr(),ze=new Array(h.series.length).fill(null);const tr=gw({device:o,targetFormat:s,pipelineCache:l,sampleCount:Ee});zd(tr,h.series);const fi=()=>{if(M)throw new Error("RenderCoordinator is disposed.")},Eu=()=>{if(B)try{P.cancel(B)}catch{}B=null,R=1,C=null,O()},Ms=W=>{var ee,j,Z;fi();const ue=qt?.getRange()??null,ne=(()=>{if(C&&B){try{P.update(performance.now())}catch{}return L(C,R,ue)}const Dt=da(h,k),Ht=Ui(Dt,ue),Wt=new Map;for(const rn of h.yAxes)Wt.set(rn.id,Rl(h,rn.id,k,te.get(rn.id)??null,xe));return{xBaseDomain:Dt,xVisibleDomain:{min:Ht.min,max:Ht.max},yBaseDomains:Wt,series:K}})();Eu();const De=h.series,he=Wm(De,W.series),It=vx(De,W.series);h=W,bt++,(he||It||De.length!==W.series.length)&&nf(ct),Tu(W.series.length);for(let Dt=0;Dt<W.series.length;Dt++){const Ht=W.series[Dt];if(Ht.type!=="heatmap"){V[Dt]=null,Y[Dt]=null,q[Dt]=null;continue}const Wt=Y[Dt];vy(Wt,Ht.data)&&(V[Dt]=null,q[Dt]=null,(ee=tr.getState().heatmapRenderers[Dt])==null||ee.resetRing()),Y[Dt]=Ht.data}for(let Dt=W.series.length;Dt<V.length;Dt++)V[Dt]=null,Y[Dt]=null,q[Dt]=null;if(he&&(X=W.series,K=W.series,Ne=new Array(W.series.length).fill("unknown"),ze=new Array(W.series.length).fill(null),Ae=!1,et(),ku()),te.clear(),xe=null,D=null,J.clear(),se.clear(),y?.update(W.series,W.theme),It)he?X=Gy(h.series,E,k):(Ne=new Array(W.series.length).fill("unknown"),ie.clear(),Oe.clear(),Rr(Fe),ra(Ue),ze=new Array(W.series.length).fill(null),Oa()),Ns(),Kr();else{const Dt=Nx(De,W.series);if(Dt)for(let Ht=0;Ht<W.series.length;Ht++){const Wt=W.series[Ht];if(Wt.type==="pie"||Wt.type==="heatmap")continue;const rn=Wt.rawBoundsMode,wn=Wt.rawBounds??null;if(rn==="data"||rn==="xDataYAxis"){const Gn=E[Ht];if(Gn!=null&&!(Wt.type==="candlestick"||Wt.type==="ohlc"))k[Ht]=En(Gn)??wn??null;else if(Wt.type==="candlestick"||Wt.type==="ohlc"){const hi=Gn??Wt.rawData??Wt.data;k[Ht]=Bl(null,hi)??wn??null}else k[Ht]=wn}else(rn==="synthetic"&&wn||wn)&&(k[Ht]=wn)}if(X=qc(W.series,X),K=qc(X,K),wx({prev:De,next:W.series,runtimeRawDataByIndex:E,runtimeRawBoundsByIndex:k})){const Ht=Wt=>Wt.map((rn,wn)=>{if(rn.type!=="impulse")return rn;const Gn=k[wn],hi=W.series[wn];return Gn?{...rn,rawBounds:Gn,baseline:hi?.baseline??0}:rn});X=Ht(X),K=Ht(K)}if(Dt){const Ht=Wt=>Wt.map((rn,wn)=>{if(rn.type==="pie"||rn.type==="heatmap")return rn;const Gn=k[wn];return Gn?{...rn,rawBounds:Gn}:rn});X=Ht(X),K=Ht(K)}Ns(),Ce()}{const Dt=Mx({series:W.series,runtimeRawDataByIndex:E,runtimeRawBoundsByIndex:k,extendBounds:Bl});Dt.didReplaceRef?(Oa(),Kr()):Dt.didMutate&&Ce()}{let Dt=!1;const Ht=h.series.slice();for(let Wt=0;Wt<Ht.length;Wt++){const rn=Ht[Wt];if(rn.type!=="heatmap")continue;const wn=rn,Gn=V[Wt];wn.zDomainExplicit&&(q[Wt]=null);const hi=wn.zDomainExplicit?null:q[Wt];!Gn&&!hi||(Dt=!0,Ht[Wt]=Du(wn,Gn??wn.data,hi),k[Wt]=Ht[Wt].rawBounds??null)}Dt&&(h={...h,series:Ht},X=X.map((Wt,rn)=>{var wn;return((wn=Ht[rn])==null?void 0:wn.type)==="heatmap"?Ht[rn]:Wt}),K=K.map((Wt,rn)=>{var wn;return((wn=Ht[rn])==null?void 0:wn.type)==="heatmap"?Ht[rn]:Wt}))}if(u){const Dt=((j=h.tooltip)==null?void 0:j.show)!==!1;Dt&&!Me&&(Me=ff(u),gf(Je)),!Dt&&Me&&Ve(),je||(je=mf(u)),as(h.series,{candlePrimary:!1,onWarn:rt})==null&&je.update({visible:!1,x:0,y:0,priceText:"",countdownText:null,background:"#000000",color:"#ffffff",side:"right"}),zt()}else Ve(),gt(),je&&(je.dispose(),je=null);const Ut=W.series.length;if(zd(tr,W.series),Ut<x)for(let Dt=Ut;Dt<x;Dt++)wt.removeSeries(Dt),ie.delete(Dt),Oe.delete(Dt),Ue.byIndex.delete(Dt);if(x=Ut,h.animation===!1&&g==="running"&&(N.cancelAll(),v=null,g="done",S=1),h.animation===!1){Eu(),it();return}const mn=qt?.getRange()??null,Jt=da(h,k),sn=Ui(Jt,mn),Qt=new Map;for(const Dt of h.yAxes)Qt.set(Dt.id,Rl(h,Dt.id,k,te.get(Dt.id)??null,xe));const An=K,dn=((Z=h.yAxes[0])==null?void 0:Z.id)??"y",Tn=ne.yBaseDomains.get(dn)??{min:0,max:1},Zr=Qt.get(dn)??{min:0,max:1},Wa=!Dc(ne.xBaseDomain,Jt)||!Dc(Tn,Zr);if(!(F&&(Wa||he))){it();return}const mi=R1(h.animation);if(!mi)return;C={from:{xBaseDomain:ne.xBaseDomain,xVisibleDomain:ne.xVisibleDomain,yBaseDomains:ne.yBaseDomains,series:ne.series},to:{xBaseDomain:Jt,xVisibleDomain:{min:sn.min,max:sn.max},yBaseDomains:Qt,series:An}},O();const Qr=mi.delayMs+mi.durationMs,La=Dt=>{const Ht=hn(Dt);if(!(Qr>0))return 1;const Wt=Ht*Qr;if(Wt<=mi.delayMs)return 0;if(!(mi.durationMs>0))return 1;const rn=(Wt-mi.delayMs)/mi.durationMs;return mi.easing(rn)};R=0;const pi=P.animate(0,1,Qr,La,Dt=>{M||B!==pi||(R=hn(Dt),R<1&&it())},()=>{M||B!==pi||(R=1,C=null,B=null,O())});B=pi,it()},Pp=W=>(fi(),!Number.isFinite(W)||W<0||W>=h.series.length?null:(me.size>0&&(et(),fe({requestRenderAfter:!1})),E[W]??null)),Bp=W=>(fi(),!Number.isFinite(W)||W<0||W>=h.series.length?null:(me.size>0&&(et(),fe({requestRenderAfter:!1})),k[W]??null)),Tu=W=>{for(;V.length<W;)V.push(null),Y.push(null),q.push(null);V.length>W&&(V.length=W,Y.length=W,q.length=W)},Du=(W,ee,j)=>{const Z=bu(ee,W.cellAnchor),ue=j?.zMin??W.zMin,ne=j?.zMax??W.zMax;return{...W,data:ee,rawBounds:Z,zMin:ue,zMax:ne>ue?ne:ue+1,cellCount:ee.columns*ee.rows,drawable:ee.columns>=1&&ee.rows>=1&&W.visible!==!1}},kp=(W,ee)=>{const j=Z=>{if(W<0||W>=Z.length)return Z;const ue=Z.slice();return ue[W]=ee,ue};h={...h,series:j(h.series)},X=j(X),K=j(K),k[W]=ee.rawBounds??null};return{setOptions:Ms,appendData:(W,ee,j)=>{if(fi(),!Number.isFinite(W)||W<0||W>=h.series.length||!ee)return;const Z=h.series[W];if(Z.type==="pie"||Z.type==="heatmap"){_.has(W)||(_.add(W),console.warn(`RenderCoordinator.appendData(${W}, ...): ${Z.type} series are not supported by streaming append.`+(Z.type==="heatmap"?" Use chart.updateHeatmap(...) for replaceZ / appendColumns / appendRows.":"")));return}if(Z.type==="band"&&!wu(ee)){console.warn(`RenderCoordinator.appendData(${W}, ...): band series requires Xyy payloads ({x,y,y1}, [x,y,y1] tuples/objects, or interleaved stride-3). Skipping batch.`);return}if((Z.type==="candlestick"||Z.type==="ohlc"?ee.length:Z.type==="band"?xn(ee):He(ee))===0)return;const ue=vi(j?.maxPoints),ne={points:ee,...ue!=null?{maxPoints:ue}:{}},De=me.get(W);De?De.push(ne):me.set(W,[ne]),ot()},updateHeatmap:(W,ee)=>{if(fi(),!Number.isFinite(W)||W<0||W>=h.series.length)return!1;Tu(h.series.length);const j=h.series[W];if(!j||j.type!=="heatmap")return U.has(W)||(U.add(W),console.warn(`ChartGPU.updateHeatmap(${W}, ...): series is not heatmap (got ${j?.type??"missing"}).`)),!1;const Z=j;Y[W]==null&&(Y[W]=Z.data);const ue=V[W]??Z.data,ne=Sy(ue,ee);V[W]=ne.data,q[W]=Fy({zDomainExplicit:Z.zDomainExplicit===!0,seriesZMin:Z.zMin,seriesZMax:Z.zMax,prevOverride:q[W],result:ne,update:ee});const De=q[W],he=Du(Z,ne.data,De);kp(W,he);const It=tr.getState().heatmapRenderers[W];return It&&(ee.mode==="appendColumns"&&ee.scrollX!==!1&&ne.ringAdvanceCols===1&&!ne.dimsChanged&&It.hasZTexture()&&It.uploadColumnStrip(ee.z,1,ne.data.rows,ne.data.columns,ne.data.z)||It.resetRing()),D=null,J.clear(),se.clear(),te.clear(),xe=null,!0},getRuntimeSeriesData:Pp,getRuntimeSeriesBounds:Bp,getInteractionX:()=>Te,setInteractionX:(W,ee)=>{fi();const j=W!==null&&Number.isFinite(W)?W:null;Ke={...Ke,source:j===null?"mouse":"sync"},at(j,ee),j===null&&Ke.hasPointer===!1&&(Ct.setVisible(!1),Kt.setVisible(!1),vt()),it()},onInteractionXChange:W=>(fi(),Qe.add(W),()=>{Qe.remove(W)}),getZoomRange:()=>qt?.getRange()??null,setZoomRange:(W,ee)=>{fi(),qt&&qt.setRange(W,ee)},onZoomRangeChange:W=>(fi(),Ga.add(W),()=>{Ga.delete(W)}),render:()=>{var W,ee,j,Z,ue;if(fi(),!e.canvasContext||!e.canvas)return;(me.size>0||Ae)&&(et(),fe({requestRenderAfter:!1})),Ge&&(Ge=!1,Ip());const ne=h.series.some(Be=>Be.type!=="pie"),De=K;if(g!=="done"){const Be=k1(h.animation),ke=hg(De);if(bg(g,ke,!!Be,!1)==="running"&&g==="pending"&&Be){const Rt=Be.delayMs+Be.durationMs,Ze=fg(Be.delayMs,Be.durationMs,Be.easing);S=0,g="running",v=N.animate(0,1,Rt,Ze,ht=>{M||g!=="running"||(S=hn(ht),S<1&&it())},()=>{M||(g="done",S=1,v=null)})}N.update(performance.now())}C!==null&&B&&P.update(performance.now());const he=zc(e,h);ye?.updateGridArea(he);const It=qt?.getRange()??null,Ut=C?hn(R):1,mn=C?(()=>{const Be=C.from.xBaseDomain,ke=C.to.xBaseDomain;if(h.xAxis.type==="log"){const Rt=h.xAxis.logBase??10,Ze=qa(Be,ke,Ut);return Hi(Ze.min,Ze.max,{base:Rt,warn:!1})}return ga(Be,ke,Ut)})():da(h,k),Jt=ge("paint",{dataXDomain:mn,updateTransitionActive:!!(C&&Ut<1)}),sn=Ui(Jt,It),Qt=Ng(he),An=Pm(he),dn=Pi(h.xAxis).domain(sn.min,sn.max).range(Qt.left,Qt.right),Tn=new Map,Zr=new Map;re=!1;const Wa=performance.now(),mi=H>0?Math.max(0,Wa-H):16;H=Wa;const Qr=Cw(mi,120);for(const Be of h.yAxes){const ke=Be.id;let Rt;if(C&&Ut<1){const Ze=C.from.yBaseDomains.get(ke)??{min:0,max:1},ht=C.to.yBaseDomains.get(ke)??{min:0,max:1};let Bt;if(Be.type==="log"){const kt=Be.logBase??10,Lt=qa(Ze,ht,Ut);Bt=Hi(Lt.min,Lt.max,{base:kt,warn:!1})}else Bt=ga(Ze,ht,Ut);Rt=Wd({dataDomain:Bt,explicitMin:void 0,explicitMax:void 0,autoRange:Be.autoRange,growBy:Be.growBy,axisType:Be.type,logBase:Be.logBase,updateTransitionActive:!0,transitionDomain:Bt,sticky:J.get(ke)??null,animatedDisplay:se.get(ke)??null}).domain,J.delete(ke),se.delete(ke)}else{const Ze=Rl(h,ke,k,te.get(ke)??null,xe),ht=yi(Be.min),Bt=yi(Be.max),kt=Wd({dataDomain:Ze,explicitMin:ht,explicitMax:Bt,autoRange:Be.autoRange,growBy:Be.growBy,axisType:Be.type,logBase:Be.logBase,updateTransitionActive:!1,sticky:J.get(ke)??null,animatedDisplay:se.get(ke)??null,animatedAlpha:Qr});Rt=kt.domain,kt.nextSticky?J.set(ke,kt.nextSticky):J.delete(ke),kt.nextAnimatedDisplay?se.set(ke,kt.nextAnimatedDisplay):se.delete(ke),kt.needsFrame&&(re=!0)}Zr.set(ke,Rt),Tn.set(ke,Pi(Be).domain(Rt.min,Rt.max).range(Qt.bottom,Qt.top))}const La=Tn.values().next().value,pi=e.canvas,Dt=Yy(pi,e.devicePixelRatio??(typeof window<"u"?window.devicePixelRatio:1)),Ht=Dt.width,Wt=Dt.height,rn=Ht>0?ti(Qt.left,Ht):0,wn=Ht>0?ti(Qt.right,Ht):0,Gn=Wt>0?ci(Qt.top,Wt):0,hi=Wt>0?ci(Qt.bottom,Wt):0,zu=Math.max(0,wn-rn),Uu=Math.max(0,hi-Gn),Rp=ne?h.annotations??[]:[],nr=Sx({annotations:Rp,xScale:dn,yScales:Tn,plotBounds:{leftCss:rn,rightCss:wn,topCss:Gn,bottomCss:hi,widthCss:zu,heightCss:Uu},canvasCssWidth:Ht,canvasCssHeight:Wt,theme:h.theme}),Gu=nr.linesBelow;let Ss=nr.linesAbove;if(ne){const Be=as(h.series,{candlePrimary:!1,onWarn:rt});if(Be!=null){const ke=h.series[Be];if(ke.type==="candlestick"||ke.type==="ohlc"){const Rt=ke,Ze=Rt.priceLabel;if(Ze!=null&&Ze.show&&Ze.showLine){const ht=Rt.yAxis,Bt=Tn.get(ht);if(Bt){const kt=E[Be],Lt=op({seriesIndex:Be,yAxisId:ht,raw:kt,upColor:Rt.itemStyle.upColor,downColor:Rt.itemStyle.downColor,intervalMs:Ze.intervalMs}),en=w1({last:Lt,outOfDomain:Ze.outOfDomain,yScale:Bt,canvasCssHeight:Wt,lineWidth:Ze.lineWidth,lineColor:Ze.lineColor});en.length>0&&(Ss=[...nr.linesAbove,...en])}}}}}const Fs=Gu.length,Cs=Ss.length,As=nr.markersBelow.length,Is=nr.markersAbove.length,Ep=Ql(e.canvas),Ps=Math.abs(sn.max-sn.min);let Ri=El,Yn=[];if(h.xAxis.type==="time"){const Be=Ug({axisMin:Ho(h.xAxis.min),axisMax:Ho(h.xAxis.max),xScale:dn,plotClipLeft:Qt.left,plotClipRight:Qt.right,canvasCssWidth:Ep,visibleRangeMs:Ps,measureCtx:b,measureCache:w??void 0,fontSize:h.theme.fontSize,fontFamily:h.theme.fontFamily||"sans-serif",tickFormatter:h.xAxis.tickFormatter});Ri=Be.tickCount,Yn=Be.tickValues}else if(h.xAxis.type==="log"){const Be=sn.min,ke=sn.max,Rt=h.xAxis.logBase??10,Ze=Xo(Be,ke,Rt);Yn=Ze.length>0?Ze:sg(Be,ke,Rt),Ri=Math.max(1,Yn.length)}else if(h.xAxis.type==="category"){const Be=sn.min,ke=sn.max,Rt=h.xAxis.tickCount??Ri;Yn=Yo(Be,ke,Rt),Ri=Math.max(1,Yn.length)}else{const Be=sn.min,ke=sn.max,Rt=h.xAxis.tickCount??Ri;Yn=$o(Be,ke,Rt),Ri=Math.max(1,Yn.length)}const xr=new Map;for(const Be of h.yAxes){const ke=Be.id,Rt=Zr.get(ke);Rt&&(Be.type==="log"?xr.set(ke,Xo(Rt.min,Rt.max,Be.logBase??10)):xr.set(ke,$o(Rt.min,Rt.max,Be.tickCount??El)))}const an=mt(he,{xDomain:{min:sn.min,max:sn.max},yDomains:Zr});dt=an;const Vn=C&&Ut<1?G(C.from.series,C.to.series,Ut,I):K;if(C&&Ut<1){ie.clear(),Oe.clear(),Rr(Fe),ra(Ue);const Be=tr.getState(),ke=Be.areaRenderers;for(let Pt=0;Pt<ke.length;Pt++)ke[Pt].invalidateGeometry();const Rt=Be.lineRenderers;for(let Pt=0;Pt<Rt.length;Pt++)Rt[Pt].invalidateGeometry();Be.barRenderer.invalidateGeometry();const Ze=Be.scatterRenderers;for(let Pt=0;Pt<Ze.length;Pt++)Ze[Pt].invalidateGeometry();const ht=Be.candlestickRenderers;for(let Pt=0;Pt<ht.length;Pt++)ht[Pt].invalidateGeometry();const Bt=Be.ohlcRenderers;for(let Pt=0;Pt<Bt.length;Pt++)Bt[Pt].invalidateGeometry();const kt=Be.bandRenderers;for(let Pt=0;Pt<kt.length;Pt++)kt[Pt].invalidateGeometry();const Lt=Be.errorBarRenderers;for(let Pt=0;Pt<Lt.length;Pt++)Lt[Pt].invalidateGeometry();const en=Be.impulseRenderers;for(let Pt=0;Pt<en.length;Pt++)en[Pt].invalidateGeometry()}Ke.source==="mouse"&&Ke.hasPointer&&Ke.isInGrid&&an&&at(t1(Ke.gridX,an.xScale),"mouse");const Tp=an?{xScale:an.xScale,yScale:an.yScales.values().next().value??an.xScale,plotWidthCss:an.plotWidthCss,plotHeightCss:an.plotHeightCss}:null,on=i1(Ke,Te,Tp,{left:he.left,top:he.top,width:Math.max(0,he.canvasWidth/Math.max(1e-6,he.devicePixelRatio||1)-he.left-he.right),height:Math.max(0,he.canvasHeight/Math.max(1e-6,he.devicePixelRatio||1)-he.top-he.bottom)});let Jr,Ou=!1;const Wu=on.hasPointer&&on.isInGrid&&an!=null,Bs=Wu&&on.source==="mouse";if(Bs&&an){const Be=performance.now(),ke=an,Rt=NN({state:ct,nowMs:Be,gridX:on.gridX,gridY:on.gridY,options:Iu,findNearest:()=>Qo(Vn,on.gridX,on.gridY,ke.xScale,ke.yScales.values().next().value,void 0,ke.yScales)});Jr=Rt.match,Ou=Rt.recomputed,Rt.scheduleFollowupMs==null?Re():pt(Rt.scheduleFollowupMs)}else Wu?Jr=null:(Jr=null,nf(ct),Re());gx({gridRenderer:qe,gridRendererSS1:Mt,xAxisRenderer:Et,yAxisRenderers:Ft,crosshairRenderer:Ct,highlightRenderer:Kt},{currentOptions:h,xScale:dn,yScales:Tn,gridArea:he,xTickCount:Ri,xTickValues:Yn,yTickValuesByAxis:xr,hasCartesianSeries:ne,effectivePointer:on,interactionScales:an,seriesForRender:Vn,withAlpha:Uc,nearestMatch:Jr,overlayPrepareMemo:lt});const Lu=on.hasPointer&&on.isInGrid&&((W=h.tooltip)==null?void 0:W.show)!==!1;let ks=!0;if(Lu)if(Bs)ks=Ou;else{const Be=performance.now(),ke=MN(le,Be,At);le=ke.nextLastSyncMs,ks=ke.allowed,ke.scheduleFollowupMs!=null?pt(ke.scheduleFollowupMs):Re()}else Bs||Re();if(Lu){if(ks){const Be=e.canvas;if(an&&Be&&Br(Be)){const ke=(ee=h.tooltip)==null?void 0:ee.formatter,Rt=((j=h.tooltip)==null?void 0:j.trigger)??"item",Ze=Be.offsetLeft+on.x,ht=Be.offsetTop+on.y;if(on.source==="sync"){const Bt=tf(Vn,on.gridX,an.xScale);if(Bt.length===0)Ve();else if(Rt==="axis"){const kt=Bt.map(en=>tt(en.seriesIndex,en.dataIndex,en.point)),Lt=ke?ke(kt):ho(kt);Lt&&Jn(Je,Lt,Ze,ht)?(ei(Je,Lt,Ze,ht),$e(Ze,ht,Lt)):Lt||Ve()}else{const kt=Bt[0],Lt=tt(kt.seriesIndex,kt.dataIndex,kt.point),en=ke?ke(Lt):Di(Lt);en&&Jn(Je,en,Ze,ht)?(ei(Je,en,Ze,ht),$e(Ze,ht,en)):en||Ve()}}else if(Rt==="axis"){const Bt=st(Vn,on.gridX,on.gridY,an.plotWidthCss,an.plotHeightCss);if(Bt){const kt={seriesName:Bt.slice.name,seriesIndex:Bt.seriesIndex,dataIndex:Bt.dataIndex,value:[0,Bt.slice.value],color:Bt.slice.color},Lt=ke?ke([kt]):Di(kt);Lt&&Jn(Je,Lt,Ze,ht)?(ei(Je,Lt,Ze,ht),$e(Ze,ht,Lt)):Lt||Ve()}else{const kt=Fn(Vn,on.gridX,on.gridY,an),Lt=tf(Vn,on.gridX,an.xScale),en=Vt(Vn,on.gridX,on.gridY,an);if(Lt.length===0&&!kt)if(en){const Pt=ke?ke([en]):ho([en]);Pt&&Jn(Je,Pt,Ze,ht)?(ei(Je,Pt,Ze,ht),$e(Ze,ht,Pt)):Pt||Ve()}else Ve();else if(Lt.length===0){const Pt=[kt.params];en&&Pt.push(en);const On=ke?ke(Pt):ho(Pt);if(On){const Xt=kl(kt.match,an.xScale,an.yScales,he,Be),Pn=Xt?.x??Ze,ri=Xt?.y??ht;Jn(Je,On,Pn,ri)&&(ei(Je,On,Pn,ri),$e(Pn,ri,On))}else Ve()}else{const Pt=Lt.map(Xt=>tt(Xt.seriesIndex,Xt.dataIndex,Xt.point));kt&&Pt.push(kt.params),en&&Pt.push(en);const On=ke?ke(Pt):ho(Pt);if(On){let Xt=Ze,Pn=ht;if(kt){const ri=kl(kt.match,an.xScale,an.yScales,he,Be);ri&&(Xt=ri.x,Pn=ri.y)}Jn(Je,On,Xt,Pn)&&(ei(Je,On,Xt,Pn),$e(Xt,Pn,On))}else Ve()}}}else{const Bt=st(Vn,on.gridX,on.gridY,an.plotWidthCss,an.plotHeightCss);if(Bt){const kt={seriesName:Bt.slice.name,seriesIndex:Bt.seriesIndex,dataIndex:Bt.dataIndex,value:[0,Bt.slice.value],color:Bt.slice.color},Lt=ke?ke(kt):Di(kt);Lt&&Jn(Je,Lt,Ze,ht)?(ei(Je,Lt,Ze,ht),$e(Ze,ht,Lt)):Lt||Ve()}else{const kt=Fn(Vn,on.gridX,on.gridY,an);if(kt){const Xt=ke?ke(kt.params):Di(kt.params);if(Xt){const Pn=kl(kt.match,an.xScale,an.yScales,he,Be),ri=Pn?.x??Ze,zs=Pn?.y??ht;Jn(Je,Xt,ri,zs)&&(ei(Je,Xt,ri,zs),$e(ri,zs,Xt,kt.params))}else Ve();return}const Lt=nn(Vn,on.gridX,on.gridY,an);if(Lt){const Xt=ke?ke(Lt.params):Di(Lt.params);Xt&&Jn(Je,Xt,Ze,ht)?(ei(Je,Xt,Ze,ht),$e(Ze,ht,Xt,Lt.params)):Xt||Ve();return}const en=pe(Vn,on.gridX,on.gridY,an);if(en){const Xt=ke?ke(en.params):Di(en.params);Xt&&Jn(Je,Xt,Ze,ht)?(ei(Je,Xt,Ze,ht),$e(Ze,ht,Xt,en.params)):Xt||Ve();return}const Pt=Jr??null;if(Pt){const Xt=tt(Pt.seriesIndex,Pt.dataIndex,Pt.point,{stack:Pt.stack,stackTotal:Pt.stackTotal}),Pn=ke?ke(Xt):Di(Xt);Pn&&Jn(Je,Pn,Ze,ht)?(ei(Je,Pn,Ze,ht),$e(Ze,ht,Pn)):Pn||Ve();return}const On=Vt(Vn,on.gridX,on.gridY,an);if(On){const Xt=ke?ke(On):Di(On);Xt&&Jn(Je,Xt,Ze,ht)?(ei(Je,Xt,Ze,ht),$e(Ze,ht,Xt)):Xt||Ve()}else Ve()}}}else Ve()}}else Ve();const ea=an??(pi&&Br(pi)?St(pi,he):null),Dp=ea&&typeof ea.plotWidthCss=="number"&&typeof ea.plotHeightCss=="number"?.5*Math.min(ea.plotWidthCss,ea.plotHeightCss):0,Ln=tr.getState(),$n=Rx(Ln,{currentOptions:h,seriesForRender:Vn,xScale:dn,yScales:Tn,gridArea:he,dataStore:wt,appendedGpuThisFrame:ae,gpuSeriesKindByIndex:Ne,visibleXDomain:sn,introPhase:g,introProgress01:S,withAlpha:Uc,maxRadiusCss:Dp,lastSetSeriesCache:ie,filterGapsCache:Oe,stackedMountainCache:Fe,stepExpandCache:Ue});ae.clear();const{visibleBarSeriesConfigs:zp}=$n,Vu=g==="running"?hn(S):1,Up=Vu<1?B1(La,Qt,Vu):La;Ln.barRenderer.prepare(zp,dn,Up,he),ne?(Gt.prepare(he,Gu),Sn.prepare(he,Ss),$t.prepare({canvasWidth:he.canvasWidth,canvasHeight:he.canvasHeight,devicePixelRatio:he.devicePixelRatio,instances:nr.markersBelow}),z.prepare({canvasWidth:he.canvasWidth,canvasHeight:he.canvasHeight,devicePixelRatio:he.devicePixelRatio,instances:nr.markersAbove})):(Gt.prepare(he,[]),Sn.prepare(he,[]),$t.prepare({canvasWidth:he.canvasWidth,canvasHeight:he.canvasHeight,devicePixelRatio:he.devicePixelRatio,instances:[]}),z.prepare({canvasWidth:he.canvasWidth,canvasHeight:he.canvasHeight,devicePixelRatio:he.devicePixelRatio,instances:[]}));const Gp=zx(Ln,$n),Op=Ox(Ln,$n),Wp=Ux(Ln,$n),Rs=Vx({msaaSampleCount:Ee,hasDenseHairline:Gp,hasDenseScatter:Op,hasDenseArea:Wp}),{useDirectSwapchainResolve:Es,useSwapchainAsMainView:Lp,needResolveAndOverlay:Vp,needMainColor:_p}=Rs,Ts=Yx(Rs),_u=$x(Rs),Yp=Fs>0||As>0||Cs>0||Is>0,$p=on.hasPointer&&on.isInGrid,Ds=Ts&&Ee>1&&!Gx(Ln,$n)&&Mt!=null&&Zt!=null&&!Yp&&!$p;Q.ensureTextures(he.canvasWidth,he.canvasHeight,{needResolveAndOverlay:Vp&&!Ds,needMainColor:_p&&!Ds});const br=Q.getState(),Va=e.canvasContext.getCurrentTexture().createView(),vr=o.createCommandEncoder({label:"renderCoordinator/commandEncoder"}),_a=bh(h.theme.backgroundColor,{r:0,g:0,b:0,a:1});if(_x(Ln,Vn,vr),Ds){const Be=vr.beginRenderPass({label:"renderCoordinator/denseOnlyDirectSS1",colorAttachments:[{view:Va,clearValue:_a,loadOp:"clear",storeOp:"store"}]});Mt.render(Be),ad(Ln,{referenceLineRenderer:Gt,annotationMarkerRenderer:$t},{hasCartesianSeries:ne,gridArea:he,mainPass:Be,plotScissor:An,introPhase:g,introProgress01:S,referenceLineBelowCount:Fs,markerBelowCount:As},$n),td(Ln,{gridArea:he,densePass:Be,plotScissor:An,introPhase:g,introProgress01:S},$n),id(Ln,{gridArea:he,densePass:Be,plotScissor:An,introPhase:g,introProgress01:S},$n),nd(Ln,{gridArea:he,hairlinePass:Be,plotScissor:An,introPhase:g,introProgress01:S},$n);{const ke=h.theme.axisLineColor,Rt=h.theme.axisTickColor;Zt.prepare(h.xAxis,dn,"x",he,ke,Rt,Ri,Yn);for(const Ze of h.yAxes){const ht=Ze.id;let Bt=Ot.get(ht);Bt||(Bt=fl(o,{targetFormat:s,sampleCount:1,pipelineCache:l}),Ot.set(ht,Bt));const kt=Tn.get(ht)??Tn.values().next().value;if(!kt)continue;const Lt=xr.get(ht)??[],en=Lt.length>0?Lt.length:Ze.tickCount??El;Bt.prepare(Ze,kt,"y",he,ke,Rt,en,Lt)}}if(ne){Zt.render(Be);for(const ke of Ot.values())ke.render(Be)}Be.end()}else{const Be=vr.beginRenderPass({label:Es?"renderCoordinator/mainPassDirect":"renderCoordinator/mainPass",colorAttachments:[Lp?{view:Va,clearValue:_a,loadOp:"clear",storeOp:"store"}:{view:br.mainColorView,resolveTarget:Es?Va:br.mainResolveView,clearValue:_a,loadOp:"clear",storeOp:"discard"}]});if(qe&&qe.render(Be),ad(Ln,{referenceLineRenderer:Gt,annotationMarkerRenderer:$t},{hasCartesianSeries:ne,gridArea:he,mainPass:Be,plotScissor:An,introPhase:g,introProgress01:S,referenceLineBelowCount:Fs,markerBelowCount:As},$n),Es){if(rd({referenceLineRendererMsaa:Sn,annotationMarkerRendererMsaa:z},{hasCartesianSeries:ne,gridArea:he,overlayPass:Be,plotScissor:An,referenceLineAboveCount:Cs,markerAboveCount:Is}),Kt.render(Be),ne){Et.render(Be);for(const ke of Ft.values())ke.render(Be)}Ct.render(Be)}if(Be.end(),Ts||_u){if(Ts){const ke=vr.beginRenderPass({label:"renderCoordinator/denseHairlinePass",colorAttachments:[{view:br.mainResolveView,loadOp:"load",storeOp:"store"}]});td(Ln,{gridArea:he,densePass:ke,plotScissor:An,introPhase:g,introProgress01:S},$n),id(Ln,{gridArea:he,densePass:ke,plotScissor:An,introPhase:g,introProgress01:S},$n),nd(Ln,{gridArea:he,hairlinePass:ke,plotScissor:An,introPhase:g,introProgress01:S},$n),ke.end()}if(_u){const ke=vr.beginRenderPass({label:"renderCoordinator/annotationOverlayMsaaPass",colorAttachments:[{view:br.overlayMsaaView,resolveTarget:Va,clearValue:_a,loadOp:"clear",storeOp:"discard"}]});if(ke.setPipeline(br.overlayBlitPipeline),ke.setBindGroup(0,br.overlayBlitBindGroup),ke.draw(3),rd({referenceLineRendererMsaa:Sn,annotationMarkerRendererMsaa:z},{hasCartesianSeries:ne,gridArea:he,overlayPass:ke,plotScissor:An,referenceLineAboveCount:Cs,markerAboveCount:Is}),Kt.render(ke),ne){Et.render(ke);for(const Rt of Ft.values())Rt.render(ke)}Ct.render(ke),ke.end()}}}Cy(o,vr.finish()),F=!0;{let Be=M1>>>0;Be=os(Be,Yn.length);for(let Ze=0;Ze<Yn.length;Ze++)Be=yo(Be,Yn[Ze]);for(const Ze of h.yAxes){const ht=Ze.id,Bt=xr.get(ht)??[];Be=os(Be,Bt.length);for(let kt=0;kt<Bt.length;kt++)Be=yo(Be,Bt[kt]);Be=yo(Be,Ze.min??Number.NaN),Be=yo(Be,Ze.max??Number.NaN)}let ke=`${Qt.left},${Qt.right},${Qt.top},${Qt.bottom}|`;ke+=`${h.theme.fontSize}|${h.theme.textColor}|`,ke+=`${h.theme.fontFamily??""}|`,ke+=`epoch:${bt}|xr:${Ps}|xt:${h.xAxis.type??""}|`,ke+=`x:${h.xAxis.name??""}|`,ke+=`th:${Be>>>0}|`;for(const Ze of h.yAxes){const ht=Ze.id;ke+=`y:${ht}:${((Z=Ze.name)==null?void 0:Z.trim())??""}:${((ue=Ze.header)==null?void 0:ue.trim())??""}:${Ze.position??"left"}:`,ke+=`yt:${Ze.type??""};yb:${Ze.logBase??""};ar:${Ze.autoRange??""};`}let Rt=ke;{const Ze=dn.getDomain(),ht=dn.kind==="log"?dn.scale(Ze.min):dn.scale(0),Bt=dn.kind==="log"?dn.scale(Ze.max):dn.scale(1);Rt+=`xs:${ht},${Bt}|xk:${dn.kind}|xb:${dn.base??""}|`}for(const Ze of h.yAxes){const ht=Ze.id,Bt=Tn.get(ht);if(!Bt)continue;const kt=Bt.getDomain(),Lt=Bt.kind==="log"?Bt.scale(kt.min):Bt.scale(0),en=Bt.kind==="log"?Bt.scale(kt.max):Bt.scale(1);Rt+=`ya:${ht}:${Lt},${en}|`}if(Rt!==Xe){const Ze=performance.now();if(Iw({lastFullSignature:Xe,lastContentSignature:ft,nextFullSignature:Rt,nextContentSignature:ke,nowMs:Ze,lastUpdateMs:xt}).shouldUpdate){Xe=Rt,ft=ke,xt=Ze,$g(d,u,{gpuContext:e,currentOptions:h,xScale:dn,xTickValues:Yn,plotClipRect:Qt,visibleXRangeMs:Ps});const ht=e.canvas;if(ht){const Bt=Ql(ht),kt=bm(ht),Lt=ht.offsetLeft||0,en=ht.offsetTop||0;for(const Pt of h.yAxes){const On=Pt.id,Xt=Tn.get(On);Xt&&Xg({axisLabelOverlay:d,overlayContainer:u,yAxisConfig:Pt,yScale:Xt,plotClipRect:Qt,canvasCssWidth:Bt,canvasCssHeight:kt,offsetX:Lt,offsetY:en,theme:h.theme,yTickValues:xr.get(On)})}}}}}jg(m,u,{currentOptions:h,xScale:dn,yScales:Tn,canvasCssWidthForAnnotations:Ht,canvasCssHeightForAnnotations:Wt,plotLeftCss:rn,plotTopCss:Gn,plotWidthCss:zu,plotHeightCss:Uu,canvas:pi});{const Be=pi,ke=Be&&Br(Be)&&Be.offsetLeft||0,Rt=Be&&Br(Be)&&Be.offsetTop||0,Ze=b1({priceLabelUi:je,series:h.series,runtimeRawDataByIndex:E,yScales:Tn,yAxes:h.yAxes,plotClipRect:Qt,canvasCssWidth:Ht,canvasCssHeight:Wt,offsetX:ke,offsetY:Rt,onWarn:rt}),ht=ut();ht&&(ht.setDesired(Ze.countdownDesired),ht.setBarEndMs(Ze.barEndMs))}re&&!M&&it()},dispose:()=>{if(!M){M=!0;try{hm(o)}catch{}try{v&&N.cancel(v),N.cancelAll()}catch{}v=null,g="done",S=1;try{B&&P.cancel(B),P.cancelAll()}catch{}B=null,R=1,C=null,et(),Re(),Ae=!1,me.clear(),ie.clear(),Oe.clear(),Rr(Fe),ra(Ue),dx(lt),D=null,J.clear(),se.clear(),V.length=0,Y.length=0,q.length=0,Un?.dispose(),Un=null,Ji?.(),Ji=null,qt=null,er=null,Ga.clear(),ye?.dispose(),Ct.dispose(),Kt.dispose(),tr.dispose(),qe.dispose(),Mt?.dispose(),Et.dispose(),Zt?.dispose();for(const W of Ft.values())W.dispose();Ft.clear();for(const W of Ot.values())W.dispose();Ot.clear(),Gt.dispose(),Sn.dispose(),$t.dispose(),z.dispose(),Q.dispose(),wt.dispose(),Me?.dispose(),Me=null,gt(),je?.dispose(),je=null,y?.dispose(),d?.dispose(),m?.dispose()}}}}const fu=(e,t,n)=>Math.min(n,Math.max(t,e)),T1=e=>{let{start:t,end:n}=e;if(t>n){const i=t;t=n,n=i}return{start:fu(t,0,100),end:fu(n,0,100)}};function D1(e,t,n){const i=n?.height,r=n?.marginTop,a=n?.zIndex??4,o=n?.showPreview??!1,s=document.createElement("div");s.style.display="block",s.style.width="100%",s.style.height=`${i}px`,s.style.marginTop=`${r}px`,s.style.boxSizing="border-box",s.style.position="relative",s.style.zIndex=`${a}`,s.style.userSelect="none",s.style.touchAction="none";const l=document.createElement("div");l.style.position="relative",l.style.height="100%",l.style.width="100%",l.style.boxSizing="border-box",l.style.borderRadius="8px",l.style.borderStyle="solid",l.style.borderWidth="1px",l.style.overflow="hidden",s.appendChild(l);const c=document.createElement("div");c.style.position="absolute",c.style.inset="0",c.style.pointerEvents="none",c.style.opacity="0.4",c.style.display=o?"block":"none",l.appendChild(c);const f=document.createElement("div");f.style.position="absolute",f.style.top="0",f.style.bottom="0",f.style.left="0%",f.style.width="100%",f.style.boxSizing="border-box",f.style.cursor="grab",l.appendChild(f);const u=document.createElement("div");u.style.position="absolute",u.style.left="0",u.style.top="0",u.style.bottom="0",u.style.width="10px",u.style.cursor="ew-resize",f.appendChild(u);const d=document.createElement("div");d.style.position="absolute",d.style.right="0",d.style.top="0",d.style.bottom="0",d.style.width="10px",d.style.cursor="ew-resize",f.appendChild(d);const m=document.createElement("div");m.style.position="absolute",m.style.left="10px",m.style.right="10px",m.style.top="0",m.style.bottom="0",m.style.cursor="grab",f.appendChild(m),e.appendChild(s);let p=!1,y=null;const b=P=>{const B=T1(P),R=fu(B.end-B.start,0,100);f.style.left=`${B.start}%`,f.style.width=`${R}%`},w=()=>{const P=l.getBoundingClientRect().width;return Number.isFinite(P)&&P>0?P:null},M=P=>{const B=w();if(B===null)return null;const R=P/B*100;return Number.isFinite(R)?R:null},h=(P,B)=>{try{P.setPointerCapture(B)}catch{}},x=(P,B)=>{try{P.releasePointerCapture(B)}catch{}},g=(P,B)=>{if(p||P.button!==0)return;P.preventDefault(),y?.(),y=null;const R=P.clientX,C=t.getRange(),I=P.currentTarget instanceof Element?P.currentTarget:f;h(I,P.pointerId),B==="pan-window"&&(f.style.cursor="grabbing",m.style.cursor="grabbing");const O=L=>{if(p||L.pointerId!==P.pointerId)return;L.preventDefault();const _=M(L.clientX-R);if(_!==null)switch(B){case"left-handle":{const $=Math.min(C.end,C.start+_),U=t;U.setRangeAnchored?U.setRangeAnchored($,C.end,"end"):t.setRange($,C.end);return}case"right-handle":{const $=Math.max(C.start,C.end+_),U=t;U.setRangeAnchored?U.setRangeAnchored(C.start,$,"start"):t.setRange(C.start,$);return}case"pan-window":{t.setRange(C.start+_,C.end+_);return}}};let T=!1;const A=()=>{T||(T=!0,window.removeEventListener("pointermove",O),window.removeEventListener("pointerup",G),window.removeEventListener("pointercancel",G),B==="pan-window"&&(f.style.cursor="grab",m.style.cursor="grab"),x(I,P.pointerId),y===A&&(y=null))},G=L=>{L.pointerId===P.pointerId&&A()};y=A,window.addEventListener("pointermove",O,{passive:!1}),window.addEventListener("pointerup",G,{passive:!0}),window.addEventListener("pointercancel",G,{passive:!0})},S=P=>g(P,"left-handle"),N=P=>g(P,"right-handle"),v=P=>g(P,"pan-window");u.addEventListener("pointerdown",S,{passive:!1}),d.addEventListener("pointerdown",N,{passive:!1}),m.addEventListener("pointerdown",v,{passive:!1});const F=t.onChange(P=>{p||b(P)});return b(t.getRange()),{update:P=>{if(p)return;l.style.background=P.backgroundColor,l.style.borderColor=P.axisLineColor,c.style.background=P.gridLineColor,f.style.background=P.gridLineColor,f.style.border=`1px solid ${P.axisTickColor}`,f.style.borderRadius="8px",f.style.boxSizing="border-box";const B=`1px solid ${P.axisLineColor}`;u.style.background=P.axisTickColor,u.style.borderRight=B,d.style.background=P.axisTickColor,d.style.borderLeft=B,m.style.background="transparent",m.style.backgroundImage="linear-gradient(90deg, rgba(255,255,255,0.0) 0, rgba(255,255,255,0.0) 42%, rgba(255,255,255,0.18) 42%, rgba(255,255,255,0.18) 46%, rgba(255,255,255,0.0) 46%, rgba(255,255,255,0.0) 54%, rgba(255,255,255,0.18) 54%, rgba(255,255,255,0.18) 58%, rgba(255,255,255,0.0) 58%, rgba(255,255,255,0.0) 100%)",m.style.mixBlendMode="normal"},dispose:()=>{if(!p){p=!0,y?.(),y=null;try{F()}catch{}u.removeEventListener("pointerdown",S),d.removeEventListener("pointerdown",N),m.removeEventListener("pointerdown",v),s.remove()}}}}const Mf=.01,z1=(e,t)=>e<=Mf&&t>=100-Mf,U1=()=>typeof navigator<"u"&&navigator.maxTouchPoints>0;function G1(e,t,n){let i=!1;const r=U1(),a=document.createElement("button");a.setAttribute("data-chartgpu-zoom-reset",""),a.setAttribute("aria-label","Reset zoom"),a.type="button",a.style.position="absolute",a.style.top="8px",a.style.right="8px",a.style.zIndex="10",a.style.width="32px",a.style.height="32px",a.style.border="none",a.style.borderRadius="6px",a.style.cursor="pointer",a.style.display="none",a.style.alignItems="center",a.style.justifyContent="center",a.style.fontSize="16px",a.style.lineHeight="1",a.style.padding="0",a.style.touchAction="manipulation",a.textContent="↺";const o=f=>{a.style.backgroundColor=f.backgroundColor,a.style.opacity="0.8",a.style.color=f.textColor};o(n);const s=()=>{if(!r){a.style.display="none";return}const{start:f,end:u}=t.getRange();a.style.display=z1(f,u)?"none":"flex"};s();const l=()=>{i||t.setRange(0,100)};a.addEventListener("click",l);const c=t.onChange(()=>{i||s()});return e.appendChild(a),{update(f){i||o(f)},dispose(){if(!i){i=!0,a.removeEventListener("click",l);try{c()}catch{}a.remove()}}}}let Tl=null;async function O1(){return Tl||(Tl=(async()=>{if(typeof window>"u")return{supported:!1,reason:"Not running in a browser environment (window is undefined)."};if(typeof navigator>"u")return{supported:!1,reason:"Navigator is not available in this environment."};if(!navigator.gpu)return{supported:!1,reason:"WebGPU API (navigator.gpu) is not available. Your browser does not support WebGPU."};try{let e=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});return e||(e=await navigator.gpu.requestAdapter()),e?(e=null,{supported:!0}):{supported:!1,reason:"No compatible WebGPU adapter found. This may occur if: (1) no GPU is available, (2) GPU drivers are outdated or incompatible, (3) running in a VM or headless environment, or (4) WebGPU is disabled in browser settings."}}catch(e){let t="Failed to request WebGPU adapter.";return e instanceof DOMException?(t=`Failed to request WebGPU adapter: ${e.name}`,e.message&&(t+=` - ${e.message}`)):e instanceof Error?t=`Failed to request WebGPU adapter: ${e.message}`:t=`Failed to request WebGPU adapter: ${String(e)}`,{supported:!1,reason:t}}})(),Tl)}const To=new Set;let Sf=!1;function W1(){const e=[...To];for(const t of e)try{t.dispose()}catch{}}function L1(e){e.persisted||W1()}function Ff(){Sf||typeof window>"u"||typeof window.addEventListener!="function"||(Sf=!0,window.addEventListener("pagehide",L1))}const si=120,V1=1e3/60,_1=1.5,Y1=6,$1=500,X1=e=>Array.isArray(e),Yr=e=>Array.isArray(e),Cf=e=>X1(e)?{x:e[0],y:e[1]}:{x:e.x,y:e.y},Dl=e=>{const t=He(e);if(t===0)return{x:[],y:[]};const n=new Array(t),i=new Array(t),r=[];let a=!1;for(let o=0;o<t;o++){n[o]=Pe(e,o),i[o]=yt(e,o);const s=Cn(e,o);r[o]=s,s!==void 0&&(a=!0)}return a?{x:n,y:i,size:r}:{x:n,y:i}},Ur=e=>Yr(e)?e[0]:e.timestamp,Af=e=>Yr(e)?e[2]:e.close,H1=e=>{var t;return((t=e.dataZoom)==null?void 0:t.some(n=>n?.type==="slider"))??!1},j1=e=>{var t;return((t=e.dataZoom)==null?void 0:t.some(n=>n?.type==="inside"))??!1},zl=(e,t,n)=>Math.min(n,Math.max(t,e)),If=(e,t)=>{const n=He(t);if(n===0)return e;let i=e;if(!i)return En(t);let r=i.xMin,a=i.xMax,o=i.yMin,s=i.yMax;const l=typeof t=="object"&&t!==null&&!Array.isArray(t)&&"x"in t&&"y"in t,c=typeof t=="object"&&t!==null&&!Array.isArray(t)&&ArrayBuffer.isView(t);if(l){const f=t;for(let u=0;u<n;u++){const d=f.x[u],m=f.y[u];!Number.isFinite(d)||!Number.isFinite(m)||(d<r&&(r=d),d>a&&(a=d),m<o&&(o=m),m>s&&(s=m))}}else if(c){const f=t;for(let u=0;u<n;u++){const d=f[u*2],m=f[u*2+1];!Number.isFinite(d)||!Number.isFinite(m)||(d<r&&(r=d),d>a&&(a=d),m<o&&(o=m),m>s&&(s=m))}}else for(let f=0;f<n;f++){const u=Pe(t,f),d=yt(t,f);!Number.isFinite(u)||!Number.isFinite(d)||(u<r&&(r=u),u>a&&(a=u),d<o&&(o=d),d>s&&(s=d))}return r===a&&(a=r+1),o===s&&(s=o+1),{xMin:r,xMax:a,yMin:o,yMax:s}},Ul=(e,t)=>{if(t.length===0)return e;let n=e?.xMin??Number.POSITIVE_INFINITY,i=e?.xMax??Number.NEGATIVE_INFINITY,r=e?.yMin??Number.POSITIVE_INFINITY,a=e?.yMax??Number.NEGATIVE_INFINITY;for(let o=0;o<t.length;o++){const s=t[o],l=Ur(s),c=Yr(s)?s[3]:s.low,f=Yr(s)?s[4]:s.high;!Number.isFinite(l)||!Number.isFinite(c)||!Number.isFinite(f)||(l<n&&(n=l),l>i&&(i=l),c<r&&(r=c),f>a&&(a=f))}return!Number.isFinite(n)||!Number.isFinite(i)||!Number.isFinite(r)||!Number.isFinite(a)?e:(n===i&&(i=n+1),r===a&&(a=r+1),{xMin:n,xMax:i,yMin:r,yMax:a})},fa=(e,t)=>{let n=Number.POSITIVE_INFINITY,i=Number.NEGATIVE_INFINITY,r=Number.POSITIVE_INFINITY,a=Number.NEGATIVE_INFINITY;for(let o=0;o<e.length;o++){const s=e[o];if(s.type==="pie")continue;const l=t?.[o]??null;if(l){const u=l;if(Number.isFinite(u.xMin)&&Number.isFinite(u.xMax)&&Number.isFinite(u.yMin)&&Number.isFinite(u.yMax)){u.xMin<n&&(n=u.xMin),u.xMax>i&&(i=u.xMax),u.yMin<r&&(r=u.yMin),u.yMax>a&&(a=u.yMax);continue}}const c=s.rawBounds??null;if(c){const u=c;if(Number.isFinite(u.xMin)&&Number.isFinite(u.xMax)&&Number.isFinite(u.yMin)&&Number.isFinite(u.yMax)){u.xMin<n&&(n=u.xMin),u.xMax>i&&(i=u.xMax),u.yMin<r&&(r=u.yMin),u.yMax>a&&(a=u.yMax);continue}}if(s.type==="candlestick"||s.type==="ohlc"){const u=s.data;for(let d=0;d<u.length;d++){const m=u[d],p=Ur(m),y=Yr(m)?m[3]:m.low,b=Yr(m)?m[4]:m.high;!Number.isFinite(p)||!Number.isFinite(y)||!Number.isFinite(b)||(p<n&&(n=p),p>i&&(i=p),y<r&&(r=y),b>a&&(a=b))}continue}if(s.type==="band"){const u=jn(s.rawData??s.data);if(!u)continue;u.xMin<n&&(n=u.xMin),u.xMax>i&&(i=u.xMax),u.yMin<r&&(r=u.yMin),u.yMax>a&&(a=u.yMax);continue}if(s.type==="errorBar"){const u=s.direction==="horizontal"?"horizontal":"vertical",d=gi(s.rawData??s.data,u);if(!d)continue;d.xMin<n&&(n=d.xMin),d.xMax>i&&(i=d.xMax),d.yMin<r&&(r=d.yMin),d.yMax>a&&(a=d.yMax);continue}if(s.type==="impulse"){const u=typeof s.baseline=="number"&&Number.isFinite(s.baseline)?s.baseline:0,d=Vr(s.rawData??s.data,u);if(!d)continue;d.xMin<n&&(n=d.xMin),d.xMax>i&&(i=d.xMax),d.yMin<r&&(r=d.yMin),d.yMax>a&&(a=d.yMax);continue}const f=En(s.data);f&&(f.xMin<n&&(n=f.xMin),f.xMax>i&&(i=f.xMax),f.yMin<r&&(r=f.yMin),f.yMax>a&&(a=f.yMax))}return!Number.isFinite(n)||!Number.isFinite(i)||!Number.isFinite(r)||!Number.isFinite(a)?{xMin:0,xMax:1,yMin:0,yMax:1}:(n===i&&(i=n+1),r===a&&(a=r+1),{xMin:n,xMax:i,yMin:r,yMax:a})},lr=(e,t)=>{let n=e,i=t;if((!Number.isFinite(n)||!Number.isFinite(i))&&(n=0,i=1),n===i)i=n+1;else if(n>i){const r=n;n=i,i=r}return{min:n,max:i}},Ia=(e,t)=>{if(typeof e=="number")return Number.isFinite(e)?e:null;if(typeof e!="string")return null;const n=e.trim();if(n.length===0)return null;if(n.endsWith("%")){const r=Number.parseFloat(n.slice(0,-1));return Number.isFinite(r)?r/100*t:null}const i=Number.parseFloat(n);return Number.isFinite(i)?i:null},Pf=(e,t,n)=>{const i=e?.[0]??"50%",r=e?.[1]??"50%",a=Ia(i,t),o=Ia(r,n);return{x:Number.isFinite(a)?a:t*.5,y:Number.isFinite(o)?o:n*.5}},q1=e=>Array.isArray(e),Bf=(e,t)=>{if(e==null)return{inner:0,outer:t*.7};if(q1(e)){const r=Ia(e[0],t),a=Ia(e[1],t),o=Math.max(0,Number.isFinite(r)?r:0),s=Math.max(o,Number.isFinite(a)?a:t*.7);return{inner:o,outer:Math.min(t,s)}}const n=Ia(e,t),i=Math.max(0,Number.isFinite(n)?n:t*.7);return{inner:0,outer:Math.min(t,i)}};async function K1(e,t,n){var i;if(t.coordinateSystem==="cartesian3d"){const{createChartGPU3D:z}=await Xp(async()=>{const{createChartGPU3D:Q}=await import("./createChartGPU3D-BcKKfBzM-D-L5bsLu.js");return{createChartGPU3D:Q}},__vite__mapDeps([0,1,2]));return z(e,t,n,Q=>{To.add(Q),Ff()})}if(n){if(typeof navigator>"u"||!navigator.gpu)throw new Error("ChartGPU: Shared device mode requires WebGPU globals (navigator.gpu) to be available.")}else{const z=await O1();if(!z.supported){const Q=z.reason||"Unknown reason";throw new Error(`ChartGPU: WebGPU is not available.
Reason: ${Q}
Browser support: Chrome/Edge 113+, Safari 18+, Firefox not yet supported.
Resources:
  - MDN WebGPU API: https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API
  - Browser compatibility: https://caniuse.com/webgpu
  - WebGPU specification: https://www.w3.org/TR/webgpu/
  - Check your system: https://webgpureport.org/`)}}if(n!=null&&n.pipelineCache&&n.pipelineCache.device!==n.device)throw new Error("ChartGPU: pipelineCache.device must match the GPUDevice in the creation context. Create the pipeline cache with the same device: createPipelineCache(device).");const r=document.createElement("canvas");r.style.display="block",r.style.width="100%",r.style.height="100%",e.appendChild(r);const a=!!n;let o=!1,s=t.renderMode??"auto",l=!1,c=!1,f=null,u=null,d=null,m=null,p=null,y,b=!1,w=null,M=null,h=null,x=t,g=Mc(x);const S=(()=>{const z=t.devicePixelRatio;return typeof z=="number"&&Number.isFinite(z)&&z>0?z:null})();let N=x.series?x.series.slice():null,v=!1,F=0;const P=Symbol("chartgpu.hitTestOwned");let B=new Array(g.series.length).fill(null).map(()=>({x:[],y:[]})),R=new Array(g.series.length).fill(null),C=new Array(g.series.length).fill(null),I=new Array(g.series.length).fill(null),O=new Array(g.series.length).fill(null),T=null;const A=()=>{if(!u||!v)return;const z=g.series.length,Q=new Array(z),ce=new Array(z),ye=new Array(z),Ke=new Array(z).fill(null),Te=new Array(z);for(let be=0;be<z;be++){const Qe=g.series[be],dt=Qe.type==="pie"||Qe.type==="heatmap"?null:Qe.rawData??Qe.data;if(Qe.type==="pie"||Qe.type==="heatmap"){Q[be]={x:[],y:[]},ce[be]=Qe.type==="heatmap"?Qe.rawBounds??null:null,ye[be]=null,Ke[be]=null,Te[be]=null;continue}const at=u.getRuntimeSeriesData(be),it=u.getRuntimeSeriesBounds(be);if(at==null){if(Qe.type==="candlestick"||Qe.type==="ohlc"){const _e=Qe.data??[];Q[be]=_e.length===0?[]:_e.slice(),ce[be]=Qe.rawBounds??null}else if(Qe.type==="band"){const _e=Qe.data??{x:[],y:[],y1:[]};Q[be]=ui(wa(_e)),ce[be]=Qe.rawBounds??jn(_e)??null}else if(Qe.type==="errorBar"){const _e=Qe.data??{x:[],y:[],high:[],low:[]};Q[be]=Dr(_e);const et=Qe.direction==="horizontal"?"horizontal":"vertical";ce[be]=Qe.rawBounds??gi(_e,et)??null}else{const _e=Qe.data??[];Q[be]=Dl(_e),ce[be]=En(_e)}ye[be]=P,Te[be]=dt;continue}if(Qe.type==="candlestick"||Qe.type==="ohlc"){const _e=at;Q[be]=_e.length===0?[]:_e.slice()}else if(Qe.type==="band")Q[be]=ui(wa(at));else if(Qe.type==="errorBar")Q[be]=Dr(at);else if(gn(at)){const _e=at,et=_e.size!=null,oe=va(_e.capacity,et);for(let fe=0;fe<_e.count;fe++)if(oe.x[fe]=Pe(_e,fe),oe.y[fe]=yt(_e,fe),oe.size){const ot=Cn(_e,fe);oe.size[fe]=typeof ot=="number"&&Number.isFinite(ot)?ot:Number.NaN}oe.start=0,oe.count=_e.count,Q[be]=oe}else vn(at)?Q[be]=Vf(at):Q[be]=Dl(at);if(it)ce[be]=it;else if(Qe.type==="band")ce[be]=jn(Q[be])??Qe.rawBounds??null;else if(Qe.type==="errorBar"){const _e=Qe.direction==="horizontal"?"horizontal":"vertical";ce[be]=gi(Q[be],_e)??Qe.rawBounds??null}else Qe.type==="candlestick"||Qe.type==="ohlc"?ce[be]=Ul(null,Q[be])??Qe.rawBounds??null:ce[be]=En(Q[be]);ye[be]=P,Te[be]=dt,Ke[be]=Qe.rawBoundsMode??null}B=Q,R=ce,C=ye,I=Te,O=Ke,v=!1,T=null,_=fa(g.series,R),$=null},G=()=>{var z;if(v&&((z=g.tooltip)==null?void 0:z.show)!==!1&&u){A(),T=null;return}F++;const Q=g.series.length,ce=B,ye=R,Ke=C,Te=ce.length,be=new Array(Q),Qe=new Array(Q),dt=new Array(Q),at=new Array(Q),it=new Array(Q),_e=O,et=I;for(let oe=0;oe<Q;oe++){const fe=g.series[oe],ot=fe.rawBoundsMode??null;if(fe.type==="pie"||fe.type==="heatmap"){be[oe]={x:[],y:[]},Qe[oe]=fe.type==="heatmap"?fe.rawBounds??null:null,dt[oe]=null,at[oe]=null,it[oe]=null;continue}if(fe.type==="errorBar"){const pe=fe.rawData??fe.data,nt=fe.rawBounds??null,st=fe.direction==="horizontal"?"horizontal":"vertical",Vt=oe<Te?ce[oe]:null,Fn=oe<Te&&Ke[oe]===P,Zn=oe<Te&&et[oe]===pe,kn=Vt!=null&&typeof Vt=="object"&&!Array.isArray(Vt)&&"high"in Vt&&"low"in Vt,qt=Fn&&kn&&Zn&&!v,Un=oe<Te&&Ke[oe]===pe&&kn&&!v;if(qt||Un){be[oe]=ce[oe],dt[oe]=Fn?P:pe,it[oe]=pe,ot!=null&&_e[oe]!=null&&ot!==_e[oe]?Qe[oe]=gi(ce[oe],st)??nt??null:Qe[oe]=ye[oe]??nt??null,at[oe]=ot;continue}be[oe]=Dr(pe),Qe[oe]=nt??gi(pe,st)??null,dt[oe]=pe,it[oe]=pe,at[oe]=ot;continue}if(fe.type==="band"){const pe=fe.rawData??fe.data,nt=fe.rawBounds??null,st=oe<Te?ce[oe]:null,Vt=oe<Te&&Ke[oe]===P,Fn=oe<Te&&et[oe]===pe,Zn=st!=null&&typeof st=="object"&&!Array.isArray(st)&&"y1"in st,kn=Vt&&Zn&&Fn&&!v,qt=oe<Te&&Ke[oe]===pe&&Zn&&!v;if(kn||qt)be[oe]=ce[oe],dt[oe]=Vt?P:pe,it[oe]=pe,ot!=null&&_e[oe]!=null&&ot!==_e[oe]?Qe[oe]=jn(ui(ce[oe]))??nt??ye[oe]??null:Qe[oe]=ye[oe]??nt??null;else{const Un=wa(pe);be[oe]=ui(Un),Qe[oe]=nt??jn(pe)??null,dt[oe]=pe,it[oe]=pe}at[oe]=ot;continue}if(fe.type==="candlestick"||fe.type==="ohlc"){const pe=fe.rawData??fe.data,nt=fe.rawBounds??null;oe<Te&&Ke[oe]===pe&&ce[oe]!=null&&Array.isArray(ce[oe])?(be[oe]=ce[oe],Qe[oe]=ye[oe]??nt??null,dt[oe]=pe,it[oe]=pe):oe<Te&&Ke[oe]===P&&et[oe]===pe&&ce[oe]!=null&&Array.isArray(ce[oe])?(be[oe]=ce[oe],Qe[oe]=ye[oe]??nt??null,dt[oe]=P,it[oe]=pe):(be[oe]=pe.length===0?[]:pe.slice(),Qe[oe]=nt,dt[oe]=pe,it[oe]=pe),at[oe]=ot;continue}const Le=fe.rawData??fe.data,St=fe.rawBounds??null,mt=oe<Te?ce[oe]:null,tt=oe<Te&&Ke[oe]===P,Tt=oe<Te&&et[oe]===Le,nn=tt&&mt!=null&&!Array.isArray(mt)&&Tt&&!v,Yt=oe<Te&&Ke[oe]===Le&&ce[oe]!=null&&!Array.isArray(ce[oe])&&!v;nn||Yt?(be[oe]=ce[oe],dt[oe]=tt?P:Le,it[oe]=Le,ot!=null&&_e[oe]!=null&&ot!==_e[oe]?Qe[oe]=En(ce[oe])??St??ye[oe]??null:Qe[oe]=ye[oe]??St??null):(be[oe]=Dl(Le),Qe[oe]=St??En(Le),dt[oe]=Le,it[oe]=Le),at[oe]=ot}B=be,R=Qe,C=dt,I=it,O=at,T=null},L=()=>T||(T=g.series.map((z,Q)=>{if(z.type==="pie"||z.type==="heatmap")return z;if(z.type==="candlestick"||z.type==="ohlc")return{...z,data:B[Q]??z.data};if(z.type==="band"){const ye=B[Q];return ye!=null&&typeof ye=="object"&&!Array.isArray(ye)&&"y1"in ye?{...z,data:ye}:{...z,data:z.rawData??z.data}}if(z.type==="errorBar"){const ye=B[Q];return ye!=null&&typeof ye=="object"&&!Array.isArray(ye)&&"high"in ye&&"low"in ye?{...z,data:ye}:{...z,data:z.rawData??z.data}}const ce=B[Q];return{...z,data:ce}}),T);G();let _=fa(g.series,R),$=null;const U={click:new Set,mouseover:new Set,mouseout:new Set,crosshairMove:new Set,zoomRangeChange:new Set,deviceLost:new Set,dataAppend:new Set};let E=!1,k=null,V=null,Y=null;const q=new Set;let X=null,K=null,te=!0;const D=new Float64Array(si);let J=0,se=0,re=0,H=0,xe=0,ge=0;const ve=performance.now();let Ce=0,ze=0;const Se=new Set,we=()=>U.mouseover.size>0||U.mouseout.size>0,de=()=>U.click.size>0,Ae=()=>{X!==null&&(cancelAnimationFrame(X),X=null)},Ge=()=>{Ce=0,H=0,xe=0,ge=0,J=0,se=0},me=z=>{if(o||c||l)return;l=!0;const Q=performance.now();try{if(D[J]=Q,J=(J+1)%si,se<si&&se++,re++,z&&(Ce>0&&(Q-Ce>V1*_1?(H++,xe++,ge=Q):xe=0),Ce=Q),$e(!1),!u||!(f!=null&&f.device))return;if(te){te=!1;try{u.render()}catch{te=!0}}ze=performance.now()-Q;const ce=Ee();for(const ye of Se)try{ye(ce)}catch(Ke){console.error("Error in performance update callback:",Ke)}}finally{l=!1}},Ne=()=>{o||(te=!0,s!=="external"&&X===null&&(X=requestAnimationFrame(()=>{X=null,!o&&me(!0)})))},ae=()=>{if(m)try{m()}finally{m=null}},ie=()=>{if(p)try{p()}finally{p=null}},Fe=()=>{M?.dispose(),M=null},Ue=()=>{w?.remove(),w=null},Oe=()=>{Fe(),Ue()},lt=32,Me=8,je=lt+Me,Ye=()=>{if(w)return w;try{window.getComputedStyle(e).position==="static"&&(e.style.position="relative")}catch{}const z=document.createElement("div");return z.style.position="absolute",z.style.left="0",z.style.right="0",z.style.bottom="0",z.style.height=`${je}px`,z.style.paddingTop=`${Me}px`,z.style.boxSizing="border-box",z.style.pointerEvents="auto",z.style.zIndex="5",e.appendChild(z),w=z,z},rt=(z,Q)=>{const ce=z.end-z.start;return!Number.isFinite(ce)||ce===0?.5:zl((Q-z.start)/ce,0,1)},Nt=()=>({getRange:()=>u?.getZoomRange()??{start:0,end:100},setRange:(z,Q)=>{u?.setZoomRange(z,Q)},zoomIn:(z,Q)=>{if(!Number.isFinite(z)||!Number.isFinite(Q)||Q<=1)return;const ce=u?.getZoomRange();if(!ce)return;const ye=zl(z,0,100),Ke=rt(ce,ye),Te=(ce.end-ce.start)/Q,be=ye-Ke*Te;u?.setZoomRange(be,be+Te)},zoomOut:(z,Q)=>{if(!Number.isFinite(z)||!Number.isFinite(Q)||Q<=1)return;const ce=u?.getZoomRange();if(!ce)return;const ye=zl(z,0,100),Ke=rt(ce,ye),Te=(ce.end-ce.start)*Q,be=ye-Ke*Te;u?.setZoomRange(be,be+Te)},pan:z=>{if(!Number.isFinite(z))return;const Q=u?.getZoomRange();Q&&u?.setZoomRange(Q.start+z,Q.end+z)},onChange:z=>u?.onZoomRangeChange(z)??(()=>{})}),gt=()=>{if(!H1(x)){Oe();return}if(!u||!u.getZoomRange())return;const z=Ye();M||(M=D1(z,Nt(),{height:lt,marginTop:0})),M.update(g.theme)},ut=()=>{h?.dispose(),h=null},zt=()=>{if(!j1(x)){ut();return}u&&u.getZoomRange()&&(h?h.update(g.theme):h=G1(e,Nt(),g.theme))},Je={x:null,source:void 0},At={start:0,end:100,source:void 0,sourceKind:void 0},ct={seriesIndex:0,count:0,xExtent:{min:0,max:0}},le=()=>{ae(),!o&&u&&(m=u.onInteractionXChange((z,Q)=>{Je.x=z,Je.source=Q,qe("crosshairMove",Je)}))},Ie=()=>{ie(),!o&&u&&(p=u.onZoomRangeChange((z,Q)=>{const ce=b,ye=y;b=!1,y=void 0;const Ke=ye!==void 0?ye:void 0,Te=Q??(ce?"api":void 0);At.start=z.start,At.end=z.end,At.source=Ke,At.sourceKind=Te,qe("zoomRangeChange",At)}))},Re=()=>{if(o||!f||!f.initialized)return;const z=u?.getZoomRange()??null;ae(),ie(),Fe(),ut(),u?.dispose(),b=!1,y=void 0;const Q={onRequestRender:Ne,pipelineCache:n?.pipelineCache};u=E1(f,{...g,devicePixelRatio:S??void 0},Q),d=f.preferredFormat,le(),Ie(),z&&u.setZoomRange(z.start,z.end),gt(),zt()},pt=()=>S??((typeof window<"u"?window.devicePixelRatio:1)||1),$e=z=>{var Q;if(o)return;const ce=r.clientWidth,ye=r.clientHeight,Ke=pt();f&&f.setDevicePixelRatio(Ke);const Te=((Q=f?.device)==null?void 0:Q.limits.maxTextureDimension2D)??8192,be=Math.min(Te,Math.max(1,Math.round(ce*Ke))),Qe=Math.min(Te,Math.max(1,Math.round(ye*Ke))),dt=r.width!==be||r.height!==Qe;dt&&(r.width=be,r.height=Qe);const at=f?.device,it=f?.canvasContext,_e=f?.preferredFormat;let et=!1;at&&it&&_e&&(dt||!K||K.width!==r.width||K.height!==r.height||K.format!==_e)&&(it.configure({device:at,format:_e,alphaMode:"opaque"}),K={width:r.width,height:r.height,format:_e},et=!0,u&&d!==_e&&Re()),z&&(dt||et)&&Ne()},vt=()=>$e(!0),Ve=(z,Q,ce)=>{var ye;const Ke=((ye=g.yAxes[0])==null?void 0:ye.id)??"y";if(z===Ke)return Q;const Te=g.yAxes.find(it=>(it.id??"y")===z)??g.yAxes[0]??{type:"value"};let be=Number.POSITIVE_INFINITY,Qe=Number.NEGATIVE_INFINITY;const dt=L();for(let it=0;it<dt.length;it++){const _e=dt[it];if(_e.visible===!1||(_e.yAxis||"y")!==z)continue;const et=R[it]??_e.rawBounds??null;et&&(Number.isFinite(et.yMin)&&et.yMin<be&&(be=et.yMin),Number.isFinite(et.yMax)&&et.yMax>Qe&&(Qe=et.yMax))}(!Number.isFinite(be)||!Number.isFinite(Qe))&&(be=_.yMin,Qe=_.yMax),typeof Te.min=="number"&&Number.isFinite(Te.min)&&(be=Te.min),typeof Te.max=="number"&&Number.isFinite(Te.max)&&(Qe=Te.max);const at=lr(be,Qe);return Pi(Te).domain(at.min,at.max).range(ce,0)},wt=(z,Q,ce,ye,Ke,Te)=>{const be=L();for(let Qe=be.length-1;Qe>=0;Qe--){const dt=be[Qe];if(dt.type!=="errorBar"||dt.visible===!1)continue;const at=dt,it=at.yAxis||"y",_e=Ve(it,ye,Te),et=Qm([{seriesIndex:Qe,series:at}],z,Q,ce,_e,{width:Ke,height:Te});if(et)return{kind:"errorBar",seriesIndex:et.seriesIndex,dataIndex:et.dataIndex,point:et.point}}return null},Xe=(z,Q,ce,ye,Ke,Te)=>{const be=L();for(let Qe=be.length-1;Qe>=0;Qe--){const dt=be[Qe];if(dt.type!=="impulse"||dt.visible===!1)continue;const at=dt,it=at.yAxis||"y",_e=Ve(it,ye,Te),et=Jm([{seriesIndex:Qe,series:at}],z,Q,ce,_e,{width:Ke,height:Te});if(et)return{kind:"impulse",seriesIndex:et.seriesIndex,dataIndex:et.dataIndex,point:{x:et.x,y:et.y,baseline:et.baseline}}}return null},ft=z=>{var Q,ce;const ye=Ea(r,z.clientX,z.clientY);if(!ye)return{match:null,isInGrid:!1};const Ke=ye.x,Te=ye.y,be=g.grid.left,Qe=g.grid.top,dt=ye.layoutWidth-g.grid.left-g.grid.right,at=ye.layoutHeight-g.grid.top-g.grid.bottom;if(!(dt>0)||!(at>0))return{match:null,isInGrid:!1};const it=Ke-be,_e=Te-Qe;if(!(it>=0&&it<=dt&&_e>=0&&_e<=at))return{match:null,isInGrid:!1};const et=g.xAxis.min??_.xMin,oe=g.xAxis.max??_.xMax,fe=((Q=g.yAxes[0])==null?void 0:Q.min)??_.yMin,ot=((ce=g.yAxes[0])==null?void 0:ce.max)??_.yMax,Le=lr(et,oe),St=u?.getZoomRange()??null,mt=(()=>{if(!St)return Le;const pe=Le.max-Le.min;if(!Number.isFinite(pe)||pe===0)return Le;const nt=St.start,st=St.end,Vt=Le.min+nt/100*pe,Fn=Le.min+st/100*pe;return lr(Vt,Fn)})(),tt=lr(fe,ot);if(!($!==null&&$.rectWidthCss===ye.layoutWidth&&$.rectHeightCss===ye.layoutHeight&&$.plotWidthCss===dt&&$.plotHeightCss===at&&$.xDomainMin===mt.min&&$.xDomainMax===mt.max&&$.yDomainMin===tt.min&&$.yDomainMax===tt.max)){const pe=Pi(g.xAxis).domain(mt.min,mt.max).range(0,dt),nt=g.yAxes[0]??{type:"value"},st=Pi(nt).domain(tt.min,tt.max).range(at,0);$={rectWidthCss:ye.layoutWidth,rectHeightCss:ye.layoutHeight,plotWidthCss:dt,plotHeightCss:at,xDomainMin:mt.min,xDomainMax:mt.max,yDomainMin:tt.min,yDomainMax:tt.max,xScale:pe,yScale:st}}const Tt=$,nn=(()=>{const pe=.5*Math.min(dt,at);if(!(pe>0))return null;for(let nt=g.series.length-1;nt>=0;nt--){const st=g.series[nt];if(st.type!=="pie"||st.visible===!1)continue;const Vt=st,Fn=Pf(Vt.center,dt,at),Zn=Bf(Vt.radius,pe),kn=uu(it,_e,{seriesIndex:nt,series:Vt},Fn,Zn);if(!kn)continue;const qt=kn.slice.value;return{kind:"pie",seriesIndex:kn.seriesIndex,dataIndex:kn.dataIndex,sliceValue:typeof qt=="number"&&Number.isFinite(qt)?qt:0}}return null})();if(nn)return{match:nn,isInGrid:!0};for(let pe=g.series.length-1;pe>=0;pe--){const nt=g.series[pe];if(!(nt.type==="candlestick"||nt.type==="ohlc")||nt.visible===!1)continue;const st=nt,Vt=su(st,st.data,Tt.xScale,dt),Fn=lu([st],it,_e,Tt.xScale,Tt.yScale,Vt,{yHitMode:nt.type==="ohlc"?"lowHigh":"openClose"});if(Fn)return{match:{kind:nt.type==="ohlc"?"ohlc":"candlestick",seriesIndex:pe,dataIndex:Fn.dataIndex,point:Fn.point},isInGrid:!0}}{const pe=wt(it,_e,Tt.xScale,Tt.yScale,dt,at);if(pe)return{match:pe,isInGrid:!0}}{const pe=Xe(it,_e,Tt.xScale,Tt.yScale,dt,at);if(pe)return{match:pe,isInGrid:!0}}const Yt=Qo(L(),it,_e,Tt.xScale,Tt.yScale);return{match:Yt?{kind:"cartesian",match:Yt}:null,isInGrid:!0}},xt=()=>{if(se<2)return 0;const z=(J-se+si)%si;let Q=0;for(let ye=1;ye<se;ye++){const Ke=(z+ye-1)%si,Te=(z+ye)%si,be=D[Te]-D[Ke];Q+=be}const ce=Q/(se-1);return ce>0?1e3/ce:0},bt=()=>{if(se<2)return{min:0,max:0,avg:0,p50:0,p95:0,p99:0};const z=(J-se+si)%si,Q=new Array(se-1);let ce=Number.POSITIVE_INFINITY,ye=Number.NEGATIVE_INFINITY,Ke=0;for(let at=1;at<se;at++){const it=(z+at-1)%si,_e=(z+at)%si,et=D[_e]-D[it];Q[at-1]=et,et<ce&&(ce=et),et>ye&&(ye=et),Ke+=et}const Te=Ke/Q.length;Q.sort((at,it)=>at-it);const be=Math.floor(Q.length*.5),Qe=Math.floor(Q.length*.95),dt=Math.floor(Q.length*.99);return{min:ce,max:ye,avg:Te,p50:Q[be],p95:Q[Qe],p99:Q[dt]}},Ee=()=>{const z=xt(),Q=bt(),ce={enabled:!1,cpuTime:ze,gpuTime:0},ye={used:0,peak:0,allocated:0},Ke=s==="external"?{totalDrops:0,consecutiveDrops:0,lastDropTimestamp:0}:{totalDrops:H,consecutiveDrops:xe,lastDropTimestamp:ge},Te=performance.now()-ve;return{fps:z,frameTimeStats:Q,gpuTiming:ce,memory:ye,frameDrops:Ke,totalFrames:re,elapsedTime:Te}},We=(z,Q)=>{if(!z)return{seriesIndex:null,dataIndex:null,value:null,seriesName:null,event:Q};const ce=z.kind==="cartesian"?z.match.seriesIndex:z.seriesIndex,ye=z.kind==="cartesian"?z.match.dataIndex:z.dataIndex,Ke=g.series[ce],Te=Ke?.name??null,be=Te&&Te.trim().length>0?Te:null;if(z.kind==="pie")return{seriesIndex:ce,dataIndex:ye,value:[0,z.sliceValue],seriesName:be,event:Q};if(z.kind==="candlestick"||z.kind==="ohlc"){const at=Ur(z.point),it=Af(z.point);return{seriesIndex:ce,dataIndex:ye,value:[at,it],seriesName:be,event:Q}}if(z.kind==="errorBar")return{seriesIndex:ce,dataIndex:ye,value:[z.point.x,z.point.y],seriesName:be,event:Q};if(z.kind==="impulse")return{seriesIndex:ce,dataIndex:ye,value:[z.point.x,z.point.y],seriesName:be,event:Q};if(z.kind!=="cartesian")return{seriesIndex:ce,dataIndex:ye,value:null,seriesName:be,event:Q};const{x:Qe,y:dt}=Cf(z.match.point);return{seriesIndex:ce,dataIndex:ye,value:[Qe,dt],seriesName:be,event:Q}},qe=(z,Q)=>{if(!o)for(const ce of U[z])ce(Q)},Mt=(z,Q)=>{const ce=Y;if(Y=z,ce===null&&z===null)return;if(ce===null&&z!==null){qe("mouseover",We(z,Q));return}if(ce!==null&&z===null){qe("mouseout",We(ce,Q));return}if(ce===null||z===null)return;const ye=ce.kind==="cartesian"?ce.match.seriesIndex:ce.seriesIndex,Ke=ce.kind==="cartesian"?ce.match.dataIndex:ce.dataIndex,Te=z.kind==="cartesian"?z.match.seriesIndex:z.seriesIndex,be=z.kind==="cartesian"?z.match.dataIndex:z.dataIndex;ye===Te&&Ke===be||(qe("mouseout",We(ce,Q)),qe("mouseover",We(z,Q)))},Et=z=>{k&&z.isPrimary&&z.pointerId===k.pointerId&&(k=null)},Ft=z=>{if(o||!we())return;const{match:Q,isInGrid:ce}=ft(z);if(!ce){Mt(null,z);return}Mt(Q,z)},Ct=z=>{o||!we()&&!k||(Et(z),Mt(null,z))},Kt=z=>{o||!we()&&!k||(Et(z),Mt(null,z))},Zt=z=>{if(!o&&!(!we()&&!k&&V!==z.pointerId)){if(V===z.pointerId){V=null;return}Et(z),Mt(null,z)}},Ot=z=>{if(!o&&de()&&z.isPrimary&&!(z.pointerType==="mouse"&&z.button!==0)){k={pointerId:z.pointerId,startClientX:z.clientX,startClientY:z.clientY,startTimeMs:z.timeStamp};try{r.setPointerCapture(z.pointerId)}catch{}}},Gt=z=>{if(o||!de()||!z.isPrimary||!k||z.pointerId!==k.pointerId)return;const Q=z.timeStamp-k.startTimeMs,ce=z.clientX-k.startClientX,ye=z.clientY-k.startClientY,Ke=ce*ce+ye*ye;k=null;try{r.hasPointerCapture(z.pointerId)&&(V=z.pointerId,r.releasePointerCapture(z.pointerId))}catch{}const Te=Y1;if(!(Q<=$1&&Ke<=Te*Te))return;const{match:be}=ft(z);qe("click",We(be,z))};r.addEventListener("pointermove",Ft,{passive:!0}),r.addEventListener("pointerleave",Ct,{passive:!0}),r.addEventListener("pointercancel",Kt,{passive:!0}),r.addEventListener("lostpointercapture",Zt,{passive:!0}),r.addEventListener("pointerdown",Ot,{passive:!0}),r.addEventListener("pointerup",Gt,{passive:!0});const $t=()=>{if(!o){o=!0;try{Ae(),Oe(),ut(),ae(),ie(),u?.dispose(),u=null,d=null,f?.destroy()}finally{k=null,V=null,Y=null,$=null,b=!1,y=void 0,r.removeEventListener("pointermove",Ft),r.removeEventListener("pointerleave",Ct),r.removeEventListener("pointercancel",Kt),r.removeEventListener("lostpointercapture",Zt),r.removeEventListener("pointerdown",Ot),r.removeEventListener("pointerup",Gt),U.click.clear(),U.mouseover.clear(),U.mouseout.clear(),U.crosshairMove.clear(),U.zoomRangeChange.clear(),U.deviceLost.clear(),U.dataAppend.clear(),E=!1,f=null,r.remove(),To.delete(Sn)}}},Sn={get options(){return x},get disposed(){return o},getHitTestStoreRebuildCount(){return F},getHitTestSeriesPointCount(z){if(!Number.isFinite(z)||z<0||z>=B.length)return 0;const Q=B[z];return Q==null?0:gn(Q)?Q.count:Array.isArray(Q)?Q.length:typeof Q=="object"&&"x"in Q&&Array.isArray(Q.x)?Q.x.length:0},setOption(z){var Q;if(o)return;const ce=x,ye=N;x=z,g=Mc(z,{previousResolved:g,previousUserOptions:ce,lastUserSeriesElements:ye}),N=z.series?z.series.slice():null,u?.setOptions(g);const Ke=((Q=g.tooltip)==null?void 0:Q.show)!==!1;Ke?G():v=!0,_=fa(g.series,Ke?R:null),$=null,gt(),zt(),Ne()},appendData(z,Q,ce){var ye,Ke;if(o||!Number.isFinite(z)||z<0||z>=g.series.length)return;const Te=g.series[z];if(Te.type==="pie"||Te.type==="heatmap"){q.has(z)||(q.add(z),console.warn(`ChartGPU.appendData(${z}, ...): ${Te.type} series are not supported by streaming append. `+(Te.type==="heatmap"?"Use updateHeatmap(...) for replaceZ / appendColumns / appendRows (or equal-size setOption z replace).":"Use setOption(...) to replace pie data.")));return}let be=0;if(Te.type==="candlestick"||Te.type==="ohlc"){if(!Array.isArray(Q))return;be=Q.length}else if(Te.type==="band"){if(!wu(Q)){console.warn(`ChartGPU.appendData(${z}, ...): band series requires Xyy payloads ({x,y,y1}, [x,y,y1] tuples/objects, or interleaved stride-3). Skipping batch.`);return}be=xn(Q)}else if(Te.type==="errorBar"){if(!im(Q)){console.warn(`ChartGPU.appendData(${z}, ...): errorBar series requires HLC or relative-error payloads ({x,y,high,low}, {x,y,yError}, tuples/objects). Skipping batch.`);return}be=_n(Q)}else be=He(Q);if(be===0)return;const Qe=vi(ce?.maxPoints),dt=((ye=g.tooltip)==null?void 0:ye.show)!==!1;dt?v&&A():v=!0;const at=(()=>{if(!dt)return 0;const fe=B[z];return Te.type==="candlestick"||Te.type==="ohlc"?Array.isArray(fe)?fe.length:0:gn(fe)?fe.count:fe&&typeof fe=="object"&&"x"in fe&&Array.isArray(fe.x)?fe.x.length:0})(),it=((Ke=f?.device)==null?void 0:Ke.limits)??null,_e=B0(Qe,at,be,it);u?.appendData(z,Q,_e!=null?{maxPoints:_e}:void 0);let et=Number.POSITIVE_INFINITY,oe=Number.NEGATIVE_INFINITY;if(dt&&(Te.type==="candlestick"||Te.type==="ohlc")){const fe=B[z],ot=Array.isArray(fe)?fe:[],Le=Q;if(E)for(let mt=0;mt<be;mt++){const tt=Ur(Le[mt]);Number.isFinite(tt)&&(tt<et&&(et=tt),tt>oe&&(oe=tt))}const St=xi(ot.length,be,_e);if(St.dropPrevCount>0&&ot.splice(0,St.dropPrevCount),St.keepNewCount>0){const mt=St.newSrcOffset,tt=mt+St.keepNewCount;for(let Tt=mt;Tt<tt;Tt++)ot.push(Le[Tt])}St.didWindow?R[z]=Ul(null,ot):R[z]=Ul(R[z],Le),B[z]=ot}else if(dt&&Te.type==="band"){let fe=B[z];if(!fe||!("y1"in fe)){const St=Te.rawData??Te.data,mt=xn(St),tt=new Array(mt),Tt=new Array(mt),nn=new Array(mt);for(let Yt=0;Yt<mt;Yt++){const pe=un(St,Yt);tt[Yt]=pe?pe.x:Number.NaN,Tt[Yt]=pe?pe.y:Number.NaN,nn[Yt]=pe?pe.y1:Number.NaN}fe={x:tt,y:Tt,y1:nn}}else fe={x:Array.isArray(fe.x)?fe.x:Array.from(fe.x),y:Array.isArray(fe.y)?fe.y:Array.from(fe.y),y1:Array.isArray(fe.y1)?fe.y1:Array.from(fe.y1)};const ot=Q;if(E)for(let St=0;St<be;St++){const mt=un(ot,St);mt&&Number.isFinite(mt.x)&&(mt.x<et&&(et=mt.x),mt.x>oe&&(oe=mt.x))}const Le=xi(fe.x.length,be,_e);Le.dropPrevCount>0&&(fe.x.splice(0,Le.dropPrevCount),fe.y.splice(0,Le.dropPrevCount),fe.y1.splice(0,Le.dropPrevCount)),em(fe,ot,{newSrcOffset:Le.newSrcOffset,keepNewCount:Le.keepNewCount}),Le.didWindow?R[z]=jn(ui(fe)):R[z]=tm(R[z],ot),B[z]=ui(fe)}else if(dt&&Te.type==="errorBar"){let fe=B[z];const ot=Te.direction==="horizontal"?"horizontal":"vertical";if(!fe||!("high"in fe)||!("low"in fe)){const mt=Te.rawData??Te.data;fe=Dr(mt)}else fe={x:Array.isArray(fe.x)?fe.x:Array.from(fe.x),y:Array.isArray(fe.y)?fe.y:Array.from(fe.y),high:Array.isArray(fe.high)?fe.high:Array.from(fe.high),low:Array.isArray(fe.low)?fe.low:Array.from(fe.low)};const Le=Q;if(E)for(let mt=0;mt<be;mt++){const tt=zn(Le,mt);tt&&Number.isFinite(tt.x)&&(tt.x<et&&(et=tt.x),tt.x>oe&&(oe=tt.x))}const St=xi(fe.x.length,be,_e);St.dropPrevCount>0&&(fe.x.splice(0,St.dropPrevCount),fe.y.splice(0,St.dropPrevCount),fe.high.splice(0,St.dropPrevCount),fe.low.splice(0,St.dropPrevCount)),dm(fe,Le,{newSrcOffset:St.newSrcOffset,keepNewCount:St.keepNewCount}),St.didWindow?R[z]=gi(fe,ot):R[z]=cm(R[z],Le,ot),B[z]=fe}else if(dt){let fe=B[z];const ot=Q;if(_e!=null){if(gn(fe)){if(fe.capacity!==_e){const St=fe,mt={x:[],y:[]},tt=St.size!=null;tt&&(mt.size=[]);for(let pe=0;pe<St.count;pe++)if(mt.x.push(Pe(St,pe)),mt.y.push(yt(St,pe)),tt&&mt.size){const nt=Cn(St,pe);mt.size.push(nt)}const Tt=va(_e,tt),nn=Math.min(mt.x.length,_e),Yt=Math.max(0,mt.x.length-nn);for(let pe=0;pe<nn;pe++)if(Tt.x[pe]=mt.x[Yt+pe],Tt.y[pe]=mt.y[Yt+pe],Tt.size&&mt.size){const nt=mt.size[Yt+pe];Tt.size[pe]=typeof nt=="number"&&Number.isFinite(nt)?nt:Number.NaN}Tt.count=nn,Tt.start=0,fe=Tt,B[z]=Tt}}else{const St=fe,mt=St.size!=null&&St.size.some(Yt=>Yt!==void 0&&Number.isFinite(Yt)),tt=va(_e,mt),Tt=Math.min(St.x.length,_e),nn=Math.max(0,St.x.length-Tt);for(let Yt=0;Yt<Tt;Yt++)if(tt.x[Yt]=St.x[nn+Yt],tt.y[Yt]=St.y[nn+Yt],tt.size&&St.size){const pe=St.size[nn+Yt];tt.size[Yt]=typeof pe=="number"&&Number.isFinite(pe)?pe:Number.NaN}tt.count=Tt,tt.start=0,fe=tt,B[z]=tt}const Le=xi(fe.count,be,_e);if(_f(fe,ot,Le.newSrcOffset,Le.keepNewCount,Le.dropPrevCount),E){const St=Le.newSrcOffset+Le.keepNewCount;for(let mt=Le.newSrcOffset;mt<St;mt++){const tt=Pe(ot,mt);Number.isFinite(tt)&&(tt<et&&(et=tt),tt>oe&&(oe=tt))}}if(!Le.didWindow)R[z]=If(R[z],ot);else{const St=fe,mt=R[z],tt=Pe(St,0),Tt=Pe(St,Math.max(0,St.count-1));let nn=mt?.yMin??Number.POSITIVE_INFINITY,Yt=mt?.yMax??Number.NEGATIVE_INFINITY;const pe=Le.newSrcOffset+Le.keepNewCount;for(let nt=Le.newSrcOffset;nt<pe;nt++){const st=yt(ot,nt);Number.isFinite(st)&&(st<nn&&(nn=st),st>Yt&&(Yt=st))}if(Number.isFinite(tt)&&Number.isFinite(Tt)&&Number.isFinite(nn)&&Number.isFinite(Yt)){let nt=tt,st=Tt;nt===st&&(st=nt+1),nn===Yt&&(Yt=nn+1),R[z]={xMin:nt,xMax:st,yMin:nn,yMax:Yt}}else R[z]=En(St)}}else{if(gn(fe)){const pe=fe,nt={x:[],y:[]};for(let st=0;st<pe.count;st++)nt.x.push(Pe(pe,st)),nt.y.push(yt(pe,st));fe=nt,B[z]=nt}const Le=fe,St=typeof ot=="object"&&ot!==null&&!Array.isArray(ot)&&"x"in ot&&"y"in ot,mt=typeof ot=="object"&&ot!==null&&!Array.isArray(ot)&&ArrayBuffer.isView(ot),tt=xi(Le.x.length,be,_e);tt.dropPrevCount>0&&Yf(Le.x,Le.y,tt.dropPrevCount,Le.size);let Tt=!1;const nn=new Array(tt.keepNewCount),Yt=Le.x.length;if(St){const pe=ot,nt=tt.newSrcOffset+tt.keepNewCount;for(let st=tt.newSrcOffset;st<nt;st++){const Vt=pe.x[st];Le.x.push(Vt),Le.y.push(pe.y[st]),E&&Number.isFinite(Vt)&&(Vt<et&&(et=Vt),Vt>oe&&(oe=Vt))}if(pe.size){Tt=!0;for(let st=0;st<tt.keepNewCount;st++)nn[st]=pe.size[tt.newSrcOffset+st]}}else if(mt){const pe=ot,nt=tt.newSrcOffset+tt.keepNewCount;for(let st=tt.newSrcOffset;st<nt;st++){const Vt=pe[st*2];Le.x.push(Vt),Le.y.push(pe[st*2+1]),E&&Number.isFinite(Vt)&&(Vt<et&&(et=Vt),Vt>oe&&(oe=Vt))}}else{const pe=tt.newSrcOffset+tt.keepNewCount;for(let nt=tt.newSrcOffset;nt<pe;nt++){const st=Pe(ot,nt);Le.x.push(st),Le.y.push(yt(ot,nt));const Vt=Cn(ot,nt);nn[nt-tt.newSrcOffset]=Vt,Vt!==void 0&&(Tt=!0),E&&Number.isFinite(st)&&(st<et&&(et=st),st>oe&&(oe=st))}}(Le.size||Tt)&&(Le.size||(Le.size=new Array(Yt)),Le.size.push(...nn)),tt.didWindow?R[z]=En(Le):R[z]=If(R[z],ot)}}else if(E)if(Te.type==="candlestick"||Te.type==="ohlc"){const fe=Q;for(let ot=0;ot<be;ot++){const Le=Ur(fe[ot]);Number.isFinite(Le)&&(Le<et&&(et=Le),Le>oe&&(oe=Le))}}else if(Te.type==="band"){const fe=Q;for(let ot=0;ot<be;ot++){const Le=vu(fe,ot);Number.isFinite(Le)&&(Le<et&&(et=Le),Le>oe&&(oe=Le))}}else if(Te.type==="errorBar"){const fe=Q;for(let ot=0;ot<be;ot++){const Le=zn(fe,ot);Le&&Number.isFinite(Le.x)&&(Le.x<et&&(et=Le.x),Le.x>oe&&(oe=Le.x))}}else{const fe=Q;for(let ot=0;ot<be;ot++){const Le=Pe(fe,ot);Number.isFinite(Le)&&(Le<et&&(et=Le),Le>oe&&(oe=Le))}}dt&&(_=fa(g.series,R),T=null,$=null),Ne(),E&&((!Number.isFinite(et)||!Number.isFinite(oe))&&(et=0,oe=0),ct.seriesIndex=z,ct.count=be,ct.xExtent.min=et,ct.xExtent.max=oe,qe("dataAppend",ct))},updateHeatmap(z,Q){if(o||!Number.isFinite(z)||z<0||z>=g.series.length||!u||!u.updateHeatmap(z,Q))return;const ce=g.series[z];if(ce?.type==="heatmap"){const ye=u.getRuntimeSeriesBounds(z);if(ye){const Ke=g.series.slice();Ke[z]={...ce,rawBounds:ye},g={...g,series:Ke},_=fa(g.series,null),$=null}}Ne()},renderFrame(){if(o||c)return!1;if(s==="auto")return console.warn('renderFrame() called in auto mode - this is a no-op. Set renderMode to "external" to use manual rendering.'),!1;if(l||!u||!(f!=null&&f.device)||!te)return!1;try{return me(!1),!0}catch{return!1}},needsRender:()=>o?!1:te,getRenderMode:()=>s,setRenderMode(z){if(!o){if(z!=="auto"&&z!=="external"){console.warn(`setRenderMode(): invalid mode '${String(z)}', ignoring.`);return}s!==z&&(Ge(),s=z,z==="external"?Ae():te&&Ne())}},resize:vt,dispose:$t,on(z,Q){o||(U[z].add(Q),z==="dataAppend"&&(E=!0))},off(z,Q){U[z].delete(Q),z==="dataAppend"&&(E=U.dataAppend.size>0)},getInteractionX(){return o?null:u?.getInteractionX()??null},setInteractionX(z,Q){o||u==null||u.setInteractionX(z,Q)},setCrosshairX(z,Q){o||u==null||u.setInteractionX(z,Q)},onInteractionXChange(z){return o?()=>{}:u?.onInteractionXChange(z)??(()=>{})},getZoomRange(){return o?null:u?.getZoomRange()??null},setZoomRange(z,Q,ce){if(o||!u)return;const ye=u.getZoomRange();if(!ye)return;b=!0,y=ce,u.setZoomRange(z,Q);const Ke=u.getZoomRange();(!Ke||Ke.start===ye.start&&Ke.end===ye.end)&&(b=!1,y=void 0)},getPerformanceMetrics(){return o?null:Ee()},getPerformanceCapabilities(){return o?null:{gpuTimingSupported:!1,highResTimerSupported:typeof performance<"u"&&typeof performance.now=="function",performanceMetricsSupported:!0}},onPerformanceUpdate(z){return o?()=>{}:(Se.add(z),()=>{Se.delete(z)})},hitTest(z){var Q,ce;v&&A();const ye=Ea(r,z.clientX,z.clientY),Ke=ye?.x??0,Te=ye?.y??0;if(o||!ye)return{isInGrid:!1,canvasX:Ke,canvasY:Te,gridX:0,gridY:0,match:null};const be=g.grid.left,Qe=g.grid.top,dt=ye.layoutWidth-g.grid.left-g.grid.right,at=ye.layoutHeight-g.grid.top-g.grid.bottom,it=Ke-be,_e=Te-Qe;if(!(dt>0)||!(at>0))return{isInGrid:!1,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:null};if(!(it>=0&&it<=dt&&_e>=0&&_e<=at))return{isInGrid:!1,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:null};const et=g.xAxis.min??_.xMin,oe=g.xAxis.max??_.xMax,fe=((Q=g.yAxes[0])==null?void 0:Q.min)??_.yMin,ot=((ce=g.yAxes[0])==null?void 0:ce.max)??_.yMax,Le=lr(et,oe),St=u?.getZoomRange()??null,mt=(()=>{if(!St)return Le;const pe=Le.max-Le.min;if(!Number.isFinite(pe)||pe===0)return Le;const nt=St.start,st=St.end,Vt=Le.min+nt/100*pe,Fn=Le.min+st/100*pe;return lr(Vt,Fn)})(),tt=lr(fe,ot);if(!($!==null&&$.rectWidthCss===ye.layoutWidth&&$.rectHeightCss===ye.layoutHeight&&$.plotWidthCss===dt&&$.plotHeightCss===at&&$.xDomainMin===mt.min&&$.xDomainMax===mt.max&&$.yDomainMin===tt.min&&$.yDomainMax===tt.max)){const pe=Pi(g.xAxis).domain(mt.min,mt.max).range(0,dt),nt=g.yAxes[0]??{type:"value"},st=Pi(nt).domain(tt.min,tt.max).range(at,0);$={rectWidthCss:ye.layoutWidth,rectHeightCss:ye.layoutHeight,plotWidthCss:dt,plotHeightCss:at,xDomainMin:mt.min,xDomainMax:mt.max,yDomainMin:tt.min,yDomainMax:tt.max,xScale:pe,yScale:st}}const Tt=$,nn=(()=>{const pe=.5*Math.min(dt,at);if(!(pe>0))return null;for(let nt=g.series.length-1;nt>=0;nt--){const st=g.series[nt];if(st.type!=="pie"||st.visible===!1)continue;const Vt=st,Fn=Pf(Vt.center,dt,at),Zn=Bf(Vt.radius,pe),kn=uu(it,_e,{seriesIndex:nt,series:Vt},Fn,Zn);if(!kn)continue;const qt=kn.slice.value;return{kind:"pie",seriesIndex:kn.seriesIndex,dataIndex:kn.dataIndex,sliceValue:typeof qt=="number"&&Number.isFinite(qt)?qt:0}}return null})();if(nn)return{isInGrid:!0,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:{kind:"pie",seriesIndex:nn.seriesIndex,dataIndex:nn.dataIndex,value:[0,nn.sliceValue]}};for(let pe=g.series.length-1;pe>=0;pe--){const nt=g.series[pe];if(!(nt.type==="candlestick"||nt.type==="ohlc")||nt.visible===!1)continue;const st=nt,Vt=su(st,st.data,Tt.xScale,dt),Fn=lu([st],it,_e,Tt.xScale,Tt.yScale,Vt,{yHitMode:nt.type==="ohlc"?"lowHigh":"openClose"});if(!Fn)continue;const Zn=Ur(Fn.point),kn=Af(Fn.point);return{isInGrid:!0,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:{kind:nt.type==="ohlc"?"ohlc":"candlestick",seriesIndex:pe,dataIndex:Fn.dataIndex,value:[Zn,kn]}}}{const pe=wt(it,_e,Tt.xScale,Tt.yScale,dt,at);if(pe)return{isInGrid:!0,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:{kind:"errorBar",seriesIndex:pe.seriesIndex,dataIndex:pe.dataIndex,value:[pe.point.x,pe.point.y]}}}{const pe=Xe(it,_e,Tt.xScale,Tt.yScale,dt,at);if(pe)return{isInGrid:!0,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:{kind:"impulse",seriesIndex:pe.seriesIndex,dataIndex:pe.dataIndex,value:[pe.point.x,pe.point.y]}}}const Yt=Qo(L(),it,_e,Tt.xScale,Tt.yScale);if(Yt){const{x:pe,y:nt}=Cf(Yt.point);return{isInGrid:!0,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:{kind:"cartesian",seriesIndex:Yt.seriesIndex,dataIndex:Yt.dataIndex,value:[pe,nt]}}}return{isInGrid:!0,canvasX:Ke,canvasY:Te,gridX:it,gridY:_e,match:null}}};try{$e(!1);try{const z=t.devicePixelRatio,Q=typeof z=="number"&&Number.isFinite(z)&&z>0?z:void 0,ce=n?{device:n.device,adapter:n.adapter,...Q!=null?{devicePixelRatio:Q}:{}}:Q!=null?{devicePixelRatio:Q}:void 0;f=await yu.create(r,ce)}catch(z){const Q=z instanceof Error?z.message:String(z);throw new Error(`ChartGPU: WebGPU is not available.
Reason: ${Q}
Browser support: Chrome/Edge 113+, Safari 18+, Firefox not yet supported.
Resources:
  - MDN WebGPU API: https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API
  - Browser compatibility: https://caniuse.com/webgpu
  - WebGPU specification: https://www.w3.org/TR/webgpu/
  - Check your system: https://webgpureport.org/`)}return(i=f.device)==null||i.lost.then(z=>{c=!0,!o&&(z.reason!=="destroyed"&&console.warn("WebGPU device lost:",z),a&&z.reason!=="destroyed"&&qe("deviceLost",{reason:z.reason,message:z.message}),$t())}),$e(!1),Re(),gt(),zt(),s==="auto"&&Ne(),To.add(Sn),Ff(),Sn}catch(z){throw Sn.dispose(),z}}const Z1={create:K1},Q1=0xcbf29ce484222325n,J1=0x100000001b3n,eM=0xffffffffffffffffn,tM=e=>{let t=Q1;for(let n=0;n<e.length;n++)t^=BigInt(e.charCodeAt(n)),t=BigInt(t*J1)&eM;return t.toString(16).padStart(16,"0")},nM=15,yn=(e,t)=>{e.push(t,"|")},pn=(e,t)=>{e.push("s",String(t.length),":",t,"|")},Wn=(e,t)=>{e.push("n",String(t),"|")},Pu=(e,t)=>{e.push(t?"t|":"f|")},mp=e=>{e.push("0|")},Gl=(e,t)=>{if(!t){yn(e,"C0");return}const n=Object.keys(t);if(n.length===0){yn(e,"C0");return}n.sort(),yn(e,"C1"),Wn(e,n.length);for(let i=0;i<n.length;i++){const r=n[i];pn(e,r);const a=t[r];Wn(e,a)}},iM=(e,t)=>e<t?-1:e>t?1:0,rM=(e,t)=>{if(!t||t.length===0){yn(e,"B0");return}let n=0;for(let i=0;i<t.length;i++)t[i]&&n++;if(n===0){yn(e,"B0");return}yn(e,"B1"),Wn(e,n);for(let i=0;i<t.length;i++){const r=t[i];if(!r)continue;Wn(e,r.arrayStride),pn(e,r.stepMode??"vertex");const a=Array.from(r.attributes??[]);if(a.length===0){yn(e,"A0");continue}a.sort((o,s)=>o.shaderLocation!==s.shaderLocation?o.shaderLocation-s.shaderLocation:o.offset!==s.offset?o.offset-s.offset:iM(o.format,s.format)),yn(e,"A1"),Wn(e,a.length);for(let o=0;o<a.length;o++){const s=a[o];Wn(e,s.shaderLocation),Wn(e,s.offset),pn(e,s.format)}}},aM=(e,t)=>{if(!t){yn(e,"BL0");return}yn(e,"BL1"),pn(e,t.color.operation),pn(e,t.color.srcFactor),pn(e,t.color.dstFactor),pn(e,t.alpha.operation),pn(e,t.alpha.srcFactor),pn(e,t.alpha.dstFactor)},oM=(e,t)=>{if(!t||t.length===0){yn(e,"T0");return}yn(e,"T1"),Wn(e,t.length);for(let n=0;n<t.length;n++){const i=t[n];if(!i){mp(e);continue}pn(e,i.format),aM(e,i.blend);const r=i.writeMask??nM;Wn(e,r)}},sM=(e,t)=>{const n=t?.topology??"triangle-list",i=t?.stripIndexFormat??null,r=t?.frontFace??"ccw",a=t?.cullMode??"none",o=t?.unclippedDepth??!1;pn(e,n),i==null?mp(e):pn(e,i),pn(e,r),pn(e,a),Pu(e,o)},lM=(e,t)=>{const n=t?.count??1,i=t?.mask??4294967295,r=t?.alphaToCoverageEnabled??!1;Wn(e,n),Wn(e,i),Pu(e,r)},kf=(e,t)=>{if(!t){yn(e,"SF0");return}yn(e,"SF1"),pn(e,t.compare),pn(e,t.failOp),pn(e,t.depthFailOp),pn(e,t.passOp)},uM=(e,t)=>{if(!t){yn(e,"DS0");return}yn(e,"DS1"),pn(e,t.format),Pu(e,t.depthWriteEnabled??!1),pn(e,t.depthCompare??"always"),kf(e,t.stencilFront),kf(e,t.stencilBack),Wn(e,t.stencilReadMask??4294967295),Wn(e,t.stencilWriteMask??4294967295),Wn(e,t.depthBias??0),Wn(e,t.depthBiasSlopeScale??0),Wn(e,t.depthBiasClamp??0)};function cM(e){const t=new Map,n=new Map,i=new Map;let r=0,a=0,o=0,s=0,l=0,c=0,f=0,u=0,d=0,m=new WeakMap,p=new WeakMap,y=0,b=0;const w=x=>{const g=m.get(x);if(g)return g;const S=`ext:${++y}`;return m.set(x,S),S},M=x=>{const g=p.get(x);if(g)return g;const S=`layout:${++b}`;return p.set(x,S),S},h=()=>{t.clear(),n.clear(),i.clear(),r=0,a=0,o=0,s=0,l=0,c=0,f=0,u=0,d=0,m=new WeakMap,p=new WeakMap,y=0,b=0};try{e.lost.then(()=>{h()}).catch(x=>{typeof x=="object"&&x!==null&&"message"in x&&console.warn("PipelineCache: device.lost promise rejected:",x),h()})}catch{}return{device:e,getStats:()=>({shaderModules:{total:r,hits:a,misses:o,entries:t.size},renderPipelines:{total:s,hits:l,misses:c,entries:n.size},computePipelines:{total:f,hits:u,misses:d,entries:i.size}}),clear:h,getOrCreateShaderModule:(x,g)=>{r++;const S=t.get(x);if(S)return a++,S;o++;const N=e.createShaderModule({code:x,label:g});t.set(x,N);const v=`wgsl:${tM(x)}:${x.length}`;return m.set(N,v),N},getOrCreateRenderPipeline:x=>{s++;const g=x.layout??"auto",S=g==="auto"?"auto":M(g),N=x.vertex,v=x.fragment,F=[];yn(F,"rp1"),yn(F,"L"),pn(F,S),yn(F,"V"),pn(F,w(N.module)),pn(F,N.entryPoint??""),Gl(F,N.constants),rM(F,N.buffers),yn(F,"F"),v?(yn(F,"F1"),pn(F,w(v.module)),pn(F,v.entryPoint??""),Gl(F,v.constants),oM(F,v.targets)):yn(F,"F0"),yn(F,"P"),sM(F,x.primitive),uM(F,x.depthStencil),yn(F,"M"),lM(F,x.multisample);const P=F.join(""),B=n.get(P);if(B)return l++,B;c++;const R=e.createRenderPipeline(x);return n.set(P,R),R},getOrCreateComputePipeline:x=>{f++;const g=x.layout??"auto",S=g==="auto"?"auto":M(g),N=x.compute,v=[];yn(v,"cp1"),yn(v,"L"),pn(v,S),yn(v,"CS"),pn(v,w(N.module)),pn(v,N.entryPoint??""),Gl(v,N.constants);const F=v.join(""),P=i.get(F);if(P)return u++,P;d++;const B=e.createComputePipeline(x);return i.set(F,B),B}}}const dM=Z1;function fM({status:e,message:t,action:n,className:i}){const r=["numereng-chart-state",i??""].filter(Boolean).join(" ");if(e==="loading")return _t.jsxs("div",{className:r,"data-status":"loading","data-loading-placeholder":"",role:"status","aria-label":t,children:[_t.jsx("div",{className:"numereng-chart-state-skeleton","aria-hidden":"true"}),n]},"loading");const a=_t.jsxs(_t.Fragment,{children:[t?_t.jsx("span",{className:"numereng-chart-state-message",children:t}):null,n]});return e==="error"?_t.jsx("div",{className:r,"data-status":"error",role:"alert",children:a}):_t.jsx("div",{className:r,"data-status":"empty",role:"status",children:a})}function mM(){if(!(typeof navigator>"u"))return navigator.gpu??void 0}let Do=null,mu=null;async function pM(){const e=mM();if(!e)return null;try{const t=await e.requestAdapter({powerPreference:"high-performance"});if(!t)return null;const n=await t.requestDevice(),i={adapter:t,device:n,pipelineCache:cM(n)};return n.lost.then(()=>pp(i)),mu=i,i}catch{return null}}function hM(){return Do??=pM().then(e=>(e||(Do=null),e)),Do}function pp(e){e&&mu===e&&(mu=null,Do=null)}const yM=8,zo=[];let pu=!1;function gM(e){const t=new MessageChannel;t.port1.onmessage=()=>e(),t.port2.postMessage(null)}async function hp(){const e=performance.now();for(let t=zo.shift();t;t=zo.shift())if(await t(),zo.length>0&&performance.now()-e>yM){gM(()=>{hp()});return}pu=!1}function xM(e){return new Promise(t=>{zo.push(()=>e().finally(t)),!pu&&(pu=!0,queueMicrotask(()=>{hp()}))})}const bM="WebGPU is unavailable in this browser.",vM=3;function go(e,t){ss(e,t),ss(e,()=>e.renderFrame())}function ss(e,t){const n=e.getRenderMode();n!=="external"&&e.setRenderMode("external"),t(),n!=="external"&&e.setRenderMode(n)}const Ol={x:0,y:0},wM=16;function yp(e){const t=e.grid;return typeof t?.right=="number"&&typeof t.bottom=="number"}function Wl(e,t){const n=e.grid;return t.x===0&&t.y===0||!n||!yp(e)?e:{...e,grid:{...n,right:(n.right??0)+t.x,bottom:(n.bottom??0)+t.y}}}function NM({option:e,ariaLabel:t,height:n,width:i="100%",className:r="",style:a,interactive:o=!1,onKeyDown:s,onPointerMove:l,onPointerLeave:c,onClick:f,onResize:u,children:d}){const m=jt.useRef(null),p=jt.useRef(null),y=jt.useRef(null),b=jt.useRef(0),w=jt.useRef(e),M=jt.useRef(Ol),h=jt.useRef(null),x=jt.useRef(u),g=jt.useRef(0),[S,N]=jt.useState("pending"),[v,F]=jt.useState(0);w.current=e,x.current=u,jt.useEffect(()=>{const B=m.current;if(!B)return;let R=!1,C=null;N("pending"),(async()=>{const O=await hM();if(!R){if(!O){N("unsupported");return}await xM(async()=>{R||await I(O)})}})();async function I(O){if(B)try{const T=await dM.create(B,w.current,O);if(R){T.dispose();return}C=T,y.current=T;const A=M.current;(T.options!==w.current||A!==Ol)&&T.setOption(Wl(w.current,A)),h.current={option:w.current,slack:A},go(T,()=>{}),T.on("deviceLost",()=>{pp(O),y.current=null,!R&&(g.current+=1,g.current>vM?N("failed"):F(G=>G+1))}),p.current&&(p.current.dataset.qfGpuState="created"),requestAnimationFrame(()=>{R||N("ready")})}catch{R||N("failed")}}return()=>{R=!0,C&&!C.disposed&&C.dispose(),y.current===C&&(y.current=null)}},[v]),jt.useEffect(()=>{const B=y.current,R=h.current,C=M.current;!B||B.disposed||R?.option===e&&R.slack===C||(b.current+=1,h.current={option:e,slack:C},go(B,()=>B.setOption(Wl(e,C))))},[e]),jt.useLayoutEffect(()=>{const B=p.current,R=m.current;if(!B||!R)return;let C=null,I=0;const O=(E,k,V)=>{C=[E,k],M.current=V??Ol;const Y=y.current,q=Y&&!Y.disposed?Y:null;q&&!V&&ss(q,()=>q.resize());const X=b.current,K=x.current;if(K&&Df.flushSync(()=>K(E,k)),!q||b.current!==X)return;const te=h.current,D=w.current,J=M.current;if(te?.option===D&&te.slack===J){go(q,()=>{});return}h.current={option:D,slack:J},go(q,()=>q.setOption(Wl(D,J)))};let T=null;const A=()=>{cancelAnimationFrame(I),I=0,T=null,R.style.width="",R.style.height="",R.style.clipPath=""},G=(E,k)=>{if(T&&T[0]>=E&&T[1]>=k)return T;T=[Math.max(E,T?.[0]??0),Math.max(k,T?.[1]??0)],R.style.width=`${T[0]}px`,R.style.height=`${T[1]}px`;const V=y.current;return V&&!V.disposed&&ss(V,()=>V.resize()),T},L=(E,k,V)=>{const Y={x:V[0]-E,y:V[1]-k};R.style.clipPath=`inset(0 ${Y.x}px ${Y.y}px 0)`,O(E,k,Y)},_=new ResizeObserver(()=>{const E=B.clientWidth,k=B.clientHeight,V=C;cancelAnimationFrame(I),I=0;const Y=yp(w.current),q=V!==null&&Vl()!==null&&Y,X=T??(Y?V:null),K=X!==null&&X[0]>=E&&X[1]>=k,te=q?eh():null;if(te!==null){const se=te+wM,re=K&&X?G(X[0],X[1]):G(E+se,Math.ceil(k*(1+se/E)));L(E,k,re);return}if(!q||!V){if(T&&K){L(E,k,T);return}A(),O(E,k,null);return}const D=G(Math.max(V[0],E),Math.max(V[1],k)),J=se=>{const re=Vl(se);if(re===null){I=0,L(E,k,D);return}const H=Math.round(V[0]+(E-V[0])*re),xe=Math.round(V[1]+(k-V[1])*re);L(H,xe,D),I=requestAnimationFrame(J)};J()}),$=B.clientWidth,U=B.clientHeight;return $>0&&U>0&&x.current?.($,U),_.observe(B),()=>{_.disconnect(),A()}},[]);const P={width:i,...n==null?{aspectRatio:`${Hp} / 1`}:{height:n},...a};return S==="unsupported"?_t.jsx("div",{className:`numereng-chart ${r}`.trim(),style:P,children:_t.jsx(fM,{status:"error",message:bM})}):_t.jsxs("div",{ref:p,className:`numereng-chart numereng-gpu-chart ${r}`.trim(),style:P,role:o?"button":"img","aria-label":t,tabIndex:o?0:void 0,onKeyDown:o?s:void 0,onPointerMove:l,onPointerLeave:c,onClick:f,"data-chart-engine":"numereng-charts-gpu","data-numereng-gpu-state":S,children:[_t.jsx("div",{ref:m,className:"numereng-chart-canvas","aria-hidden":"true"}),d,S==="failed"?_t.jsxs("div",{className:"numereng-chart-error",role:"alert",children:[_t.jsx("span",{children:"Chart failed to render"}),_t.jsx("button",{type:"button",onClick:B=>{B.stopPropagation(),g.current=0,F(R=>R+1)},children:"Retry"})]}):null]})}const gp={surface:"oklch(0.19 0.006 255)",grid:"rgb(255 255 255 / 0.07)",gridOpacity:1,axis:"rgb(255 255 255 / 0.12)",crosshair:"rgb(255 255 255 / 0.32)",axisLabel:"oklch(0.71 0.004 255)",tooltipBackground:"oklch(0.245 0.006 255)",tooltipBorder:"rgb(255 255 255 / 0.08)",tooltipText:"oklch(0.93 0.003 255)",benchmark:"oklch(0.72 0.005 255)",focus:"oklch(0.78 0.12 250)",palette:["oklch(0.8876 0 0)","oklch(0.76 0.12 250)","oklch(0.8 0.11 180)","oklch(0.75 0.13 300)","oklch(0.76 0.14 25)","oklch(0.8 0.13 145)","oklch(0.76 0.13 350)","oklch(0.8 0.1 220)","oklch(0.72 0.15 50)","oklch(0.63 0.13 265)","oklch(0.65 0.1 195)","oklch(0.62 0.13 315)","oklch(0.62 0.15 15)","oklch(0.65 0.13 155)","oklch(0.62 0.14 335)","oklch(0.64 0.11 235)","oklch(0.86 0.07 235)","oklch(0.88 0.08 165)","oklch(0.86 0.07 290)","oklch(0.87 0.08 40)"]},MM={surface:"hsl(0 0% 100%)",grid:"hsl(214 14% 93%)",gridOpacity:1,axis:"hsl(214 12% 64%)",crosshair:"hsl(214 12% 64%)",axisLabel:"hsl(214 12% 38%)",tooltipBackground:"hsl(0 0% 100%)",tooltipBorder:"hsl(214 14% 72%)",tooltipText:"hsl(214 18% 16%)",benchmark:"hsl(214 8% 42%)",focus:"hsl(214 72% 42%)",palette:gp.palette},SM=["data-theme","data-style-preset","data-density","data-contrast"];let xp=0,hu="",xa=null,Ll=null;function bp(){return Ll===null&&(Ll=wp("server")),Ll}const Uo=new Set;let ma=null;function Go(){for(const e of Uo)e()}typeof window<"u"&&window.addEventListener("qf:chart-theme-change",()=>{xp+=1,hu="",xa=null,Go()});function vp(e){return typeof window>"u"||typeof window.matchMedia!="function"?null:window.matchMedia(e)}function FM(){return vp("(prefers-color-scheme: light)")?.matches?"light":"dark"}function CM(){if(typeof document>"u")return"server";const e=document.documentElement;return`${xp}|${e.getAttribute("data-theme")??""}|${e.getAttribute("data-style-preset")??""}|${e.getAttribute("data-density")??""}|${e.getAttribute("data-contrast")??""}|${FM()}`}function AM(){if(typeof document>"u")return bp();const e=CM();return xa!==null&&e===hu||(hu=e,xa=wp(e)),xa}function IM(e){if(typeof document>"u")return()=>{};if(Uo.add(e),ma===null){const t=new MutationObserver(Go);t.observe(document.documentElement,{attributes:!0,attributeFilter:[...SM]});const n=vp("(prefers-color-scheme: dark)");n?.addEventListener?.("change",Go),ma=()=>{t.disconnect(),n?.removeEventListener?.("change",Go)}}return()=>{Uo.delete(e),Uo.size===0&&ma!==null&&(ma(),ma=null)}}function PM(){return jt.useSyncExternalStore(IM,AM,bp)}function wp(e){const t=e.endsWith("|light")?MM:gp,n=t.palette.map((i,r)=>ai(`--numereng-chart-${r+1}`,i));return{axis:ai("--numereng-chart-axis-label",t.axisLabel),axisFontSize:12,background:ai("--numereng-chart-surface",t.surface),benchmark:ai("--numereng-chart-benchmark",t.benchmark),crosshair:ai("--numereng-chart-crosshair",t.crosshair),focus:ai("--numereng-chart-tone-info",t.focus),fontFamily:oh(),frame:ai("--numereng-chart-axis",t.axis),grid:ai("--numereng-chart-grid",t.grid),gridOpacity:t.gridOpacity,lineWidth:jp,palette:n,tooltipBackground:ai("--numereng-chart-tooltip-bg",t.tooltipBackground),tooltipBorder:ai("--numereng-chart-tooltip-border",t.tooltipBorder),tooltipText:ai("--numereng-chart-tooltip-text",t.tooltipText)}}const xo=14,Gi=12;function Rf(e,t,n){return Math.min(Math.max(e,t),n)}function BM(e,t,n){const[i,r]=e,[a,o]=t,[s,l]=n,c=Math.max(Gi,s-a-Gi),f=Math.max(Gi,l-o-Gi),u=i+xo,d=r+xo,m=u+a<=s-Gi?u:i-a-xo,p=d+o<=l-Gi?d:r-o-xo;return[Rf(m,Gi,c),Rf(p,Gi,f)]}function kM(){const e=new Map,t=typeof window>"u"?null:window.matchMedia("(prefers-reduced-motion: reduce)");let n=0,i=0;const r=()=>t?.matches??!1,a=(s,l)=>{s.style.transform=`translate3d(${l.x}px, ${l.y}px, 0)`},o=s=>{n=0;const l=Math.min(2,Math.max(.01,(s-i)/(1e3/60)));i=s;const c=Math.ceil(l),f=l/c;let u=!1;const d=r();for(const[m,p]of e){if(!m.isConnected){e.delete(m);continue}if(!(p.x===p.tx&&p.y===p.ty&&p.vx===0&&p.vy===0)){for(let y=0;y<c;y++)p.vx+=(.15*(p.tx-p.x)-.8*p.vx)*f,p.vy+=(.15*(p.ty-p.y)-.8*p.vy)*f,p.x+=p.vx*f,p.y+=p.vy*f;d||Math.abs(p.tx-p.x)+Math.abs(p.ty-p.y)+Math.abs(p.vx)+Math.abs(p.vy)<.02?(p.x=p.tx,p.y=p.ty,p.vx=0,p.vy=0):u=!0,a(m,p)}}u&&(n=requestAnimationFrame(o))};return{move(s,l,c,f=!1){if(!s)return;let u=e.get(s);u||(u={x:l,y:c,tx:l,ty:c,vx:0,vy:0},e.set(s,u),a(s,u)),!(u.tx===l&&u.ty===c&&u.x===l&&u.y===c&&u.vx===0&&u.vy===0)&&(u.tx=l,u.ty=c,(f||r())&&(u.x=l,u.y=c,u.vx=0,u.vy=0,a(s,u)),n||(i=performance.now(),n=requestAnimationFrame(o)))},reset(){cancelAnimationFrame(n),n=0,e.clear()}}}function RM({context:e,index:t,inset:n,scatter:i,tooltip:r,marks:a,belowMarks:o}){const[s,l]=jt.useState(null),[c,f]=jt.useState(!1),u=jt.useRef(null),d=jt.useRef(null),m=jt.useRef(null),p=jt.useRef(null),y=jt.useRef(null),b=jt.useRef(new Map),w=jt.useRef(null),M=jt.useRef([0,0]),h=jt.useRef({x:0,y:0,localX:0,localY:0}),x=jt.useRef(!1),g=jt.useRef(!0),S=jt.useRef(0),N=jt.useMemo(kM,[]),v=jt.useCallback(()=>{x.current&&f(!1),x.current=!1,g.current=!0,cancelAnimationFrame(S.current),S.current=0,m.current&&(m.current.dataset.visible="false"),w.current&&(w.current.dataset.visible="false"),N.reset()},[N]),F=jt.useCallback((I,O=!1)=>{const T=w.current;if(!T||!x.current)return;O&&(M.current=[T.offsetWidth,T.offsetHeight]);const A=window.visualViewport,G=A?.offsetLeft??0,L=A?.offsetTop??0,[_,$]=BM([h.current.x-G,h.current.y-L],M.current,[A?.width??window.innerWidth,A?.height??window.innerHeight]);N.move(T,_+G,$+L,I),T.dataset.visible="true"},[N]),P=jt.useCallback((I,O)=>{if(x.current){N.move(p.current,I.x,0,O),i&&N.move(y.current,0,I.y,O);for(const T of I.points)N.move(b.current.get(T.series)??null,T.x,T.y,O);m.current&&(m.current.dataset.visible="true")}},[N,i]),B=I=>{h.current.x=I.clientX,h.current.y=I.clientY,!S.current&&(S.current=requestAnimationFrame(()=>{S.current=0;const O=d.current?.getBoundingClientRect();if(!O)return;const T=h.current.x-O.left-n.left,A=h.current.y-O.top-n.top;if(T<0||A<0||T>e.width||A>e.height){v();return}const G=t.find(T,A);if(!G){v();return}h.current.localX=T+n.left,h.current.localY=A+n.top;const L=!x.current;x.current=!0,L&&f(!0),g.current=L,G!==u.current?(u.current=G,l(G)):(P(G,L),F(L),g.current=!1)}))};jt.useLayoutEffect(()=>(v(),u.current=null,l(null),v),[t,v]),jt.useLayoutEffect(()=>{s&&(P(s,g.current),F(g.current,!0),g.current=!1)},[s,P,F]);const R=s!==null&&r!==!1;jt.useLayoutEffect(()=>{if(!R||!w.current)return;const I=new ResizeObserver(()=>F(!1,!0));return I.observe(w.current),()=>I.disconnect()},[R,F]),jt.useEffect(()=>{window.addEventListener("scroll",v,!0),window.addEventListener("resize",v);const I=window.matchMedia("(prefers-reduced-motion: reduce)");return I.addEventListener("change",v),()=>{window.removeEventListener("scroll",v,!0),window.removeEventListener("resize",v),I.removeEventListener("change",v),v()}},[v]);const C={...e,...s?{tooltip:{data:s.row,x:h.current.localX,y:h.current.localY}}:{}};return _t.jsxs("div",{ref:d,className:"nui-numeric-interaction",onPointerMove:B,onPointerLeave:v,onPointerCancel:v,children:[_t.jsx("svg",{className:"nui-numeric-overlay",width:"100%",height:"100%","aria-hidden":"true",children:_t.jsxs("g",{transform:`translate(${n.left},${n.top})`,children:[o?.({context:c?C:e}),a?.({context:c?C:e}),_t.jsxs("g",{ref:m,className:"nui-numeric-highlights","data-visible":"false",children:[_t.jsx("line",{ref:p,className:"nui-numeric-crosshair",x1:0,y1:0,x2:0,y2:e.height}),i&&_t.jsx("line",{ref:y,className:"nui-numeric-crosshair",x1:0,y1:0,x2:e.width,y2:0}),s?.points.map(I=>_t.jsxs("g",{ref:O=>{O?b.current.set(I.series,O):b.current.delete(I.series)},className:"nui-numeric-hover-dot",style:{color:I.color,opacity:I.opacity},children:[_t.jsx("circle",{r:7,fill:"currentColor",opacity:.2}),_t.jsx("circle",{r:4,fill:"currentColor",stroke:"var(--numereng-chart-surface)",strokeWidth:1.5})]},I.series))]})]})}),s&&r!==!1&&Df.createPortal(_t.jsx("div",{ref:w,className:"nui-numeric-tooltip",role:"tooltip","data-visible":"false",children:r(C,s)}),document.body)]})}function Np(e,t=0){let n=1/0,i=1/0,r=-1/0,a=-1/0;for(const f of e)n=Math.min(n,f.x),i=Math.min(i,f.y),r=Math.max(r,f.x),a=Math.max(a,f.y);const o={left:n,top:i,right:r,bottom:a,hits:e,children:[]};if(r===n&&a===i)return o.hits=e.slice(0,1),o;if(e.length<=16||t>=24)return o;const s=(n+r)/2,l=(i+a)/2,c=[[],[],[],[]];for(const f of e)c[(f.x>=s?1:0)+(f.y>=l?2:0)]?.push(f);return o.children=c.filter(f=>f.length).map(f=>Np(f,t+1)),o.hits=[],o}function Ef(e,t,n){const i=Math.max(e.left-t,0,t-e.right),r=Math.max(e.top-n,0,n-e.bottom);return i*i+r*r}function EM(e,t){if(t){const r=Np(e.map(a=>({...a,points:[a]})));return{find(a,o){let s=null,l=1/0;const c=f=>{if(Ef(f,a,o)>l)return;for(const d of f.hits){const m=(d.x-a)**2+(d.y-o)**2;m<l&&(s=d,l=m)}const u=f.children.map(d=>({child:d,distance:Ef(d,a,o)}));u.sort((d,m)=>d.distance-m.distance);for(const d of u)d.distance<=l&&c(d.child)};return c(r),s}}}const n=new Map;for(const r of e){const a=n.get(r.x);a?a.push(r):n.set(r.x,[r])}const i=[];for(const r of n.values()){const a=r[0];if(!a)continue;const o=new Set,s=r.filter(l=>o.has(l.series)?!1:(o.add(l.series),!0));i.push({row:a.row,x:a.x,y:a.y,points:s})}return i.sort((r,a)=>r.x-a.x),{find(r){let a=0,o=i.length;for(;a<o;){const c=a+o>>>1;(i[c]?.x??1/0)<r?a=c+1:o=c}const s=i[a-1],l=i[a];return s?l?r-s.x<=l.x-r?s:l:s:l??null}}}function TM({context:e,children:t}){return _t.jsx(_t.Fragment,{children:typeof t=="function"?t({data:e.tooltip?.data}):t})}const VM={Root:TM},DM=[];function Fi(e,t){return e[t]}function Oi(e){return e instanceof Date?e.getTime():typeof e=="number"?e:NaN}function Tf(e,t){if(t)return[...t];let n=1/0,i=-1/0;for(const a of e)Number.isFinite(a)&&(n=Math.min(n,a),i=Math.max(i,a));if(!Number.isFinite(n))return[0,1];const r=(i-n||Math.max(Math.abs(n),1)*.1)*.05;return[n-r,i+r]}function kr(e,t){return(e-t[0])/(t[1]-t[0]||1)}function bo(e,t,n){return typeof t?.format=="function"?t.format(n?new Date(e):e):n?new Date(e).toISOString().slice(0,10):t?.format==="integer"?Math.round(e).toLocaleString():Math.abs(e)>=100?e.toLocaleString(void 0,{maximumFractionDigits:0}):Number(e.toPrecision(3)).toString()}function Bu({data:e,x:t,y:n,series:i=DM,xDomain:r,yDomain:a,height:o="100%",padding:s,axis:l=!0,grid:c=!0,props:f,tooltip:u,marks:d,belowMarks:m,xReverse:p=!1,kind:y}){const b=PM(),[w,M]=jt.useState({width:600,height:300}),h={top:12,right:16,bottom:36,left:56,...s},x=Math.max(1,w.width-h.left-h.right),g=Math.max(1,w.height-h.top-h.bottom),S=jt.useMemo(()=>{const B=i.length?i.map(T=>({...T,data:T.data??e})):[{key:"data",value:n,data:e,color:b.palette[0]}],R=B.flatMap(T=>T.data),C=Tf(R.map(T=>Oi(Fi(T,t))),r);p&&C.reverse();const I=Tf(B.flatMap(T=>T.data.map(A=>Oi(Fi(A,T.value??n??"y")))),a),O=d?[]:B.map((T,A)=>({type:y==="scatter"?"scatter":"line",name:T.label??T.key,data:T.data.map(G=>[kr(Oi(Fi(G,t)),C),kr(Oi(Fi(G,T.value??n??"y")),I)]),color:ba(T.color??b.palette[A%b.palette.length]??"#e6c07b"),...y==="scatter"?{symbolSize:6}:{lineStyle:{width:T.props?.strokeWidth??1.5,opacity:T.props?.opacity??.9},...y==="area"?{areaStyle:{opacity:.18}}:{}}}));return{resolved:B,xd:C,yd:I,layers:O,dates:e[0]!=null&&Fi(e[0],t)instanceof Date}},[e,t,n,i,r,a,p,y,!!d,b]),N=jt.useMemo(()=>lh(b,{grid:h,series:S.layers}),[b,S.layers,h.top,h.right,h.bottom,h.left]),v={width:x,height:g,xDomain:S.xd,yDomain:S.yd,xScale:B=>kr(Number(B),S.xd)*x,yScale:B=>(1-kr(B,S.yd))*g,series:{visibleSeries:S.resolved}},F=jt.useMemo(()=>{const B=[];return S.resolved.forEach((R,C)=>{const I=R.color??b.palette[C%b.palette.length]??"#e6c07b";for(const O of R.data){const T=kr(Oi(Fi(O,t)),S.xd)*x,A=(1-kr(Oi(Fi(O,R.value??n??"y")),S.yd))*g;Number.isFinite(T)&&Number.isFinite(A)&&T>=0&&T<=x&&A>=0&&A<=g&&B.push({row:O,x:T,y:A,series:C,color:I,opacity:R.props?.opacity??1})}}),EM(B,y==="scatter")},[S,x,g,t,n,y,b]),P=(B,R=6)=>Array.from({length:Math.max(2,R)},(C,I)=>B[0]+(B[1]-B[0])*I/(Math.max(2,R)-1));return _t.jsxs(NM,{option:N,ariaLabel:`${f?.yAxis?.label??"Value"} by ${f?.xAxis?.label??t}`,height:o,className:"nui-numeric-chart",interactive:!0,onResize:(B,R)=>M(C=>C.width===B&&C.height===R?C:{width:B,height:R}),children:[_t.jsx("svg",{className:"nui-numeric-overlay",width:"100%",height:"100%","aria-hidden":"true",children:_t.jsxs("g",{transform:`translate(${h.left},${h.top})`,children:[l&&P(S.yd,f?.yAxis?.ticks).map(B=>_t.jsxs("g",{transform:`translate(0,${v.yScale(B)})`,children:[c&&_t.jsx("line",{x1:0,x2:x,stroke:"var(--numereng-chart-border)",opacity:.5}),_t.jsx("text",{x:-9,dy:"0.32em",textAnchor:"end",children:bo(B,f?.yAxis,!1)})]},B)),l&&P(S.xd,f?.xAxis?.ticks).map(B=>_t.jsx("text",{x:v.xScale(B),y:g+18,textAnchor:"middle",children:bo(B,f?.xAxis,S.dates)},B)),f?.xAxis?.label&&_t.jsx("text",{x:x/2,y:g+35,textAnchor:"middle",children:f.xAxis.label}),f?.yAxis?.label&&_t.jsx("text",{transform:`translate(${-h.left+12},${g/2}) rotate(-90)`,textAnchor:"middle",children:f.yAxis.label})]})}),_t.jsx(RM,{context:v,index:F,inset:h,scatter:y==="scatter",marks:d,belowMarks:m,tooltip:u===!1?!1:(B,R)=>typeof u=="function"?u({context:B}):_t.jsxs("div",{className:"nui-numeric-default-tooltip",children:[_t.jsx("strong",{children:bo(Oi(Fi(R.row,t)),f?.xAxis,S.dates)}),R.points.map(C=>{const I=S.resolved[C.series];return _t.jsxs("div",{children:[_t.jsx("span",{style:{color:C.color},children:I?.label??I?.key??n??"Value"}),_t.jsx("span",{children:bo(Oi(Fi(C.row,I?.value??n??"y")),f?.yAxis,!1)})]},C.series)})]})})]})}function _M(e){return _t.jsx(Bu,{...e,kind:"line"})}function YM(e){return _t.jsx(Bu,{...e,kind:"area"})}function $M(e){return _t.jsx(Bu,{...e,kind:"scatter"})}export{YM as A,O1 as B,GM as C,OM as F,yu as G,xu as H,LM as I,_M as L,$M as S,VM as T,Mm as X,D0 as a,vi as b,WM as c,GN as d,ff as e,fn as f,UM as g,Lf as h,wo as i,bh as m,Mc as q,cn as u,Nn as v,Mn as w,Cy as x};
