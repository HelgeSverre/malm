// Minimal template runtime for these prototype pages. Not part of the app design.
class DCLogic{constructor(p){this.props=p||{};this.state=this.state||{}}setState(o){this.state=Object.assign({},this.state,o);if(!this._q){this._q=1;setTimeout(()=>{this._q=0;draw()},0)}}}
let inst,tpl;const get=(p,s)=>p.trim().split('.').reduce((a,k)=>a==null?a:a[k],s)??(/^(true|false)$/.test(p.trim())?p.trim()==='true':undefined);
function walk(n,s,out){ if(n.nodeType===3){out.append(n.data.replace(/\{\{(.+?)\}\}/g,(_,p)=>{const v=get(p,s);if(v===undefined)console.log('MISSING',p);return v??''}));return} if(n.nodeType!==1)return; const t=n.localName;
if(t==='helmet'){[...n.children].forEach(c=>{if(!window._h)document.head.append(c.cloneNode(true))});window._h=1;return}
if(t==='sc-if'){if(get(n.getAttribute('value').slice(2,-2),s))n.childNodes.forEach(c=>walk(c,s,out));return}
if(t==='sc-for'){get(n.getAttribute('list').slice(2,-2),s).forEach(i=>n.childNodes.forEach(c=>walk(c,{...s,[n.getAttribute('as')]:i},out)));return}
const e=document.createElementNS(n.namespaceURI,t.replace(/^x-/,""));for(const a of n.attributes){const m=a.value.match(/^\{\{(.+?)\}\}$/);if(m){const v=get(m[1],s);if(v===undefined)console.log('MISSING',m[1]);if(typeof v==='function'){let ev=a.name.slice(2).toLowerCase();if(ev==='change')ev='input';if(ev==='mouseenter')ev='mouseover';e.addEventListener(ev,v)}else e.setAttribute(a.name,v)}else e.setAttribute(a.name,a.value.replace(/\{\{(.+?)\}\}/g,(_,p)=>{const v=get(p,s);if(v===undefined)console.log('MISSING',p);return v}))}
n.childNodes.forEach(c=>walk(c,s,e));if(t==='select')e.value=e.getAttribute('value');if(e.getAttribute('disabled')==='false')e.removeAttribute('disabled');if(t==='textarea')e.value=e.getAttribute('value')||'';out.append(e)}
function draw(){const r=document.createElement('div'),s=inst.renderVals();tpl.childNodes.forEach(c=>walk(c,s,r));
const F='button,a,input,textarea,select,summary',a=document.activeElement,k=a&&a!==document.body?[...document.body.querySelectorAll(F)].indexOf(a):-1,tag=a&&a.localName,sel=a&&'selectionStart'in a?[a.selectionStart,a.selectionEnd]:null,open=[...document.querySelectorAll('details')].map(d=>d.open);
document.body.replaceChildren(r);[...document.querySelectorAll('details')].forEach((d,i)=>{if(open[i])d.open=true});
if(k>=0){const same=[...document.body.querySelectorAll(F)],label=a.getAttribute('aria-label'),n=(label&&same.find(e=>e.localName===tag&&e.getAttribute('aria-label')===label))||(same[k]&&same[k].localName===tag?same[k]:null);if(n){n.focus({preventScroll:true});if(sel&&sel[0]!==null&&n.setSelectionRange)try{n.setSelectionRange(sel[0],sel[1])}catch(e){}}}}
addEventListener('DOMContentLoaded',()=>{tpl=document.querySelector('x-dc');(0,eval)(document.querySelector('[data-dc-script]').textContent+'\nwindow.__C=Component');inst=new window.__C({});draw();inst.componentDidMount&&inst.componentDidMount()});

// Opens the state named in the URL hash. See states.js.
function applyState(){const page=location.pathname.split('/').pop().replace('.html',''),s=(window.STATES[page]||{})[decodeURIComponent(location.hash.slice(1))];if(!s)return;inst.setState(s[1]);if(s[2])setTimeout(()=>{s[2]()},50)}
addEventListener('DOMContentLoaded',()=>setTimeout(applyState,0));addEventListener('hashchange',()=>location.reload());
