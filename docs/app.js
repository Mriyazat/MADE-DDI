'use strict';
const $ = selector => document.querySelector(selector);
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let quiet = reduced.matches;
let scores, current, frame, pending;
const chapters = [
  ['order','Drug order','Which drug affects <em>the other?</em>',
   'Drug A slows the breakdown of Drug B. Swap the records and watch what changes.',
   'MADE is a 7B language model that predicts and explains drug interactions. We train it on both orders and apply a consistency penalty only to the direction field.',
   ['+8.3 percentage points','in validation agreement for direction alone versus the whole trace, among pairs with the correct family in both orders.','training']],
  ['evidence','Evidence','How do two records <em>connect?</em>',
   'The model sees two records and up to five labelled examples involving other drugs. We withhold the sentence describing this interaction.',
   'Three teachers propose explanations. Checks and reward scores select one complete explanation and answer. Agreement among teachers helps determine its training weight.',
   ['Follow the citations','A valid identifier tells you where to look. You still need to check how the explanation uses it.']],
  ['training','Direction','Where should we enforce <em>consistency?</em>',
   'The interaction type stays fixed. The position of the affected drug changes. Two explanations can describe the same event with different words.',
   'We supervise both complete responses. The extra penalty compares direction probabilities after swapping the two one-way labels back into alignment.',
   ['Why it matters','Compare the three penalty settings at the same weight. Targeting direction alone gave the highest agreement.']],
  ['preference','Preferences','One explanation. <em>Two answers.</em>',
   'We create a training comparison by changing a single answer field. Both candidates have exactly the same explanation, so the model cannot choose by writing style.',
   'We give a comparison more weight when the reward model favours the preferred answer by a larger margin. This raised validation family macro-F1 from 0.727 with equal weights to 0.797.',
   ['Try removing an error','The two tests remove different kinds of edited answers during preference training. Watch which score changes most.']],
  ['check','Checks','Can a model agree <em>and be wrong?</em>',
   'On Both-New, MADE identified the correct family in both orders for 2,303 pairs. Of these, 2,129 predictions kept the same direction after alignment.',
   'Compare those consistent directions with the reference. Then switch to citations to see what a complete set of references can tell us.',
   ['Three different questions','Do the two orders agree? Does the answer match the reference? Can a reader find each citation?']],
  ['results','Results','What changes with <em>new drugs?</em>',
   'A neural network using molecular features led on familiar drugs. The ranking reversed when both drugs were new.',
   'Each split uses 5,000 sampled pairs. Exact joint accuracy requires a correct family, subtype and direction in the original order. We use one prediction per order.',
   ['+17.2 percentage points','in exact joint accuracy over the multi-head MLP on Both-New. The paired 95% confidence interval runs from 15.6 to 18.8 points.']],
  ['copying','Retrieval','Could a vote <em>explain it?</em>',
   'Removing retrieved examples dropped family macro-F1 from 0.533 to 0.178 on Both-Seen. Can the model simply copy the retrieved labels?',
   'Both orders retrieve identical labels. A fixed vote over those labels must repeat its answer, but the correct one-way direction must reverse.',
   ['What this rules out','Copying alone cannot explain all predictions. These tests cannot tell us how often MADE copies an available label.']],
  ['project','Takeaway','The label flips. <em class="b">Drug&nbsp;B stays affected.</em>',
   'Both explanations say that Drug A slows the breakdown of Drug B. Only the wording and record order change.',
   'Direction agreement was highest when we constrained direction alone. A consistent answer can still be wrong.',
   ['Research use','The examples are illustrative. No model runs in your browser. Two clinical experts checked 200 reference labels. Generated explanations still need independent assessment.']]
];
const pct = n => (100*n).toFixed(1)+'%';
const count = n => n.toLocaleString('en-US');
const group = (id,items,active=0) => `<div class="options" id="${id}">${items.map((t,i)=>`<button aria-pressed="${i===active}">${t}</button>`).join('')}</div>`;
function controls(id,fn,initial=0){
  const buttons=[...$('#'+id).children];
  buttons.forEach((b,i)=>b.onclick=()=>{
    buttons.forEach(btn=>btn.setAttribute('aria-pressed',btn===b));
    fn(i);
  });
  fn(initial);
}
function move(element,keys,ms=560,delay=0){
  if(quiet) return;
  element.getAnimations().forEach(anim=>anim.cancel());
  element.animate(keys,{duration:ms,delay,easing:'cubic-bezier(.2,.68,.22,1)',fill:'backwards'});
}
function reveal(el,delay=0){
  move(el,[{opacity:0,transform:'translateY(9px)'},{opacity:1,transform:'none'}],480,delay);
}
function meter(id,title){
  return `<div id="${id}" class="meter"><div class="row"><span>${title}</span><b></b></div><div class="bar"><i></i></div></div>`;
}
function setMeter(id,value,text){
  const el = $('#'+id);
  el.querySelector('b').textContent=text;
  el.querySelector('i').style.transform='scaleX('+value+')';
}
function molecule(name,id=name){
  const a=name==='A', c=a?'#8ee6ce':'#ffb487', dim=a?'#186659':'#963e26';
  const pts=a?[[41,104],[64,65],[109,62],[135,98],[113,140],[66,143],[159,42],[179,86],[161,148],[148,184],[36,36],[26,173],[198,125]]:
    [[31,99],[61,65],[107,72],[123,114],[88,146],[45,138],[143,41],[189,62],[185,109],[160,154],[120,177],[67,182],[76,30],[203,146]];
  const bonds=a?[[0,1],[1,2],[2,3],[3,4],[4,5],[5,0],[2,6],[6,7],[7,3],[4,8],[8,9],[1,10],[5,11],[8,12],[7,12]]:
    [[0,1],[1,2],[2,3],[3,4],[4,5],[5,0],[2,6],[6,7],[7,8],[8,3],[8,9],[9,10],[10,4],[4,11],[1,12],[9,13]];
  return '<svg aria-hidden="true" viewBox="0 0 225 214"><defs><radialGradient id="g'+id+'" cx=".3" cy=".2" r=".85"><stop stop-color="#fff"/><stop offset=".25" stop-color="'+c+'"/><stop offset=".8" stop-color="'+dim+'"/><stop offset="1" stop-color="'+c+'"/></radialGradient></defs><circle cx="112" cy="107" r="99" stroke="'+c+'" stroke-opacity=".23" fill="none" stroke-dasharray="2 5"/>'+
   bonds.map(([i,j])=>'<path d="M'+pts[i]+'L'+pts[j]+'" fill="none" stroke="'+c+'" stroke-opacity=".72" stroke-width="2.4"/>').join('')+
   pts.map(([x,y],i)=>'<circle cx="'+x+'" cy="'+y+'" r="'+[7,12,9,15,9,12,6,9,12,6,8,6,7,5][i]+'" fill="url(#g'+id+')"/>').join('')+'</svg>';
}
function intro(panel){
  const drug=n=>`<div class="drug ${n.toLowerCase()}">${molecule(n)}<strong>Drug ${n}</strong></div>`;
  panel.innerHTML=`<div id="experiment"><div class="row"><small>Illustrative pair</small><button id="swap" aria-pressed="false">⇄ &nbsp; Swap records</button></div>
  <div class="pair">${drug('A')}<div class="flow"><span>affects</span><svg viewBox="0 0 108 24" aria-hidden="true"><path d="M3 12H102M92 3L102 12L92 21" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="5" cy="12" r="4" fill="var(--a)"/></svg></div>${drug('B')}</div>
  <div class="readout" aria-live="polite"><div><small>Direction label</small><p id="pos">First → second</p></div><div><small>Drug affected</small><p class="b">Drug B</p></div></div>
  <div class="sentence">Drug <b class="a">A</b> slows the breakdown of Drug <b class="b">B</b>.</div></div>`;
  const left=$('.drug.a'),right=$('.drug.b');
  let reversed=false;
  function swap(){
    clearTimeout(pending);
    reversed=!reversed;
    $('#swap').setAttribute('aria-pressed',reversed);
    const offset=right.offsetLeft-left.offsetLeft;
    [left,right].forEach((el,i)=>{
      const end=(reversed?1:0)*(i?-offset:offset);
      const start=el.getBoundingClientRect().left-$('.pair').getBoundingClientRect().left-el.offsetLeft;
      el.style.transform=`translateX(${end}px)`;
      move(el,[{transform:`translateX(${start}px)`},{transform:`translate(${(start+end)/2}px,${i?22:-22}%) scale(.63)`,offset:.5},{transform:el.style.transform}],880);
    });
    const arrow=$('.flow svg');
    arrow.style.transform=reversed?'scaleX(-1)':'none';
    move($('.flow'),[{opacity:1},{opacity:0,offset:.08},{opacity:0,offset:.64},{opacity:1}],900);
    $('#pos').textContent=reversed?'Second → first':'First → second';
    reveal($('#pos'),350);
  }
  $('#swap').onclick=swap;
  // One demonstration on entry. A manual swap always takes priority.
  if(!quiet) pending=setTimeout(swap,3200);
}
function evidence(panel){
  panel.innerHTML=`<small>Paraphrased explanation · Both-New</small>
    <div class="sources"><div><b class="a">Drug A</b><span>Blocks an enzyme</span></div><div><b class="b">Drug B</b><span>Broken down by an enzyme</span></div></div>
    <svg class="paths" viewBox="0 0 400 65" aria-hidden="true">
      <path d="M98 0V10 Q98 32 124 32 H175 Q200 32 200 60" stroke="var(--a)"/>
      <path d="M302 0V10 Q302 32 276 32 H225 Q200 32 200 60" stroke="var(--b)"/>
    </svg>
    <div class="bridge">Same enzyme identifier</div>
    <div class="infer">↓<p>Drug A slows the breakdown of Drug B.</p></div>
    <div class="row"><button id="trace">↻ Trace the link</button><span id="pathStatus" role="status"></span></div>`;
  function trace(){
    clearTimeout(pending);
    const items=[...panel.querySelectorAll('.sources div,.paths path,.bridge,.infer')];
    items.forEach((el,i)=>{
      if(el.tagName==='path'){
        const len=el.getTotalLength();
        move(el,[{strokeDasharray:len,strokeDashoffset:len},{strokeDasharray:len,strokeDashoffset:0}],850,900+(i-2)*180);
      }else reveal(el,[0,400,0,0,1860,2480][i]);
    });
    $('#pathStatus').textContent='Reading both records…';
    pending=setTimeout(()=>$('#pathStatus').textContent='3 of 3 steps cite the input',quiet?0:2800);
  }
  $('#trace').onclick=trace; trace();
}
function training(panel){
  panel.innerHTML=`<small>Apply the consistency penalty to…</small>
   ${group('scope',['Whole explanation','Family + direction','Direction only'],2)}
   <div class="sequences">
   ${['A, B','B, A'].map((s,i)=>`<div><small>Order ${s}</small><div class="tokens"><span>Metabolism</span><span>${i?'Second → first':'First → second'}</span></div><p>${i?'Drug B breaks down more slowly because of A.':'Drug A slows the breakdown of Drug B.'}</p></div>`).join('')}
   </div><div aria-live="polite">${meter('scopeScore','Direction agreement')}<p id="scopeDetail" class="detail"></p></div>
   <small>Validation · correct family in both orders · λ = 0.1</small>`;
  controls('scope',i=>{
    panel.dataset.scope=i;
    const v=[.788,.823,.871][i];
    setMeter('scopeScore',v,pct(v));
    $('#scopeDetail').textContent=['The penalty also constrains how the explanation is worded.','The penalty covers family and direction. The wording can vary.','Only direction is constrained. Agreement rose from 78.8% to 87.1% compared with the whole explanation.'][i];
    reveal($('#scopeDetail'));
  },2);
}
function preference(panel){
  panel.innerHTML=`<small>Controlled edits · illustrative example</small>
  <div class="fixed">“A blocks the enzyme that breaks down B.”</div>
  <div class="answer"><small>Preferred</small><span>Metabolism</span><span>A → B</span></div>
  <div class="answer" id="edit"><small>Edited</small><span>Metabolism</span><span>B → A</span></div>
  <div class="rule"></div><small>Which comparisons go into training?</small>
  ${group('errors',['All edits','No reversals','No family swaps'])}
  <div aria-live="polite">${meter('agr','Direction agreement')}${meter('fam','Family macro-F1')}<p class="detail" id="errorDetail"></p></div>
  <small>Validation · reward-weighted preferences</small>`;
  controls('errors',i=>{
    const [agr,fam]=[[.892,.797],[.842,.785],[.871,.748]][i];
    const family=i===2;
    const edit=$('#edit');
    edit.children[0].textContent=i?'Omitted':'Edited';
    edit.children[1].textContent=family?'Excretion':'Metabolism';
    edit.children[2].textContent=family?'A → B':'B → A';
    edit.classList.toggle('excluded',i!==0);
    for(const j of [1,2]) edit.children[j].classList.toggle('changed',j===(family?1:2));
    reveal(edit.children[family?1:2]);
    setMeter('agr',agr,pct(agr));setMeter('fam',fam,fam.toFixed(3));
    $('#errorDetail').textContent=['The explanation stays fixed. The edited answer reverses which drug is affected.','Without reversed answers, direction agreement fell by 5.0 percentage points.','Without family swaps, family macro-F1 fell by 0.049. Edits to the adverse-risk family were retained.'][i];
  });
}
function checks(panel){
  panel.innerHTML=`<small>Both-New · one dot per pair</small>
    ${group('checkSet',['Consistent direction','Complete citations'])}
    <h2 id="pool"></h2><canvas width="1080" height="358" aria-hidden="true"></canvas>
    <div id="splitCounts" class="row" aria-live="polite"></div>
    <button class="primary" id="compare">Check against reference</button>
    <p class="detail" id="verdict"></p>`;
  const c=$('canvas'),ctx=c.getContext('2d');
  let index=0,exposed=false;
  function paint(){
    const n=index?4511:2129,good=index?1827:1803;
    const cols=index?120:82, pitch=1080/cols;
    $('#pool').textContent=index?'4,511 traces with citations at every step':'2,129 directions agree';
    $('#compare').textContent=exposed?'↻ Reset dots':'Check against reference';
    $('#splitCounts').innerHTML=exposed?`<span class="a">${count(good)} correct</span><span class="b">${count(n-good)} ${index?'incorrect':'wrong twice'}</span>`:'<span>Reference answers hidden</span>';
    $('#verdict').textContent=exposed?(index?'Only 40.5% of these predictions matched the family, subtype and direction in the original order.':'In 326 cases both orders gave the same wrong direction, even though both got the family right.'):(index?'How often do all three answer fields match the reference when every mechanism step cites the input?':'How many of these directions match the reference in both orders?');
    cancelAnimationFrame(frame);
    const start=performance.now();
    function draw(t){
      const u=quiet?1:Math.max(0,Math.min(1,(t-start)/1050));
      ctx.clearRect(0,0,1080,358);
      for(let i=0;i<n;i++){
        const x=i%cols,y=Math.floor(i/cols);
        const on=(x/cols*.72+y*pitch/358*.28)<=u;
        ctx.fillStyle=exposed&&on?(i<good?'#8ee6ce':'#ffb487'):(on||exposed?'#aabccc':'#30404b');
        ctx.beginPath();ctx.arc((x+.5)*pitch,(y+.5)*pitch,pitch*.34,0,Math.PI*2);ctx.fill();
      }
      if(u<1) frame=requestAnimationFrame(draw);
    }
    draw(start);
  }
  controls('checkSet',i=>{index=i;exposed=false;paint()});
  $('#compare').onclick=()=>{exposed=!exposed;paint()};
}
function results(panel){
  const labels=Object.keys(scores);
  panel.innerHTML=`<small>Single-pass results · 5,000 pairs per split</small>
    ${group('metric',['Exact joint accuracy','Direction agreement'])}
    <div class="legend"><span class="a">● MADE</span> <span class="b">◆ Multi-head MLP</span></div>
    <svg viewBox="0 0 454 212" class="chart" aria-hidden="true"></svg>
    ${group('split',labels,2)}
    <div aria-live="polite"><div id="exact" class="row"></div><p id="definition" class="detail"></p></div>
    <a class="a" href="results.json">Aggregate data ↗</a>`;
  let metric='exact',split=2;
  function report(){
    const s=scores[labels[split]];
    $('#exact').innerHTML=`<b class="a">MADE ${pct(s.MADE[metric])}</b><b class="b">MLP ${pct(s.MLP[metric])}</b>`;
    $('#definition').textContent=metric==='exact'?['Pair-level split. All but 14 of 145,401 test pairs combine two familiar drugs.','At least one drug is in the test group. The full test set includes Both-New before sampling.','Both drugs are in the held-out test group. MADE got all three fields right for 1,944 pairs, versus 1,083 for the MLP.'][split]:
      `Agreement uses pairs with the right family in both orders. MADE had ${count(s.MADE.eligible)} eligible pairs and the MLP had ${count(s.MLP.eligible)}. Agreement can include errors.`;
    $('.spot').setAttribute('x',40+split*165);
    reveal($('#exact'));
  }
  function plot(){
    const y=v=>190-166*v;
    const lines=[0,.25,.5,.75,1].map(v=>`<text x="1" y="${y(v)+4}">${v*100}%</text><path d="M41 ${y(v)}H451" stroke="#36434c"/>`);
    $('.chart').innerHTML=lines.join('')+'<rect class="spot" y="4" width="76" height="205" rx="8" fill="#ffffff09"/>'+
    ['MADE','MLP'].map((model,j)=>{
      const p=labels.map((s,i)=>[78+165*i,y(scores[s][model][metric]),scores[s][model][metric]]);
      return `<g fill="var(--${j?'b':'a'})"><path class="trend" pathLength="1" stroke="var(--${j?'b':'a'})" fill="none" stroke-width="3" d="M${p.map(([x,h])=>[x,h].join(' ')).join(' L')}"/>${p.map(([x,h,v],i)=>`<g class="point" transform="translate(${x} ${h})" style="--i:${i}">${j?'<path d="M-6 0L0 -6 6 0 0 6Z"/>':'<circle r="5"/>'}<text y="${j===(metric==='exact'&&i===0?1:0)?-11:21}" text-anchor="middle">${pct(v)}</text></g>`).join('')}</g>`;
    }).join('');
    report();
  }
  controls('metric',i=>{metric=i?'agreement':'exact';plot()});
  controls('split',i=>{split=i;report()},2);
}
function copying(panel){
  panel.innerHTML=`<small>Two limits of label copying</small>${group('limit',['Direction','Subtype'])}<div id="proof"></div>`;
  controls('limit',i=>{
    const values=i?['X','X','Z','Y','X']:['→','→','←','→','←'];
    $('#proof').innerHTML=`<small>Illustrative retrieved labels</small><div class="votes">${values.map((v,k)=>`<span style="--i:${k}">${v}</span>`).join('')}</div>
    ${i?'<div class="fixed">The reference subtype is <b class="b">W</b>. No vote among X, Y and Z can return it.</div>':
    '<div class="row duel"><span id="pairLabel"></span><button id="flip">⇄ Swap query</button></div><div class="row outcome"><span>Fixed vote &nbsp; →</span><b id="needed"></b></div>'}
    <div class="rule"></div>
    <small>Both-New · ${i?'missing subtype recovered':'direction correct in both orders'}</small>
    <div class="stats"><div><small>Label vote limit</small><div class="big">${i?'0':'0%'}</div></div><div><small>MADE</small><div class="big a">${i?'43':'58.7%'}</div></div></div>
    <p class="detail">${i?'MADE recovered 43 of 1,316 missing subtypes. Each is a counterexample to pure voting.':'MADE got both orders right for 2,531 of 4,313 one-way pairs.'} These tests use voting over multiple model responses.</p>`;
    if(!i){
      let reverse=false;
      function flip(){
        $('#pairLabel').textContent=reverse?'Order B, A':'Order A, B';
        $('#needed').innerHTML=reverse?'<span class="b">Required ← &nbsp; ×</span>':'<span class="a">Required → &nbsp; ✓</span>';
        reveal($('#needed'));reveal($('#pairLabel'));
      }
      $('#flip').onclick=()=>{reverse=!reverse;flip()};flip();
    }
  });
}
function takeaway(panel){
  function order(reverse){
    const drug = name => '<span class="endDrug '+name.toLowerCase()+'">'+molecule(name,name+(reverse?2:1))+'<b>Drug '+name+'</b></span>';
    const label=reverse?'Second → first':'First → second';
    const sentence=reverse?'Drug B breaks down more slowly because of Drug A.':'Drug A slows the breakdown of Drug B.';
    return '<div class="endOrder"><div class="endPair">'+drug(reverse?'B':'A')+
      '<div><small>'+label+'</small><svg aria-hidden="true" viewBox="0 0 130 18" class="'+(reverse?'reverse':'')+'"><path d="M1 9H127M119 1L127 9L119 17" stroke="currentColor" fill="none" stroke-width="1.5"/></svg></div>'+
      drug(reverse?'A':'B')+'</div><p>'+sentence+'</p></div>';
  }
  panel.innerHTML='<small>One interaction · two orders</small>'+order(false)+order(true);
  panel.querySelectorAll('.endOrder').forEach((el,i)=>reveal(el,180*i));
}
const stages=[intro,evidence,training,preference,checks,results,copying,takeaway];
const stage=$('#stage');
function show(){
  clearTimeout(pending);cancelAnimationFrame(frame);
  current=Math.max(0,chapters.findIndex(c=>'#'+c[0]===location.hash));
  const [,name,title,lead,note,call]=chapters[current];
  $('.progress').innerHTML=chapters.map(([id,n],i)=>`<a ${i===current?'aria-current="step"':''} aria-label="${n}" href="#${id}"><b>0${i+1}</b>${n}</a>`).join('');
  stage.innerHTML=`<article><div class="eyebrow">0${current+1} &nbsp;/&nbsp; ${name}</div><h1 tabindex="-1">${title}</h1><p class="lead">${lead}</p><p class="note">${note}</p>
    <div class="take"><strong>${call[0]}</strong> ${call[1]} ${call[2]?`<a href="#${call[2]}">Explore the experiment →</a>`:''}</div></article>
    <section aria-label="${name} example" id="panel" class="box ${current?'pad':''}"></section>`;
  const final=chapters[current][0]==='project';
  stage.classList.toggle('closing', final);
  if(final){
    $('#panel').setAttribute('aria-label','Same interaction in two input orders');
    $('.take').insertAdjacentHTML('beforebegin','<p class="paperTitle">MADE: Single-Token Consistency Training for Evidence-Grounded Drug–Drug Interaction Prediction</p>');
  }
  stages[current]($('#panel'));
  $('.back').disabled=!current;
  $('#location').textContent=(current+1)+' / '+chapters.length;
  $('#progressLine').style.width=100*(current+1)/chapters.length+'%';
  $('.next').textContent=current===chapters.length-1?'Start again ↺':chapters[current+1][1]+' →';
  window.scrollTo(0,0);
}
function go(step){location.hash=chapters[(current+step+chapters.length)%chapters.length][0];}
$('.back').onclick=()=>go(-1);
$('.next').onclick=()=>go(1);
document.addEventListener('keydown',e=>{
  if(e.metaKey||e.altKey||e.ctrlKey||!scores)return;
  if(e.key==='ArrowRight')go(1);
  if(e.key==='ArrowLeft'&&current)go(-1);
});
function motion(){
  document.body.classList.toggle('quiet',quiet);
  $('#motion').textContent=quiet?'▷ Motion off':'Ⅱ Motion on';
  $('#motion').setAttribute('aria-pressed',!quiet);
  if(quiet){
    clearTimeout(pending);
    if($('#pathStatus'))$('#pathStatus').textContent='3 of 3 steps cite the input';
    document.getAnimations().forEach(a=>a.cancel());
  }
}
$('#motion').onclick=()=>{quiet=!quiet;motion()};
reduced.onchange=e=>{quiet=e.matches;motion()};motion();
fetch('results.json').then(r=>r.json()).then(data=>{
  scores=data;show();window.addEventListener('hashchange',show);
}).catch(()=>{stage.textContent='Could not load the results. Please reload the site or open the GitHub repository.'});
