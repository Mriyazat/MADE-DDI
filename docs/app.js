'use strict';
const $ = s => document.querySelector(s);
const repo = 'https://github.com/Mriyazat/MADE-DDI';
const chapters = [
  ['order','Drug order','Which drug affects <em>the other?</em>',
   'Drug A slows the breakdown of Drug B. Swap the two records. The answer should still point to Drug B, even though its position has changed.',
   'MADE studies how language models predict drug interactions and explain them using evidence. Try the swap to see why direction matters.'],
  ['evidence','Evidence','Can you trace <em>the claim?</em>',
   'A model reads two drug records and up to five labelled examples of other pairs. It must predict the interaction without seeing the source sentence that describes this pair.',
   'This example paraphrases a generated explanation. The illustrations are schematic. No model runs in your browser.'],
  ['training','Training','Change one field. <em>Keep the words.</em>',
   'Three larger models propose explanations. We check their citations and answers, select a trace and train MADE on both record orders. Then we teach it to prefer one answer over another.',
   'In a controlled comparison, the explanation stays identical. Only a field in the answer changes.'],
  ['check','Checks','Can a model agree <em>and be wrong?</em>',
   'Yes. In 2,129 Both-New cases, MADE got the interaction family right in both orders and gave a consistent direction. In 326 of those cases it pointed to the wrong drug twice.',
   'Explore three different checks on a teaching example. Only the direction check against the reference tells us whether the right drug was identified.'],
  ['results','Results','What changes with <em>new drugs?</em>',
   'A neural network using molecular features led on familiar drugs. MADE led when both drugs were new, with a 17.2 percentage point advantage in exact accuracy.',
   'Each split uses 5,000 sampled pairs and one prediction per order. On Both-New the paired 95% confidence interval for the exact accuracy difference is 15.6 to 18.8 points.'],
  ['copying','Retrieval','Could it just <em>copy a label?</em>',
   'Removing retrieved examples reduced family macro-F1 from 0.533 to 0.178 on Both-Seen. But a fixed vote over their labels cannot explain all the predictions.',
   'These tests leave open how the model combines records and examples, and how much training on explanations contributes.'],
  ['project','Project','Mechanism-Aware Distillation <em>with Evidence</em>',
   'MADE: Training Language Models to Preserve Direction in Evidence-Grounded Drug–Drug Interaction Prediction.',
   'Research use only. Clinical experts checked 200 reference labels against DrugBank descriptions. Generated explanations require independent clinical assessment.']
];
const pct = x => (100*x).toFixed(1)+'%';
const bar = (label,v,orange=false) => '<div class="line"><div class="row"><span>'+label+'</span><b>'+pct(v)+'</b></div><div class="bar"><i class="'+(orange?'orange':'')+'" style="width:'+100*v+'%"></i></div></div>';
const line = (title,body) => '<div class="line"><h3>'+title+'</h3><p>'+body+'</p></div>';
const group = (items,selected) => '<div class="options">'+items.map((label,i)=>'<button aria-pressed="'+(selected===i)+'" data-index="'+i+'">'+label+'</button>').join('')+'</div>';
const step = (n,title,body) => '<div class="line step"><span class="num">'+n+'</span><div><h3>'+title+'</h3><p>'+body+'</p></div></div>';
function molecule(name){
  const a=name==='A', c=a?'#8ee6ce':'#ffb487', dim=a?'#186659':'#963e26';
  const pts=a?[[41,104],[64,65],[109,62],[135,98],[113,140],[66,143],[159,42],[179,86],[161,148],[148,184],[36,36],[26,173],[198,125]]:
    [[31,99],[61,65],[107,72],[123,114],[88,146],[45,138],[143,41],[189,62],[185,109],[160,154],[120,177],[67,182],[76,30],[203,146]];
  const bonds=a?[[0,1],[1,2],[2,3],[3,4],[4,5],[5,0],[2,6],[6,7],[7,3],[4,8],[8,9],[1,10],[5,11],[8,12],[7,12]]:
    [[0,1],[1,2],[2,3],[3,4],[4,5],[5,0],[2,6],[6,7],[7,8],[8,3],[8,9],[9,10],[10,4],[4,11],[1,12],[9,13]];
  return '<svg aria-hidden="true" viewBox="0 0 225 214"><defs><radialGradient id="g'+name+'" cx=".3" cy=".2" r=".85"><stop stop-color="#fff"/><stop offset=".25" stop-color="'+c+'"/><stop offset=".8" stop-color="'+dim+'"/><stop offset="1" stop-color="'+c+'"/></radialGradient></defs><circle cx="112" cy="107" r="99" stroke="'+c+'" stroke-opacity=".23" fill="none" stroke-dasharray="2 5"/>'+
   bonds.map(([i,j])=>'<path d="M'+pts[i]+'L'+pts[j]+'" fill="none" stroke="'+c+'" stroke-opacity=".72" stroke-width="2.4"/>').join('')+
   pts.map(([x,y],i)=>'<circle cx="'+x+'" cy="'+y+'" r="'+[7,12,9,15,9,12,6,9,12,6,8,6,7,5][i]+'" fill="url(#g'+name+')"/>').join('')+'</svg>';
}
function order(reverse){
  const drug=n=>'<div class="drug '+n.toLowerCase()+'">'+molecule(n)+'<strong>Drug '+n+'</strong></div>';
  return '<div id="experiment"><div class="row"><small>Illustrative pair</small><button id="swap" aria-pressed="'+reverse+'">⇄ &nbsp; Swap records</button></div><div class="pair">'+drug(reverse?'B':'A')+
    '<div class="flow"><span>affects</span><svg viewBox="0 0 108 24" aria-hidden="true" style="transform:rotate('+(reverse?180:0)+'deg)"><path d="M3 12H102M92 3L102 12L92 21" fill="none" stroke="currentColor" stroke-width="2"/></svg></div>'+
    drug(reverse?'A':'B')+'</div><div class="readout"><div><small>Direction label</small><p>'+(reverse?'Second → first':'First → second')+'</p></div><div><small>Drug affected</small><p class="b">Drug B · '+(reverse?'first':'second')+' record</p></div></div></div>';
}
function evidence(n){
  const sources=['A’s record says that A blocks an enzyme.','B’s record says that this enzyme breaks down B.','The protein identifier is shared by both records.'];
  return '<small>Inspect a step</small>'+group(['1 · Drug A','2 · Drug B','3 · Link'],n)+
  '<h2>'+['Drug A blocks an enzyme.','The enzyme breaks down Drug B.','Both records refer to the same enzyme.'][n]+'</h2>'+
  line('Evidence in the input',sources[n])+line('Predicted mechanism','Drug A slows the breakdown of Drug B.')+
  '<p class="note">Finding a cited identifier tells us where to look. A reader must still check whether it supports the claim.</p>';
}
function training(n){
  return '<small>Two stages of training</small>'+group(['Direction penalty','Controlled errors'],n)+(n?
    line('Shared explanation','A blocks an enzyme that breaks down B.')+line('<span class="a">Preferred answer</span>','A affects B.')+line('<span class="b">Edited answer</span>','B affects A.')+
    '<p class="note">Removing direction reversals from preference training reduced validation agreement from 89.2% to 84.2%. Comparisons receive more weight when step scores favour the preferred answer.</p>':
    '<h2>Where should the penalty apply?</h2>'+bar('Whole explanation',.788,true)+bar('Family and direction',.823,true)+bar('Direction only',.871)+
    '<p class="note">Direction agreement on validation pairs with the right family in both orders, at the same penalty weight (0.1). Constraining only the direction leaves the wording free to vary.</p>');
}
function checks(n){
  const item=(ok,t,d)=>step(ok?'✓':'×','<span class="'+(ok?'a':'b')+'">'+t+'</span>',d);
  return '<small>Reference · A affects B</small>'+group(['Correct','Wrong twice','Inconsistent'],n)+
    '<div class="row"><h2>A, B &nbsp; '+(n===1?'←':'→')+'</h2><h2>B, A &nbsp; '+(n?'→':'←')+'</h2></div>'+
    item(true,'Citation coverage','Every step cites an identifier in the records.')+
    item(n!==2,'Consistency',["Both point to B.","Both point to A.","The predictions disagree."][n])+
    item(!n,'Direction correctness',["Both match the reference.","Neither matches the reference.","Only the first order matches."][n]);
}
function results(n){
  const labels=Object.keys(scores), s=scores[labels[n]];
  return '<small>Test split</small>'+group(labels,n)+
  '<h3>'+['Random pairs within each family. Both drugs were familiar in all but 14 of 145,401 test pairs.','At least one drug is in the test group. This includes the entire Both-New test set before sampling.','Both drugs belong to the held-out test group.'][n]+'</h3>'+
  '<p class="note">Exact accuracy · family, subtype and direction all correct</p>'+
  bar('MADE',s.MADE.exact)+bar('Multi-head MLP',s.MLP.exact,true)+
  line('Direction agreement',pct(s.MADE.agreement)+' for MADE and '+pct(s.MLP.agreement)+' for the MLP, each on its own pairs with the right family in both orders.')+
  '<a class="a" href="results.json">View aggregate data ↗</a>';
}
function copy(n){
  const item=(v,t)=>'<div><small>'+t+'</small><div class="big">'+v+'</div></div>';
  return '<small>Label-only limits · Both-New</small>'+group(['Direction','Subtype'],n)+
  '<div class="stats">'+item(n?'0':'0%','Copying limit')+item(n?'43':'58.7%','MADE')+'</div>'+
  (n?line('Can a vote recover an absent subtype?','A vote can only choose a subtype that occurs in the examples. MADE recovered the missing subtype in 43 of 1,316 such cases.'):
  line('Can a fixed vote get both orders right?','The retrieved labels stay fixed while the correct direction flips. A deterministic rule using only these labels must miss at least one order. MADE got both right on 2,531 of 4,313 one-way pairs.'))+
  '<p class="note">These checks use voting over multiple model responses. The results chapter reports single-pass predictions.</p>';
}
function project(){
  return '<small>Explore the research</small><div class="stats"><div class="big">1,453,987</div></div><p>DrugBank pairs · 7 families · 147 subtypes</p><br>'+
    [['Implementation','Python modules and tests',repo],['Training objectives','Direction penalty and preference loss',repo+'/blob/main/src/objectives.py'],['Reproduce the checks','Local instructions and input requirements',repo+'/blob/main/REPRODUCE.md'],['Reported results','Single-pass counts and intervals','results.json']].map(([t,d,u])=>'<a class="articleLink" href="'+u+'"><div><b>'+t+'</b><br><span>'+d+'</span></div>↗</a>').join('');
}
let chapter=0, selection=0, scores;
const templates=[order,evidence,training,checks,results,copy,project];
const stage=$('#stage');
function panel(focus){
  const el=$('#panel');
  el.innerHTML=templates[chapter](selection);
  if(focus) el.querySelector(focus)?.focus({preventScroll:true});
}
function show(){
  chapter=Math.max(0,chapters.findIndex(c=>'#'+c[0]===location.hash));
  const [,name,title,lead,note]=chapters[chapter];
  selection=chapter===4?2:0;
  $('.progress').innerHTML=chapters.map(([id,n],i)=>'<a '+(i===chapter?'aria-current="step"':'')+' aria-label="'+n+'" href="#'+id+'"><b>0'+(i+1)+'</b>'+n+'</a>').join('');
  stage.innerHTML='<article><div class="eyebrow">0'+(chapter+1)+' &nbsp;/&nbsp; '+name+'</div><h1 tabindex="-1">'+title+'</h1><p class="lead">'+lead+'</p><p class="note">'+note+'</p></article><section aria-label="'+name+' example" id="panel" aria-live="polite" class="box '+(chapter?'pad':'')+'"></section>';
  panel();
  $('.back').disabled=!chapter;
  $('#location').textContent=(chapter+1)+' / '+chapters.length+' chapters';
  $('.next').textContent=chapter===6?'Start again ↺':chapters[chapter+1][1]+' →';
  window.scrollTo(0,0);
}
stage.addEventListener('click',e=>{
  const b=e.target.closest('button'); if(!b)return;
  if(b.id==='swap'){selection=1-selection; panel('#swap');}
  else {selection=Number(b.dataset.index);panel('[data-index="'+selection+'"]');}
});
function go(step){location.hash=chapters[(chapter+step+7)%7][0];}
$('.back').onclick=()=>go(-1);
$('.next').onclick=()=>go(1);
document.addEventListener('keydown',e=>{
  if(e.metaKey||e.altKey||e.ctrlKey||!scores)return;
  if(e.key==='ArrowRight')go(1);
  if(e.key==='ArrowLeft'&&chapter)go(-1);
});
fetch('results.json').then(r=>r.json()).then(data=>{
  scores=data;show();window.addEventListener('hashchange',show);
}).catch(()=>{stage.textContent='Could not load the results. Please reload the site or open the GitHub repository.'});
