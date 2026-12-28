// Schematic ball-and-stick models. All coordinates are illustrative.
function renderMolecule(canvas, variant, paused) {
  const ctx = canvas.getContext('2d');
  const warm = variant === 'B';
  const atoms = [], bonds = [];
  function add(x,y,z,size=10,accent=false){
    atoms.push({x,y,z,size,accent});
    return atoms.length-1;
  }
  function connect(i,j){bonds.push([i,j])}
  function ring(cx,cy,cz,r,tilt,phase){
    const base=atoms.length;
    for(let i=0;i<6;i++){
      const a=phase+i*Math.PI/3;
      add(cx+r*Math.cos(a),cy+r*Math.sin(a)*Math.cos(tilt),cz+r*Math.sin(a)*Math.sin(tilt),i%2?10:12,i===1||i===4);
      connect(base+i,base+(i+1)%6);
    }
  }
  ring(-32,8,0,40,warm?-.86:.4,warm?0:.24);
  ring(37,-14,7,30,warm?.28:-.94,warm?.45:0);
  connect(0,9);
  for(const [base,dx,dy,dz,r] of [[1,0,29,15,9],[2,-14,12,27,8],[3,-22,-9,-17,7],[4,-10,-32,13,12],[5,6,-18,-31,8],[6,24,-9,19,11],[7,22,18,-19,8],[8,-5,33,11,12],[10,-11,-21,23,7],[11,7,-18,-19,9]]){
    const {x,y,z}=atoms[base];
    connect(base,add(x+dx,y+dy,z+(warm?-dz:dz),r,r>9));
  }
  connect(19,add(21,73,-14,7,true));
  if(warm)connect(15,add(-39,-68,-20,7,true));
  let yaw=warm?-.33:.17, pitch=warm?-.4:.2, drag, frame, last=0;
  const spheres=[false,true].map(accent=>{
    const img=document.createElement('canvas');
    img.width=img.height=96;
    const c=img.getContext('2d'),g=c.createRadialGradient(32,24,2,48,48,48);
    const colors=accent?(warm?['#fff4df','#ffbe90','#ff7436','#a73110','#4e1c12','#e58560']:['#fff','#d3d6ff','#a0a9ff','#4a5394','#141531','#a6afff']):['#fff','#f5f3ed','#bcbab6','#5b5a5c','#212124','#aaa9a9'];
    [0,.15,.42,.72,.91,1].forEach((v,i)=>g.addColorStop(v,colors[i]));
    c.fillStyle=g;c.beginPath();c.arc(48,48,47,0,Math.PI*2);c.fill();
    return img;
  });
  function draw(){
    const scale=canvas.width/244;
    ctx.setTransform(scale,0,0,scale,canvas.width/2,canvas.height/2);
    ctx.clearRect(-122,-122,244,244);
    const pts=atoms.map(p=>{
      const x=Math.cos(yaw)*p.x+Math.sin(yaw)*p.z,z0=Math.cos(yaw)*p.z-Math.sin(yaw)*p.x;
      const y=Math.cos(pitch)*p.y-z0*Math.sin(pitch),z=Math.sin(pitch)*p.y+z0*Math.cos(pitch);
      const k=440/(440-z);
      return {x:x*k,y:y*k,z,r:p.size*k,accent:p.accent};
    });
    const parts=pts.map(a=>({a,z:a.z}));
    for(const [i,j] of bonds){
      const a=pts[i],b=pts[j];
      parts.push({a,b,z:Math.min(a.z,b.z)-.1});
    }
    for(const {a,b,z} of parts.sort((l,r)=>l.z-r.z)){
      ctx.globalAlpha=Math.min(1,.85+z/240);
      if(b){
        const dx=a.y-b.y,dy=b.x-a.x,k=2/Math.max(.01,Math.hypot(dx,dy));
        const g=ctx.createLinearGradient(a.x-dx*k,a.y-dy*k,a.x+dx*k,a.y+dy*k);
        g.addColorStop(0,'#454347');g.addColorStop(.4,'#dbd6d0');g.addColorStop(1,'#49484b');
        ctx.lineWidth=3.6;ctx.strokeStyle=g;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
      }else ctx.drawImage(spheres[+a.accent],a.x-a.r,a.y-a.r,2*a.r,2*a.r);
    }
  }
  function loop(t){
    if(!drag && t-last>32){
      yaw+=(warm?-1:1)*Math.min(t-last,50)*.00025;
      last=t;draw();
    }
    frame=requestAnimationFrame(loop);
  }
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    yaw+=(e.clientX-drag[0])*.015;pitch-=(e.clientY-drag[1])*.015;
    drag=[e.clientX,e.clientY];draw();
  };
  canvas.onlostpointercapture=()=>{drag=null};
  function stop(){cancelAnimationFrame(frame)}
  function play(){stop();draw();if(!paused()&&!document.hidden)frame=requestAnimationFrame(loop)}
  play();
  document.addEventListener('visibilitychange',play);
  return {play,dispose(){stop();document.removeEventListener('visibilitychange',play)}};
}
