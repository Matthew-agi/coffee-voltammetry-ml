<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Decay timing | Coffee voltammetry</title>
<style>
*{box-sizing:border-box}body{background:#f2f4f3;color:#193247;font:16px/1.5 system-ui;margin:0}main{max-width:960px;margin:30px auto;padding:0 16px}h1{font-size:clamp(26px,4vw,38px);letter-spacing:-.04em;line-height:1.2;margin:.3em 0}small{color:#00796b;font-weight:700;letter-spacing:.12em}article{padding:18px;background:white;border:1px solid #dfe5e7;border-radius:14px}nav{display:flex;flex-wrap:wrap;gap:15px}label{display:flex;flex-direction:column;font-size:13px;font-weight:bold;gap:4px}select{padding:8px;border:1px solid #b9c7cd;border-radius:6px;color:inherit;background:white;font:inherit}svg{display:block;width:100%}h3{font-size:15px;margin:14px 0 0}p{color:#496276}b{color:#193247}#note{background:#f0f6f5;padding:12px;border-radius:6px}footer{font-size:14px;margin:20px 0;color:#4b5d71}
</style>
<main><small>COFFEE VOLTAMMETRY &nbsp; / &nbsp; 108 PAIRED COMPARISONS</small>
<h1>When should the learning rate drop?</h1>
<p>Follow the decision for one held-out roast at a time. Each pair uses the same peak rate, 15 warmup epochs, seeds and training duration.</p>
<article><nav>
<label>Architecture<select id="net"><option value="gru">Five-cycle GRU</option><option value="cnn">Derivative CNN</option><option value="hybrid">CNN + GRU</option></select></label>
<label>Target<select id="target"><option value="1">Roast color</option><option value="0">TDS</option></select></label>
<label>Patience in epochs<select id="pat"><option>30</option><option>15</option><option>5</option></select></label>
<label>Held-out roast<select id="fold"><option value="0">1a</option><option value="1">1b</option><option value="2">1c</option><option value="3">1d</option><option value="4">1e</option><option value="5">1f</option></select></label></nav>
<p id="note"></p><div id="legend"><b style="color:#00786c">● Patience WSD</b> &nbsp; <b style="color:#c5531d">● Matched cosine</b> &nbsp; ┆ Decay trigger</div>
<h3>1 &nbsp; Inner validation error during the plateau</h3><svg id="val" viewBox="0 0 880 165"></svg>
<h3>2 &nbsp; Learning rate applied at each checkpoint</h3><svg id="rates" viewBox="0 0 880 165"></svg>
<h3>3 &nbsp; Held-out mean absolute error from epoch 15</h3><svg id="test" viewBox="0 0 880 165"></svg>
<div style="text-align:center">Epoch</div></article>
<footer>Each inner model saw four roasts. Every five epochs, predictions from three seeds were averaged and scored on the fifth roast, rotating through all five. The outer model trained on those five roasts and used the resulting trigger. The sixth roast contributed only to the bottom chart. A 30-epoch cosine cooldown followed the plateau, with a forced start at epoch 120 if necessary. Lower error is better.</footer></main>
<script>
const D=DATA_HERE,$=x=>document.getElementById(x),get=x=>$(x).value;
function update(){
 let [ep,e,lr,c,cl,ei,v,t]=D[['net','target','pat','fold'].map(get).join('_')],end=t+30,fmt=x=>x.toFixed(get('target')=='0'?4:3),units=get('target')=='0'?'percentage points':'Agtron',best=ei[v.indexOf(Math.min(...v))];
 $('note').innerHTML='Best inner MAE at epoch <b>'+best+'</b>. '+(t==120?'Plateau ended':'Patience reached')+' at <b>'+t+'</b>. Final error at epoch <b>'+end+'</b> was <b>'+fmt(e.at(-1))+'</b> for WSD and <b>'+fmt(c.at(-1))+'</b> for cosine ('+units+').';
 function draw(id,xs,series){
 let all=series.flat(),a=Math.min(...all),b=Math.max(...all),pad=(b-a)*.09||.01,lo=Math.max(0,a-pad),hi=b+pad;
 let X=x=>76+780*x/end,Y=y=>132-116*(y-lo)/(hi-lo),s='';
 for(let j=0;j<4;j++){let y=lo+j*(hi-lo)/3;s+='<path d="M76 '+Y(y)+'h780" stroke="#deeaee"/><text x="66" text-anchor="end" y="'+(Y(y)+5)+'">'+(id=='rates'?y.toFixed(3):fmt(y))+'</text>'}
 for(let x=0;x<=end;x+=end>100?20:10)s+='<text x="'+X(x)+'" text-anchor="middle" y="154">'+x+'</text>';
 s+='<path d="M'+X(t)+' 8V132" stroke="#465674" stroke-dasharray="5 4"/>';
 series.forEach((ys,i)=>{let color=i?'#c5531d':'#00786c';s+='<polyline fill="none" stroke="'+color+'" stroke-width="2.7" points="'+ys.map((y,k)=>X(xs[k])+','+Y(y)).join(' ')+'"/>';ys.forEach((y,k)=>{s+='<circle r="3" fill="'+color+'" cx="'+X(xs[k])+'" cy="'+Y(y)+'"><title>Epoch '+xs[k]+' · '+y.toFixed(5)+'</title></circle>'})});
 $(id).innerHTML='<g font-size="14" fill="#4e6373">'+s+'</g>'}
 draw('val',ei,[v]);draw('rates',ep,[lr,cl]);let k=ep.indexOf(15);draw('test',ep.slice(k),[e.slice(k),c.slice(k)])
}
for(let id of ['net','target','pat','fold'])$(id).onchange=update;update()
</script></html>
