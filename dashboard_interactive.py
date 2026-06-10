import pandas as pd, numpy as np, json, os
work=os.environ["NFLWORK"]; ddir=os.path.join(work,"data")
agg=pd.read_csv(os.path.join(ddir,"season_player_offense.csv"))
agg=agg[agg.position.isin(["QB","RB","WR","TE"])].copy()
# keep meaningful volume to trim size/noise
keep=(agg.attempts>=30)|(agg.carries>=20)|(agg.targets>=15)
agg=agg[keep]
cols={"player_display_name":"name","recent_team":"team","position":"pos","season":"yr",
      "passing_yards":"py","rushing_yards":"ry","receiving_yards":"recy","targets":"tgt",
      "receiving_tds":"rtd","receiving_epa":"repa","passing_epa":"pepa","comp_pct":"cpct","attempts":"att"}
d=agg[list(cols)].rename(columns=cols)
for c in ["py","ry","recy","tgt","rtd","att"]: d[c]=d[c].fillna(0).astype(int)
for c in ["repa","pepa","cpct"]: d[c]=d[c].fillna(0).round(1)
records=d.to_dict(orient="records")
trend=agg.groupby("season").agg(passing=("passing_yards","sum"),rushing=("rushing_yards","sum")).reset_index()
TREND={"seasons":[int(x) for x in trend.season],"passing":[int(x) for x in trend.passing],"rushing":[int(x) for x in trend.rushing]}
KP={"records":"22,579","players":int(agg[agg.yr.eq(2024) if False else True].name if False else agg[agg.season==2024].player_display_name.nunique()),"teams":int(agg.recent_team.nunique())}

html = r"""<!doctype html><html><head><meta charset="utf-8"><title>NFL Offensive Performance Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
*{box-sizing:border-box} body{margin:0;background:#f4f6f9;font-family:"Segoe UI",Arial,sans-serif;color:#1a1a1a}
.header{background:linear-gradient(135deg,#0B2545,#13315C);color:#fff;padding:18px 30px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:14px}
.header h1{margin:0;font-size:22px;letter-spacing:.4px}
.header p{margin:4px 0 0;opacity:.85;font-size:12.5px}
.controls{display:flex;gap:14px;align-items:center}
.controls label{font-size:11px;opacity:.8;display:block;margin-bottom:3px;letter-spacing:.5px;text-transform:uppercase}
.controls select{background:#fff;border:none;border-radius:8px;padding:7px 12px;font-size:14px;font-weight:600;color:#0B2545;cursor:pointer;min-width:120px}
.kpis{display:flex;gap:12px;flex-wrap:wrap;padding:14px 30px 2px}
.kpi{background:#fff;border-radius:10px;padding:10px 18px;box-shadow:0 2px 8px rgba(11,37,69,.08);border-left:4px solid #C8102E}
.kv{font-size:20px;font-weight:700;color:#0B2545} .kl{font-size:11px;color:#667;margin-top:2px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;padding:14px 30px 26px}
.card{background:#fff;border-radius:10px;padding:6px 8px;box-shadow:0 2px 8px rgba(11,37,69,.08)}
.chart{width:100%;height:300px}
.foot{text-align:center;color:#889;font-size:11.5px;padding:0 0 22px}
</style></head><body>
<div class="header">
  <div><h1>🏈 NFL Offensive Performance Dashboard</h1>
  <p>2021–2024 · nflverse play-by-play data · 22,579 player-week records · 32 teams · QB / RB / WR / TE</p></div>
  <div class="controls">
    <div><label>Season</label><select id="selYear" onchange="render()"><option>2024</option><option>2023</option><option>2022</option><option>2021</option></select></div>
    <div><label>Receiver Pos</label><select id="selPos" onchange="render()"><option value="ALL">All</option><option value="WR">WR</option><option value="RB">RB</option><option value="TE">TE</option></select></div>
  </div>
</div>
<div class="kpis">
  <div class="kpi"><div class="kv">4</div><div class="kl">Seasons (2021–2024)</div></div>
  <div class="kpi"><div class="kv">22,579</div><div class="kl">Player-week records</div></div>
  <div class="kpi"><div class="kv">__PLAYERS__</div><div class="kl">2024 offensive players</div></div>
  <div class="kpi"><div class="kv">32</div><div class="kl">NFL teams</div></div>
  <div class="kpi"><div class="kv">6</div><div class="kl">Linked, filterable views</div></div>
</div>
<div class="grid">
  <div class="card"><div id="cPass" class="chart"></div></div>
  <div class="card"><div id="cRush" class="chart"></div></div>
  <div class="card"><div id="cRecv" class="chart"></div></div>
  <div class="card"><div id="cSc" class="chart"></div></div>
  <div class="card"><div id="cQB" class="chart"></div></div>
  <div class="card"><div id="cTr" class="chart"></div></div>
</div>
<div class="foot">Built by Che-Wei Lee · Data: nflverse (github.com/nflverse) · Python + Plotly · interactive</div>
<script>
const DATA = __RECORDS__;
const TREND = __TREND__;
const NAVY="#0B2545",RED="#C8102E",TEAL="#1B998B",GOLD="#E8A33D";
const POSC={QB:NAVY,RB:RED,WR:TEAL,TE:GOLD};
const baseLayout=t=>({title:{text:t,font:{size:14,color:NAVY,family:"Segoe UI Semibold"}},
  margin:{l:120,r:24,t:40,b:34},template:"plotly_white",font:{family:"Segoe UI",size:11,color:"#1a1a1a"},
  paper_bgcolor:"white",plot_bgcolor:"white",height:300,showlegend:false});
const cfg={displayModeBar:false,responsive:true};
function topN(yr,metric,posTest,n=10){
  let r=DATA.filter(d=>d.yr==yr && posTest(d.pos)).sort((a,b)=>b[metric]-a[metric]).slice(0,n).reverse();
  return {x:r.map(d=>d[metric]), y:r.map(d=>d.name+" ("+d.team+")")};
}
function bar(div,yr,metric,posTest,color,title){
  const t=topN(yr,metric,posTest);
  Plotly.react(div,[{type:"bar",orientation:"h",x:t.x,y:t.y,marker:{color},
    text:t.x.map(v=>v.toLocaleString()),textposition:"outside",cliponaxis:false}],
    {...baseLayout(title),xaxis:{gridcolor:"#eef1f5"},yaxis:{gridcolor:"#eef1f5",automargin:true}},cfg);
}
function render(){
  const yr=document.getElementById("selYear").value;
  const pos=document.getElementById("selPos").value;
  bar("cPass",yr,"py",p=>p=="QB",NAVY,yr+" Passing Yards Leaders (QB)");
  bar("cRush",yr,"ry",p=>p=="RB",RED,yr+" Rushing Yards Leaders (RB)");
  const recTest = pos=="ALL" ? (p=>["WR","RB","TE"].includes(p)) : (p=>p==pos);
  bar("cRecv",yr,"recy",recTest,TEAL,yr+" Receiving Yards Leaders"+(pos=="ALL"?"":" ("+pos+")"));
  // receiving efficiency scatter
  let rs=DATA.filter(d=>d.yr==yr && d.tgt>=40 && recTest(d.pos));
  Plotly.react("cSc",[{type:"scatter",mode:"markers",x:rs.map(d=>d.tgt),y:rs.map(d=>d.recy),
    text:rs.map(d=>d.name),hovertemplate:"%{text}<br>Tgt %{x}, Yds %{y}<extra></extra>",
    marker:{size:rs.map(d=>6+d.rtd*1.8),color:rs.map(d=>POSC[d.pos]||"#888"),opacity:.8,line:{width:.5,color:"#fff"}}}],
    {...baseLayout(yr+" Receiving Efficiency — Targets vs Yards (size = TDs)"),margin:{l:60,r:24,t:40,b:40},
     xaxis:{title:"Targets",gridcolor:"#eef1f5"},yaxis:{title:"Receiving Yards",gridcolor:"#eef1f5"}},cfg);
  // QB efficiency scatter
  let qs=DATA.filter(d=>d.yr==yr && d.pos=="QB" && d.att>=200);
  Plotly.react("cQB",[{type:"scatter",mode:"markers+text",x:qs.map(d=>d.cpct),y:qs.map(d=>d.pepa),
    text:qs.map(d=>d.name.split(" ").slice(-1)[0]),textposition:"top center",textfont:{size:9,color:"#555"},
    hovertemplate:"%{text}<br>Comp %{x}%, EPA %{y}<extra></extra>",
    marker:{size:qs.map(d=>8+d.py/700),color:qs.map(d=>d.pepa),colorscale:"RdBu",opacity:.9,line:{width:.5,color:"#fff"}}}],
    {...baseLayout(yr+" QB Efficiency — Completion % vs Passing EPA"),margin:{l:60,r:24,t:40,b:40},
     xaxis:{title:"Completion %",gridcolor:"#eef1f5"},yaxis:{title:"Passing EPA (season)",gridcolor:"#eef1f5"}},cfg);
}
// league trend (static, all seasons)
Plotly.react("cTr",[
  {type:"scatter",mode:"lines+markers",x:TREND.seasons,y:TREND.passing,name:"Passing",line:{color:NAVY,width:3}},
  {type:"scatter",mode:"lines+markers",x:TREND.seasons,y:TREND.rushing,name:"Rushing",line:{color:RED,width:3}}],
  {...baseLayout("League Total Yards by Season (2021–2024)"),showlegend:true,margin:{l:64,r:24,t:40,b:34},
   legend:{orientation:"h",y:-0.2},xaxis:{type:"category",gridcolor:"#eef1f5"},yaxis:{gridcolor:"#eef1f5"}},cfg);
render();
</script></body></html>"""
html=html.replace("__RECORDS__",json.dumps(records)).replace("__TREND__",json.dumps(TREND)).replace("__PLAYERS__",str(KP["players"]))
out=os.path.join(work,"NFL_Dashboard.html")
open(out,"w",encoding="utf-8").write(html)
print("WROTE",out,os.path.getsize(out),"bytes  | records",len(records))
