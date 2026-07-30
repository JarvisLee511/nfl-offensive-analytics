"""Build the interactive Plotly dashboard served at
https://jarvislee511.github.io/nfl-offensive-analytics/

Output: docs/index.html (self-contained apart from the plotly.js CDN tag).
Run:    python dashboard_interactive.py
"""
import pandas as pd, numpy as np, json, os
from pathlib import Path

# Defaults to the repo root so a fresh clone just works; NFLWORK overrides it.
work=os.environ.get("NFLWORK", str(Path(__file__).resolve().parent)); ddir=os.path.join(work,"data")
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
# KPIs are computed, not hardcoded. The weekly pull is 22,579 rows, but 991 of
# those are postseason; the season aggregates are regular-season only, so that
# is the number the dashboard reports.
weekly=pd.read_csv(os.path.join(ddir,"player_stats_2021_2024.csv"), low_memory=False)
KP={"records":f"{int((weekly.season_type=='REG').sum()):,}",
    "seasons":int(agg.season.nunique()),
    "players":int(agg[agg.season==2024].player_display_name.nunique()),
    "teams":int(agg.recent_team.nunique())}

html = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NFL Offensive Performance Dashboard 2021-2024</title>
<meta name="description" content="Four regular seasons of NFL offense from nflverse:
volume leaders paired with efficiency (EPA, completion %, catch %) across QB/RB/WR/TE.">
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>%F0%9F%8F%88</text></svg>">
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
  <p>2021–2024 regular seasons · nflverse · __RECORD_COUNT__ player-week records · __TEAMS__ teams · QB / RB / WR / TE</p></div>
  <div class="controls">
    <div><label>Season</label><select id="selYear" onchange="render()"><option>2024</option><option>2023</option><option>2022</option><option>2021</option></select></div>
    <div><label>Receiver Pos</label><select id="selPos" onchange="render()"><option value="ALL">All</option><option value="WR">WR</option><option value="RB">RB</option><option value="TE">TE</option></select></div>
  </div>
</div>
<div class="kpis">
  <div class="kpi"><div class="kv">__SEASONS__</div><div class="kl">Seasons (2021–2024)</div></div>
  <div class="kpi"><div class="kv">__RECORD_COUNT__</div><div class="kl">Regular-season player-weeks</div></div>
  <div class="kpi"><div class="kv">__PLAYERS__</div><div class="kl">2024 players charted</div></div>
  <div class="kpi"><div class="kv">__TEAMS__</div><div class="kl">NFL teams</div></div>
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
  // Label only the extremes: with ~30 qualifying QBs the middle of the pack
  // overlaps into an unreadable blob. Everyone still has a hover label.
  const byEpa=[...qs].sort((a,b)=>b.pepa-a.pepa);
  const labelled=new Set(byEpa.slice(0,6).concat(byEpa.slice(-3)).map(d=>d.name));
  Plotly.react("cQB",[{type:"scatter",mode:"markers+text",x:qs.map(d=>d.cpct),y:qs.map(d=>d.pepa),
    text:qs.map(d=>labelled.has(d.name)?d.name.split(" ").slice(-1)[0]:""),
    customdata:qs.map(d=>d.name+" ("+d.team+")"),
    textposition:"top center",textfont:{size:9,color:"#555"},
    hovertemplate:"%{customdata}<br>Comp %{x}%, EPA %{y}<extra></extra>",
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
html=(html.replace("__RECORDS__",json.dumps(records))
          .replace("__TREND__",json.dumps(TREND))
          .replace("__RECORD_COUNT__",KP["records"])
          .replace("__SEASONS__",str(KP["seasons"]))
          .replace("__PLAYERS__",str(KP["players"]))
          .replace("__TEAMS__",str(KP["teams"])))
assert "__" not in html.split("<script>")[0], "unfilled template placeholder in the page shell"

# GitHub Pages serves docs/ — this file IS the published dashboard.
outdir=Path(work)/"docs"; outdir.mkdir(exist_ok=True)
out=outdir/"index.html"
out.write_text(html, encoding="utf-8")
print(f"WROTE {out} ({out.stat().st_size/1024:.0f} KB) | {len(records)} season-player rows"
      f" | {KP['records']} regular-season player-weeks")
