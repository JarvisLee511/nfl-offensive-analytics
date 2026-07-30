import pandas as pd, numpy as np, os
from pathlib import Path
import plotly.graph_objects as go, plotly.express as px
# Defaults to the repo root so a fresh clone just works; NFLWORK overrides it.
work = os.environ.get("NFLWORK", str(Path(__file__).resolve().parent)); ddir=os.path.join(work,'data')
agg = pd.read_csv(os.path.join(ddir,'season_player_offense.csv'))
reg = pd.read_csv(os.path.join(ddir,'player_stats_2021_2024.csv'), low_memory=False)
reg = reg[reg.season_type=='REG']

NAVY="#0B2545"; ACCENT="#C8102E"; STEEL="#13315C"; GOLD="#E8A33D"
POSC={'QB':'#0B2545','RB':'#C8102E','WR':'#1B998B','TE':'#E8A33D'}
TMPL="plotly_white"
def style(fig,h=360):
    fig.update_layout(template=TMPL,height=h,margin=dict(l=10,r=20,t=50,b=10),
        font=dict(family="Segoe UI, Arial",size=13,color="#1a1a1a"),
        title_font=dict(size=16,color=NAVY),paper_bgcolor="white",plot_bgcolor="white",
        legend=dict(orientation="h",yanchor="bottom",y=-0.18,x=0))
    fig.update_xaxes(gridcolor="#eef1f5"); fig.update_yaxes(gridcolor="#eef1f5")
    return fig

def barh(col,title,pos=None,color=ACCENT,season=2024,n=10):
    d=agg[agg.season==season]
    if pos: d=d[d.position==pos]
    d=d.nlargest(n,col).sort_values(col)
    lbl=d.player_display_name+" ("+d.recent_team+")"
    fig=go.Figure(go.Bar(x=d[col],y=lbl,orientation='h',marker_color=color,
        text=d[col],texttemplate='%{text:,}',textposition='outside',cliponaxis=False))
    fig.update_layout(title=title); return style(fig)

# 1 passing 2 rushing 3 receiving
f_pass=barh('passing_yards','2024 Passing Yards Leaders (QB)','QB',NAVY)
f_rush=barh('rushing_yards','2024 Rushing Yards Leaders (RB)','RB',ACCENT)
f_recv=barh('receiving_yards','2024 Receiving Yards Leaders',color='#1B998B')

# 4 efficiency scatter: targets vs receiving yards, color by pos, size by TDs (2024 pass catchers)
d=agg[(agg.season==2024)&(agg.targets>=40)&(agg.position.isin(['WR','RB','TE']))]
f_sc=px.scatter(d,x='targets',y='receiving_yards',color='position',size='receiving_tds',
    color_discrete_map=POSC,hover_name='player_display_name',size_max=22,
    labels={'targets':'Targets','receiving_yards':'Receiving Yards','position':'Pos'},
    title='2024 Receiving Efficiency — Targets vs Yards (size = TDs)')
f_sc=style(f_sc,380)

# 5 QB efficiency: comp% vs passing EPA (2024, min 200 att)
q=agg[(agg.season==2024)&(agg.position=='QB')&(agg.attempts>=200)]
f_qb=px.scatter(q,x='comp_pct',y='passing_epa',size='passing_yards',hover_name='player_display_name',
    color='passing_epa',color_continuous_scale='RdBu',size_max=26,
    labels={'comp_pct':'Completion %','passing_epa':'Passing EPA (season)'},
    title='2024 QB Efficiency — Completion % vs Passing EPA')
for _,r in q.iterrows():
    f_qb.add_annotation(x=r.comp_pct,y=r.passing_epa,text=r.player_display_name.split()[-1],
        showarrow=False,yshift=11,font=dict(size=9,color="#555"))
f_qb=style(f_qb,380); f_qb.update_coloraxes(showscale=False)

# 6 league trend 2021-2024
tr=reg.groupby('season').agg(Passing=('passing_yards','sum'),Rushing=('rushing_yards','sum')).reset_index()
f_tr=go.Figure()
f_tr.add_trace(go.Scatter(x=tr.season,y=tr.Passing,name='Passing',mode='lines+markers',line=dict(color=NAVY,width=3)))
f_tr.add_trace(go.Scatter(x=tr.season,y=tr.Rushing,name='Rushing',mode='lines+markers',line=dict(color=ACCENT,width=3)))
f_tr.update_layout(title='League Total Yards by Season (2021–2024)')
f_tr.update_xaxes(type='category',tickvals=tr.season); f_tr=style(f_tr,340)

# KPIs
n_players=agg[agg.season==2024].player_display_name.nunique()
kpis=[("4","Seasons (2021–2024)"),(f"{len(reg):,}","Player-week records"),
      (f"{n_players:,}","2024 offensive players"),("32","NFL teams"),
      ("53","Stat metrics / player")]

def figdiv(fig,first=False):
    return fig.to_html(full_html=False,include_plotlyjs=('cdn' if first else False),config={'displayModeBar':False})

kpi_html="".join(f'<div class="kpi"><div class="kv">{v}</div><div class="kl">{l}</div></div>' for v,l in kpis)
html=f'''<!doctype html><html><head><meta charset="utf-8"><title>NFL Offensive Performance Dashboard</title>
<style>
body{{margin:0;background:#f4f6f9;font-family:"Segoe UI",Arial,sans-serif;color:#1a1a1a}}
.header{{background:linear-gradient(135deg,{NAVY},{STEEL});color:#fff;padding:24px 36px}}
.header h1{{margin:0;font-size:26px;letter-spacing:.5px}}
.header p{{margin:6px 0 0;opacity:.85;font-size:14px}}
.kpis{{display:flex;gap:16px;flex-wrap:wrap;padding:22px 36px 6px}}
.kpi{{background:#fff;border-radius:12px;padding:16px 22px;box-shadow:0 2px 8px rgba(11,37,69,.08);flex:1;min-width:150px;border-left:4px solid {ACCENT}}}
.kv{{font-size:26px;font-weight:700;color:{NAVY}}} .kl{{font-size:12px;color:#667;margin-top:4px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px;padding:18px 36px 40px}}
.card{{background:#fff;border-radius:12px;padding:10px 14px;box-shadow:0 2px 8px rgba(11,37,69,.08)}}
.full{{grid-column:1/3}}
.foot{{text-align:center;color:#889;font-size:12px;padding:0 0 30px}}
</style></head><body>
<div class="header"><h1>NFL Offensive Performance Dashboard</h1>
<p>2021–2024 · nflverse play-by-play data · 22,579 player-week records · 32 teams · QB / RB / WR / TE</p></div>
<div class="kpis">{kpi_html}</div>
<div class="grid">
<div class="card">{figdiv(f_pass,True)}</div>
<div class="card">{figdiv(f_rush)}</div>
<div class="card">{figdiv(f_recv)}</div>
<div class="card">{figdiv(f_sc)}</div>
<div class="card">{figdiv(f_qb)}</div>
<div class="card">{figdiv(f_tr)}</div>
</div>
<div class="foot">Built by Che-Wei Lee · Data: nflverse (github.com/nflverse) · Python + Plotly</div>
</body></html>'''
out=os.path.join(work,'NFL_Dashboard.html')
open(out,'w',encoding='utf-8').write(html)
print('WROTE', out, os.path.getsize(out),'bytes')


