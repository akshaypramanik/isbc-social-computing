"""
==============================================================================
Attribute-Weighted Isolating-Betweenness Centrality (AWISBC)
Novel extension of ISBC – Full paper reproduction on real datasets

NOVELTY:
  AWISBC_v = [α·ISC_v  +  β·n·w_v] / n  ×  Σ_{u≠v} √BC_u / D(v,u)
  where  w_v = (CLC_v + DC_v_norm) / 2   (structural attribute weight)
         α = 0.7,  β = 0.3

DATASETS (real, matching paper):
  • fb-pages-public-figure  (11565 nodes, 67038 edges)
  • ca-netscience           (379 nodes, 914 edges)
  • web-polblogs            (1222 nodes – directed→undirected LCC)
==============================================================================
"""

import os, random, warnings, time
import networkx as nx
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
random.seed(42); np.random.seed(42)

OUT = '/home/student/Downloads/WSC Project/results_real'
os.makedirs(OUT, exist_ok=True)

# ─── 1. LOAD DATASETS ────────────────────────────────────────

def load_fb(path='/home/student/Downloads/WSC Project/fb-pages-public-figure/fb-pages-public-figure.edges'):
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            p = line.strip().replace(',',' ').split()
            if len(p)>=2:
                try:
                    u,v=int(p[0]),int(p[1])
                    if u!=v: G.add_edge(u,v)
                except: pass
    lcc=max(nx.connected_components(G),key=len)
    return G.subgraph(lcc).copy()

def load_ca(path='/home/student/Downloads/WSC Project/ca-netscience/ca-netscience.mtx'):
    G=nx.Graph()
    with open(path) as f:
        for line in f:
            line=line.strip()
            if line.startswith('%'): continue
            p=line.split()
            if len(p)>=2:
                try:
                    u,v=int(p[0]),int(p[1])
                    if u!=v: G.add_edge(u,v)
                except: pass
    lcc=max(nx.connected_components(G),key=len)
    return G.subgraph(lcc).copy()

def load_pol(path='/home/student/Downloads/WSC Project/web-polblogs/web-polblogs.mtx'):
    G=nx.Graph()
    with open(path) as f:
        for line in f:
            line=line.strip()
            if line.startswith('%'): continue
            p=line.split()
            if len(p)>=2:
                try:
                    u,v=int(p[0]),int(p[1])
                    if u!=v: G.add_edge(u,v)
                except: pass
    lcc=max(nx.connected_components(G),key=len)
    return G.subgraph(lcc).copy()

def load_all():
    print("Loading real-world datasets ...")
    graphs={}
    G=load_fb();  graphs['fb-pages-public-figure']=G
    print(f"  fb-pages-public-figure : {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    G=load_ca();  graphs['ca-netscience']=G
    print(f"  ca-netscience          : {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    G=load_pol(); graphs['web-polblogs']=G
    print(f"  web-polblogs           : {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return graphs

LARGE=2000  # nodes above this → approximations

# ─── 2. CENTRALITY FUNCTIONS ─────────────────────────────────

def c_degree(G):
    n=G.number_of_nodes()
    return {v:G.degree(v)/(n-1) for v in G.nodes()}

def c_betweenness(G):
    if G.number_of_nodes()>LARGE:
        bc=nx.betweenness_centrality(G,k=150,normalized=False,seed=42)
        s=G.number_of_nodes()/150
        return {v:bc[v]*s for v in bc}
    return nx.betweenness_centrality(G,normalized=False)

def c_closeness(G):
    return nx.closeness_centrality(G)

def c_clustering(G):
    return nx.clustering(G)

def c_isolating(G):
    md=min(d for _,d in G.degree())
    return {v:sum(1 for u in G.neighbors(v) if G.degree(u)==md)*G.degree(v)
            for v in G.nodes()}

def _apsp_sum(G, weights, n_pivots=500, seed=42):
    """Σ_{u≠v} sqrt(weights[u]) / D(v,u) — sampled for large graphs."""
    nodes=list(G.nodes()); n=len(nodes)
    rng=random.Random(seed)
    pivots=rng.sample(nodes,min(n_pivots,n))
    scale=n/len(pivots)
    sums={v:0.0 for v in nodes}
    for u in pivots:
        w=np.sqrt(max(weights.get(u,0.0),0.0))
        if w==0: continue
        dists=nx.single_source_shortest_path_length(G,u)
        for v,d in dists.items():
            if v!=u and d>0:
                sums[v]+=w/d
    return {v:sums[v]*scale for v in nodes}

def _apsp_sum_exact(G, weights):
    length=dict(nx.all_pairs_shortest_path_length(G))
    return {v:sum(np.sqrt(max(weights.get(u,0),0))/d
                  for u,d in length[v].items() if u!=v and d>0)
            for v in G.nodes()}

def apsp_bc(G, bc):
    if G.number_of_nodes()>LARGE:
        return _apsp_sum(G,bc,n_pivots=500)
    return _apsp_sum_exact(G,bc)

def apsp_deg(G, deg):
    if G.number_of_nodes()>LARGE:
        return _apsp_sum(G,{v:deg[v]**2 for v in deg},n_pivots=500,seed=99)
    return _apsp_sum_exact(G,{v:deg[v]**2 for v in deg})

def c_lgc(G):
    n=G.number_of_nodes(); deg=dict(G.degree())
    # LGC uses √deg(u) not √BC_u — compute separately
    nodes=list(G.nodes())
    if G.number_of_nodes()>LARGE:
        rng=random.Random(77); pivots=rng.sample(nodes,500); scale=n/len(pivots)
        sums={v:0.0 for v in nodes}
        for u in pivots:
            w=np.sqrt(deg[u])
            dists=nx.single_source_shortest_path_length(G,u)
            for v,d in dists.items():
                if v!=u and d>0: sums[v]+=w/d
        sums={v:sums[v]*scale for v in nodes}
    else:
        length=dict(nx.all_pairs_shortest_path_length(G))
        sums={v:sum(np.sqrt(deg[u])/d for u,d in length[v].items() if u!=v and d>0)
              for v in nodes}
    return {v:(deg[v]/n)*sums[v] for v in nodes}

def c_isbc(G,bc_c,isc_c,sums_bc):
    n=G.number_of_nodes()
    return {v:(isc_c[v]/n)*sums_bc[v] for v in G.nodes()}

def c_awisbc(G,bc_c,isc_c,sums_bc,alpha=0.7,beta=0.3):
    n=G.number_of_nodes()
    clc=c_clustering(G); dc=c_degree(G)
    w={v:(clc[v]+dc[v])/2.0 for v in G.nodes()}
    return {v:((alpha*isc_c[v]+beta*n*w[v])/n)*sums_bc[v] for v in G.nodes()}

# ─── 3. COMPUTE ALL ──────────────────────────────────────────

MEASURE_KEYS=['DC','BC','CC','CLC','ISC','LGC','ISBC','AWISBC']
COLORS={'DC':'#1f77b4','BC':'#ff7f0e','CC':'#2ca02c','CLC':'#ff69b4',
        'ISC':'#d62728','LGC':'#9467bd','ISBC':'#8c564b','AWISBC':'#e377c2'}
MARKERS={'DC':'o','BC':'s','CC':'^','CLC':'D','ISC':'v','LGC':'<','ISBC':'*','AWISBC':'P'}

def compute_all(G,name):
    print(f"\n  [{name}]  n={G.number_of_nodes()}, m={G.number_of_edges()}")
    def t(lbl,fn):
        t0=time.time(); r=fn()
        print(f"    {lbl:12s} {time.time()-t0:5.1f}s"); return r
    out={}
    out['DC']  = t('DC',    lambda: c_degree(G))
    bc_c       = t('BC',    lambda: c_betweenness(G)); out['BC']=bc_c
    out['CC']  = t('CC',    lambda: c_closeness(G))
    out['CLC'] = t('CLC',   lambda: c_clustering(G))
    isc_c      = t('ISC',   lambda: c_isolating(G));  out['ISC']=isc_c
    out['LGC'] = t('LGC',   lambda: c_lgc(G))
    sums_bc    = t('APSP-BC',lambda: apsp_bc(G,bc_c))
    out['ISBC']   = t('ISBC',   lambda: c_isbc(G,bc_c,isc_c,sums_bc))
    out['AWISBC'] = t('AWISBC', lambda: c_awisbc(G,bc_c,isc_c,sums_bc))
    return out

# ─── 4. EPIDEMIC MODELS ──────────────────────────────────────

def sir_model(G,seeds,beta,gamma=1.0,max_steps=40,n_sim=100):
    all_n=list(G.nodes()); ss=set(seeds)
    cum=np.zeros(max_steps+1)
    for _ in range(n_sim):
        S,I,R=set(all_n)-ss,set(ss),set(); cnt=[len(I)]
        for __ in range(max_steps):
            nI,nR=set(),set()
            for nd in I:
                for nb in G.neighbors(nd):
                    if nb in S and random.random()<beta: nI.add(nb)
                if random.random()<gamma: nR.add(nd)
            S-=nI; I=(I|nI)-nR; R|=nR; cnt.append(cnt[-1]+len(nI))
        cum+=np.array(cnt)
    return cum/n_sim

def ic_model(G,seeds,beta,max_steps=40,n_sim=100):
    ss=set(seeds); cum=np.zeros(max_steps+1)
    for _ in range(n_sim):
        active,newly=set(ss),set(ss); cnt=[len(active)]
        for __ in range(max_steps):
            nxt=set()
            for nd in newly:
                for nb in G.neighbors(nd):
                    if nb not in active and random.random()<beta: nxt.add(nb)
            active|=nxt; newly=nxt; cnt.append(len(active))
        cum+=np.array(cnt)
    return cum/n_sim

def top_seeds(cents,key,k=10):
    return sorted(cents[key],key=cents[key].get,reverse=True)[:k]

# ─── 5. KENDALL TAU ──────────────────────────────────────────

def kendall_tau(r1,r2):
    nodes=list(set(r1)&set(r2)); n=len(nodes)
    con=dis=0
    for i in range(n):
        for j in range(i+1,n):
            a,b=nodes[i],nodes[j]
            prod=np.sign(r1[a]-r1[b])*np.sign(r2[a]-r2[b])
            if prod>0: con+=1
            elif prod<0: dis+=1
    tp=n*(n-1)//2
    return (con-dis)/tp if tp else 0.0

def kendall_top_n(c1,c2,top_n=100):
    nodes=sorted(c1,key=c1.get,reverse=True)[:top_n]
    return kendall_tau({v:c1[v] for v in nodes},{v:c2[v] for v in nodes})

# ─── 6. FIGURE HELPERS ───────────────────────────────────────

def new_fig(n,w=6.2,h=5.0):
    fig,axes=plt.subplots(1,n,figsize=(w*n,h))
    return fig, list(axes) if n>1 else [axes]

def save(path):
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches='tight'); plt.close()
    print(f"  → {path}")

# ─── 7. FIGURE 2: Kendall τ vs top-N ────────────────────────

def fig2_kendall(graphs,all_cents):
    print("\n[Figure 2] Kendall τ correlation ...")
    fig,axes=new_fig(3)
    top_ns=list(range(10,101,10))
    compare=['DC','BC','CC','CLC','ISC','LGC','ISBC']
    for ax,(name,_) in zip(axes,graphs.items()):
        cents=all_cents[name]
        for m in compare:
            taus=[kendall_top_n(cents['AWISBC'],cents[m],n) for n in top_ns]
            lw=2.2 if m=='ISBC' else 1.4; ls='--' if m=='ISBC' else '-'
            ax.plot(top_ns,taus,color=COLORS[m],lw=lw,ls=ls,
                    marker=MARKERS[m],ms=5,label=f'τ(AWISBC,{m})')
        ax.axhline(0,color='black',lw=0.6,ls=':')
        ax.set_title(name,fontsize=10,fontweight='bold')
        ax.set_xlabel('Number of nodes',fontsize=9)
        ax.set_ylabel('Rank Coefficient (τ)',fontsize=9)
        ax.legend(fontsize=7,framealpha=0.9); ax.grid(True,alpha=0.3)
    plt.suptitle('Correlation between AWISBC and top-100 nodes of existing centralities',
                 fontsize=12,fontweight='bold')
    save(f'{OUT}/fig2_kendall_correlation.png')

# ─── 8. FIGURE 3: SIR cumulative ────────────────────────────

BETA_SIR_CUM={'fb-pages-public-figure':0.1,'ca-netscience':0.1,'web-polblogs':0.1}

def fig3_sir_cumulative(graphs,all_cents,top_k=10,n_sim=100):
    print("\n[Figure 3] SIR cumulative infected nodes ...")
    fig,axes=new_fig(3); ts=np.arange(41)
    for ax,(name,G) in zip(axes,graphs.items()):
        beta=BETA_SIR_CUM[name]; cents=all_cents[name]
        for m in MEASURE_KEYS:
            seeds=top_seeds(cents,m,top_k)
            curve=sir_model(G,seeds,beta,n_sim=n_sim)
            lw=2.8 if m=='AWISBC' else(2.0 if m=='ISBC' else 1.3)
            ls='--' if m=='ISBC' else '-'
            ax.plot(ts,curve,color=COLORS[m],lw=lw,ls=ls,label=m)
        ax.set_title(f'{name}\n(β={beta})',fontsize=9.5,fontweight='bold')
        ax.set_xlabel('Time',fontsize=9); ax.set_ylabel('Cumulative Infected Nodes',fontsize=9)
        ax.legend(fontsize=7.5,framealpha=0.9); ax.grid(True,alpha=0.3)
    plt.suptitle(f'SIR Model – Cumulative Infected Nodes (top-{top_k} seeds, {n_sim} simulations)',
                 fontsize=12,fontweight='bold')
    save(f'{OUT}/fig3_sir_cumulative.png')

# ─── 9. FIGURE 4: IC cumulative ─────────────────────────────

BETA_IC_CUM={'fb-pages-public-figure':0.01,'ca-netscience':0.04,'web-polblogs':0.05}

def fig4_ic_cumulative(graphs,all_cents,top_k=10,n_sim=100):
    print("\n[Figure 4] IC cumulative infected nodes ...")
    fig,axes=new_fig(3); ts=np.arange(41)
    for ax,(name,G) in zip(axes,graphs.items()):
        beta=BETA_IC_CUM[name]; cents=all_cents[name]
        for m in MEASURE_KEYS:
            seeds=top_seeds(cents,m,top_k)
            curve=ic_model(G,seeds,beta,n_sim=n_sim)
            lw=2.8 if m=='AWISBC' else(2.0 if m=='ISBC' else 1.3)
            ls='--' if m=='ISBC' else '-'
            ax.plot(ts,curve,color=COLORS[m],lw=lw,ls=ls,label=m)
        ax.set_title(f'{name}\n(β={beta})',fontsize=9.5,fontweight='bold')
        ax.set_xlabel('Time',fontsize=9); ax.set_ylabel('Cumulative Infected Nodes',fontsize=9)
        ax.legend(fontsize=7.5,framealpha=0.9); ax.grid(True,alpha=0.3)
    plt.suptitle(f'IC Model – Cumulative Infected Nodes (top-{top_k} seeds, {n_sim} simulations)',
                 fontsize=12,fontweight='bold')
    save(f'{OUT}/fig4_ic_cumulative.png')

# ─── 10. FIGURE 5: SIR max vs β ─────────────────────────────

BETAS_SIR={'fb-pages-public-figure':[0.01,0.02,0.03,0.04,0.05,0.06,0.07],
           'ca-netscience':[0.04,0.11,0.13,0.14,0.15,0.16],
           'web-polblogs':[0.03,0.06,0.09,0.14,0.15,0.18,0.19]}

def fig5_sir_max_beta(graphs,all_cents,top_k=10,n_sim=50):
    print("\n[Figure 5] SIR max infected vs β ...")
    fig,axes=new_fig(3,w=7.0)
    for ax,(name,G) in zip(axes,graphs.items()):
        betas=BETAS_SIR[name]; cents=all_cents[name]
        x=np.arange(len(betas)); bw=0.88/len(MEASURE_KEYS)
        for mi,m in enumerate(MEASURE_KEYS):
            seeds=top_seeds(cents,m,top_k)
            vals=[sir_model(G,seeds,b,n_sim=n_sim)[-1] for b in betas]
            ec='gold' if m=='AWISBC' else('black' if m=='ISBC' else 'white')
            ew=1.8 if m in('AWISBC','ISBC') else 0.3
            ax.bar(x+mi*bw,vals,bw*0.95,color=COLORS[m],edgecolor=ec,linewidth=ew,label=m)
        ax.set_xticks(x+bw*len(MEASURE_KEYS)/2)
        ax.set_xticklabels([str(b) for b in betas],fontsize=8)
        ax.set_xlabel('Beta (β)',fontsize=9); ax.set_ylabel('Maximum no of infected nodes',fontsize=9)
        ax.set_title(name,fontsize=10,fontweight='bold')
        ax.legend(fontsize=7,ncol=2,framealpha=0.9); ax.grid(True,axis='y',alpha=0.3)
    plt.suptitle('SIR Model – Maximum Variation in Information Dissemination with β',
                 fontsize=12,fontweight='bold')
    save(f'{OUT}/fig5_sir_max_beta.png')

# ─── 11. FIGURE 6: IC max vs β ──────────────────────────────

BETAS_IC={'fb-pages-public-figure':[0.01,0.02,0.03,0.04,0.05,0.06,0.07],
          'ca-netscience':[0.04,0.05,0.06,0.07,0.08,0.09,0.10],
          'web-polblogs':[0.01,0.02,0.03,0.04,0.05,0.06,0.07]}

def fig6_ic_max_beta(graphs,all_cents,top_k=10,n_sim=50):
    print("\n[Figure 6] IC max infected vs β ...")
    fig,axes=new_fig(3,w=7.0)
    for ax,(name,G) in zip(axes,graphs.items()):
        betas=BETAS_IC[name]; cents=all_cents[name]
        x=np.arange(len(betas)); bw=0.88/len(MEASURE_KEYS)
        for mi,m in enumerate(MEASURE_KEYS):
            seeds=top_seeds(cents,m,top_k)
            vals=[ic_model(G,seeds,b,n_sim=n_sim)[-1] for b in betas]
            ec='gold' if m=='AWISBC' else('black' if m=='ISBC' else 'white')
            ew=1.8 if m in('AWISBC','ISBC') else 0.3
            ax.bar(x+mi*bw,vals,bw*0.95,color=COLORS[m],edgecolor=ec,linewidth=ew,label=m)
        ax.set_xticks(x+bw*len(MEASURE_KEYS)/2)
        ax.set_xticklabels([str(b) for b in betas],fontsize=8)
        ax.set_xlabel('Beta (β)',fontsize=9); ax.set_ylabel('Maximum no of infected nodes',fontsize=9)
        ax.set_title(name,fontsize=10,fontweight='bold')
        ax.legend(fontsize=7,ncol=2,framealpha=0.9); ax.grid(True,axis='y',alpha=0.3)
    plt.suptitle('IC Model – Maximum Variation in Information Dissemination with β',
                 fontsize=12,fontweight='bold')
    save(f'{OUT}/fig6_ic_max_beta.png')

# ─── 12. TABLE 6: Kendall τ ──────────────────────────────────

COMPARE_KEYS=['DC','BC','CC','CLC','ISC','LGC','ISBC']

def table6_kendall(graphs,all_cents):
    print("\n[Table 6] Kendall τ — AWISBC vs other centralities\n")
    cols=[f'τ(AWISBC,{m})' for m in COMPARE_KEYS]
    hdr=f"{'Network':<30}"+"".join(f"{c:>17}" for c in cols)
    sep="─"*len(hdr)
    print("  "+hdr); print("  "+sep)
    lines=[hdr,sep]
    for name in graphs:
        cents=all_cents[name]
        vals=[kendall_tau(cents['AWISBC'],cents[m]) for m in COMPARE_KEYS]
        row=f"{name:<30}"+"".join(f"{v:>17.5f}" for v in vals)
        print("  "+row); lines.append(row)
    with open(f'{OUT}/table6_kendall_tau.txt','w') as f:
        f.write('\n'.join(lines)+'\n')
    print(f"\n  → {OUT}/table6_kendall_tau.txt")

# ─── 13. FIGURE 7: Gain summary ─────────────────────────────

def fig7_gain_summary(graphs,all_cents,top_k=10,n_sim=100):
    print("\n[Figure 7] AWISBC spreading gain over ISBC ...")
    beta_rep={'fb-pages-public-figure':0.05,'ca-netscience':0.13,'web-polblogs':0.09}
    fig,axes=new_fig(3)
    for ax,(name,G) in zip(axes,graphs.items()):
        cents=all_cents[name]; beta=beta_rep[name]
        vals={m:sir_model(G,top_seeds(cents,m,top_k),beta,n_sim=n_sim)[-1]
              for m in MEASURE_KEYS}
        bv=[vals[m] for m in MEASURE_KEYS]
        ecs=['gold' if m=='AWISBC' else('black' if m=='ISBC' else 'white') for m in MEASURE_KEYS]
        lws=[2.0 if m in('AWISBC','ISBC') else 0.4 for m in MEASURE_KEYS]
        bars=ax.bar(MEASURE_KEYS,bv,color=[COLORS[m] for m in MEASURE_KEYS],
                    edgecolor=ecs,linewidth=lws)
        for bar,val in zip(bars,bv):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(bv)*0.01,
                    f'{val:.0f}',ha='center',va='bottom',fontsize=7)
        gain=(vals['AWISBC']-vals['ISBC'])/vals['ISBC']*100 if vals['ISBC'] else 0
        ax.set_title(f'{name}\nβ={beta} | AWISBC gain over ISBC: {gain:+.2f}%',
                     fontsize=9,fontweight='bold')
        ax.set_ylabel('Cumulative Infected Nodes (SIR)',fontsize=9)
        ax.set_xticklabels(MEASURE_KEYS,rotation=30,ha='right',fontsize=8)
        ax.grid(True,axis='y',alpha=0.3)
    plt.suptitle('AWISBC vs All Centralities – Final Spreading Performance (SIR)\n'
                 'Gold=AWISBC (Novel)  |  Black border=ISBC (Base paper)',
                 fontsize=11,fontweight='bold')
    save(f'{OUT}/fig7_awisbc_gain.png')

# ─── 14. FIGURE 8: α-sensitivity ────────────────────────────

def fig8_alpha_sensitivity(graphs,all_cents,top_k=10,n_sim=50):
    print("\n[Figure 8] AWISBC α-parameter sensitivity ...")
    alphas=[0.3,0.5,0.7,0.9,1.0]
    beta_run={'fb-pages-public-figure':0.05,'ca-netscience':0.13,'web-polblogs':0.09}
    pal=plt.cm.plasma(np.linspace(0.15,0.85,len(alphas)))
    fig,axes=new_fig(3); ts=np.arange(41)
    for ax,(name,G) in zip(axes,graphs.items()):
        beta=beta_run[name]; cents=all_cents[name]
        bc_c=cents['BC']; isc_c=cents['ISC']
        clc_c=cents['CLC']; dc_c=cents['DC']
        n=G.number_of_nodes()
        isbc_c=cents['ISBC']; eps=1e-12
        sums={v:isbc_c[v]*n/(isc_c[v]+eps) for v in G.nodes()}
        w={v:(clc_c[v]+dc_c[v])/2.0 for v in G.nodes()}
        for ai,al in enumerate(alphas):
            be=1.0-al
            aw={v:((al*isc_c[v]+be*n*w[v])/n)*sums[v] for v in G.nodes()}
            seeds=sorted(aw,key=aw.get,reverse=True)[:top_k]
            curve=sir_model(G,seeds,beta,n_sim=n_sim)
            lbl=f'α={al}'+(' (→ISBC)' if al==1.0 else '')
            mk=['o','s','^','D','v'][ai]
            ax.plot(ts,curve,color=pal[ai],lw=2.0,marker=mk,markevery=5,ms=5,label=lbl)
        seeds_i=top_seeds(cents,'ISBC',top_k)
        ci=sir_model(G,seeds_i,beta,n_sim=n_sim)
        ax.plot(ts,ci,color=COLORS['ISBC'],lw=2.2,ls=':',label='ISBC (base)')
        ax.set_title(f'{name}  (β={beta})',fontsize=9.5,fontweight='bold')
        ax.set_xlabel('Time',fontsize=9); ax.set_ylabel('Cumulative Infected Nodes',fontsize=9)
        ax.legend(fontsize=7.5,framealpha=0.9); ax.grid(True,alpha=0.3)
    plt.suptitle('AWISBC Sensitivity to α Parameter (SIR Model)\n'
                 'α=1.0 → ISC-only (≈ISBC); lower α → more attribute weight',
                 fontsize=11,fontweight='bold')
    save(f'{OUT}/fig8_alpha_sensitivity.png')

# ─── 15. FIGURE 9: Top-10 rank heatmap ──────────────────────

def fig9_top10_rank(graphs,all_cents):
    print("\n[Figure 9] Top-10 rank heatmap ...")
    fig,axes=new_fig(3,w=7.0,h=5.5)
    compare=['DC','BC','CC','CLC','ISC','LGC','ISBC']
    for ax,(name,G) in zip(axes,graphs.items()):
        cents=all_cents[name]
        ranks={m:{v:i+1 for i,v in enumerate(sorted(cents[m],key=cents[m].get,reverse=True))}
               for m in MEASURE_KEYS}
        top10=sorted(cents['AWISBC'],key=cents['AWISBC'].get,reverse=True)[:10]
        cols=['AWISBC']+compare
        data=np.array([[ranks[m][v] for m in cols] for v in top10],dtype=float)
        im=ax.imshow(data,aspect='auto',cmap='RdYlGn_r',
                     vmin=1,vmax=min(300,G.number_of_nodes()))
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols,rotation=30,ha='right',fontsize=8)
        ax.set_yticks(range(10))
        ax.set_yticklabels([f'Node {v}' for v in top10],fontsize=7)
        ax.set_title(f'{name}\n(Green=top rank, Red=low rank)',fontsize=9.5,fontweight='bold')
        plt.colorbar(im,ax=ax,label='Rank position',shrink=0.8)
        for i in range(10):
            for j in range(len(cols)):
                ax.text(j,i,str(int(data[i,j])),ha='center',va='center',fontsize=6.5,
                        color='white' if data[i,j]>G.number_of_nodes()*0.3 else 'black')
    plt.suptitle('Top-10 AWISBC Nodes – Rank Position Across All Centralities',
                 fontsize=11,fontweight='bold')
    save(f'{OUT}/fig9_top10_rank_heatmap.png')

# ─── 16. MAIN ────────────────────────────────────────────────

if __name__=='__main__':
    t0=time.time()
    print("="*70)
    print("  AWISBC – Full Reproduction on Real Datasets")
    print("="*70)

    graphs=load_all()
    print("\nComputing centralities ...")
    all_cents={}
    for name,G in graphs.items():
        all_cents[name]=compute_all(G,name)

    fig2_kendall(graphs,all_cents)
    fig3_sir_cumulative(graphs,all_cents,n_sim=100)
    fig4_ic_cumulative(graphs,all_cents,n_sim=100)
    fig5_sir_max_beta(graphs,all_cents,n_sim=50)
    fig6_ic_max_beta(graphs,all_cents,n_sim=50)
    table6_kendall(graphs,all_cents)
    fig7_gain_summary(graphs,all_cents,n_sim=100)
    fig8_alpha_sensitivity(graphs,all_cents,n_sim=50)
    fig9_top10_rank(graphs,all_cents)

    print(f"\n{'='*70}")
    print(f"  Total time : {(time.time()-t0)/60:.1f} min")
    print(f"  Outputs    : {OUT}")
    print(f"{'='*70}")
