"""Reproduce the manuscript's 11 figures as 31 independent panels.

The default reproduces numerical Figures 2--4 and 6--11 using NumPy and
Matplotlib. Figures 1 and 5 additionally require pdflatex with TikZ,
standalone, and stix2. Every numerical panel is saved as PDF, PNG, and CSV;
the sensitivity panels each have three CSV files.
"""
# %% Common routines

from pathlib import Path
from functools import lru_cache
from fractions import Fraction
import argparse, hashlib, json, shutil, subprocess
import numpy as np
from numpy.polynomial.legendre import leggauss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
from matplotlib.colors import LinearSegmentedColormap

REPORT = {}
GENERATED_FILES = set()
ARGS = argparse.Namespace(pdflatex=None, pdftoppm=None)
DELTA = r'$\Delta(\omega)=\bar H_{T_1}(t)-\bar H_{T_2}(t)$'

def style():
    plt.rcParams.update({'font.family':'serif',
        'font.serif':['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset':'stix','axes.unicode_minus':False,
        'pdf.fonttype':42,'ps.fonttype':42})

@lru_cache(None)
def rule(order):
    return leggauss(order)

def log_sf(t, margin):
    """margin=(family, shape, scale); Exp uses its mean as scale."""
    family, shape, scale = margin
    z = np.asarray(t)/scale
    if family == 'gamma':
        assert shape == 2
        return -z+np.log1p(z)
    if family == 'll':
        return -np.log1p(z**shape)
    if family == 'weibull':
        return -z**shape
    if family == 'exp':
        return -z
    if family == 'half_logistic':
        return np.log(2)-z-np.log1p(np.exp(-z))
    raise ValueError(margin)

def density(t, margin):
    family, shape, scale = margin
    z = np.asarray(t)/scale
    if family == 'gamma':
        return z*np.exp(-z)/scale
    if family == 'll':
        return shape/scale*z**(shape-1)/(1+z**shape)**2
    if family == 'weibull':
        return shape/scale*z**(shape-1)*np.exp(-z**shape)
    if family == 'exp':
        return np.exp(-z)/scale
    raise ValueError(margin)

def log_sum_minus_one(a, b):
    m = np.maximum(a,b)
    return m+np.log(np.exp(a-m)+np.exp(b-m)-np.exp(-m))

def log_ratio(lu, lvx, lvt, copula, theta):
    """log(C_1(u,S_Y(t))/C_1(u,S_Y(x))) from analytic derivatives."""
    if copula == 'product':
        return lvt-lvx
    if copula == 'clayton':
        return -(1+1/theta)*(log_sum_minus_one(-theta*lu,-theta*lvt)
                              -log_sum_minus_one(-theta*lu,-theta*lvx))
    u, vx, vt = np.exp(lu), np.exp(lvx), np.exp(lvt)
    if copula == 'fgm':
        a = theta*(1-2*u)
        return lvt-lvx+np.log1p(a*(1-vt))-np.log1p(a*(1-vx))
    if copula == 'amh':
        return (lvt-lvx+np.log1p(theta*(vt-1))-np.log1p(theta*(vx-1))
            -2*np.log1p(-theta*(1-u)*(1-vt))
            +2*np.log1p(-theta*(1-u)*(1-vx)))
    raise ValueError(copula)

def node(t, primary, redundancy, copula, theta, order=512, compact=True):
    """S_X(t)+integral_0^t C_1(S_X(x),S_Y(t))/C_1(S_X(x),S_Y(x)) dF_X(x)."""
    t = np.asarray(t,dtype=float).reshape(-1)
    if not np.all(np.isfinite(t) & (t >= 0)):
        raise ValueError('Node evaluation times must be finite and nonnegative.')
    z,w = rule(order)
    scale = primary[2]
    if compact:
        upper = t/(scale+t)
        r = upper[:,None]*(z+1)/2
        x = scale*r/(1-r)
        jacobian = scale/(1-r)**2
        weight = upper/2
    else:
        x = t[:,None]*(z+1)/2
        jacobian = 1
        weight = t/2
    lr = log_ratio(log_sf(x,primary),log_sf(x,redundancy),
                   log_sf(t[:,None],redundancy),copula,theta)
    value = np.exp(log_sf(t,primary))+weight*((np.exp(lr)*density(x,primary)*jacobian)@w)
    if not np.all(np.isfinite(value) & (value >= 0) & (value <= 1+2e-12)):
        raise ArithmeticError('Invalid node survival probability; check quadrature and parameters.')
    return np.minimum(value,1)

def outer(nodes, alpha=2):
    a = np.column_stack(nodes)
    if alpha == 1:
        return np.prod(a,axis=1)
    with np.errstate(divide='ignore'):
        return np.exp(-np.sum((-np.log(a))**alpha,axis=1)**(1/alpha))

def one_system(t, primaries, redundancies, theta, alpha, order=512):
    baseline = [np.exp(log_sf(t,p)) for p in primaries]
    a,b = baseline.copy(),baseline.copy()
    a[0] = node(t,primaries[0],redundancies[0],'clayton',theta,order)
    b[1] = node(t,primaries[1],redundancies[1],'clayton',theta,order)
    return outer(a,alpha),outer(b,alpha)

def two_system(t, primaries, redundancies, cop1, theta1, cop2, theta2,
               order=512, compact=True, alpha=2):
    a = [np.exp(log_sf(t,p)) for p in primaries]
    b = a.copy()
    a[0] = node(t,primaries[0],redundancies[0],cop1,theta1,order,compact)
    a[1] = node(t,primaries[1],redundancies[1],cop1,theta1,order,compact)
    b[0] = node(t,primaries[0],redundancies[1],cop2,theta2,order,compact)
    b[1] = node(t,primaries[1],redundancies[0],cop2,theta2,order,compact)
    return outer(a,alpha),outer(b,alpha)

def long_times():
    return np.unique(np.r_[np.linspace(0,80,3201),np.geomspace(80,1e5,100)])

def coordinates(t, *values):
    omega = 1/(1+np.asarray(t))
    arr = np.column_stack([omega,t,*values])
    arr = arr[np.argsort(arr[:,0])]
    return np.vstack([[0,np.inf]+[0]*len(values),arr])

def csv(out, stem, array, header):
    path = out/(stem+'_values.csv')
    np.savetxt(path,array,delimiter=',',header=header,comments='')
    GENERATED_FILES.add(path)

def save(fig, out, stem, dpi=300, **kwargs):
    for ext in ['png','pdf']:
        path = out/(stem+'.'+ext)
        fig.savefig(path,dpi=dpi,**kwargs)
        GENERATED_FILES.add(path)
    plt.close(fig)

def axes(figsize=(8,5.5), xlabel=28, ylabel=28):
    """Fixed canvas and axes rectangle: matching sizes after LaTeX placement."""
    fig,ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=.21,right=.97,bottom=.19,top=.94)
    ax.set_xlabel(r'$\omega$',fontsize=xlabel,labelpad=6)
    ax.tick_params(labelsize=21,direction='in',pad=7)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xticks(np.linspace(0,1,6))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    return fig,ax

def panel_save(fig, out, stem):
    # Keep the same canvas dimensions for all panels.
    save(fig,out,stem)

def difference_panel(out, stem, arr, label, ylim=None, yticks=None,
                     decimals=2, scientific=False):
    fig,ax = axes()
    ax.plot(arr[:,0],arr[:,4],'k-',lw=2.2,label=label)
    ax.axhline(0,color='.4',lw=.9,ls='--')
    ax.set_xlim(-.035,1.02)
    low,high = np.min(arr[:,4]),np.max(arr[:,4])
    span = max(high-low,1e-10)
    ax.set_ylim(*(ylim if ylim is not None else
                  (min(0,low)-.07*span,max(0,high)+.35*span)))
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_ylabel('Difference Function',fontsize=28,labelpad=10)
    if scientific:
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-3,-3))
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.get_offset_text().set_fontsize(19)
    else:
        ax.yaxis.set_major_formatter(FormatStrFormatter(f'%.{decimals}f'))
    ax.legend(frameon=False,fontsize=19,loc='upper right',borderaxespad=.4)
    panel_save(fig,out,stem)

def survival_panel(out, stem, t, h1, h2, gap_sign=1, separate_gap=False):
    arr = coordinates(t,h1,h2,gap_sign*(h1-h2))
    csv(out,stem,arr,'omega,t,H_S1,H_S2,positive_ordering_gap')
    fig,ax = axes()
    ax.plot(arr[:,0],arr[:,2],'k-',lw=2.2,label=r'$\bar H_{S_1}(t)$')
    ax.plot(arr[:,0],arr[:,3],'k--',lw=2.2,label=r'$\bar H_{S_2}(t)$')
    ax.set(xlim=(-.035,1.02),ylim=(-.035,1.06))
    ax.set_ylabel('Survival Function',fontsize=28,labelpad=10)
    ax.set_yticks(np.linspace(0,1,6))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.legend(frameon=False,fontsize=23,loc='center right')
    panel_save(fig,out,stem)
    if separate_gap:
        label = (r'$\Delta(\omega)=\bar H_{S_2}(t)-\bar H_{S_1}(t)$'
                 if gap_sign == -1 else
                 r'$\Delta(\omega)=\bar H_{S_1}(t)-\bar H_{S_2}(t)$')
        difference_panel(out,stem+'_difference',arr,label)
        csv(out,stem+'_difference',arr,'omega,t,H_S1,H_S2,positive_ordering_gap')


def tool(name, explicit=None):
    found = shutil.which(explicit or name)
    if found:
        return found
    raise RuntimeError(f'{explicit or name!r} was not found. Install {name} or use --{name}.')

def compile_tex(out, stem, raster=False):
    run = subprocess.run([tool('pdflatex',ARGS.pdflatex),'-interaction=nonstopmode',
        '-halt-on-error',stem+'.tex'],cwd=out,capture_output=True)
    (out/(stem+'_compile.txt')).write_bytes(run.stdout+run.stderr)
    if run.returncode:
        raise RuntimeError('LaTeX failed: '+stem)
    GENERATED_FILES.add(out/(stem+'.pdf'))
    if raster:
        subprocess.run([tool('pdftoppm',ARGS.pdftoppm),'-r','300','-singlefile',
            '-png',str(out/(stem+'.pdf')),str(out/stem)],check=True,capture_output=True)

# %% Figure 1: one-redundancy allocation diagrams

def diagram_module(center, primary, redundancy, tag):
    left,right = center-1.05,center+1.05
    if redundancy is None:
        return rf'''
\node[primary] ({tag}) at ({center},0) {{${primary}$}};
\draw ({left},0)--({tag}.west);
\draw ({tag}.east)--({right},0);
'''
    return rf'''
\node[primary] ({tag}p) at ({center},0.43) {{${primary}$}};
\node[redundancy] ({tag}r) at ({center},-0.43) {{${redundancy}$}};
\draw ({left},0)--({left},0.43)--({tag}p.west);
\draw ({tag}p.east)--({right},0.43)--({right},0);
\draw ({left},0)--({left},-0.43)--({tag}r.west);
\draw ({tag}r.east)--({right},-0.43)--({right},0);
'''

def allocation(out, name, yi, yj):
    tex = r'''\documentclass[tikz,border=3pt]{standalone}
\usepackage{stix2}
\definecolor{PrimaryFill}{HTML}{F7F7FC}
\definecolor{RedundancyFill}{HTML}{FCF8F3}
\begin{document}
\begin{tikzpicture}[line width=0.7pt,font=\Large,
primary/.style={draw,fill=PrimaryFill,minimum width=0.9cm,minimum height=0.44cm,inner sep=2pt},
redundancy/.style={draw,fill=RedundancyFill,minimum width=0.9cm,minimum height=0.44cm,inner sep=2pt}]
\path[use as bounding box] (-0.1,-0.8) rectangle (10.6,0.8);
\draw (0,0)--(2.15,0);
\draw (4.25,0)--(6.15,0);
\draw (8.25,0)--(10.5,0);
\draw[fill=white] (0,0) circle (0.035);
\draw[fill=white] (10.5,0) circle (0.035);
\node[fill=white,inner sep=2pt] at (1.05,0) {$\cdots$};
\node[fill=white,inner sep=2pt] at (5.2,0) {$\cdots$};
\node[fill=white,inner sep=2pt] at (9.4,0) {$\cdots$};
'''+diagram_module(3.2,'X_i',yi,'i')+diagram_module(7.2,'X_j',yj,'j')+r'''
\end{tikzpicture}
\end{document}
'''
    (out/(name+'.tex')).write_text(tex,encoding='utf-8')
    GENERATED_FILES.add(out/(name+'.tex'))
    compile_tex(out,name)

def figure_01(out):
    allocation(out,'allocation_one_S1','Y_1',None)
    allocation(out,'allocation_one_S2',None,'Y_2')
    REPORT['1'] = {'panels':2,'type':'TikZ vector diagrams'}

# %% Figure 2: Example 1, gamma positive examples and Weibull counterexamples

def figure_02(out):
    t = long_times()
    p = [('gamma',2,3)]*5
    y = [('gamma',2,2),('gamma',2,6)]
    for alpha,stem in [(1,'comparison_th1_gamma'),(1.2,'comparison_th2_gamma')]:
        h1,h2 = one_system(t,p,y,4,alpha)
        assert np.min(h2-h1)>-1e-12
        survival_panel(out,stem,t,h1,h2,gap_sign=-1,separate_gap=True)
    # Figure 2(e): Weibull hazard-order counterexample.
    t = np.linspace(0,40,4001)
    p = ('weibull',2,5)
    r1 = node(t,p,('weibull',2,9),'clayton',4,512,False)
    r2 = node(t,p,('weibull',6,4.8),'clayton',4,512,False)
    s = np.exp(log_sf(t,p))
    h1,h2 = r1*s**4,r2*s**4
    arr = coordinates(t,h1,h2,h1-h2)
    csv(out,'g_comments_th1_counter',arr,'omega,t,H_S1,H_S2,difference')
    assert (h1-h2).min()<-.007 and (h1-h2).max()>.009
    difference_panel(out,'g_comments_th1_counter',arr,
        r'$\Delta(\omega)=\bar H_{S_1}(t)-\bar H_{S_2}(t)$',
        ylim=(-.01,.014),yticks=[-.01,0,.01])
    # K(z)=z1*min(z2,z3)*z4*z5 and R_2>=u give H_S2=u**4.
    t = np.linspace(0,30,3000)
    p = ('weibull',2,6)
    s = np.exp(log_sf(t,p))
    r = node(t,p,('weibull',2,3),'clayton',4,256,False)
    survival_panel(out,'g_comments_th2_asymmetric',t,r*s**3,s**4)
    REPORT['2'] = {'panels':6,'positive_family':'gamma(shape=2)',
        'positive_scales':[3,2,6],'Clayton_theta':4,
        'outer_alphas':[1,1.2],'counterexample_family':'Weibull'}

# %% Figure 3: Example 2, log-logistic distributions

def figure_03(out):
    t = long_times()
    p = [('ll',3,a) for a in [4,7,9,13,22]]
    y = [('ll',3,b) for b in [12,10]]
    for alpha,stem in [(1,'comparison_th3_loglogistic'),(2,'comparison_th4_loglogistic')]:
        h1,h2 = one_system(t,p,y,2,alpha)
        assert np.min(h1-h2)>-1e-12
        survival_panel(out,stem,t,h1,h2,separate_gap=True)
    REPORT['3'] = {'panels':4,'family':'LL(shape=3)',
        'primary_scales':[4,7,9,13,22],'redundancy_scales':[12,10],
        'Clayton_theta':2,'outer_alphas':[1,2]}

# %% Figure 4: parameter sensitivity, same Example 2 margins

def figure_04(out):
    t = long_times()
    p = [('ll',3,a) for a in [4,7,9,13,22]]
    y = [('ll',3,b) for b in [12,10]]
    styles = ['-','--','-.']
    for inner in [True,False]:
        stem = 'g_sensitivity_inner_clayton' if inner else 'g_sensitivity_outer_gumbel'
        params = [1,2,4] if inner else [1.2,2,4]
        taus = ['1/3','1/2','2/3'] if inner else ['1/6','1/2','3/4']
        fig,ax = axes()
        curves = []
        for val,tau,ls in zip(params,taus,styles):
            theta,alpha = (val,2) if inner else (2,val)
            h1,h2 = one_system(t,p,y,theta,alpha)
            arr = coordinates(t,h1,h2,h1-h2)
            csv(out,stem+f'_parameter{val:g}',arr,'omega,t,H_S1,H_S2,difference')
            label = (rf'$\theta={val:g},\ \tau_{{\rm in}}={tau}$' if inner
                     else rf'$\alpha={val:g},\ \tau_{{\rm out}}={tau}$')
            ax.plot(arr[:,0],arr[:,4],color='black',ls=ls,lw=2.1,label=label)
            curves.append((arr[:,0],arr[:,4],ls))
        ax.set(xlim=(-.035,1.02),ylim=(-.014,.46),yticks=np.arange(0,.41,.1))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_ylabel('Difference Function',fontsize=28,labelpad=10)
        ax.legend(frameon=False,fontsize=19,loc='upper right')
        if inner:
            small = ax.inset_axes([.57,.36,.39,.24])
            for curve_x,curve_y,ls in curves:
                small.plot(curve_x,curve_y,color='black',ls=ls,lw=1.6)
            small.set(xlim=(.160,.172),ylim=(.3648,.3666),
                      xticks=[.16,.17],yticks=[.365,.366])
            small.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            small.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
            small.tick_params(direction='in',labelsize=12)
            ax.indicate_inset_zoom(small,edgecolor='.5',linewidth=.8)
        panel_save(fig,out,stem)
    REPORT['4'] = {'panels':2,'inner_thetas':[1,2,4],'outer_alphas':[1.2,2,4]}

# %% Figure 5: two-redundancy allocation diagrams

def figure_05(out):
    allocation(out,'allocation_two_T1','Y_1','Y_2')
    allocation(out,'allocation_two_T2','Y_2','Y_1')
    REPORT['5'] = {'panels':2,'type':'TikZ vector diagrams'}

# %% Figure 6: Example 3, Clayton versus product inner copulas

def figure_06(out):
    t = np.linspace(0,30,3000)
    p = [('weibull',2,6)]*5
    y = [('weibull',2,3)]*2
    h1,h2 = two_system(t,p,y,'clayton',4,'product',0,512,False)
    arr = coordinates(t,h1,h2,h2-h1)
    assert np.min(h2-h1)>-1e-12
    csv(out,'Th3s',arr,'omega,t,H_T1,H_T2,difference_H_T2_minus_H_T1')
    difference_panel(out,'Th3s',arr,
        r'$\Delta(\omega)=\bar H_{T_2}(t)-\bar H_{T_1}(t)$')
    REPORT['6'] = {'panels':1,'primary_Weibull':[2,6],'redundancy_Weibull':[2,3],
        'Clayton_theta':4,'product_theta':0,'GH_alpha':2,'difference':'H_T2-H_T1'}

# %% Figure 7: Example 4, positive illustrations

def figure_07(out):
    t = np.unique(np.r_[0,np.geomspace(1e-5,.1,90),np.linspace(.1,80,1100),np.geomspace(80,500,150)])
    p = [('weibull',2,a) for a in [10,18,20,30,45]]
    y = [('half_logistic',1,20),('exp',1,20)]
    h1,h2 = two_system(t,p,y,'fgm',.5,'fgm',.5,256,False)
    arr = coordinates(t,h1,h2,h1-h2)
    csv(out,'k_th6_fgm_gain',arr,'omega,t,H_T1,H_T2,difference')
    assert arr[:,4].min()>-1e-12
    difference_panel(out,'k_th6_fgm_gain',arr,DELTA,
        yticks=[0,.005,.010,.015,.020],decimals=3)
    t = np.unique(np.r_[0,np.geomspace(1e-4,.1,120),np.linspace(.1,10,800),
                        np.linspace(10,30,250),np.geomspace(30,200,65)])
    p = [('exp',1,a) for a in [4,2,7,9,11]]
    y = [('exp',1,.5),('half_logistic',1,.5)]
    h1,h2 = two_system(t,p,y,'product',0,'clayton',.5,256,False)
    arr = coordinates(t,h1,h2,h1-h2)
    csv(out,'j_th7_auxiliary',arr,'omega,t,system1,system2,difference')
    assert arr[:,4].min()>-1e-12
    difference_panel(out,'j_th7_auxiliary_comparison',arr,DELTA,
        yticks=[0,.01,.02,.03,.04,.05])
    REPORT['7'] = {'panels':2,'a_FGM_theta':.5,'b_product_vs_Clayton_theta':.5,
        'GH_alpha':2,'x_tick_decimals':2,'a_title_removed':True}

# %% Figure 8: Example 5, log-logistic/FGM and log-logistic/AMH counterexamples

def figure_08(out):
    times = np.unique(np.r_[1/np.linspace(.002,1,1600)-1,2.,6.])
    p = [('ll',3,a) for a in [10,30,40,50,60]]
    y = [('ll',3,b) for b in [2,1]]
    h1,h2 = two_system(times,p,y,'fgm',.8,'fgm',.8,768,False)
    arr = coordinates(times,h1,h2,h1-h2)
    csv(out,'verified_th6_counterexample',arr,'omega,t,H_T1,H_T2,difference')
    q1,q2 = two_system(np.array([2.,6.]),p,y,'fgm',.8,'fgm',.8,1024,False)
    assert q1[0]>q2[0] and q1[1]<q2[1]
    u,theta = Fraction(19,20),Fraction(4,5)
    def c(v):
        return v*(1+theta*(1-2*u)*(1-v))
    def sf(t,s):
        return Fraction(s**3,s**3+t**3)
    exact = c(sf(6,2))/c(sf(4,2))-c(sf(6,1))/c(sf(4,1))
    assert exact == Fraction(-67621,3636424)
    difference_panel(out,'verified_th6_counterexample',arr,DELTA,
        scientific=True)
    t = np.unique(np.r_[np.linspace(0,120,2401),np.geomspace(120,1e5,80)])
    p = [('ll',3,a) for a in [15,10,40,50,60]]
    y = [('ll',3,b) for b in [2,4]]
    h1,h2 = two_system(t,p,y,'amh',.8,'amh',.8,256,True)
    arr = coordinates(t,h1,h2,h1-h2)
    csv(out,'g_final_th7_counter_loglogistic',arr,'omega,t,H_T1,H_T2,difference')
    w1,w2 = two_system(np.array([4.,11.]),p,y,'amh',.8,'amh',.8,1024,True)
    assert w1[0]>w2[0] and w1[1]<w2[1]
    difference_panel(out,'g_final_th7_counter_loglogistic',arr,DELTA,
        decimals=3)
    REPORT['8'] = {'panels':2,'family':'LL(shape=3)','a_FGM_theta':.8,
        'a_primary_scales':[10,30,40,50,60],'a_redundancy_scales':[2,1],
        'a_exact_B':str(exact),'a_witness_differences':(q1-q2).tolist(),
        'b_AMH_theta':.8,'b_primary_scales':[15,10,40,50,60],
        'b_redundancy_scales':[2,4],'b_witness_differences':(w1-w2).tolist(),
        'x_tick_decimals':2}

# %% Figure 9: Example 6, analytic Clayton derivatives, theta=2 in both panels

def figure_09(out):
    # A = C_11/C_1, evaluated by differentiating log C_1 analytically.
    u,v = np.meshgrid(np.linspace(.05,.95,50),np.linspace(.05,.95,50))
    theta = 2
    den = u**(-theta)+v**(-theta)-1
    a = -(theta+1)/u+(theta+1)*u**(-theta-1)/den
    csv(out,'Claytonu2',np.c_[u.ravel(),v.ravel(),a.ravel()],'u,v,C11_over_C1')
    style()
    fig = plt.figure(figsize=(8,7.5))
    ax = fig.add_subplot(projection='3d')
    cmap = LinearSegmentedColormap.from_list('original_clayton',
        ['#2E86AB','#A23B72','#F18F01','#C73E1D','#3E1D1D'])
    ax.plot_surface(u,v,a,cmap=cmap,linewidth=.5,antialiased=True)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='u',ylabel='v')
    ax.tick_params(labelsize=11)
    ax.view_init(elev=30,azim=-60)
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    save(fig,out,'Claytonu2',bbox_inches='tight',pad_inches=.12)
    u,v = np.meshgrid(np.linspace(.015,.985,151),np.linspace(.015,.985,151))
    den = u**(-theta)+v**(-theta)-1
    L = (theta+1)*v**(-theta)/den
    dv = -(theta+1)*theta*(u**(-theta)-1)*v**(-theta-1)/den**2
    assert np.all((L>0)&(L<3)) and np.all(dv<0)
    csv(out,'clayton_theta2_L',np.c_[u.ravel(),v.ravel(),L.ravel(),dv.ravel()],
        'u,v,v_C12_over_C1,derivative_wrt_v')
    fig = plt.figure(figsize=(8,5.5))
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(u,v,L,cmap='plasma',linewidth=0,antialiased=True,rasterized=True)
    ax.view_init(elev=25,azim=-55)
    ax.set(xlim=(0,1),ylim=(0,1),zlim=(0,3),xlabel=r'$u$',ylabel=r'$v$')
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)
    ax.set_yticks([.2,.4,.6,.8,1])
    ax.set_zticks([0,1,2,3])
    ax.tick_params(labelsize=11,pad=1)
    ax.set_box_aspect((1.2,1.2,.8))
    fig.subplots_adjust(left=0,right=1,bottom=.04,top=.98)
    save(fig,out,'clayton_theta2_L',bbox_inches='tight')
    REPORT['9'] = {'panels':2,'family':'Clayton','theta':2,'L_range':'0<L<3'}

# %% Figure 10: Example 7, AMH analytic derivatives

def amh_L(u,v,theta):
    return (1+theta*v/(1-theta+theta*v)
            -2*theta*(1-u)*v/(1-theta*(1-u)*(1-v)))

def surface_amh(out, theta, stem, kind):
    u,v = np.meshgrid(np.linspace(.01,.99,80),np.linspace(.01,.99,80))
    z = (amh_L(u,v,theta) if kind == 'L'
         else 2*theta*(v-1)/(1-theta*(1-u)*(1-v)))
    csv(out,stem,np.c_[u.ravel(),v.ravel(),z.ravel()],'u,v,'+kind)
    fig = plt.figure(figsize=(8,7.5))
    ax = fig.add_subplot(projection='3d')
    cmap = ('plasma' if theta>0 else LinearSegmentedColormap.from_list(
        'original_negative',['#287fa5','#555587','#c24c57','#ef7d00']))
    ax.plot_surface(u,v,z,cmap=cmap,edgecolor='none',alpha=.9,
                    antialiased=True,rcount=80,ccount=80)
    ax.set_xlabel('u',fontsize=12,labelpad=8)
    ax.set_ylabel('v',fontsize=12,labelpad=8)
    ax.tick_params(labelsize=11)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.view_init(elev=30,azim=45 if theta>0 or kind=='A' else -60)
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
    save(fig,out,stem,bbox_inches='tight',pad_inches=.12)

def figure_10(out):
    surface_amh(out,.5,'AMHu0.5_revised','A')
    surface_amh(out,.5,'AMHuv0.5_revised','L')
    surface_amh(out,-.6,'AMHu-0.6_revised','A')
    surface_amh(out,-.6,'AMHuv-0.6_revised','L')
    REPORT['10'] = {'panels':4,'family':'AMH','thetas':[.5,.5,-.6,-.6]}

# %% Figure 11: Example 8, FGM analytic derivatives at the manuscript parameters

def figure_11(out):
    cmap = LinearSegmentedColormap.from_list('original_fgm',
        ['#2E86AB','#A23B72','#F18F01','#C73E1D','#3E1D1D'])
    cases = [('FGMu0.5',.5,'A'),('FGMuv0.5',.5,'L'),
             ('FGMu-0.7',-.7,'A'),('FGMuv-0.2',-.2,'L')]
    for stem,theta,kind in cases:
        u,v = np.meshgrid(np.linspace(.01,.99,80),np.linspace(.01,.99,80))
        den = 1+theta*(1-2*u)*(1-v)
        z = (-2*theta*(1-v)/den if kind=='A'
             else (1+theta*(1-2*u)*(1-2*v))/den)
        csv(out,stem,np.c_[u.ravel(),v.ravel(),z.ravel()],'u,v,'+kind)
        fig = plt.figure(figsize=(8,7.5))
        ax = fig.add_subplot(projection='3d')
        ax.plot_surface(u,v,z,cmap='plasma' if theta>0 else cmap,
                        linewidth=.1,antialiased=True,rcount=80,ccount=80)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='u',ylabel='v')
        ax.tick_params(labelsize=11)
        ax.view_init(elev=30,azim=45 if theta>0 else -60)
        fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.98)
        save(fig,out,stem,bbox_inches='tight',pad_inches=.12)
    REPORT['11'] = {'panels':4,'family':'FGM','thetas':[.5,.5,-.7,-.2]}

# %% Run one figure or all figures; report and hashes

def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure',default='numerical',
                        choices=['all','numerical','diagrams']+[str(i) for i in range(1,12)])
    parser.add_argument('--output-dir',type=Path,
                        default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--pdflatex')
    parser.add_argument('--pdftoppm')
    ARGS = parser.parse_args()
    out = ARGS.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    REPORT.clear()
    GENERATED_FILES.clear()
    style()
    if ARGS.figure == 'all':
        selected = list(range(1,12))
    elif ARGS.figure == 'numerical':
        selected = [2,3,4,6,7,8,9,10,11]
    elif ARGS.figure == 'diagrams':
        selected = [1,5]
    else:
        selected = [int(ARGS.figure)]
    for n in selected:
        globals()[f'figure_{n:02}'](out)
        print(f'Figure {n} completed.',flush=True)
    report = {'figures':REPORT,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'numpy_version':np.__version__,'matplotlib_version':matplotlib.__version__,
        'selected_figures':selected,'external_data_used':False,
        'output_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(GENERATED_FILES)}}
    (out/'ordered_figure_reproduction.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
