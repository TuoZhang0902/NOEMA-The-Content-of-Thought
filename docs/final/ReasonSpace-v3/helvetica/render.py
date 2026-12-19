"""Run python3 -B render.py in the manuscript directory.
Uses the archived map and matched model trajectories. No generated imagery."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle, PathPatch
from matplotlib.path import Path as Curve
from matplotlib import font_manager as fm
from fontTools.ttLib import TTCollection
from tempfile import TemporaryDirectory

# Extract individual system faces temporarily, since not all Matplotlib
# backends can select a bold face from a TrueType collection.
fontdir=TemporaryDirectory()
fm.fontManager.ttflist[:]=[f for f in fm.fontManager.ttflist if f.name not in ('Helvetica','Times')]
for family,weights in [('Helvetica',('Helvetica','Helvetica-Bold')),('Times',('Times-Roman',))]:
    for face in TTCollection('/System/Library/Fonts/'+family+'.ttc',lazy=True).fonts:
        ps=face['name'].getDebugName(6)
        if ps in weights:
            file=Path(fontdir.name)/(ps+'.ttf')
            face.save(file)
            fm.fontManager.addfont(file)

from math import hypot
import fitz

out=Path(__file__).resolve().parent/'figures'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(out.parent/'checks'))
from v3 import validation, base
raw,count=validation()
with (base/'paired.csv').open() as f: data=list(csv.DictReader(f))
rec=next(x for x in data if x['id']==raw['family_id'])
moves=rec['actions'].split()
tracks=[[tuple(raw['start'])]+[tuple(map(int,s)) for s in rec[k].split()] for k in ('D_pos','R_free')]
walls=set(map(tuple,raw['walls']))
assert moves==['down','up','left','left'] and tracks[0][2:]==[(5,4)]*3 and tracks[1][3:]==[(5,3),(5,2)]
pairs=[]
for x in data:
    e=x['true_events'].split()
    if 'wall' not in e: continue
    i=e.index('wall')
    t,d,r=[x[k].split() for k in ('truth','D_pos','R_free')]
    if i and t[:i]==d[:i]==r[:i]: pairs.append((d[i]==t[i],r[i]==t[i]))
pairs.sort(reverse=True)
assert [sum(a) for a in zip(*pairs)]==[count['D'],count['R']] and len(pairs)==58
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'noema','hatch.linewidth':.38})
ink='#152936'; red='#C43F25'; green='#006958'; white='#FFFFFF'
def start(h,bg=white):
    global fig,ax
    fig=plt.figure(figsize=(5.5,h/72),facecolor=bg)
    ax=fig.add_axes([0,0,1,1],xlim=(0,396),ylim=(h,0))
    ax.axis('off')
def label(x,y,t,size=9,c=ink,font='Helvetica',ha='center',slant=False,bold=False):
    ax.text(x,y,t,va='center',ha=ha,color=c,fontsize=size,fontfamily=font,
            fontweight='bold' if bold else 'normal',fontstyle='italic' if slant else 'normal',zorder=15)
def poly(pts,fc,ec='none',w=.4,z=2,hatch=None):
    ax.add_patch(Polygon(pts,closed=True,facecolor=fc,edgecolor=ec,lw=w,zorder=z,hatch=hatch,joinstyle='round'))
def stroke(pts,c=ink,w=.7,z=4,dash='-'):
    ax.plot(*zip(*pts),lw=w,color=c,ls=dash,solid_capstyle='round',solid_joinstyle='round',zorder=z)
def dot(p,r,fc,ec='none',w=.6,z=7):
    ax.add_patch(Circle(p,r,fc=fc,ec=ec,lw=w,zorder=z))
def arrow(a,b,c,w=1.3,head=4,z=6,outline=False):
    x,y=a;u,v=b; dx=u-x;dy=v-y; l=hypot(dx,dy);dx/=l;dy/=l
    if outline: arrow((x-dx*.7,y-dy*.7),(u+dx*1.4,v+dy*1.4),white,w+1.8,head+2,z-1)
    X,Y=u-head*dx,v-head*dy
    stroke([(x,y),(X+dx*.4,Y+dy*.4)],c,w,z)
    poly([(u,v),(X-dy*head*.51,Y+dx*head*.51),(X+dy*head*.51,Y-dx*head*.51)],c,z=z)
def save(name):
    for ext in ['pdf','svg']:
        fig.savefig(out/(name+'.'+ext),metadata={'CreationDate':None} if ext=='pdf' else {'Date':None})
    plt.close(fig)
    with fitz.open(out/(name+'.pdf')) as doc:
        p=doc[0]
        assert not p.get_images() and p.rect.width==396
        p.get_pixmap(matrix=fitz.Matrix(3.4,3.4)).save(out/(name+'.png'))
def relief():
    start(158)
    for k,X in enumerate([98,298]):
        def at(r,c,h=0):
            return (X+(c-r)*15.1,20+(r+c-1)*8.2-h)
        def tile(r,c,h=0,a=.475):
            return [at(r+i*a,c+j*a,h) for i,j in [(-1,-1),(-1,1),(1,1),(1,-1)]]
        def block(r,c,b,h,colors,z,a=.476):
            t=tile(r,c,h,a);s=tile(r,c,b,a)
            for j in [1,2]:poly([t[j],s[j],s[j+1],t[j+1]],colors[j],z=z)
            poly(t,colors[0],z=z+.05)
        block(3.5,3.5,-6,-.6,('#BCCBD0','#80959F','#A3B4BA'),1,3)
        for n,(r,c) in enumerate(sorted(((r,c) for r in range(1,7) for c in range(1,7)),key=sum)):
            z=2+n*.08
            block(r,c,-1,0,('#F1F4F1','#BBCBD0','#C3D0D1'),z)
            if (r,c) in walls:
                colors=('#557483','#244353','#395967') if (r,c)!=(5,3) else ('#F4A17B','#BA4727','#D76940')
                block(r,c,0,10,colors,z+.06)
                if (r,c)==(5,3): poly(tile(r,c,10),'none','#873919',.4,5,'////')
        for i in range(1,7):
            for r,c,dx in [(i,.5,-11),(.5,i,11)]:
                a,b=at(r,c)
                label(a+dx*.65,b-14,str(i),8,steel)
        label(X-66,21,'row',8,steel)
        label(X+66,21,'column',8,steel)
        # Arrows are model predictions projected onto the floor, never an overpass.
        x,y=at(5,4)
        arrow((x-4,y+.3),(x-16,y+7),ink,1.25,4)
        arrow((x-12,y+9.2),(x-.7,y+3.25),ink,1.25,4)
        label(x-21,y+5,'1',8.1)
        label(x-4,y+13,'2',8.1)
        dot((x,y),4.25,white,ink,1)
        if k==0:
            dot((x,y),2.45,green)
            stroke([(x-11,y-2),(x-4,y-6)],white,3,8)
            stroke([(x-11,y-2),(x-4,y-6)],green,1.8,9)
        else:
            for col in [4,3]:
                a,b=at(5,col)
                arrow((a-4.2,b-2.28),(a-12.3,b-6.68),red,1.65,4.15,10,True)
            dot(at(5,3),2.0,red,white,.7,11)
            dot(at(5,2),3.45,red,white,.9,11)
        label(X,136,['D   /   Two stops','R   /   Through the wall'][k],10,ink,'Helvetica',bold=True)
        for j,(r,c) in enumerate(tracks[k][2:]):
            label(X+45*(j-1),150,f'({r},{c})',9)
        for mid in [X-22.5,X+22.5]:
            arrow((mid-6,150),(mid+6,150),ink,.72,3.2)
    save('D1')
from v3 import matched, rows, cell
import numpy as np
sys.path.insert(0,str(base))
from verify import verify
plt.rcParams.update({'mathtext.fontset':'stix','font.family':'Helvetica'})
steel='#3C6376'
def board(X,Y,u,grid,rs,cs,highlight=None):
    """Tile centers are the projection of one-based (row,column) coordinates."""
    def project(r,c,z=0):
        a,b=r-rs.start+.5,c-cs.start+.5
        return X+u*(b-a-(len(cs)-len(rs))/2),Y+u*.543*(a+b)-z
    def tile(r,c,z,a):
        return [project(r+i*a,c+j*a,z) for i,j in [(-1,-1),(-1,1),(1,1),(1,-1)]]
    for j,(r,c) in enumerate(sorted(((r,c) for r in rs for c in cs),key=sum)):
        solid=[r,c] in grid['walls']
        h=.62*u if solid else 0
        top=tile(r,c,h,.48);foot=tile(r,c,-.17*u,.48)
        colors=('#EFF3F1','#9FAFB6','#BBCAD0')
        if solid: colors=('#F4A17B','#BA4727','#D76940') if (r,c)==highlight else ('#587684','#244353','#395967')
        z=1+j*.07
        for n in [1,2]: poly([top[n],foot[n],foot[n+1],top[n+1]],colors[n],z=z)
        poly(top,colors[0],'#AFC0C5' if not solid else colors[0],.29,z+.04)
    return project

def follow():
    (g,b,o),score=matched()
    start(158)
    label(93,6,'R   /   Natural map pair',9.5,bold=True)
    label(93,73,'R   /   Same open map, supplied cell',9.5,bold=True)
    stroke([(6,64),(179,64)],'#CAD3D7',.55)
    label(296,6,'Successes in 54 matched families',9.5,bold=True)
    label(296,20,'Exploratory, single seed 4776',8.4,steel)
    stroke([(188,2),(188,155)],'#CAD3D7',.5)
    def diamond(a):
        poly([(a[0]+i*3.35,a[1]+k*3.35) for i,k in [(0,-1),(1,0),(0,1),(-1,0)]],white,green,1,7)
    def hit(p,ok):
        if ok: dot(p,2.85,ink,white,.8,8)
        else:
            x,y=p
            for c,w,z in [(white,3,8),(red,1.55,9)]:
                for a in [-2.55,2.55]:stroke([(x-2.55,y-a),(x+2.55,y+a)],c,w,z)
    dot((12,142),2.55,white,green,1,7)
    diamond((85,142))
    label(20,142,'True cell',8.5,ha='left')
    label(93,142,'Supplied cell',8.5,ha='left')
    hit((12,153),True);hit((85,153),False)
    label(20,153,'R correct',8.5,ha='left')
    label(93,153,'R incorrect',8.5,ha='left')
    for j,(title,grid,arm) in enumerate([('Blocked',b,'B'),('Open',o,'O1'),('Set (4,4)',o,'shift'),('Set (4,3)',o,'control')]):
        X=48+(j%2)*89;Y=27+(j//2)*67
        label(X,Y-10,title,9)
        proj=board(X,Y,11.9,grid,range(3,5),range(3,6),(4,3))
        truth=list(map(cell,grid['positions'][1:])) if j<2 else g['targets'][arm]
        pred=g['pred']['R'][arm] if j<2 else g['edit']['R'][arm]['final']
        def pt(s): return proj(*map(int,s))
        a,v,t=map(pt,truth)
        stroke([a,v],green,1.65,6)
        end=tuple(.23*i+.77*j for i,j in zip(v,t)) if pred==truth[-1] else t
        arrow(v,end,green,1.45,4,6)
        if j<2:dot(a,2.55,white,green,1,7)
        else: diamond(a)
        hit(pt(pred),pred==truth[-1])
    def mark(x,y,filled):
        if filled: dot((x,y),2.45,steel,z=9)
        else: dot((x,y),4.4,white,ink,1.05,7)
    mark(215,37,False);label(224,37,'Natural pair',8.75,ha='left')
    mark(297,37,True);label(306,37,'Supplied states',8.75,ha='left')
    def scale(n):return 255+128*n/54
    for n in [0,18,36,54]:
        x=scale(n)
        stroke([(x,46),(x,140)],'#D2DBDE',.55)
        label(x,150,str(n),8.35)
    for name,key,y in [('Text D','D',64),('Cell R','R',98),('Wall-blind','Rule',132)]:
        a,b=score[key]
        label(198,y,name,9,ha='left')
        stroke([(scale(a),y),(scale(b),y)],steel,1)
        mark(scale(a),y,False);mark(scale(b),y,True)
        label(scale(a),y-10,str(a),9)
        if a!=b:label(scale(b),y-10,str(b),9,steel)
    save('D3')

def dynamics():
    global fig
    records=verify()
    with (out.parent/'checks/wall_ce.csv').open() as f: data=list(csv.DictReader(f))
    assert [int(x['update']) for x in data]==list(range(1,2501))
    loss=np.array([float(x['mean_wall_ce']) for x in data])
    assert np.isfinite(loss).all() and (loss>=0).all()
    assert [x['teacher_wall_hits'] for x in records]==[35,14,12,7,11]
    fig,axes=plt.subplots(1,2,figsize=(5.5,2.03))
    fig.subplots_adjust(left=.102,right=.98,top=.815,bottom=.228,wspace=.38)
    a,b=axes
    a.plot(range(1,2501),loss,color='#A8BEC7',lw=.42)
    a.plot(range(50,2501,50),loss.reshape(-1,50).mean(axis=1),color=steel,lw=1.25,label='50-update mean')
    a.set(xlim=(0,2500),ylim=(0,None),xticks=[0,1000,2000,2500])
    a.set_xlabel('Optimizer update',fontsize=9)
    a.set_ylabel('Cross-entropy (nats)',fontsize=9)
    for k,n,t,fmt,c in [('ignore_match_hits',600,'Rule match (n = 600)','o-',steel),('teacher_wall_hits',120,'Wall stop (n = 120)','s--',red)]:
        b.plot(range(1,6),[100*r[k]/n for r in records],fmt,color=c,label=t,ms=3.4,lw=1.2)
    b.set(xlim=(.88,5.12),ylim=(0,104),xticks=range(1,6),yticks=[0,25,50,75,100])
    b.set_xlabel('Epoch',fontsize=9)
    b.set_ylabel('Percent',fontsize=9)
    for axis,name in zip(axes,['D   /   Wall-token loss','R   /   True previous cell']):
        axis.set_title(name,fontweight='bold',fontsize=10,pad=9,color=ink)
        axis.spines[['top','right']].set_visible(False)
        axis.spines[['left','bottom']].set_linewidth(.55)
        axis.tick_params(labelsize=8,length=2.3,width=.55,colors=ink)
        axis.grid(axis='y',color='#CFD9DD',lw=.4)
        axis.set_axisbelow(True)
        axis.legend(fontsize=8,frameon=False,loc='center right',handlelength=1.65)
    save('D4')
from audit import contrasts, architecture
from decimal import Decimal,ROUND_HALF_UP
def phase1():
    start(83)
    def entry(x,y,t,c=ink,ha='center'):
        label(x,y,t,9,c,font='Times',ha=ha)
    for y in [1,18,82]:
        stroke([(1,y),(395,y)],ink,.7 if y!=18 else .45)
    for x,name in [(32,'Outcome'),(83,'Baseline'),(123,'C2'),(202,'Difference (pp)'),(282,'Est.'),(350,'95% interval')]:
        entry(x,9,name)
    def scale(v):return 185+7.1*v
    for n in [-5,0,5,10]:
        x=scale(n)
        stroke([(x,20),(x,68)],steel if n==0 else '#D2DBDE',.65 if n==0 else .4)
        label(x,74,str(n).replace('-','−'),8,steel)
    for y,(key,m,b,a,v,(lo,hi)) in zip([28,45,62],contrasts()):
        primary=key=='J'
        color=green if primary else ink
        entry(2,y,'Critical cell' if primary else 'Endpoint',color,ha='left')
        entry(69,y,m,color)
        entry(104,y,str(b),color,ha='right')
        entry(133,y,str(a),color,ha='right')
        stroke([(scale(lo),y),(scale(hi),y)],color,1.05)
        for i in [lo,hi]:stroke([(scale(i),y-2),(scale(i),y+2)],color,.8)
        dot((scale(v),y),2.45,color if primary else white,color,1)
        val=Decimal(str(v)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP)
        entry(298,y,f'{val:+.3f}'.replace('-','−'),color,ha='right')
        entry(392,y,f'[{lo:.3f}, {hi:.3f}]'.replace('-','−'),color,ha='right')
    save('phase1')

if __name__=='__main__':
    architecture()
    relief();phase1();follow();dynamics()
