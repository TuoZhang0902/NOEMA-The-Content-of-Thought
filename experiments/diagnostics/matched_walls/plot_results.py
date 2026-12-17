"""Draw the matched-pair figure from scored predictions using Matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

out = Path('results')
report = json.loads((out / 'summary.json').read_text())
domain = 'steps_1_to_3'
left, right = [report['models'][i]['counts'][domain] for i in ('C1', 'C2')]
diff = report['comparison']['results'][domain]
n = left['families']
assert n == right['families'] == 600
ink, soft, rule = '#112c3e', '#405568', '#d7e0e4'
a, b = '#1767a0', '#aa4219'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'pdf.fonttype':42})
fig = plt.figure(figsize=(10.2, 5.55), facecolor='white')
def label(x, y, s, **kw):
    fig.text(x,y,s,va='center',**kw)

label(.035,.945,'Position tracking and final answers after a wall moves',fontsize=18,weight='bold')
label(.035,.882,'600 matched pairs  •  One blocked move at step 1, 2 or 3  •  Qwen2.5-VL-3B, epoch 5',fontsize=11,color=soft)
label(.035,.798,'Exact accuracy',fontsize=11,weight='bold')
label(.242,.798,'●  C1   weight 0.1',fontsize=10,color=a,weight='bold')
label(.438,.798,'◆  C2   weight 0.5',fontsize=10,color=b,weight='bold')
label(.84,.798,'C2 − C1  [95% CI]',ha='center',fontsize=10,weight='bold')
ax = fig.add_axes([.242,.275,.431,.463])
ax.set_xlim(0,100)
ax.set_ylim(-.65,5.15)
ax.set_xticks(range(0,101,20))
ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
ax.tick_params(axis='x',length=0,colors=soft,pad=6,labelsize=9)
ax.set_yticks([])
ax.grid(axis='x',lw=.75,color=rule,zorder=0)
for edge in ax.spines.values(): edge.set_visible(False)
ax.axhline(2.35,color=rule,lw=.9)
def yfig(y):
    return .275+.463*(y+.65)/5.80
def ci(key):
    value=diff[key]
    lo,hi=value['ci95_pp']
    return f"{value['pp']:+.1f}  [{lo:+.1f}, {hi:+.1f}]".replace('-', '−')
for y, caption in [(5.05,'Position at that move'),(1.95,'Final coordinate')]:
    label(.035,yfig(y),caption,weight='bold',fontsize=10)
for y, name, key in [(4.15,'Free move','position_control'),(3.1,'Blocked move','position_blocked'),
                      (1.13,'Free move','final_control'),(.10,'Blocked move','final_blocked')]:
    x1,x2=left[key]*100/n,right[key]*100/n
    label(.048,yfig(y),name,fontsize=10.5,color=soft)
    ax.plot([x1,x2],[y,y],lw=2.5,color='#95aeba',zorder=2)
    for x,other,col,marker,side in [(x1,x2,a,'o',-1),(x2,x1,b,'D',1)]:
        side=side if x1==x2 else (-1 if x<other else 1)
        ax.scatter(x,y,s=60,marker=marker,c=col,edgecolor='white',linewidth=.85,zorder=4)
        ax.annotate(f'{x:.1f}%',(x,y),xytext=(8*side,0),textcoords='offset points',va='center',
                    ha='left' if side==1 else 'right',fontsize=10,color=col,fontweight='bold',
                    bbox={'facecolor':'white','edgecolor':'none','pad':.4},clip_on=False)
    label(.84,yfig(y),ci(key),fontsize=10.5,ha='center',family='DejaVu Sans Mono')
label(.035,.154,'Difference in position gains, blocked minus free',weight='bold',fontsize=11)
label(.84,.154,ci('position_did'),ha='center',family='DejaVu Sans Mono',weight='bold',fontsize=11)
label(.035,.088,'Changes are in percentage points. Intervals resample whole map pairs within each step 10,000 times.',fontsize=9.25,color=soft)
label(.035,.045,'Each model uses its own position head. The final answer is decoded separately. Intervals hold both checkpoints fixed.',fontsize=9.25,color=soft)
Path('outputs').mkdir(exist_ok=True)
fig.savefig('outputs/ReasonSpace_Wall.png',dpi=240)
fig.savefig('outputs/ReasonSpace_Wall.pdf')
