"""Generate uncompressed Draw.io source. All labels, connectors and tiles are native."""
from xml.etree import ElementTree as ET
from pathlib import Path
import json
grid=json.loads(Path('checks/maps.jsonl').read_text())
doc=ET.Element('mxfile',host='app.diagrams.net')
model=ET.SubElement(ET.SubElement(doc,'diagram',id='rs',name='Information flow'),'mxGraphModel',grid='0',page='0',adaptiveColors='auto')
root=ET.SubElement(model,'root')
ET.SubElement(root,'mxCell',id='0')
ET.SubElement(root,'mxCell',id='1',parent='0')
ink='#172D3C'; grey='#426575'; teal='#00685D'; rust='#AB391D'
def node(key,x,y,w,h,style,value='',parent='1'):
    obj=ET.SubElement(root,'mxCell',id=key,parent=parent,value=value,style=style,vertex='1')
    ET.SubElement(obj,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
def text(key,x,y,w,t,size=27,col=ink,style=0):
    node(key,x-w/2,y-17,w,34,f'text;html=0;align=center;verticalAlign=middle;spacing=0;whiteSpace=nowrap;strokeColor=none;fillColor=none;fontFamily=Helvetica;fontSize={size};fontColor={col};fontStyle={style};',t)
def edge(key,a,b,source='bottom',target='top',color=ink,dash=0,via=()):
    ports={'bottom':(.5,1),'top':(.5,0),'left':(0,.5),'right':(1,.5)}
    x,y=ports[source];u,v=ports[target]
    e=ET.SubElement(root,'mxCell',id=key,edge='1',source=a,target=b,parent='1',
      style=f'edgeStyle=none;html=0;rounded=0;endArrow=block;endFill=1;endSize=7;strokeWidth=2.3;strokeColor={color};dashed={dash};exitX={x};exitY={y};entryX={u};entryY={v};exitPerimeter=0;entryPerimeter=0;')
    g=ET.SubElement(e,'mxGeometry',relative='1',**{'as':'geometry'})
    if via:
        pts=ET.SubElement(g,'Array',**{'as':'points'})
        for x,y in via: ET.SubElement(pts,'mxPoint',x=str(x),y=str(y))
def board(k,x,y):
    node(k,x-72,y-40,144,80,'group;')
    for r in range(1,7):
        for c in range(1,7):
            X,Y=72+12*(c-r),7+6*(r+c-1)
            blocked=[r,c] in grid['walls']
            if blocked:
                node(f'{k}-{r}-{c}-side',X-12,Y-6,24,12,'rhombus;strokeColor=none;fillColor=#233E51;',parent=k)
            color=('#EA804B' if (r,c)==(5,3) else '#496979') if blocked else '#F3F6F5'
            node(f'{k}-{r}-{c}',X-12,Y-6-6*blocked,24,12,f'rhombus;strokeColor=#9CB4BB;strokeWidth=0.72;fillColor={color};',parent=k)
    node(k+'-ring',55,50,10,10,'ellipse;strokeWidth=2;strokeColor=#172D3C;fillColor=#ffffff;',parent=k)
for i,(x,title,move) in enumerate([(190,'A, B, C   /   Slots','+  four moves'),(590,'D   /   Text trace','+  four moves'),(990,'R   /   Cell feedback','+  one move')]):
    text('title'+str(i),x,20,374,title,30,ink,1)
    board('map'+str(i),x-94,86)
    text('actions'+str(i),x+74,87,181,move,27)
for i,x in enumerate([390,790]):
    node('rule'+str(i),x,0,1.5,435,'strokeColor=none;fillColor=#CAD5D9;')
for k,y,t in [('low',166,'Lower layers'),('upper',326,'Upper layers'),('ans',403,'Answer')]:
    text(k,101,y,188,t,27,ink)
# Keep h and the smaller, lowered t editable. Helvetica lacks U+209C.
node('mid',7,229,188,34,'group;')
for key,x,y,w,t,sz,it in [('word',14,0,114,'Midpoint',27,0),('h',134,0,16,'h',27,2),('t',150,7,9,'t',20,2)]:
    node('mid-'+key,x,y,w,34,f'text;html=0;align=center;verticalAlign=middle;spacing=0;strokeColor=none;fillColor=none;fontFamily=Helvetica;fontSize={sz};fontColor={ink};fontStyle={it};',t,parent='mid')
edge('lower-mid','low','mid');edge('mid-upper','mid','upper');edge('upper-answer','upper','ans')
text('aux',299,246,126,'B and C',26,grey)
text('targets',299,320,179,'Feature or cell',25,grey)
edge('read','mid','aux','right','left',grey,1)
edge('supervise','aux','targets',color=grey,dash=1)
text('q',590,164,340,'Candidate   (5,3)',27)
text('flag',590,240,310,'Wall?   Yes',27)
text('pos',590,316,306,'Position   (5,4)',27,teal)
text('next',590,402,350,'Next token sees full prefix',26,teal,0)
edge('q-w','q','flag');edge('w-p','flag','pos');edge('text-persist','pos','next',color=teal)
text('model',934,205,196,'Shared model',27)
text('argmax',934,286,211,'Argmax   (5,3)',27,rust)
text('gt',990,397,376,'Train with true prior cell',26,grey,0)
text('feed',1012,348,268,'Next call at test time',26,rust)
edge('prediction','model','argmax',color=rust)
edge('feedback','argmax','feed',color=rust,via=[(934,320),(1012,320)])
edge('loop','feed','model','right','right',rust,via=[(1166,348),(1166,205)])
for i,(x,b) in enumerate([(101,'low'),(590,'q'),(934,'model')]):
    node('join'+str(i),x-1,130,2,1,'strokeColor=none;fillColor=none;')
    edge('input'+str(i),'join'+str(i),b)
assert len({n.get('id') for n in root})==len(root)
ET.indent(doc)
file='figures/transition.drawio'
ET.ElementTree(doc).write(file,encoding='utf-8',xml_declaration=True)
assert ET.parse(file).find('.//root/mxCell[@id="1"]') is not None
