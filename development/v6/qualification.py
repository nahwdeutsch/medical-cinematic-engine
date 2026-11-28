"""V6 coronary plaque shoulder lookdev: local 160 x 110 um patch, not patient anatomy.
V6 radial_closed/erythrocyte geometry reused; new cap annulus and activated platelet meshes.
Only a bounded three-view diagnostic. No production video. Fibrin thickness is illustrative.
"""
import bpy, math, numpy as np, random, json, time, os
from mathutils import Vector
from math import pi
from pathlib import Path
from bpy_extras.image_utils import load_image
rng=np.random.default_rng(43)
# V6 geometry seed (radial_closed and erythrocyte; same mathematical profile).
def radial_closed(radius, half_height, rings=32, sectors=96, warp=None):
    pts=[(0.,0.,float(half_height(0.)))]
    for side in (1,-1):
        levels=range(1,rings+1) if side==1 else range(rings-1,0,-1)
        for k in levels:
            r=np.sin(np.pi*k/(2*rings))
            for j in range(sectors):
                theta=2*np.pi*j/sectors
                x,y=radius*r*np.cos(theta),radius*r*np.sin(theta)
                z=side*float(half_height(r))
                pts.append(warp(x,y,z,theta,r) if warp else (x,y,z))
    pts.append((0.,0.,-float(half_height(0.))))
    faces=[]
    for j in range(sectors):faces.append((0,1+j,1+(j+1)%sectors))
    for k in range(2*rings-2):
        a=1+k*sectors;b=a+sectors
        for j in range(sectors):
            j2=(j+1)%sectors
            faces.extend(((a+j,b+j,a+j2),(a+j2,b+j,b+j2)))
    end=len(pts)-1;a=end-sectors
    for j in range(sectors):faces.append((a+j,end,a+(j+1)%sectors))
    v=np.asarray(pts,float);f=np.asarray(faces,int)
    q=v[f]
    if np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6<0:f=f[:,::-1].copy()
    return v,f
def erythrocyte(radius=3.9,rings=20,sectors=48):
    return radial_closed(radius,lambda r:0.5*radius*np.sqrt(max(0.,1-r*r))*(0.207+2.003*r*r-1.123*r**4),rings,sectors)
def activated_platelet(seed):
    g=np.random.default_rng(seed);dirs=g.normal(size=(6,3));dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    v,f=radial_closed(1.05,lambda r:.72*np.sqrt(max(0,1-r*r)),16,48)
    u=v/np.linalg.norm(v,axis=1)[:,None]
    v+=u*((np.maximum(0,u@dirs.T)**24)@g.uniform(.45,.95,len(dirs)))[:,None]
    return v,f
def surface(x,y):
    return 10*np.exp(-((x+12)/45)**2-(y/32)**2)+1.2*np.sin(x/11)*np.cos(y/15)-y*y/3000
def boundary(a):
    r=1+.13*np.sin(5*a+.4)+.085*np.cos(9*a-.3)+.038*np.sin(17*a+.7)
    return 24*r*np.cos(a),13*r*np.sin(a)
def cap_mesh(n=128,rings=30,depth=18):
    a=np.arange(n)*2*pi/n;bx,by=boundary(a)
    fac=1/np.maximum(np.abs(np.cos(a))/80,np.abs(np.sin(a))/55)
    ox,oy=fac*np.cos(a),fac*np.sin(a);v=[];f=[]
    for layer in (0,-depth):
        for t in np.linspace(0,1,rings+1):
            x=(1-t)*bx+t*ox;y=(1-t)*by+t*oy
            v.extend(zip(x,y,surface(x,y)+layer+np.exp(-t*14)*(1.4*np.sin(13*a+.4)+.7*np.sin(27*a))))
    stride=(rings+1)*n
    for k in range(rings):
        for j in range(n):
            q=(j+1)%n;i=k*n+j;h=k*n+q
            f.extend(((i,i+n,h),(h,i+n,h+n)))
            f.extend(((i+stride,h+stride,i+n+stride),(h+stride,h+n+stride,i+n+stride)))
    for j in range(n):
        q=(j+1)%n;f.extend(((j,q,j+stride),(q,q+stride,j+stride)))
        i=rings*n+j;h=rings*n+q;f.extend(((i,i+stride,h),(h,i+stride,h+stride)))
    v=np.asarray(v);f=np.asarray(f);tri=v[f]
    if np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6<0:f=f[:,::-1].copy()
    return v,f
def core_mesh(n=128,rings=24):
    a=np.arange(n)*2*pi/n;bx,by=boundary(a);v=[(0,0,float(surface(0,0)-23))];f=[]
    for t in np.linspace(1/rings,1,rings):
        x=bx*t*1.14;y=by*t*1.14
        v.extend(zip(x,y,surface(x,y)-19-4*(1-t*t)+1.4*np.sin(x/2.5)*np.cos(y/2.7)*t))
    for j in range(n):f.append((0,1+j,1+(j+1)%n))
    for k in range(rings-1):
        for j in range(n):
            q=(j+1)%n;i=1+k*n+j;h=1+k*n+q
            f.extend(((i,i+n,h),(h,i+n,h+n)))
    return np.asarray(v),np.asarray(f)
def closed_check(mesh):
    v,f=mesh;q=v[f]
    e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    assert np.isfinite(v).all() and (np.unique(e,axis=0,return_counts=True)[1]==2).all()
    assert (np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)>1e-8).all()
    assert np.einsum('ij,ij->i',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6>0
for m in [cap_mesh(),erythrocyte(),activated_platelet(1)]:closed_check(m)
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=64;s.cycles.use_denoising=False
s.cycles.max_bounces=5;s.render.threads_mode='FIXED';s.render.threads=2
s.render.resolution_x=512;s.render.resolution_y=352;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG';s.world=bpy.data.worlds.new('Muted tissue environment');s.world.use_nodes=True
s.world.node_tree.nodes['Background'].inputs[0].default_value=(.24,.14,.12,1)
s.world.node_tree.nodes['Background'].inputs[1].default_value=.28
scale=.1 # consistent micrometre-to-scene mapping
def material(name,col,rough,sss,noise,bump,spread=.32):
    m=bpy.data.materials.new(name);m.use_nodes=True
    n=m.node_tree.nodes;l=m.node_tree.links;bs=n.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=0
    bs.inputs['Subsurface Weight'].default_value=sss;bs.inputs['Subsurface Radius'].default_value=(.45,.18,.10)
    if 'Subsurface Scale' in bs.inputs:bs.inputs['Subsurface Scale'].default_value=.12
    t=n.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=noise;t.inputs['Detail'].default_value=3
    coords=n.new('ShaderNodeTexCoord');l.new(coords.outputs['Object'],t.inputs['Vector'])
    ramp=n.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position=.16;ramp.color_ramp.elements[1].position=.84
    ramp.color_ramp.elements[0].color=(*(c*(1-spread) for c in col),1)
    ramp.color_ramp.elements[1].color=(*(min(1,c*(1+spread)) for c in col),1)
    l.new(t.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs[0],bs.inputs['Base Color'])
    b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=bump;b.inputs['Distance'].default_value=.026
    l.new(t.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],bs.inputs['Normal'])
    return m,bs,b
cap=material('Collagen-rich torn fibrous cap',(.32,.115,.085),.69,.07,16,.33)
core=material('Heterogeneous exposed necrotic core',(.38,.235,.085),.77,.03,21,.48)
endo=material('Intact luminal endothelium',(.29,.103,.08),.65,.07,30,.12)
blood=material('Erythrocyte',(.37,.022,.015),.39,.12,35,.07)
plate=material('Activated platelet',(.38,.29,.19),.53,.08,32,.15)
fib=material('Fibrin mesh - optically enlarged',(.46,.29,.17),.61,.03,20,.10)
clay=material('Neutral clay',(.42,.42,.42),.72,0,10,0)[0]
def meshdata(name,mesh,mat):
    v,f=mesh;m=bpy.data.meshes.new(name);m.from_pydata((v*scale).tolist(),[],f.tolist());m.update()
    m.materials.append(mat[0])
    for q in m.polygons:q.use_smooth=True
    return m
def obj(name,data,pos=(0,0,0),rot=(0,0,0),scl=(1,1,1)):
    o=bpy.data.objects.new(name,data);s.collection.objects.link(o);o.location=tuple(np.array(pos)*scale);o.rotation_euler=rot;o.scale=scl;return o
capdata=meshdata('cap',cap_mesh(),cap)
capdata.materials.append(endo[0])
# Only intact top faces carry the endothelial microtexture; rupture sidewalls remain fibrous.
for k,q in enumerate(capdata.polygons):
    if k<30*128*4 and k%4<2:q.material_index=1
obj('Ruptured cap with integrated aperture',capdata)
# Continuous anisotropic cell-boundary texture instead of overlapping discoid meshes.
n=endo[0].node_tree.nodes;l=endo[0].node_tree.links;bs=endo[1]
coord=n.new('ShaderNodeTexCoord');mul=n.new('ShaderNodeVectorMath');mul.operation='MULTIPLY';mul.inputs[1].default_value=(.48,1.25,1)
l.new(coord.outputs['Object'],mul.inputs[0]);vor=n.new('ShaderNodeTexVoronoi');vor.feature='DISTANCE_TO_EDGE';vor.inputs['Scale'].default_value=1.0;l.new(mul.outputs[0],vor.inputs['Vector'])
ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.0;ramp.color_ramp.elements[1].position=.10
ramp.color_ramp.elements[0].color=(.19,.06,.044,1);ramp.color_ramp.elements[1].color=(.30,.112,.085,1)
l.new(vor.outputs['Distance'],ramp.inputs[0]);l.new(ramp.outputs[0],bs.inputs['Base Color'])
seam=n.new('ShaderNodeBump');seam.inputs['Strength'].default_value=.15;seam.inputs['Distance'].default_value=.008;l.new(vor.outputs['Distance'],seam.inputs['Height']);l.new(endo[2].outputs[0],seam.inputs['Normal']);l.new(seam.outputs[0],bs.inputs['Normal'])
obj('Necrotic core',meshdata('core',core_mesh(),core))
# Platelet aggregate extends from exposed core to lumen; not a separate rock.
pd=[meshdata('Activated platelet '+str(i),activated_platelet(i+1),plate) for i in range(5)]
points=[]
for k in range(12):
    for i in range(-5,6):
        for j in range(-3,4):
            x=i*3.1+(k%2)*1.5+rng.uniform(-.45,.45)-3;y=j*3.1+rng.uniform(-.45,.45)
            if ((x+3)/17)**2+(y/9)**2+(k/12)**2>.91:continue
            z=float(surface(x,y)-22+k*3.0);points.append((x,y,z))
            obj('Activated platelet',pd[(i+j+k)%5],(x,y,z),tuple(rng.uniform(-pi,pi,3)))
points=np.asarray(points)
edges=set()
for i,p in enumerate(points):
    d=np.linalg.norm(points-p,axis=1)
    for j in np.argsort(d)[1:5]:
        if d[j]<5.5:edges.add(tuple(sorted((i,int(j)))))
# One curve object, many connected segments, visibly exaggerated caliber.
cur=bpy.data.curves.new('Fibrin network','CURVE');cur.dimensions='3D';cur.resolution_u=4;cur.bevel_depth=.012;cur.bevel_resolution=1
for i,j in sorted(edges):
    p,q=points[i],points[j];sp=cur.splines.new('POLY');sp.points.add(2)
    mid=(p+q)/2+np.array((.15,-.1,.4))
    for v,co in zip(sp.points,(p,mid,q)):v.co=(*tuple(co*scale),1)
cur.materials.append(fib[0]);obj('Connected fibrin strands',cur)
rd=meshdata('V6 erythrocyte',erythrocyte(),blood)
rbc=[]
for _ in range(1200):
    x,y=rng.uniform(-72,72),rng.uniform(-48,48)
    if (x/30)**2+(y/19)**2<1:continue
    z=float(surface(x,y)+rng.uniform(6,24));q=np.array((x,y,z))
    if any(np.linalg.norm(q-p)<9 for p in rbc):continue
    rbc.append(q);obj('Sparse lumen erythrocyte',rd,q,tuple(rng.uniform(-1.0,1.0,3)))
    if len(rbc)==62:break
# Camera held fixed throughout comparisons.
def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
cam=bpy.data.objects.new('Macro camera',bpy.data.cameras.new('Macro camera'));s.collection.objects.link(cam);cam.location=(1.2,-5.4,8.5);aim(cam,(0,0,.4));cam.data.lens=51;s.camera=cam
lights=[]
for name,loc,power,color,size in [('Key',(-5,-4,9),900,(1,.82,.72),7),('Fill',(6,-1,5),380,(.76,.86,1),8),('Rim',(1,6,6),750,(1,.64,.49),5)]:
    d=bpy.data.lights.new(name,'AREA');d.energy=power;d.color=color;d.shape='DISK';d.size=size
    o=bpy.data.objects.new(name,d);s.collection.objects.link(o);o.location=loc;aim(o,(0,0,0));lights.append(d)
out=Path('v6-output');out.mkdir(exist_ok=True);times={}
def render(name):
    s.render.filepath=str((out/(name+'.png')).resolve());t=time.monotonic();bpy.ops.render.render(write_still=True);times[name]=round(time.monotonic()-t,3)
# Final one-frame repair after real clay and two matched-camera material tests.
# Preserve tissue readability; no DOF blur hiding geometry.
lights[0].energy=950;lights[0].size=8;lights[1].energy=420;lights[2].energy=360;lights[2].color=(1,.80,.69)
render('comparison')
# Add a compact JPEG transport preview to the log, independent of the full PNG.
import base64
im=bpy.data.images.load(str((out/'comparison.png').resolve()),check_existing=False)
im.scale(256,176);s.render.image_settings.file_format='JPEG';s.render.image_settings.quality=40
im.save_render(str((out/'preview.jpg').resolve()),scene=s)
preview=base64.b64encode((out/'preview.jpg').read_bytes()).decode('ascii')
meta={'blender':bpy.app.version_string,'engine':s.render.engine,'device':s.cycles.device,'samples':s.cycles.samples,'native_each':[512,352],'seconds':times,'platelets':len(points),'fibrin_edges':len(edges),'rbc':len(rbc),'medical_validation':'not performed; sparse representative micro-patch, qualitative activated platelet morphology, enlarged fibrin','denoise':False,'preview_jpeg_base64':preview}
(out/'benchmark.json').write_text(json.dumps(meta,indent=2));print(json.dumps({k:v for k,v in meta.items() if k!='preview_jpeg_base64'}))
