import bpy, math, os, time, json
from mathutils import Vector
from math import sin, cos, pi
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.device='CPU'
scene.cycles.samples=32
scene.cycles.use_denoising=False  # Distribution build lacks OpenImageDenoiser
scene.render.resolution_x=384
scene.render.resolution_y=384
scene.render.resolution_percentage=100
scene.render.threads_mode='FIXED'
scene.render.threads=2
scene.world.color=(0.13,0.13,0.13)
def material(name,color,roughness,sss):
    m=bpy.data.materials.new(name); m.use_nodes=True
    p=m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value=(*color,1)
    p.inputs['Roughness'].default_value=roughness
    p.inputs['Subsurface Weight'].default_value=sss
    return m
blood=material('Erythrocyte - diagnostic',(.48,.025,.018),.42,.09)
wall=material('Tissue - diagnostic',(.33,.09,.07),.65,.12)
def rbc(name,loc,rot):
    # Closed axisymmetric biconcave disc, qualitative dimensions in arbitrary scene units.
    vertices=[(0,0,.12)]; faces=[]; rings=24; seg=64
    for side in (1,-1):
        for j in range(1,rings+1):
            t=j/rings
            r=t
            z=side*(.12+.32*t*t-.22*t**4)*math.sqrt(max(0,1-t*t))
            # Share the rim between upper and lower surfaces.
            if side==-1 and j==rings: continue
            vertices.extend((r*cos(2*pi*k/seg),r*sin(2*pi*k/seg),z) for k in range(seg))
    bottom=len(vertices); vertices.append((0,0,-.12))
    def ring(side,j): return 1+(j-1)*seg if side==1 or j==rings else 1+(rings+j-1)*seg
    for side in (1,-1):
        center=0 if side==1 else bottom
        a=ring(side,1)
        for k in range(seg):
            f=(center,a+k,a+(k+1)%seg)
            faces.append(f if side==1 else f[::-1])
        for j in range(1,rings):
            a,b=ring(side,j),ring(side,j+1)
            for k in range(seg):
                n=(k+1)%seg
                f=(a+k,b+k,b+n,a+n)
                faces.append(f if side==1 else f[::-1])
    mesh=bpy.data.meshes.new(name); mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);scene.collection.objects.link(obj)
    obj.location=loc;obj.rotation_euler=rot;obj.data.materials.append(blood)
    for p in mesh.polygons:p.use_smooth=True
    return obj
rbc('Disc A',(-.8,0,0),(.25,.55,.2))
rbc('Disc B',(1.0,.6,-.3),(.65,-.3,.1))
rbc('Disc C',(-.4,1.8,-.4),(.8,.3,1))
bpy.ops.mesh.primitive_plane_add(size=200, location=(0,0,-1.3))
bpy.context.object.data.materials.append(wall)
def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
for name,loc,energy,size,color in [('Key',(-3,-4,5),440,4,(1,.8,.68)),('Fill',(4,1,3),220,3,(.72,.84,1)),('Rim',(0,4,4),380,2,(1,.55,.35))]:
    bpy.ops.object.light_add(type='AREA',location=loc);l=bpy.context.object;l.name=name;l.data.energy=energy;l.data.shape='DISK';l.data.size=size;l.data.color=color;aim(l,(0,0,0))
bpy.ops.object.camera_add(location=(3,-6,4))
cam=bpy.context.object;aim(cam,(0,.6,0));cam.data.lens=48;scene.camera=cam
os.makedirs('qualification-output',exist_ok=True)
scene.render.image_settings.file_format='PNG'
scene.render.filepath=os.path.abspath('qualification-output/cycles-smoke.png')
start=time.monotonic();bpy.ops.render.render(write_still=True)
result={'blender':bpy.app.version_string,'engine':scene.render.engine,'device':scene.cycles.device,'seconds':round(time.monotonic()-start,3),'resolution':[384,384],'samples':32,'medical_validation':'not performed; engine compatibility only'}
with open('qualification-output/benchmark.json','w') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
