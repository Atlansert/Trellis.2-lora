import bpy, sys, json, math
from pathlib import Path
from mathutils import Vector, Matrix
args=json.loads(Path(sys.argv[sys.argv.index('--')+1]).read_text()); out=Path(args['directory'])
for kind in ['reference','generated']:
 bpy.ops.wm.read_factory_settings(use_empty=True)
 bpy.ops.import_scene.gltf(filepath=args[kind])
 scene=bpy.context.scene; scene.render.engine='BLENDER_WORKBENCH';scene.display.shading.light='STUDIO';scene.display.shading.color_type='TEXTURE';scene.display.shading.show_shadows=True
 scene.render.resolution_x=800;scene.render.resolution_y=500;scene.render.resolution_percentage=100
 scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGBA';scene.render.film_transparent=True
 camdata=bpy.data.cameras.new('camera'); cam=bpy.data.objects.new('camera',camdata);scene.collection.objects.link(cam);scene.camera=cam;camdata.type='ORTHO';camdata.ortho_scale=args['ortho_scale']
 cx,cy,cz=args['center'];center=Vector((cx,-cz,cy));distance=args['ortho_scale']*2
 views={'side':([0,-1,0],[0,0,1]),'top':([0,0,1],[0,1,0]),'oblique':([0.8,-1,0.45],[0,0,1])}
 if args.get('long_axis')==2:
  views={'side':([1,0,0],[0,0,1]),'top':([0,0,1],[1,0,0]),'oblique':([1,0.8,0.45],[0,0,1])}
 for name,(direction,up) in views.items():
  direction=Vector(direction).normalized();up=Vector(up).normalized();cam.location=center+direction*distance
  z=direction; x=up.cross(z).normalized();y=z.cross(x).normalized();cam.rotation_euler=Matrix((x,y,z)).transposed().to_4x4().to_euler()
  scene.render.filepath=str(out/f'{kind}_{name}.png');bpy.ops.render.render(write_still=True)
print('RENDER_COMPLETE')
