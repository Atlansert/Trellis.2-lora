#!/usr/bin/env python3
"""Blender script for rendering TRELLIS.2 training condition images of a 3D model.

8 views (every 45 deg): 000_cam_000 ... 007_cam_315.

Two lighting modes (``--lighting``):
  plain   legacy mode (default): uniform white world, no extra lights. Reproduces the
          original training renders (Filmic, 512, `--transparent` -> RGBA only).
  studio  studio rig: neutral studio HDRI (world) + large area lights
          (key / fill / top / rim / low-fill). Lights are parented to a rig that follows
          the camera yaw, so all 8 yaw views get the same exposure and highlight layout.

Outputs per view:
  <idx>_cam_<yaw>.png        RGBA, transparent film (same filename contract as legacy)
  <idx>_cam_<yaw>_white.png  RGB on pure white (255,255,255), only when --white-bg:
                             composited from the SAME RGBA image with straight alpha:
                             out = rgb * alpha + 255 * (1 - alpha)   (no premultiply twice)
  transforms.json            same fields/convention as legacy (scale/offset/object_path/frames)
  render_meta.json           render settings / lighting / HDRI / materials / timings
                             (written when --write-meta or --lighting studio)

Unchanged contract (do not modify): GLB geometry, normalization to [-0.5,0.5]^3,
camera yaw angles 0..315, camera radius (default 2.2), default FOV (30 deg), horizontal
orbit in the XY plane (+Z up, camera local Y aligned to world Z), head-facing convention,
file naming and transforms.json camera parameters.  Only appearance / lighting is new.

Usage (internal, called by scripts/blender/render_parallel.py):
  blender -b -P render_view_8.py -- --object model.glb --output_dir OUT
      [--resolution 512] [--radius 2.2] [--fov 30] [--transparent] [--gpu N]
      [--lighting studio] [--hdri auto|none|PATH] [--hdri-rotation DEG]
      [--hdri-strength F] [--white-bg] [--write-meta]

Color management defaults stay Filmic + sRGB (same as legacy).  Other tone mapping /
exposure are opt-in flags (--view-transform/--look/--exposure/--gamma) and are always
recorded in render_meta.json so changes are never silent.
"""
import argparse, sys, os, math, json, time, struct, zlib
import bpy
from mathutils import Vector
import numpy as np

IMPORT_FUNCTIONS = {
    "obj": bpy.ops.import_scene.obj,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.import_mesh.stl,
    "ply": bpy.ops.import_mesh.ply,
}

# ---------------------------------------------------------------------------
# Studio lighting defaults (positions are fractions of camera radius, sizes are
# fractions of the normalized object's max extent = 1.0; camera-frame: +X toward
# camera, +Y screen-right, +Z up; the rig is rotated to yaw every view).
# ---------------------------------------------------------------------------
STUDIO_LIGHTS = {
    #  name      loc (x/r, y/r, z/r)        size (w, h)     energy key   role
    'key':     (( 1.10, -0.80,  0.78), (2.6, 2.0), 'key_energy',     'key: upper-left front, large soft key'),
    'fill':    (( 0.95,  1.05,  0.25), (2.6, 2.0), 'fill_energy',    'fill: right front, lower energy'),
    'top':     (( 0.35,  0.10,  1.15), (2.2, 2.2), 'top_energy',     'top: above, soft roof highlight'),
    'rim':     ((-0.95,  0.55,  0.75), (1.8, 1.8), 'rim_energy',     'rim: behind-right, edge separation'),
    'lowfill': (( 1.10, -0.30, -0.55), (2.2, 1.6), 'lowfill_energy', 'low-fill: low front, reveals bogies'),
}
STUDIO_LIGHT_ENERGY_DEFAULTS = {
    'key_energy': 280.0, 'fill_energy': 100.0, 'top_energy': 160.0,
    'rim_energy': 150.0, 'lowfill_energy': 60.0,
}


def init_scene():
    """Clear all objects, materials, textures, images from the scene."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat, do_unlink=True)
    for tex in list(bpy.data.textures):
        bpy.data.textures.remove(tex, do_unlink=True)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img, do_unlink=True)


def init_render(engine='CYCLES', resolution=512, gpu=None, transparent=False,
                samples=32, denoise=True, seed=0,
                view_transform='Filmic', look='None', exposure=0.0, gamma=1.0):
    """Configure Cycles renderer (legacy defaults kept: 32 samples, denoise, Filmic+sRGB)."""
    s = bpy.context.scene.render
    s.engine = engine
    s.resolution_x = resolution
    s.resolution_y = resolution
    s.resolution_percentage = 100
    s.image_settings.file_format = 'PNG'
    s.image_settings.color_mode = 'RGBA'
    s.film_transparent = transparent

    # Color management: Filmic + sRGB pinned (legacy).
    bpy.context.scene.display_settings.display_device = 'sRGB'
    bpy.context.scene.view_settings.view_transform = view_transform
    bpy.context.scene.view_settings.look = look
    bpy.context.scene.view_settings.exposure = exposure
    bpy.context.scene.view_settings.gamma = gamma

    cycles = bpy.context.scene.cycles
    cycles.device = 'GPU'
    cycles.samples = samples
    cycles.filter_type = 'BOX'
    cycles.filter_width = 1
    cycles.diffuse_bounces = 1
    cycles.glossy_bounces = 1
    cycles.transparent_max_bounces = 3
    cycles.transmission_bounces = 3
    cycles.use_denoising = bool(denoise)
    cycles.seed = seed

    # Select CUDA GPU (legacy default: i == 7)
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.get_devices()
    prefs.compute_device_type = 'CUDA'
    for i, device in enumerate(prefs.devices):
        device.use = (i == gpu) if gpu is not None else (i == 7)
        print(f'[Blender] CUDA device {i}: {device.name} -> {"ON" if device.use else "OFF"}')


def init_camera():
    """Create a camera that always looks at origin (unchanged legacy contract)."""
    cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.sensor_height = cam.data.sensor_width = 32
    cam_constraint = cam.constraints.new(type='TRACK_TO')
    cam_constraint.track_axis = 'TRACK_NEGATIVE_Z'
    cam_constraint.up_axis = 'UP_Y'
    cam_empty = bpy.data.objects.new("Empty", None)
    cam_empty.location = (0, 0, 0)
    bpy.context.scene.collection.objects.link(cam_empty)
    cam_constraint.target = cam_empty
    return cam


def load_object(path):
    """Load a 3D model file (GLB, OBJ, FBX, PLY, STL)."""
    ext = path.split(".")[-1].lower()
    if ext not in IMPORT_FUNCTIONS:
        raise ValueError(f"Unsupported format: {ext}")
    if ext == "obj" and hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=path)
    else:
        import_func = IMPORT_FUNCTIONS[ext]
        if ext in ("glb", "gltf"):
            import_func(filepath=path, merge_vertices=True, import_shading='NORMALS')
        else:
            import_func(filepath=path)
    print(f'[Blender] Loaded: {path}')


def scene_bbox():
    """Compute bounding box of all mesh objects in the scene."""
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    for obj in bpy.context.scene.objects.values():
        if isinstance(obj.data, bpy.types.Mesh):
            found = True
            for coord in obj.bound_box:
                coord = obj.matrix_world @ Vector(coord)
                bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
                bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no mesh objects in scene")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene():
    """Scale & centre: longest side -> 1.0, bbox centre -> origin (legacy contract)."""
    roots = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if not roots:
        raise RuntimeError("empty scene - GLB may be empty or corrupt")
    if len(roots) > 1:
        parent = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(parent)
        for obj in roots:
            obj.parent = parent
    else:
        parent = roots[0]
    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    parent.scale = parent.scale * scale
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    parent.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")
    return float(scale), offset


def get_transform_matrix(obj):
    """Extract 4x4 world transform matrix from a Blender object."""
    pos, rt, _ = obj.matrix_world.decompose()
    rt = rt.to_matrix()
    m = []
    for ii in range(3):
        m.append([rt[ii][jj] for jj in range(3)] + [pos[ii]])
    m.append([0, 0, 0, 1])
    return m


# ---------------------------------------------------------------------------
# Lighting: plain (legacy) / studio
# ---------------------------------------------------------------------------
def clear_lights():
    for obj in list(bpy.context.scene.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)


def init_plain_world():
    """Legacy: pure white uniform environment, no directional lights."""
    clear_lights()
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    bg = nodes.new(type="ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nodes.new(type="ShaderNodeOutputWorld")
    links.new(bg.outputs["Background"], out.inputs["Surface"])
    return {'mode': 'plain', 'world': 'uniform_white', 'world_strength': 1.0,
            'hdri_used': False, 'hdri_path': None, 'hdri_rotation_deg': 0.0,
            'hdri_strength': None, 'fallback': False}


def resolve_hdri(hdri_arg):
    """Resolve --hdri: 'auto' -> repo assets/hdri/studio.exr else Blender's bundled studio.exr."""
    if hdri_arg is None or str(hdri_arg).strip().lower() in ('none', 'off', ''):
        return None
    if str(hdri_arg).strip().lower() == 'auto':
        here = os.path.dirname(os.path.abspath(__file__))
        cands = [
            os.path.normpath(os.path.join(here, '..', '..', 'assets', 'hdri', 'studio.exr')),
            os.path.join(bpy.utils.resource_path('LOCAL'), 'datafiles', 'studiolights', 'world', 'studio.exr'),
        ]
        for c in cands:
            if os.path.isfile(c):
                return c
        return None
    return hdri_arg if os.path.isfile(hdri_arg) else None


def init_studio_world(hdri=None, hdri_rotation=0.0, hdri_strength=0.42, fallback_strength=0.35):
    """Studio environment: neutral HDRI (if available) or neutral uniform fallback."""
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    bg = nodes.new(type="ShaderNodeBackground")
    out = nodes.new(type="ShaderNodeOutputWorld")
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    resolved = resolve_hdri(hdri)
    if hdri is not None and str(hdri).strip().lower() not in ('none', 'off', '') and resolved is None:
        print(f'[Blender] WARN: HDRI not found/readable: {hdri!r} -> falling back to neutral world + area lights')
    if resolved is not None:
        try:
            img = bpy.data.images.load(resolved, check_existing=True)
            tex = nodes.new('ShaderNodeTexEnvironment')
            tex.image = img
            coord = nodes.new('ShaderNodeTexCoord')
            mapping = nodes.new('ShaderNodeMapping')
            mapping.inputs['Rotation'].default_value[2] = math.radians(float(hdri_rotation))
            links.new(coord.outputs['Generated'], mapping.inputs['Vector'])
            links.new(mapping.outputs['Vector'], tex.inputs['Vector'])
            links.new(tex.outputs['Color'], bg.inputs['Color'])
            bg.inputs['Strength'].default_value = float(hdri_strength)
            return {'mode': 'studio', 'world': 'hdri', 'world_strength': float(hdri_strength),
                    'hdri_used': True, 'hdri_path': os.path.abspath(resolved),
                    'hdri_rotation_deg': float(hdri_rotation), 'hdri_strength': float(hdri_strength),
                    'hdri_image_size': list(img.size), 'fallback': False}
        except Exception as e:  # pragma: no cover - defensive
            print(f'[Blender] WARN: HDRI load failed: {resolved}: {e!r} -> fallback')
    # fallback: neutral uniform world + area lights (reproducible without HDRI)
    bg.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs['Strength'].default_value = float(fallback_strength)
    return {'mode': 'studio', 'world': 'uniform_fallback', 'world_strength': float(fallback_strength),
            'hdri_used': False, 'hdri_path': None, 'hdri_rotation_deg': float(hdri_rotation),
            'hdri_strength': None, 'fallback': True}


def init_studio_lights(radius, extents, size_scale=1.0, energies=None):
    """Large area lights (key/fill/top/rim/low-fill) parented to a rig following camera yaw."""
    clear_lights()
    target = bpy.data.objects.new('LightTarget', None)
    bpy.context.scene.collection.objects.link(target)
    target.location = (0.0, 0.0, 0.0)
    rig = bpy.data.objects.new('LightRig', None)
    bpy.context.scene.collection.objects.link(rig)
    rig.location = (0.0, 0.0, 0.0)

    E = dict(STUDIO_LIGHT_ENERGY_DEFAULTS)
    if energies:
        E.update({k: float(v) for k, v in energies.items() if v is not None})
    S = float(max(extents)) if extents else 1.0
    lights = []
    for name, (loc_f, size, ekey, role) in STUDIO_LIGHTS.items():
        data = bpy.data.lights.new(name, type='AREA')
        data.shape = 'RECTANGLE'
        data.size = float(size[0]) * S * float(size_scale)
        data.size_y = float(size[1]) * S * float(size_scale)
        data.energy = float(E[ekey])
        data.color = (1.0, 1.0, 1.0)
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = rig
        obj.location = Vector((loc_f[0] * radius, loc_f[1] * radius, loc_f[2] * radius))
        con = obj.constraints.new(type='TRACK_TO')
        con.track_axis = 'TRACK_NEGATIVE_Z'
        con.up_axis = 'UP_Y'
        con.target = target
        lights.append({'name': name, 'role': role, 'type': 'AREA', 'shape': data.shape,
                       'energy_w': data.energy, 'size': data.size, 'size_y': data.size_y,
                       'loc_local': [obj.location.x, obj.location.y, obj.location.z]})
    return rig, lights


# ---------------------------------------------------------------------------
# Minimal 8-bit PNG RGBA read / RGB write (Blender's Python has numpy+zlib, no PIL)
# ---------------------------------------------------------------------------
def _png_chunk(tag, data):
    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)


def _read_png_rgba(path):
    """Read an 8-bit RGB/RGBA non-interlaced PNG (filters 0-4) -> uint8 (H, W, 4)."""
    data = open(path, 'rb').read()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'not a PNG: {path}')
    pos = 8
    idat = []
    w = h = bitdepth = colortype = interlace = None
    while pos + 8 <= len(data):
        ln = struct.unpack('>I', data[pos:pos + 4])[0]
        typ = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b'IHDR':
            w, h, bitdepth, colortype, _comp, _filt, interlace = struct.unpack('>IIBBBBB', chunk)
        elif typ == b'IDAT':
            idat.append(chunk)
        elif typ == b'IEND':
            break
    if bitdepth != 8 or interlace != 0 or colortype not in (2, 6):
        raise ValueError(f'unsupported PNG (bitdepth={bitdepth}, colortype={colortype}, interlace={interlace})')
    ch = 4 if colortype == 6 else 3
    raw = zlib.decompress(b''.join(idat))
    stride = w * ch
    out = np.zeros((h, w, ch), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    off = 0
    for y in range(h):
        ft = raw[off]
        off += 1
        cur = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=off).copy()
        off += stride
        if ft == 0:
            rec = cur
        elif ft == 1:
            rec = (np.cumsum(cur.reshape(w, ch).astype(np.int32), axis=0) & 0xff).astype(np.uint8).reshape(-1)
        elif ft == 2:
            rec = (cur.astype(np.int32) + prev.astype(np.int32)).astype(np.uint8)
        elif ft == 3:
            rec = cur.astype(np.int32)
            p = prev.astype(np.int32)
            for x in range(stride):
                a = int(rec[x - ch]) if x >= ch else 0
                rec[x] = (int(rec[x]) + ((a + int(p[x])) >> 1)) & 0xff
            rec = rec.astype(np.uint8)
        elif ft == 4:
            rec = cur.astype(np.int32)
            p = prev.astype(np.int32)
            for x in range(stride):
                a = int(rec[x - ch]) if x >= ch else 0
                b = int(p[x])
                c = int(p[x - ch]) if x >= ch else 0
                pa = abs(b - c); pb = abs(a - c); pc = abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                rec[x] = (int(rec[x]) + pr) & 0xff
            rec = rec.astype(np.uint8)
        else:
            raise ValueError(f'unsupported PNG filter {ft}')
        out[y] = rec.reshape(w, ch)
        prev = rec
    if ch == 3:
        out = np.concatenate([out, np.full((h, w, 1), 255, dtype=np.uint8)], axis=2)
    return out


def _write_png_rgb(path, rgb):
    """Write uint8 (H, W, 3) as an 8-bit RGB PNG (filter 0)."""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()
    png = (b'\x89PNG\r\n\x1a\n'
           + _png_chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
           + _png_chunk(b'IDAT', zlib.compress(raw, 6))
           + _png_chunk(b'IEND', b''))
    with open(path, 'wb') as f:
        f.write(png)


def compose_white(rgba_path, white_path):
    """Composite straight-alpha RGBA over pure white: out = rgb*a + 255*(1-a)."""
    arr = _read_png_rgba(rgba_path)
    rgb = arr[..., :3].astype(np.float32)
    a = arr[..., 3:4].astype(np.float32) / 255.0
    out = np.clip(np.rint(rgb * a + 255.0 * (1.0 - a)), 0, 255).astype(np.uint8)
    _write_png_rgb(white_path, out)
    bg = (arr[..., 3] == 0)
    stats = {
        'alpha_min': int(arr[..., 3].min()), 'alpha_max': int(arr[..., 3].max()),
        'alpha_zero_pixels': int(bg.sum()),
        'semi_alpha_pixels': int(((arr[..., 3] > 0) & (arr[..., 3] < 255)).sum()),
        'white_bg_nonwhite_pixels': int((out[bg] != 255).any(axis=1).sum()) if bg.any() else 0,
    }
    return stats


# ---------------------------------------------------------------------------
# Materials info (for render_meta.json)
# ---------------------------------------------------------------------------
def collect_material_info():
    used = []
    for o in bpy.context.scene.objects:
        if isinstance(o.data, bpy.types.Mesh):
            for m in o.data.materials:
                if m is not None and m.name not in used:
                    used.append(m.name)
    out = []
    for name in used:
        m = bpy.data.materials.get(name)
        if m is None:
            continue
        rec = {'name': name, 'use_nodes': bool(m.use_nodes)}
        if m.use_nodes and m.node_tree:
            rec['node_types'] = sorted({n.type for n in m.node_tree.nodes})
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    pr = {}
                    for key, sock in (('Base Color', 'Base Color'), ('Metallic', 'Metallic'),
                                      ('Roughness', 'Roughness'), ('Normal', 'Normal'),
                                      ('Alpha', 'Alpha')):
                        s = n.inputs.get(sock)
                        if s is None:
                            continue
                        if s.is_linked:
                            pr[key] = 'linked<-' + s.links[0].from_node.type
                        else:
                            v = s.default_value
                            pr[key] = [round(float(x), 4) for x in v] if hasattr(v, '__len__') else round(float(v), 4)
                    rec['principled'] = pr
                elif n.type == 'TEX_IMAGE' and n.image is not None:
                    rec.setdefault('textures', []).append({
                        'node': n.name, 'image': n.image.name, 'size': list(n.image.size),
                        'colorspace': n.image.colorspace_settings.name,
                        'packed': bool(n.image.packed_file),
                    })
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    argv = sys.argv[sys.argv.index("--") + 1:]
    parser = argparse.ArgumentParser()
    parser.add_argument('--object', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--resolution', type=int, default=512,
                        help='output square resolution (default 512; 1024 for shape-flow native)')
    parser.add_argument('--radius', type=float, default=2.2)
    parser.add_argument('--fov', type=float, default=30.0)
    parser.add_argument('--transparent', action='store_true',
                        help='transparent background (alpha channel) - legacy behaviour')
    parser.add_argument('--gpu', type=int, default=None,
                        help='CUDA device index inside visible devices; default legacy i==7')
    parser.add_argument('--lighting', choices=['plain', 'studio'], default='plain',
                        help='plain=legacy uniform white world; studio=HDRI+area-light studio rig')
    parser.add_argument('--hdri', type=str, default='auto',
                        help="studio HDRI path; 'auto' = assets/hdri/studio.exr then Blender bundled studio.exr; 'none' disables")
    parser.add_argument('--hdri-rotation', type=float, default=0.0, help='HDRI rotation around Z, degrees')
    parser.add_argument('--hdri-strength', type=float, default=0.42, help='HDRI background strength (studio)')
    parser.add_argument('--world-fallback-strength', type=float, default=0.35,
                        help='neutral uniform world strength when studio HDRI is unavailable')
    parser.add_argument('--key-energy', type=float, default=None)
    parser.add_argument('--fill-energy', type=float, default=None)
    parser.add_argument('--top-energy', type=float, default=None)
    parser.add_argument('--rim-energy', type=float, default=None)
    parser.add_argument('--lowfill-energy', type=float, default=None)
    parser.add_argument('--light-size-scale', type=float, default=1.0)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-denoise', action='store_true')
    parser.add_argument('--view-transform', type=str, default='Filmic',
                        help='color management view transform (default Filmic, legacy)')
    parser.add_argument('--look', type=str, default='None')
    parser.add_argument('--exposure', type=float, default=0.0)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--white-bg', action='store_true',
                        help='also write RGB pure-white-background PNG per view (composited from RGBA)')
    parser.add_argument('--write-meta', action='store_true',
                        help='write render_meta.json (always written in studio mode)')
    args = parser.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)

    # --- scene setup (unchanged geometry/normalization contract) ---
    init_scene()
    load_object(args.object)
    scale, offset = normalize_scene()
    bbox_min, bbox_max = scene_bbox()
    extents = [float(bbox_max[i] - bbox_min[i]) for i in range(3)]
    print(f'[Blender] Normalized: scale={scale:.4f} extents={["%.3f" % e for e in extents]}')

    cam = init_camera()
    studio = (args.lighting == 'studio')
    if studio:
        lighting_info = init_studio_world(hdri=args.hdri, hdri_rotation=args.hdri_rotation,
                                          hdri_strength=args.hdri_strength,
                                          fallback_strength=args.world_fallback_strength)
        energies = {'key_energy': args.key_energy, 'fill_energy': args.fill_energy,
                    'top_energy': args.top_energy, 'rim_energy': args.rim_energy,
                    'lowfill_energy': args.lowfill_energy}
        rig, light_info = init_studio_lights(args.radius, extents,
                                             size_scale=args.light_size_scale, energies=energies)
        lighting_info['lights'] = light_info
    else:
        lighting_info = init_plain_world()
        rig = None

    transparent = bool(args.transparent or args.white_bg)
    init_render(resolution=args.resolution, gpu=args.gpu, transparent=transparent,
                samples=args.samples, denoise=not args.no_denoise, seed=args.seed,
                view_transform=args.view_transform, look=args.look,
                exposure=args.exposure, gamma=args.gamma)
    if args.white_bg and not args.transparent:
        print('[Blender] NOTE: --white-bg requires alpha; rendering RGBA (film_transparent=True) and compositing white')

    # 8 views every 45° (0°, 45°, ..., 315°) - unchanged contract
    yaws_deg = list(range(0, 360, 45))
    labels = [f'cam_{yaw:03d}' for yaw in yaws_deg]

    to_export = {
        "scale": scale,
        "offset": [offset.x, offset.y, offset.z],
        "object_path": args.object,
        "frames": []
    }
    per_view_sec = []
    verify_white = []
    files = []
    for i, (yaw_deg, label) in enumerate(zip(yaws_deg, labels)):
        yaw = math.radians(yaw_deg)
        pitch = 0.0
        cam_dir = np.array([math.cos(yaw) * math.cos(pitch),
                            math.sin(yaw) * math.cos(pitch),
                            math.sin(pitch)])
        cam.location = (args.radius * cam_dir[0], args.radius * cam_dir[1], args.radius * cam_dir[2])
        cam.data.lens = 16 / math.tan(math.radians(args.fov) / 2)
        if rig is not None:
            rig.rotation_euler[2] = yaw   # lights follow camera yaw -> consistent lighting per view

        filepath = os.path.join(args.output_dir, f'{i:03d}_{label}.png')
        bpy.context.scene.render.filepath = filepath
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        per_view_sec.append(round(time.time() - t0, 2))
        files.append(os.path.basename(filepath))

        if args.white_bg:
            wpath = filepath[:-4] + '_white.png'
            st = compose_white(filepath, wpath)
            st['view'] = os.path.basename(wpath)
            verify_white.append(st)
            files.append(os.path.basename(wpath))

        bpy.context.view_layer.update()
        to_export["frames"].append({
            "file_path": os.path.basename(filepath),
            "yaw_label": label,
            "yaw_deg": yaw_deg,
            "camera_angle_x": math.radians(args.fov),
            "transform_matrix": get_transform_matrix(cam)
        })
        print(f'[Blender] Rendered ({i+1}/{len(yaws_deg)}): {os.path.basename(filepath)}'
              + (' (+white)' if args.white_bg else ''))

    with open(os.path.join(args.output_dir, 'transforms.json'), 'w') as f:
        json.dump(to_export, f, indent=2)

    if args.write_meta or studio:
        meta = {
            'schema': 'trellis.render_meta.v1',
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'script': 'scripts/blender/render_view_8.py',
            'blender_version': bpy.app.version_string,
            'object': args.object,
            'output_dir': os.path.abspath(args.output_dir),
            'resolution': args.resolution,
            'n_views': len(yaws_deg),
            'yaws_deg': yaws_deg,
            'render_engine': 'CYCLES',
            'device': 'GPU',
            'samples': args.samples,
            'denoise': not args.no_denoise,
            'seed': args.seed,
            'bounces': {'diffuse': 1, 'glossy': 1, 'transparent': 3, 'transmission': 3},
            'filter': {'type': 'BOX', 'width': 1},
            'color_management': {'display_device': 'sRGB', 'view_transform': args.view_transform,
                                 'look': args.look, 'exposure': args.exposure, 'gamma': args.gamma},
            'lighting': lighting_info,
            'camera': {'radius': args.radius, 'fov_deg': args.fov, 'sensor_width': 32,
                       'lens_mm': round(16 / math.tan(math.radians(args.fov) / 2), 3),
                       'orbit': 'XY plane, pitch=0, +Z up, cam local Y aligned world Z; yaw 0..315 step 45'},
            'normalization': {'scale': scale, 'offset': [offset.x, offset.y, offset.z],
                              'bbox_min': [bbox_min[i] for i in range(3)],
                              'bbox_max': [bbox_max[i] for i in range(3)],
                              'extents': extents},
            'materials': collect_material_info(),
            'outputs': {'rgba_pattern': '{idx}_cam_{yaw}.png',
                        'white_pattern': '{idx}_cam_{yaw}_white.png' if args.white_bg else None,
                        'transforms': 'transforms.json',
                        'white_composite': 'straight-alpha over white: out = rgb*alpha + 255*(1-alpha)' if args.white_bg else None},
            'files': files,
            'verify_white': verify_white,
            'timings': {'per_view_sec': per_view_sec, 'render_total_sec': round(sum(per_view_sec), 2),
                        'total_sec': round(time.time() - t_start, 2)},
        }
        with open(os.path.join(args.output_dir, 'render_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f'[Blender] Done. views={len(yaws_deg)} lighting={args.lighting} resolution={args.resolution} '
          f'white_bg={args.white_bg} total_sec={time.time() - t_start:.1f}')


if __name__ == '__main__':
    main()
