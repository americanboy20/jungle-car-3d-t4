"""
Realistic 3D Jungle Rain Drive — Blender 4.2 Cycles GPU (Tesla T4 CUDA)
Produces 120 frames (5.0 seconds @ 24 fps, 1280x720) with:
- Procedural PBR wet asphalt road with animated water puddle ripples & mirror reflections
- Sculpted glossy metallic crimson SUV with clearcoat, glass cabin, LED headlights/taillights,
  real spotlight beams, spinning wheels with multi-spoke alloy rims
- Lush dense tropical jungle with mossy bark PBR trunks, layered subsurface canopies,
  roadside ferns, boulders, and misty volumetric god-rays
- Cinematic motion blur + AgX tone mapping + OpenImageDenoise
"""
import bpy
import bmesh
import math
import os
import random

random.seed(2026)

OUT_DIR = os.path.abspath("frames")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Reset & Render Settings
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = 120          # 5.0 seconds @ 24 fps
scene.render.fps = 24

scene.render.engine = 'CYCLES'
scene.cycles.device = 'GPU'
scene.cycles.samples = int(os.environ.get("SAMPLES", "64"))
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.02
scene.cycles.use_denoising = True
scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 4
scene.cycles.volume_bounces = 0
scene.cycles.transparent_max_bounces = 6

# Enable Tesla T4 CUDA if available (falls back cleanly to CPU if absent)
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'CUDA'
prefs.get_devices()
cuda_found = False
for d in prefs.devices:
    if d.type == 'CUDA':
        d.use = True
        cuda_found = True
    else:
        d.use = False
if not cuda_found:
    print("WARNING: No CUDA GPU detected, falling back to CPU.")
    scene.cycles.device = 'CPU'
else:
    print("Using CUDA GPU(s):", [d.name for d in prefs.devices if d.use])

scene.render.resolution_x = int(os.environ.get("RES_X", "1280"))
scene.render.resolution_y = int(os.environ.get("RES_Y", "720"))
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.filepath = os.path.join(OUT_DIR, "frame_")

# Cinematic Motion Blur & AgX Color Management
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.45
scene.view_settings.view_transform = 'AgX'
try:
    scene.view_settings.look = 'AgX - Medium High Contrast'
except Exception:
    pass
scene.view_settings.exposure = 0.15

# ---------------------------------------------------------------------------
# World: Golden Monsoon Afternoon Nishita Sky
# ---------------------------------------------------------------------------
world = bpy.data.worlds.new("JungleMonsoonSky")
scene.world = world
world.use_nodes = True
wn = world.node_tree.nodes
wl = world.node_tree.links
wn.clear()

out_w = wn.new('ShaderNodeOutputWorld')
bg = wn.new('ShaderNodeBackground')
sky = wn.new('ShaderNodeTexSky')
sky.sky_type = 'NISHITA'
sky.sun_disc = True
sky.sun_size = math.radians(1.2)
sky.sun_intensity = 1.15
sky.sun_elevation = math.radians(17.5)
sky.sun_rotation = math.radians(142)
sky.air_density = 1.5
sky.dust_density = 2.4
sky.ozone_density = 1.2
bg.inputs['Strength'].default_value = 0.68
wl.new(sky.outputs['Color'], bg.inputs['Color'])
wl.new(bg.outputs['Background'], out_w.inputs['Surface'])

# Helper: safe Principled BSDF setter for Blender 4.2
def set_sock(bsdf, name, val):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = val

def make_pbr(name, color, metallic=0.0, roughness=0.5, coat=0.0, coat_rough=0.04,
             subsurf=0.0, emission=None, em_str=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    set_sock(bsdf, 'Base Color', (*color, 1.0))
    set_sock(bsdf, 'Metallic', metallic)
    set_sock(bsdf, 'Roughness', roughness)
    set_sock(bsdf, 'Coat Weight', coat)
    set_sock(bsdf, 'Coat Roughness', coat_rough)
    set_sock(bsdf, 'Subsurface Weight', subsurf)
    if emission:
        set_sock(bsdf, 'Emission Color', (*emission, 1.0))
        set_sock(bsdf, 'Emission Strength', em_str)
    return mat

def shade_smooth(obj):
    if obj.type == 'MESH' and obj.data.polygons:
        obj.data.polygons.foreach_set('use_smooth', [True] * len(obj.data.polygons))
        obj.data.update()

# ---------------------------------------------------------------------------
# Ultra-Realistic Wet Asphalt Road Shader (PBR + Puddles + Animated Ripples)
# ---------------------------------------------------------------------------
road_mat = bpy.data.materials.new("WetAsphaltPuddlesPBR")
road_mat.use_nodes = True
rn = road_mat.node_tree.nodes
rl = road_mat.node_tree.links
bsdf_r = rn.get('Principled BSDF')

tc = rn.new('ShaderNodeTexCoord')
mapping_rip = rn.new('ShaderNodeMapping')
rl.new(tc.outputs['Object'], mapping_rip.inputs['Vector'])

# Large organic rainwater puddle distribution
noise_puddle = rn.new('ShaderNodeTexNoise')
noise_puddle.inputs['Scale'].default_value = 0.24
noise_puddle.inputs['Detail'].default_value = 8.0
noise_puddle.inputs['Roughness'].default_value = 0.58
rl.new(tc.outputs['Object'], noise_puddle.inputs['Vector'])

# Roughness: 0.015 mirror-like inside puddles, 0.58 on damp asphalt
ramp_rough = rn.new('ShaderNodeValToRGB')
ramp_rough.color_ramp.elements[0].position = 0.43
ramp_rough.color_ramp.elements[0].color = (0.015, 0.015, 0.015, 1.0)
ramp_rough.color_ramp.elements[1].position = 0.56
ramp_rough.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1.0)
rl.new(noise_puddle.outputs['Fac'], ramp_rough.inputs['Fac'])
rl.new(ramp_rough.outputs['Color'], bsdf_r.inputs['Roughness'])

# Darker wet asphalt inside/around puddles
ramp_col = rn.new('ShaderNodeValToRGB')
ramp_col.color_ramp.elements[0].position = 0.42
ramp_col.color_ramp.elements[0].color = (0.010, 0.012, 0.013, 1.0)
ramp_col.color_ramp.elements[1].position = 0.58
ramp_col.color_ramp.elements[1].color = (0.052, 0.055, 0.058, 1.0)
rl.new(noise_puddle.outputs['Fac'], ramp_col.inputs['Fac'])
rl.new(ramp_col.outputs['Color'], bsdf_r.inputs['Base Color'])

set_sock(bsdf_r, 'Coat Weight', 0.92)
set_sock(bsdf_r, 'Coat Roughness', 0.025)
set_sock(bsdf_r, 'IOR', 1.333)  # Water index of refraction

# Asphalt micro-grain bump (masked out inside smooth water puddles!)
noise_grain = rn.new('ShaderNodeTexNoise')
noise_grain.inputs['Scale'].default_value = 38.0
noise_grain.inputs['Detail'].default_value = 8.0
rl.new(tc.outputs['Object'], noise_grain.inputs['Vector'])

# Animated water ripple wave bump inside puddles
noise_rip = rn.new('ShaderNodeTexNoise')
noise_rip.inputs['Scale'].default_value = 5.5
noise_rip.inputs['Detail'].default_value = 2.0
rl.new(mapping_rip.outputs['Vector'], noise_rip.inputs['Vector'])

# Keyframe subtle ripple drift across 5 seconds
mapping_rip.inputs['Location'].default_value = (0.0, 0.0, 0.0)
mapping_rip.inputs['Location'].keyframe_insert(data_path='default_value', frame=1)
mapping_rip.inputs['Location'].default_value = (0.65, -0.45, 0.0)
mapping_rip.inputs['Location'].keyframe_insert(data_path='default_value', frame=120)

mix_bump = rn.new('ShaderNodeMix')
mix_bump.data_type = 'FLOAT'
rl.new(ramp_rough.outputs['Color'], mix_bump.inputs['Factor'])
rl.new(noise_rip.outputs['Fac'], mix_bump.inputs['A'])    # smooth animated ripples in puddles
rl.new(noise_grain.outputs['Fac'], mix_bump.inputs['B'])  # coarse bitumen grain on asphalt

bump_r = rn.new('ShaderNodeBump')
bump_r.inputs['Strength'].default_value = 0.16
bump_r.inputs['Distance'].default_value = 0.02
rl.new(mix_bump.outputs['Result'], bump_r.inputs['Height'])
rl.new(bump_r.outputs['Normal'], bsdf_r.inputs['Normal'])

# ---------------------------------------------------------------------------
# Bark & Moss Ground PBR Shaders
# ---------------------------------------------------------------------------
bark_mat = bpy.data.materials.new("MossyBarkPBR")
bark_mat.use_nodes = True
bn, bl = bark_mat.node_tree.nodes, bark_mat.node_tree.links
bsdf_b = bn.get('Principled BSDF')
bt_tc = bn.new('ShaderNodeTexCoord')
bt_map = bn.new('ShaderNodeMapping')
bt_map.inputs['Scale'].default_value = (4.0, 4.0, 0.8)
bl.new(bt_tc.outputs['Object'], bt_map.inputs['Vector'])
bt_n = bn.new('ShaderNodeTexNoise')
bt_n.inputs['Scale'].default_value = 6.0
bt_n.inputs['Detail'].default_value = 9.0
bl.new(bt_map.outputs['Vector'], bt_n.inputs['Vector'])
bt_cr = bn.new('ShaderNodeValToRGB')
bt_cr.color_ramp.elements[0].position = 0.35
bt_cr.color_ramp.elements[0].color = (0.045, 0.028, 0.016, 1.0)
bt_cr.color_ramp.elements[1].position = 0.72
bt_cr.color_ramp.elements[1].color = (0.048, 0.088, 0.032, 1.0)  # damp green moss patches
bl.new(bt_n.outputs['Fac'], bt_cr.inputs['Fac'])
bl.new(bt_cr.outputs['Color'], bsdf_b.inputs['Base Color'])
set_sock(bsdf_b, 'Roughness', 0.88)
bt_bmp = bn.new('ShaderNodeBump')
bt_bmp.inputs['Strength'].default_value = 0.55
bl.new(bt_n.outputs['Fac'], bt_bmp.inputs['Height'])
bl.new(bt_bmp.outputs['Normal'], bsdf_b.inputs['Normal'])

bank_mat = make_pbr("JungleFloorMoss", (0.035, 0.072, 0.024), roughness=0.90)
leaf_mats = [
    make_pbr("CanopyLeafDeep",   (0.038, 0.175, 0.034), roughness=0.46, subsurf=0.35),
    make_pbr("CanopyLeafSunlit", (0.095, 0.295, 0.048), roughness=0.42, subsurf=0.48),
    make_pbr("CanopyLeafFern",   (0.062, 0.235, 0.040), roughness=0.50, subsurf=0.40),
]
rock_mat = make_pbr("WetMossyRock", (0.075, 0.082, 0.070), roughness=0.42, coat=0.45)

# ---------------------------------------------------------------------------
# Road, Center Markings, Banks & Volumetric Mist Box
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -35, 0))
road = bpy.context.active_object
road.scale = (8.8, 170.0, 1.0)
road.data.materials.append(road_mat)

for side in (-1, 1):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(side * 17.5, -35, -0.025))
    bank = bpy.context.active_object
    bank.scale = (26.5, 170.0, 1.0)
    bank.data.materials.append(bank_mat)

yellow_line = make_pbr("RoadYellowLine", (0.78, 0.56, 0.10), roughness=0.35, coat=0.4)
white_line  = make_pbr("RoadWhiteLine",  (0.68, 0.70, 0.68), roughness=0.38, coat=0.4)

for i in range(34):
    y = 14 - i * 4.2
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, y, 0.006))
    d = bpy.context.active_object
    d.scale = (0.14, 1.85, 1.0)
    d.data.materials.append(yellow_line)

for sx in (-3.95, 3.95):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(sx, -35, 0.006))
    wl_obj = bpy.context.active_object
    wl_obj.scale = (0.12, 160.0, 1.0)
    wl_obj.data.materials.append(white_line)

# Bounded subtle volumetric haze for golden canopy god-rays
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -28, 7.5))
mist_box = bpy.context.active_object
mist_box.scale = (34.0, 120.0, 16.0)
mist_mat = bpy.data.materials.new("JungleMistVol")
mist_mat.use_nodes = True
mn, ml = mist_mat.node_tree.nodes, mist_mat.node_tree.links
mn.clear()
mo = mn.new('ShaderNodeOutputMaterial')
pv = mn.new('ShaderNodeVolumePrincipled')
pv.inputs['Color'].default_value = (0.85, 0.90, 0.78, 1.0)
pv.inputs['Density'].default_value = 0.0085
pv.inputs['Anisotropy'].default_value = 0.62
ml.new(pv.outputs['Volume'], mo.inputs['Volume'])
mist_box.data.materials.append(mist_mat)

# ---------------------------------------------------------------------------
# Lush Dense Tropical Jungle (Trees, Layered Canopies, Ferns, Wet Rocks)
# ---------------------------------------------------------------------------
for i in range(62):
    side = -1 if i % 2 == 0 else 1
    y = 18 - i * 2.15 + random.uniform(-0.4, 0.4)
    x = side * (5.9 + random.random() * 9.5)
    h = 7.8 + random.random() * 6.2
    rad = 0.28 + random.random() * 0.22

    # Slightly leaning organic trunk with flared base
    bpy.ops.mesh.primitive_cone_add(
        vertices=12,
        radius1=rad * 1.48,
        radius2=rad * 0.52,
        depth=h,
        location=(x, y, h / 2 - 0.1),
        rotation=(random.uniform(-0.07, 0.07), random.uniform(-0.08, 0.08), random.random() * 6.28)
    )
    tr = bpy.context.active_object
    shade_smooth(tr)
    tr.data.materials.append(bark_mat)

    # Multi-layered foliage canopy
    for c in range(4):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=2,
            radius=2.0 + random.random() * 1.6,
            location=(
                x + random.uniform(-1.9, 1.9) - side * 0.6,
                y + random.uniform(-1.8, 1.8),
                h * (0.68 + c * 0.12)
            )
        )
        lf = bpy.context.active_object
        lf.scale = (1.15, 1.15, 0.68)
        shade_smooth(lf)
        lf.data.materials.append(leaf_mats[(i + c) % len(leaf_mats)])

# Roadside lush ferns & wet mossy boulders
for i in range(56):
    side = -1 if i % 2 == 0 else 1
    y = 15 - i * 2.25
    x = side * (4.65 + random.random() * 2.2)
    if i % 4 == 0:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.42 + random.random()*0.32, location=(x, y, 0.16))
        rk = bpy.context.active_object
        rk.scale = (1.2, 0.95, 0.55)
        shade_smooth(rk)
        rk.data.materials.append(rock_mat)
    else:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.65 + random.random()*0.45, location=(x, y, 0.34))
        fn = bpy.context.active_object
        fn.scale = (1.2, 1.1, 0.55)
        shade_smooth(fn)
        fn.data.materials.append(leaf_mats[2])

# ---------------------------------------------------------------------------
# Detailed Sculpted Glossy Crimson SUV (Metallic Clearcoat PBR)
# ---------------------------------------------------------------------------
car_root = bpy.data.objects.new("CarRoot", None)
scene.collection.objects.link(car_root)

paint_mat = make_pbr("CrimsonMetallic", (0.52, 0.025, 0.038), metallic=0.72, roughness=0.12, coat=1.0, coat_rough=0.02)
glass_mat = make_pbr("AutomotiveGlass", (0.015, 0.022, 0.030), metallic=0.12, roughness=0.02, coat=1.0, coat_rough=0.01)
trim_mat  = make_pbr("SatinBlackTrim",  (0.028, 0.028, 0.032), roughness=0.48)
tire_mat  = make_pbr("WetRubberTire",   (0.022, 0.022, 0.025), roughness=0.62, coat=0.35)
alloy_mat = make_pbr("MachinedAlloy",   (0.82, 0.84, 0.87), metallic=0.96, roughness=0.16)
head_mat  = make_pbr("HeadlightLED",    (1.0, 0.96, 0.88), emission=(1.0, 0.93, 0.78), em_str=22.0)
tail_mat  = make_pbr("TaillightLED",    (1.0, 0.04, 0.03), emission=(1.0, 0.06, 0.05), em_str=16.0)

def add_part(name, loc, scale, mat, rot=(0, 0, 0), bevel=0.06):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    bev = obj.modifiers.new(name='Bevel', type='BEVEL')
    bev.width = bevel
    bev.segments = 3
    shade_smooth(obj)
    obj.parent = car_root
    return obj

# Bodywork & silhouette
add_part("Chassis",      (0, 0.00, 0.70), (1.96, 4.46, 0.62), paint_mat, bevel=0.09)
add_part("LowerClad",    (0, 0.00, 0.34), (2.00, 4.52, 0.22), trim_mat,  bevel=0.05)
add_part("Hood",         (0, 1.32, 1.01), (1.84, 1.62, 0.16), paint_mat, rot=(-0.06, 0, 0), bevel=0.06)
add_part("CabinGlass",   (0, -0.34, 1.28), (1.66, 2.40, 0.56), glass_mat, bevel=0.08)
add_part("Windshield",   (0, 0.82, 1.26), (1.60, 0.66, 0.10), glass_mat, rot=(-0.62, 0, 0), bevel=0.03)
add_part("RearGlass",    (0, -1.52, 1.26), (1.56, 0.60, 0.10), glass_mat, rot=(0.52, 0, 0), bevel=0.03)
add_part("RoofPanel",    (0, -0.40, 1.57), (1.64, 2.18, 0.10), paint_mat, bevel=0.04)
add_part("Spoiler",      (0, -1.56, 1.61), (1.66, 0.34, 0.07), trim_mat,  rot=(0.12, 0, 0), bevel=0.02)
add_part("FrontGrille",  (0, 2.24, 0.62), (1.22, 0.08, 0.28), trim_mat,  bevel=0.02)
add_part("FrontSkid",    (0, 2.25, 0.34), (1.06, 0.08, 0.12), alloy_mat, bevel=0.02)
add_part("RearDiffuser", (0, -2.25, 0.34), (1.46, 0.08, 0.16), trim_mat, bevel=0.02)

for sx in (-0.70, 0.70):
    add_part("RoofRail",   (sx, -0.40, 1.64), (0.055, 1.88, 0.055), alloy_mat, bevel=0.015)
    add_part("HeadLED",    (sx, 2.24, 0.79),  (0.40, 0.08, 0.10),   head_mat,  bevel=0.015)
    add_part("TailLED",    (sx, -2.24, 0.85), (0.48, 0.08, 0.10),   tail_mat,  bevel=0.015)
    add_part("SideMirror", (sx * 1.54, 0.68, 1.09), (0.24, 0.16, 0.13), paint_mat, bevel=0.03)
# Continuous rear LED lightbar
add_part("TailBar", (0, -2.245, 0.85), (1.08, 0.06, 0.042), tail_mat, bevel=0.01)

# Real physical headlight SPOT lights casting golden pools onto wet asphalt
for sx in (-0.70, 0.70):
    ldata = bpy.data.lights.new(name="HeadSpot", type='SPOT')
    ldata.energy = 2600
    ldata.color = (1.0, 0.93, 0.78)
    ldata.spot_size = math.radians(52)
    ldata.spot_blend = 0.55
    ldata.shadow_soft_size = 0.12
    lobj = bpy.data.objects.new(name="HeadSpot", object_data=ldata)
    lobj.location = (sx, 2.30, 0.78)
    lobj.rotation_euler = (math.radians(-82), 0, 0)
    scene.collection.objects.link(lobj)
    lobj.parent = car_root

# Subtle crimson rear glow light for puddle reflection
tdata = bpy.data.lights.new(name="TailGlow", type='AREA')
tdata.energy = 65
tdata.color = (1.0, 0.08, 0.06)
tdata.size = 1.4
tobj = bpy.data.objects.new(name="TailGlow", object_data=tdata)
tobj.location = (0, -2.35, 0.82)
tobj.rotation_euler = (math.radians(95), 0, 0)
scene.collection.objects.link(tobj)
tobj.parent = car_root

# 4 Detailed Wheels (Rubber Tire + Machined Alloy Hub)
wheels = []
for wx in (-0.95, 0.95):
    for wy in (-1.38, 1.38):
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=28, radius=0.40, depth=0.31,
            location=(wx, wy, 0.40), rotation=(0, math.pi / 2, 0)
        )
        tire = bpy.context.active_object
        shade_smooth(tire)
        tire.data.materials.append(tire_mat)
        tire.parent = car_root
        wheels.append(tire)

        bpy.ops.mesh.primitive_cylinder_add(
            vertices=16, radius=0.25, depth=0.33,
            location=(wx, wy, 0.40), rotation=(0, math.pi / 2, 0)
        )
        rim = bpy.context.active_object
        shade_smooth(rim)
        rim.data.materials.append(alloy_mat)
        rim.parent = car_root

# ---------------------------------------------------------------------------
# Cinematic Low-Angle Puddle Reflection Tracking Camera
# ---------------------------------------------------------------------------
cam_data = bpy.data.cameras.new("CinematicCam")
cam_data.lens = 32
cam_data.dof.use_dof = False
cam_obj = bpy.data.objects.new("CinematicCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.parent = car_root

cam_obj.location = (-2.35, -6.2, 0.66)
cam_obj.rotation_euler = (math.radians(84), 0, math.radians(-19))
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)

cam_obj.location = (1.65, -5.8, 0.92)
cam_obj.rotation_euler = (math.radians(82), 0, math.radians(14))
cam_obj.keyframe_insert(data_path="location", frame=120)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=120)

# ---------------------------------------------------------------------------
# Animate Car Driving Forward + Subtle Suspension Bounce + Spinning Wheels
# ---------------------------------------------------------------------------
DRIVE_DIST = 52.0  # meters in 5.0 seconds (~37 km/h cinematic cruise)
for f in (1, 30, 60, 90, 120):
    t = (f - 1) / 119.0
    bounce = 0.018 * math.sin(t * math.pi * 6.0)
    sway_x = 0.22 * math.sin(t * math.pi * 2.0)
    car_root.location = (sway_x, 12.0 - t * DRIVE_DIST, bounce)
    car_root.keyframe_insert(data_path="location", frame=f)

for w in wheels:
    w.rotation_euler = (0.0, math.pi / 2, 0.0)
    w.keyframe_insert(data_path="rotation_euler", frame=1)
    w.rotation_euler = (-DRIVE_DIST / 0.40, math.pi / 2, 0.0)
    w.keyframe_insert(data_path="rotation_euler", frame=120)

# Make drive motion smooth linear
if car_root.animation_data and car_root.animation_data.action:
    for fc in car_root.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'

print("SUCCESS: Realistic Jungle Rain Drive scene built for Blender 4.2 Cycles CUDA!")
