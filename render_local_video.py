"""
Fast, Photorealistic Blender Cycles CPU Renderer (5.0s MP4 Pipeline)
Tuned for crisp ray-traced PBR textures, real shadows, mirror-like road puddles,
animated water ripples, and glossy crimson SUV with LED headlight/taillight reflections.
"""
import bpy
import math
import os
import random

random.seed(2026)

OUT_DIR = os.path.abspath(os.environ.get("OUT_DIR", "local_frames"))
os.makedirs(OUT_DIR, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

FPS = int(os.environ.get("FPS", "20"))
DURATION = 5.0
TOTAL_FRAMES = int(FPS * DURATION)
SINGLE_FRAME = os.environ.get("SINGLE_FRAME")

scene.frame_start = 1
scene.frame_end = TOTAL_FRAMES
scene.render.fps = FPS

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.threads_mode = 'AUTO'
scene.cycles.samples = int(os.environ.get("SAMPLES", "16"))
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.035
scene.cycles.use_denoising = False
scene.cycles.sample_clamp_direct = 10.0
scene.cycles.sample_clamp_indirect = 4.0
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 2
scene.cycles.volume_bounces = 0
scene.cycles.transparent_max_bounces = 4

scene.render.resolution_x = int(os.environ.get("RES_X", "854"))
scene.render.resolution_y = int(os.environ.get("RES_Y", "480"))
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.filepath = os.path.join(OUT_DIR, "frame_")

# Tone mapping (AgX if Blender 4.0+, fallback Filmic)
for vt in ('AgX', 'Filmic'):
    try:
        scene.view_settings.view_transform = vt
        break
    except Exception:
        continue
scene.view_settings.exposure = 0.15

# Golden Monsoon Afternoon Nishita Sky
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
sky.sun_size = math.radians(1.3)
sky.sun_intensity = 1.25
sky.sun_elevation = math.radians(14.5)
sky.sun_rotation = math.radians(148)
sky.air_density = 1.6
sky.dust_density = 2.8
sky.ozone_density = 1.2
bg.inputs['Strength'].default_value = 0.34
wl.new(sky.outputs['Color'], bg.inputs['Color'])
wl.new(bg.outputs['Background'], out_w.inputs['Surface'])

def set_sock(bsdf, names, val):
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = val
            return

def make_pbr(name, color, metallic=0.0, roughness=0.5, coat=0.0, coat_rough=0.03,
             emission=None, em_str=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    set_sock(bsdf, 'Base Color', (*color, 1.0))
    set_sock(bsdf, 'Metallic', metallic)
    set_sock(bsdf, 'Roughness', roughness)
    set_sock(bsdf, ('Coat Weight', 'Clearcoat'), coat)
    set_sock(bsdf, ('Coat Roughness', 'Clearcoat Roughness'), coat_rough)
    if emission:
        set_sock(bsdf, ('Emission Color', 'Emission'), (*emission, 1.0))
        set_sock(bsdf, 'Emission Strength', em_str)
    return mat

def shade_smooth(obj):
    if obj.type == 'MESH' and obj.data.polygons:
        obj.data.polygons.foreach_set('use_smooth', [True] * len(obj.data.polygons))
        obj.data.update()

# ---------------------------------------------------------------------------
# Wet Asphalt Road PBR with Large Mirror-Like Rainwater Puddles + Ripples
# ---------------------------------------------------------------------------
road_mat = bpy.data.materials.new("WetAsphaltPuddles")
road_mat.use_nodes = True
rn = road_mat.node_tree.nodes
rl = road_mat.node_tree.links
bsdf_r = rn.get('Principled BSDF')

tc = rn.new('ShaderNodeTexCoord')
mapping_rip = rn.new('ShaderNodeMapping')
rl.new(tc.outputs['Object'], mapping_rip.inputs['Vector'])

noise_p = rn.new('ShaderNodeTexNoise')
noise_p.inputs['Scale'].default_value = 0.28
noise_p.inputs['Detail'].default_value = 8.0
noise_p.inputs['Roughness'].default_value = 0.58
rl.new(tc.outputs['Object'], noise_p.inputs['Vector'])

ramp_r = rn.new('ShaderNodeValToRGB')
ramp_r.color_ramp.elements[0].position = 0.42
ramp_r.color_ramp.elements[0].color = (0.015, 0.015, 0.015, 1.0) # mirror water puddle
ramp_r.color_ramp.elements[1].position = 0.55
ramp_r.color_ramp.elements[1].color = (0.62, 0.62, 0.62, 1.0)    # damp asphalt
rl.new(noise_p.outputs['Fac'], ramp_r.inputs['Fac'])
rl.new(ramp_r.outputs['Color'], bsdf_r.inputs['Roughness'])

ramp_c = rn.new('ShaderNodeValToRGB')
ramp_c.color_ramp.elements[0].position = 0.42
ramp_c.color_ramp.elements[0].color = (0.008, 0.010, 0.012, 1.0)
ramp_c.color_ramp.elements[1].position = 0.56
ramp_c.color_ramp.elements[1].color = (0.048, 0.052, 0.055, 1.0)
rl.new(noise_p.outputs['Fac'], ramp_c.inputs['Fac'])
rl.new(ramp_c.outputs['Color'], bsdf_r.inputs['Base Color'])

set_sock(bsdf_r, ('Coat Weight', 'Clearcoat'), 0.68)
set_sock(bsdf_r, ('Coat Roughness', 'Clearcoat Roughness'), 0.04)
set_sock(bsdf_r, 'IOR', 1.333)

# Animated water ripple bump
noise_rip = rn.new('ShaderNodeTexNoise')
noise_rip.inputs['Scale'].default_value = 6.2
noise_rip.inputs['Detail'].default_value = 2.5
rl.new(mapping_rip.outputs['Vector'], noise_rip.inputs['Vector'])

mapping_rip.inputs['Location'].default_value = (0.0, 0.0, 0.0)
mapping_rip.inputs['Location'].keyframe_insert(data_path='default_value', frame=1)
mapping_rip.inputs['Location'].default_value = (0.7, -0.5, 0.0)
mapping_rip.inputs['Location'].keyframe_insert(data_path='default_value', frame=TOTAL_FRAMES)

bump = rn.new('ShaderNodeBump')
bump.inputs['Strength'].default_value = 0.09
bump.inputs['Distance'].default_value = 0.015
rl.new(noise_rip.outputs['Fac'], bump.inputs['Height'])
rl.new(bump.outputs['Normal'], bsdf_r.inputs['Normal'])

# Road & Jungle Banks
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -35, 0))
road = bpy.context.active_object
road.scale = (8.8, 170.0, 1.0)
road.data.materials.append(road_mat)

bank_mat = make_pbr("JungleMoss", (0.036, 0.078, 0.024), roughness=0.90)
for side in (-1, 1):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(side * 17.5, -35, -0.025))
    bank = bpy.context.active_object
    bank.scale = (26.5, 170.0, 1.0)
    bank.data.materials.append(bank_mat)

yellow_line = make_pbr("YellowLine", (0.82, 0.58, 0.10), roughness=0.35, coat=0.4)
white_line  = make_pbr("WhiteLine",  (0.70, 0.72, 0.70), roughness=0.38, coat=0.4)
for i in range(34):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 14 - i * 4.2, 0.006))
    d = bpy.context.active_object
    d.scale = (0.14, 1.85, 1.0)
    d.data.materials.append(yellow_line)
for sx in (-3.95, 3.95):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(sx, -35, 0.006))
    wl_obj = bpy.context.active_object
    wl_obj.scale = (0.12, 160.0, 1.0)
    wl_obj.data.materials.append(white_line)

# ---------------------------------------------------------------------------
# Mossy Bark, Layered Foliage Canopies, Ferns & Wet Rocks
# ---------------------------------------------------------------------------
bark_mat = bpy.data.materials.new("MossyBark")
bark_mat.use_nodes = True
bn, bl = bark_mat.node_tree.nodes, bark_mat.node_tree.links
bsdf_b = bn.get('Principled BSDF')
bt_tc = bn.new('ShaderNodeTexCoord')
bt_n = bn.new('ShaderNodeTexNoise')
bt_n.inputs['Scale'].default_value = 7.0
bt_n.inputs['Detail'].default_value = 6.0
bl.new(bt_tc.outputs['Object'], bt_n.inputs['Vector'])
bt_cr = bn.new('ShaderNodeValToRGB')
bt_cr.color_ramp.elements[0].position = 0.35
bt_cr.color_ramp.elements[0].color = (0.048, 0.030, 0.017, 1.0)
bt_cr.color_ramp.elements[1].position = 0.72
bt_cr.color_ramp.elements[1].color = (0.052, 0.095, 0.034, 1.0)
bl.new(bt_n.outputs['Fac'], bt_cr.inputs['Fac'])
bl.new(bt_cr.outputs['Color'], bsdf_b.inputs['Base Color'])
set_sock(bsdf_b, 'Roughness', 0.88)
bt_bmp = bn.new('ShaderNodeBump')
bt_bmp.inputs['Strength'].default_value = 0.45
bl.new(bt_n.outputs['Fac'], bt_bmp.inputs['Height'])
bl.new(bt_bmp.outputs['Normal'], bsdf_b.inputs['Normal'])

leaf_mats = [
    make_pbr("LeafDeep",   (0.042, 0.19, 0.036), roughness=0.46),
    make_pbr("LeafSunlit", (0.105, 0.31, 0.052), roughness=0.42),
    make_pbr("LeafFern",   (0.068, 0.24, 0.042), roughness=0.50),
]
rock_mat = make_pbr("WetRock", (0.075, 0.082, 0.070), roughness=0.38, coat=0.5)

for i in range(56):
    side = -1 if i % 2 == 0 else 1
    y = 18 - i * 2.35 + random.uniform(-0.35, 0.35)
    x = side * (5.9 + random.random() * 9.0)
    h = 7.8 + random.random() * 5.8
    rad = 0.28 + random.random() * 0.20

    bpy.ops.mesh.primitive_cone_add(
        vertices=10, radius1=rad * 1.45, radius2=rad * 0.52, depth=h,
        location=(x, y, h / 2 - 0.1),
        rotation=(random.uniform(-0.06, 0.06), random.uniform(-0.07, 0.07), random.random() * 6.28)
    )
    tr = bpy.context.active_object
    shade_smooth(tr)
    tr.data.materials.append(bark_mat)

    for c in range(3):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=2,
            radius=2.15 + random.random() * 1.45,
            location=(
                x + random.uniform(-1.7, 1.7) - side * 0.5,
                y + random.uniform(-1.6, 1.6),
                h * (0.70 + c * 0.15)
            )
        )
        lf = bpy.context.active_object
        lf.scale = (1.15, 1.15, 0.68)
        shade_smooth(lf)
        lf.data.materials.append(leaf_mats[(i + c) % len(leaf_mats)])

for i in range(44):
    side = -1 if i % 2 == 0 else 1
    y = 15 - i * 2.6
    x = side * (4.65 + random.random() * 2.0)
    if i % 4 == 0:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.44 + random.random()*0.28, location=(x, y, 0.15))
        rk = bpy.context.active_object
        rk.scale = (1.2, 0.95, 0.55)
        shade_smooth(rk)
        rk.data.materials.append(rock_mat)
    else:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.68 + random.random()*0.40, location=(x, y, 0.34))
        fn = bpy.context.active_object
        fn.scale = (1.2, 1.1, 0.55)
        shade_smooth(fn)
        fn.data.materials.append(leaf_mats[2])

# ---------------------------------------------------------------------------
# Hero Car: Glossy Metallic Crimson SUV with Clearcoat & LED Lights
# ---------------------------------------------------------------------------
car_root = bpy.data.objects.new("CarRoot", None)
scene.collection.objects.link(car_root)

paint_mat = make_pbr("CrimsonMetallic", (0.55, 0.028, 0.042), metallic=0.72, roughness=0.12, coat=1.0, coat_rough=0.02)
glass_mat = make_pbr("AutoGlass",       (0.015, 0.022, 0.032), metallic=0.12, roughness=0.02, coat=1.0, coat_rough=0.01)
trim_mat  = make_pbr("BlackTrim",       (0.028, 0.028, 0.032), roughness=0.48)
tire_mat  = make_pbr("WetTire",         (0.022, 0.022, 0.026), roughness=0.62, coat=0.35)
alloy_mat = make_pbr("AlloyRim",        (0.84, 0.86, 0.89), metallic=0.96, roughness=0.16)
head_mat  = make_pbr("HeadLED",         (1.0, 0.96, 0.88), emission=(1.0, 0.92, 0.75), em_str=14.0)
tail_mat  = make_pbr("TailLED",         (0.85, 0.015, 0.015), emission=(1.0, 0.025, 0.015), em_str=5.5)

def add_part(name, loc, scale, mat, rot=(0, 0, 0), bevel=0.06):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    bev = obj.modifiers.new(name='Bevel', type='BEVEL')
    bev.width = bevel
    bev.segments = 2
    shade_smooth(obj)
    obj.parent = car_root
    return obj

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
add_part("TailBar", (0, -2.245, 0.85), (1.08, 0.06, 0.042), tail_mat, bevel=0.01)

# Real physical headlight SPOT lights
for sx in (-0.70, 0.70):
    ldata = bpy.data.lights.new(name="HeadSpot", type='SPOT')
    ldata.energy = 2800
    ldata.color = (1.0, 0.93, 0.78)
    ldata.spot_size = math.radians(54)
    ldata.spot_blend = 0.55
    ldata.shadow_soft_size = 0.12
    lobj = bpy.data.objects.new(name="HeadSpot", object_data=ldata)
    lobj.location = (sx, 2.30, 0.78)
    lobj.rotation_euler = (math.radians(-82), 0, 0)
    scene.collection.objects.link(lobj)
    lobj.parent = car_root

tdata = bpy.data.lights.new(name="TailGlow", type='AREA')
tdata.energy = 55
tdata.color = (1.0, 0.03, 0.02)
tdata.size = 1.4
tobj = bpy.data.objects.new(name="TailGlow", object_data=tdata)
tobj.location = (0, -2.35, 0.82)
tobj.rotation_euler = (math.radians(95), 0, 0)
scene.collection.objects.link(tobj)
tobj.parent = car_root

wheels = []
for wx in (-0.95, 0.95):
    for wy in (-1.38, 1.38):
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=24, radius=0.40, depth=0.31,
            location=(wx, wy, 0.40), rotation=(0, math.pi / 2, 0)
        )
        tire = bpy.context.active_object
        shade_smooth(tire)
        tire.data.materials.append(tire_mat)
        tire.parent = car_root
        wheels.append(tire)

        bpy.ops.mesh.primitive_cylinder_add(
            vertices=14, radius=0.25, depth=0.33,
            location=(wx, wy, 0.40), rotation=(0, math.pi / 2, 0)
        )
        rim = bpy.context.active_object
        shade_smooth(rim)
        rim.data.materials.append(alloy_mat)
        rim.parent = car_root

# Cinematic Low-Angle Puddle Reflection Camera (full car + jungle + mirror puddle)
cam_data = bpy.data.cameras.new("CinematicCam")
cam_data.lens = 26
cam_obj = bpy.data.objects.new("CinematicCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.parent = car_root

cam_obj.location = (-2.65, -8.5, 1.18)
cam_obj.rotation_euler = (math.radians(85), 0, math.radians(-16))
cam_obj.keyframe_insert(data_path="location", frame=1)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=1)

cam_obj.location = (2.15, -8.1, 1.35)
cam_obj.rotation_euler = (math.radians(84), 0, math.radians(14))
cam_obj.keyframe_insert(data_path="location", frame=TOTAL_FRAMES)
cam_obj.keyframe_insert(data_path="rotation_euler", frame=TOTAL_FRAMES)

# Car animation (5.0s = 50m drive forward with gentle sway & bounce)
DRIVE_DIST = 50.0
for step in range(5):
    f = 1 + int(step * (TOTAL_FRAMES - 1) / 4)
    t = (f - 1) / max(TOTAL_FRAMES - 1, 1)
    car_root.location = (0.20 * math.sin(t * math.pi * 2.0), 12.0 - t * DRIVE_DIST, 0.015 * math.sin(t * math.pi * 6.0))
    car_root.keyframe_insert(data_path="location", frame=f)

for w in wheels:
    w.rotation_euler = (0.0, math.pi / 2, 0.0)
    w.keyframe_insert(data_path="rotation_euler", frame=1)
    w.rotation_euler = (-DRIVE_DIST / 0.40, math.pi / 2, 0.0)
    w.keyframe_insert(data_path="rotation_euler", frame=TOTAL_FRAMES)

if car_root.animation_data and car_root.animation_data.action:
    for fc in car_root.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'

if SINGLE_FRAME:
    scene.frame_set(int(SINGLE_FRAME))
    scene.render.filepath = os.path.join(OUT_DIR, f"test_{SINGLE_FRAME}.png")
    bpy.ops.render.render(write_still=True)
    print("SINGLE_FRAME_DONE:", scene.render.filepath)
else:
    print(f"Starting full render: {TOTAL_FRAMES} frames @ {scene.render.resolution_x}x{scene.render.resolution_y}")
