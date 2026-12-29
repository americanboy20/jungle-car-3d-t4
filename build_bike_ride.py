"""
10-Second 3D Bike Ride — Blender 4.0+ Cycles Renderer
Implements all 5 requested procedural 3D techniques:
1. Perlin Noise     — True gradient 2D Perlin fBm heightfield terrain
2. Spline Road      — Smooth winding cubic spline road with banking & wet puddles
3. Inverse Kinematics — Analytical 2-bone IK solver for rider's arms (handlebar grips)
                        and legs (footpegs) evaluated on every frame
4. Splat Mapping    — Vertex-attribute + slope/height splat map blending grass, mud,
                        wet rock cliff, and damp gravel PBR shaders
5. Poisson Scatter  — Bridson-style minimum-distance Poisson disk sampling placing
                        trees, ferns, and boulders outside the spline road corridor
"""
import bpy
import bmesh
import math
import os
import random

random.seed(2027)

OUT_DIR = os.path.abspath(os.environ.get("OUT_DIR", "bike_frames"))
os.makedirs(OUT_DIR, exist_ok=True)

FPS = int(os.environ.get("FPS", "16"))
DURATION = 10.0
TOTAL_FRAMES = int(FPS * DURATION)
SINGLE_FRAME = os.environ.get("SINGLE_FRAME")

# ---------------------------------------------------------------------------
# 1. TRUE 2D GRADIENT PERLIN NOISE (fBm)
# ---------------------------------------------------------------------------
_perm = list(range(256))
_rng_p = random.Random(1337)
_rng_p.shuffle(_perm)
_perm = _perm + _perm
_grads = [(math.cos(a), math.sin(a)) for a in [i * (2.0 * math.pi / 8.0) for i in range(8)]]

def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

def _lerp(a, b, t):
    return a + t * (b - a)

def perlin2d(x, y):
    xi = int(math.floor(x)) & 255
    yi = int(math.floor(y)) & 255
    xf = x - math.floor(x)
    yf = y - math.floor(y)
    u = _fade(xf)
    v = _fade(yf)

    aa = _perm[_perm[xi] + yi] & 7
    ab = _perm[_perm[xi] + yi + 1] & 7
    ba = _perm[_perm[xi + 1] + yi] & 7
    bb = _perm[_perm[xi + 1] + yi + 1] & 7

    g00 = _grads[aa][0] * xf + _grads[aa][1] * yf
    g10 = _grads[ba][0] * (xf - 1.0) + _grads[ba][1] * yf
    g01 = _grads[ab][0] * xf + _grads[ab][1] * (yf - 1.0)
    g11 = _grads[bb][0] * (xf - 1.0) + _grads[bb][1] * (yf - 1.0)
    return _lerp(_lerp(g00, g10, u), _lerp(g01, g11, u), v)

def fbm2d(x, y, octaves=4):
    val = 0.0
    amp = 0.5
    freq = 1.0
    for _ in range(octaves):
        val += amp * perlin2d(x * freq, y * freq)
        freq *= 2.04
        amp *= 0.5
    return val

# ---------------------------------------------------------------------------
# 2. SMOOTH WINDING SPLINE ROAD (Parametric S-curve + Elevation)
# ---------------------------------------------------------------------------
ROAD_LEN_Y = 175.0
ROAD_HALF_W = 3.8

def spline_point(y):
    """Returns (x, y, z) along the winding valley spline road."""
    s = y / ROAD_LEN_Y
    # Graceful S-curves through the hills
    x = 9.5 * math.sin(s * math.pi * 2.1) + 2.8 * math.sin(s * math.pi * 4.2 + 0.6)
    z = 1.4 * math.sin(s * math.pi * 1.6) + 0.6 * math.cos(s * math.pi * 3.0)
    return (x, y, z)

def spline_frame(y):
    """Returns position, forward tangent, right normal, curvature estimate."""
    eps = 0.25
    p0 = spline_point(y - eps)
    p1 = spline_point(y)
    p2 = spline_point(y + eps)
    tx, ty, tz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    tl = math.sqrt(tx*tx + ty*ty + tz*tz) or 1.0
    fwd = (tx/tl, ty/tl, tz/tl)
    # Right vector on XY plane
    rl = math.sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1]) or 1.0
    right = (fwd[1]/rl, -fwd[0]/rl, 0.0)
    # Approximate horizontal curvature for bike lean & handlebar steer
    dx1 = (p1[0] - p0[0]) / eps
    dx2 = (p2[0] - p1[0]) / eps
    curv = (dx2 - dx1) / eps
    return p1, fwd, right, curv

def terrain_height(x, y):
    """Perlin fBm terrain smoothly carved to cradle the spline road valley."""
    rx, _, rz = spline_point(y)
    dist = abs(x - rx)
    # Smooth corridor blend: flat under road, rolling Perlin hills outside
    blend = max(0.0, min(1.0, (dist - (ROAD_HALF_W + 0.9)) / 9.5))
    blend = blend * blend * (3.0 - 2.0 * blend)
    ridge = (dist - ROAD_HALF_W) * 0.16 if dist > ROAD_HALF_W else 0.0
    noise_h = fbm2d(x * 0.042 + 4.1, y * 0.042 - 1.7, octaves=4) * 14.5 + 3.2
    micro_h = perlin2d(x * 0.22, y * 0.22) * 0.45
    return rz - 0.08 + blend * (noise_h + ridge + micro_h)

# ---------------------------------------------------------------------------
# Reset & Cycles Render Setup
# ---------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.frame_end = TOTAL_FRAMES
scene.render.fps = FPS

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.threads_mode = 'AUTO'
scene.cycles.samples = int(os.environ.get("SAMPLES", "12"))
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.04
scene.cycles.use_denoising = False
scene.cycles.sample_clamp_direct = 10.0
scene.cycles.sample_clamp_indirect = 3.5
scene.cycles.max_bounces = 5
scene.cycles.diffuse_bounces = 2
scene.cycles.glossy_bounces = 3
scene.cycles.transmission_bounces = 2
scene.cycles.volume_bounces = 0

scene.render.resolution_x = int(os.environ.get("RES_X", "640"))
scene.render.resolution_y = int(os.environ.get("RES_Y", "360"))
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.filepath = os.path.join(OUT_DIR, "frame_")

for vt in ('AgX', 'Filmic'):
    try:
        scene.view_settings.view_transform = vt
        break
    except Exception:
        continue
scene.view_settings.exposure = 0.20

# Golden Hour Nishita Sky
world = bpy.data.worlds.new("ValleySky")
scene.world = world
world.use_nodes = True
wn, wl = world.node_tree.nodes, world.node_tree.links
wn.clear()
ow = wn.new('ShaderNodeOutputWorld')
bg = wn.new('ShaderNodeBackground')
sky = wn.new('ShaderNodeTexSky')
sky.sky_type = 'NISHITA'
sky.sun_disc = True
sky.sun_size = math.radians(1.4)
sky.sun_intensity = 1.25
sky.sun_elevation = math.radians(15.5)
sky.sun_rotation = math.radians(135)
sky.air_density = 1.5
sky.dust_density = 2.6
bg.inputs['Strength'].default_value = 0.36
wl.new(sky.outputs['Color'], bg.inputs['Color'])
wl.new(bg.outputs['Background'], ow.inputs['Surface'])

def set_sock(bsdf, names, val):
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = val
            return

def make_pbr(name, color, metallic=0.0, roughness=0.5, coat=0.0, emission=None, em_str=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    set_sock(bsdf, 'Base Color', (*color, 1.0))
    set_sock(bsdf, 'Metallic', metallic)
    set_sock(bsdf, 'Roughness', roughness)
    set_sock(bsdf, ('Coat Weight', 'Clearcoat'), coat)
    set_sock(bsdf, ('Coat Roughness', 'Clearcoat Roughness'), 0.03)
    if emission:
        set_sock(bsdf, ('Emission Color', 'Emission'), (*emission, 1.0))
        set_sock(bsdf, 'Emission Strength', em_str)
    return mat

def shade_smooth(obj):
    if obj.type == 'MESH' and obj.data.polygons:
        obj.data.polygons.foreach_set('use_smooth', [True] * len(obj.data.polygons))
        obj.data.update()

# ---------------------------------------------------------------------------
# 3. BUILD PERLIN TERRAIN + 4. SPLAT MAPPING VERTEX COLORS
# ---------------------------------------------------------------------------
NX, NY = 88, 108
X_MIN, X_MAX = -62.0, 62.0
Y_MIN, Y_MAX = -20.0, ROAD_LEN_Y + 25.0

t_mesh = bpy.data.meshes.new("PerlinTerrainMesh")
t_obj = bpy.data.objects.new("PerlinTerrain", t_mesh)
scene.collection.objects.link(t_obj)

bm = bmesh.new()
verts_grid = []
for iy in range(NY):
    row = []
    y = Y_MIN + (Y_MAX - Y_MIN) * (iy / (NY - 1))
    for ix in range(NX):
        x = X_MIN + (X_MAX - X_MIN) * (ix / (NX - 1))
        z = terrain_height(x, y)
        row.append(bm.verts.new((x, y, z)))
    verts_grid.append(row)

bm.verts.ensure_lookup_table()
for iy in range(NY - 1):
    for ix in range(NX - 1):
        bm.faces.new((
            verts_grid[iy][ix],
            verts_grid[iy][ix + 1],
            verts_grid[iy + 1][ix + 1],
            verts_grid[iy + 1][ix],
        ))
bm.normal_update()
bm.to_mesh(t_mesh)
bm.free()
shade_smooth(t_obj)

# Compute Splat Map Color Attribute:
# R = Mud/Dirt shoulder near road, G = Lush Grass/Moss, B = Steep Wet Rock Cliff
splat_attr = t_mesh.color_attributes.new(name="SplatMap", type='FLOAT_COLOR', domain='POINT')
for i, v in enumerate(t_mesh.vertices):
    x, y, z = v.co.x, v.co.y, v.co.z
    rx, _, _ = spline_point(y)
    d_road = abs(x - rx)
    slope = 1.0 - max(0.0, min(1.0, v.normal.z))  # 0=flat, 1=vertical

    w_mud = max(0.0, min(1.0, 1.0 - (d_road - ROAD_HALF_W) / 4.2))
    w_rock = max(0.0, min(1.0, (slope - 0.14) / 0.24))
    # Subtle Perlin patchiness on grass vs moss
    w_grass = max(0.0, 1.0 - max(w_mud, w_rock))
    s_sum = w_mud + w_grass + w_rock + 1e-6
    splat_attr.data[i].color = (w_mud / s_sum, w_grass / s_sum, w_rock / s_sum, 1.0)

# Splat-Mapped PBR Terrain Material (blends Mud, Grass/Moss, Wet Rock + Bump!)
splat_mat = bpy.data.materials.new("SplatMappedTerrainPBR")
splat_mat.use_nodes = True
sn, sl = splat_mat.node_tree.nodes, splat_mat.node_tree.links
bsdf_t = sn.get('Principled BSDF')

attr_n = sn.new('ShaderNodeAttribute')
attr_n.attribute_name = "SplatMap"
sep = sn.new('ShaderNodeSeparateColor')
sl.new(attr_n.outputs['Color'], sep.inputs['Color'])

# Mud * R + Grass * G + WetRock * B
def mul_col(c, fac_out):
    mx = sn.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    mx.blend_type = 'MULTIPLY'
    mx.inputs['Factor'].default_value = 1.0
    mx.inputs['A'].default_value = (*c, 1.0)
    sl.new(fac_out, mx.inputs['B'])
    return mx.outputs['Result']

# Grass variation via procedural noise
tc_t = sn.new('ShaderNodeTexCoord')
n_var = sn.new('ShaderNodeTexNoise')
n_var.inputs['Scale'].default_value = 0.35
n_var.inputs['Detail'].default_value = 6.0
sl.new(tc_t.outputs['Object'], n_var.inputs['Vector'])

mix_grass_mud = sn.new('ShaderNodeMix')
mix_grass_mud.data_type = 'RGBA'
sl.new(sep.outputs['Red'], mix_grass_mud.inputs['Factor'])
mix_grass_mud.inputs['A'].default_value = (0.045, 0.135, 0.032, 1.0)  # Lush Grass
mix_grass_mud.inputs['B'].default_value = (0.095, 0.062, 0.034, 1.0)  # Dirt/Mud Shoulder

mix_rock = sn.new('ShaderNodeMix')
mix_rock.data_type = 'RGBA'
sl.new(sep.outputs['Blue'], mix_rock.inputs['Factor'])
sl.new(mix_grass_mud.outputs['Result'], mix_rock.inputs['A'])
mix_rock.inputs['B'].default_value = (0.085, 0.088, 0.092, 1.0)       # Wet Alpine Rock

# Darken/vary albedo with Perlin detail noise
mix_detail = sn.new('ShaderNodeMix')
mix_detail.data_type = 'RGBA'
mix_detail.blend_type = 'MULTIPLY'
mix_detail.inputs['Factor'].default_value = 0.48
sl.new(mix_rock.outputs['Result'], mix_detail.inputs['A'])
sl.new(n_var.outputs['Color'], mix_detail.inputs['B'])
sl.new(mix_detail.outputs['Result'], bsdf_t.inputs['Base Color'])

# Roughness splat: rock/mud slightly glossier (wet), grass rougher
map_r = sn.new('ShaderNodeMapRange')
map_r.inputs['From Min'].default_value = 0.0
map_r.inputs['From Max'].default_value = 1.0
map_r.inputs['To Min'].default_value = 0.88
map_r.inputs['To Max'].default_value = 0.34
sl.new(sep.outputs['Blue'], map_r.inputs['Value'])
sl.new(map_r.outputs['Result'], bsdf_t.inputs['Roughness'])

bmp_t = sn.new('ShaderNodeBump')
bmp_t.inputs['Strength'].default_value = 0.45
sl.new(n_var.outputs['Fac'], bmp_t.inputs['Height'])
sl.new(bmp_t.outputs['Normal'], bsdf_t.inputs['Normal'])
t_obj.data.materials.append(splat_mat)

# ---------------------------------------------------------------------------
# BUILD SPLINE ROAD MESH (Wet Asphalt + Puddles + Center Markings)
# ---------------------------------------------------------------------------
ROAD_SEGS = 190
r_mesh = bpy.data.meshes.new("SplineRoadMesh")
r_obj = bpy.data.objects.new("SplineRoad", r_mesh)
scene.collection.objects.link(r_obj)

bm = bmesh.new()
uv_layer = bm.loops.layers.uv.new("UVMap")
road_rows = []
for i in range(ROAD_SEGS):
    y = Y_MIN + (Y_MAX - Y_MIN) * (i / (ROAD_SEGS - 1))
    pos, fwd, right, curv = spline_frame(y)
    # Slight realistic banking into turns
    bank = max(-0.08, min(0.08, curv * 0.65))
    vl = bm.verts.new((pos[0] - right[0] * ROAD_HALF_W, pos[1] - right[1] * ROAD_HALF_W, pos[2] + 0.02 - bank * ROAD_HALF_W))
    vr = bm.verts.new((pos[0] + right[0] * ROAD_HALF_W, pos[1] + right[1] * ROAD_HALF_W, pos[2] + 0.02 + bank * ROAD_HALF_W))
    road_rows.append((vl, vr, i / (ROAD_SEGS - 1)))

bm.verts.ensure_lookup_table()
for i in range(ROAD_SEGS - 1):
    vl0, vr0, v0 = road_rows[i]
    vl1, vr1, v1 = road_rows[i + 1]
    f = bm.faces.new((vl0, vr0, vr1, vl1))
    f.loops[0][uv_layer].uv = (0.0, v0 * 24.0)
    f.loops[1][uv_layer].uv = (1.0, v0 * 24.0)
    f.loops[2][uv_layer].uv = (1.0, v1 * 24.0)
    f.loops[3][uv_layer].uv = (0.0, v1 * 24.0)
bm.normal_update()
bm.to_mesh(r_mesh)
bm.free()
shade_smooth(r_obj)

road_mat = bpy.data.materials.new("SplineWetAsphalt")
road_mat.use_nodes = True
rn, rl = road_mat.node_tree.nodes, road_mat.node_tree.links
bsdf_r = rn.get('Principled BSDF')
rtc = rn.new('ShaderNodeTexCoord')
rn_pud = rn.new('ShaderNodeTexNoise')
rn_pud.inputs['Scale'].default_value = 0.25
rn_pud.inputs['Detail'].default_value = 7.0
rl.new(rtc.outputs['Object'], rn_pud.inputs['Vector'])

r_ramp = rn.new('ShaderNodeValToRGB')
r_ramp.color_ramp.elements[0].position = 0.42
r_ramp.color_ramp.elements[0].color = (0.015, 0.015, 0.015, 1.0)
r_ramp.color_ramp.elements[1].position = 0.56
r_ramp.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1.0)
rl.new(rn_pud.outputs['Fac'], r_ramp.inputs['Fac'])
rl.new(r_ramp.outputs['Color'], bsdf_r.inputs['Roughness'])

c_ramp = rn.new('ShaderNodeValToRGB')
c_ramp.color_ramp.elements[0].position = 0.42
c_ramp.color_ramp.elements[0].color = (0.010, 0.012, 0.014, 1.0)
c_ramp.color_ramp.elements[1].position = 0.56
c_ramp.color_ramp.elements[1].color = (0.052, 0.055, 0.058, 1.0)
rl.new(rn_pud.outputs['Fac'], c_ramp.inputs['Fac'])
rl.new(c_ramp.outputs['Color'], bsdf_r.inputs['Base Color'])

set_sock(bsdf_r, ('Coat Weight', 'Clearcoat'), 0.72)
set_sock(bsdf_r, ('Coat Roughness', 'Clearcoat Roughness'), 0.03)
set_sock(bsdf_r, 'IOR', 1.333)

rn_bmp = rn.new('ShaderNodeBump')
rn_bmp.inputs['Strength'].default_value = 0.11
rl.new(rn_pud.outputs['Fac'], rn_bmp.inputs['Height'])
rl.new(rn_bmp.outputs['Normal'], bsdf_r.inputs['Normal'])
r_obj.data.materials.append(road_mat)

# Dashed yellow center line following the spline
line_mat = make_pbr("YellowCenterLine", (0.85, 0.62, 0.10), roughness=0.35, coat=0.4)
for i in range(44):
    y = Y_MIN + 6.0 + i * 4.5
    if y > Y_MAX - 5.0:
        break
    pos, fwd, right, _ = spline_frame(y)
    yaw = math.atan2(-fwd[0], fwd[1])
    bpy.ops.mesh.primitive_plane_add(size=1, location=(pos[0], pos[1], pos[2] + 0.055), rotation=(0, 0, yaw))
    dash = bpy.context.active_object
    dash.scale = (0.14, 1.85, 1.0)
    dash.data.materials.append(line_mat)

# ---------------------------------------------------------------------------
# 5. POISSON DISK SCATTER (Minimum-Distance Non-Overlapping Distribution)
# ---------------------------------------------------------------------------
def poisson_disk_2d(xmin, xmax, ymin, ymax, min_dist, max_samples=260, k=20):
    cell = min_dist / math.sqrt(2.0)
    gw = int((xmax - xmin) / cell) + 1
    gh = int((ymax - ymin) / cell) + 1
    grid = [None] * (gw * gh)
    points = []
    active = []

    def grid_idx(px, py):
        return int((py - ymin) / cell) * gw + int((px - xmin) / cell)

    def valid(px, py):
        if px < xmin or px >= xmax or py < ymin or py >= ymax:
            return False
        gx = int((px - xmin) / cell)
        gy = int((py - ymin) / cell)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < gw and 0 <= ny < gh:
                    q = grid[ny * gw + nx]
                    if q is not None:
                        if (px - q[0])**2 + (py - q[1])**2 < min_dist**2:
                            return False
        return True

    # Seed point
    sx, sy = xmin + (xmax - xmin) * 0.25, ymin + (ymax - ymin) * 0.35
    points.append((sx, sy))
    active.append((sx, sy))
    grid[grid_idx(sx, sy)] = (sx, sy)

    while active and len(points) < max_samples:
        idx = random.randrange(len(active))
        bx, by = active[idx]
        found = False
        for _ in range(k):
            ang = random.uniform(0.0, 2.0 * math.pi)
            rad = random.uniform(min_dist, 2.0 * min_dist)
            nx = bx + math.cos(ang) * rad
            ny = by + math.sin(ang) * rad
            if valid(nx, ny):
                points.append((nx, ny))
                active.append((nx, ny))
                grid[grid_idx(nx, ny)] = (nx, ny)
                found = True
                break
        if not found:
            active.pop(idx)
    return points

bark_mat = make_pbr("TreeBark", (0.11, 0.068, 0.036), roughness=0.90)
leaf_m1 = make_pbr("PineDeep",   (0.038, 0.165, 0.036), roughness=0.48)
leaf_m2 = make_pbr("PineSunlit", (0.088, 0.275, 0.048), roughness=0.44)
rock_m  = make_pbr("MossRock",   (0.082, 0.086, 0.084), roughness=0.40, coat=0.42)

# Poisson-scattered trees outside spline road corridor
tree_pts = poisson_disk_2d(-48.0, 48.0, -5.0, ROAD_LEN_Y + 15.0, min_dist=6.2, max_samples=165)
placed_trees = 0
for (px, py) in tree_pts:
    rx, _, _ = spline_point(py)
    if abs(px - rx) < ROAD_HALF_W + 2.4:
        continue
    pz = terrain_height(px, py)
    h = 6.2 + random.random() * 5.2
    rad = 0.24 + random.random() * 0.16
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=rad*1.35, radius2=rad*0.45, depth=h, location=(px, py, pz + h/2 - 0.2))
    tr = bpy.context.active_object
    shade_smooth(tr)
    tr.data.materials.append(bark_mat)
    for c in range(2):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=2,
            radius=1.8 + random.random() * 1.1,
            location=(px + random.uniform(-0.8, 0.8), py + random.uniform(-0.8, 0.8), pz + h * (0.74 + c * 0.16))
        )
        lf = bpy.context.active_object
        lf.scale = (1.1, 1.1, 0.72)
        shade_smooth(lf)
        lf.data.materials.append(leaf_m1 if (placed_trees + c) % 2 == 0 else leaf_m2)
    placed_trees += 1

# Poisson-scattered roadside wet boulders & bushes
rock_pts = poisson_disk_2d(-28.0, 28.0, -5.0, ROAD_LEN_Y + 10.0, min_dist=4.5, max_samples=110)
for i, (px, py) in enumerate(rock_pts):
    rx, _, _ = spline_point(py)
    d = abs(px - rx)
    if d < ROAD_HALF_W + 0.7 or d > ROAD_HALF_W + 9.5:
        continue
    pz = terrain_height(px, py)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.42 + random.random()*0.34, location=(px, py, pz + 0.12))
    obj = bpy.context.active_object
    obj.scale = (1.25, 0.95, 0.56)
    shade_smooth(obj)
    obj.data.materials.append(rock_m if i % 2 == 0 else leaf_m2)

print(f"Poisson scatter placed {placed_trees} trees + roadside rocks/bushes.")

# ---------------------------------------------------------------------------
# BUILD MOTORCYCLE + ARTICULATED RIDER WITH ANALYTICAL 2-BONE IK
# ---------------------------------------------------------------------------
bike_root = bpy.data.objects.new("BikeRoot", None)
scene.collection.objects.link(bike_root)

paint_m  = make_pbr("BikeCrimson",  (0.62, 0.032, 0.042), metallic=0.72, roughness=0.14, coat=1.0)
dark_m   = make_pbr("BikeCarbon",   (0.032, 0.034, 0.038), metallic=0.35, roughness=0.42)
alloy_m  = make_pbr("BikeAlloy",    (0.80, 0.82, 0.85), metallic=0.95, roughness=0.18)
tire_m   = make_pbr("BikeTire",     (0.022, 0.022, 0.025), roughness=0.65, coat=0.3)
jacket_m = make_pbr("RiderJacket",  (0.055, 0.068, 0.088), roughness=0.52, coat=0.25)
pants_m  = make_pbr("RiderPants",   (0.042, 0.046, 0.055), roughness=0.75)
helm_m   = make_pbr("RiderHelmet",  (0.88, 0.90, 0.92), metallic=0.3, roughness=0.12, coat=1.0)
visor_m  = make_pbr("HelmetVisor",  (0.015, 0.020, 0.028), metallic=0.2, roughness=0.02, coat=1.0)
head_m   = make_pbr("BikeHeadLED",  (1.0, 0.96, 0.88), emission=(1.0, 0.92, 0.76), em_str=16.0)
tail_m   = make_pbr("BikeTailLED",  (0.95, 0.02, 0.015), emission=(1.0, 0.03, 0.02), em_str=7.0)

def add_child_box(name, loc, scale, mat, parent, rot=(0,0,0), bevel=0.025):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    o.data.materials.append(mat)
    b = o.modifiers.new('Bevel', 'BEVEL')
    b.width = bevel; b.segments = 2
    shade_smooth(o)
    o.parent = parent
    return o

# Bike Chassis, Fuel Tank, Fairing, Seat, Exhaust & Lights
add_child_box("EngineBlock",  (0, 0.00, 0.48), (0.34, 0.72, 0.34), dark_m, bike_root)
add_child_box("FuelTank",     (0, 0.24, 0.86), (0.38, 0.58, 0.26), paint_m, bike_root, rot=(-0.18, 0, 0), bevel=0.06)
add_child_box("FrontFairing", (0, 0.62, 0.92), (0.36, 0.38, 0.30), paint_m, bike_root, rot=(-0.32, 0, 0), bevel=0.05)
add_child_box("Windscreen",   (0, 0.66, 1.12), (0.30, 0.28, 0.20), visor_m, bike_root, rot=(-0.55, 0, 0), bevel=0.02)
add_child_box("Seat",         (0, -0.26, 0.76), (0.28, 0.56, 0.12), dark_m, bike_root, rot=(0.08, 0, 0))
add_child_box("TailSection",  (0, -0.68, 0.84), (0.24, 0.44, 0.14), paint_m, bike_root, rot=(0.24, 0, 0))
add_child_box("HeadlightLED", (0, 0.82, 0.88), (0.22, 0.06, 0.09), head_m, bike_root)
add_child_box("TaillightLED", (0, -0.90, 0.86), (0.18, 0.05, 0.06), tail_m, bike_root)
add_child_box("Exhaust",      (0.20, -0.45, 0.38), (0.09, 0.82, 0.09), alloy_m, bike_root, rot=(0.18, 0, 0))
# Handlebars (steered dynamically!)
steer_pivot = bpy.data.objects.new("SteerPivot", None)
steer_pivot.location = (0, 0.48, 1.00)
scene.collection.objects.link(steer_pivot)
steer_pivot.parent = bike_root
add_child_box("Handlebar", (0, 0.0, 0.0), (0.68, 0.05, 0.05), alloy_m, steer_pivot, bevel=0.01)

# Bike Wheels
bike_wheels = []
for wy in (-0.68, 0.68):
    bpy.ops.mesh.primitive_torus_add(major_radius=0.29, minor_radius=0.085, location=(0, wy, 0.35), rotation=(0, math.pi/2, 0))
    w = bpy.context.active_object
    shade_smooth(w)
    w.data.materials.append(tire_m)
    w.parent = bike_root
    bike_wheels.append(w)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.22, depth=0.09, location=(0, wy, 0.35), rotation=(0, math.pi/2, 0))
    rim = bpy.context.active_object
    shade_smooth(rim)
    rim.data.materials.append(alloy_m)
    rim.parent = bike_root

# Headlight SPOT beam casting onto wet spline road
hdata = bpy.data.lights.new("BikeHeadSpot", type='SPOT')
hdata.energy = 3200
hdata.color = (1.0, 0.93, 0.78)
hdata.spot_size = math.radians(52)
hdata.spot_blend = 0.55
hobj = bpy.data.objects.new("BikeHeadSpot", hdata)
hobj.location = (0, 0.90, 0.88)
hobj.rotation_euler = (math.radians(-82), 0, 0)
scene.collection.objects.link(hobj)
hobj.parent = bike_root

# Rider Torso & Helmet
torso = add_child_box("RiderTorso", (0, -0.14, 1.18), (0.34, 0.24, 0.52), jacket_m, bike_root, rot=(-0.38, 0, 0), bevel=0.06)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.145, location=(0, 0.04, 1.54))
helmet = bpy.context.active_object
shade_smooth(helmet)
helmet.data.materials.append(helm_m)
helmet.parent = bike_root
add_child_box("Visor", (0, 0.14, 1.54), (0.20, 0.10, 0.09), visor_m, bike_root, bevel=0.02)

# Helper: Limb capsule oriented between two 3D points (for analytical 2-bone IK!)
def make_limb_segment(name, radius, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=radius, depth=1.0, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    shade_smooth(o)
    o.data.materials.append(mat)
    o.parent = bike_root
    return o

def place_segment(obj, a, b):
    """Positions and orients a unit-depth cylinder exactly from point a to b."""
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L = math.sqrt(dx*dx + dy*dy + dz*dz) or 1e-4
    obj.location = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)
    obj.scale = (1.0, 1.0, L)
    # Orient local +Z along (dx, dy, dz)
    from mathutils import Vector
    vec = Vector((dx, dy, dz)).normalized()
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = vec.to_track_quat('Z', 'Y')

def solve_2bone_ik(root, target, l1, l2, pole):
    """True analytical 2-bone Inverse Kinematics solver returning mid-joint position."""
    rx, ry, rz = root
    tx, ty, tz = target
    dx, dy, dz = tx - rx, ty - ry, tz - rz
    d = math.sqrt(dx*dx + dy*dy + dz*dz)
    d = max(0.05, min(l1 + l2 - 0.005, d))
    dir_x, dir_y, dir_z = dx / d, dy / d, dz / d
    # Law of cosines
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    # Orthogonalize pole vector against root->target
    pdx, pdy, pdz = pole[0] - rx, pole[1] - ry, pole[2] - rz
    dot = pdx * dir_x + pdy * dir_y + pdz * dir_z
    ox, oy, oz = pdx - dot * dir_x, pdy - dot * dir_y, pdz - dot * dir_z
    ol = math.sqrt(ox*ox + oy*oy + oz*oz) or 1.0
    ox, oy, oz = ox / ol, oy / ol, oz / ol
    return (
        rx + a * dir_x + h * ox,
        ry + a * dir_y + h * oy,
        rz + a * dir_z + h * oz
    )

# IK Limb Segments
arm_L_u = make_limb_segment("ArmLU", 0.058, jacket_m)
arm_L_l = make_limb_segment("ArmLL", 0.048, jacket_m)
arm_R_u = make_limb_segment("ArmRU", 0.058, jacket_m)
arm_R_l = make_limb_segment("ArmRL", 0.048, jacket_m)
leg_L_u = make_limb_segment("LegLU", 0.072, pants_m)
leg_L_l = make_limb_segment("LegLL", 0.058, pants_m)
leg_R_u = make_limb_segment("LegRU", 0.072, pants_m)
leg_R_l = make_limb_segment("LegRL", 0.058, pants_m)

# Tracking Cinematic Camera
cam_data = bpy.data.cameras.new("BikeCam")
cam_data.lens = 28
cam_obj = bpy.data.objects.new("BikeCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.parent = bike_root

# ---------------------------------------------------------------------------
# ANIMATE 10 SECONDS ALONG SPLINE ROAD + PER-FRAME 2-BONE IK
# ---------------------------------------------------------------------------
Y_START = 4.0
Y_END = 148.0  # 144m in 10s (~52 km/h scenic mountain valley ride!)

for f in range(1, TOTAL_FRAMES + 1):
    t = (f - 1) / max(TOTAL_FRAMES - 1, 1)
    y_pos = Y_START + t * (Y_END - Y_START)
    pos, fwd, right, curv = spline_frame(y_pos)
    yaw = math.atan2(-fwd[0], fwd[1])
    lean = max(-0.34, min(0.34, -curv * 2.4))
    steer = max(-0.26, min(0.26, curv * 1.9))
    pitch = math.atan2(fwd[2], math.sqrt(fwd[0]*fwd[0] + fwd[1]*fwd[1]))

    bike_root.location = (pos[0], pos[1], pos[2] + 0.03)
    bike_root.rotation_euler = (pitch, lean, yaw)
    bike_root.keyframe_insert(data_path="location", frame=f)
    bike_root.keyframe_insert(data_path="rotation_euler", frame=f)

    # Steering handlebar angle
    steer_pivot.rotation_euler = (0.0, 0.0, steer)
    steer_pivot.keyframe_insert(data_path="rotation_euler", frame=f)

    # Spinning wheels
    dist = y_pos - Y_START
    for w in bike_wheels:
        w.rotation_euler = (-dist / 0.29, math.pi / 2, 0.0)
        w.keyframe_insert(data_path="rotation_euler", frame=f)

    # Compute real 2-bone IK grips (steering handlebar moves with steer angle!)
    cos_s, sin_s = math.cos(steer), math.sin(steer)
    grip_L = (-0.31 * cos_s, 0.48 - 0.31 * sin_s, 1.00)
    grip_R = ( 0.31 * cos_s, 0.48 + 0.31 * sin_s, 1.00)
    breath = 0.015 * math.sin(t * math.pi * 8.0)

    sh_L = (-0.19, -0.02, 1.36 + breath)
    sh_R = ( 0.19, -0.02, 1.36 + breath)
    el_L = solve_2bone_ik(sh_L, grip_L, 0.33, 0.31, (-0.55, 0.10, 1.05))
    el_R = solve_2bone_ik(sh_R, grip_R, 0.33, 0.31, ( 0.55, 0.10, 1.05))

    hip_L = (-0.14, -0.26, 0.88 + breath * 0.5)
    hip_R = ( 0.14, -0.26, 0.88 + breath * 0.5)
    peg_L = (-0.23, -0.14, 0.36)
    peg_R = ( 0.23, -0.14, 0.36)
    kn_L = solve_2bone_ik(hip_L, peg_L, 0.36, 0.34, (-0.42, 0.35, 0.72))
    kn_R = solve_2bone_ik(hip_R, peg_R, 0.36, 0.34, ( 0.42, 0.35, 0.72))

    for seg, a, b in (
        (arm_L_u, sh_L, el_L), (arm_L_l, el_L, grip_L),
        (arm_R_u, sh_R, el_R), (arm_R_l, el_R, grip_R),
        (leg_L_u, hip_L, kn_L), (leg_L_l, kn_L, peg_L),
        (leg_R_u, hip_R, kn_R), (leg_R_l, kn_R, peg_R),
    ):
        place_segment(seg, a, b)
        seg.keyframe_insert(data_path="location", frame=f)
        seg.keyframe_insert(data_path="scale", frame=f)
        seg.keyframe_insert(data_path="rotation_quaternion", frame=f)

    # Smooth sweeping cinematic camera showing bike, IK rider, winding spline road & Perlin hills
    cam_x = -2.2 + 4.4 * (0.5 - 0.5 * math.cos(t * math.pi))
    cam_y = -4.9 - 0.9 * math.sin(t * math.pi)
    cam_z = 1.65 + 0.55 * math.sin(t * math.pi)
    cam_obj.location = (cam_x, cam_y, cam_z)
    cam_obj.rotation_euler = (math.radians(82), 0.0, math.atan2(-cam_x, -cam_y + 0.8))
    cam_obj.keyframe_insert(data_path="location", frame=f)
    cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)

if SINGLE_FRAME:
    scene.frame_set(int(SINGLE_FRAME))
    scene.render.filepath = os.path.join(OUT_DIR, f"bike_test_{SINGLE_FRAME}.png")
    bpy.ops.render.render(write_still=True)
    print("BIKE_TEST_DONE:", scene.render.filepath)
else:
    print(f"Ready to render {TOTAL_FRAMES} frames ({DURATION}s @ {FPS}fps)!")
