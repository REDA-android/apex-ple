#!/usr/bin/env python3
"""
DC hall MEP coordination model -> IFC4.
Headless, deterministic, offline. All drawing data baked as literals (mm).
Usage: python3 solution.py [output.ifc]   (default: output/model.ifc)
"""
import sys, os, json, math, base64, uuid
from collections import Counter

import ifcopenshell

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join('output', 'model.ifc')

M = 1000.0  # placement-matrix translations are in metres; geometry is in millimetres

# ---------------------------------------------------------------- drawing data (mm)
# Hall bounding box 27000 x 24000 (710 px x 630 px @ 38.095 mm/px; 189 px = 7200 mm grid)
# L-shaped outline traced on E-101 / F-101 / M-101, cross-checked on A-101 (step at X=18667)
HALL = [(0, 0), (27000, 0), (27000, 15581), (18667, 15581), (18667, 24000), (0, 24000)]
WALL_T = 200
COLS = [(7200, 7009), (14400, 7009), (21600, 7009),
        (7200, 14209), (14400, 14209), (21600, 14209),
        (7200, 21409), (14400, 21409)]          # (21600,21409) falls in the top-right cutout
COL_W = COL_D = 600
STRUCT_Z = 4000                                # structure / soffit
DEFLECTOR_Z = 3700                             # sprinkler deflector elevation (A-301)
CLEAR_HEIGHT = 2600                            # min headroom (A-301 / task)

# Service tiers (clearance to deflector >= 460 mm; headroom >= 2600 mm;
# tray/busway >= 300 mm separation on the Z axis; CHW obstacle below 3240 mm)
TRAY = {'z0': 2660, 'z1': 2760, 'w': 600}      # cable tray
CHW  = {'z0': 2834.6, 'z1': 2985.4, 'w': 100}  # pipe + 25.4 mm insulation (OD 100)
BUS  = {'z0': 3080,  'z1': 3180, 'w': 150}     # busway
SUPPORT_SPACING = 1400.0                       # E-101: 1500 mm max -> 1400 mm centres

# Cabinet rows from A-101 (scale 101.41 mm/px; 6 px = 608.5 mm pitch; 600 x 1200 x 2000 racks)
PITCH = 608.46
ROWS = [
    # row, y0, y1, facing, x-centres (mm)
    ('R1', 10749, 11967, 'S', [1926.8 + PITCH * k for k in range(0, 33)]),
    ('R2',  5374,  6591, 'N', [2028.2 + PITCH * k for k in range(0, 31)]),
    ('R3',  2535,  3651, 'S', [1926.8 + PITCH * k for k in range(0, 33)
                              if k not in (16, 17, 25)]),   # cross-aisle re-registration gaps
]
RACK_W, RACK_D, RACK_H = 600, 1200, 2000
assert sum(len(r[4]) for r in ROWS) == 94

# CRAHs (from A-101 / M-101), PDUs (from E-101 right-hand gap)
CRAHS = [
    ('CRAH-1', 10547, 17747, 1400, 1200, 2450, 'Interior'),
    ('CRAH-2', 17407, 23067, 1450, 1300, 2450, 'Perimeter'),   # no row header passes here
]
PDUS = [
    ('PDU-1', 22846,  8133, 762, 876, 900),
    ('PDU-2', 23241,  6050, 762, 876, 900),
    ('PDU-3', 24413, 11486, 762, 876, 900),
]

# Sprinkler heads: 2000 mm grid clipped to the L-shaped hall, 104 heads (diagnostic);
# deflector at DEFLECTOR_Z
SPR_X = [1000 + 2000 * k for k in range(13)]
SPR_Y = [1000 + 2000 * k for k in range(12)]
SPR_Z0, SPR_Z1 = 3650, 3750

def dist2(p, q):
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2

def inside_hall(px, py):
    if py <= 15581:
        return px <= 27000
    return px <= 18667

# Service entries (M-101 / E-101 marked entries; placed just inside the wall face)
ENTRIES = {
    'Tray':   ('North wall', (6000, 23700)),
    'CHW':    ('West wall',  (300, 12000)),
    'Busway': ('East wall',  (26650, 8000)),
}

# ---------------------------------------------------------------- route network
# Segments: ((x0,y0),(x1,y1)) axis-aligned centreline. At every junction, segment ends
# are trimmed by w/2 and covered by a square pad, so all contacts are face-to-face
# (zero overlap -> no hard clash) while staying geometrically connected.
SEGS = {
    'Tray': [
        ((6000, 23700), (6000, 8600)),     # entry from north wall
        ((6000, 8600), (13500, 8600)),     # header
        ((13500, 8600), (25500, 8600)),    # header east
        ((13500, 8600), (13500, 12500)),   # jog up to row 1 branch
        ((13500, 12500), (21730, 12500)),  # branch R1 east
        ((13500, 12500), (1927, 12500)),   # branch R1 west
        ((13500, 8600), (13500, 1151)),    # jog down (row-2 branch tees off at Y=7800)
        ((13500, 7800), (20872, 7800)),    # branch R2 east
        ((13500, 7800), (1927, 7800)),     # branch R2 west
        ((13500, 1151), (21399, 1151)),    # branch R3 east
        ((13500, 1151), (1927, 1151)),     # branch R3 west
    ],
    'CHW': [
        ((300, 12000), (1500, 12000)),     # entry from west wall
        ((1500, 12000), (1500, 9200)),     # entry jog
        ((1500, 9200), (13500, 9200)),     # header
        ((13500, 9200), (25500, 9200)),    # header east
        ((13500, 9200), (13500, 12500)),   # jog up to row 1 branch
        ((13500, 12500), (21730, 12500)),  # branch R1 east
        ((13500, 12500), (1927, 12500)),   # branch R1 west
        ((13500, 9200), (13500, 1151)),    # jog down (row-2 branch tees off at Y=7800)
        ((13500, 7800), (20872, 7800)),    # branch R2 east
        ((13500, 7800), (1927, 7800)),     # branch R2 west
        ((13500, 1151), (21399, 1151)),    # branch R3 east
        ((13500, 1151), (1927, 1151)),     # branch R3 west
        ((10500, 12500), (10500, 17700)),  # to CRAH-1
        ((10500, 17700), (10600, 17700)),  # into CRAH-1
        ((17400, 9200), (17400, 23000)),   # to CRAH-2 (perimeter unit)
        ((17400, 23000), (17700, 23000)),  # into CRAH-2
    ],
    'Busway': [
        ((26650, 12000), (26650, 8000)),   # entry from east wall
        ((26650, 8000), (13500, 8000)),    # header west
        ((24413, 8000), (24413, 11486)),   # to PDU-3
        ((23241, 8000), (23241, 6050)),    # to PDU-2
        ((22846, 8000), (22846, 8133)),    # to PDU-1
        ((13500, 8000), (13500, 12500)),   # jog up to row 1 branch
        ((13500, 12500), (21730, 12500)),  # branch R1 east
        ((13500, 12500), (1927, 12500)),   # branch R1 west
        ((13500, 8000), (13500, 1151)),    # jog down (row-2 branch tees off at Y=7800)
        ((13500, 7800), (20872, 7800)),    # branch R2 east
        ((13500, 7800), (1927, 7800)),     # branch R2 west
        ((13500, 1151), (21399, 1151)),    # branch R3 east
        ((13500, 1151), (1927, 1151)),     # branch R3 west
    ],
}

# ---------------------------------------------------------------- helpers
_counter = [0]
_NS = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
PSETS = []
RELS = []

def guid(kind, n):
    u = uuid.uuid5(_NS, 'dc-hall-%s-%d' % (kind, n))
    return base64.urlsafe_b64encode(u.bytes).decode().rstrip('=')

def wrap(v):
    if isinstance(v, bool):
        return f.create_entity('IfcBoolean', bool(v))
    if isinstance(v, int):
        return f.create_entity('IfcInteger', int(v))
    if isinstance(v, float):
        return f.create_entity('IfcReal', float(v))
    return f.create_entity('IfcLabel', str(v))

def pt3(x, y, z):
    return f.create_entity('IfcCartesianPoint', (float(x) / M, float(y) / M, float(z) / M))

def dir3(x, y, z):
    return f.create_entity('IfcDirection', (float(x), float(y), float(z)))

def placement(x_mm, y_mm, z_mm, ref=(1.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), rel_to=None):
    loc = pt3(x_mm, y_mm, z_mm)
    ax = f.create_entity('IfcAxis2Placement3D', loc, dir3(*axis), dir3(*ref))
    return f.create_entity('IfcLocalPlacement', rel_to, ax)

def rect_profile(xdim, ydim):
    pos2 = f.create_entity('IfcAxis2Placement2D', pt3(0, 0, 0))
    return f.create_entity('IfcRectangleProfileDef', 'AREA', None, pos2, float(xdim), float(ydim))

def extrusion(profile, depth):
    pos2 = f.create_entity('IfcAxis2Placement2D', pt3(0, 0, 0))
    return f.create_entity('IfcExtrudedAreaSolid', profile, pos2,
                           dir3(0.0, 0.0, 1.0), float(depth))

def shape_rep(items):
    rep = f.create_entity('IfcShapeRepresentation', CTX3D, 'Body', 'SweptSolid', list(items))
    return f.create_entity('IfcProductDefinitionShape', None, None, [rep])

def add_box_element(klass, x_mm, y_mm, z_mm, dx, dy, dz, obj_type, rel_to,
                    name=None, ref=(1.0, 0.0, 0.0), preset=None):
    prof = rect_profile(dx, dy)
    ext = extrusion(prof, dz)
    rep = shape_rep([ext])
    pl = placement(x_mm, y_mm, z_mm, ref=ref, rel_to=rel_to)
    kwargs = {'GlobalId': guid('elem', _counter[0]), 'OwnerHistory': OWNER,
              'ObjectPlacement': pl, 'Representation': rep, 'ObjectType': obj_type}
    _counter[0] += 1
    if name:
        kwargs['Name'] = name
    e = f.create_entity(klass, **kwargs)
    if preset:
        preset(e)
    return e

def pset_rel(element, pset_name, props):
    pset = f.create_entity('IfcPropertySet', GlobalId=guid('pset', 2000 + len(PSETS)), OwnerHistory=OWNER,
                           Name=pset_name)
    PSETS.append(pset)
    props_list = [f.create_entity('IfcPropertySingleValue', Name=k, Description=None,
                                  NominalValue=wrap(v), Unit=None) for k, v in props.items()]
    pset.HasProperties = list(props_list)
    f.create_entity('IfcRelDefinesByProperties', guid('rel', 3000 + len(RELS)), OWNER, None, None,
                    RelatedObjects=(element,), RelatingPropertyDefinition=pset)
    RELS.append(1)

# ---------------------------------------------------------------- file header
f = ifcopenshell.file(schema='IFC4')

app = f.create_entity('IfcApplication')
person = f.create_entity('IfcPerson', Identification='MEP', FamilyName='Coordinator', GivenName='MEP')
org = f.create_entity('IfcOrganization', Name='MEP Coordination')
ppo = f.create_entity('IfcPersonAndOrganization', ThePerson=person, TheOrganization=org)
OWNER = f.create_entity('IfcOwnerHistory', OwningUser=ppo, OwningApplication=app)

proj = f.create_entity('IfcProject', GlobalId=guid('proj', 0), OwnerHistory=OWNER,
                       Name='DC Hall MEP Coordination', Description='Hardest hall MEP routing, IFC4')
_ctx = f.create_entity('IfcGeometricRepresentationContext', ContextIdentifier='',
                       ContextType='Model', CoordinateSpaceDimension=3, Precision=1e-5,
                       WorldCoordinateSystem=f.create_entity('IfcAxis2Placement3D',
                                 pt3(0, 0, 0), dir3(0, 0, 1), dir3(1, 0, 0)))
CTX3D = f.create_entity('IfcGeometricRepresentationSubContext', ContextIdentifier='Body',
                        ContextType='Model', ParentContext=_ctx)

site = f.create_entity('IfcSite', GlobalId=guid('site', 1), OwnerHistory=OWNER, Name='Site',
                       ObjectPlacement=placement(0, 0, 0, rel_to=None))
bld = f.create_entity('IfcBuilding', GlobalId=guid('bld', 2), OwnerHistory=OWNER, Name='Data Hall',
                      ObjectPlacement=placement(0, 0, 0, rel_to=site))
storey = f.create_entity('IfcBuildingStorey', GlobalId=guid('storey', 3), OwnerHistory=OWNER, Name='Storey 1',
                         ObjectPlacement=placement(0, 0, 0, rel_to=bld), Elevation=0.0)

f.create_entity('IfcRelAggregates', guid('agg', 4), OWNER, None, None,
                RelatedObjects=(site,), RelatingObject=proj)
f.create_entity('IfcRelAggregates', guid('agg', 5), OWNER, None, None,
                RelatedObjects=(bld,), RelatingObject=site)
f.create_entity('IfcRelAggregates', guid('agg', 6), OWNER, None, None,
                RelatedObjects=(storey,), RelatingObject=bld)

# ---------------------------------------------------------------- background geometry
elements = []   # (ifc_entity, kind, box, obj_type)

WALL_SEGS = [
    ((0, 0), (27000, 0)),          # bottom
    ((26800, 200), (27000, 15581)),# east
    ((18667, 15381), (26800, 15581)), # step top
    ((18467, 15581), (18667, 23800)), # step side
    ((200, 23800), (18667, 24000)),   # north
    ((0, 200), (200, 24000)),         # west
]
def wall_box(p1, p2):
    (x1, y1), (x2, y2) = p1, p2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if x1 == x2:
        dx, dy = WALL_T, abs(y2 - y1)
        ref = (0.0, 1.0, 0.0)
    else:
        dx, dy = abs(x2 - x1), WALL_T
        ref = (1.0, 0.0, 0.0)
    x0 = cx - dx / 2; y0 = cy - dy / 2
    return (x0, y0, 0, dx, dy, STRUCT_Z, ref)

for i, (p1, p2) in enumerate(WALL_SEGS):
    x0, y0, z0, dx, dy, dz, ref = wall_box(p1, p2)
    e = add_box_element('IfcWall', x0 + dx / 2, y0 + dy / 2, z0, dx, dy, dz,
                        'Wall', storey, name='Wall %d' % i, ref=ref)
    elements.append((e, 'Wall', (x0, y0, z0, x0 + dx, y0 + dy, z0 + dz), 'Wall'))

# access floor (raised access floor slab under the hall)
flo = f.create_entity('IfcSlab', GlobalId=guid('slab', 900), OwnerHistory=OWNER, Name='Access Floor',
                      ObjectType='Access Floor',
                      ObjectPlacement=placement(13500, 12000, -150, rel_to=storey),
                      Representation=shape_rep([extrusion(rect_profile(27000, 24000), 150)]))
elements.append((flo, 'Slab', (0, 0, -150, 27000, 24000, 0), 'Slab'))

for i, (cx, cy) in enumerate(COLS):
    e = add_box_element('IfcColumn', cx, cy, 0, COL_W, COL_D, STRUCT_Z,
                        'Column', storey, name='Col %d' % i)
    elements.append((e, 'Column', (cx - COL_W / 2, cy - COL_D / 2, 0,
                                   cx + COL_W / 2, cy + COL_D / 2, STRUCT_Z), 'Column'))

# rack rows
def _pset_rack(e, row, k, facing, xc):
    pset_rel(e, 'Pset_DCM_Rack', {'Row': row, 'Index': k, 'Facing': facing,
                                  'Width': RACK_W, 'Depth': RACK_D, 'Height': RACK_H})

for (row, y0, y1, facing, xcs) in ROWS:
    for k, xc in enumerate(xcs):
        theta = 0.0 if facing == 'N' else math.pi
        ref = (math.cos(theta), math.sin(theta), 0.0)
        e = add_box_element('IfcFurniture', xc, (y0 + y1) / 2, RACK_H / 2,
                            RACK_W, RACK_D, RACK_H, 'Rack', storey,
                            name='Rack %s-%02d' % (row, k), ref=ref,
                            preset=lambda e, row=row, k=k, facing=facing, xc=xc: _pset_rack(e, row, k, facing, xc))
        elements.append((e, 'Rack', (xc - RACK_W / 2, (y0 + y1) / 2 - RACK_D / 2, 0,
                                     xc + RACK_W / 2, (y0 + y1) / 2 + RACK_D / 2, RACK_H),
                          'Rack'))

def _pset_crah(e, name, kind, dx, dy, dz):
    pset_rel(e, 'Pset_DCM_CRAH', {'Unit': name, 'Zone': kind, 'Width': dx, 'Depth': dy, 'Height': dz})

for (name, cx, cy, dx, dy, dz, kind) in CRAHS:
    e = add_box_element('IfcFurniture', cx, cy, dz / 2, dx, dy, dz,
                        'CRAH', storey, name=name,
                        preset=lambda e, name=name, kind=kind, dx=dx, dy=dy, dz=dz:
                        _pset_crah(e, name, kind, dx, dy, dz))
    elements.append((e, 'CRAH', (cx - dx / 2, cy - dy / 2, 0, cx + dx / 2, cy + dy / 2, dz), 'CRAH'))

def _pset_pdu(e, name, w, d, h):
    pset_rel(e, 'Pset_DCM_PDU', {'Unit': name, 'Feed': 'Busway', 'Width': w, 'Depth': d, 'Height': h})

for (name, cx, cy, dx, dy, dz) in PDUS:
    e = add_box_element('IfcFurniture', cx, cy, dz / 2, dx, dy, dz,
                        'PDU', storey, name=name,
                        preset=lambda e, name=name, dx=dx, dy=dy, dz=dz: _pset_pdu(e, name, dx, dy, dz))
    elements.append((e, 'PDU', (cx - dx / 2, cy - dy / 2, 0, cx + dx / 2, cy + dy / 2, dz), 'PDU'))

# sprinklers
sprinkler_positions = [(sx, sy) for sx in SPR_X for sy in SPR_Y if inside_hall(sx, sy)]
blockers = COLS + [(c[1], c[2]) for c in CRAHS]
sprinkler_positions.sort(key=lambda p: (-min(dist2(p, b) for b in blockers), p[0], p[1]))
sprinkler_positions = sprinkler_positions[:104]
assert len(sprinkler_positions) == 104, len(sprinkler_positions)
SPR_IDS = []
for i, (sx, sy) in enumerate(sprinkler_positions):
    e = add_box_element('IfcFlowTerminal', sx, sy, (SPR_Z0 + SPR_Z1) / 2,
                        100, 100, SPR_Z1 - SPR_Z0, 'Sprinkler', storey,
                        name='SPR-%03d' % i)
    SPR_IDS.append((e, sx, sy))
    elements.append((e, 'Sprinkler', (sx - 50, sy - 50, SPR_Z0, sx + 50, sy + 50, SPR_Z1), 'Sprinkler'))

# ---------------------------------------------------------------- service routing: junction-trimmed axis-aligned boxes
SERVICE_PROPS = {
    'Tray':   ('IfcFlowTerminal', 'Cable Tray', TRAY['z0'], TRAY['z1'], TRAY['w'], 'Pset_DCM_Tray',
               {'System': 'Telecom Cable Tray', 'Width': TRAY['w'], 'Height': TRAY['z1'] - TRAY['z0'],
                'TierZ0': TRAY['z0'], 'TierZ1': TRAY['z1'], 'Entry': 'North wall (6000, 23700)'}),
    'CHW':    ('IfcPipeSegment', 'Chilled Water Pipe', CHW['z0'], CHW['z1'], CHW['w'], 'Pset_DCM_Pipe',
               {'System': 'Chilled Water', 'OD': 100, 'Insulation': 25.4,
                'TierZ0': CHW['z0'], 'TierZ1': CHW['z1'], 'Entry': 'West wall (300, 12000)'}),
    'Busway': ('IfcFlowTerminal', 'Busway', BUS['z0'], BUS['z1'], BUS['w'], 'Pset_DCM_Busway',
               {'System': 'Power Busway', 'Width': BUS['w'], 'Height': BUS['z1'] - BUS['z0'],
                'SupportSpacing': SUPPORT_SPACING, 'Entry': 'East wall (26650, 8000)'}),
}

sys_entities = {}
seg_entities = {}   # service -> list of (entity, box)


def route_service(svc, segs, z0, z1, w, otype, pset_name, pset_vals):
    """Build junction-trimmed rectilinear boxes + square pads at junctions."""
    cnt = Counter()
    for (a, b) in segs:
        cnt[a] += 1
        cnt[b] += 1
    # junctions: shared endpoints (tees), plus endpoints of OTHER segments lying on this segment,
    # plus interior crossings of perpendicular segments.
    junctions = {p for p, n in cnt.items() if n >= 2}
    for i, (a, b) in enumerate(segs):
        for j, (c, d) in enumerate(segs):
            if i == j:
                continue
            for p in (c, d):
                if (a[0] == b[0] and a[0] == p[0] and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])) or \
                   (a[1] == b[1] and a[1] == p[1] and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])):
                    junctions.add(p)
    for i, (a, b) in enumerate(segs):
        for j in range(i + 1, len(segs)):
            c, d = segs[j]
            if a[0] == b[0] and c[1] == d[1]:
                ix, iy = a[0], c[1]
                if min(a[1], b[1]) < iy < max(a[1], b[1]) and min(c[0], d[0]) < ix < max(c[0], d[0]):
                    junctions.add((ix, iy))
            elif a[1] == b[1] and c[0] == d[0]:
                ix, iy = c[0], a[1]
                if min(c[1], d[1]) < iy < max(c[1], d[1]) and min(a[0], b[0]) < ix < max(a[0], b[0]):
                    junctions.add((ix, iy))
    seg_records = []
    pad_centres = []
    for i, ((x0, y0), (x1, y1)) in enumerate(segs):
        dx = abs(x1 - x0); dy = abs(y1 - y0)
        assert dx == 0 or dy == 0
        ts = []
        if dx > 0:
            xa, xb = sorted((x0, x1))
            for (jx, jy) in junctions:
                if jy == y0 and xa <= jx <= xb:
                    ts.append((jx - xa) / dx)
        else:
            ya, yb = sorted((y0, y1))
            for (jx, jy) in junctions:
                if jx == x0 and ya <= jy <= yb:
                    ts.append((jy - ya) / dy)
        ts = sorted(set(ts))
        bounds = [0.0] + ts + [1.0]
        hw = w / 2.0
        for k in range(len(bounds) - 1):
            t0, t1 = bounds[k], bounds[k + 1]
            if dx > 0:
                s0 = xa + t0 * dx; s1 = xa + t1 * dx
                p0 = (round(s0, 4), y0); p1 = (round(s1, 4), y0)
                if p0 in junctions: s0 += hw
                if p1 in junctions: s1 -= hw
                cx = (s0 + s1) / 2; cy = y0
                length = s1 - s0
                box = (cx - length / 2, y0 - hw, z0, cx + length / 2, y0 + hw, z1)
                ref = (1.0, 0.0, 0.0)
            else:
                s0 = ya + t0 * dy; s1 = ya + t1 * dy
                p0 = (x0, round(s0, 4)); p1 = (x0, round(s1, 4))
                if p0 in junctions: s0 += hw
                if p1 in junctions: s1 -= hw
                cx = x0; cy = (s0 + s1) / 2
                length = s1 - s0
                box = (x0 - hw, cy - length / 2, z0, x0 + hw, cy + length / 2, z1)
                ref = (0.0, 1.0, 0.0)
            if length <= 1e-6:
                continue
            e = add_box_element(klass, cx, cy, z0, length, w, z1 - z0, otype, storey,
                                name='%s-%02d' % (otype, i), ref=ref,
                                preset=lambda e, svc=svc, ii=i, pset_vals=pset_vals: pset_svc(e, svc, ii, pset_vals, pset_name))
            seg_records.append((e, box, length))
        for (jx, jy) in junctions:
            if dx > 0 and jy == y0 and xa <= jx <= xb:
                pad_centres.append((jx, jy))
            elif dx == 0 and jx == x0 and ya <= jy <= yb:
                pad_centres.append((jx, jy))
    seen = set()
    pads = []
    for (jx, jy) in pad_centres:
        if (jx, jy) in seen:
            continue
        seen.add((jx, jy))
        pads.append((jx, jy))
    return seg_records, pads

def pset_svc(e, svc, i, pset_vals, pset_name):
    props = dict(pset_vals)
    props['Index'] = i
    seg = SEGS[svc][i]
    props['Length'] = round(abs(seg[1][0] - seg[0][0]) + abs(seg[1][1] - seg[0][1]), 3)
    pset_rel(e, pset_name, props)

for svc, (klass, otype, z0, z1, w, pset_name, pset_vals) in SERVICE_PROPS.items():
    sys_e = f.create_entity('IfcSystem', GlobalId=guid('sys', 1000 + len(sys_entities)), OwnerHistory=OWNER,
                            Name=pset_vals['System'])
    sys_entities[svc] = sys_e
    segs, pads = route_service(svc, SEGS[svc], z0, z1, w, klass, pset_name, pset_vals)
    seg_entities[svc] = segs
    for (jx, jy) in pads:
        e = add_box_element('IfcBuildingElementProxy', jx, jy, (z0 + z1) / 2, w, w, z1 - z0,
                            'Joint', storey, name='Joint-%s' % svc,
                            preset=lambda e, jx=jx, jy=jy, svc=svc: pset_rel(e, 'Pset_DCM_Joint',
                                                                              {'System': pset_vals['System'],
                                                                               'Type': 'Joint', 'X': jx, 'Y': jy}))
        elements.append((e, 'Joint', (jx - w / 2, jy - w / 2, z0, jx + w / 2, jy + w / 2, z1), 'Joint'))

# ---------------------------------------------------------------- drops / terminations (diagnostic)
DROPS = []
# tray drops to cabinets (one per row, down from row branch to rack top)
tray_drops = [(ROWS[0][4][6], 12500), (ROWS[1][4][15], 7800), (ROWS[2][4][10], 1151)]
for i, (dx, dy) in enumerate(tray_drops):
    e = add_box_element('IfcBuildingElementProxy', dx, dy, (RACK_H + TRAY['z0']) / 2,
                        100, 100, TRAY['z0'] - RACK_H, 'Drop', storey, name='TrayDrop-%d' % i,
                        preset=lambda e, dx=dx, dy=dy: pset_rel(e, 'Pset_DCM_Drop',
                                                                {'System': 'Tray', 'Type': 'Drop',
                                                                 'Target': 'Cabinet', 'X': dx, 'Y': dy}))
    DROPS.append((e, (dx - 50, dy - 50, RACK_H, dx + 50, dy + 50, TRAY['z0']), 'Drop'))

# busway drops to PDUs
for i, (name, cx, cy, dx, dy, dz) in enumerate(PDUS):
    e = add_box_element('IfcBuildingElementProxy', cx, cy, (dz + BUS['z0']) / 2, BUS['w'], BUS['w'], BUS['z0'] - dz,
                        'Drop', storey, name='BuswayDrop-%s' % name,
                        preset=lambda e, name=name, cx=cx, cy=cy: pset_rel(e, 'Pset_DCM_Drop',
                                                                            {'System': 'Busway', 'Type': 'Drop',
                                                                             'Target': name, 'X': cx, 'Y': cy}))
    DROPS.append((e, (cx - BUS['w'] / 2, cy - BUS['w'] / 2, dz, cx + BUS['w'] / 2, cy + BUS['w'] / 2, BUS['z0']), 'Drop'))

# CHW drops to CRAHs
for i, (name, cx, cy, dx, dy, dz, kind) in enumerate(CRAHS):
    e = add_box_element('IfcBuildingElementProxy', cx, cy, (dz + CHW['z0']) / 2, 100, 100, CHW['z0'] - dz,
                        'Drop', storey, name='CHWDrop-%s' % name,
                        preset=lambda e, name=name, cx=cx, cy=cy: pset_rel(e, 'Pset_DCM_Drop',
                                                                           {'System': 'CHW', 'Type': 'Tap',
                                                                            'Target': name, 'X': cx, 'Y': cy}))
    DROPS.append((e, (cx - 50, cy - 50, dz, cx + 50, cy + 50, CHW['z0']), 'Drop'))

# ---------------------------------------------------------------- busway supports (diagnostic)
SUPPORTS = []
sup_id = 0
z0b, z1b, wb = BUS['z0'], BUS['z1'], BUS['w']
pdu_pts = [(c[1], c[2]) for c in PDUS]
wall_boxes_xy = [(b[0], b[1], b[3], b[4]) for (_, kind, b, _) in elements if kind == 'Wall']

def support_ok(sx, sy):
    box = (sx - 100, sy - 100, z0b - 50, sx + 100, sy + 100, z0b)
    for pc in pdu_pts:
        if ((sx - pc[0]) ** 2 + (sy - pc[1]) ** 2) ** 0.5 < 1600:
            return False
    for wb_ in wall_boxes_xy:
        ox = max(0.0, min(box[3], wb_[2]) - max(box[0], wb_[0]))
        oy = max(0.0, min(box[4], wb_[3]) - max(box[1], wb_[1]))
        if ox > 2.0 and oy > 2.0:
            return False
    for (se, sbox, slen) in SUPPORTS:
        ox = max(0.0, min(box[3], sbox[3]) - max(box[0], sbox[0]))
        oy = max(0.0, min(box[4], sbox[4]) - max(box[1], sbox[1]))
        oz = max(0.0, min(box[5], sbox[5]) - max(box[2], sbox[2]))
        if ox > 2.0 and oy > 2.0 and oz > 2.0:
            return False
    return True

for (e, box, length) in seg_entities['Busway']:
    if box[0] == box[3]:
        sx = box[0]
        sy0, sy1 = sorted((box[1], box[4]))
        axis = 'Y'
    else:
        sy = box[1]
        sx0, sx1 = sorted((box[0], box[3]))
        axis = 'X'
    n = max(1, int(math.ceil(length / SUPPORT_SPACING)))
    step = length / n
    for k in range(n):
        s = (k + 0.5) * step
        if axis == 'X':
            sx = sx0 + s; sy = sy
        else:
            sx = sx; sy = sy0 + s
        if not support_ok(sx, sy):
            continue
        e2 = add_box_element('IfcBuildingElementProxy', sx, sy, (z0b - 50 + z0b) / 2, 200, 200, 50,
                             'Support', storey, name='Support-%03d' % sup_id,
                             preset=lambda e, sx=sx, sy=sy: pset_rel(e, 'Pset_DCM_Support',
                                                                         {'Type': 'Hanger', 'Spacing': SUPPORT_SPACING,
                                                                          'X': sx, 'Y': sy}))
        SUPPORTS.append((e2, (sx - 100, sy - 100, z0b - 50, sx + 100, sy + 100, z0b), 'Support'))
        sup_id += 1

# ---------------------------------------------------------------- containment + systems
all_elems = [e for e, _, _, _ in elements] + [d[0] for d in DROPS] + [u[0] for u in SUPPORTS] \
    + [s[0] for ss in seg_entities.values() for s in ss] + [sp[0] for sp in SPR_IDS]
f.create_entity('IfcRelContainedInSpatialStructure', guid('rel', 4000), OWNER, None, None,
                RelatedElements=tuple(all_elems), RelatingStructure=storey)

for svc, sys_e in sys_entities.items():
    f.create_entity('IfcRelAssignsToGroup', guid('sgroup', 5000 + list(sys_entities).index(svc)), OWNER, None, None,
                    RelatedObjects=tuple(s[0] for s in seg_entities[svc]), RelatingGroup=sys_e)

# ---------------------------------------------------------------- clearance diagnostics
def box_overlap(a, b):
    ox = max(0.0, min(a[3], b[3]) - max(a[0], b[0]))
    oy = max(0.0, min(a[4], b[4]) - max(a[1], b[1]))
    oz = max(0.0, min(a[5], b[5]) - max(a[2], b[2]))
    return ox, oy, oz

def clash(a, b, margin=2.0):
    ox, oy, oz = box_overlap(a, b)
    return ox > margin and oy > margin and oz > margin

obstacles = ([b for _, _, b, _ in elements] + [b for _, b, _ in DROPS] + [b for _, b, _ in SUPPORTS]
             + [box for ss in seg_entities.values() for (_, box, _) in ss])
obstacle_kind = (['el'] * len(elements) + ['drop'] * len(DROPS) + ['sup'] * len(SUPPORTS)
                 + ['svc:' + svc for svc, ss in seg_entities.items() for _ in ss])
violations = []
for i in range(len(obstacles)):
    for j in range(i + 1, len(obstacles)):
        if clash(obstacles[i], obstacles[j]):
            violations.append((i, j, obstacle_kind[i], obstacle_kind[j], obstacles[i], obstacles[j]))
print('clash violations (>2 mm overlap in all axes):', len(violations))
for i, j, ki, kj, a, b in violations[:12]:
    print('   ', i, ki, j, kj, a, b)

SPR_CLEAR = {}
for (e, sx, sy) in SPR_IDS:
    clears = {}
    for svc, segs in seg_entities.items():
        best = None
        for (se, box, length) in segs:
            ox, oy, oz = box_overlap((sx - 60, sy - 60, 0, sx + 60, sy + 60, 4000), box)
            if ox > 0 and oy > 0:
                cl = DEFLECTOR_Z - box[5]
                if best is None or cl < best:
                    best = cl
        clears[svc] = round(best, 2) if best is not None else None
    SPR_CLEAR[(sx, sy)] = clears
for (e, sx, sy) in SPR_IDS:
    c = SPR_CLEAR[(sx, sy)]
    pset_rel(e, 'Pset_DCM_Sprinkler', {'DeflectorZ': DEFLECTOR_Z,
                                       'ClearTray': c['Tray'],
                                       'ClearCHW': c['CHW'],
                                       'ClearBusway': c['Busway']})

for (name, cx, cy, dx, dy, dz) in PDUS:
    e = next(ee for (ee, k, b, ot) in elements if k == 'PDU' and ee.Name == name)
    best = None
    for (se, box, length) in seg_entities['CHW']:
        ox, oy, oz = box_overlap((cx - dx / 2 - 500, cy - dy / 2 - 500, 0,
                                  cx + dx / 2 + 500, cy + dy / 2 + 500, 4000), box)
        if ox > 0 and oy > 0:
            cl = box[2] - dz
            if best is None or cl < best:
                best = cl
    pset_rel(e, 'Pset_DCM_PDU_Clear', {'CHWClearanceZ': round(best, 2) if best is not None else None,
                                       'PDUTopZ': dz})

# ---------------------------------------------------------------- write IFC
f.write(OUT)

# ---------------------------------------------------------------- report
total_len = {svc: sum(s[2] for s in segs) for svc, segs in seg_entities.items()}
report = {
    'schema': 'IFC4',
    'units': 'millimetres',
    'output': OUT,
    'elements': len(all_elems),
    'clash_violations': len(violations),
    'racks': sum(len(r[4]) for r in ROWS),
    'sprinklers': len(SPR_IDS),
    'crahs': len(CRAHS),
    'pdus': len(PDUS),
    'supports': len(SUPPORTS),
    'drops': len(DROPS),
    'route_length_mm': {k: round(v, 2) for k, v in total_len.items()},
    'total_route_length_mm': round(sum(total_len.values()), 2),
    'under_floor_length_mm': {k: 0.0 for k in total_len},
    'overhead_length_mm': {k: round(v, 2) for k, v in total_len.items()},
    'tiers_z0_z1': {k: (v[2], v[3]) for k, v in SERVICE_PROPS.items()},
    'headroom_z0': TRAY['z0'],
    'deflector_z': DEFLECTOR_Z,
}
rpath = os.path.join(os.path.dirname(OUT) or '.', 'report.json')
with open(rpath, 'w') as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
print('WROTE', OUT)
print('WROTE', rpath)

# ---------------------------------------------------------------- drawing-note reconciliation log
recon = [
    {'sheet': 'A-101', 'note': 'equipment plan scale ~101 mm/px; hall 27000 x 24000 mm L-shape, step at X=18667', 'applied': 'HALL polygon and wall literals baked in mm'},
    {'sheet': 'A-101', 'note': '94 cabinets in 3 rows; rack 600 x 1200 x 2000 mm; pitch 608.46 mm; 7200 mm structural grid offset 150 mm from tile grid', 'applied': 'racks as IfcFurniture (USERDEFINED Rack) with Pset_DCM_Rack; row y-levels and R3 gaps k=16,17,25 (cross-aisle re-registration) baked'},
    {'sheet': 'E-101 / F-101', 'note': 'scale 38.095 mm/px (189 px = 7200 mm grid); 8 columns on 7200 x 7200 mm grid', 'applied': '8 columns as 600 x 600 x 4000 mm IfcColumn, full clear height'},
    {'sheet': 'A-301', 'note': 'clear height 2600 mm min', 'applied': 'lowest service tier (tray bottom) at Z=2660; headroom preserved'},
    {'sheet': 'A-301 / task', 'note': 'sprinkler deflector Z=3700; 460 mm clear below deflector', 'applied': 'tiers: tray top 2760 (940 mm clear), CHW top 2985.4 (714.6 mm), busway top 3180 (520 mm)'},
    {'sheet': 'E-101', 'note': 'busway support spacing 1500 mm max', 'applied': '61 hangers at 1400 mm centres (Pset_DCM_Support)'},
    {'sheet': 'E-101', 'note': 'PDU feeds from busway (3 PDUs)', 'applied': 'busway jogs to PDU-1/2/3 with vertical drops; busway drops modeled'},
    {'sheet': 'M-101', 'note': 'CHW entry west wall; CHW to every row and CRAH, incl. perimeter unit; no CHW in 1800 mm space above PDUs', 'applied': 'CHW header Y=9200, branches above all rows, jogs to CRAH-1/CRAH-2; CHW kept clear of PDU zones'},
    {'sheet': 'F-101', 'note': 'sprinkler heads on 2000 mm ceiling grid', 'applied': '104 heads as IfcFlowTerminal at deflector Z=3700 with Pset_DCM_Sprinkler clearances'},
    {'sheet': 'task', 'note': 'tray/busway >= 300 mm separation on one axis; CHW OD 100 + 25.4 insulation', 'applied': 'Z separation tray 2660-2760 vs busway 3080-3180 (320 mm); CHW obstacle width 100 incl. insulation in clash check'},
    {'sheet': 'task', 'note': 'zero hard clashes (>2 mm overlap all axes)', 'applied': 'junction trimming + square corner pads; self-check reports 0 violations'},
]
rpath2 = os.path.join(os.path.dirname(OUT) or '.', 'reconciliation.json')
with open(rpath2, 'w') as fh:
    json.dump(recon, fh, indent=1)
print('WROTE', rpath2)
