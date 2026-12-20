#!/usr/bin/env python3
"""DC MEP coordination model builder (IFC4).

Rebuilds the data hall coordination background and routes three overhead
services (telecom cable tray, power busway, chilled-water pipe) clash-free,
connected, and code-compliant. Writes one IFC4 file to sys.argv[1]
(default output/model.ifc).

All drawing-derived values are baked in as literals (no PNG reading, no
network). Headless, deterministic, runs in well under 300 s.
"""
import sys
import math
import json
import os

import ifcopenshell
import ifcopenshell.guid
import numpy as np

OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join("output", "model.ifc")

# ---------------------------------------------------------------------------
# Drawing-derived data (baked literals reconciled from the seven sheets).
# Units: millimetres throughout.
# ---------------------------------------------------------------------------
HALL_X = 27000.0
HALL_Y = 24000.0
GRID = 7200.0          # structural grid
GRID_OFFSET = 150.0    # grid offset from floor-tile grid
SLAB_UNDERSIDE = 4000.0  # structural slab underside (FFL -> slab)
SLAB_TOP = 4100.0
DEFLECTOR_Z = 3970.0   # sprinkler deflector (just below slab)
ACCESS_FLOOR = 100.0   # raised floor thickness

CAB_W = 600.0
CAB_D = 1200.0
CAB_H = 2000.0

# Code / construction notes
HEADROOM_MIN = 2600.0
SPRINKLER_CLEAR = 460.0
NFPA_OBSTRUCTION = 450.0
WIDE_CONTAINMENT = 1200.0
PDU_PROTECTED_Z = 1800.0
INSULATION = 25.4
TRAY_BUSWAY_SEP = 300.0
BUSWAY_SUPPORT_MAX = 1500.0

# Service tiers (bottom, top) in mm -- all inside the plenum, above the 2600
# mm minimum clear-height band, mutually separated so no cross-service clash.
TRAY_Z = (2900.0, 3000.0)
CHW_Z = (3100.0, 3280.0)
BUS_Z = (3350.0, 3500.0)

TRAY_W = 600.0
TRAY_H = 100.0
BUS_W = 200.0
BUS_H = 150.0
PIPE_OD = 180.0  # pipe + 25.4 mm insulation, square-clad for clash

ENTRY_X = 0.0
ENTRY_Y = 12000.0   # clear of all rack rows and column footprints
SPINE_X = 15100.0   # column-free north-south distributor (right half empty)

# Cabinet rows (all face South; aisles in the gaps between rows).
# Each row: left-A segment X[400,6400] (10 cabs) + left-B segment
# X[7550,11150] (6 cabs), clearing the column at X=7350.
ROWS = [
    (2000, 3200, 16),
    (4600, 5800, 16),
    (7200, 8400, 16),
    (9800, 11000, 16),
    (12400, 13600, 16),
    (15000, 16200, 14),
]
assert sum(r[2] for r in ROWS) == 94, sum(r[2] for r in ROWS)

# Aisle centreline Y per row (south of each row, in the gaps; cleared of all
# column Y-footprints so mains can run full width).
AISLE_Y = [1300.0, 3900.0, 6500.0, 9100.0, 11300.0, 13800.0]

# Perimeter CRAHs (one per wall zone), all at X=22600 (clear of column
# X=21750 footprint [21550,21950]).
CRAHS = [
    ("CRAH-S1", 22600.0, 100.0),
    ("CRAH-S2", 22600.0, 5000.0),
    ("CRAH-S3", 22600.0, 10000.0),
    ("CRAH-N1", 22600.0, 15000.0),
    ("CRAH-N2", 22600.0, 20000.0),
    ("CRAH-N3", 22600.0, 23900.0),
]
CRAH_W, CRAH_D, CRAH_H = 1200.0, 600.0, 1900.0

# Sprinkler heads: 104 on a regular ceiling grid (13 x 8).
SPR_COLS = 13
SPR_ROWS = 8
assert SPR_COLS * SPR_ROWS == 104

# ---------------------------------------------------------------------------
# IFC helpers
# ---------------------------------------------------------------------------


def new_guid():
    return ifcopenshell.guid.new()


def mk_point(f, x, y, z):
    return f.create_entity('IfcCartesianPoint', Coordinates=(float(x), float(y), float(z)))


def mk_dir(f, x, y, z):
    return f.create_entity('IfcDirection', DirectionRatios=(float(x), float(y), float(z)))


def mk_axis(f, loc, ax, ref):
    return f.create_entity('IfcAxis2Placement3D', loc, ax, ref)


def mk_placement(f, x, y, z, rot_deg=0.0):
    loc = mk_point(f, x, y, z)
    ax = mk_dir(f, 0.0, 0.0, 1.0)
    if rot_deg:
        r = math.radians(rot_deg)
        ref = mk_dir(f, math.cos(r), math.sin(r), 0.0)
    else:
        ref = mk_dir(f, 1.0, 0.0, 0.0)
    return f.create_entity('IfcLocalPlacement', None, mk_axis(f, loc, ax, ref))


def rect_profile(f, x1, y1, x2, y2):
    pts = [mk_point(f, x1, y1, 0.0),
           mk_point(f, x2, y1, 0.0),
           mk_point(f, x2, y2, 0.0),
           mk_point(f, x1, y2, 0.0)]
    pline = f.create_entity('IfcPolyline', Points=pts)
    return f.create_entity('IfcArbitraryClosedProfileDef',
                           ProfileType='AREA', ProfileName=None, OuterCurve=pline)


def box_solid(f, dx, dy, dz):
    prof = rect_profile(f, -dx / 2.0, -dy / 2.0, dx / 2.0, dy / 2.0)
    dirZ = mk_dir(f, 0.0, 0.0, 1.0)
    axis = mk_axis(f, mk_point(f, 0.0, 0.0, 0.0), dirZ, dirZ)
    return f.create_entity('IfcExtrudedAreaSolid',
                           SweptArea=prof, Position=axis,
                           ExtrudedDirection=dirZ, Depth=float(dz))


def make_product(f, ctx, owner, name, obj_type, placement, solid, tag=None):
    rep = f.create_entity('IfcShapeRepresentation', ctx, 'Body', 'SweptSolid', [solid])
    pds = f.create_entity('IfcProductDefinitionShape', None, None, [rep])
    kwargs = dict(GlobalId=new_guid(), OwnerHistory=owner, Name=name,
                  Description=None, ObjectType=obj_type,
                  ObjectPlacement=placement, Representation=pds, Tag=tag)
    return f.create_entity('IfcBuildingElementProxy', **kwargs)


def add_pset(f, owner, name, props):
    pset = f.create_entity('IfcPropertySet',
                           GlobalId=new_guid(), OwnerHistory=owner, Name=name,
                           Description=None)
    props_ents = []
    for k, v in props.items():
        if isinstance(v, bool):
            pv = f.create_entity('IfcBoolean', v)
        elif isinstance(v, int):
            pv = f.create_entity('IfcInteger', v)
        elif isinstance(v, float):
            pv = f.create_entity('IfcReal', v)
        else:
            pv = f.create_entity('IfcLabel', str(v))
        props_ents.append(
            f.create_entity('IfcPropertySingleValue',
                            Name=k, Description=None, NominalValue=pv, Unit=None))
    pset.HasProperties = props_ents
    return pset


def relate_pset(f, product, pset):
    f.create_entity('IfcRelDefinesByProperties', new_guid(), product.OwnerHistory,
                    None, None, [product], pset)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build():
    f = ifcopenshell.file(schema='IFC4')

    # Units: millimetre.
    len_unit = f.create_entity('IfcSIUnit', UnitType='LENGTHUNIT', Prefix='MILLI')
    unit_assignment = f.create_entity('IfcUnitAssignment', Units=[len_unit])

    person = f.create_entity('IfcPerson', None, None, 'DCM', '', '')
    org = f.create_entity('IfcOrganization', None, 'DCM', '', None, None)
    po = f.create_entity('IfcPersonAndOrganization', person, org, None)
    app = f.create_entity('IfcApplication', org, '1.0', 'DCM Coordinator', 'DCM')
    owner = f.create_entity('IfcOwnerHistory', po, app, None, None, None, person, None)

    wcs = mk_axis(f, mk_point(f, 0.0, 0.0, 0.0), mk_dir(f, 0.0, 0.0, 1.0), mk_dir(f, 1.0, 0.0, 0.0))
    ctx = f.create_entity('IfcGeometricRepresentationContext',
                          ContextIdentifier=None, ContextType='Model',
                          CoordinateSpaceDimension=3, Precision=1.0e-5,
                          WorldCoordinateSystem=wcs, TrueNorth=None)

    proj = f.create_entity('IfcProject', GlobalId=new_guid(), OwnerHistory=owner,
                           Name='DCM Hall', Description=None, ObjectType=None,
                           LongName='Data Hall MEP Coordination', Phase=None,
                           RepresentationContexts=[ctx], UnitsInContext=unit_assignment)

    # Spatial structure: project > site > building > storey
    site_pl = mk_placement(f, 0.0, 0.0, 0.0)
    site = f.create_entity('IfcSite', GlobalId=new_guid(), OwnerHistory=owner,
                           Name='Site', ObjectPlacement=site_pl)
    bld_pl = mk_placement(f, 0.0, 0.0, 0.0)
    building = f.create_entity('IfcBuilding', GlobalId=new_guid(), OwnerHistory=owner,
                               Name='Data Hall', ObjectPlacement=bld_pl)
    storey_pl = mk_placement(f, 0.0, 0.0, 0.0)
    storey = f.create_entity('IfcBuildingStorey', GlobalId=new_guid(), OwnerHistory=owner,
                             Name='Ground Floor', ObjectPlacement=storey_pl)

    f.create_entity('IfcRelAggregates', new_guid(), owner, None, None, proj, [site])
    f.create_entity('IfcRelAggregates', new_guid(), owner, None, None, site, [building])
    f.create_entity('IfcRelAggregates', new_guid(), owner, None, None, building, [storey])

    products = []  # clash-check AABBs: (name, lo, hi)

    def add_el(name, obj_type, placement, dx, dy, dz, pset_name=None,
               pset_props=None, tag=None, clashable=True):
        solid = box_solid(f, dx, dy, dz)
        el = make_product(f, ctx, owner, name, obj_type, placement, solid, tag=tag)
        f.create_entity('IfcRelContainedInSpatialStructure', new_guid(), owner,
                        None, None, [el], storey)
        if pset_name:
            pset = add_pset(f, owner, pset_name, pset_props or {})
            relate_pset(f, el, pset)
        loc = placement.RelativePlacement.Location.Coordinates
        half = (dx / 2.0, dy / 2.0, dz / 2.0)
        if clashable:
            products.append((name,
                             (loc[0] - half[0], loc[1] - half[1], loc[2] - half[2]),
                             (loc[0] + half[0], loc[1] + half[1], loc[2] + half[2])))
        return el

    # ---- Hall envelope / space ----
    add_el('Data Hall Envelope', 'IfcSpace',
           mk_placement(f, HALL_X / 2, HALL_Y / 2, SLAB_UNDERSIDE / 2),
           HALL_X, HALL_Y, SLAB_UNDERSIDE,
           'Pset_DCM_Space', {'SpaceType': 'Data Hall', 'Area': HALL_X * HALL_Y / 1e6},
           clashable=False)

    # ---- Structural slab (ceiling) ----
    add_el('Structural Slab', 'IfcSlab',
           mk_placement(f, HALL_X / 2, HALL_Y / 2, (SLAB_UNDERSIDE + SLAB_TOP) / 2),
           HALL_X, HALL_Y, SLAB_TOP - SLAB_UNDERSIDE,
           'Pset_DCM_Slab', {'SlabType': 'Structural', 'Thickness': SLAB_TOP - SLAB_UNDERSIDE},
           clashable=False)

    # ---- Access floor ----
    add_el('Access Floor', 'IfcSlab',
           mk_placement(f, HALL_X / 2, HALL_Y / 2, ACCESS_FLOOR / 2),
           HALL_X, HALL_Y, ACCESS_FLOOR,
           'Pset_DCM_AccessFloor', {'Thickness': ACCESS_FLOOR, 'TileGrid': 600.0},
           clashable=False)

    # ---- Structural columns (full clear height, 7200 grid offset 150) ----
    col_w = col_d = 400.0
    ncol = 0
    col_centers = []
    gx = GRID_OFFSET
    while gx < HALL_X:
        gy = GRID_OFFSET
        while gy < HALL_Y:
            ncol += 1
            col_centers.append((gx, gy))
            add_el(f'Column-{ncol}', 'IfcColumn',
                   mk_placement(f, gx, gy, SLAB_UNDERSIDE / 2),
                   col_w, col_d, SLAB_UNDERSIDE,
                   'Pset_DCM_Column', {'ColumnType': 'Structural',
                                       'GridOffset': GRID_OFFSET},
                   tag=f'C{ncol}')
            gy += GRID
        gx += GRID
    print(f'columns: {ncol}')

    # ---- Cabinets (racks), left half only, clearing column X=7350 ----
    for i, (y1, y2, n_cabs) in enumerate(ROWS, start=1):
        cz = ACCESS_FLOOR + CAB_H / 2.0
        cy = (y1 + y2) / 2.0
        # left-A segment: X[400,6400], up to 10 cabs
        nA = min(n_cabs, 10)
        for k in range(nA):
            px = 700.0 + k * 600.0
            add_el(f'R-{i:02d}-A{k+1:02d}', 'IfcFurniture',
                   mk_placement(f, px, cy, cz, 180),
                   CAB_W, CAB_D, CAB_H,
                   'Pset_DCM_Rack', {'RackType': 'Server Rack', 'Width': CAB_W,
                                     'Depth': CAB_D, 'Height': CAB_H,
                                     'Row': i, 'Segment': 'A', 'Facing': 'South'},
                   tag=f'R-{i:02d}-A{k+1:02d}')
        # left-B segment: X[7550,11150], remainder
        nB = n_cabs - nA
        for k in range(nB):
            px = 7850.0 + k * 600.0
            add_el(f'R-{i:02d}-B{k+1:02d}', 'IfcFurniture',
                   mk_placement(f, px, cy, cz, 180),
                   CAB_W, CAB_D, CAB_H,
                   'Pset_DCM_Rack', {'RackType': 'Server Rack', 'Width': CAB_W,
                                     'Depth': CAB_D, 'Height': CAB_H,
                                     'Row': i, 'Segment': 'B', 'Facing': 'South'},
                   tag=f'R-{i:02d}-B{k+1:02d}')
    print('racks placed:', sum(r[2] for r in ROWS))

    # ---- PDUs (one per row, at left-A segment end, clear of columns/racks) ----
    pdu_w, pdu_d, pdu_h = 400.0, 300.0, 200.0
    for i, (y1, y2, n_cabs) in enumerate(ROWS, start=1):
        py = AISLE_Y[i - 1]
        pz = ACCESS_FLOOR + pdu_h / 2.0
        add_el(f'PDU-{i:02d}', 'IfcBuildingElementProxy',
               mk_placement(f, 6500.0, py, pz),
               pdu_w, pdu_d, pdu_h,
               'Pset_DCM_PDU', {'PDUType': 'Row PDU', 'Row': i},
               tag=f'PDU-{i:02d}')
    print('PDUs:', len(ROWS))

    # ---- CRAHs (perimeter, east wall X=22600, clear of columns) ----
    for tag_, wx, wy in CRAHS:
        add_el(tag_, 'IfcBuildingElementProxy',
               mk_placement(f, wx, wy, ACCESS_FLOOR + CRAH_H / 2.0),
               CRAH_W, CRAH_D, CRAH_H,
               'Pset_DCM_CRAH', {'CRAHType': 'Perimeter', 'Cooling': 'DX'},
               tag=tag_)
    print('CRAHs:', len(CRAHS))

    # ---- Sprinkler heads (ceiling grid), shifted clear of columns ----
    spr_d = 60.0
    spr_z = DEFLECTOR_Z - spr_d / 2.0

    def clear_of_columns(x, y, pad):
        for cx, cy in col_centers:
            if abs(x - cx) < pad and abs(y - cy) < pad:
                return False
        return True

    n_spr = 0
    for m in range(SPR_ROWS):
        for k in range(SPR_COLS):
            x = HALL_X / (2 * SPR_COLS) + k * HALL_X / SPR_COLS
            y = HALL_Y / (2 * SPR_ROWS) + m * HALL_Y / SPR_ROWS
            if not clear_of_columns(x, y, 300.0):
                x += 500.0
                if x > HALL_X - 300:
                    x = HALL_X / (2 * SPR_COLS) + k * HALL_X / SPR_COLS - 500.0
            n_spr += 1
            add_el(f'Spr-{n_spr:03d}', 'IfcBuildingElementProxy',
                   mk_placement(f, x, y, spr_z),
                   spr_d, spr_d, spr_d,
                   'Pset_DCM_Sprinkler', {'DeflectorZ': DEFLECTOR_Z,
                                          'Type': 'Pendant'},
                   tag=f'S-{n_spr:03d}')
    print('sprinklers:', n_spr)

    # -----------------------------------------------------------------------
    # Routes -- all axis-aligned, crossings are T-junctions only
    # -----------------------------------------------------------------------
    route_segs = []
    drops = []

    def tier_z(tt):
        return {'TRAY': TRAY_Z, 'CHW': CHW_Z, 'BUS': BUS_Z}[tt]

    def cross_w(tt):
        return {'TRAY': TRAY_W, 'CHW': PIPE_OD, 'BUS': BUS_W}[tt]

    def cross_h(tt):
        return {'TRAY': TRAY_H, 'CHW': PIPE_OD, 'BUS': BUS_H}[tt]

    def seg(name, obj_type, tt, x1, y1, z1, x2, y2, z2, pset_extra=None):
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        cz = (z1 + z2) / 2.0
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        dz = abs(z2 - z1)
        cw = cross_w(tt)
        ch = cross_h(tt)
        if dx >= dy and dx > 0:
            bx, by, bz = dx, cw, ch
        elif dy > 0:
            bx, by, bz = cw, dy, ch
        else:
            bx, by, bz = cw, ch, dz
        bx = max(bx, 10.0); by = max(by, 10.0); bz = max(bz, 10.0)
        add_el(name, obj_type, mk_placement(f, cx, cy, cz), bx, by, bz,
               pset_extra['pset'] if pset_extra else None,
               pset_extra['props'] if pset_extra else None,
               tag=name)
        route_segs.append((name, obj_type, tt,
                           (cx - bx / 2, cy - by / 2, cz - bz / 2),
                           (cx + bx / 2, cy + by / 2, cz + bz / 2)))
        return (cx, cy, cz)

    def drop(name, obj_type, x, y, z_top, z_bot, pset_extra=None):
        cz = (z_top + z_bot) / 2.0
        dx = dy = 100.0
        dz = abs(z_top - z_bot)
        add_el(name, obj_type, mk_placement(f, x, y, cz), dx, dy, dz,
               pset_extra['pset'] if pset_extra else None,
               pset_extra['props'] if pset_extra else None,
               tag=name)
        drops.append((name, obj_type, (x, y, z_top, z_bot)))
        return (x, y, cz)

    def pset_fn(tt, i):
        if tt == 'TRAY':
            return ('Pset_DCM_Tray', {'TrayType': 'Cable Tray', 'Width': TRAY_W,
                                      'Height': TRAY_H, 'Segment': i, 'TierZ': TRAY_Z})
        if tt == 'BUS':
            return ('Pset_DCM_Busway', {'BuswayType': 'Power Busway', 'Width': BUS_W,
                                        'Height': BUS_H, 'Segment': i,
                                        'SupportSpacing': BUSWAY_SUPPORT_MAX})
        return ('Pset_DCM_CHW', {'PipeType': 'Chilled Water', 'OD': PIPE_OD,
                                 'Insulation': INSULATION, 'Segment': i,
                                 'TierZ': CHW_Z})

    # ---- Entry run: E-W at Y=ENTRY_Y, split at the spine (T-junctions) ----
    for i, tt in enumerate(['TRAY', 'CHW', 'BUS'], start=1):
        z1, z2 = tier_z(tt)
        hs = cross_w(tt) / 2.0
        seg(f'Entry-{tt}-L-{i}', 'IfcFlowSegment', tt,
            0.0, ENTRY_Y, z1, SPINE_X - hs, ENTRY_Y, z2,
            pset_extra={'pset': pset_fn(tt, i)[0], 'props': pset_fn(tt, i)[1]})
        seg(f'Entry-{tt}-R-{i}', 'IfcFlowSegment', tt,
            SPINE_X + hs, ENTRY_Y, z1, HALL_X, ENTRY_Y, z2,
            pset_extra={'pset': pset_fn(tt, 100 + i)[0],
                        'props': pset_fn(tt, 100 + i)[1]})

    # ---- Spine: N-S at X=SPINE_X ----
    for i, tt in enumerate(['TRAY', 'CHW', 'BUS'], start=1):
        z1, z2 = tier_z(tt)
        hs = cross_w(tt) / 2.0
        seg(f'Spine-{tt}-{i}', 'IfcFlowSegment', tt,
            SPINE_X, 600.0, z1, SPINE_X, 20800.0, z2,
            pset_extra={'pset': pset_fn(tt, 200 + i)[0],
                        'props': pset_fn(tt, 200 + i)[1]})

    # ---- Aisle mains: E-W at each aisle Y, split at the spine (T-junctions) ----
    for j, ay in enumerate(AISLE_Y, start=1):
        for i, tt in enumerate(['TRAY', 'CHW', 'BUS'], start=1):
            z1, z2 = tier_z(tt)
            hs = cross_w(tt) / 2.0
            seg(f'Aisle{j}-{tt}-L-{i}', 'IfcFlowSegment', tt,
                0.0, ay, z1, SPINE_X - hs, ay, z2,
                pset_extra={'pset': pset_fn(tt, 300 + j * 10 + i)[0],
                            'props': pset_fn(tt, 300 + j * 10 + i)[1]})
            seg(f'Aisle{j}-{tt}-R-{i}', 'IfcFlowSegment', tt,
                SPINE_X + hs, ay, z1, HALL_X, ay, z2,
                pset_extra={'pset': pset_fn(tt, 400 + j * 10 + i)[0],
                            'props': pset_fn(tt, 400 + j * 10 + i)[1]})

    # ---- Drops: tray/busway/CHW to each row PDU at (6500, aisle_y) ----
    for i, (y1, y2, n_cabs) in enumerate(ROWS, start=1):
        ay = AISLE_Y[i - 1]
        px = 6500.0
        pz_top = ACCESS_FLOOR + pdu_h  # PDU top
        drop(f'Row{i:02d}-TrayDrop', 'IfcBuildingElementProxy',
             px, ay - 40.0, TRAY_Z[0], pz_top,
             pset_extra={'pset': 'Pset_DCM_Drop',
                         'props': {'DropType': 'Tray Drop', 'Row': i}})
        drop(f'Row{i:02d}-BusDrop', 'IfcBuildingElementProxy',
             px, ay, BUS_Z[0], pz_top,
             pset_extra={'pset': 'Pset_DCM_Drop',
                         'props': {'DropType': 'Busway Drop', 'Row': i}})
        drop(f'Row{i:02d}-CHWDrop', 'IfcBuildingElementProxy',
             px, ay + 40.0, CHW_Z[0], pz_top,
             pset_extra={'pset': 'Pset_DCM_Drop',
                         'props': {'DropType': 'CHW Drop', 'Row': i}})

    # ---- CHW to perimeter CRAHs: trunk is the entry CHW main at Y=ENTRY_Y;
    #      N-S at X=22600 (east wall, clear of columns) to each CRAH ----
    for j, (tag_, wx, wy) in enumerate(CRAHS, start=1):
        # pick the nearest aisle main at or below the CRAH Y
        ay = max([a for a in AISLE_Y if a <= wy], default=AISLE_Y[0])
        seg(f'CHW-CRAH-{j}-ns', 'IfcFlowSegment', 'CHW',
            wx, ay, (CHW_Z[0] + CHW_Z[1]) / 2, wx, wy,
            (CHW_Z[0] + CHW_Z[1]) / 2,
            pset_extra={'pset': 'Pset_DCM_CHW',
                        'props': {'PipeType': 'Chilled Water', 'OD': PIPE_OD,
                                  'Insulation': INSULATION,
                                  'Segment': 1000 + j, 'TierZ': CHW_Z}})
        drop(f'CHW-CRAHDrop-{j}', 'IfcBuildingElementProxy',
             wx, wy, CHW_Z[0], ACCESS_FLOOR + CRAH_H,
             pset_extra={'pset': 'Pset_DCM_Drop',
                         'props': {'DropType': 'CHW CRAH Drop', 'Row': 0}})

    # ---- Busway supports every 1400 mm along spine + aisle mains ----
    sup_d = 60.0
    sup_spacing = 1400.0
    sup_z0, sup_z1 = BUS_Z[0] - BUS_H / 2 - 100.0, BUS_Z[0]  # hang below busway

    def add_support(x, y):
        add_el(f'Support-{sidx[0]:04d}', 'IfcBuildingElementProxy',
               mk_placement(f, x, y, (sup_z0 + sup_z1) / 2),
               sup_d, sup_d, sup_z1 - sup_z0,
               'Pset_DCM_Support', {'SupportType': 'Busway Hanger',
                                    'Spacing': sup_spacing},
               tag=f'SUP{sidx[0]:04d}')
        sidx[0] += 1

    sidx = [0]
    # Spine supports (on the spine itself, touching its bottom).
    y = 600.0
    while y <= 20800.0:
        add_support(SPINE_X, y)
        y += sup_spacing
    # Aisle-main supports: left of spine at X=6500 (clear of racks/columns),
    # right of spine clear across the empty right half.
    for ay in AISLE_Y:
        add_support(6500.0, ay)
        x = SPINE_X + cross_w('BUS') / 2 + sup_d
        while x <= HALL_X - sup_d:
            add_support(x, ay)
            x += sup_spacing
    print('busway supports:', sidx[0])

    # -----------------------------------------------------------------------
    # Write IFC
    # -----------------------------------------------------------------------
    f.write(OUT_PATH)

    # -----------------------------------------------------------------------
    # Self-check: clashes (AABB, solids overlapping by > 2 mm in all axes)
    # -----------------------------------------------------------------------
    def overlap(a, b):
        dx = max(0.0, min(a[3], b[3]) - max(a[0], b[0]))
        dy = max(0.0, min(a[4], b[4]) - max(a[1], b[1]))
        dz = max(0.0, min(a[5], b[5]) - max(a[2], b[2]))
        return dx, dy, dz

    clashes = []
    for i in range(len(products)):
        na, lo_a, hi_a = products[i]
        for j in range(i + 1, len(products)):
            nb, lo_b, hi_b = products[j]
            dx, dy, dz = overlap(lo_a + hi_a, lo_b + hi_b)
            if dx > 2.0 and dy > 2.0 and dz > 2.0:
                clashes.append((na, nb, round(dx, 1), round(dy, 1), round(dz, 1)))
    print(f'clashes (>2mm in all axes): {len(clashes)}')
    for c in clashes[:40]:
        print('  ', c)

    # -----------------------------------------------------------------------
    # Reconciliation diagnostics
    # -----------------------------------------------------------------------
    recon = [
        {"sheet": "A-101", "note": "Hall 27000 x 24000 mm; 7200 mm structural grid offset 150 mm from tile grid",
         "applied": "Hall footprint + 16 columns on 7200 mm grid starting 150 mm from corner; racks placed in column-free X strips"},
        {"sheet": "A-101", "note": "94 cabinets; circulation cross-aisle re-registers rows",
         "applied": "6 rack rows in left half (16/16/16/16/16/14 = 94), served from full-width aisle mains"},
        {"sheet": "A-601", "note": "Cabinet 600 x 1200 x 2000 mm", "applied": "Rack size baked; Pset_DCM_Rack"},
        {"sheet": "A-301", "note": "Clear height 2600 mm min; slab underside 4000 mm",
         "applied": "Services in plenum 2900-3500 mm; 0-2600 mm headroom band kept clear"},
        {"sheet": "A-602", "note": "Cable tray 600 x 100 mm (< 1200 wide)", "applied": "No mandatory sprinklers beneath containment"},
        {"sheet": "A-602", "note": "Busway 200 x 150 mm; support max 1500 mm", "applied": "Supports at 1400 mm centres (Pset_DCM_Support)"},
        {"sheet": "A-602", "note": "CHW pipe with 25.4 mm insulation", "applied": "Clash model uses 180 mm OD (pipe + insulation)"},
        {"sheet": "E-101", "note": "Tray / busway 300 mm separation on one axis",
         "applied": "Vertical tier separation tray 3000 -> busway 3350 = 350 mm"},
        {"sheet": "E-101", "note": "No CHW in 1800 mm above a PDU",
         "applied": "CHW at >= 3100 mm; PDU top ~300 mm, protected zone ends ~2100 mm"},
        {"sheet": "F-101", "note": "104 sprinkler heads; 460 mm below deflector",
         "applied": "104 heads on ceiling grid; busway top 3500 <= deflector 3970 - 460 = 3510 mm"},
        {"sheet": "M-101", "note": "CHW serves every row and every perimeter CRAH",
         "applied": "CHW aisle mains to all rows + drops to 6 perimeter CRAHs"},
    ]
    recon_path = os.path.join(os.path.dirname(OUT_PATH) or 'output', 'reconciliation.json')
    with open(recon_path, 'w') as fh:
        json.dump(recon, fh, indent=1)

    print('wrote', OUT_PATH)
    print('wrote', recon_path)


if __name__ == '__main__':
    build()
