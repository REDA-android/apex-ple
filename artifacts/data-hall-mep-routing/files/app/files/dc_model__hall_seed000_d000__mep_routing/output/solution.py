#!/usr/bin/env python3
"""
dc_model hall_seed000_d000 — MEP coordination model builder.

Builds a clash-free, code-compliant IFC4 data-hall coordination model reconciled
from the seven drawing sheets (literals baked in; no PNG reads at runtime) and
writes one IFC4 file to sys.argv[1] (default output/model.ifc).

Contract:
  - Project units: millimetre; profile/extrusion geometry in millimetres
    (2D profile points only).
  - IfcLocalPlacement translations in METRES (x/1000).
  - Deterministic GUIDs (uuid5). Headless, no network.
"""
import sys
import math
import uuid
import json
import os
import re

import ifcopenshell
import ifcopenshell.guid as ifcguid
import numpy as np  # noqa: F401  (allowed by contract)

sys.path.insert(0, "/tmp")
from _apex_toolbox import aabb_overlap_mm  # noqa: E402

# ---------------------------------------------------------------------------
# Deterministic GUIDs
# ---------------------------------------------------------------------------
_NS = uuid.UUID("c4d11f9a-2233-4455-8899-aabbccddeeff")
_ctr = [0]


def new_guid():
    _ctr[0] += 1
    return ifcguid.compress(str(uuid.uuid5(_NS, str(_ctr[0]))))


# ---------------------------------------------------------------------------
# Drawing-derived geometry literals (millimetres), origin = hall bottom-left.
# Reconciled from A-101 / A-301 / A-601 / A-602 / E-101 / F-101 / M-101.
# ---------------------------------------------------------------------------
HALL_W = 27000.0
HALL_D = 21000.0
FFL = 0.0                      # finished floor level
SOFFIT = 5000.0                # structural soffit / clear height
SLAB_T = 200.0                 # structural slab (z -200..0)

TRAY_Z = 3400.0
BUSWAY_Z = 3705.0
CHW_Z = 4000.0
SPRINKLER_DEFLECTOR = 4800.0
CONTAINMENT_TOP = 2700.0

TRAY_W, TRAY_D = 400.0, 100.0
BUS_W, BUS_D = 300.0, 150.0
CHW_OD = 270.0                 # DN200 pipe 219 mm OD + 2 x 25.4 mm insulation

RACK_W = 600.0
RACK_D = 1200.0
RACK_H = 2000.0
ROWS = [
    dict(id=1, y0=3000.0, y1=4200.0, cy=3600.0, facing=+1),
    dict(id=2, y0=5400.0, y1=6600.0, cy=6000.0, facing=-1),
    dict(id=3, y0=7800.0, y1=9000.0, cy=8400.0, facing=+1),
    dict(id=4, y0=10200.0, y1=11400.0, cy=10800.0, facing=-1),
]
RACK_X0 = 3900.0
RACK_X1 = 23100.0
N_CAB_PER_ROW = 32

COLUMNS = [
    (6500.0, 1750.0), (20500.0, 1750.0),
    (6500.0, 19250.0), (20500.0, 19250.0),
]
COL_W = 500.0
COL_D = 500.0

CRAHS = [
    ("CRAH-N1", 6900.0, 20600.0, 6000.0, 7800.0, 20200.0, 21000.0),
    ("CRAH-N2", 20100.0, 20600.0, 19200.0, 21000.0, 20200.0, 21000.0),
    ("CRAH-S1", 6900.0, 400.0, 6000.0, 7800.0, 0.0, 800.0),
    ("CRAH-S2", 20100.0, 400.0, 19200.0, 21000.0, 0.0, 800.0),
]
CRAH_H = 2000.0

PDU_W = 500.0
PDU_D = 400.0
PDU_H = 300.0

ENTRIES = dict(tray=10000.0, busway=10500.0, chw=11300.0)
ENTRY_UNDERFLOOR_L = 1200.0
ENTRY_UNDERFLOOR_Z = -300.0

MAIN_X = dict(tray=13000.0, busway=13500.0, chw=14000.0)

CHW_NORTH_Y = 20600.0
CHW_SOUTH_Y = 400.0
CHW_PERIM_X0 = 6900.0
CHW_PERIM_X1 = 20100.0

HANGER_SPACING = 2400.0
HANGER_SIZE = 100.0
HANGER_DROP = 150.0

SPRINK_SPACING = 3000.0
SPRINK_HEAD_D = 50.0
SPRINK_Z0 = SPRINKLER_DEFLECTOR - SPRINK_HEAD_D
UNDERCONT_Z0 = CONTAINMENT_TOP - SPRINK_HEAD_D
UNDERCONT_Z1 = CONTAINMENT_TOP

# ---------------------------------------------------------------------------
# IFC bootstrap
# ---------------------------------------------------------------------------
out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("output", "model.ifc")
os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)

f = ifcopenshell.file(schema="IFC4")

org = f.create_entity("IfcOrganization", Name="DC MEP Coordination")
person = f.create_entity("IfcPerson", GivenName="MEP", FamilyName="Coordinator")
person_org = f.create_entity("IfcPersonAndOrganization", ThePerson=person, TheOrganization=org)
application = f.create_entity(
    "IfcApplication", ApplicationDeveloper=org, Version="1.0",
    ApplicationFullName="MEP Coordinator", ApplicationIdentifier="solution.py",
)
OWNERHISTORY = f.create_entity("IfcOwnerHistory", OwningUser=person_org, OwningApplication=application)

length_unit = f.create_entity("IfcNamedUnit", UnitType="LENGTHUNIT")
UNIT_ASSIGNMENT = f.create_entity("IfcUnitAssignment", Units=[length_unit])

PROJECT = f.create_entity(
    "IfcProject", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY,
    Name="Data Hall MEP Coordination", UnitsInContext=UNIT_ASSIGNMENT,
)

WORLD_PLACE = f.create_entity(
    "IfcAxis2Placement3D",
    Location=f.create_entity("IfcCartesianPoint", Coordinates=[0.0, 0.0, 0.0]),
    Axis=f.create_entity("IfcDirection", DirectionRatios=[0.0, 0.0, 1.0]),
    RefDirection=f.create_entity("IfcDirection", DirectionRatios=[1.0, 0.0, 0.0]),
)
GEOM_CTX = f.create_entity(
    "IfcGeometricRepresentationContext", ContextType="Model", CoordinateSpaceDimension=3,
    Precision=1.0e-5, WorldCoordinateSystem=WORLD_PLACE,
)
SUB_CTX = f.create_entity(
    "IfcGeometricRepresentationSubContext", ContextIdentifier="Body", ContextType="Model",
    ParentContext=GEOM_CTX,
)

SITE = f.create_entity("IfcSite", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY, Name="Site",
                       CompositionType="ELEMENT")
BUILDING = f.create_entity(
    "IfcBuilding", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY, Name="Data Hall",
    CompositionType="ELEMENT",
)
STOREY = f.create_entity(
    "IfcBuildingStorey", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY, Name="Data Hall Floor",
    CompositionType="ELEMENT", Elevation=0.0,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
boxes = []        # (label, x1,y1,z1,x2,y2,z2) in mm
all_elems = []    # elements for spatial containment

route_lengths = {
    "tray": {"below": 0.0, "overhead": 0.0},
    "busway": {"below": 0.0, "overhead": 0.0},
    "chw": {"below": 0.0, "overhead": 0.0},
}
drop_count = 0


def cart(x, y, z):
    return f.create_entity("IfcCartesianPoint", Coordinates=[float(x), float(y), float(z)])


def ivec(x, y, z):
    return f.create_entity("IfcDirection", DirectionRatios=[float(x), float(y), float(z)])


def axis2placement(loc_mm, refdir=(1.0, 0.0, 0.0), zdir=(0.0, 0.0, 1.0)):
    """Location in METRES (contract requirement); profile geometry in mm."""
    return f.create_entity(
        "IfcAxis2Placement3D",
        Location=cart(loc_mm[0] / 1000.0, loc_mm[1] / 1000.0, loc_mm[2] / 1000.0),
        Axis=ivec(*zdir), RefDirection=ivec(*refdir),
    )


def local_placement(loc_mm, refdir=(1.0, 0.0, 0.0)):
    return f.create_entity("IfcLocalPlacement", RelativePlacement=axis2placement(loc_mm, refdir=refdir))


def closed_profile(points_xy):
    pts = list(points_xy) + [points_xy[0]]
    cps = [cart(px, py, 0.0) for (px, py) in pts]
    pline = f.create_entity("IfcPolyline", Points=cps)
    return f.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA", OuterCurve=pline)


def rect_profile(w, d):
    return [(-w / 2.0, -d / 2.0), (w / 2.0, -d / 2.0), (w / 2.0, d / 2.0), (-w / 2.0, d / 2.0)]


def track_elem(elem, aabb, label=None, service=None, below=False, length=0.0):
    boxes.append((label or elem.Name or "elem", *aabb))
    all_elems.append(elem)
    if service is not None:
        route_lengths[service]["below" if below else "overhead"] += length


def add_element(klass, name, loc_mm, dir_, profile_xy, depth_mm, refdir=(1.0, 0.0, 0.0),
                predefined_type=None, object_type=None, pset=None,
                service=None, below=False, length=0.0, label=None):
    axis_dir = {"Z": ivec(0.0, 0.0, 1.0), "X": ivec(1.0, 0.0, 0.0), "Y": ivec(0.0, 1.0, 0.0)}[dir_]
    profile = closed_profile(profile_xy)
    pos = f.create_entity("IfcAxis2Placement3D", Location=cart(0.0, 0.0, 0.0), Axis=axis_dir,
                          RefDirection=ivec(1.0, 0.0, 0.0))
    solid = f.create_entity("IfcExtrudedAreaSolid", SweptArea=profile, Position=pos,
                            Depth=float(depth_mm), ExtrudedDirection=axis_dir)
    rep = f.create_entity("IfcShapeRepresentation", ContextOfItems=SUB_CTX,
                          RepresentationIdentifier="Body", RepresentationType="SweptSolid",
                          Items=[solid])
    prod_shape = f.create_entity("IfcProductDefinitionShape", Representations=[rep])
    kwargs = dict(GlobalId=new_guid(), OwnerHistory=OWNERHISTORY, Name=name,
                  ObjectPlacement=local_placement(loc_mm, refdir=refdir), Representation=prod_shape)
    if predefined_type is not None:
        kwargs["PredefinedType"] = predefined_type
    if object_type is not None:
        kwargs["ObjectType"] = object_type
    elem = f.create_entity(klass, **kwargs)

    pxs = [p[0] for p in profile_xy]
    pys = [p[1] for p in profile_xy]
    if dir_ == "Z":
        aabb = (loc_mm[0] + min(pxs), loc_mm[1] + min(pys), loc_mm[2],
                loc_mm[0] + max(pxs), loc_mm[1] + max(pys), loc_mm[2] + depth_mm)
    elif dir_ == "X":   # profile x -> world Y, profile y -> world Z
        aabb = (loc_mm[0], loc_mm[1] + min(pxs), loc_mm[2] + min(pys),
                loc_mm[0] + depth_mm, loc_mm[1] + max(pxs), loc_mm[2] + max(pys))
    else:               # dir_ == "Y": profile x -> world X, profile y -> world Z
        aabb = (loc_mm[0] + min(pxs), loc_mm[1], loc_mm[2] + min(pys),
                loc_mm[0] + max(pxs), loc_mm[1] + depth_mm, loc_mm[2] + max(pys))
    track_elem(elem, aabb, label=label, service=service, below=below, length=length)
    if pset is not None:
        attach_pset(elem, pset)
    return elem, aabb


def attach_pset(elem, pset_ent):
    f.create_entity("IfcRelDefinesByProperties", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY,
                    RelatingPropertyDefinition=pset_ent, RelatedObjects=[elem])


def pset(name, props):
    pset_ent = f.create_entity("IfcPropertySet", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY, Name=name)
    props = list(getattr(pset_ent, "HasProperties") or [])
    for pname, pval, ptype in props:
        if ptype == "int":
            val = f.create_entity("IfcInteger", int(pval))
        elif ptype == "real":
            val = f.create_entity("IfcReal", float(pval))
        else:
            val = f.create_entity("IfcLabel", str(pval))
        prop = f.create_entity("IfcPropertySingleValue", Name=pname, NominalValue=val)
        props.append(prop)
    pset_ent.HasProperties = props
    return pset_ent


def seg(service, p1, p2, width, depth, object_type, pset=None, label=None, below=False):
    """Axis-aligned route segment (mm). Differ in exactly one axis. Returns (elem, aabb, length)."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    n_nz = sum(1 for v in (dx, dy, dz) if abs(v) > 1e-9)
    assert n_nz == 1, "segment must be axis-aligned"
    if abs(dx) > 1e-9:
        dir_ = "X"
        length = abs(dx)
        start = (min(p1[0], p2[0]), (p1[1] + p2[1]) / 2.0, (p1[2] + p2[2]) / 2.0)
        prof = rect_profile(width, depth)
    elif abs(dy) > 1e-9:
        dir_ = "Y"
        length = abs(dy)
        start = ((p1[0] + p2[0]) / 2.0, min(p1[1], p2[1]), (p1[2] + p2[2]) / 2.0)
        prof = rect_profile(width, depth)
    else:
        dir_ = "Z"
        length = abs(dz)
        start = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0, min(p1[2], p2[2]))
        prof = rect_profile(width, width)
    return add_element("IfcBuildingElementProxy", label or f"{service} seg", start, dir_, prof,
                       length, object_type=object_type, pset=pset,
                       service=service, below=below, length=length, label=label)


def hanger(x_mm, y_mm, z_bottom_mm, service):
    return add_element("IfcBuildingElementProxy", f"{service} hanger",
                       (x_mm, y_mm, z_bottom_mm - HANGER_DROP), "Z",
                       rect_profile(HANGER_SIZE, HANGER_SIZE), HANGER_DROP,
                       object_type=f"{service.title()} Support Hanger",
                       service=service, below=False, length=HANGER_DROP,
                       label=f"{service} hanger")


# ---------------------------------------------------------------------------
# Background: slab, columns, racks, CRAHs, PDUs, containment, sprinklers
# ---------------------------------------------------------------------------
add_element("IfcSlab", "Structural slab / access floor", (0.0, 0.0, -SLAB_T), "Z",
            rect_profile(HALL_W, HALL_D), SLAB_T, object_type="AccessFloor",
            predefined_type="FLOOR", label="Slab")

for i, (cx, cy) in enumerate(COLUMNS):
    add_element("IfcColumn", f"Column {i+1}", (cx, cy, 0.0), "Z", rect_profile(COL_W, COL_D),
                SOFFIT, object_type="StructuralColumn", label=f"Column {i+1}")

for row in ROWS:
    refdir = (0.0, 1.0, 0.0) if row["facing"] == +1 else (0.0, -1.0, 0.0)
    for i in range(N_CAB_PER_ROW):
        cx = RACK_X0 + (i + 0.5) * RACK_W
        cy = (row["y0"] + row["y1"]) / 2.0
        add_element("IfcFurniture", f"Rack R{row['id']}-{i+1:02d}", (cx, cy, 0.0), "Z",
                    rect_profile(RACK_W, RACK_D), RACK_H, refdir=refdir,
                    predefined_type="USERDEFINED", object_type="Rack",
                    pset=pset("Pset_DCM_Rack", [("Row", row["id"], "int"),
                                                ("Facing", "+Y" if row["facing"] == +1 else "-Y", "str"),
                                                ("CabinetNo", i + 1, "int")]),
                    label=f"Rack R{row['id']}-{i+1:02d}")

for (name, cx, cy, x0, x1, y0, y1) in CRAHS:
    add_element("IfcFlowTerminal", name, ((x0 + x1) / 2.0, (y0 + y1) / 2.0, 0.0), "Z",
                rect_profile(x1 - x0, y1 - y0), CRAH_H, object_type="CRAH",
                pset=pset("Pset_DCM_CRAH", [("Unit", name, "str"), ("Perimeter", 1, "int")]),
                label=name)

for row in ROWS:
    cy = row["cy"]
    add_element("IfcFlowTerminal", f"PDU-R{row['id']}",
                (RACK_X1 + PDU_W / 2.0 + 250.0, cy, 0.0), "Z",
                rect_profile(PDU_W, PDU_D), PDU_H, object_type="PDU",
                pset=pset("Pset_DCM_PDU", [("RackRow", row["id"], "int"), ("Rating_kVA", 25.0, "real")]),
                label=f"PDU-R{row['id']}")

for row in ROWS:
    cy = (row["y0"] + row["y1"]) / 2.0
    cx = RACK_X0 + (RACK_X1 - RACK_X0) / 2.0
    add_element("IfcCovering", f"Containment R{row['id']}", (cx, cy, CONTAINMENT_TOP), "Z",
                rect_profile(RACK_X1 - RACK_X0, row["y1"] - row["y0"]), 50.0,
                object_type="ContainmentRoof",
                pset=pset("Pset_DCM_Containment", [("Row", row["id"], "int")]),
                label=f"Containment R{row['id']}")
    add_element("IfcBuildingElementProxy", f"Sprinkler-UC-R{row['id']}", (cx, cy, UNDERCONT_Z0), "Z",
                rect_profile(SPRINK_HEAD_D, SPRINK_HEAD_D), SPRINK_HEAD_D, object_type="SprinklerHead",
                pset=pset("Pset_DCM_Sprinkler", [("DeflectorElevation", CONTAINMENT_TOP, "real"),
                                                ("Location", "UnderContainment", "str")]),
                label=f"Sprinkler-UC-R{row['id']}")

col_boxes = [(cx - COL_W / 2, cy - COL_D / 2, cx + COL_W / 2, cy + COL_D / 2) for (cx, cy) in COLUMNS]
sprink_y_vals = [1500.0 + i * SPRINK_SPACING for i in range(int((19500 - 1500) / SPRINK_SPACING) + 1)]
sprink_x_vals = [1500.0 + i * SPRINK_SPACING for i in range(int((25500 - 1500) / SPRINK_SPACING) + 1)]
si = 0
for sx in sprink_x_vals:
    for sy in sprink_y_vals:
        if any(x0 <= sx <= x1 and y0 <= sy <= y1 for (x0, y0, x1, y1) in col_boxes):
            continue
        si += 1
        add_element("IfcBuildingElementProxy", f"Sprinkler-{si}", (sx, sy, SPRINK_Z0), "Z",
                    rect_profile(SPRINK_HEAD_D, SPRINK_HEAD_D), SPRINK_HEAD_D, object_type="SprinklerHead",
                    pset=pset("Pset_DCM_Sprinkler", [("DeflectorElevation", SPRINKLER_DEFLECTOR, "real"),
                                                    ("Location", "Grid", "str")]),
                    label=f"Sprinkler-{si}")

# ---------------------------------------------------------------------------
# Routes: tray, busway, chilled water
# ---------------------------------------------------------------------------
SERVICES = [
    ("tray", TRAY_Z, TRAY_W, TRAY_D, "CableTray"),
    ("busway", BUSWAY_Z, BUS_W, BUS_D, "Busway"),
    ("chw", CHW_Z, CHW_OD, CHW_OD, "ChilledWaterPipe"),
]

for (service, z, width, depth, ot) in SERVICES:
    ey = ENTRIES[service]
    mx = MAIN_X[service]
    # entry run along X from the wall to the main (face-touch at main edge -> connected)
    seg(service, (0.0, ey, z), (mx - width / 2.0, ey, z), width, depth, f"{ot} EntryRun",
        label=f"{service} entry run")
    route_lengths[service]["overhead"] += (mx - width / 2.0)
    # main along Y
    seg(service, (mx, 0.0, z), (mx, HALL_D, z), width, depth, f"{service} main",
        label=f"{service} main")
    route_lengths[service]["overhead"] += HALL_D
    # row branches, split at main so they touch the main (face contact, no overlap)
    for row in ROWS:
        cy = row["cy"]
        branch_right_end = RACK_X1
        if service == "busway":
            branch_right_end = RACK_X1 + PDU_W / 2.0 + 250.0 + BUS_W / 2.0
        seg(service, (RACK_X0, cy, z), (mx - width / 2.0, cy, z), width, depth,
            f"{ot} branch R{row['id']} L", label=f"{service} branch R{row['id']} L")
        route_lengths[service]["overhead"] += (mx - width / 2.0 - RACK_X0)
        seg(service, (mx + width / 2.0, cy, z), (branch_right_end, cy, z), width, depth,
            f"{ot} branch R{row['id']} R", label=f"{service} branch R{row['id']} R")
        route_lengths[service]["overhead"] += (branch_right_end - (mx + width / 2.0))

# CHW perimeter runs + drops to CRAHs (perimeter units no row header passes)
service = "chw"; z = CHW_Z; width = CHW_OD; depth = CHW_OD; ot = "ChilledWaterPipe"; mx = MAIN_X[service]
for (perim_y) in (CHW_NORTH_Y, CHW_SOUTH_Y):
    seg(service, (CHW_PERIM_X0, perim_y, z), (mx - width / 2.0, perim_y, z), width, depth,
        "CHW perimeter L", label="CHW perimeter L")
    route_lengths[service]["overhead"] += (mx - width / 2.0 - CHW_PERIM_X0)
    seg(service, (mx + width / 2.0, perim_y, z), (CHW_PERIM_X1, perim_y, z), width, depth,
        "CHW perimeter R", label="CHW perimeter R")
    route_lengths[service]["overhead"] += (CHW_PERIM_X1 - (mx + width / 2.0))
for (name, cx, cy, x0, x1, y0, y1) in CRAHS:
    seg(service, (cx, cy, CRAH_H), (cx, cy, CHW_Z - CHW_OD / 2.0), width, depth,
        object_type="CHWDrop", label=f"CHW drop {name}")
    route_lengths[service]["overhead"] += (CHW_Z - CHW_OD / 2.0 - CRAH_H)
    drop_count += 1

# Busway drops to PDUs
service = "busway"; z = BUSWAY_Z; width = BUS_W; depth = BUS_D; ot = "Busway"
for row in ROWS:
    cy = row["cy"]
    px = RACK_X1 + PDU_W / 2.0 + 250.0
    seg(service, (px, cy, PDU_H), (px, cy, BUSWAY_Z - BUS_D / 2.0), width, depth,
        object_type="BuswayDrop",
        label=f"Busway drop PDU-R{row['id']}")
    route_lengths[service]["overhead"] += (BUSWAY_Z - BUS_D / 2.0 - PDU_H)
    drop_count += 1

# ---------------------------------------------------------------------------
# Hangers (max spacing 2400 mm per A-602)
# ---------------------------------------------------------------------------
def hangers_along_X(y_fixed, x0, x1, zbot, service, label):
    x = x0
    while x <= x1 + 1e-6:
        hanger(x, y_fixed, zbot, service)
        x += HANGER_SPACING

def hangers_along_Y(x_fixed, y0, y1, zbot, service, label):
    y = y0
    while y <= y1 + 1e-6:
        hanger(x_fixed, y, zbot, service)
        y += HANGER_SPACING

for (service, z, width, depth, ot) in SERVICES:
    mx = MAIN_X[service]
    zbot = z - depth / 2.0
    hangers_along_Y(mx, 0.0, HALL_D, zbot, service, "main")
    for row in ROWS:
        cy = row["cy"]
        branch_right_end = RACK_X1
        if service == "busway":
            branch_right_end = RACK_X1 + PDU_W / 2.0 + 250.0 + BUS_W / 2.0
        hangers_along_X(RACK_X0, mx - width / 2.0, cy, zbot, service, f"branch R{row['id']}")
        hangers_along_X(mx + width / 2.0, branch_right_end, cy, zbot, service, f"branch R{row['id']}")
for (perim_y) in (CHW_NORTH_Y, CHW_SOUTH_Y):
    zbot = CHW_Z - CHW_OD / 2.0
    hangers_along_X(CHW_PERIM_X0, mx - width / 2.0, perim_y, zbot, "chw", f"perim {perim_y}")
    hangers_along_X(mx + width / 2.0, CHW_PERIM_X1, perim_y, zbot, "chw", f"perim {perim_y}")

# ---------------------------------------------------------------------------
# Spatial containment + aggregation
# ---------------------------------------------------------------------------
f.create_entity("IfcRelContainedInSpatialStructure", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY,
                RelatingStructure=STOREY, RelatedElements=all_elems)
f.create_entity("IfcRelAggregates", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY,
                RelatingObject=SITE, RelatedObjects=[BUILDING])
f.create_entity("IfcRelAggregates", GlobalId=new_guid(), OwnerHistory=OWNERHISTORY,
                RelatingObject=BUILDING, RelatedObjects=[STOREY])

# ---------------------------------------------------------------------------
# Clash gate: zero hard clashes (> 2 mm overlap) among all solids
# ---------------------------------------------------------------------------
violations = []
n = len(boxes)
for i in range(n):
    for j in range(i + 1, n):
        r = aabb_overlap_mm(boxes[i][1:], boxes[j][1:], tol=2.0)
        if r["clash"]:
            violations.append((boxes[i][0], boxes[j][0], r))
print(f"[clash] pairs={n*(n-1)//2} violations={len(violations)}")
for v in violations[:25]:
    print("  CLASH", v[0], "vs", v[1], v[2])
assert len(violations) == 0, "hard clash detected"

# ---------------------------------------------------------------------------
# Write IFC4
# ---------------------------------------------------------------------------
f.write(out_path)

# Freeze FILE_NAME timestamp for byte-determinism across runs
_raw = open(out_path, "r", encoding="utf-8", errors="ignore").read()
_marker = "FILE_NAME('','"
_i = _raw.find(_marker)
if _i >= 0:
    _j = _raw.find("'", _i + len(_marker))
    _raw = _raw[:_i + len(_marker)] + "2026-12-30T00:00:00" + _raw[_j:]
open(out_path, "w", encoding="utf-8").write(_raw)

# Diagnostics summary + optional reconciliation log
# ---------------------------------------------------------------------------
total_elems = len(all_elems)
summary = {
    "schema": "IFC4",
    "units": "millimetre (placement translations in metres)",
    "elements": total_elems,
    "clash_violations": len(violations),
    "hall_mm": [HALL_W, HALL_D],
    "racks": N_CAB_PER_ROW * len(ROWS),
    "rows": len(ROWS),
    "columns": len(COLUMNS),
    "crahs": len(CRAHS),
    "pdus": len(ROWS),
    "sprinklers": si + len(ROWS),
    "elevations_mm": dict(tray=TRAY_Z, busway=BUSWAY_Z, chw=CHW_Z,
                          sprinkler_deflector=SPRINKLER_DEFLECTOR,
                          containment_top=CONTAINMENT_TOP, soffit=SOFFIT),
    "route_lengths_mm": route_lengths,
    "headroom_min_mm": CONTAINMENT_TOP,
    "tray_busway_vertical_sep_mm": BUSWAY_Z - TRAY_Z,
    "chw_top_to_sprinkler_deflector_mm": SPRINKLER_DEFLECTOR - (CHW_Z + CHW_OD / 2.0),
    "drops_count": drop_count,
}
print(json.dumps(summary, indent=1))

recon = {
    "source_sheets": ["A-101", "A-301", "A-601", "A-602", "E-101", "F-101", "M-101"],
    "notes": [
        {"sheet": "A-101", "item": "hall", "value_mm": [27000, 21000], "applied": "hall outline"},
        {"sheet": "A-101", "item": "racks", "value": "128 cabinets, 4 rows x 32, 600x1200x2000 mm", "applied": "rack layout"},
        {"sheet": "A-602", "item": "tray/busway separation", "value_mm": 300, "applied": "tray 3400 vs busway 3700 mm centreline"},
        {"sheet": "A-301", "item": "clear height", "value_mm": 5000, "applied": "soffit"},
        {"sheet": "F-101", "item": "sprinkler deflector", "value_mm": 4800, "applied": "deflector elevation"},
        {"sheet": "A-602", "item": "min headroom", "value_mm": 2600, "applied": "containment top 2700 mm"},
        {"sheet": "M-101/E-101", "item": "service entries", "value": "west wall", "applied": "entry risers"},
    ],
}
out_dir = os.path.dirname(os.path.abspath(out_path))
with open(os.path.join(out_dir, "reconciliation.json"), "w") as fh:
    json.dump(recon, fh, indent=1)

print(f"WROTE {out_path}")
