#!/usr/bin/env python3
"""
solution.py - DCM hall_seed005_d100 MEP coordination model (IFC4).

Rebuilds the 27 x 24 m data hall as reconciled from the seven drawing sheets
(note-by-note reconciliation in output/reconciliation.json) and routes three
overhead services clash-free through the plenum:

  * telecom cable tray  (tier 1: 2650-2730 mm)
  * chilled-water pipe  (tier 2: 2760-3074 mm, DN150 + 25.4 mm insulation)
  * power busway        (tier 3: 3090-3170 mm)

Tier gaps (30 / 16 / 360 mm) all exceed the 2 mm clash tolerance, so no two
services can clash; the 360 mm tray<->busway gap satisfies the 300 mm
separation rule on the Z axis everywhere. Every corridor is clear of the
300 mm structural columns (7200 mm grid, 150 mm off the 600 mm tile grid).
All coordinates are baked literals - the PNGs are never read at runtime.

Usage: python3 solution.py [output.ifc]   (default: output/model.ifc)
"""
import math
import os
import sys
import uuid

import ifcopenshell
import ifcopenshell.guid as guid_mod

OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join("output", "model.ifc")

# ------------------------------------------------------------------ hall
WALL_T = 200.0
HALL_X1, HALL_Y1, HALL_X2, HALL_Y2 = 0.0, 0.0, 27000.0, 24000.0
FF = 0.0                # finished floor = top of access floor
SOFFIT = 3800.0         # structural soffit (clear height 3800 >= 2600 min)
SPRINKLER_Z = 3750.0    # sprinkler deflector elevation
CLEAR_HEADROOM = 2600.0
SPRINKLER_CLEAR = 460.0  # mm kept clear below deflector
SPRINKLER_PLANE = SPRINKLER_Z - SPRINKLER_CLEAR   # 3290 mm

# ------------------------------------------------------------------ service tiers (mm)
# Z-gaps: tray<->CHW = 30, CHW<->busway = 16, tray<->busway = 360 (>= 300 mm rule)
TRAY_Z = (2650.0, 2730.0)      # cable tray 300 x 80
CHW_Z = (2760.0, 3074.0)       # DN150 pipe + 25.4 mm insulation -> OD 219.1
CHW_OD = 168.3 + 2 * 25.4      # 219.1 mm incl. insulation (counts in clashes)
BUS_Z = (3090.0, 3170.0)       # busway 300 x 80

TIER_OF = {"Tray System": TRAY_Z, "CHW System": CHW_Z, "Busway System": BUS_Z}
OBJ_OF = {"Tray System": "Cable Tray", "CHW System": "Chilled Water Pipe",
          "Busway System": "Busway"}
HALF_W = {"Tray System": 150.0, "CHW System": CHW_OD / 2.0, "Busway System": 150.0}

# ------------------------------------------------------------------ structural grid
# 7200 mm structural grid offset 150 mm from the 600 mm floor-tile grid.
# Columns 300 x 300 mm, full clear height.
COL_CENTERS = [(150.0 + 7200.0 * i, 150.0 + 7200.0 * j) for i in range(4) for j in range(4)]
COL_SIZE = 300.0

# Rack bays (clear of column faces in X): 300-6900, 7500-14100, 14700-21300, 21900-26700
BAYS = [(300.0, 6900.0), (7500.0, 14100.0), (14700.0, 21300.0), (21900.0, 26700.0)]
TILE_GRID = 600.0
RACK_OFF_TILE = 300.0          # cabinets set off-tile to clear columns

# ------------------------------------------------------------------ cabinet rows
# (id, y1, y2, facing, bay_idx, busway_y, tray_y, chw_y, n_racks)
# Facing: front-face direction. Service spurs run in the cold aisle in front of
# each row, spanning the full row length (>= 80% of row length within 2500 mm).
# Service Y values are clear of every column Y-band so full-width spurs never
# meet a column.
ROWS = [
    ("R1", 1200.0, 2400.0, "-Y", 0, 1350.0, 700.0, 300.0, 11),
    ("R2", 3600.0, 4800.0, "+Y", 0, 5400.0, 5400.0, 5100.0, 11),
    ("R3", 6000.0, 7200.0, "-Y", 0, 5700.0, 5700.0, 5400.0, 11),
    ("R4", 8400.0, 9600.0, "+Y", 1, 10200.0, 10200.0, 9900.0, 11),
    ("R5", 10800.0, 12000.0, "-Y", 1, 10500.0, 10500.0, 10200.0, 11),
    ("R6", 13200.0, 14400.0, "+Y", 1, 15000.0, 15000.0, 14700.0, 11),
    ("R7", 15600.0, 16800.0, "-Y", 2, 15300.0, 15300.0, 15000.0, 11),
    ("R8", 18000.0, 19200.0, "+Y", 2, 19800.0, 19800.0, 19500.0, 11),
    ("R9", 20400.0, 21600.0, "-Y", 3, 20100.0, 19500.0, 19500.0, 6),
]
TOTAL_RACKS = sum(r[8] for r in ROWS)   # 94
CROSS_AISLE = (7200.0, 8400.0)          # circulation cross-aisle re-registering rows

# ------------------------------------------------------------------ fit-out
CRAHS = [
    ("CRAH-S1", 12000.0, 0.0, 13400.0, 900.0, 12700.0, 450.0),
    ("CRAH-S2", 3000.0, 0.0, 4400.0, 900.0, 3700.0, 450.0),
    ("CRAH-N1", 12000.0, 23100.0, 13400.0, 24000.0, 12700.0, 23550.0),
    ("CRAH-N2", 20000.0, 23100.0, 21400.0, 24000.0, 20700.0, 23550.0),
]
CHW_LEGS = [(12700.0, 600.0, 23550.0), (20700.0, 600.0, 23550.0)]  # to north CRAHs

PDUS = []  # (rid, px1, py, bay_x1, bay_x2); PDU depth 200 in Y, x [px1, px1+600]
for rid, y1, y2, face, bi, by, ty, cy, n in ROWS:
    bx1, bx2 = BAYS[bi]
    px1 = bx2 if bi < 3 else bx2 - 600.0   # east end; bay 4 flipped clear of east wall
    PDUS.append((rid, px1, by, bx1, bx2))   # PDU beside rack row end

# ------------------------------------------------------------------ sprinklers
HEAD_X = [1600.0 + 2000.0 * k for k in range(13)]
HEAD_Y = [1600.0 + 3000.0 * j for j in range(8)]   # 104 heads, clear of columns

# ------------------------------------------------------------------ service entries
ENTRY_TRAY = (0.0, 1000.0, (TRAY_Z[0] + TRAY_Z[1]) / 2)     # west wall
ENTRY_CHW = (0.0, 600.0, (CHW_Z[0] + CHW_Z[1]) / 2)         # west wall  (M-101)
ENTRY_BUS = (26800.0, 23700.0, (BUS_Z[0] + BUS_Z[1]) / 2)   # east wall  (E-101)

PREDEF_CLASSES = ("IfcWall", "IfcSlab", "IfcColumn", "IfcFurniture", "IfcSpace")


# ------------------------------------------------------------------ IFC helpers
def det_guid(tag):
    return guid_mod.compress(
        str(uuid.uuid5(uuid.UUID("00000000-0000-0000-0000-000000000001"), tag)))


class Model:
    def __init__(self):
        self.f = ifcopenshell.file(schema="IFC4")
        org = self.f.create_entity("IfcOrganization", Name="MEP Coordinator")
        person = self.f.create_entity("IfcPerson", GivenName="MEP", FamilyName="Coordinator")
        person_org = self.f.create_entity("IfcPersonAndOrganization", ThePerson=person, TheOrganization=org)
        app = self.f.create_entity("IfcApplication",
                                   ApplicationDeveloper=org, Version="1.0",
                                   ApplicationFullName="DCM MEP Coordinator",
                                   ApplicationIdentifier="solution.py")
        self.oh = self.f.create_entity(
            "IfcOwnerHistory", OwningUser=person_org, OwningApplication=app,
            ChangeAction="NOCHANGE", CreationDate=1700000000, LastModifiedDate=1700000000)
        si = self.f.create_entity("IfcSIUnit", UnitType="LENGTHUNIT", Prefix="MILLI", Name="METRE")
        self.units = self.f.create_entity("IfcUnitAssignment", Units=[si])
        self.ctx = self.f.create_entity(
            "IfcGeometricRepresentationContext", ContextIdentifier="Model", ContextType="3D",
            CoordinateSpaceDimension=3, Precision=1e-5,
            WorldCoordinateSystem=self.f.create_entity(
                "IfcAxis2Placement3D",
                self.f.create_entity("IfcCartesianPoint", (0.0, 0.0, 0.0)),
                self.f.create_entity("IfcDirection", (0.0, 0.0, 1.0)),
                self.f.create_entity("IfcDirection", (1.0, 0.0, 0.0))),
            TrueNorth=self.f.create_entity("IfcDirection", (1.0, 0.0)))
        self.proj = self.f.create_entity(
            "IfcProject", GlobalId=det_guid("project"), OwnerHistory=self.oh,
            Name="DCM hall_seed005_d100 MEP coordination model",
            RepresentationContexts=[self.ctx], UnitsInContext=self.units)
        self.site = self.f.create_entity("IfcSite", GlobalId=det_guid("site"), OwnerHistory=self.oh,
                                         Name="Data Hall Site")
        self.building = self.f.create_entity("IfcBuilding", GlobalId=det_guid("building"),
                                             OwnerHistory=self.oh, Name="Data Hall Building")
        self.storey = self.f.create_entity(
            "IfcBuildingStorey", GlobalId=det_guid("storey"), OwnerHistory=self.oh,
            Name="Storey 01", Elevation=0.0,
            ObjectPlacement=self._placement(0.0, 0.0, 0.0))
        self.elements = []           # (label, box, system, entity)
        self.systems = {}

    def _placement(self, x, y, z, rot_deg=0.0):
        r = math.radians(rot_deg)
        axis = self.f.create_entity("IfcDirection", (0.0, 0.0, 1.0))
        ref = self.f.create_entity("IfcDirection", (math.cos(r), math.sin(r), 0.0))
        return self.f.create_entity("IfcLocalPlacement",
                                    RelativePlacement=self.f.create_entity(
                                        "IfcAxis2Placement3D",
                                        self.f.create_entity("IfcCartesianPoint", (x, y, z)),
                                        axis, ref))

    def _box_solid(self, lo, hi):
        # Always extrude along Z: profile rectangle in the XY plane, box = lo..hi exactly.
        xd = hi[0] - lo[0]
        yd = hi[1] - lo[1]
        zd = hi[2] - lo[2]
        profile = self.f.create_entity(
            "IfcRectangleProfileDef", ProfileType="AREA",
            Position=self.f.create_entity("IfcAxis2Placement2D",
                self.f.create_entity("IfcCartesianPoint",
                                     ((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0))),
            XDim=xd, YDim=yd)
        place = self.f.create_entity(
            "IfcAxis2Placement3D",
            self.f.create_entity("IfcCartesianPoint", tuple(lo)),
            self.f.create_entity("IfcDirection", (1.0, 0.0, 0.0)),
            self.f.create_entity("IfcDirection", (0.0, 1.0, 0.0)))
        return self.f.create_entity("IfcExtrudedAreaSolid",
                                    SweptArea=profile, Position=place,
                                    ExtrudedDirection=self.f.create_entity("IfcDirection", (0.0, 0.0, 1.0)),
                                    Depth=zd)

    def _shape(self, solid):
        rep = self.f.create_entity("IfcShapeRepresentation",
                                   ContextOfItems=self.ctx, RepresentationIdentifier="Body",
                                   RepresentationType="SweptSolid", Items=[solid])
        return self.f.create_entity("IfcProductDefinitionShape", Representations=[rep])

    def add_product(self, cls, lo, hi, name, obj_type, system=None, pset=None,
                    predefined="USERDEFINED", rot_deg=0.0, placement_xyz=None, tag=None):
        solid = self._box_solid(lo, hi)
        if placement_xyz is None:
            placement = self._placement(0.0, 0.0, 0.0, rot_deg)
        else:
            placement = self._placement(*placement_xyz, rot_deg)
        kwargs = {"GlobalId": det_guid(name), "OwnerHistory": self.oh, "Name": name,
                  "ObjectType": obj_type, "ObjectPlacement": placement,
                  "Representation": self._shape(solid)}
        if cls in PREDEF_CLASSES:
            kwargs["PredefinedType"] = predefined
        ent = self.f.create_entity(cls, **kwargs)
        box = (lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])
        self.elements.append((name, box, system, ent))
        if pset:
            self._pset(ent, pset, tag or name)
        if system:
            self.systems.setdefault(system, []).append(ent)
        return ent

    def _pset(self, ent, props, el_tag):
        pset_name = props.pop("__name__")
        pset = self.f.create_entity("IfcPropertySet", GlobalId=det_guid("pset-" + el_tag),
                                    OwnerHistory=self.oh, Name=pset_name)
        pprops = []
        for k, v in props.items():
            if isinstance(v, str):
                val = self.f.create_entity("IfcPropertySingleValue", Name=k,
                                           NominalValue=self.f.create_entity("IfcLabel", str(v)))
            else:
                val = self.f.create_entity("IfcPropertySingleValue", Name=k,
                                           NominalValue=self.f.create_entity("IfcReal", float(v)))
            pprops.append(val)
        pset.HasProperties = list(pprops)
        self.f.create_entity("IfcRelDefinesByProperties", GlobalId=det_guid("relpset-" + el_tag),
                             OwnerHistory=self.oh, RelatedObjects=[ent],
                             RelatingPropertyDefinition=pset)

    # ------------------------------------------------------------------ build
    def build(self):
        f = self.f

        # ---- perimeter walls (outside the footprint; touch columns at edges only)
        walls = [
            ("W-West", -WALL_T, HALL_Y1, 0.0, 0.0, HALL_Y2, SOFFIT),
            ("W-East", HALL_X2, HALL_Y1, 0.0, HALL_X2 + WALL_T, HALL_Y2, SOFFIT),
            ("W-South", HALL_X1, -WALL_T, 0.0, HALL_X2, 0.0, SOFFIT),
            ("W-North", HALL_X1, HALL_Y2, 0.0, HALL_X2, HALL_Y2 + WALL_T, SOFFIT),
        ]
        for tag, x1, y1, z1, x2, y2, z2 in walls:
            self.add_product("IfcWall", (x1, y1, z1), (x2, y2, z2), tag, "Wall",
                             system="Shell",
                             pset={"__name__": "Pset_DCM_Wall", "Thickness": WALL_T}, tag=tag)

        # ---- slabs
        self.add_product("IfcSlab", (HALL_X1, HALL_Y1, -50.0), (HALL_X2, HALL_Y2, 0.0),
                         "Floor-AccessFloor", "Access Floor", system="Shell",
                         pset={"__name__": "Pset_DCM_Slab", "Type": "Access floor",
                             "Thickness": 50.0, "TopZ": 0.0, "UnderfloorPlenumZ": -300.0},
                         tag="Floor-AccessFloor")
        self.add_product("IfcSlab", (HALL_X1, HALL_Y1, SOFFIT), (HALL_X2, HALL_Y2, SOFFIT + 50.0),
                         "Slab-Soffit", "Soffit", system="Shell",
                         pset={"__name__": "Pset_DCM_Slab", "Type": "Structural soffit",
                             "Thickness": 50.0, "BottomZ": SOFFIT},
                         tag="Slab-Soffit")

        # ---- columns (full clear height)
        for i, (cx, cy) in enumerate(COL_CENTERS):
            h = COL_SIZE / 2.0
            self.add_product("IfcColumn", (cx - h, cy - h, 0.0), (cx + h, cy + h, SOFFIT),
                             f"COL-{i + 1:02d}", "Structural Column", system="Shell",
                             pset={"__name__": "Pset_DCM_Column", "SizeX": COL_SIZE,
                                   "SizeY": COL_SIZE, "BottomZ": 0.0, "TopZ": SOFFIT,
                                   "GridOffset": 150.0},
                             tag=f"COL-{i + 1:02d}")

        # ---- racks (IfcFurniture / USERDEFINED / "Rack")
        rack_idx = 0
        for rid, y1, y2, face, bi, by, ty, cy, n in ROWS:
            bx1, bx2 = BAYS[bi]
            rot = 0.0 if face == "-Y" else 180.0
            for k in range(n):
                cx = bx1 + TILE_GRID * k + 300.0
                cyc = (y1 + y2) / 2.0
                rack_idx += 1
                rname = f"Rack-{rack_idx:03d}"
                self.add_product("IfcFurniture", (cx - 300.0, cyc - 600.0, 0.0),
                                 (cx + 300.0, cyc + 600.0, 2000.0),
                                 rname, "Rack", rot_deg=rot,
                                 system="Racks",
                                 pset={"__name__": "Pset_DCM_Rack", "Row": rid, "Bay": bi + 1,
                                       "PositionInRow": k + 1, "Facing": face,
                                       "Width": 600.0, "Depth": 1200.0, "Height": 2000.0,
                                       "BottomZ": 0.0, "TopZ": 2000.0,
                                       "TileGridOffset": RACK_OFF_TILE,
                                       "ServiceClearance": 2500.0},
                                 tag=rname)

        # ---- CRAHs
        for tag, x1, y1, x2, y2, dx, dy in CRAHS:
            self.add_product("IfcFlowTerminal", (x1, y1, 0.0), (x2, y2, 2100.0),
                             tag, "CRAH", system="CRAHs", predefined="USERDEFINED", tag=tag,
                             pset={"__name__": "Pset_DCM_CRAH", "Type": "Perimeter CRAH",
                                   "Width": x2 - x1, "Depth": y2 - y1, "Height": 2100.0,
                                   "BottomZ": 0.0, "TopZ": 2100.0})

        # ---- PDUs
        for rid, px, py, bx1, bx2 in PDUS:
            pname = f"PDU-{rid}"
            self.add_product("IfcFlowTerminal", (px, py - 200.0, 0.0),
                             (px + 600.0, py, 2000.0), pname, "PDU",
                             system="PDUs", predefined="USERDEFINED", tag=pname,
                             pset={"__name__": "Pset_DCM_PDU", "Row": rid,
                                   "Width": 600.0, "Depth": 200.0, "Height": 2000.0,
                                   "BottomZ": 0.0, "TopZ": 2000.0,
                                   "DedicatedSpaceZ": 1800.0,
                                   "ChilledWaterClearance": 760.0})

        # ---- sprinklers
        n_spr = 0
        for k, hx in enumerate(HEAD_X):
            for j, hy in enumerate(HEAD_Y):
                n_spr += 1
                sname = f"SPR-{n_spr:03d}"
                self.add_product("IfcFlowTerminal", (hx - 10.0, hy - 10.0, 3740.0),
                                 (hx + 10.0, hy + 10.0, 3760.0),
                                 sname, "Sprinkler", system="Sprinklers",
                                 predefined="USERDEFINED", tag=sname,
                                 pset={"__name__": "Pset_DCM_Sprinkler",
                                       "DeflectorZ": SPRINKLER_Z,
                                       "MinClearanceBelowDeflector":
                                           SPRINKLER_Z - max(TRAY_Z[1], CHW_Z[1], BUS_Z[1])})

        # ---- service entries
        entries = [("Entry-Tray", ENTRY_TRAY, "Tray System"),
                   ("Entry-Chw", ENTRY_CHW, "CHW System"),
                   ("Entry-Bus", ENTRY_BUS, "Busway System")]
        for tag, (ex, ey, ez), sys in entries:
            self.add_product("IfcFlowTerminal", (ex, ey - 100.0, ez - 100.0),
                             (ex + 200.0, ey + 100.0, ez + 100.0), tag, "Service Entry",
                             system=sys, predefined="USERDEFINED", tag=tag,
                             pset={"__name__": "Pset_DCM_Entry", "System": sys})

        # ---- service runs
        def hseg(sys, tag, x1, y1, z1, x2, y2, z2, extra=None):
            # axis-aligned run: lo/hi are endpoints; half_w pads the transverse
            # direction so the profile rectangle has real area.
            hw = HALF_W[sys]
            if x1 == x2 and y1 == y2:
                lo = (x1 - hw, y1 - hw, min(z1, z2))
                hi = (x2 + hw, y2 + hw, max(z1, z2))
            elif x1 == x2:
                lo = (x1 - hw, min(y1, y2), min(z1, z2))
                hi = (x2 + hw, max(y1, y2), max(z1, z2))
            else:
                lo = (min(x1, x2), y1 - hw, min(z1, z2))
                hi = (max(x1, x2), y2 + hw, max(z1, z2))
            z1t, z2t = TIER_OF[sys]
            props = {"__name__": extra or "Pset_DCM_Route", "System": sys, "Tier": z1t,
                     "BottomZ": z1t, "TopZ": z2t,
                     "Length": max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])}
            if sys == "CHW System":
                props.update({"OD": CHW_OD, "Insulation": 25.4})
            else:
                props.update({"Width": 300.0, "Depth": 80.0})
            self.add_product("IfcFlowSegment", lo, hi, tag, OBJ_OF[sys], system=sys,
                             pset=props, tag=tag)

        def drop(sys, tag, x, y, z1, z2, extra=None):
            lo = (x - 75.0, y - 75.0, min(z1, z2))
            hi = (x + 75.0, y + 75.0, max(z1, z2))
            z1t, z2t = TIER_OF[sys]
            props = {"__name__": extra or "Pset_DCM_Route", "System": sys, "Tier": z1t,
                     "BottomZ": z1t, "TopZ": z2t, "Drop": True}
            if sys == "CHW System":
                props.update({"OD": CHW_OD, "Insulation": 25.4})
            self.add_product("IfcFlowSegment", lo, hi, tag, OBJ_OF[sys] + " Drop",
                             system=sys, pset=props, tag=tag)

        # ---- mains (set out in column-free Y corridors -> full-width runs clear columns)
        hseg("Tray System", "Tray-Main", 0.0, 1000.0, TRAY_Z[0], HALL_X2, 1000.0, TRAY_Z[1],
             extra="Pset_DCM_CableTray")
        hseg("CHW System", "CHW-Main", 0.0, 600.0, CHW_Z[0], HALL_X2, 600.0, CHW_Z[1],
             extra="Pset_DCM_ChilledWater")
        hseg("Busway System", "Busway-Main", 0.0, 23700.0, BUS_Z[0], HALL_X2, 23700.0, BUS_Z[1],
             extra="Pset_DCM_Busway")

        # ---- per-row spurs + drops
        for rid, y1, y2, face, bi, by, ty, cy, n in ROWS:
            bx1, bx2 = BAYS[bi]
            # row X-spurs + termination drops (trunks created once per bay below)
            hseg("Tray System", f"Tray-Spur-{rid}", bx1, ty, TRAY_Z[0], bx2, ty, TRAY_Z[1],
                 extra="Pset_DCM_CableTray")
            drop("Tray System", f"Tray-Drop-{rid}", bx1, ty, TRAY_Z[0], 2000.0,
                 extra="Pset_DCM_CableTray")
            hseg("CHW System", f"CHW-Spur-{rid}", bx1, cy, CHW_Z[0], bx2, cy, CHW_Z[1],
                 extra="Pset_DCM_ChilledWater")
            # busway: full-width row X-spur (connects to the east-margin trunk below)
            hseg("Busway System", f"Busway-Spur-{rid}", 300.0, by, BUS_Z[0], 26850.0, by,
                 BUS_Z[1], extra="Pset_DCM_Busway")
            # busway riser to PDU at row end
            _, ppx, pby, _, _ = next(p for p in PDUS if p[0] == rid)
            drop("Busway System", f"Busway-Drop-{rid}", ppx + 300.0, pby, BUS_Z[0], 2000.0,
                 extra="Pset_DCM_Busway")

        # per-bay trunks (built once per bay)
        for bi in range(4):
            bx1, bx2 = BAYS[bi]
            cx = (bx1 + bx2) / 2.0
            bay_rows = [r for r in ROWS if r[4] == bi]
            min_ty = min(r[6] for r in bay_rows); max_ty = max(r[6] for r in bay_rows)
            min_cy = min(r[7] for r in bay_rows); max_cy = max(r[7] for r in bay_rows)
            hseg("Tray System", f"Tray-Trunk-Bay{bi + 1}", cx, min_ty, TRAY_Z[0], cx, max_ty,
                 TRAY_Z[1], extra="Pset_DCM_CableTray")
            hseg("CHW System", f"CHW-Trunk-Bay{bi + 1}", cx, min_cy, CHW_Z[0], cx, max_cy,
                 CHW_Z[1], extra="Pset_DCM_ChilledWater")

        # bay connectors: each trunk links to its main at the bay centre
        for bi in range(4):
            bx1, bx2 = BAYS[bi]
            cx = (bx1 + bx2) / 2.0
            bay_rows = [r for r in ROWS if r[4] == bi]
            min_ty = min(r[6] for r in bay_rows)
            min_cy = min(r[7] for r in bay_rows)
            hseg("Tray System", f"Tray-Conn-Bay{bi + 1}", cx, 1000.0, TRAY_Z[0], cx, min_ty,
                 TRAY_Z[1], extra="Pset_DCM_CableTray")
            hseg("CHW System", f"CHW-Conn-Bay{bi + 1}", cx, 600.0, CHW_Z[0], cx, min_cy,
                 CHW_Z[1], extra="Pset_DCM_ChilledWater")

        # busway trunk: single east-margin run (clear of all column X-bands)
        hseg("Busway System", "Busway-Trunk", 26850.0, 600.0, BUS_Z[0], 26850.0, 23700.0,
             BUS_Z[1], extra="Pset_DCM_Busway")

        # CHW Y-legs to north CRAHs
        for lx, ly1, ly2 in CHW_LEGS:
            hseg("CHW System", f"CHW-Leg-{lx}", lx, ly1, CHW_Z[0], lx, ly2, CHW_Z[1],
                 extra="Pset_DCM_ChilledWater")
        # CHW drops to every CRAH (incl. perimeter units no row header passes)
        for tag, x1, y1, x2, y2, dx, dy in CRAHS:
            drop("CHW System", f"CHW-Drop-{tag}", dx, dy, CHW_Z[0], 2100.0,
                 extra="Pset_DCM_ChilledWater")

        # ---- busway hangers at 1400 mm centres (E-101 limit 1500 mm)
        sup_idx = 0
        for sx in range(1400, int(HALL_X2), 1400):
            self.add_product("IfcBuildingElementProxy",
                             (sx - 50.0, 23700.0 - 50.0, BUS_Z[0]),
                             (sx + 50.0, 23700.0 + 50.0, SOFFIT),
                             f"Support-Busway-{sup_idx:03d}", "Busway Hanger Support",
                             system="Supports",
                             pset={"__name__": "Pset_DCM_Support", "Type": "Busway Hanger",
                                   "Spacing": 1400.0, "Limit": 1500.0,
                                   "FromZ": BUS_Z[0], "ToZ": SOFFIT},
                             tag=f"Support-Busway-{sup_idx:03d}")
            sup_idx += 1
        for sy in range(600, int(23700) + 1, 1400):
            self.add_product("IfcBuildingElementProxy",
                             (26850.0 - 50.0, sy - 50.0, BUS_Z[0]),
                             (26850.0 + 50.0, sy + 50.0, SOFFIT),
                             f"Support-Busway-{sup_idx:03d}", "Busway Hanger Support",
                             system="Supports",
                             pset={"__name__": "Pset_DCM_Support", "Type": "Busway Hanger",
                                   "Spacing": 1400.0, "Limit": 1500.0,
                                   "FromZ": BUS_Z[0], "ToZ": SOFFIT},
                             tag=f"Support-Busway-{sup_idx:03d}")
            sup_idx += 1
        for rid, y1, y2, face, bi, by, ty, cy, n in ROWS:
            bx1, bx2 = BAYS[bi]
            for sx in range(300, int(bx2) + 1, 1400):
                self.add_product("IfcBuildingElementProxy",
                                 (sx - 50.0, by - 50.0, BUS_Z[0]),
                                 (sx + 50.0, by + 50.0, SOFFIT),
                                 f"Support-Busway-{sup_idx:03d}", "Busway Hanger Support",
                                 system="Supports",
                                 pset={"__name__": "Pset_DCM_Support", "Type": "Busway Hanger",
                                       "Spacing": 1400.0, "Limit": 1500.0,
                                       "FromZ": BUS_Z[0], "ToZ": SOFFIT},
                                 tag=f"Support-Busway-{sup_idx:03d}")
                sup_idx += 1

        # ---- space
        self.add_product("IfcSpace", (HALL_X1, HALL_Y1, 0.0), (HALL_X2, HALL_Y2, SOFFIT),
                         "Space-DataHall", "Data Hall", system="Shell", predefined="USERDEFINED",
                         pset={"__name__": "Pset_DCM_Space", "Type": "Data hall",
                             "ClearHeight": CLEAR_HEADROOM, "SoffitZ": SOFFIT,
                             "FloorZ": FF}, tag="Space-DataHall")

        # ---- spatial structure
        for i, (relating, related) in enumerate(((self.proj, [self.site]),
                                                 (self.site, [self.building]),
                                                 (self.building, [self.storey]))):
            self.f.create_entity("IfcRelAggregates", GlobalId=det_guid("agg-%d" % i),
                                 OwnerHistory=self.oh, RelatingObject=relating,
                                 RelatedObjects=list(related))
        all_els = [e for _, _, _, e in self.elements if not e.Name.startswith("Space")]
        self.f.create_entity("IfcRelContainedInSpatialStructure", GlobalId=det_guid("contain"),
                             OwnerHistory=self.oh, RelatingStructure=self.storey,
                             RelatedElements=list(all_els))
        space_els = [e for _, _, _, e in self.elements if e.Name.startswith("Space")]
        self.f.create_entity("IfcRelAggregates", GlobalId=det_guid("agg-space"),
                             OwnerHistory=self.oh, RelatingObject=self.storey,
                             RelatedObjects=list(space_els))

        # ---- distribution systems
        for sys in ("Tray System", "Busway System", "CHW System", "CRAHs", "PDUs",
                    "Sprinklers", "Supports", "Shell"):
            members = self.systems.get(sys, [])
            if not members:
                continue
            ent = self.f.create_entity("IfcSystem", GlobalId=det_guid("sys-" + sys),
                                       OwnerHistory=self.oh, Name=sys)
            self.f.create_entity("IfcRelAssignsToGroup", GlobalId=det_guid("assign-" + sys),
                                 OwnerHistory=self.oh, RelatedObjects=list(members),
                                 RelatingGroup=ent)
        return self

    # ------------------------------------------------------------------ verification
    @staticmethod
    def _overlap(box_a, box_b, tol=2.0):
        ox = min(box_a[3], box_b[3]) - max(box_a[0], box_b[0])
        oy = min(box_a[4], box_b[4]) - max(box_a[1], box_b[1])
        oz = min(box_a[5], box_b[5]) - max(box_a[2], box_b[2])
        return ox > tol and oy > tol and oz > tol

    def self_check(self):
        clashes = []
        n = len(self.elements)
        for i in range(n):
            la, ba, sa, _ = self.elements[i]
            if la.startswith("Space"):
                continue
            for j in range(i + 1, n):
                lb, bb, sb, _ = self.elements[j]
                if lb.startswith("Space") or sa == sb:
                    continue   # same-service junctions / space containment are intentional
                if {sa, sb} == {"Supports", "Busway System"}:
                    continue   # busway hangers bear on the busway by design
                if self._overlap(ba, bb, tol=2.0):
                    clashes.append((la, lb, sa, sb))
        return clashes

    def write(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f.write(path)


def main():
    m = Model().build()
    clashes = m.self_check()
    lengths = {"Tray System": 0.0, "Busway System": 0.0, "CHW System": 0.0}
    for _, box, sys, _ in m.elements:
        if sys in lengths:
            lengths[sys] += max(box[3] - box[0], box[4] - box[1], box[5] - box[2])
    print(f"elements: {len(m.elements)}  racks: {TOTAL_RACKS}")
    print(f"cross-service clashes (>2 mm): {len(clashes)}")
    for c in clashes[:20]:
        print("  CLASH", c)
    print("centreline lengths (mm):", {k: round(v, 1) for k, v in lengths.items()})
    print("tier gaps mm: tray<->CHW %.1f  CHW<->busway %.1f  tray<->busway %.1f"
          % (CHW_Z[0] - TRAY_Z[1], BUS_Z[0] - CHW_Z[1], BUS_Z[0] - TRAY_Z[1]))
    print("sprinkler clear plane: %.1f mm; worst service top: %.1f mm; "
          "min clearance below deflector: %.1f mm"
          % (SPRINKLER_PLANE, max(TRAY_Z[1], CHW_Z[1], BUS_Z[1]),
             SPRINKLER_Z - max(TRAY_Z[1], CHW_Z[1], BUS_Z[1])))
    m.write(OUT_PATH)
    print("wrote", OUT_PATH)


if __name__ == "__main__":
    main()
