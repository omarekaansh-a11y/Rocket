#!/usr/bin/env python3
"""
build_rocket_scene.py — Procedural Blender 3.x / 4.x hero scene builder.

Builds a weathered, industrial reusable rocket descending onto an elevated
circular landing platform with blast deflector louvers, articulated hydraulic
legs, waffle grid fins, ribbed LOX/RP-1 tanks, bolted interstage flange,
gimbaled regeneratively-cooled bell nozzle, multi-stage exhaust/smoke/fire
expulsion, ridged fractal terrain, distant procedural skyline, volumetric
clouds, sun god-rays, and three cameras.

Usage (headless CLI):
    blender --background --python blender/build_rocket_scene.py -- \
        --out-blend artifacts/blender/rocket_hero.blend \
        --render artifacts/blender/rocket_hero.png \
        --samples 64 \
        --res 1280x720

Usage (Blender GUI):
    Open this file in the Scripting workspace and press Run Script.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from typing import Iterable, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# Scene dimensions (shared with import_trajectory.py)
# ---------------------------------------------------------------------------
PLATFORM_RADIUS = 7.6
PLATFORM_THICKNESS = 1.15
PLATFORM_DECK_Z = 3.4
ROCKET_DEFAULT_Z = PLATFORM_DECK_Z + 2.85  # Hovering just above touchdown for hero shot
ROCKET_BODY_RADIUS = 1.05
ROCKET_HEIGHT = 9.2
LEG_COUNT = 4


# ---------------------------------------------------------------------------
# Blender 3.x / 4.x compatibility helpers
# ---------------------------------------------------------------------------
def _set_input(node: bpy.types.Node, names: Iterable[str], value) -> None:
    """Set the first matching input socket on a shader node."""
    for name in names:
        if name in node.inputs:
            node.inputs[name].default_value = value
            return


def _get_input(node: bpy.types.Node, names: Iterable[str]):
    for name in names:
        if name in node.inputs:
            return node.inputs[name]
    return None


def _get_or_create_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    if name in bpy.data.collections:
        col = bpy.data.collections[name]
    else:
        col = bpy.data.collections.new(name)
        target = parent if parent is not None else bpy.context.scene.collection
        target.children.link(col)
    return col


def _link_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)
    col.objects.link(obj)


def _shade_smooth(obj: bpy.types.Object) -> None:
    if obj.type != "MESH" or not obj.data.polygons:
        return
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()


def _shade_flat(obj: bpy.types.Object) -> None:
    if obj.type != "MESH" or not obj.data.polygons:
        return
    obj.data.polygons.foreach_set("use_smooth", [False] * len(obj.data.polygons))
    obj.data.update()


def _new_mesh_obj(name: str, bm: bmesh.types.BMesh, col: bpy.types.Collection,
                  mat: Optional[bpy.types.Material] = None, smooth: bool = True) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    _link_to_collection(obj, col)
    if mat is not None:
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
    if smooth:
        _shade_smooth(obj)
    else:
        _shade_flat(obj)
    return obj


def _new_empty(name: str, col: bpy.types.Collection, location=(0.0, 0.0, 0.0),
               display_type: str = "PLAIN_AXES", size: float = 1.0) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_type = display_type
    empty.empty_display_size = size
    empty.location = location
    _link_to_collection(empty, col)
    return empty


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# Procedural PBR Materials
# ---------------------------------------------------------------------------
def build_materials() -> dict:
    mats = {}

    # 1. Weathered stainless / aluminum rocket fuselage with soot gradient & AO
    mat_hull = bpy.data.materials.new("Mat_Rocket_Hull")
    mat_hull.use_nodes = True
    nt = mat_hull.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep_xyz.inputs["Vector"])

    # Noise for surface weathering / streaks
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    # Voronoi for subtle panel oxidation / pitting
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 26.0
    nt.links.new(tex_coord.outputs["Object"], vor.inputs["Vector"])

    # Scorch gradient near bottom of tanks
    map_soot = nt.nodes.new("ShaderNodeMapRange")
    map_soot.clamp = True
    map_soot.inputs["From Min"].default_value = 0.0
    map_soot.inputs["From Max"].default_value = 4.6
    map_soot.inputs["To Min"].default_value = 0.0
    map_soot.inputs["To Max"].default_value = 1.0
    nt.links.new(sep_xyz.outputs["Z"], map_soot.inputs["Value"])

    # Combine height gradient + noise for organic soot streaks
    mix_soot_mask = nt.nodes.new("ShaderNodeMath")
    mix_soot_mask.operation = "ADD"
    nt.links.new(map_soot.outputs["Result"], mix_soot_mask.inputs[0])

    noise_amp = nt.nodes.new("ShaderNodeMath")
    noise_amp.operation = "MULTIPLY"
    noise_amp.inputs[1].default_value = 0.35
    nt.links.new(noise.outputs["Fac"], noise_amp.inputs[0])
    nt.links.new(noise_amp.outputs["Value"], mix_soot_mask.inputs[1])

    ramp_hull = nt.nodes.new("ShaderNodeValToRGB")
    ramp_hull.color_ramp.elements[0].position = 0.12
    ramp_hull.color_ramp.elements[0].color = (0.045, 0.040, 0.036, 1.0)  # Heavy soot
    e1 = ramp_hull.color_ramp.elements.new(0.42)
    e1.color = (0.28, 0.25, 0.23, 1.0)  # Heat-tinted gunmetal
    ramp_hull.color_ramp.elements[1].position = 0.78
    ramp_hull.color_ramp.elements[1].color = (0.64, 0.65, 0.67, 1.0)  # Weathered steel
    nt.links.new(mix_soot_mask.outputs["Value"], ramp_hull.inputs["Fac"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.65
    nt.links.new(ramp_hull.outputs["Color"], ao.inputs["Color"])

    mix_ao = nt.nodes.new("ShaderNodeMix") if bpy.app.version >= (3, 4, 0) else nt.nodes.new("ShaderNodeMixRGB")
    if mix_ao.bl_idname == "ShaderNodeMix":
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.55
        nt.links.new(ramp_hull.outputs["Color"], mix_ao.inputs[6])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs[7])
        nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    else:
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Fac"].default_value = 0.55
        nt.links.new(ramp_hull.outputs["Color"], mix_ao.inputs["Color1"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["Color2"])
        nt.links.new(mix_ao.outputs["Color"], bsdf.inputs["Base Color"])

    _set_input(bsdf, ["Metallic"], 0.86)

    rough_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.15
    rough_ramp.color_ramp.elements[0].color = (0.68, 0.68, 0.68, 1.0)  # Soot is matte
    rough_ramp.color_ramp.elements[1].position = 0.78
    rough_ramp.color_ramp.elements[1].color = (0.26, 0.26, 0.26, 1.0)  # Clean metal shines
    nt.links.new(mix_soot_mask.outputs["Value"], rough_ramp.inputs["Fac"])
    nt.links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])

    bump_mix = nt.nodes.new("ShaderNodeMath")
    bump_mix.operation = "MULTIPLY_ADD"
    bump_mix.inputs[1].default_value = 0.65
    nt.links.new(noise.outputs["Fac"], bump_mix.inputs[0])
    nt.links.new(vor.outputs["Distance"], bump_mix.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.025
    nt.links.new(bump_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    mats["hull"] = mat_hull

    # 2. Dark carbon-fiber / titanium interstage & grid fins
    mat_dark = bpy.data.materials.new("Mat_Rocket_Interstage_Dark")
    mat_dark.use_nodes = True
    nt = mat_dark.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.015
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, ["Base Color"], (0.075, 0.08, 0.09, 1.0))
    _set_input(bsdf, ["Metallic"], 0.72)
    _set_input(bsdf, ["Roughness"], 0.38)
    mats["dark_metal"] = mat_dark

    # 3. Engine bell (heat-blued / oxidized Inconel + faint glowing interior)
    mat_nozzle = bpy.data.materials.new("Mat_Engine_Nozzle")
    mat_nozzle.use_nodes = True
    nt = mat_nozzle.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 14.0
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.08, 0.07, 0.08, 1.0)
    ramp.color_ramp.elements[1].color = (0.28, 0.20, 0.16, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    _set_input(bsdf, ["Metallic"], 0.94)
    _set_input(bsdf, ["Roughness"], 0.32)
    _set_input(bsdf, ["Emission Color", "Emission"], (1.0, 0.32, 0.05, 1.0))
    _set_input(bsdf, ["Emission Strength"], 0.35)
    mats["nozzle"] = mat_nozzle

    # 4. Landing deck — procedural bullseye, hazard chevrons, scorched concrete
    mat_deck = bpy.data.materials.new("Mat_Platform_Deck")
    mat_deck.use_nodes = True
    nt = mat_deck.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Radius r = sqrt(x^2 + y^2)
    x2 = nt.nodes.new("ShaderNodeMath"); x2.operation = "POWER"; x2.inputs[1].default_value = 2.0
    y2 = nt.nodes.new("ShaderNodeMath"); y2.operation = "POWER"; y2.inputs[1].default_value = 2.0
    nt.links.new(sep.outputs["X"], x2.inputs[0])
    nt.links.new(sep.outputs["Y"], y2.inputs[0])
    r2 = nt.nodes.new("ShaderNodeMath"); r2.operation = "ADD"
    nt.links.new(x2.outputs["Value"], r2.inputs[0])
    nt.links.new(y2.outputs["Value"], r2.inputs[1])
    rad = nt.nodes.new("ShaderNodeMath"); rad.operation = "SQRT"
    nt.links.new(r2.outputs["Value"], rad.inputs[0])

    # Concrete/steel noise
    c_noise = nt.nodes.new("ShaderNodeTexNoise")
    c_noise.inputs["Scale"].default_value = 5.5
    c_noise.inputs["Detail"].default_value = 12.0
    c_noise.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], c_noise.inputs["Vector"])

    # Normalize radius to [0, 1] across PLATFORM_RADIUS
    r_norm = nt.nodes.new("ShaderNodeMapRange")
    r_norm.clamp = True
    r_norm.inputs["From Min"].default_value = 0.0
    r_norm.inputs["From Max"].default_value = PLATFORM_RADIUS
    nt.links.new(rad.outputs["Value"], r_norm.inputs["Value"])

    # Radial bullseye color ramp (scorched center -> concrete -> white rings -> hazard rim)
    deck_ramp = nt.nodes.new("ShaderNodeValToRGB")
    deck_ramp.color_ramp.interpolation = "CONSTANT"
    elems = deck_ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.045, 0.042, 0.04, 1.0)  # Scorched blast center
    elems[1].position = 0.36
    elems[1].color = (0.19, 0.19, 0.20, 1.0)    # Dark weathered concrete
    e_ring1 = elems.new(0.42); e_ring1.color = (0.76, 0.73, 0.66, 1.0)  # Inner white ring
    e_mid = elems.new(0.47); e_mid.color = (0.21, 0.21, 0.22, 1.0)
    e_ring2 = elems.new(0.72); e_ring2.color = (0.82, 0.79, 0.72, 1.0)  # Outer white ring
    e_outer = elems.new(0.77); e_outer.color = (0.17, 0.17, 0.18, 1.0)
    e_haz = elems.new(0.88); e_haz.color = (0.88, 0.60, 0.07, 1.0)      # Hazard yellow rim
    nt.links.new(r_norm.outputs["Result"], deck_ramp.inputs["Fac"])

    # Angular stripes for hazard chevron rim (sin(atan2(y, x) * 18) > 0)
    ang = nt.nodes.new("ShaderNodeMath"); ang.operation = "ARCTAN2"
    nt.links.new(sep.outputs["Y"], ang.inputs[0])
    nt.links.new(sep.outputs["X"], ang.inputs[1])
    ang_mul = nt.nodes.new("ShaderNodeMath"); ang_mul.operation = "MULTIPLY"; ang_mul.inputs[1].default_value = 18.0
    nt.links.new(ang.outputs["Value"], ang_mul.inputs[0])
    ang_sin = nt.nodes.new("ShaderNodeMath"); ang_sin.operation = "SINE"
    nt.links.new(ang_mul.outputs["Value"], ang_sin.inputs[0])
    stripe_gt = nt.nodes.new("ShaderNodeMath"); stripe_gt.operation = "GREATER_THAN"; stripe_gt.inputs[1].default_value = 0.0
    nt.links.new(ang_sin.outputs["Value"], stripe_gt.inputs[0])

    haz_mask = nt.nodes.new("ShaderNodeMath"); haz_mask.operation = "GREATER_THAN"; haz_mask.inputs[1].default_value = 0.88
    nt.links.new(r_norm.outputs["Result"], haz_mask.inputs[0])
    haz_stripe = nt.nodes.new("ShaderNodeMath"); haz_stripe.operation = "MULTIPLY"
    nt.links.new(haz_mask.outputs["Value"], haz_stripe.inputs[0])
    nt.links.new(stripe_gt.outputs["Value"], haz_stripe.inputs[1])

    # Darken hazard black stripes
    mix_haz = nt.nodes.new("ShaderNodeMix") if bpy.app.version >= (3, 4, 0) else nt.nodes.new("ShaderNodeMixRGB")
    if mix_haz.bl_idname == "ShaderNodeMix":
        mix_haz.data_type = "RGBA"
        mix_haz.blend_type = "MIX"
        nt.links.new(haz_stripe.outputs["Value"], mix_haz.inputs["Factor"])
        nt.links.new(deck_ramp.outputs["Color"], mix_haz.inputs[6])
        mix_haz.inputs[7].default_value = (0.04, 0.04, 0.045, 1.0)
        deck_col_out = mix_haz.outputs[2]
    else:
        mix_haz.blend_type = "MIX"
        nt.links.new(haz_stripe.outputs["Value"], mix_haz.inputs["Fac"])
        nt.links.new(deck_ramp.outputs["Color"], mix_haz.inputs["Color1"])
        mix_haz.inputs["Color2"].default_value = (0.04, 0.04, 0.045, 1.0)
        deck_col_out = mix_haz.outputs["Color"]

    # Multiply weathered concrete noise into base color
    mix_grime = nt.nodes.new("ShaderNodeMix") if bpy.app.version >= (3, 4, 0) else nt.nodes.new("ShaderNodeMixRGB")
    if mix_grime.bl_idname == "ShaderNodeMix":
        mix_grime.data_type = "RGBA"
        mix_grime.blend_type = "MULTIPLY"
        mix_grime.inputs["Factor"].default_value = 0.45
        nt.links.new(deck_col_out, mix_grime.inputs[6])
        nt.links.new(c_noise.outputs["Color"], mix_grime.inputs[7])
        nt.links.new(mix_grime.outputs[2], bsdf.inputs["Base Color"])
    else:
        mix_grime.blend_type = "MULTIPLY"
        mix_grime.inputs["Fac"].default_value = 0.45
        nt.links.new(deck_col_out, mix_grime.inputs["Color1"])
        nt.links.new(c_noise.outputs["Color"], mix_grime.inputs["Color2"])
        nt.links.new(mix_grime.outputs["Color"], bsdf.inputs["Base Color"])

    _set_input(bsdf, ["Metallic"], 0.28)
    _set_input(bsdf, ["Roughness"], 0.52)

    d_bump = nt.nodes.new("ShaderNodeBump")
    d_bump.inputs["Strength"].default_value = 0.35
    d_bump.inputs["Distance"].default_value = 0.04
    nt.links.new(c_noise.outputs["Fac"], d_bump.inputs["Height"])
    nt.links.new(d_bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["deck"] = mat_deck

    # 5. Weathered structural steel (trusses, catwalk, railings)
    mat_steel = bpy.data.materials.new("Mat_Industrial_Steel")
    mat_steel.use_nodes = True
    nt = mat_steel.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, ["Base Color"], (0.14, 0.15, 0.17, 1.0))
    _set_input(bsdf, ["Metallic"], 0.82)
    _set_input(bsdf, ["Roughness"], 0.48)
    mats["steel"] = mat_steel

    # 6. Concrete piers
    mat_conc = bpy.data.materials.new("Mat_Concrete_Pier")
    mat_conc.use_nodes = True
    nt = mat_conc.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, ["Base Color"], (0.24, 0.23, 0.21, 1.0))
    _set_input(bsdf, ["Roughness"], 0.86)
    mats["concrete"] = mat_conc

    # 7. Floodlight / strobe beacon amber emissive
    mat_beacon = bpy.data.materials.new("Mat_Pad_Beacon")
    mat_beacon.use_nodes = True
    nt = mat_beacon.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, ["Base Color"], (1.0, 0.65, 0.15, 1.0))
    _set_input(bsdf, ["Emission Color", "Emission"], (1.0, 0.58, 0.12, 1.0))
    _set_input(bsdf, ["Emission Strength"], 14.0)
    mats["beacon"] = mat_beacon

    # 8. Multi-stage Exhaust Core (blackbody + mach-diamond wave emission)
    mat_plume_core = bpy.data.materials.new("Mat_Exhaust_Core")
    mat_plume_core.use_nodes = True
    nt = mat_plume_core.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.name = "Exhaust_Emission"
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix_sh.inputs[2])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Axial mach-diamond pulsing wave along Z
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 9.0
    wave.inputs["Distortion"].default_value = 1.6
    nt.links.new(tc.outputs["Generated"], wave.inputs["Vector"])

    # Combine Z height fade with wave
    core_mix = nt.nodes.new("ShaderNodeMath")
    core_mix.operation = "MULTIPLY"
    nt.links.new(sep.outputs["Z"], core_mix.inputs[0])
    nt.links.new(wave.outputs["Fac"], core_mix.inputs[1])

    ramp_fire = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp_fire.color_ramp.elements
    elems[0].position = 0.05; elems[0].color = (0.95, 0.24, 0.03, 1.0)
    elems[1].position = 0.72; elems[1].color = (1.0, 0.92, 0.72, 1.0)
    e_blue = elems.new(0.92); e_blue.color = (0.72, 0.88, 1.0, 1.0)
    nt.links.new(sep.outputs["Z"], ramp_fire.inputs["Fac"])
    nt.links.new(ramp_fire.outputs["Color"], emit.inputs["Color"])
    emit.inputs["Strength"].default_value = 42.0

    alpha_ramp = nt.nodes.new("ShaderNodeValToRGB")
    alpha_ramp.color_ramp.elements[0].position = 0.02
    alpha_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    alpha_ramp.color_ramp.elements[1].position = 0.35
    alpha_ramp.color_ramp.elements[1].color = (0.95, 0.95, 0.95, 1.0)
    nt.links.new(sep.outputs["Z"], alpha_ramp.inputs["Fac"])
    nt.links.new(alpha_ramp.outputs["Color"], mix_sh.inputs["Fac"])
    mats["exhaust_core"] = mat_plume_core

    # 9. Exhaust Outer Volumetric Smoke/Fire Envelope
    mat_plume_vol = bpy.data.materials.new("Mat_Exhaust_Volume")
    mat_plume_vol.use_nodes = True
    nt = mat_plume_vol.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pvol = nt.nodes.new("ShaderNodeVolumePrincipled")
    pvol.name = "Exhaust_Volume_Node"
    nt.links.new(pvol.outputs["Volume"], out.inputs["Volume"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    d_ramp = nt.nodes.new("ShaderNodeValToRGB")
    d_ramp.color_ramp.elements[0].position = 0.32
    d_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    d_ramp.color_ramp.elements[1].position = 0.72
    d_ramp.color_ramp.elements[1].color = (1.6, 1.6, 1.6, 1.0)
    nt.links.new(noise.outputs["Fac"], d_ramp.inputs["Fac"])
    nt.links.new(d_ramp.outputs["Color"], pvol.inputs["Density"])
    _set_input(pvol, ["Color"], (0.68, 0.56, 0.44, 1.0))
    _set_input(pvol, ["Emission Color"], (1.0, 0.46, 0.09, 1.0))
    _set_input(pvol, ["Emission Strength"], 3.8)
    _set_input(pvol, ["Blackbody Intensity"], 0.45)
    _set_input(pvol, ["Blackbody Tint"], (1.0, 0.62, 0.25, 1.0))
    mats["exhaust_volume"] = mat_plume_vol

    # 10. Ground-wash billowing smoke & particle puffs
    mat_smoke = bpy.data.materials.new("Mat_Smoke_Wash")
    mat_smoke.use_nodes = True
    nt = mat_smoke.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pvol = nt.nodes.new("ShaderNodeVolumePrincipled")
    nt.links.new(pvol.outputs["Volume"], out.inputs["Volume"])
    _set_input(pvol, ["Color"], (0.76, 0.74, 0.70, 1.0))
    _set_input(pvol, ["Density"], 0.85)
    _set_input(pvol, ["Anisotropy"], 0.35)
    mats["smoke"] = mat_smoke

    # 11. RCS cold-gas nitrogen puff
    mat_rcs = bpy.data.materials.new("Mat_RCS_Puff")
    mat_rcs.use_nodes = True
    nt = mat_rcs.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.88, 0.94, 1.0, 1.0)
    emit.inputs["Strength"].default_value = 7.5
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    mats["rcs"] = mat_rcs

    # 12. Ridged fractal terrain material
    mat_terrain = bpy.data.materials.new("Mat_Fractal_Terrain")
    mat_terrain.use_nodes = True
    nt = mat_terrain.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    t_noise = nt.nodes.new("ShaderNodeTexNoise")
    t_noise.inputs["Scale"].default_value = 0.25
    t_noise.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], t_noise.inputs["Vector"])
    t_ramp = nt.nodes.new("ShaderNodeValToRGB")
    t_ramp.color_ramp.elements[0].color = (0.09, 0.085, 0.08, 1.0)
    t_ramp.color_ramp.elements[1].color = (0.22, 0.20, 0.17, 1.0)
    nt.links.new(t_noise.outputs["Fac"], t_ramp.inputs["Fac"])
    nt.links.new(t_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    _set_input(bsdf, ["Roughness"], 0.92)
    t_bump = nt.nodes.new("ShaderNodeBump")
    t_bump.inputs["Strength"].default_value = 0.45
    t_bump.inputs["Distance"].default_value = 0.4
    nt.links.new(t_noise.outputs["Fac"], t_bump.inputs["Height"])
    nt.links.new(t_bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["terrain"] = mat_terrain

    # 13. Distant procedural skyline with emissive window grid
    mat_city = bpy.data.materials.new("Mat_City_Skyline")
    mat_city.use_nodes = True
    nt = mat_city.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    _set_input(bsdf, ["Base Color"], (0.06, 0.075, 0.10, 1.0))
    _set_input(bsdf, ["Roughness"], 0.55)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 18.0
    brick.inputs["Mortar Size"].default_value = 0.25
    brick.inputs["Color1"].default_value = (1.0, 0.80, 0.45, 1.0)
    brick.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    brick.inputs["Mortar"].default_value = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(tc.outputs["Generated"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], _get_input(bsdf, ["Emission Color", "Emission"]))
    _set_input(bsdf, ["Emission Strength"], 2.4)
    mats["city"] = mat_city

    # 14. Sparks / Embers
    mat_spark = bpy.data.materials.new("Mat_Sparks")
    mat_spark.use_nodes = True
    bsdf = mat_spark.node_tree.nodes["Principled BSDF"]
    _set_input(bsdf, ["Base Color"], (1.0, 0.55, 0.12, 1.0))
    _set_input(bsdf, ["Emission Color", "Emission"], (1.0, 0.48, 0.08, 1.0))
    _set_input(bsdf, ["Emission Strength"], 32.0)
    mats["spark"] = mat_spark

    # 15. Subtle volumetric god-ray cone
    mat_godray = bpy.data.materials.new("Mat_GodRay_Cone")
    mat_godray.use_nodes = True
    nt = mat_godray.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pvol = nt.nodes.new("ShaderNodeVolumePrincipled")
    _set_input(pvol, ["Color"], (1.0, 0.82, 0.58, 1.0))
    _set_input(pvol, ["Density"], 0.012)
    _set_input(pvol, ["Anisotropy"], 0.72)
    nt.links.new(pvol.outputs["Volume"], out.inputs["Volume"])
    mats["godray"] = mat_godray

    return mats


# ---------------------------------------------------------------------------
# Rocket Builder
# ---------------------------------------------------------------------------
def build_rocket(col: bpy.types.Collection, mats: dict) -> bpy.types.Object:
    root = _new_empty("Rocket_Root", col, location=(0.0, 0.0, ROCKET_DEFAULT_Z),
                      display_type="ARROWS", size=1.8)

    # --- Main corrugated / ribbed LOX & RP-1 tank body ---
    bm = bmesh.new()
    segs = 48
    rings = 32
    for iz in range(rings + 1):
        t = iz / rings
        z = 1.0 + t * 6.5
        # Subtle panel seam & corrugation ridges
        ridge = 0.018 * math.sin(t * math.pi * 24.0)
        if abs((t * 4.0) - round(t * 4.0)) < 0.03:
            ridge += 0.025  # Circumferential weld ring
        r = ROCKET_BODY_RADIUS + ridge
        for iseg in range(segs):
            ang = 2.0 * math.pi * iseg / segs
            bm.verts.new((r * math.cos(ang), r * math.sin(ang), z))
    bm.verts.ensure_lookup_table()
    for iz in range(rings):
        for iseg in range(segs):
            nseg = (iseg + 1) % segs
            v0 = bm.verts[iz * segs + iseg]
            v1 = bm.verts[iz * segs + nseg]
            v2 = bm.verts[(iz + 1) * segs + nseg]
            v3 = bm.verts[(iz + 1) * segs + iseg]
            bm.faces.new((v0, v1, v2, v3))
    tank_obj = _new_mesh_obj("Rocket_Tanks", bm, col, mats["hull"], smooth=True)
    tank_obj.parent = root

    # --- Vertical stringer ribs & external cable raceway ---
    bm = bmesh.new()
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        mat_xform = (
            Matrix.Translation(((ROCKET_BODY_RADIUS + 0.025) * math.cos(ang),
                                (ROCKET_BODY_RADIUS + 0.025) * math.sin(ang), 4.25))
            @ Matrix.Rotation(ang, 4, "Z")
            @ Matrix.Diagonal((0.04, 0.035, 6.2, 1.0))
        )
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat_xform)
    # Prominent cable raceway pipe along +X side
    race_xform = Matrix.Translation((ROCKET_BODY_RADIUS + 0.09, 0.0, 4.1))
    bmesh.ops.create_cube(bm, size=1.0,
                          matrix=race_xform @ Matrix.Diagonal((0.14, 0.22, 6.4, 1.0)))
    ribs_obj = _new_mesh_obj("Rocket_Stringers_Raceway", bm, col, mats["dark_metal"], smooth=False)
    ribs_obj.parent = root

    # --- Bolted interstage collar + hex bolts ---
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=48,
                          radius1=ROCKET_BODY_RADIUS + 0.06,
                          radius2=ROCKET_BODY_RADIUS + 0.06,
                          depth=0.95,
                          matrix=Matrix.Translation((0.0, 0.0, 7.85)))
    # Top and bottom bolted flange rings
    for fz in (7.38, 8.32):
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=48,
                              radius1=ROCKET_BODY_RADIUS + 0.13,
                              radius2=ROCKET_BODY_RADIUS + 0.13,
                              depth=0.09,
                              matrix=Matrix.Translation((0.0, 0.0, fz)))
        for b_i in range(28):
            bang = 2.0 * math.pi * b_i / 28.0
            bx = (ROCKET_BODY_RADIUS + 0.115) * math.cos(bang)
            by = (ROCKET_BODY_RADIUS + 0.115) * math.sin(bang)
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=6,
                                  radius1=0.025, radius2=0.025, depth=0.14,
                                  matrix=Matrix.Translation((bx, by, fz)))
    interstage_obj = _new_mesh_obj("Rocket_Interstage_Bolted", bm, col, mats["dark_metal"], smooth=False)
    interstage_obj.parent = root

    # --- Nose cone / ogive fairing + telemetry antenna masts ---
    bm = bmesh.new()
    og_rings = 16
    og_segs = 40
    for iz in range(og_rings + 1):
        t = iz / og_rings
        z = 8.32 + t * 2.15
        r = max(0.03, (ROCKET_BODY_RADIUS + 0.04) * math.cos(t * math.pi * 0.48))
        for iseg in range(og_segs):
            ang = 2.0 * math.pi * iseg / og_segs
            bm.verts.new((r * math.cos(ang), r * math.sin(ang), z))
    bm.verts.ensure_lookup_table()
    for iz in range(og_rings):
        for iseg in range(og_segs):
            nseg = (iseg + 1) % og_segs
            bm.faces.new((
                bm.verts[iz * og_segs + iseg],
                bm.verts[iz * og_segs + nseg],
                bm.verts[(iz + 1) * og_segs + nseg],
                bm.verts[(iz + 1) * og_segs + iseg],
            ))
    fairing_obj = _new_mesh_obj("Rocket_Fairing", bm, col, mats["hull"], smooth=True)
    fairing_obj.parent = root

    # Antenna masts
    bm = bmesh.new()
    for m_ang in (0.6, -0.6):
        mx = 0.62 * math.cos(m_ang)
        my = 0.62 * math.sin(m_ang)
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=8,
                              radius1=0.025, radius2=0.01, depth=1.1,
                              matrix=Matrix.Translation((mx, my, 9.75)))
    ant_obj = _new_mesh_obj("Rocket_Antennas", bm, col, mats["steel"], smooth=False)
    ant_obj.parent = root

    # --- 4 Hinged Waffle / Lattice Grid Fins ---
    for i in range(4):
        ang = math.radians(45 + i * 90)
        bm = bmesh.new()
        fin_w, fin_l, fin_h = 0.72, 1.05, 0.12
        # Outer frame
        for sx in (-fin_w * 0.5, fin_w * 0.5):
            bmesh.ops.create_cube(bm, size=1.0,
                                  matrix=Matrix.Translation((fin_l * 0.5, sx, 0.0))
                                  @ Matrix.Diagonal((fin_l, 0.06, fin_h, 1.0)))
        for sy in (0.0, fin_l):
            bmesh.ops.create_cube(bm, size=1.0,
                                  matrix=Matrix.Translation((sy, 0.0, 0.0))
                                  @ Matrix.Diagonal((0.06, fin_w + 0.06, fin_h, 1.0)))
        # Inner lattice crossbars
        for gx in range(1, 5):
            px = fin_l * gx / 5.0
            bmesh.ops.create_cube(bm, size=1.0,
                                  matrix=Matrix.Translation((px, 0.0, 0.0))
                                  @ Matrix.Diagonal((0.03, fin_w, fin_h * 0.9, 1.0)))
        for gy in (-0.24, -0.08, 0.08, 0.24):
            bmesh.ops.create_cube(bm, size=1.0,
                                  matrix=Matrix.Translation((fin_l * 0.5, gy, 0.0))
                                  @ Matrix.Diagonal((fin_l, 0.03, fin_h * 0.9, 1.0)))
        # Hinge actuator mount
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12,
                              radius1=0.14, radius2=0.14, depth=0.28,
                              matrix=Matrix.Rotation(math.pi * 0.5, 4, "Y"))
        fin_obj = _new_mesh_obj(f"Rocket_GridFin_{i}", bm, col, mats["dark_metal"], smooth=False)
        fin_obj.location = ((ROCKET_BODY_RADIUS + 0.08) * math.cos(ang),
                            (ROCKET_BODY_RADIUS + 0.08) * math.sin(ang), 7.62)
        fin_obj.rotation_euler = (0.0, 0.0, ang)
        fin_obj.parent = root

    # --- 4 Articulated Landing Legs with hydraulic pistons & footpads ---
    for i in range(LEG_COUNT):
        ang = math.radians(i * 90)
        pivot = _new_empty(f"Leg_Pivot_{i}", col,
                           location=((ROCKET_BODY_RADIUS + 0.02) * math.cos(ang),
                                     (ROCKET_BODY_RADIUS + 0.02) * math.sin(ang), 1.48),
                           display_type="PLAIN_AXES", size=0.35)
        pivot.rotation_euler = (0.0, 0.0, ang)
        pivot.parent = root

        bm = bmesh.new()
        # Main lower angled A-frame strut
        for sy in (-0.22, 0.22):
            m = (
                Matrix.Translation((1.15, sy * 0.5, -0.78))
                @ Matrix.Rotation(math.radians(56), 4, "Y")
                @ Matrix.Diagonal((0.11, 0.10, 2.75, 1.0))
            )
            bmesh.ops.create_cube(bm, size=1.0, matrix=m)
        # Upper hydraulic piston + sleeve
        piston_m = (
            Matrix.Translation((0.72, 0.0, 0.32))
            @ Matrix.Rotation(math.radians(122), 4, "Y")
        )
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12,
                              radius1=0.065, radius2=0.065, depth=1.95, matrix=piston_m)
        # Wide landing footpad
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16,
                              radius1=0.36, radius2=0.22, depth=0.14,
                              matrix=Matrix.Translation((2.22, 0.0, -1.52)))
        leg_obj = _new_mesh_obj(f"Rocket_Leg_{i}", bm, col, mats["dark_metal"], smooth=False)
        leg_obj.parent = pivot

    # --- Aft thrust structure skirt + Gimbaled Bell Nozzle ---
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=48,
                          radius1=ROCKET_BODY_RADIUS + 0.08,
                          radius2=ROCKET_BODY_RADIUS,
                          depth=0.58,
                          matrix=Matrix.Translation((0.0, 0.0, 0.85)))
    skirt = _new_mesh_obj("Rocket_ThrustSkirt", bm, col, mats["dark_metal"], smooth=True)
    skirt.parent = root

    gimbal = _new_empty("Engine_Gimbal", col, location=(0.0, 0.0, 0.72),
                        display_type="PLAIN_AXES", size=0.5)
    gimbal.parent = root

    bm = bmesh.new()
    nz_rings = 20
    nz_segs = 48
    for iz in range(nz_rings + 1):
        t = iz / nz_rings
        z = -1.18 * t
        r = 0.24 + 0.50 * (t ** 0.62) + 0.012 * math.sin(t * math.pi * 16.0)
        for iseg in range(nz_segs):
            ang = 2.0 * math.pi * iseg / nz_segs
            bm.verts.new((r * math.cos(ang), r * math.sin(ang), z))
    bm.verts.ensure_lookup_table()
    for iz in range(nz_rings):
        for iseg in range(nz_segs):
            nseg = (iseg + 1) % nz_segs
            bm.faces.new((
                bm.verts[iz * nz_segs + iseg],
                bm.verts[iz * nz_segs + nseg],
                bm.verts[(iz + 1) * nz_segs + nseg],
                bm.verts[(iz + 1) * nz_segs + iseg],
            ))
    # Stiffening hoops around nozzle
    for tz, tr in ((0.35, 0.52), (0.68, 0.65), (0.95, 0.75)):
        bmesh.ops.create_cone(bm, cap_ends=False, segments=48,
                              radius1=tr, radius2=tr, depth=0.05,
                              matrix=Matrix.Translation((0.0, 0.0, -1.18 * tz)))
    # Turbopump gas-generator exhaust pipe alongside bell
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16,
                          radius1=0.095, radius2=0.11, depth=1.05,
                          matrix=Matrix.Translation((0.62, 0.22, -0.52)))
    nozzle_obj = _new_mesh_obj("Rocket_BellNozzle", bm, col, mats["nozzle"], smooth=True)
    nozzle_obj.parent = gimbal

    # --- RCS Thruster Pods + Side Puff Meshes ---
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0,
                              matrix=Matrix.Diagonal((0.26, 0.24, 0.36, 1.0)))
        pod = _new_mesh_obj(f"Rocket_RCS_Pod_{side}", bm, col, mats["steel"], smooth=False)
        pod.location = (sx * (ROCKET_BODY_RADIUS + 0.14), 0.0, 8.05)
        pod.parent = root

        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16,
                              radius1=0.06, radius2=0.38, depth=1.45,
                              matrix=Matrix.Translation((sx * 0.72, 0.0, 0.0))
                              @ Matrix.Rotation(sx * math.pi * 0.5, 4, "Y"))
        puff = _new_mesh_obj(f"RCS_{side}_Puff", bm, col, mats["rcs"], smooth=True)
        puff.location = (sx * (ROCKET_BODY_RADIUS + 0.24), 0.0, 8.05)
        puff.scale = (0.01, 0.01, 0.01)  # Hidden by default until RCS fires
        puff.parent = root

    return root


# ---------------------------------------------------------------------------
# Elevated Circular Landing Platform (Hero Centerpiece)
# ---------------------------------------------------------------------------
def build_platform(col: bpy.types.Collection, mats: dict) -> bpy.types.Object:
    root = _new_empty("Platform_Root", col, location=(0.0, 0.0, 0.0),
                      display_type="CIRCLE", size=PLATFORM_RADIUS)

    # Thick circular landing deck
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=64,
                          radius1=PLATFORM_RADIUS, radius2=PLATFORM_RADIUS + 0.12,
                          depth=PLATFORM_THICKNESS,
                          matrix=Matrix.Translation((0.0, 0.0, PLATFORM_DECK_Z - PLATFORM_THICKNESS * 0.5)))
    deck_obj = _new_mesh_obj("Platform_Deck", bm, col, mats["deck"], smooth=True)
    deck_obj.parent = root

    # Heavy beveled steel outer rim ring + radial blast deflector louvers
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=64,
                          radius1=PLATFORM_RADIUS + 0.22, radius2=PLATFORM_RADIUS + 0.22,
                          depth=PLATFORM_THICKNESS + 0.14,
                          matrix=Matrix.Translation((0.0, 0.0, PLATFORM_DECK_Z - PLATFORM_THICKNESS * 0.5)))
    # Recessed blast deflector pit louvers underneath deck center
    for i in range(16):
        ang = 2.0 * math.pi * i / 16.0
        m = (
            Matrix.Translation((1.85 * math.cos(ang), 1.85 * math.sin(ang), PLATFORM_DECK_Z - PLATFORM_THICKNESS - 0.18))
            @ Matrix.Rotation(ang, 4, "Z")
            @ Matrix.Rotation(math.radians(32), 4, "Y")
            @ Matrix.Diagonal((2.2, 0.14, 0.48, 1.0))
        )
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    deflector_obj = _new_mesh_obj("Platform_Rim_Deflectors", bm, col, mats["steel"], smooth=False)
    deflector_obj.parent = root

    # 8 heavy angled steel truss piers + concrete footers anchored to ground
    bm_steel = bmesh.new()
    bm_conc = bmesh.new()
    for i in range(8):
        ang = 2.0 * math.pi * i / 8.0
        rx_top = (PLATFORM_RADIUS - 1.0) * math.cos(ang)
        ry_top = (PLATFORM_RADIUS - 1.0) * math.sin(ang)
        rx_bot = (PLATFORM_RADIUS + 0.7) * math.cos(ang)
        ry_bot = (PLATFORM_RADIUS + 0.7) * math.sin(ang)

        mid_x = 0.5 * (rx_top + rx_bot)
        mid_y = 0.5 * (ry_top + ry_bot)
        mid_z = 0.5 * (PLATFORM_DECK_Z - PLATFORM_THICKNESS + 0.55)
        vec = Vector((rx_top - rx_bot, ry_top - ry_bot, PLATFORM_DECK_Z - PLATFORM_THICKNESS - 0.55))
        length = vec.length
        quat = vec.normalized().to_track_quat("Z", "X")

        m_col = Matrix.Translation((mid_x, mid_y, mid_z)) @ quat.to_matrix().to_4x4() @ Matrix.Diagonal((0.46, 0.46, length, 1.0))
        bmesh.ops.create_cube(bm_steel, size=1.0, matrix=m_col)

        # Cross brace to adjacent pier
        nang = 2.0 * math.pi * ((i + 1) % 8) / 8.0
        p1 = Vector((rx_top, ry_top, PLATFORM_DECK_Z - PLATFORM_THICKNESS))
        p2 = Vector(((PLATFORM_RADIUS + 0.7) * math.cos(nang), (PLATFORM_RADIUS + 0.7) * math.sin(nang), 0.7))
        bvec = p2 - p1
        bmid = 0.5 * (p1 + p2)
        bquat = bvec.normalized().to_track_quat("Z", "X")
        m_brace = Matrix.Translation(bmid) @ bquat.to_matrix().to_4x4() @ Matrix.Diagonal((0.16, 0.16, bvec.length, 1.0))
        bmesh.ops.create_cube(bm_steel, size=1.0, matrix=m_brace)

        # Concrete footer pier
        bmesh.ops.create_cone(bm_conc, cap_ends=True, cap_tris=False, segments=8,
                              radius1=0.95, radius2=0.72, depth=1.1,
                              matrix=Matrix.Translation((rx_bot, ry_bot, 0.25)))

    piers_steel = _new_mesh_obj("Platform_Truss_Piers", bm_steel, col, mats["steel"], smooth=False)
    piers_steel.parent = root
    piers_conc = _new_mesh_obj("Platform_Concrete_Footers", bm_conc, col, mats["concrete"], smooth=False)
    piers_conc.parent = root

    # Perimeter catwalk railing stanchions & floodlight beacons
    bm_rail = bmesh.new()
    bm_beacons = bmesh.new()
    for i in range(24):
        ang = 2.0 * math.pi * i / 24.0
        px = (PLATFORM_RADIUS + 0.05) * math.cos(ang)
        py = (PLATFORM_RADIUS + 0.05) * math.sin(ang)
        bmesh.ops.create_cube(bm_rail, size=1.0,
                              matrix=Matrix.Translation((px, py, PLATFORM_DECK_Z + 0.55))
                              @ Matrix.Diagonal((0.06, 0.06, 1.1, 1.0)))
        if i % 3 == 0:
            # Taller strobe beacon / floodlight stanchion
            bmesh.ops.create_cube(bm_rail, size=1.0,
                                  matrix=Matrix.Translation((px, py, PLATFORM_DECK_Z + 1.15))
                                  @ Matrix.Diagonal((0.10, 0.10, 2.3, 1.0)))
            bmesh.ops.create_uvsphere(bm_beacons, u_segments=10, v_segments=8, radius=0.14,
                                      matrix=Matrix.Translation((px, py, PLATFORM_DECK_Z + 2.32)))

    rail_obj = _new_mesh_obj("Platform_Railings_Stanchions", bm_rail, col, mats["steel"], smooth=False)
    rail_obj.parent = root
    beacon_obj = _new_mesh_obj("Platform_Beacons", bm_beacons, col, mats["beacon"], smooth=True)
    beacon_obj.parent = root

    return root


# ---------------------------------------------------------------------------
# Exhaust Plume, Smoke Wash & Particle Systems
# ---------------------------------------------------------------------------
def build_exhaust_and_smoke(col: bpy.types.Collection, mats: dict, rocket_root: bpy.types.Object) -> None:
    gimbal = bpy.data.objects.get("Engine_Gimbal") or rocket_root

    # 1. Inner high-temperature glowing core cone (mach diamonds)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=32,
                          radius1=0.12, radius2=0.52, depth=3.8,
                          matrix=Matrix.Translation((0.0, 0.0, -3.05)))
    core_obj = _new_mesh_obj("Exhaust_Core_Plume", bm, col, mats["exhaust_core"], smooth=True)
    core_obj.parent = gimbal

    # 2. Outer billowing volumetric exhaust envelope
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=28,
                          radius1=0.55, radius2=1.35, depth=4.2,
                          matrix=Matrix.Translation((0.0, 0.0, -3.25)))
    vol_obj = _new_mesh_obj("Exhaust_Outer_Volume", bm, col, mats["exhaust_volume"], smooth=True)
    vol_obj.parent = gimbal

    # 3. Radial ground-wash expanding smoke ring on the elevated deck
    bm = bmesh.new()
    major_r = 3.2
    minor_r = 0.85
    u_seg, v_seg = 48, 16
    for iu in range(u_seg):
        u = 2.0 * math.pi * iu / u_seg
        for iv in range(v_seg):
            v = 2.0 * math.pi * iv / v_seg
            r = major_r + minor_r * math.cos(v)
            wobble = 0.22 * math.sin(u * 5.0) + 0.14 * math.cos(u * 9.0)
            bm.verts.new((r * math.cos(u), r * math.sin(u), PLATFORM_DECK_Z + 0.45 + minor_r * math.sin(v) * 0.55 + wobble))
    bm.verts.ensure_lookup_table()
    for iu in range(u_seg):
        nu = (iu + 1) % u_seg
        for iv in range(v_seg):
            nv = (iv + 1) % v_seg
            bm.faces.new((
                bm.verts[iu * v_seg + iv],
                bm.verts[nu * v_seg + iv],
                bm.verts[nu * v_seg + nv],
                bm.verts[iu * v_seg + nv],
            ))
    wash_obj = _new_mesh_obj("Exhaust_GroundWash_Ring", bm, col, mats["smoke"], smooth=True)

    # 4. Particle emitter for expanding smoke puffs (uses a low-poly icosphere instance)
    bm_puff = bmesh.new()
    bmesh.ops.create_icosphere(bm_puff, subdivisions=2, radius=0.55)
    puff_proto = _new_mesh_obj("Smoke_Puff_Proto", bm_puff, col, mats["smoke"], smooth=True)
    puff_proto.location = (0.0, 0.0, -50.0)
    puff_proto.hide_render = True

    bm_em = bmesh.new()
    bmesh.ops.create_circle(bm_em, cap_ends=True, radius=1.2, segments=20,
                            matrix=Matrix.Translation((0.0, 0.0, PLATFORM_DECK_Z + 0.25)))
    emitter = _new_mesh_obj("Exhaust_Smoke_Emitter", bm_em, col, mats["smoke"], smooth=False)
    mod = emitter.modifiers.new(name="SmokeWashParticles", type="PARTICLE_SYSTEM")
    psys = mod.particle_system
    pset = psys.settings
    pset.count = 140
    pset.frame_start = 1
    pset.frame_end = 250
    pset.lifetime = 55
    pset.emit_from = "FACE"
    pset.normal_factor = 1.6
    pset.object_align_factor = (0.0, 0.0, 0.5)
    pset.factor_random = 2.8
    pset.render_type = "OBJECT"
    pset.instance_object = puff_proto
    pset.particle_size = 1.15
    pset.size_random = 0.55

    # 5. Sparks / ember emitter right beneath engine bell
    bm_sp = bmesh.new()
    bmesh.ops.create_icosphere(bm_sp, subdivisions=1, radius=0.045)
    spark_proto = _new_mesh_obj("Spark_Proto", bm_sp, col, mats["spark"], smooth=True)
    spark_proto.location = (0.0, 0.0, -52.0)
    spark_proto.hide_render = True

    bm_sem = bmesh.new()
    bmesh.ops.create_circle(bm_sem, cap_ends=True, radius=0.45, segments=12,
                            matrix=Matrix.Translation((0.0, 0.0, -1.25)))
    spark_em = _new_mesh_obj("Exhaust_Sparks_Emitter", bm_sem, col, mats["spark"], smooth=False)
    spark_em.parent = gimbal
    smod = spark_em.modifiers.new(name="SparkParticles", type="PARTICLE_SYSTEM")
    sset = smod.particle_system.settings
    sset.count = 90
    sset.frame_start = 1
    sset.frame_end = 250
    sset.lifetime = 26
    sset.normal_factor = -8.5
    sset.factor_random = 3.2
    sset.render_type = "OBJECT"
    sset.instance_object = spark_proto
    sset.particle_size = 0.85

    # Turbulence force field for curling smoke
    bpy.ops.object.effector_add(type="TURBULENCE", location=(0.0, 0.0, PLATFORM_DECK_Z + 0.8))
    turb = bpy.context.active_object
    turb.name = "Exhaust_Turbulence_Field"
    turb.field.strength = 4.2
    turb.field.size = 2.6
    _link_to_collection(turb, col)

    # Engine glow point light illuminating the circular landing pad
    light_data = bpy.data.lights.new("Engine_Glow_Light", type="POINT")
    light_data.energy = 6800.0
    light_data.color = (1.0, 0.56, 0.22)
    light_data.shadow_soft_size = 1.4
    light_obj = bpy.data.objects.new("Engine_Glow_Light", light_data)
    light_obj.location = (0.0, 0.0, -1.85)
    light_obj.parent = gimbal
    _link_to_collection(light_obj, col)


# ---------------------------------------------------------------------------
# Surrounding Environment: Ridged Fractal Terrain, Distant City, God-Rays
# ---------------------------------------------------------------------------
def _ridged_fbm(x: float, y: float) -> float:
    val = 0.0
    amp = 1.0
    freq = 0.032
    for _ in range(4):
        n = math.sin(x * freq + math.cos(y * freq * 1.13)) * math.cos(y * freq - math.sin(x * freq * 0.87))
        ridge = 1.0 - abs(n)
        val += amp * (ridge * ridge)
        freq *= 2.05
        amp *= 0.48
    return val


def build_environment(col: bpy.types.Collection, mats: dict) -> None:
    # 1. Ridged fractal terrain with flat apron beneath the elevated pad
    bm = bmesh.new()
    size = 190.0
    res = 64
    half = size * 0.5
    verts = []
    for iy in range(res + 1):
        row = []
        y = -half + size * (iy / res)
        for ix in range(res + 1):
            x = -half + size * (ix / res)
            dist = math.hypot(x, y)
            apron_blend = min(1.0, max(0.0, (dist - 12.5) / 18.0))
            apron_blend = apron_blend * apron_blend * (3.0 - 2.0 * apron_blend)
            z = apron_blend * (_ridged_fbm(x, y) * 9.5 - 2.2)
            row.append(bm.verts.new((x, y, z)))
        verts.append(row)
    for iy in range(res):
        for ix in range(res):
            bm.faces.new((verts[iy][ix], verts[iy][ix + 1], verts[iy + 1][ix + 1], verts[iy + 1][ix]))
    _new_mesh_obj("Terrain_RidgedFractal", bm, col, mats["terrain"], smooth=True)

    # 2. Distant procedural skyline blocks (subtle horizon framing)
    rng = random.Random(42)
    bm = bmesh.new()
    for i in range(46):
        ang = math.radians(-165 + i * 7.2 + rng.uniform(-1.8, 1.8))
        dist = rng.uniform(76.0, 128.0)
        bx = dist * math.cos(ang)
        by = dist * math.sin(ang)
        bw = rng.uniform(4.5, 11.0)
        bd = rng.uniform(4.5, 10.5)
        bh = rng.uniform(12.0, 44.0)
        bmesh.ops.create_cube(bm, size=1.0,
                              matrix=Matrix.Translation((bx, by, bh * 0.5 - 1.5))
                              @ Matrix.Diagonal((bw, bd, bh, 1.0)))
    _new_mesh_obj("City_Skyline_Blocks", bm, col, mats["city"], smooth=False)

    # 3. Low warm sun light + subtle volumetric god-ray cone
    sun_data = bpy.data.lights.new("Sun_Key", type="SUN")
    sun_data.energy = 4.6
    sun_data.color = (1.0, 0.87, 0.72)
    sun_data.angle = math.radians(1.6)
    sun_obj = bpy.data.objects.new("Sun_Key", sun_data)
    sun_obj.rotation_euler = (math.radians(74), math.radians(-12), math.radians(38))
    _link_to_collection(sun_obj, col)

    fill_data = bpy.data.lights.new("Rim_Fill_Area", type="AREA")
    fill_data.energy = 950.0
    fill_data.color = (0.58, 0.76, 1.0)
    fill_data.size = 12.0
    fill_obj = bpy.data.objects.new("Rim_Fill_Area", fill_data)
    fill_obj.location = (-16.0, -14.0, 14.0)
    fill_obj.rotation_euler = (math.radians(52), 0.0, math.radians(-42))
    _link_to_collection(fill_obj, col)

    bm_ray = bmesh.new()
    bmesh.ops.create_cone(bm_ray, cap_ends=True, cap_tris=False, segments=24,
                          radius1=1.8, radius2=18.5, depth=46.0,
                          matrix=Matrix.Translation((14.0, 18.0, 14.0))
                          @ Matrix.Rotation(math.radians(-68), 4, "X")
                          @ Matrix.Rotation(math.radians(28), 4, "Z"))
    _new_mesh_obj("Atmosphere_GodRay_Cone", bm_ray, col, mats["godray"], smooth=True)


def setup_world() -> None:
    world = bpy.data.worlds.new("World_Rocket_Atmosphere")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Dusk-to-golden horizon sky ramp
    sky_ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = sky_ramp.color_ramp.elements
    elems[0].position = 0.0; elems[0].color = (0.38, 0.22, 0.14, 1.0)
    e_h = elems.new(0.14); e_h.color = (0.14, 0.18, 0.28, 1.0)
    elems[1].position = 0.65; elems[1].color = (0.025, 0.04, 0.085, 1.0)
    nt.links.new(sep.outputs["Z"], sky_ramp.inputs["Fac"])
    nt.links.new(sky_ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.15
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Subtle volumetric clouds / haze
    pvol = nt.nodes.new("ShaderNodeVolumePrincipled")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.08
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    mul_d = nt.nodes.new("ShaderNodeMath")
    mul_d.operation = "MULTIPLY"
    mul_d.inputs[1].default_value = 0.0022
    nt.links.new(noise.outputs["Fac"], mul_d.inputs[0])
    nt.links.new(mul_d.outputs["Value"], pvol.inputs["Density"])
    _set_input(pvol, ["Color"], (0.62, 0.68, 0.78, 1.0))
    _set_input(pvol, ["Anisotropy"], 0.45)
    nt.links.new(pvol.outputs["Volume"], out.inputs["Volume"])


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------
def _aim_camera(cam: bpy.types.Object, target: Tuple[float, float, float]) -> None:
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def build_cameras(col: bpy.types.Collection) -> bpy.types.Object:
    specs = [
        ("Camera_Hero", (-14.5, -15.5, 6.2), (0.0, 0.0, PLATFORM_DECK_Z + 4.4), 38.0),
        ("Camera_Orbit", (17.5, -16.5, 11.8), (0.0, 0.0, PLATFORM_DECK_Z + 3.2), 34.0),
        ("Camera_Overview", (-32.0, -36.0, 26.0), (0.0, 0.0, PLATFORM_DECK_Z + 2.0), 28.0),
    ]
    hero = None
    for name, loc, target, lens in specs:
        cdata = bpy.data.cameras.new(name)
        cdata.lens = lens
        cdata.clip_end = 500.0
        cobj = bpy.data.objects.new(name, cdata)
        cobj.location = loc
        _aim_camera(cobj, target)
        _link_to_collection(cobj, col)
        if hero is None:
            hero = cobj
    bpy.context.scene.camera = hero
    return hero


# ---------------------------------------------------------------------------
# Scene assembly & CLI
# ---------------------------------------------------------------------------
def configure_render(samples: int = 64, res: str = "1280x720") -> None:
    scene = bpy.context.scene
    width, height = [int(x) for x in res.lower().split("x")]
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 8
    scene.cycles.volume_bounces = 1
    scene.frame_start = 1
    scene.frame_end = 180


def build_scene(samples: int = 64, res: str = "1280x720") -> None:
    clear_scene()
    col_rocket = _get_or_create_collection("Rocket")
    col_plat = _get_or_create_collection("Platform")
    col_fx = _get_or_create_collection("Exhaust_And_Smoke")
    col_env = _get_or_create_collection("Environment")
    col_cam = _get_or_create_collection("Cameras")

    mats = build_materials()
    rocket_root = build_rocket(col_rocket, mats)
    build_platform(col_plat, mats)
    build_exhaust_and_smoke(col_fx, mats, rocket_root)
    build_environment(col_env, mats)
    setup_world()
    build_cameras(col_cam)
    configure_render(samples=samples, res=res)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build the Rocket Landing Blender hero scene.")
    parser.add_argument("--out-blend", type=str, default="", help="Output .blend path.")
    parser.add_argument("--render", type=str, default="", help="Output PNG render path.")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples.")
    parser.add_argument("--res", type=str, default="1280x720", help="Resolution WxH.")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    build_scene(samples=args.samples, res=args.res)

    if args.out_blend:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_blend)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out_blend))
        print(f"[build_rocket_scene] Saved blend file: {args.out_blend}")

    if args.render:
        os.makedirs(os.path.dirname(os.path.abspath(args.render)), exist_ok=True)
        bpy.context.scene.render.filepath = os.path.abspath(args.render)
        bpy.ops.render.render(write_still=True)
        print(f"[build_rocket_scene] Rendered image: {args.render}")


if __name__ == "__main__":
    main()
