"""Rebuild the pen-spinning scene from Unitree's public Dex5-S files.

Writes a file with the same keys that the author's eval.py reads.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

FINGERS = ["index_finger", "little_finger", "middle_finger", "ring_finger", "thumb"]
WRIST_POS = [0.0, 0.0, 0.09455411270433244]
WRIST_QUAT = [0.704416036605835, -0.06162841443029779, -0.06162841443029779, 0.7044160165996668]
SILICONE = {"solref": [0.010, 1.5], "solimp": [0.90, 0.95, 0.001, 0.5, 2]}
METAL = {"solref": [0.003, 1.0], "solimp": [0.95, 0.99, 0.0001, 0.5, 2]}


def quat(q):
    return [q.GetReal(), *q.GetImaginary()]


def frame(pos, rot):
    m = Gf.Matrix4d()
    m.SetRotate(Gf.Quatd(rot))
    m.SetTranslateOnly(Gf.Vec3d(pos))
    return m


def split(m):
    return list(m.ExtractTranslation()), quat(m.ExtractRotationQuat())


def add_meshes(spec, body, link, cache, mu):
    inverse = cache.GetLocalToWorldTransform(link).GetInverse()
    for prim in Usd.PrimRange(link):
        if prim.GetTypeName() != "Mesh" or "imu" in prim.GetName():
            continue
        solid = prim.HasAPI(UsdPhysics.CollisionAPI)
        mesh = UsdGeom.Mesh(prim)
        to_link = np.array(cache.GetLocalToWorldTransform(prim) * inverse)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        points = points @ to_link[:3, :3] + to_link[3, :3]
        soft = "silicone" in str(prim.GetPath()).split("/Links/")[1].split("/", 1)[1]
        name = str(prim.GetPath()).split("/Links/")[1].replace("/", "_")
        entry = spec.add_mesh(name=name, uservert=points.ravel())
        if not solid:
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
            index = np.array(mesh.GetFaceVertexIndicesAttr().Get())
            if (counts != 3).any():
                raise ValueError(f"{name}: expected triangles")
            entry.userface = index
            entry.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        geom = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, mass=0)
        if solid:
            surface = SILICONE if soft else METAL
            geom.friction = [mu[0] if soft else mu[1], 0.005, 0.0001]
            geom.condim = 6
            geom.solref, geom.solimp = surface["solref"], surface["solimp"]
            geom.group = 3
        else:
            geom.contype = geom.conaffinity = 0
            geom.group = 2
            geom.rgba = [0.16, 0.17, 0.20, 1] if soft else [0.72, 0.75, 0.79, 1]


def set_inertia(body, link):
    api = UsdPhysics.MassAPI(link)
    body.mass = api.GetMassAttr().Get()
    body.ipos = list(api.GetCenterOfMassAttr().Get())
    body.inertia = list(api.GetDiagonalInertiaAttr().Get())
    body.iquat = quat(api.GetPrincipalAxesAttr().Get())
    body.explicitinertial = True
    body.gravcomp = 1


def stiffen_limits(model, stiffness=1e4, damping=10.0):
    """Give joint limits Newton's default stiffness, using its own conversion formula."""
    hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    softness = 1 - model.jnt_solimp[hinges, 1]
    factor = model.dof_invweight0[model.jnt_dofadr[hinges]] * softness
    k, d = stiffness * factor, damping * factor
    model.jnt_solref[hinges, 0] = 2 / d
    model.jnt_solref[hinges, 1] = d / 2 / np.sqrt(k)


def build(source, diameter, mu, impratio):
    assets = source / "src/unitree_dex5s_pen_spin/assets"
    fitted = json.loads((assets / "dex5s_sysid_v2.json").read_text())
    rows = {j["name"]: j for j in fitted["joints"]}
    stage = Usd.Stage.Open(str(assets / "resources/dex5s_right/dex5s_right_hand.usd"))
    cache = UsdGeom.XformCache()
    root = "/Dex5sRightHand"

    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    opt = spec.option
    opt.timestep, opt.impratio, opt.tolerance = 0.005, impratio, 1e-4
    opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    opt.iterations, opt.ls_iterations = 100, 50
    opt.disableflags = mujoco.mjtDisableBit.mjDSBL_MULTICCD  # matches Newton's settings
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    world = spec.worldbody
    world.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], rgba=[0.90, 0.91, 0.93, 1])
    world.add_light(pos=[-0.3, -0.5, 1.2], dir=[0.2, 0.4, -1], diffuse=[0.6, 0.6, 0.6])

    palm = world.add_body(name="right_palm_link", pos=WRIST_POS, quat=WRIST_QUAT)
    bodies = {"right_palm_link": palm}
    link = stage.GetPrimAtPath(f"{root}/Links/right_palm_link")
    add_meshes(spec, palm, link, cache, mu)
    set_inertia(palm, link)

    joints = {name.GetName(): [] for name in stage.GetPrimAtPath(f"{root}/Links").GetChildren()}
    for prim in stage.GetPrimAtPath(f"{root}/Joints").GetChildren():
        if prim.GetTypeName() == "PhysicsRevoluteJoint":
            joint = UsdPhysics.RevoluteJoint(prim)
            parent = joint.GetBody0Rel().GetTargets()[0].name
            joints[parent].append(joint)

    order = []

    def grow(parent):
        # Alphabetical by finger: the order in which the 176 numbers are stored.
        children = [j for f in FINGERS for j in joints[parent] if f in j.GetPrim().GetName()]
        for joint in children:
            name = joint.GetPrim().GetName()
            child = joint.GetBody1Rel().GetTargets()[0].name
            f0 = frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            f1 = frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
            pos, rot = split(f1.GetInverse() * f0)
            body = bodies[parent].add_body(name=child, pos=pos, quat=rot)
            bodies[child] = body
            row = rows[name]["fitted"]
            hinge = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE)
            hinge.pos = list(joint.GetLocalPos1Attr().Get())
            hinge.axis = list(f1.TransformDir(Gf.Vec3d(1, 0, 0)))
            hinge.range = rows[name]["joint_limits_rad"]
            hinge.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            hinge.armature = row["armature"]
            hinge.damping = [row["viscous_friction"], 0, 0]
            hinge.frictionloss = row["friction"]
            hinge.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
            hinge.actfrcrange = [-row["effort_limit"], row["effort_limit"]]
            link = stage.GetPrimAtPath(f"{root}/Links/{child}")
            add_meshes(spec, body, link, cache, mu)
            set_inertia(body, link)
            order.append(name)
            grow(child)

    grow("right_palm_link")

    # The author's evaluator expects position and velocity motors in pairs.
    for name in order:
        row = rows[name]["fitted"]
        position = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        position.set_to_position(kp=row["stiffness"])
        velocity = spec.add_actuator(name=name + "_vel", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        velocity.set_to_velocity(kv=row["damping"])

    skip = set()
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI) and "/Links/" in str(prim.GetPath()):
            a = str(prim.GetPath()).split("/Links/")[1].split("/")[0]
            for other in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                b = str(other).split("/Links/")[1].split("/")[0]
                if a != b:
                    skip.add(tuple(sorted((a, b))))
    for a, b in sorted(skip):
        spec.add_exclude(bodyname1=a, bodyname2=b)

    pen = world.add_body(name="pen", pos=[-0.1, 0, 0.5])
    pen.add_freejoint(name="pen_freejoint")
    shaft = pen.add_geom(name="shaft", type=mujoco.mjtGeom.mjGEOM_CYLINDER)
    shaft.size = [diameter / 2, 0.115, 0]
    shaft.quat = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    shaft.mass, shaft.condim = 0.035, 6
    shaft.friction = [0, 0.005, 0.0001]
    shaft.solref, shaft.solimp = SILICONE["solref"], SILICONE["solimp"]
    shaft.rgba = [0.93, 0.36, 0.16, 1]
    model = spec.compile()
    stiffen_limits(model)
    table = [rows[n]["fitted"] for n in order]
    return model, {
        "static": np.array([r["friction"] for r in table]),
        "dynamic": np.array([r["dynamic_friction"] for r in table]),
        "speed": np.array(fitted["friction_transition_speed"]),
    }, skip


def to_bytes(model):
    buffer = np.empty(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="clone of unitree_dex5s_pen_spin")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mu", type=float, nargs=2, default=[0.8, 0.3], help="silicone and metal friction")
    parser.add_argument("--impratio", type=float, default=10)
    args = parser.parse_args()
    thin, friction, skip = build(args.source, 0.016, args.mu, args.impratio)
    thick, _, _ = build(args.source, 0.0176, args.mu, args.impratio)
    np.savez_compressed(args.output, mjb=to_bytes(thin), mjb_thick=to_bytes(thick), **friction)
    print(f"{thin.nbody} bodies, {thin.nq} qpos, {thin.nu} motors, {len(skip)} ignored pairs")
    print("first body:", thin.body(1).name, "| last body:", thin.body(thin.nbody - 1).name)


if __name__ == "__main__":
    main()
