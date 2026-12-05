"""The harness: the only thing the agent can call to move the robot.

Every motion goes plan -> (preview) -> execute. A plan comes from MoveIt (collision-checked
against the robot itself, the table, the scene model's objects (scene.py) and, if enabled, the
depth camera's OctoMap). The harness looks at the scene before and after every motion. On top of MoveIt the harness adds its own policy checks (harness.yaml):
the tool must stay inside the workspace box, the tool's speed is capped, and a plan can only be
executed while it is fresh, the arm is still where it starts and the scene has not changed.

Where the tool is, and which joint angles put it somewhere, is asked of the arm model (arm.py): poses
given and reported here are true poses, joint angles are the encoders'.

Errors the agent should react to are raised as HarnessError with a message that says what to fix.
"""

import contextlib
import itertools
import math
import os
import sys
import termios
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.msg import MoveItErrorCodes
from sensor_msgs.msg import JointState

from . import geometry as G
from .arm import Arm, MoveItArm
from .ros_client import MoveItClient, RosError
from .assist import AssistMixin
from .calibration import CalibMixin
from .lidar import build_lidar_monitor
from .plan import Plan
from .scene import HarnessError, SceneMixin

cv2.setNumThreads(2)  # OpenCV otherwise wakes a thread on every core for each small call: they belong to the arm's control loop

ERR = {v: k for k, v in MoveItErrorCodes.__dict__.items() if k.isupper() and isinstance(v, int)}

def _err(code):
    return ERR.get(code, str(code))


def merged(cfg, over):
    """`cfg` with `over` laid on top: a dict is merged key by key, anything else replaces (None: left out)."""
    if not over:
        return cfg
    return {**cfg, **{k: merged(cfg[k], v) if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v for k, v in over.items()}}


class Harness(SceneMixin, CalibMixin, AssistMixin):
    def __init__(self, cfg_path=None, workdir=None, world=None, allow_truth=False, confirm=False, arm_name=None, prefix="", shared=None, T_world_base=None, overrides=None):
        """One arm. Alone: nothing after `confirm`. In the cell (cell.py): `arm_name` is its planning group, `prefix` what its
        links, joints and controllers start with, `T_world_base` where its own frame stands in the cell frame, and `shared`
        another arm's harness whose ROS client, scene model and table it uses. Positions in and out are then in the cell frame."""
        cfg_path = self._resolve_cfg(cfg_path or os.environ.get("RUA_CONFIG") or "so101_pgripper")
        self.cfg, self.cfg_name = merged(yaml.safe_load(Path(cfg_path).read_text()), overrides), Path(cfg_path).stem   # overrides: what the cell changes (cell.yaml)
        self.workdir = Path(workdir or os.environ.get("RUA_WORKDIR", Path.home() / ".rua"))
        (self.workdir / "images").mkdir(parents=True, exist_ok=True)
        self.in_cell, self.name, self.peers = arm_name is not None, arm_name or self.cfg_name, [self]   # peers: every arm of the cell (cell.py fills it)
        c = self.cfg   # the arm's names as they are in the model it is part of
        c["tcp_link"], c["base_link"] = prefix + c["tcp_link"], prefix + c.get("base_link", "base_link")
        c["touch_links"] = [prefix + l for l in c["touch_links"]]
        if c.get("table_links"):
            c["table_links"] = [prefix + l for l in c["table_links"]]
        if c.get("capsule_links"):
            c["capsule_links"] = [prefix + l for l in c["capsule_links"]]
        if (c.get("perception") or {}).get("wrist"):
            c["perception"]["wrist"]["link"] = prefix + c["perception"]["wrist"].get("link", "camera_optical_frame")
        self.group, self.tcp, self.gripper_joint = arm_name or c["arm_group"], c["tcp_link"], prefix + "gripper"
        self.shared = shared
        self.ros = shared.ros if shared else MoveItClient()
        self.ros.wait_ready()
        self.link = self.ros.arm(self.name, (prefix + "arm_controller", prefix + "gripper_controller"), self.gripper_joint)   # its controllers, gripper, servo-reading age
        self.arm = Arm(MoveItArm(self.ros, self.group, self.tcp, None if self.in_cell else self.cfg.get("frame")), self.cfg["named_poses"].values())  # where the tool is: arm.py
        self.arm.margin = math.radians(self.cfg.get("joint_margin_deg", 0.0))   # poses and grasps keep this far from the ends of each joint's range
        # This arm's own frame in the frame positions are given in. In the cell it is read from the robot model itself
        # (the link `<arm>_root`), so it is always the base pose MoveIt plans with; one arm alone: the same frame.
        if T_world_base is None and self.in_cell:
            root = f"{arm_name}_root"
            T_world_base = self.arm.kin.fk(self.q_now(), [root])[root]
        self.T_wb = np.eye(4) if T_world_base is None else np.asarray(T_world_base, float)
        self.T_bw = np.linalg.inv(self.T_wb)
        self.plans = {}
        self._ids = itertools.count(1)
        self.log = []
        self.allow_truth = bool(allow_truth)
        self.confirm = bool(confirm)
        self._init_scene(world or os.environ.get("RUA_WORLD"))
        self._perceive()
        self._lidar = shared._lidar if shared is not None else build_lidar_monitor(
            self.cfg, ros_node=self.ros.node, on_stop=self._lidar_stop, cfg_dir=Path(cfg_path).parent
        )

    @staticmethod
    def _resolve_cfg(name):
        """A path, or the name of a robot config shipped in rua_agent/config (so101_pgripper, elrobot)."""
        if os.path.isfile(name):
            return name
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory("rua_agent"), "config", f"{name}.yaml")

    scene_version = property(lambda self: self.scene.version, lambda self, v: setattr(self.scene, "version", v))   # one count for all arms of a cell

    def q_now(self):
        q, _ = self.ros.joint_positions()
        return q

    # ------------------------------------------------------------------ reading
    def _pct(self, rad):
        g = self.cfg["gripper"]
        return float(np.clip(100.0 * (rad - g["closed"]) / (g["open"] - g["closed"]), 0, 100))

    def observe(self):
        """The robot now. Angles in degrees, lengths in metres, the gripper in percent open."""
        q = self.q_now()
        T = self.arm.pose(q)
        pct = self._pct(q.get(self.gripper_joint, float("nan")))
        return {
            "q": {j: round(math.degrees(q[j]), 2) for j in self.arm.joints},
            "gripper": round(pct, 1), "jaw_opening_m": round(self.cfg["gripper"]["jaw_max_m"] * pct / 100, 4),
            "jaw_max_m": self.cfg["gripper"]["jaw_max_m"],
            "tcp": {"pos": T[:3, 3].round(4).tolist(), "quat": G.quat_from_matrix(T[:3, :3]).round(4).tolist(),
                    "approach": T[:3, 2].round(3).tolist(), "jaw_yaw_deg": round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 1)},
            "held": self.scene.held,
            "objects": self.objects(),
            "workspace": self.cfg["workspace"],
            "joint_limits": {j: [round(math.degrees(a), 1), round(math.degrees(b), 1)] for j, (a, b) in self.arm.limits.items()},
            "named_poses": sorted(self.cfg["named_poses"]),
            "plans": sorted(self.plans),
            "notes": list(self.scene.notes),
            "lidar": self._lidar.status() if self._lidar is not None else None,
        }

    def view_state(self, perceive=False, urdf=False, only_cams=None):
        """Everything the Rerun viewer (`rua view`) draws, in one call. Not for the agent: it changes nothing, except
        that `perceive` looks at the scene again (the server only passes it on while no other call is running)."""
        if perceive:
            self._perceive()
        q = self.q_now()
        T = self.arm.pose(q)
        cams = {}
        self._sync_world()
        for name, c in self.cams.items():
            if only_cams is not None and name not in only_cams:   # the cell asks each arm only for the cameras no other arm has shown
                continue
            img, K, size = c.pinhole()  # the viewer draws through a plain pinhole: the lens distortion taken out
            d = c.depth(fresh=False)
            Tc = c.pose(T)
            cams[name] = {"jpeg": cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), "K": K.tolist(), "size": list(size),
                          "T_world_cam": None if Tc is None else np.asarray(Tc).tolist(), "depth": None if d is None else d[::2, ::2].astype(np.float16),
                          "nominal": c.on_tool and c.T is None}  # until calibrate_wrist() has run: where the URDF mounts it, good to about a centimetre
        plan = None
        if self.plans:  # the newest plan is drawn until it has run (a plan that ran is forgotten)
            p = list(self.plans.values())[-1]
            plan = {"id": p.id, "ok": p.ok, "kind": p.kind, "made": p.made, "arm": self.name, "steps": [int(i) for i in p.sample(40)], "n": len(p.qs),
                    "issues": [i["message"] for i in p.issues], "tcp": [t.tolist() for t in p.poses(40)]}
        ws = self.cfg["workspace"]
        out = {"robot": self.cfg_name, "q": {j: float(v) for j, v in self.arm.true(q).items()},  # true angles: the twin then lies on the arm in the pictures
               "tcp": T.tolist(), "gripper": self._pct(q.get(self.gripper_joint, float("nan"))) / 100,
               "jaw_max": self.cfg["gripper"]["jaw_max_m"], "box": [*ws["x"], *ws["y"]], "table_z": self.cfg["table_z"], "objects": self.objects(), "held": self.scene.held and self.scene.held["id"],
               "plan": plan, "grasp": self._grasp, "last": [str(x) for x in self.log[-1]] if self.log else [], "notes": list(self.scene.notes), "cams": cams,
               "board": None if self.T_base_board is None else self.T_base_board.tolist(), "gripper_tag": (self.cfg.get("calibration") or {}).get("gripper_marker", {}).get("id")}
        c = self.cams.get("scene")   # the visible area: what the camera that looks for objects sees of the table
        out["areas"] = {f"{self.name}'s scene camera": self._visible_area(c, self.cfg["table_z"])} if c is not None and c.T is not None else {}
        if urdf:
            out["urdf"] = self.ros.urdf
        return out

    # ------------------------------------------------------------------ planning
    def _speed(self, speed):
        s = self.cfg["default_speed"] if speed is None else float(speed)
        if not 0 < s <= self.cfg["max_speed"]:
            raise HarnessError(f"speed must be in (0, {self.cfg['max_speed']}]")
        if self._lidar is not None:
            s = min(self.cfg["max_speed"], s * self._lidar.speed_scale())
        return s

    def _pose_msg(self, pos, quat):
        p = Pose(position=Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                 orientation=Quaternion(x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])))
        return p

    def _check_target(self, pos):
        ws = self.cfg["workspace"]
        own = self.T_bw[:3, :3] @ np.asarray(pos, float) + self.T_bw[:3, 3]   # the box is in the arm's own frame
        if not G.in_box(own, ws):
            raise HarnessError(f"target {np.round(pos, 3).tolist()} is outside the workspace box {ws}"
                               + (f" of {self.name} (there the target is {own.round(3).tolist()}; cell.who_reaches says which arm can)" if self.in_cell else ""))

    def reaches(self, pos, lift=0.03):
        """Whether this arm can bring its tool to `pos` (a point on the table or an object's centre: tried `lift` above it)
        from above or leaning, obstacles aside. For choosing an arm, not for planning."""
        p = np.asarray(pos, float) + [0, 0, lift]
        if not G.in_box(self.T_bw[:3, :3] @ p + self.T_bw[:3, 3], self.cfg["workspace"]):
            return False
        seed = {j: v for j, v in self.q_now().items() if j in self.arm.joints}
        return any(self.arm.reach(p, self._tool_quat(p, pitch), seed, tries=2, tol_m=0.005, tol_deg=5.0, collisions=False) is not None for pitch in (90, 60, 45, 30))

    # ------------------------------------------------------------------ rules between the arms of a cell
    def _others(self):
        """Where the other arms' joints are now: a plan was checked against them standing there."""
        q = self.q_now()
        return {j: q[j] for h in self.peers if h is not self for j in h.arm.joints}

    def _others_moved(self, p):
        """Why plan `p` may not run any more because another arm has moved since it was made, or None."""
        q = self.q_now()
        moved = sorted({h.name for h in self.peers if h is not self for j in h.arm.joints if abs(q[j] - p.others.get(j, q[j])) > math.radians(0.5)})
        return f"plan {p.id} was checked with {', '.join(moved)} standing elsewhere: {'it has' if len(moved) == 1 else 'they have'} moved since. Plan again." if moved else None

    @contextlib.contextmanager
    def _motion(self):
        """One arm of a cell moves at a time: its plan was checked against the others standing still."""
        busy = getattr(self.ros, "moving", None)
        if busy and busy != self.name:
            raise HarnessError(f"{busy} is moving: one arm at a time. Wait for it to finish, or stop() it. Nothing was moved.")
        self.ros.moving = self.name
        try:
            yield
        finally:
            self.ros.moving = busy

    def _tool_quat(self, pos, pitch_deg=90.0, yaw_deg=None):
        """geometry.tool_orientation for this arm: the approach leans in the vertical plane through the arm's own base, and a
        jaw yaw is given in the frame positions are given in."""
        yaw = None if yaw_deg is None else yaw_deg - math.degrees(math.atan2(self.T_wb[1, 0], self.T_wb[0, 0]))
        own = G.tool_orientation(self.T_bw[:3, :3] @ np.asarray(pos, float) + self.T_bw[:3, 3], pitch_deg, yaw)
        return G.quat_from_matrix(self.T_wb[:3, :3] @ G.matrix_from_quat(own))

    def solve_ik(self, pos, pitch_deg=90.0, yaw_deg=None, quat=None):
        """Joint angles (deg) that put the tool at `pos` with the given approach. Raises if unreachable."""
        pos = np.asarray(pos, float)
        self._check_target(pos)
        quat = self._tool_quat(pos, pitch_deg, yaw_deg) if quat is None else np.asarray(quat, float)
        q = self.arm.reach(pos, quat, {j: v for j, v in self.q_now().items() if j in self.arm.joints}, tries=8, tol_m=0.005, tol_deg=5.0)
        if q is None:
            raise HarnessError(f"no collision-free IK for pos={pos.round(3).tolist()} pitch={pitch_deg} yaw={yaw_deg}. "
                               "Either the target is inside an obstacle (one you registered, or one the depth camera sees), "
                               "or the arm cannot point that way there: straight down only works low and close to the base, "
                               "so try a lower pitch (45-70), another yaw, or a point nearer the base.")
        return {j: q[j] for j in self.arm.joints}

    def ik(self, pos, pitch_deg=90.0, yaw_deg=None, quat=None):
        return {j: round(math.degrees(v), 3) for j, v in self.solve_ik(pos, pitch_deg, yaw_deg, quat).items()}

    def plan_pose(self, pos, pitch_deg=90.0, yaw_deg=None, quat=None, speed=None):
        """Plan a collision-free motion (any path) that ends with the tool at `pos`."""
        q = self.solve_ik(pos, pitch_deg, yaw_deg, quat)
        return self.plan_joints(q, speed, _kind=f"pose {np.round(pos, 3).tolist()} pitch={pitch_deg} yaw={yaw_deg}", _rad=True)

    def plan_joints(self, q, speed=None, _kind=None, _rad=False):
        """Plan to joint angles in degrees (dict by name, or list in arm order)."""
        if not isinstance(q, dict):
            if len(q) != len(self.arm.joints):
                raise HarnessError(f"this arm has {len(self.arm.joints)} joints: {self.arm.joints}")
            q = dict(zip(self.arm.joints, q))
        if not _rad:
            q = {j: math.radians(v) for j, v in q.items()}
        for j, v in q.items():
            if j not in self.arm.limits:
                raise HarnessError(f"unknown joint '{j}'. Arm joints: {self.arm.joints}")
            lo, hi = self.arm.limits[j]
            if not lo <= v <= hi:
                raise HarnessError(f"{j}={math.degrees(v):.1f} deg is outside its limits [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}]")
        now = self.q_now()
        q = {**{j: now[j] for j in self.arm.joints}, **q}  # joints not named stay where they are: MoveIt would put them anywhere
        code, traj = self.ros.plan_joints(self.group, q, self._speed(speed))
        if code != MoveItErrorCodes.SUCCESS:
            raise HarnessError(f"MoveIt could not plan: {_err(code)}. The goal may be in collision or boxed in by obstacles.")
        return self._register(traj, _kind or "joints")

    def plan_named(self, name, speed=None):
        named = self.cfg["named_poses"]
        if name not in named:
            raise HarnessError(f"known poses: {sorted(named)}")
        return self.plan_joints(named[name], speed, _kind=f"named {name}", _rad=True)

    def plan_line(self, pos, pitch_deg=90.0, yaw_deg=None, quat=None, speed=None):
        """Plan a straight-line tool motion to `pos` (for approaching and leaving a grasp)."""
        pos = np.asarray(pos, float)
        self._check_target(pos)
        if quat is None:
            if yaw_deg is None and abs(pitch_deg - 90) < 1e-6:
                T = self.arm.pose(self.q_now())  # keep the current jaw yaw for a vertical move
                quat = G.quat_from_matrix(T[:3, :3])
            else:
                quat = self._tool_quat(pos, pitch_deg, yaw_deg)
        sp = self._speed(speed)
        # our own walk, not Pilz LIN (5 Dec: the operator's call): a reach every 5 mm seeded with the previous step, rejecting
        # flips, then the joint path timed. Straight in the true angles, so the joint offsets need no special case.
        q0 = self.q_now()
        start = self.arm.pose(q0)[:3, 3]
        n = max(2, int(math.ceil(np.linalg.norm(pos - start) / 0.005)))
        path = [np.array([q0[j] for j in self.arm.joints])]
        for i in range(1, n + 1):
            p = start + (pos - start) * i / n
            q = self.arm.reach(p, quat, dict(zip(self.arm.joints, path[-1])), tries=6, max_jump=0.35,
                               tol_m=self.cfg.get("ik_tol_m", 0.003), tol_deg=self.cfg.get("ik_tol_deg", 3.0))
            if q is None:
                raise HarnessError(f"straight line blocked after {100 * (i - 1) / n:.0f}% of the way at {p.round(3).tolist()}: "
                                   "something is in the way, or the arm cannot keep that orientation along the line.")
            path.append(np.array([q[j] for j in self.arm.joints]))
        # straight lines are for approaching and leaving contact: cap the tool at 0.2 m/s x speed
        traj = self._time_path(np.array(path), sp, min_seg=np.linalg.norm(pos - start) / n / (0.2 * sp))
        return self._register(traj, f"line to {pos.round(3).tolist()}")

    def plan_swivel(self, joint, deg, speed=None):
        """Turn one joint by `deg` while the other joints hold the tool where it is (7-joint arms: the elbow swings)."""
        if len(self.arm.joints) < 7:
            raise HarnessError("only a 7-joint arm can move its joints without moving its tool")
        if joint not in self.arm.joints:
            raise HarnessError(f"unknown joint '{joint}'. Arm joints: {self.arm.joints}")
        q0 = self.q_now()
        T0 = self.arm.pose(q0)
        k = self.arm.joints.index(joint)
        rest = [i for i in range(len(self.arm.joints)) if i != k]

        def err(q):  # tool pose error, 6-vector: position (m) and small rotation (rad)
            T = self.arm.pose(dict(zip(self.arm.joints, q)))
            R = T0[:3, :3] @ T[:3, :3].T
            return np.concatenate([T0[:3, 3] - T[:3, 3], 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])])

        q = np.array([q0[j] for j in self.arm.joints])
        n = max(2, int(math.ceil(abs(deg) / 2)))  # 2-degree steps
        path = [q.copy()]
        quat = G.quat_from_matrix(T0[:3, :3])
        for i in range(1, n + 1):
            q[k] += math.radians(deg) / n
            for _ in range(10):  # damped Newton on the other six joints, steps capped: near-singular poses would fling them
                e = err(q)
                D = np.column_stack([(err(q + 1e-4 * np.eye(len(q))[c]) - e) / 1e-4 for c in rest])
                dq = D.T @ np.linalg.solve(D @ D.T + 1e-4 * np.eye(6), e)
                q[rest] -= dq * min(1.0, 0.1 / max(np.abs(dq).max(), 1e-12))
            e = err(q)
            bad = [j for j, v in zip(self.arm.joints, q) if not self.arm.limits[j][0] <= v <= self.arm.limits[j][1]]
            if np.linalg.norm(e[:3]) > 0.002 or np.degrees(np.linalg.norm(e[3:])) > 1.0 or bad:
                raise HarnessError(f"{joint} can turn only {deg * (i - 1) / n:+.0f} deg with the tool held still"
                                   + (f": {bad} would pass their limits" if bad else ": the other joints cannot make up for it"))
            if self.arm.reach(T0[:3, 3], quat, dict(zip(self.arm.joints, q)), tries=1, max_jump=0.05) is None:  # collision-free here?
                raise HarnessError(f"swivel blocked after {deg * (i - 1) / n:+.0f} deg of {joint}: the arm would hit something")
            path.append(q.copy())
        return self._register(self._time_path(np.array(path), self._speed(speed)), f"swivel {joint} {deg:+.0f} deg, tool held")

    def _time_path(self, path, speed, min_seg=0.02):
        """Time a dense joint path: each segment as slow as the slowest joint needs (velocity
        limit x speed), with the first and last 20% eased in and out."""
        from moveit_msgs.msg import RobotTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        vmax = np.array([self.arm.vel_limits.get(j, 1.5) for j in self.arm.joints]) * speed
        d = np.abs(np.diff(path, axis=0))
        seg = np.maximum((d / vmax).max(axis=1), min_seg)
        k = len(seg)
        ease = np.ones(k)
        m = max(1, k // 5)
        for i in range(m):
            f = 1.0 + 2.0 * (1 - (i + 1) / (m + 1))
            ease[i] = max(ease[i], f)
            ease[k - 1 - i] = max(ease[k - 1 - i], f)
        t = np.concatenate([[0.0], np.cumsum(seg * ease)])
        vel = np.zeros_like(path)
        vel[1:-1] = (path[2:] - path[:-2]) / (t[2:] - t[:-2])[:, None]
        traj = RobotTrajectory()
        jt = traj.joint_trajectory
        jt.header.frame_id = self.arm.frame
        jt.joint_names = list(self.arm.joints)
        for q, v, ti in zip(path, vel, t):
            sec = int(ti)
            jt.points.append(JointTrajectoryPoint(positions=q.tolist(), velocities=v.tolist(),
                                                  time_from_start=Duration(sec=sec, nanosec=int((ti - sec) * 1e9))))
        return traj

    def _register(self, traj, kind):
        """Check a trajectory and keep it as a plan the agent can run once (plan.py holds the rules)."""
        jt = traj.joint_trajectory
        names, q = list(jt.joint_names), self.q_now()
        if len(jt.points) < 2:  # already there: a plan that does nothing
            names, qs, ts = list(self.arm.joints), [[q[j] for j in self.arm.joints]], [0.0]
        else:
            qs = np.array([p.positions for p in jt.points])
            ts = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points])
        p = Plan(f"p{next(self._ids)}", kind, names, qs, ts, [self.arm.pose(dict(zip(names, x))) for x in qs],
                 self.cfg["workspace"], self.cfg["max_tcp_speed"], self.scene_version, traj, to_box=self.T_bw)
        p.others = self._others()
        self.plans[p.id] = p
        while len(self.plans) > 20:
            self.plans.pop(next(iter(self.plans)))
        return p.json()

    def _plan(self, plan_id):
        pid = plan_id["id"] if isinstance(plan_id, dict) else plan_id
        if pid not in self.plans:
            raise HarnessError(f"no plan '{pid}' (plans expire; known: {sorted(self.plans)})")
        return self.plans[pid]

    # ------------------------------------------------------------------ preview
    def preview(self, plan_id, path=None):
        from .render import render_plan
        p = self._plan(plan_id)
        if p.noop:
            raise HarnessError(f"plan {p.id} does nothing: the arm is already there")
        links = self.arm.links
        frames = [self.arm.pose(dict(zip(p.names, q)), links=links) for q in p.qs[[0, len(p.qs) // 2, -1]]]
        arms = [np.array([f[l][:3, 3] for l in links]) for f in frames]
        path = Path(path) if path else self.workdir / "images" / f"plan_{p.id}_{int(time.time())}.png"
        objs = [{"id": o.id, "size": [float(v) for v in o.size], "center": [float(o.center[0]), float(o.center[1]), float(o.bottom_z + o.size[2] / 2)],
                 "yaw_deg": float(o.yaw_deg)} for o in self.scene.all() + [self._table]]
        render_plan(path, np.array([t[:3, 3] for t in p.poses(len(p.qs))]), arms, objs, self.cfg["workspace"],
                    title=f"{p.id}: {p.kind} ({p.duration} s)", issues=p.issues)
        return str(path)

    # ------------------------------------------------------------------ motion
    def _fresh(self):
        """Nothing moves on old servo readings (the station bridge says how old they are)."""
        age = self.link.readings_age()
        if age is not None and age > 1.0:
            raise HarnessError(f"the servo readings are {age:.1f} s old: Station or the bridge has stopped. Nothing was moved. Tell the operator.")

    def execute(self, plan_id):
        self._fresh()
        if self._lidar is not None:
            self._lidar.speed_scale()
        p = self._plan(plan_id)
        if p.noop:
            del self.plans[p.id]
            return {"done": True, "tcp": p.end_tcp}
        why = p.refusal(self.q_now(), self.scene_version, time.time(), self.cfg["plan_ttl_s"], self.cfg["start_tolerance_rad"])
        why = why or self._others_moved(p)
        if why:
            raise HarnessError(why)
        if self.cams.get("scene") is not None and self.cams["scene"].T is not None and not p.kind.startswith("line") and time.time() - self._looked_t > self.cfg.get("perception", {}).get("fresh_s", 1.5):
            self._perceive()  # look before a big move (not a short line: the arm hides the target then anyway); the check below catches what moved
        for t, q in p.waypoints():  # re-check the path against the current scene (the OctoMap may have changed)
            ok, contacts = self.ros.state_valid(self.group, JointState(name=p.names, position=[float(v) for v in q]))
            if not ok:
                raise HarnessError(f"plan {p.id} now collides at t={t:.2f}s: {contacts[:3]}. Plan again.")
        self._ask(f"execute {p.id}: {p.kind}, {p.duration} s, tool ends at {p.end_tcp}")
        self._record("execute", p.id, p.kind)
        del self.plans[p.id]  # a plan runs at most once
        try:
            with self._motion():
                code = self.ros.execute(p.traj, timeout=p.duration + 15)
        except RosError as e:
            raise HarnessError(str(e))
        self._perceive()  # and look after: the model is fresh for the next plan
        if code != MoveItErrorCodes.SUCCESS:
            raise HarnessError(f"execution ended with {_err(code)} (stopped, or the controller fell behind). Call observe().")
        return {"done": True, "tcp": self.arm.pose(self.q_now())[:3, 3].round(4).tolist()}

    def gripper(self, position="open", duration=1.0):
        """'open', 'close', or percent open (0 = closed, 100 = fully open). Returns where the jaws stopped:
        `stalled` means they stopped short of what was asked, which is how a held object shows."""
        self._fresh()
        g = self.cfg["gripper"]
        if isinstance(position, str):
            if position not in ("open", "close", "closed"):
                raise HarnessError("gripper takes 'open', 'close' or percent open (0..100)")
            pct = 100.0 if position == "open" else 0.0
        else:
            pct = float(position)
            if not 0 <= pct <= 100:
                raise HarnessError("gripper percent must be within 0..100 (0 = closed)")
        self._ask(f"gripper to {pct:.0f} % open")
        self._record("gripper", position)
        self._sync_world()
        goal = self.world.jaws(pct)  # the practice world decides where the jaws stop, as a box between them would
        try:
            with self._motion():
                self.link.move_gripper(g["closed"] + (g["open"] - g["closed"]) * goal / 100, duration=float(duration))
        except RosError as e:
            raise HarnessError(str(e))
        got, t_end = None, time.time() + 2.0  # the servo trails the 1 s trajectory by ~0.5 s: read once the jaws stop
        while True:
            prev, got = got, self._pct(self.q_now().get(self.gripper_joint, float("nan")))
            if (prev is not None and abs(got - prev) < 0.5) or time.time() > t_end:
                break
            time.sleep(0.1)
        self._sync_world()
        return {"gripper": round(got, 1), "jaw_opening_m": round(g["jaw_max_m"] * got / 100, 4), "stalled": bool(got > pct + 4)}

    def _ask(self, what):
        """Confirm mode (`rua serve --confirm`): whoever sits at the server's terminal lets each motion go with Enter."""
        if not self.confirm:
            return
        try:
            if sys.stdin.isatty():
                termios.tcflush(sys.stdin, termios.TCIFLUSH)  # drop keys typed before the prompt: a queued Enter would approve this motion
            no = input(f"\n>>> {what}\n    Enter = go, anything else = refuse: ").strip()
        except EOFError:
            no = "no terminal to ask at"
        if no:
            raise HarnessError(f"the operator refused this motion ({no}). Ask them why before trying again.")

    def _lidar_stop(self):
        if getattr(self.ros, "moving", None) is not None:
            self.ros.stop()

    def lidar(self):
        """Current LiDAR proximity reading, or disabled status when no LiDAR is configured."""
        if self._lidar is None:
            return {"ok": False, "distance_m": None, "band": None, "speed_scale": 1.0, "age_s": None, "error": "lidar not enabled"}
        return self._lidar.status()

    def stop(self):
        n = self.ros.stop()
        self._record("stop", n)
        return {"cancelled": n}

    def _record(self, *a):
        self.log.append((round(time.time(), 2),) + a)
