"""Shared SAPIEN task environment and physically grounded DPPO reward."""

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import sapien
import torch
import torch.nn as nn


JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
POLICY_CONTEXT_DIM = 15
CRITIC_PRIVILEGED_DIM = 9
CRITIC_CONTEXT_DIM = POLICY_CONTEXT_DIM + CRITIC_PRIVILEGED_DIM
STABLE_LINEAR_SPEED_THRESHOLD = 0.01
STABLE_ANGULAR_SPEED_THRESHOLD = 0.10
# BC records one sample every three 100 Hz collector loops. Each loop advances
# five 500 Hz physics ticks, so one recorded action spans exactly 15 ticks.
PHYSICS_HZ = 500
DEFAULT_ACTION_SUBSTEPS = 15
CONTROL_HZ = PHYSICS_HZ / DEFAULT_ACTION_SUBSTEPS
CONTROL_DT_SECONDS = DEFAULT_ACTION_SUBSTEPS / PHYSICS_HZ
EPISODE_DURATION_SECONDS = 15.0
DEFAULT_MAX_STEPS = int(round(EPISODE_DURATION_SECONDS * CONTROL_HZ))
CONTROL_PROTOCOL = "bc_recording_33hz_15s_v1"


def is_stable_motion(linear_speed, angular_speed):
    """Return whether cube motion is below the placement thresholds."""
    return bool(
        float(linear_speed) < STABLE_LINEAR_SPEED_THRESHOLD
        and float(angular_speed) < STABLE_ANGULAR_SPEED_THRESHOLD
    )


class PolicyConditioner(nn.Module):
    """Add proprioception/history without perturbing the initial BC policy."""

    def __init__(self, context_dim=POLICY_CONTEXT_DIM, hidden_dim=128, output_dim=4096):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, vla_hidden, context):
        return vla_hidden + self.net(context)


def policy_context(qpos, previous_action, q01, q99, task_features=None):
    """Return joints, action history, and visible milestone state."""
    qpos = np.asarray(qpos, dtype=np.float32)
    previous_action = np.asarray(previous_action, dtype=np.float32)
    q01 = np.asarray(q01, dtype=np.float32)
    q99 = np.asarray(q99, dtype=np.float32)
    scale = np.maximum(q99 - q01, 1e-6)

    def normalize(values):
        return np.clip(2.0 * (values - q01) / scale - 1.0, -1.0, 1.0)

    if task_features is None:
        task_features = np.zeros(3, dtype=np.float32)
    task_features = np.asarray(task_features, dtype=np.float32)
    if task_features.shape != (3,):
        raise ValueError("task_features must contain stage, navigation, dwell")
    return np.concatenate(
        [normalize(qpos), normalize(previous_action), task_features]
    ).astype(np.float32)


def critic_context(qpos, previous_action, q01, q99, task_features, measurements):
    """Policy context plus training-only simulator state for the value head.

    The actor never receives these contact/geometry values: at deployment it
    remains image + proprioception + action history only. The critic may use
    simulator state during training to reduce value-target variance.
    """
    visible = policy_context(
        qpos, previous_action, q01, q99, task_features
    )
    privileged = np.asarray(
        [
            np.clip(measurements.gripper_cube_distance / 0.30, 0.0, 1.0),
            np.clip(measurements.cube_target_xy_distance / 0.40, 0.0, 1.0),
            np.clip((measurements.transport_progress + 0.25) / 1.50, 0.0, 1.0),
            np.clip(measurements.transport_lateral_error / 0.15, 0.0, 1.0),
            np.clip(measurements.cube_height / 0.15, 0.0, 1.0),
            np.clip(measurements.cube_linear_speed / 0.30, 0.0, 1.0),
            float(measurements.gripper_cube_contact),
            float(measurements.cube_blue_contact),
            float(measurements.carried),
        ],
        dtype=np.float32,
    )
    return np.concatenate([visible, privileged]).astype(np.float32)


def look_at_pose(eye, target, up=(0, 0, 1)):
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    new_up = np.cross(forward, left)
    matrix = np.eye(4)
    matrix[:3, 0] = forward
    matrix[:3, 1] = left
    matrix[:3, 2] = new_up
    matrix[:3, 3] = eye
    return sapien.Pose(matrix)


@dataclass
class TaskMeasurements:
    gripper_cube_distance: float
    cube_target_xy_distance: float
    source_target_distance: float
    transport_progress: float
    transport_lateral_error: float
    cube_height: float
    cube_linear_speed: float
    cube_angular_speed: float
    gripper_qpos: float
    gripper_cube_contact: bool
    grasp_contact_links: Tuple[str, ...]
    opposing_gripper_contact: bool
    cube_blue_contact: bool
    cube_green_contact: bool
    cube_floor_contact: bool
    gripper_open: bool
    lifted: bool
    carried: bool
    centered: bool
    stable: bool
    placement_candidate: bool
    is_near_blue: bool
    fallen: bool

    def to_dict(self):
        return asdict(self)


@dataclass
class RewardResult:
    reward: float
    success: bool
    failed: bool
    placement_dwell: int
    potential: float
    measurements: TaskMeasurements
    components: Dict[str, float]


class MilestoneTaskReward:
    """Strict sequentially-gated milestones for BC-initialized DPPO.

    Each milestone is paid once per episode. There is no living penalty, 
    but dropping the cube ends the episode with failure.
    """

    GRASP_REWARD = 1.0       # Stage 1
    LIFT_REWARD = 2.0        # Stage 2
    NAVIGATION_REWARD = 0.1  # Stage 3 (per bin, 10 bins total)
    ALIGN_REWARD = 1.0       # Stage 4
    LOWER_REWARD = 1.0       # Stage 5
    SUCCESS_REWARD = 5.0     # Stage 6
    TIME_BONUS_PER_STEP = 0.0

    def __init__(self, required_dwell_steps=1):
        self.required_dwell_steps = int(required_dwell_steps)
        if self.required_dwell_steps < 1:
            raise ValueError("required_dwell_steps must be at least 1")
        self.stage1_grasped = False
        self.stage2_lifted = False
        self.highest_nav_bin = 0
        self.stage4_aligned = False
        self.stage5_lowered = False
        self.placement_dwell = 0
        self.cumulative_reward = 0.0

    def reset(self, initial_measurements: TaskMeasurements):
        del initial_measurements
        self.stage1_grasped = False
        self.stage2_lifted = False
        self.highest_nav_bin = 0
        self.stage4_aligned = False
        self.stage5_lowered = False
        self.placement_dwell = 0
        self.cumulative_reward = 0.0

    def policy_features(self):
        """Expose milestone memory so reward remains observable to the agent."""
        stage = 0
        if self.stage1_grasped:
            stage = 1
        if self.stage2_lifted:
            stage = 2
        if self.stage4_aligned:
            stage = 4
        if self.stage5_lowered:
            stage = 5
            
        return np.asarray(
            [
                stage / 6.0,
                self.highest_nav_bin / 10.0,
                min(self.placement_dwell / max(self.required_dwell_steps, 1), 1.0),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _navigation_bin(measurements: TaskMeasurements):
        """Bin start-to-target progress based on Euclidean distance."""
        max_dist = measurements.source_target_distance
        if measurements.cube_target_xy_distance >= max_dist:
            return 0
            
        progress = 1.0 - (measurements.cube_target_xy_distance / max(max_dist, 0.01))
        progress = np.clip(progress, 0.0, 1.0)
        return int(np.ceil(progress * 10.0))

    def step(self, measurements: TaskMeasurements, current_step, max_steps):
        components = {
            "grasp": 0.0,
            "lift": 0.0,
            "navigation": 0.0,
            "align": 0.0,
            "lower": 0.0,
            "success": 0.0,
            "time_bonus": 0.0,
        }
        reward = 0.0

        is_gripper_closed = not measurements.gripper_open
        
        # Stage 1: 정밀 파지 (Strict Grasp)
        if not self.stage1_grasped:
            if measurements.opposing_gripper_contact and is_gripper_closed:
                reward += self.GRASP_REWARD
                components["grasp"] = self.GRASP_REWARD
                self.stage1_grasped = True

        # Stage 2: 수직 들어올리기 (Strict Lift)
        if self.stage1_grasped and not self.stage2_lifted:
            if measurements.cube_height > 0.10:
                reward += self.LIFT_REWARD
                components["lift"] = self.LIFT_REWARD
                self.stage2_lifted = True

        # 공중 체공 유지 조건: 집게를 닫고 있고, 바닥(0.055)보다 확실히 높은 상태(>0.07) 유지
        is_actively_held_in_air = is_gripper_closed and (measurements.cube_height > 0.07)

        # Stage 3: 공중 이동 (Airborne Navigation)
        # 맹점 수정: 한 번 Lift(Stage 2)를 찍었더라도, 현재 허공에 들고 있을 때만 이동 점수를 줌 (드래그 방지)
        if self.stage2_lifted and is_actively_held_in_air:
            reached_bin = self._navigation_bin(measurements)
            if reached_bin > self.highest_nav_bin:
                bins_crossed = reached_bin - self.highest_nav_bin
                nav_reward = bins_crossed * self.NAVIGATION_REWARD
                reward += nav_reward
                components["navigation"] = nav_reward
                self.highest_nav_bin = reached_bin

        # Stage 4: 목표 상공 정렬 (Hover & Align)
        if self.stage2_lifted and self.highest_nav_bin >= 7 and not self.stage4_aligned:
            # 정렬 시점에도 반드시 허공(>0.07)에 떠 있어야 함
            if measurements.centered and is_actively_held_in_air:
                reward += self.ALIGN_REWARD
                components["align"] = self.ALIGN_REWARD
                self.stage4_aligned = True

        # Stage 5: 조심스런 하강 (Lowering)
        if self.stage4_aligned and not self.stage5_lowered:
            # 정렬 상태(centered)를 유지하면서, 높이를 10cm(0.10) 미만으로 내렸을 때 (단, 집게는 닫고 있어야 함)
            if measurements.centered and is_gripper_closed and (measurements.cube_height < 0.10):
                reward += self.LOWER_REWARD
                components["lower"] = self.LOWER_REWARD
                self.stage5_lowered = True

        # Stage 6: 안착 및 최종 판정 (Stable Release)
        success = False
        failed = False

        # 명령값이 아니라 실제 양쪽 jaw 접촉이 사라졌을 때만 release로 판정한다.
        is_released = not measurements.opposing_gripper_contact

        if is_released and measurements.stable:
            # 접시 가장자리에서 바닥과 동시에 접촉하면 바닥 실패가 우선한다.
            if measurements.cube_floor_contact:
                failed = True
                self.placement_dwell = 0
            # 높이/중심의 간접 추정 대신 실제 파란 접시 접촉으로 판정한다.
            elif self.stage5_lowered and measurements.cube_blue_contact:
                self.placement_dwell += 1
                if self.placement_dwell >= self.required_dwell_steps:
                    success = True
            else:
                self.placement_dwell = 0
        else:
            self.placement_dwell = 0

        if success:
            time_bonus_steps = max(0, 150 - int(current_step))
            components["success"] = self.SUCCESS_REWARD
            components["time_bonus"] = time_bonus_steps * self.TIME_BONUS_PER_STEP
            reward += components["success"] + components["time_bonus"]

        self.cumulative_reward += reward
        components["stage"] = float(self.policy_features()[0] * 6.0)
        components["nav_bin"] = float(self.highest_nav_bin)
        components["dwell"] = float(self.placement_dwell)
        
        return RewardResult(
            reward=float(reward),
            success=success,
            failed=failed,
            placement_dwell=self.placement_dwell,
            potential=self.cumulative_reward,
            measurements=measurements,
            components=components,
        )


class SkillTaskEnv:
    """Single SO-101 pick-and-place environment used by training and eval."""

    def __init__(self, urdf_path, seed=0, action_substeps=DEFAULT_ACTION_SUBSTEPS):
        self.rng = np.random.default_rng(seed)
        self.action_substeps = int(action_substeps)
        if self.action_substeps <= 0:
            raise ValueError("action_substeps must be positive")
        self.control_dt_seconds = self.action_substeps / PHYSICS_HZ
        self.control_hz = PHYSICS_HZ / self.action_substeps
        self.scene = sapien.Scene()
        self.scene.set_timestep(1.0 / PHYSICS_HZ)
        self.scene.set_ambient_light([0.5, 0.5, 0.5])
        self.scene.add_directional_light(
            [0, 1, -1], [0.8, 0.8, 0.8], shadow=True
        )
        self.scene.add_directional_light(
            [0, -1, -0.5], [0.3, 0.3, 0.3], shadow=False
        )
        self.scene.add_ground(altitude=0)

        green_mat = sapien.render.RenderMaterial()
        green_mat.base_color = [0.1, 0.6, 0.1, 1.0]
        blue_mat = sapien.render.RenderMaterial()
        blue_mat.base_color = [0.1, 0.1, 0.6, 1.0]
        red_mat = sapien.render.RenderMaterial()
        red_mat.base_color = [0.9, 0.1, 0.1, 1.0]

        builder = self.scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.06, 0.06, 0.01])
        builder.add_box_visual(
            half_size=[0.06, 0.06, 0.01], material=green_mat
        )
        self.green_table = builder.build_kinematic(name="green_table")

        builder = self.scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.06, 0.06, 0.01])
        builder.add_box_visual(
            half_size=[0.06, 0.06, 0.01], material=blue_mat
        )
        self.blue_table = builder.build_kinematic(name="blue_table")

        self.physical_material = self.scene.create_physical_material(
            static_friction=5.0,
            dynamic_friction=5.0,
            restitution=0.0,
        )
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(
            half_size=[0.05, 0.0125, 0.02],
            material=self.physical_material,
            density=2000,
        )
        builder.add_box_visual(
            half_size=[0.05, 0.0125, 0.02], material=red_mat
        )
        self.cube = builder.build(name="cube")
        self.cube_body = next(
            (
                component
                for component in self.cube.components
                if hasattr(component, "get_linear_velocity")
                and hasattr(component, "get_angular_velocity")
            ),
            None,
        )
        if self.cube_body is None:
            raise RuntimeError("cube has no dynamic PhysX body component")

        green_x = self.rng.uniform(0.20, 0.35)
        green_y = self.rng.uniform(0.05, 0.25)
        blue_x = self.rng.uniform(0.20, 0.35)
        blue_y = self.rng.uniform(-0.25, -0.05)
        self.green_table.set_pose(sapien.Pose([green_x, green_y, 0.025]))
        self.blue_table.set_pose(sapien.Pose([blue_x, blue_y, 0.025]))
        self.cube.set_pose(sapien.Pose([green_x, green_y, 0.055]))
        self.initial_positions = {
            "green": [float(green_x), float(green_y)],
            "blue": [float(blue_x), float(blue_y)],
        }

        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        self.robot = loader.load(str(urdf_path))
        self.robot.set_pose(sapien.Pose([0, 0, 0]))
        for link in self.robot.get_links():
            if "gripper" in link.name or "jaw" in link.name or "finger" in link.name:
                for collision_shape in link.get_collision_shapes():
                    collision_shape.set_physical_material(self.physical_material)

        self.active_joints = self.robot.get_active_joints()
        self.joint_map = {j.name: i for i, j in enumerate(self.active_joints)}
        missing = [name for name in JOINT_NAMES if name not in self.joint_map]
        if missing:
            raise RuntimeError(f"URDF is missing active joints: {missing}")
        initial_qpos = self.robot.get_qpos()
        for joint in self.active_joints:
            if joint.name == "gripper":
                joint.set_drive_property(stiffness=15.0, damping=2.0)
            else:
                joint.set_drive_property(stiffness=20.0, damping=2.0)
            joint.set_drive_target(float(initial_qpos[self.joint_map[joint.name]]))

        self.cam_front = self.scene.add_camera(
            name="camera_front",
            width=480,
            height=480,
            fovy=np.deg2rad(47),
            near=0.01,
            far=100,
        )
        self.cam_front.set_entity_pose(
            look_at_pose([-0.5, -0.25, 0.25], [0.25, 0.0, 0.025])
        )
        self.cam_side = self.scene.add_camera(
            name="camera_side",
            width=480,
            height=480,
            fovy=np.deg2rad(47),
            near=0.01,
            far=100,
        )
        self.cam_side.set_entity_pose(
            look_at_pose([0.0, 0.6, 0.3], [0.25, 0.0, 0.025])
        )

        links_by_name = {link.name: link for link in self.robot.get_links()}
        self.end_effector_link = links_by_name.get(
            "gripper_frame_link", links_by_name.get("gripper_link")
        )
        if self.end_effector_link is None:
            raise RuntimeError(
                "URDF needs gripper_frame_link or gripper_link for task metrics"
            )
        self.gripper_contact_names = {
            link.name
            for link in self.robot.get_links()
            if "gripper" in link.name
            or "jaw" in link.name
            or "finger" in link.name
        }
        # This URDF has a fixed and a moving jaw. Both must contact the cube
        # before it is treated as pinched rather than merely pushed from one
        # side.
        self.grasp_contact_names = {
            name
            for name in ("gripper_link", "moving_jaw_so101_v1_link")
            if name in links_by_name
        }
        if len(self.grasp_contact_names) != 2:
            raise RuntimeError("SO-101 grasp check needs both fixed and moving jaws")
        self.last_action = np.zeros(6, dtype=np.float32)

    def observe(self):
        self.scene.update_render()
        self.cam_front.take_picture()
        self.cam_side.take_picture()
        image_front = (
            self.cam_front.get_picture("Color")[:, :, :3] * 255
        ).astype(np.uint8)
        image_side = (
            self.cam_side.get_picture("Color")[:, :, :3] * 255
        ).astype(np.uint8)
        image_front = cv2.resize(image_front, (240, 480))
        image_side = cv2.resize(image_side, (240, 480))
        image = np.hstack((image_front, image_side))
        cv2.line(image, (240, 0), (240, 480), (0, 0, 0), 4)
        qpos_all = self.robot.get_qpos()
        qpos = np.asarray(
            [qpos_all[self.joint_map[name]] for name in JOINT_NAMES],
            dtype=np.float32,
        )
        return image, qpos

    def apply_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.last_action = action
        for i, name in enumerate(JOINT_NAMES[:5]):
            self.active_joints[self.joint_map[name]].set_drive_target(
                float(action[i])
            )
        self.active_joints[self.joint_map["gripper"]].set_drive_target(
            1.5 if action[5] > 0.0 else 0.0
        )
        for _ in range(self.action_substeps):
            self.scene.step()

    @staticmethod
    def _contact_names(contact):
        return {
            body.name or getattr(body.entity, "name", "")
            for body in contact.bodies
        }

    def _has_contact(self, first_name, second_names):
        for contact in self.scene.get_contacts():
            names = self._contact_names(contact)
            if first_name in names and names.intersection(second_names):
                return True
        return False

    def _contact_links(self, first_name, second_names):
        links = set()
        for contact in self.scene.get_contacts():
            names = self._contact_names(contact)
            if first_name in names:
                links.update(names.intersection(second_names))
        return links

    def measurements(self):
        cube_pos = np.asarray(self.cube.get_pose().p, dtype=np.float64)
        blue_pos = np.asarray(self.blue_table.get_pose().p, dtype=np.float64)
        green_pos = np.asarray(self.green_table.get_pose().p, dtype=np.float64)
        gripper_pos = np.asarray(
            self.end_effector_link.get_pose().p, dtype=np.float64
        )
        qpos_all = self.robot.get_qpos()
        gripper_qpos = float(qpos_all[self.joint_map["gripper"]])
        linear_velocity = np.asarray(
            self.cube_body.get_linear_velocity(), dtype=np.float64
        )
        angular_velocity = np.asarray(
            self.cube_body.get_angular_velocity(), dtype=np.float64
        )

        gripper_cube_links = self._contact_links(
            "cube", self.gripper_contact_names
        )
        gripper_cube_contact = bool(gripper_cube_links)
        grasp_contact_links = tuple(sorted(
            gripper_cube_links.intersection(self.grasp_contact_names)
        ))
        opposing_gripper_contact = (
            set(grasp_contact_links) == self.grasp_contact_names
        )
        cube_blue_contact = self._has_contact("cube", {"blue_table"})
        cube_green_contact = self._has_contact("cube", {"green_table"})
        cube_floor_contact = self._has_contact("cube", {"ground"})
        target_xy_distance = float(np.linalg.norm(cube_pos[:2] - blue_pos[:2]))
        source_to_target = blue_pos[:2] - green_pos[:2]
        source_target_distance = float(np.linalg.norm(source_to_target))
        transport_axis = source_to_target / max(source_target_distance, 1e-6)
        cube_from_source = cube_pos[:2] - green_pos[:2]
        transport_progress = float(
            np.dot(cube_from_source, transport_axis)
            / max(source_target_distance, 0.08)
        )
        transport_lateral_error = float(
            np.linalg.norm(
                cube_from_source
                - np.dot(cube_from_source, transport_axis) * transport_axis
            )
        )
        linear_speed = float(np.linalg.norm(linear_velocity))
        angular_speed = float(np.linalg.norm(angular_velocity))
        
        gripper_closed = bool(self.last_action[5] < 0.0)
        gripper_released = bool(self.last_action[5] >= 0.0)
        is_lifted_physically = bool(cube_pos[2] > 0.085)
        
        dist_cube_to_blue = float(np.linalg.norm(cube_pos[:2] - blue_pos[:2]))
        dist_green_to_blue = float(np.linalg.norm(green_pos[:2] - blue_pos[:2]))
        is_past_midpoint = bool(dist_cube_to_blue < (max(dist_green_to_blue, 0.01) / 2.0))
        
        dx = abs(cube_pos[0] - blue_pos[0])
        dy = abs(cube_pos[1] - blue_pos[1])
        is_near_blue = bool(dx < 0.10 and dy < 0.10)
        
        stable = is_stable_motion(linear_speed, angular_speed)
        
        carried = bool(gripper_closed and (is_lifted_physically or is_past_midpoint or is_near_blue))
        
        gripper_open = gripper_released
        lifted = is_lifted_physically
        centered = bool(dx < 0.055 and dy < 0.055)
        
        placement_candidate = bool(
            not opposing_gripper_contact
            and cube_blue_contact
            and not cube_floor_contact
            and stable
        )
        return TaskMeasurements(
            gripper_cube_distance=float(np.linalg.norm(gripper_pos - cube_pos)),
            cube_target_xy_distance=target_xy_distance,
            source_target_distance=source_target_distance,
            transport_progress=transport_progress,
            transport_lateral_error=transport_lateral_error,
            cube_height=float(cube_pos[2]),
            cube_linear_speed=linear_speed,
            cube_angular_speed=angular_speed,
            gripper_qpos=gripper_qpos,
            gripper_cube_contact=gripper_cube_contact,
            grasp_contact_links=grasp_contact_links,
            opposing_gripper_contact=opposing_gripper_contact,
            cube_blue_contact=cube_blue_contact,
            cube_green_contact=cube_green_contact,
            cube_floor_contact=cube_floor_contact,
            gripper_open=gripper_open,
            lifted=lifted,
            carried=carried,
            centered=centered,
            stable=stable,
            placement_candidate=placement_candidate,
            is_near_blue=is_near_blue,
            fallen=bool(cube_floor_contact),
        )


def build_prompt(qpos, previous_action=None, include_history=True):
    qpos = np.asarray(qpos, dtype=np.float32)
    state_text = ", ".join(f"{value:.2f}" for value in qpos)
    prompt = (
        "In: What action should the robot take to pick up the red cube "
        f"and move it to the blue plate? State: [{state_text}]"
    )
    if include_history and previous_action is not None:
        previous_action = np.asarray(previous_action, dtype=np.float32)
        action_text = ", ".join(f"{value:.2f}" for value in previous_action)
        prompt += f" Previous action: [{action_text}]"
    return prompt + "\nOut:"
