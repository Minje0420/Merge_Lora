import sys
import unittest
from pathlib import Path

import numpy as np
import torch


MAIN_DIR = Path(__file__).resolve().parents[1] / "Main"
if str(MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_DIR))

from action_head import DiffusionActionHead
from dppo_env import (
    CRITIC_CONTEXT_DIM,
    MilestoneTaskReward,
    PolicyConditioner,
    TaskMeasurements,
    critic_context,
    policy_context,
)


def measurements(**overrides):
    values = {
        "gripper_cube_distance": 0.30,
        "cube_target_xy_distance": 0.30,
        "source_target_distance": 0.30,
        "transport_progress": 0.0,
        "transport_lateral_error": 0.0,
        "cube_height": 0.055,
        "cube_linear_speed": 0.0,
        "cube_angular_speed": 0.0,
        "gripper_qpos": 1.0,
        "gripper_cube_contact": False,
        "grasp_contact_links": (),
        "opposing_gripper_contact": False,
        "cube_blue_contact": False,
        "cube_green_contact": True,
        "gripper_open": True,
        "lifted": False,
        "carried": False,
        "centered": False,
        "stable": True,
        "placement_candidate": False,
        "fallen": False,
    }
    values.update(overrides)
    return TaskMeasurements(**values)


class DiffusionChainTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = DiffusionActionHead(
            input_dim=8,
            action_dim=3,
            hidden_dim=16,
            num_layers=2,
            num_train_timesteps=8,
        ).float()
        self.hidden = torch.randn(2, 8)

    def test_recorded_log_probs_match_recomputed_transitions(self):
        sample = self.model.sample_with_chain(
            self.hidden, deterministic=False, min_sampling_std=0.05
        )
        batch, steps, _ = sample.log_probs.shape[0], sample.log_probs.shape[1], 1
        x_t = sample.chain[:, :-1].reshape(batch * steps, -1)
        x_prev = sample.chain[:, 1:].reshape(batch * steps, -1)
        hidden = self.hidden.repeat_interleave(steps, dim=0)
        timesteps = sample.timesteps.repeat(batch)
        recomputed = self.model.transition_log_prob(
            x_t,
            x_prev,
            timesteps,
            hidden,
            min_std=0.05,
        ).reshape(batch, steps)
        self.assertTrue(torch.allclose(sample.log_probs, recomputed, atol=1e-5))

    def test_deterministic_sampling_is_repeatable(self):
        first = self.model.sample_with_chain(self.hidden, deterministic=True)
        second = self.model.sample_with_chain(self.hidden, deterministic=True)
        self.assertTrue(torch.equal(first.action, second.action))
        self.assertEqual(first.chain.shape, (2, 9, 3))
        self.assertEqual(first.log_probs.shape, (2, 8))

    def test_seeded_stochastic_sampling_is_repeatable(self):
        first_generator = torch.Generator().manual_seed(123)
        second_generator = torch.Generator().manual_seed(123)
        first = self.model.sample_with_chain(
            self.hidden, generator=first_generator
        )
        second = self.model.sample_with_chain(
            self.hidden, generator=second_generator
        )
        self.assertTrue(torch.equal(first.chain, second.chain))


class RewardTests(unittest.TestCase):
    def test_contact_is_required_for_grasp_milestone(self):
        tracker = MilestoneTaskReward(required_dwell_steps=3)
        tracker.reset(measurements())
        false_grasp = measurements(
            gripper_cube_distance=0.01,
            cube_height=0.10,
            gripper_qpos=0.0,
            cube_green_contact=False,
            gripper_open=False,
            lifted=True,
            transport_progress=1.0,
        )
        result = tracker.step(false_grasp, current_step=0, max_steps=150)
        self.assertEqual(result.reward, 0.0)
        self.assertFalse(tracker.grasped)

    def test_one_sided_contact_is_not_a_grasp(self):
        tracker = MilestoneTaskReward(required_dwell_steps=3)
        tracker.reset(measurements())
        side_bump = measurements(
            cube_height=0.10,
            gripper_cube_contact=True,
            grasp_contact_links=("gripper_link",),
            opposing_gripper_contact=False,
            cube_green_contact=False,
            gripper_open=False,
            lifted=True,
            carried=True,
        )
        tracker.step(side_bump, current_step=0, max_steps=150)
        result = tracker.step(side_bump, current_step=1, max_steps=150)
        self.assertEqual(result.reward, 0.0)
        self.assertFalse(tracker.grasped)

    def test_milestones_are_positive_only_and_success_needs_dwell(self):
        tracker = MilestoneTaskReward(required_dwell_steps=3)
        tracker.reset(measurements())
        carried = measurements(
            gripper_cube_distance=0.01,
            cube_target_xy_distance=0.05,
            cube_height=0.10,
            gripper_qpos=0.0,
            gripper_cube_contact=True,
            grasp_contact_links=(
                "gripper_link",
                "moving_jaw_so101_v1_link",
            ),
            opposing_gripper_contact=True,
            cube_blue_contact=True,
            cube_green_contact=False,
            gripper_open=False,
            lifted=True,
            carried=True,
            transport_progress=1.0,
            centered=True,
        )
        first = tracker.step(carried, current_step=0, max_steps=150)
        self.assertEqual(first.reward, 0.0)
        first = tracker.step(carried, current_step=1, max_steps=150)
        self.assertGreaterEqual(first.reward, 1.0)
        self.assertEqual(tracker.highest_nav_bin, 10)
        # The 10 navigation thresholds are not paid all at once on a throw.
        self.assertEqual(first.components["navigation"], 0.05)

        released = measurements(
            cube_target_xy_distance=0.02,
            cube_blue_contact=False,
            cube_green_contact=False,
            gripper_open=True,
            centered=True,
        )
        release = tracker.step(released, current_step=2, max_steps=150)
        self.assertEqual(release.components["release"], 0.25)

        placed = measurements(
            cube_target_xy_distance=0.005,
            cube_blue_contact=True,
            cube_green_contact=False,
            gripper_open=True,
            placement_candidate=True,
            centered=True,
        )
        first_landing = tracker.step(placed, current_step=3, max_steps=150)
        self.assertEqual(first_landing.components["landing"], 1.5)
        self.assertFalse(first_landing.success)
        self.assertFalse(tracker.step(placed, current_step=4, max_steps=150).success)
        success = tracker.step(placed, current_step=5, max_steps=150)
        self.assertTrue(success.success)
        self.assertGreater(success.components["success"], 0.0)
        interrupted = measurements(cube_target_xy_distance=0.06)
        self.assertEqual(
            tracker.step(interrupted, current_step=6, max_steps=150).placement_dwell,
            0,
        )


class ConditioningTests(unittest.TestCase):
    def test_zero_initialized_conditioner_preserves_bc_hidden_state(self):
        conditioner = PolicyConditioner(
            context_dim=12, hidden_dim=8, output_dim=16
        )
        hidden = torch.randn(3, 16)
        context = torch.randn(3, 12)
        self.assertTrue(torch.equal(conditioner(hidden, context), hidden))

    def test_policy_context_is_bounded_and_keeps_gripper(self):
        q01 = np.full(6, -1.0, dtype=np.float32)
        q99 = np.full(6, 1.0, dtype=np.float32)
        qpos = np.array([0, 0, 0, 0, 0, 0.75], dtype=np.float32)
        previous = np.array([0, 0, 0, 0, 0, -0.5], dtype=np.float32)
        context = policy_context(
            qpos,
            previous,
            q01,
            q99,
            task_features=np.array([0.5, 0.7, 0.2], dtype=np.float32),
        )
        self.assertEqual(context.shape, (15,))
        self.assertAlmostEqual(float(context[5]), 0.75)
        self.assertAlmostEqual(float(context[11]), -0.5)
        self.assertTrue(np.allclose(context[-3:], [0.5, 0.7, 0.2]))
        self.assertTrue(np.all(np.abs(context) <= 1.0))

    def test_critic_context_adds_simulator_state_only_to_value_input(self):
        q01 = np.full(6, -1.0, dtype=np.float32)
        q99 = np.full(6, 1.0, dtype=np.float32)
        context = critic_context(
            np.zeros(6, dtype=np.float32),
            np.zeros(6, dtype=np.float32),
            q01,
            q99,
            np.zeros(3, dtype=np.float32),
            measurements(carried=True, cube_blue_contact=True),
        )
        self.assertEqual(context.shape, (CRITIC_CONTEXT_DIM,))
        self.assertEqual(float(context[-1]), 1.0)


if __name__ == "__main__":
    unittest.main()
