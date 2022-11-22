import pybullet as p
import numpy as np
import random
import time

from .sim import PyBulletSim
from utils.lie_numpy import eulers_to_matrices, get_SE3s, matrices_to_quats


class SimEnv:
    def __init__(self, enable_gui):
        self.sim = PyBulletSim(enable_gui)
        self.object_ids = []

        self.object_types = {
            0:  'box',
            24: 'box',
            48: 'box',
            1:  'box',
            25: 'box',
            49: 'box',
            2:  'box',
            26: 'box',
            50: 'box',
            3:  'box',
            4:  'box',
            28: 'box',
            52: 'box',
            4:  'box',
            5:  'cylinder',
            6:  'cylinder',
        }
        self.object_sizes = {
            0:  [0.155, 0.191, 0.047],
            24: [0.155, 0.191, 0.047],
            48: [0.155, 0.191, 0.047],
            1:  [0.093, 0.160, 0.056],
            25: [0.093, 0.160, 0.056],
            49: [0.093, 0.160, 0.056],
            2:  [0.108, 0.164, 0.051],
            26: [0.108, 0.164, 0.051],
            50: [0.108, 0.164, 0.051],
            3:  [0.061, 0.120, 0.026],
            4:  [0.060, 0.061, 0.038],
            28: [0.060, 0.061, 0.038],
            52: [0.060, 0.061, 0.038],
            5:  [0.034, 0.061, 0.214],
            6:  [0.024, 0.024, 0.050],
        }
        self.Rs_tag2object = [eulers_to_matrices(np.array([np.pi, 0, 0])), eulers_to_matrices(np.array([-np.pi/2, 0, 0])), eulers_to_matrices(np.array([np.pi, np.pi/2, 0]))]

        self.num_directions = 8
        self.workspace_bounds = np.array([[0.340, 0.780],
                                          [-0.256, 0.256],
                                          [0.243, 0.435]])
        self.num_z = 5
        self.collision_eps = 5e-4
        self.z_table_offset = 0.02

    def place_objects(self, Ts_dict):
        # remove objects
        for object_id in self.object_ids:
            p.removeBody(object_id)
        self.object_ids = []
        self.object_info = []

        tag_ids = list(Ts_dict.keys())
        tag_ids.sort()

        for tag_id in tag_ids:
            size = self.object_sizes[tag_id]

            R_tag2object = self.Rs_tag2object[tag_id // 24]
            p_tag2object = np.array([0, 0, size[2 - tag_id // 24] / 2])
            T_tag2object = get_SE3s(R_tag2object, p_tag2object)

            T = Ts_dict[tag_id] @ T_tag2object
            position = T[:3, 3]
            orientation = matrices_to_quats(T[:3, :3])

            if self.object_types[tag_id] == 'box':
                collision_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=np.array(size)/2)
                self.object_info += [{'type': 'box', 'size': size}]
            elif self.object_types[tag_id] == 'cylinder':
                collision_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=size[0], height=size[2])
                self.object_info += [{'type': 'cylinder', 'size': size}]

            body_id = p.createMultiBody(0.05, collision_id, -1, position, orientation)

            self.object_ids += [body_id]

        return str(self.object_info)

    def get_po_ors(self):
        # object positions and orientations
        po_ors = [p.getBasePositionAndOrientation(object_id) for object_id in self.object_ids]

        positions = np.array([before_po_or[0] for before_po_or in po_ors])
        orientations = np.array([before_po_or[1] for before_po_or in po_ors])

        return positions, orientations

    def sample_action(self):
        for _ in range(50):
            # choose object
            object_id = random.choice(self.object_ids)

            # get position
            position = p.getBasePositionAndOrientation(object_id)[0]
            position_xy = np.asarray(position[:2])
            position_z = position[2]

            # choose direction
            direction_idx = random.choice(range(self.num_directions))
            action_angle = (direction_idx / self.num_directions) * (2 * np.pi)

            # choose z coordinate
            object_height = np.clip((2 * position_z - self.workspace_bounds[2, 0]) - 0.02, self.workspace_bounds[2, 0], 1)
            z_max_height = np.floor(((object_height - self.workspace_bounds[2, 0]) / (self.workspace_bounds[2, 1] - self.workspace_bounds[2, 0])) * (self.num_z - 1))
            z = np.random.choice(int(z_max_height) + 1)
            z_coord = (z / (self.num_z - 1)) * (self.workspace_bounds[2, 1] - 1e-10 - self.workspace_bounds[2, 0]) + self.workspace_bounds[2, 0]

            # get diagonal length and choose initial distance
            object_info = self.object_info[self.object_ids.index(object_id)]
            if object_info['type'] == 'box':
                min_len = np.min(object_info['size'][:2])
            elif object_info['type'] == 'cylinder':
                min_len = np.mean(object_info['size'][:2])
            init_dist = np.ceil(min_len * 100) / 100 + 0.01
            init_dist += 0.02 * random.randrange(4)

            # get action xy coordinates
            action_position = np.append(position_xy - np.asarray([np.cos(action_angle), np.sin(action_angle)]) * init_dist, z_coord)

            # get before-action positions and orientations
            old_pos = np.array([p.getBasePositionAndOrientation(object_id)[0] for object_id in self.object_ids])
            old_ors = np.array([p.getBasePositionAndOrientation(object_id)[1] for object_id in self.object_ids])

            # go to initial pose for checking collision
            ik_solved, jointangle_init_top, jointangle_init = self.sim.down_action(position=action_position, rotation_angle=action_angle)

            # reset if robot cannot make the configuration
            if not ik_solved:
                self.sim.robot_go_home()
                self._reset_objects(old_pos, old_ors)
                continue

            # reset if collision is detected
            time.sleep(1)
            new_pos = np.array([p.getBasePositionAndOrientation(object_id)[0] for object_id in self.object_ids])
            position_diff = np.linalg.norm(new_pos - old_pos, axis=1).max()
            if position_diff > self.collision_eps:
                self.sim.up_action(position=action_position, rotation_angle=action_angle)
                self._reset_objects(old_pos, old_ors)
                continue
            
            # adjust action coordinates for real world
            action_coord = np.append(action_angle, np.asarray(action_position))
            action_coord[3] += self.z_table_offset

            # execute push action and go back to home
            ik_solved, jointangles_target, jointangle_target_top = self.sim.push_action_for_real_world(position=action_coord[1:], rotation_angle=action_coord[0])
            self.sim.robot_go_home()

            # reset if robot cannot make the configuration
            if not ik_solved:
                self._reset_objects(old_pos, old_ors)
                continue

            jointangle_init_top = np.expand_dims(jointangle_init_top, axis=0)
            jointangle_init = np.expand_dims(jointangle_init, axis=0)
            jointangle_target_top = np.expand_dims(jointangle_target_top, axis=0)
            jointangles = np.concatenate([jointangle_init_top, jointangle_init, jointangles_target, jointangles_target[-5:-4], jointangle_target_top], axis=0)

            return True, action_coord, jointangles

        return False, _, _

    def _reset_objects(self, old_pos, old_ors):
        for idx, object_id in enumerate(self.object_ids):
            p.resetBasePositionAndOrientation(object_id, old_pos[idx], old_ors[idx])
