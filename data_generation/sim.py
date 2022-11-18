import pybullet as p
import pybullet_data
import threading
import time
import numpy as np


class PyBulletSim:
    def __init__(self, enable_gui):
        self.gripper_tilt = np.deg2rad(15)
        self.gripper_height = 0.06

        # start PyBullet simulation
        if enable_gui:
            self._physics_client = p.connect(p.GUI)
        else:
            self._physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        
        step_sim_thread = threading.Thread(target=self.step_simulation)
        step_sim_thread.daemon = True
        step_sim_thread.start()

        # add ground plane
        self._plane_id = p.loadURDF('plane.urdf', [0, 0, 0])

        # add franka panda emika robot
        self._robot_body_id = p.loadURDF('3d_models/panda/panda_with_gripper.urdf', [0, 0, 0], [0, 0, 0, 1], useFixedBase=True)

        # get revolute joint indices or robot (skip fixed joints)
        robot_joint_info= [p.getJointInfo(self._robot_body_id, i) for i in range(p.getNumJoints(self._robot_body_id))]
        self._robot_joint_indices = [x[0] for x in robot_joint_info if x[2] == p.JOINT_REVOLUTE]
        self._robot_joint_lower_limit = [x[8] for x in robot_joint_info if x[2] == p.JOINT_REVOLUTE]
        self._robot_joint_upper_limit = [x[9] for x in robot_joint_info if x[2] == p.JOINT_REVOLUTE]

        # set joint position threshold in radians for blocking calls (i.e. move until joint difference < epsilon)
        self._joint_epsilon = 0.01

        # move robot to home joint configuration
        self._robot_home_joint_config = \
            [0.13913889413665187, -1.5436406246988894, 0.1369821264192526, -1.9155474042008132, 0.007768486785950562, 1.1053730207528765, 0.974898562034799]
        self.robot_go_home()

        # robot end-effector index
        self._robot_EE_joint_idx = 7
        self._robot_tool_joint_idx = 9
        self._robot_tool_tip_joint_idx = 9

    def step_simulation(self):
        while True:
            p.stepSimulation()
            time.sleep(0.0001)

    # robot initialize
    def robot_go_home(self, blocking=True, speed=0.1):
        self._move_joints(self._robot_home_joint_config, blocking, speed)

    # go down to initial point
    def down_action(self, position, rotation_angle):
        # initial position
        position_init_top = np.asarray([position[0], position[1], position[2] + 0.3]) \
                        - np.tan(self.gripper_tilt) * 0.3 * np.asarray([np.cos(rotation_angle), np.sin(rotation_angle), 0])
        position_init = np.asarray([position[0], position[1], position[2] + self.gripper_height]) \
                        - np.tan(self.gripper_tilt) * self.gripper_height * np.asarray([np.cos(rotation_angle), np.sin(rotation_angle), 0])

        # align end-effector to pushing direction
        orientation = np.array(p.getQuaternionFromEuler([0, np.pi - self.gripper_tilt, rotation_angle]))
        
        # down primitive (init_top --> init --> init_top)
        self._move_tool(position_init_top, orientation=orientation, blocking=True, speed=0.1)
        self._move_tool(position_init, orientation=orientation, blocking=True, speed=0.1)
        ee_position, ee_orientation, _, _, _, _ = p.getLinkState(self._robot_body_id, self._robot_tool_tip_joint_idx)
        if (np.linalg.norm(ee_position - position_init) > 0.01).any() or \
            (np.linalg.norm(np.array(p.getMatrixFromQuaternion(ee_orientation)) - np.array(p.getMatrixFromQuaternion(orientation))) > 0.05).any():
            return False
        
        return True

    # come up to from the initial position
    def up_action(self, position, rotation_angle):
        # initial position
        position_init_top = np.asarray([position[0], position[1], position[2] + 0.3]) \
                        - np.tan(self.gripper_tilt) * 0.3 * np.asarray([np.cos(rotation_angle), np.sin(rotation_angle), 0])

        # align end-effector to pushing direction
        orientation = p.getQuaternionFromEuler([0, np.pi - self.gripper_tilt, rotation_angle])
        
        self._move_tool(position_init_top, orientation=orientation, blocking=True, speed=0.1)

    # Move robot arm to specified joint configuration
    def _move_joints(self, target_joint_state, blocking=False, speed=0.03):
        # Move joints
        p.setJointMotorControlArray(
            self._robot_body_id, self._robot_joint_indices, p.POSITION_CONTROL, target_joint_state, positionGains=speed*np.ones(len(self._robot_joint_indices))
        )

        # Block call until joints move to target configuration
        if blocking:
            actual_joint_state = [p.getJointState(self._robot_body_id, i)[0] for i in self._robot_joint_indices]
            timeout_t0 = time.time()
            while not all([np.abs(actual_joint_state[i] - target_joint_state[i]) < self._joint_epsilon for i in range(6)]):
                if time.time() - timeout_t0 > 5:
                    break
                actual_joint_state = [p.getJointState(self._robot_body_id, i)[0] for i in self._robot_joint_indices]
                time.sleep(0.001)

    # Move robot tool to specified pose
    def _move_tool(self, position, orientation, blocking=False, speed=0.03):
        # Use IK to compute target joint configuration
        target_joint_state = np.array(
            p.calculateInverseKinematics(self._robot_body_id, self._robot_tool_tip_joint_idx, position, orientation,
                                         maxNumIterations=10000, residualThreshold=.0001,
                                         lowerLimits=self._robot_joint_lower_limit,
                                         upperLimits=self._robot_joint_upper_limit))

        # Move joints
        p.setJointMotorControlArray(self._robot_body_id, self._robot_joint_indices, p.POSITION_CONTROL,
                                    target_joint_state, positionGains=speed * np.ones(len(self._robot_joint_indices)))

        # Block call until joints move to target configuration
        if blocking:
            actual_joint_state = [p.getJointState(self._robot_body_id, x)[0] for x in self._robot_joint_indices]

            timeout_t0 = time.time()
            while not all([np.abs(actual_joint_state[i] - target_joint_state[i]) < self._joint_epsilon for i in
                           range(6)]):  # and (time.time()-timeout_t0) < timeout:
                if time.time() - timeout_t0 > 5:
                    break
                actual_joint_state = [p.getJointState(self._robot_body_id, x)[0] for x in self._robot_joint_indices]
                time.sleep(0.001)

        return target_joint_state
