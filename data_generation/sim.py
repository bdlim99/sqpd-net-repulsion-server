import pybullet as p
import pybullet_data
import threading
import time
import numpy as np


class PyBulletSim:
    def __init__(self, enable_gui):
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
        self._robot_home_joint_config = [0.13913889413665187, -1.5436406246988894, 0.1369821264192526, -1.9155474042008132, 0.007768486785950562, 1.1053730207528765, 0.974898562034799]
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
        self.move_joints(self._robot_home_joint_config, blocking, speed)

    # Move robot arm to specified joint configuration
    def move_joints(self, target_joint_state, blocking=False, speed=0.03):
        # Move joints
        p.setJointMotorControlArray(self._robot_body_id, self._robot_joint_indices, p.POSITION_CONTROL, target_joint_state, positionGains=speed*np.ones(len(self._robot_joint_indices)))

        # Block call until joints move to target configuration
        if blocking:
            actual_joint_state = [p.getJointState(self._robot_body_id, i)[0] for i in self._robot_joint_indices]
            timeout_t0 = time.time()
            while not all([np.abs(actual_joint_state[i] - target_joint_state[i]) < self._joint_epsilon for i in range(6)]):
                if time.time() - timeout_t0 > 5:
                    break
                actual_joint_state = [p.getJointState(self._robot_body_id, i)[0] for i in self._robot_joint_indices]
                time.sleep(0.001)
