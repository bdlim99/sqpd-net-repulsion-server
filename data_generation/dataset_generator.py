from dt_apriltags import Detector
import random
import cv2
import numpy as np

from utils.point_clouds import upsample_pointcloud
from utils.lie_numpy import get_SE3s


class DatasetGenerator:
    def __init__(self, num_objects, data_path, env, server):
        self.server = server
        self.env = env

        # declare april tag detector
        self.apriltag_detector = Detector(
            searchpath=['apriltags'], families='tag36h11', nthreads=1, quad_decimate=1.0, quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25, debug=0
        )

        self.num_pc_points = 2048
        self.num_objects = num_objects

    def generate(self):
        # initialize
        data_idx = 0

        while True:
            # intialize
            data = {}

            # acquire point cloud
            pc = self.acquire_pointcloud(pc)
            data['pc_down_wo_plane'] = pc

            # detect april tags
            tag_dict_before = self.detect_april_tags()

            # log tag ids for checking after-action tag detection
            tag_ids = list(tag_dict_before.keys())

            # place objects in simulation and log object information
            data['object_info'] = self.env.place_objects(tag_dict_before)

            # log before-action object pose
            data['positions_old'], data['orientations_old'] = self.env.get_po_ors()

            # sample action
            action_coord = self.env.sample_action()

            1 == 1

    def acquire_pointcloud(self, pc):
        # receive point cloud
        pc = self.server.receive_data()

        # downsample point cloud
        if len(pc) > self.num_pc_points:
           pc = pc[random.sample(range(len(pc)), self.num_pc_points)]
        # or upsample point cloud
        elif len(pc) < self.num_pc_points:
            pc = upsample_pointcloud(pc, self.num_pc_points)

        return pc

    def detect_april_tags(self):
        # receive first camera frame, camera parameters and image
        dict_data = self.server.receive_dict_data()
        T_camera = dict_data['camera_frame']
        camera_params = dict_data['camera_params']
        image = dict_data['image']
        image = cv2.cvtColor(dict_data['image'], cv2.COLOR_RGB2GRAY)

        # detect april tags
        tags = self.apriltag_detector.detect(image, estimate_tag_pose=True, camera_params=camera_params, tag_size=0.03)

        # get tag poses
        Rs_camera2tag = np.stack([tag.pose_R for tag in tags], axis=0)
        ps_camera2tag = np.concatenate([tag.pose_t for tag in tags], axis=1).T
        Ts_camera2tag = get_SE3s(Rs_camera2tag, ps_camera2tag)
        Ts_tag = T_camera @ Ts_camera2tag

        # construct tag dictionary
        tag_dict_before = {tag.tag_id: T_tag for tag, T_tag in zip(tags, Ts_tag)}

        # check if number of detected tags match predefined number of objects
        assert len(tag_dict_before) == self.num_objects, f"Number of detected tags {'is ' if len(tag_dict_before) == 1 else 'are ' + str(len(tag_dict_before))}, not {self.num_objects}"

        return tag_dict_before
