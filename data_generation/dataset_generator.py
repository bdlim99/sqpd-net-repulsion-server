from dt_apriltags import Detector
import random
import cv2
import numpy as np

from utils.point_clouds import upsample_pointcloud
from utils.lie_numpy import get_SE3s


def generate_dataset(data_path, env, server):
    # declare april tag detector
    apriltag_detector = Detector(searchpath=['apriltags'], families='tag36h11', nthreads=1, quad_decimate=1.0, quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25, debug=0)

    # initialize
    data_idx = 0

    while True:
        # intialize
        data = {}

        # recieve point cloud
        pc = server.receive_data()
        
        # downsample point cloud
        if len(pc) > 2048:
           pc = pc[random.sample(range(len(pc)), 2048)]
        elif len(pc) < 2048:
            pc = upsample_pointcloud(pc, 2048)

        data['pc_down_wo_plane'] = pc

        # recieve first camera frame, camera parameters and image
        data_dict = server.receive_dict_data()
        T_camera = data_dict['camera_frame']
        camera_params = data_dict['camera_params']
        image = data_dict['image']
        image = cv2.cvtColor(data_dict['image'], cv2.COLOR_RGB2GRAY)

        # detect april tags
        tags = apriltag_detector.detect(image, estimate_tag_pose=True, camera_params=camera_params, tag_size=0.03)

        Rs_camera2tag = np.stack([tag.pose_R for tag in tags], axis=0)
        ps_camera2tag = np.concatenate([tag.pose_t for tag in tags], axis=1).T
        Ts_camera2tag = get_SE3s(Rs_camera2tag, ps_camera2tag)
        Ts_tag = T_camera @ Ts_camera2tag

        tag_dict = {tag.tag_id: T_tag for tag, T_tag in zip(tags, Ts_tag)}
