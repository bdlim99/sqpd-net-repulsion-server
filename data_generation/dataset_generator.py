from dt_apriltags import Detector
import random
import cv2
import numpy as np
import h5py
import os.path as osp

from utils.point_clouds import upsample_pointcloud
from utils.lie_numpy import get_SE3s


class DatasetGenerator:
    def __init__(self, rollout_idx, push_idx, num_rollout, num_push, num_objects, server, env, data_path):
        self.rollout_idx = rollout_idx
        self.num_rollout = num_rollout
        self.push_idx = push_idx
        self.server = server
        self.env = env
        self.data_path = data_path
        self.num_push = num_push

        # declare april tag detector
        self.apriltag_detector = Detector(
            searchpath=['apriltags'], families='tag36h11', nthreads=1, quad_decimate=1.0, quad_sigma=0.0, refine_edges=1, decode_sharpening=0.25, debug=0
        )

        self.num_pc_points = 2048
        self.num_objects = num_objects

    def generate(self):
        for rollout_idx in range(self.rollout_idx, self.num_rollout):
            while True:
                # intialize
                data = {}

                # receive point cloud and continue if receive 'False'
                pc = self.server.receive_data()
                if pc is False:
                    print("Bad point cloud")
                    continue

                # sample point cloud
                pc = self.sample_pointcloud(pc)

                # log up/downsampled point cloud
                data['pc_down_wo_plane'] = pc

                while True:
                    # receive camera frame, camera parameters and image
                    received_data = self.server.receive_data(dict_type=True)
                    T_camera = received_data['camera_frame']
                    camera_params = received_data['camera_params']
                    image = received_data['image']
                    image_grayscale = cv2.cvtColor(received_data['image'], cv2.COLOR_RGB2GRAY)

                    # log before-action topdown image
                    data['image_before'] = image

                    # detect april tags and continue if number of detected tags doesn't match with predefined number of objects
                    tag_dict_before, object_ids_before = self.detect_april_tags(image_grayscale, camera_params, T_camera)
                    if tag_dict_before is False:
                        flag_continue = True
                        break

                    # place objects in before-action poses and log object information
                    data['object_info'] = self.env.place_objects(tag_dict_before)

                    # check whether before-action detected object poses are good
                    while True:
                        success_placing = input("Are object poses good? (y/n) ")
                        self.server.send_data(success_placing)
                        if success_placing == 'y':
                            flag_continue = False
                            flag_break = True
                            break
                        elif success_placing == 'n':
                            flag_break = False
                            break
                        elif success_placing == 't':
                            flag_continue = True
                            flag_break = True
                            break
                        else:
                            print("Invalid key, press y/n")
                    
                    if flag_break:
                        break

                if flag_continue:
                    continue

                # log before-action object pose
                data['positions_old'], data['orientations_old'] = self.env.get_po_ors()

                # sample action and continue if sampling is failed
                action_coord = self.generate_action()
                if action_coord is False:
                    continue

                # receive whether action is successful and good
                success_action = self.server.receive_data()
                if not success_action:
                    print("Push action is failed or bad")
                    continue

                # log action coordinate
                data['action_coord'] = action_coord

                while True:
                    # receive camera frame, camera parameters and image
                    received_data = self.server.receive_data(dict_type=True)
                    T_camera = received_data['camera_frame']
                    camera_params = received_data['camera_params']
                    image = received_data['image']
                    image_grayscale = cv2.cvtColor(received_data['image'], cv2.COLOR_RGB2GRAY)

                    # log after-action topdown image
                    data['image_after'] = image

                    # detect april tags and continue if number of detected tags doesn't match with predefined number of objects
                    tag_dict_after, object_ids_after = self.detect_april_tags(image_grayscale, camera_params, T_camera)
                    if tag_dict_after is False:
                        flag_continue = True
                        break

                    # check wheter after-action object ids match with before-action object ids
                    if object_ids_before != object_ids_after:
                        print("Before and after object ids don't match")
                        continue

                    # place objects in after-action poses
                    self.env.place_objects(tag_dict_after)

                    # check whether before-action detected object poses are good
                    while True:
                        success_placing = input("Are object poses good? (y/n) ")
                        self.server.send_data(success_placing)
                        if success_placing == 'y':
                            flag_continue = False
                            flag_break = True
                            break
                        elif success_placing == 'n':
                            flag_break = False
                            break
                        elif success_placing == 't':
                            flag_continue = True
                            flag_break = True
                            break
                        else:
                            print("Invalid key, press y/n")
                    
                    if flag_break:
                        break

                if flag_continue:
                    continue

                # log after-action object pose
                data['positions_new'], data['orientations_new'] = self.env.get_po_ors()

                # save data
                f = h5py.File(osp.join(self.data_path, f"{rollout_idx}_{self.push_idx}.hdf5"), 'w')
                for key, value in data.items():
                    f.create_dataset(key, data=value) if type(value) == str else f.create_dataset(key, data=value, compression='gzip', compression_opts=4)
                f.close()

                # increase push index
                self.push_idx += 1

                # send whether rollout or generation is finished
                if self.push_idx == self.num_push:
                    if rollout_idx == self.num_rollout - 1:
                        print("##### GENERATION FINISHED #####")
                        self.server.send_data('generation_finished')
                    else:
                        self.push_idx = 0
                        self.server.send_data('rollout_finished')
                    break
                else:
                    self.server.send_data('None')

    def sample_pointcloud(self, pc):
        # downsample point cloud
        if len(pc) > self.num_pc_points:
           pc = pc[random.sample(range(len(pc)), self.num_pc_points)]
        # or upsample point cloud
        elif len(pc) < self.num_pc_points:
            pc = upsample_pointcloud(pc, self.num_pc_points)

        return pc

    def detect_april_tags(self, image, camera_params, T_camera):
        # detect april tags
        tags = self.apriltag_detector.detect(image, estimate_tag_pose=True, camera_params=camera_params, tag_size=0.03)

        if len(tags) == 0:
            print("No tag is detected")
            self.server.send_data(False)

            return False, None

        # get object ids
        tag_ids = np.array([tag.tag_id for tag in tags])
        object_ids = set([tag_id % 24 for tag_id in tag_ids])

        # send whether number of detected objects match with predefined number of objects
        if len(object_ids) != self.num_objects:
            print(f"Number of detected objects {'is' if len(object_ids) == 1 else 'are'} {len(object_ids)}, not {self.num_objects}")
            self.server.send_data(False)

            return False, None
        else:
            self.server.send_data(True)

            # get tag poses
            Rs_camera2tag = np.stack([tag.pose_R for tag in tags], axis=0)
            ps_camera2tag = np.concatenate([tag.pose_t for tag in tags], axis=1).T
            Ts_camera2tag = get_SE3s(Rs_camera2tag, ps_camera2tag)
            Ts_tag = T_camera @ Ts_camera2tag

            # construct tag dictionary
            tag_dict = {}
            for object_id in object_ids:
                tag_idxs = np.where(tag_ids % 24 == object_id)[0]
                if len(tag_idxs) == 1:
                    tag = tags[tag_idxs.item()]
                    T_tag = Ts_tag[tag_idxs.item()]
                else:
                    tags_object = np.array(tags)[tag_idxs].tolist()
                    Ts_tag_object = Ts_tag[tag_idxs]
                    tag_decision_margins = np.array([tag.decision_margin for tag in tags_object])
                    tag_idx = np.argmax(tag_decision_margins)
                    tag = tags_object[tag_idx]
                    T_tag = Ts_tag_object[tag_idx]
                tag_dict[tag.tag_id] = T_tag

            return tag_dict, object_ids

    def generate_action(self):
        success_generation, action_coord, jointangles = self.env.sample_action()

        if not success_generation:
            print("Generating push action is failed")
            self.server.send_data(False)

            return False
        else:
            self.server.send_data(jointangles.tolist())

            return action_coord
