#!/usr/bin/python3.8

import sys
import os
import threading
import queue
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
package_dir = os.path.join(script_dir, '..')
sys.path.insert(0, package_dir)

import rospy
import cv2
import numpy as np
import torch
from sensor_msgs.msg import Image, PointCloud, ChannelFloat32
from geometry_msgs.msg import Point32
from cv_bridge import CvBridge

from lightglue.lightglue import LightGlue
from lightglue.superpoint import SuperPoint


class FeatureTrackerNode:
    def __init__(self):
        rospy.init_node('lightglue_feature_tracker', anonymous=False)

        # Load parameters
        cfg_path = rospy.get_param('~config_file', '')
        if not cfg_path:
            rospy.logerr("No config file specified!")
            sys.exit(1)

        self.cfg = self.load_camera_config(cfg_path)
        self.K = self.cfg["K"]
        self.dist_coeffs = self.cfg["dist_coeffs"]

        # Publishers
        self.image_pub = rospy.Publisher("/feature_tracker/feature_img", Image, queue_size=10)
        self.pub_features = rospy.Publisher("/feature_tracker/feature", PointCloud, queue_size=100)
        self.combined_image_pub = rospy.Publisher("/feature_tracker/combined_image", Image, queue_size=10)

        self.bridge = CvBridge()

        # Thread-safe queue for images
        self.image_queue = queue.Queue(maxsize=0)
        self.last_seq_received = -1
        self.last_seq_processed = -1

        # Subscriber
        image_topic = self.cfg.get("image_topic", "/cam0/image_raw")
        rospy.Subscriber(image_topic, Image, self.image_callback, queue_size=1000, buff_size=2**28)

        # Feature tracking state
        self.cv_img_prev = None
        self.feat_prev = None
        self.feat_prev_order_to_id = []
        self.feat_curr_order_to_id = []
        self.feat_obs_cnt = [0] * 10000
        self.cnt = 0
        self.cnt_id = 0

        # Initialize SuperPoint + LightGlue (PyTorch 2.1 with SDPA)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rospy.loginfo(f"[LightGlue] Using device: {self.device}, torch {torch.__version__}")

        self.extractor_max_num_keypoints = rospy.get_param('~max_keypoints', 500)
        self.extractor = SuperPoint(max_num_keypoints=self.extractor_max_num_keypoints, nms_radius=4).eval().to(self.device)
        self.matcher = LightGlue(features='superpoint').eval().to(self.device)

        self.target_n_features = rospy.get_param('~target_features', 500)
        self.max_pub_features = rospy.get_param('~max_pub_features', 150)
        self.min_track_length = rospy.get_param('~min_track_length', 4)
        self.max_zombie_age = rospy.get_param('~max_zombie_age', 3)
        self.ransac_thresh_px = rospy.get_param('~ransac_thresh_px', 1.5)
        self.img_h = -1
        self.img_w = -1

        # Zombie buffer: features with an ID that failed to match in the last frames.
        # Each entry: {'feat_id', 'keypoint' (tensor [2]), 'descriptor' (tensor [D]),
        #              'score' (float), 'age' (int)}. Ages increment every frame
        # where the zombie is not re-matched; dropped when age > max_zombie_age.
        self.zombie_buffer = []

        # Frequency control: publish features at this rate max
        self.pub_freq = rospy.get_param('~pub_freq', 10)  # Hz
        self.last_pub_time = 0.0

        # Viz throttle: only publish images every N frames
        self.viz_every_n = 5

        # Start processing thread
        self.running = True
        self.process_thread = threading.Thread(target=self.process_loop, daemon=True)
        self.process_thread.start()

        rospy.loginfo("[LightGlue] Feature Tracker initialized (PyTorch SDPA)")

    def load_camera_config(self, cfg_path):
        fs = cv2.FileStorage(cfg_path, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            rospy.logerr(f"Failed to open config file: {cfg_path}")
            sys.exit(1)

        k1 = fs.getNode("distortion_parameters").getNode("k1").real()
        k2 = fs.getNode("distortion_parameters").getNode("k2").real()
        p1 = fs.getNode("distortion_parameters").getNode("p1").real()
        p2 = fs.getNode("distortion_parameters").getNode("p2").real()
        k3 = 0.0
        fx = fs.getNode("projection_parameters").getNode("fx").real()
        fy = fs.getNode("projection_parameters").getNode("fy").real()
        cx = fs.getNode("projection_parameters").getNode("cx").real()
        cy = fs.getNode("projection_parameters").getNode("cy").real()

        image_topic_node = fs.getNode("image_topic")
        if image_topic_node.isString():
            image_topic = image_topic_node.string()
        else:
            image_topic = "/cam0/image_raw"

        fs.release()

        return {
            'K': np.array([[fx, 0, cx],
                           [0, fy, cy],
                           [0, 0, 1.0]]),
            'dist_coeffs': np.array([k1, k2, p1, p2, k3]),
            'image_topic': image_topic
        }

    def image_callback(self, ros_data):
        self.last_seq_received = ros_data.header.seq
        self.image_queue.put(ros_data)
        qsize = self.image_queue.qsize()
        if qsize > 10:
            rospy.logwarn_throttle(2.0, f"[LightGlue] Queue size: {qsize}")

    def process_loop(self):
        rospy.loginfo("[LightGlue] Processing thread started")
        while self.running and not rospy.is_shutdown():
            try:
                ros_data = self.image_queue.get(timeout=1.0)

                self.process_image(ros_data)
            except queue.Empty:
                continue
            except Exception as e:
                rospy.logerr(f"[LightGlue] Processing error: {e}")
                import traceback
                traceback.print_exc()

    @torch.no_grad()
    def process_image(self, ros_data):
        t_start = time.time()
        img_seq = ros_data.header.seq

        self.last_seq_processed = img_seq

        try:
            cv_image = self.bridge.imgmsg_to_cv2(ros_data, desired_encoding='passthrough')
            if len(cv_image.shape) == 3 and cv_image.shape[2] == 3:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            elif len(cv_image.shape) == 3 and cv_image.shape[2] == 4:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGRA2GRAY)
            if cv_image.dtype == np.uint16:
                min_val, max_val = cv_image.min(), cv_image.max()
                if max_val > min_val:
                    cv_image = ((cv_image - min_val) * 255.0 / (max_val - min_val)).astype(np.uint8)
                else:
                    cv_image = cv_image.astype(np.uint8)
        except Exception as e:
            rospy.logerr(f"Error converting image: {e}")
            return

        if self.cnt == 0:
            self.img_h, self.img_w = cv_image.shape[:2]

        # Feature extraction
        t_ext_start = time.time()
        img_tensor = self.np_image_to_torch(cv_image).to(self.device)
        feat_curr = self.extractor.extract(img_tensor)
        t_extract = (time.time() - t_ext_start) * 1000

        if self.cnt == 1:
            self.feat_prev_order_to_id = np.zeros(self.extractor_max_num_keypoints) - 1
            self.cnt_id = 0

        cnt_plot = 0
        t_match = 0
        t_post = 0
        do_viz = (self.cnt % self.viz_every_n == 0)

        if self.cnt > 0:
            # Build augmented feat_prev = live prev features + zombies from earlier frames.
            # aug_ids[i] = feature ID for row i in the augmented set (-1 if none).
            feat_prev_aug, aug_ids, n_live = self._augment_with_zombies(self.feat_prev)

            points_prev_aug = feat_prev_aug['keypoints'][0].detach().cpu().numpy()
            points_curr = feat_curr['keypoints'][0].detach().cpu().numpy()

            # Matching
            t_match_start = time.time()
            matches_data = self.matcher({'image0': feat_prev_aug, 'image1': feat_curr})
            t_match = (time.time() - t_match_start) * 1000

            # Post-processing: transfer everything to CPU ONCE
            t_post_start = time.time()
            scores = matches_data['scores'][0]
            matches = matches_data['matches'][0]
            sort_idx = torch.argsort(scores, descending=True)
            matches_cpu = matches[sort_idx].cpu().numpy()
            scores_cpu = scores[sort_idx].cpu().numpy()

            # RANSAC on fundamental matrix to drop geometric outliers before ID propagation.
            inlier_mask = self._ransac_inlier_mask(matches_cpu, points_prev_aug, points_curr)

            self.feat_curr_order_to_id = np.zeros(self.extractor_max_num_keypoints) - 1
            points_to_plot = np.zeros((2000, 4), dtype=np.float32)

            matched_prev_rows = set()  # rows in aug_prev that got a match (inlier)

            cnt_matches = 0
            for i_m in range(len(matches_cpu)):
                if not inlier_mask[i_m]:
                    continue
                match = matches_cpu[i_m]
                prev_row = int(match[0])
                curr_idx = int(match[1])
                coords_curr = points_curr[curr_idx].astype(float)
                feat_id = int(aug_ids[prev_row])
                matched_prev_rows.add(prev_row)

                if feat_id > -1:
                    self.feat_curr_order_to_id[curr_idx] = feat_id
                    self.feat_obs_cnt[feat_id] += 1
                    if self.feat_obs_cnt[feat_id] > self.min_track_length:
                        points_to_plot[cnt_plot] = [feat_id, coords_curr[0], coords_curr[1], scores_cpu[i_m]]
                        cnt_plot += 1
                else:
                    self.cnt_id += 1
                    if self.cnt_id > len(self.feat_obs_cnt) - 1:
                        self.feat_obs_cnt += [0] * 1000
                    feat_id = self.cnt_id
                    self.feat_curr_order_to_id[curr_idx] = feat_id
                    self.feat_obs_cnt[feat_id] = 1

                cnt_matches += 1
                if cnt_matches >= self.target_n_features:
                    break

            # Update the zombie buffer: unmatched live prev features with valid IDs
            # become fresh zombies; unmatched zombies age; zombies too old are dropped.
            self._update_zombie_buffer(self.feat_prev, n_live, aug_ids, matched_prev_rows)

            # Cap published features for VINS backend
            n_pub = min(cnt_plot, self.max_pub_features)

            if n_pub > 1:
                # Frequency control: only publish at pub_freq Hz
                now = ros_data.header.stamp.to_sec()
                if now - self.last_pub_time >= 1.0 / self.pub_freq:
                    self.publish_features(points_to_plot[:n_pub], ros_data.header)
                    self.last_pub_time = now

                # Visualization — throttled
                if do_viz:
                    img_matches = cv2.normalize(cv_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    img_matches = cv2.cvtColor(img_matches, cv2.COLOR_GRAY2BGR) if len(img_matches.shape) == 2 else img_matches
                    for i in range(n_pub):
                        feat_id = int(points_to_plot[i, 0])
                        coords = (int(points_to_plot[i, 1]), int(points_to_plot[i, 2]))
                        color = (0, 0, 255) if self.feat_obs_cnt[feat_id] > 16 else (0, 255, 0)
                        cv2.circle(img_matches, coords, 2, color, 2)
                    self.image_pub.publish(self.bridge.cv2_to_imgmsg(img_matches, encoding="bgr8"))

            t_post = (time.time() - t_post_start) * 1000

        self.feat_prev = feat_curr
        self.feat_prev_order_to_id = self.feat_curr_order_to_id
        self.cv_img_prev = cv_image
        self.cnt += 1

        dt = (time.time() - t_start) * 1000
        qsize = self.image_queue.qsize()
        if self.cnt > 1:
            rospy.loginfo(f"[LightGlue] seq={img_seq} total={dt:.0f}ms (ext={t_extract:.0f} match={t_match:.0f} post={t_post:.0f}), matched={cnt_plot} pub={min(cnt_plot, self.max_pub_features)}, q={qsize}")
        else:
            rospy.loginfo(f"[LightGlue] seq={img_seq} total={dt:.0f}ms (ext={t_extract:.0f}), init frame, q={qsize}")

    def _augment_with_zombies(self, feat_prev):
        """Concat zombie keypoints/descriptors/scores onto feat_prev so LightGlue can
        re-match them against the current frame. Returns (augmented_feat, aug_ids, n_live).
        n_live is the number of original prev rows; rows [n_live:] are zombies."""
        n_live = feat_prev['keypoints'].shape[1]
        live_ids = self.feat_prev_order_to_id[:n_live].astype(np.int64)

        if not self.zombie_buffer:
            return feat_prev, live_ids.copy(), n_live

        z_kps = torch.stack([z['keypoint'] for z in self.zombie_buffer], dim=0).unsqueeze(0)
        z_desc = torch.stack([z['descriptor'] for z in self.zombie_buffer], dim=0).unsqueeze(0)
        z_scores = torch.tensor(
            [z['score'] for z in self.zombie_buffer],
            dtype=feat_prev['keypoint_scores'].dtype,
            device=feat_prev['keypoint_scores'].device,
        ).unsqueeze(0)

        aug = {
            'keypoints': torch.cat([feat_prev['keypoints'], z_kps], dim=1),
            'keypoint_scores': torch.cat([feat_prev['keypoint_scores'], z_scores], dim=1),
            'descriptors': torch.cat([feat_prev['descriptors'], z_desc], dim=1),
            'image_size': feat_prev['image_size'],
        }
        zombie_ids = np.array([z['feat_id'] for z in self.zombie_buffer], dtype=np.int64)
        aug_ids = np.concatenate([live_ids, zombie_ids])
        return aug, aug_ids, n_live

    def _ransac_inlier_mask(self, matches_cpu, pts_prev, pts_curr):
        """Return a boolean mask over matches_cpu marking RANSAC inliers on the
        fundamental matrix. Needs >= 8 matches; falls back to all-True otherwise."""
        n = len(matches_cpu)
        if n < 8:
            return np.ones(n, dtype=bool)
        pp = pts_prev[matches_cpu[:, 0]].astype(np.float32)
        pc = pts_curr[matches_cpu[:, 1]].astype(np.float32)
        F, mask = cv2.findFundamentalMat(
            pp, pc, cv2.FM_RANSAC, self.ransac_thresh_px, 0.99
        )
        if F is None or mask is None:
            return np.ones(n, dtype=bool)
        return mask.ravel().astype(bool)

    def _update_zombie_buffer(self, feat_prev, n_live, aug_ids, matched_prev_rows):
        """Roll the zombie buffer forward after a frame:
           - live prev rows with a feat_id that did NOT match become fresh zombies (age=1)
           - existing zombies that did NOT match age by 1; drop when age > max_zombie_age
           - anything matched is consumed (its ID is already on the current frame)."""
        new_buffer = []

        # Age existing zombies that weren't re-matched.
        for z_local_idx, z in enumerate(self.zombie_buffer):
            prev_row = n_live + z_local_idx
            if prev_row in matched_prev_rows:
                continue  # rescued, ID is now on curr
            z = {**z, 'age': z['age'] + 1}
            if z['age'] <= self.max_zombie_age:
                new_buffer.append(z)

        # Add unmatched live prev rows that have a valid ID.
        kps = feat_prev['keypoints'][0]
        descs = feat_prev['descriptors'][0]
        kscores = feat_prev['keypoint_scores'][0]
        for row in range(n_live):
            if row in matched_prev_rows:
                continue
            feat_id = int(aug_ids[row])
            if feat_id < 0:
                continue
            new_buffer.append({
                'feat_id': feat_id,
                'keypoint': kps[row].detach(),
                'descriptor': descs[row].detach(),
                'score': float(kscores[row].detach().cpu()),
                'age': 1,
            })

        # Cap buffer size to keep matcher cost bounded.
        if len(new_buffer) > self.extractor_max_num_keypoints:
            new_buffer = new_buffer[-self.extractor_max_num_keypoints:]

        self.zombie_buffer = new_buffer

    def np_image_to_torch(self, image):
        if image.ndim == 3:
            image = image.transpose((2, 0, 1))
        elif image.ndim == 2:
            image = image[None]
        return torch.tensor(image / 255., dtype=torch.float)

    def undistort_keypoints(self, keypoints):
        return cv2.undistortPoints(keypoints, self.K, self.dist_coeffs, None, None)

    def publish_features(self, kpts_data, header):
        kpts_ids = np.array(kpts_data[:, 0]).astype(int)
        kpts = np.array(kpts_data[:, 1:3]).astype(np.float64)
        kpts_undistorted = self.undistort_keypoints(kpts)[:, 0, :]
        kpts_n_obs = kpts_data[:, 3]

        pc_msg = PointCloud()
        pc_msg.header = header

        id_of_point = ChannelFloat32(name='id_of_point')
        u_of_point = ChannelFloat32(name='u_of_point')
        v_of_point = ChannelFloat32(name='v_of_point')
        velocity_x_of_point = ChannelFloat32(name='velocity_x_of_point')
        velocity_y_of_point = ChannelFloat32(name='velocity_y_of_point')
        score_of_point = ChannelFloat32(name='score_of_point')

        for i_p, pt in enumerate(kpts_undistorted):
            point = Point32(x=float(pt[0]), y=float(pt[1]), z=1.0)
            pc_msg.points.append(point)
            id_of_point.values.append(float(kpts_ids[i_p]))
            u_of_point.values.append(float(kpts[i_p, 0]))
            v_of_point.values.append(float(kpts[i_p, 1]))
            velocity_x_of_point.values.append(0.0)
            velocity_y_of_point.values.append(0.0)
            score_of_point.values.append(float(kpts_n_obs[i_p]))

        pc_msg.channels = [id_of_point, u_of_point, v_of_point,
                          velocity_x_of_point, velocity_y_of_point, score_of_point]
        self.pub_features.publish(pc_msg)


def main():
    try:
        node = FeatureTrackerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
