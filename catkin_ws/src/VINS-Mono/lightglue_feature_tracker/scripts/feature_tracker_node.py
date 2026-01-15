#!/usr/bin/env python3

import sys
import os
import threading
import queue
import time

# Add parent directory to path so we can import from lightglue package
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

        # Thread-safe queue for images (unlimited size to never drop frames)
        self.image_queue = queue.Queue(maxsize=0)  # 0 = unlimited
        self.last_seq_received = -1
        self.last_seq_processed = -1

        # Subscriber - callback just puts image in queue (very fast)
        image_topic = self.cfg.get("image_topic", "/cam0/image_raw")
        rospy.Subscriber(image_topic, Image, self.image_callback, queue_size=1000, buff_size=2**28)

        # Feature tracking state
        self.img_curr = None
        self.img_prev = None
        self.cv_img_prev = None
        self.feat_curr = None
        self.feat_prev = None
        self.feat_prev_order_to_id = []
        self.feat_curr_order_to_id = []
        self.feat_obs_cnt = [0] * 10000
        self.cnt = 0
        self.cnt_id = 0

        # Initialize SuperPoint + LightGlue
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rospy.loginfo(f"Using device: {self.device}")

        self.extractor_max_num_keypoints = rospy.get_param('~max_keypoints', 700)
        self.extractor = SuperPoint(max_num_keypoints=self.extractor_max_num_keypoints, nms_radius=4).eval().to(self.device)
        self.matcher = LightGlue(features='superpoint').eval().to(self.device)

        self.target_n_features = rospy.get_param('~target_features', 700)
        self.img_h = -1
        self.img_w = -1

        # Start processing thread
        self.running = True
        self.process_thread = threading.Thread(target=self.process_loop, daemon=True)
        self.process_thread.start()

        rospy.loginfo("LightGlue Feature Tracker initialized (threaded)")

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
        """Fast callback - just queue the image"""
        self.last_seq_received = ros_data.header.seq
        self.image_queue.put(ros_data)
        qsize = self.image_queue.qsize()
        if qsize > 10:
            rospy.logwarn(f"[LightGlue] Queue size: {qsize} (processing slower than input)")

    def process_loop(self):
        """Processing thread - takes images from queue and processes them"""
        rospy.loginfo("[LightGlue] Processing thread started")
        while self.running and not rospy.is_shutdown():
            try:
                ros_data = self.image_queue.get(timeout=1.0)
                self.process_image(ros_data)
            except queue.Empty:
                continue
            except Exception as e:
                rospy.logerr(f"[LightGlue] Processing error: {e}")

    def process_image(self, ros_data):
        """Process a single image"""
        t_start = time.time()
        img_seq = ros_data.header.seq
        img_stamp = ros_data.header.stamp.to_sec()

        # Check for dropped frames
        if self.last_seq_processed >= 0 and img_seq != self.last_seq_processed + 1:
            dropped = img_seq - self.last_seq_processed - 1
            if dropped > 0:
                rospy.logwarn(f"[LightGlue] Dropped {dropped} frames (seq {self.last_seq_processed+1} to {img_seq-1})")

        self.last_seq_processed = img_seq

        try:
            # Try to convert to passthrough first to preserve original encoding
            cv_image = self.bridge.imgmsg_to_cv2(ros_data, desired_encoding='passthrough')

            # Convert to grayscale if needed (thermal images may come as 8UC3)
            if len(cv_image.shape) == 3 and cv_image.shape[2] == 3:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            elif len(cv_image.shape) == 3 and cv_image.shape[2] == 4:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGRA2GRAY)

            # Handle 16-bit images (thermal cameras like FLIR Tau2)
            if cv_image.dtype == np.uint16:
                # Normalize to 8-bit using min-max scaling
                min_val = cv_image.min()
                max_val = cv_image.max()
                if max_val > min_val:
                    cv_image = ((cv_image - min_val) * 255.0 / (max_val - min_val)).astype(np.uint8)
                else:
                    cv_image = cv_image.astype(np.uint8)

        except Exception as e:
            rospy.logerr(f"Error converting image: {e}")
            return

        if self.cnt == 0:
            self.img_h, self.img_w = cv_image.shape[:2]

        # Timing: Feature extraction
        t_extract_start = time.time()
        self.img_curr = self.np_image_to_torch(cv_image).to(self.device)
        self.feat_curr = self.extractor.extract(self.img_curr)
        t_extract = (time.time() - t_extract_start) * 1000

        if self.cnt == 1:
            self.feat_prev_order_to_id = np.zeros(self.extractor_max_num_keypoints) - 1
            self.cnt_id = 0

        cnt_plot = 0
        lines_to_draw = []

        t_match = 0
        t_post = 0
        if self.cnt > 0:
            points_prev = self.feat_prev['keypoints'][0].detach().cpu().numpy()
            points_curr = self.feat_curr['keypoints'][0].detach().cpu().numpy()

            # Timing: Matching
            t_match_start = time.time()
            matches_data = self.matcher({'image0': self.feat_prev, 'image1': self.feat_curr})
            t_match = (time.time() - t_match_start) * 1000

            scores = matches_data['scores'][0]
            matches = matches_data['matches'][0]
            self.feat_curr_order_to_id = np.zeros(self.extractor_max_num_keypoints) - 1

            # Timing: Post-processing starts
            t_post_start = time.time()

            matches = self.sort_matches(matches, scores)
            points_to_plot = np.zeros((2000, 4)).astype(np.float32)

            n_raw_matches = len(matches)
            n_tracked = 0  # features with existing ID

            cnt_matches = 0
            for i_m, match in enumerate(matches):
                coords_prev = points_prev[match[0]].astype(float)
                coords_curr = points_curr[match[1]].astype(float)
                feat_id = int(self.feat_prev_order_to_id[match[0]])
                if feat_id > -1:
                    n_tracked += 1
                    self.feat_curr_order_to_id[match[1]] = feat_id
                    self.feat_obs_cnt[feat_id] += 1
                    if self.feat_obs_cnt[feat_id] > 2:
                        score_match = scores[i_m].detach().cpu().numpy()
                        points_to_plot[cnt_plot] = [feat_id, coords_curr[0], coords_curr[1], score_match]
                        cnt_plot += 1
                else:
                    self.cnt_id += 1
                    if self.cnt_id > len(self.feat_obs_cnt) - 1:
                        self.feat_obs_cnt += [0] * 1000
                    feat_id = self.cnt_id
                    self.feat_curr_order_to_id[match[1]] = feat_id
                    self.feat_obs_cnt[feat_id] = 1

                color = (0, 0, 255) if self.feat_obs_cnt[feat_id] > 16 else (0, 255, 0)
                lines_to_draw.append((coords_prev, coords_curr, color))
                cnt_matches += 1
                if cnt_matches >= self.target_n_features:
                    break

            if cnt_plot > 1:
                self.publish_features(points_to_plot[:cnt_plot], ros_data.header)
                # Visualization disabled for speed test
                # img_matches = cv2.normalize(cv_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                # img_matches = cv2.cvtColor(img_matches, cv2.COLOR_GRAY2BGR) if len(img_matches.shape) == 2 else img_matches
                # for i in range(cnt_plot):
                #     feat_id = int(points_to_plot[i, 0])
                #     coords = (int(points_to_plot[i, 1]), int(points_to_plot[i, 2]))
                #     color = (0, 0, 255) if self.feat_obs_cnt[feat_id] > 16 else (0, 255, 0)
                #     cv2.circle(img_matches, coords, 2, color, 2)
                # self.image_pub.publish(self.bridge.cv2_to_imgmsg(img_matches, encoding="bgr8"))

            # Combined image - disabled for speed test
            # if self.cv_img_prev is not None:
            #     if len(self.cv_img_prev.shape) == 2:
            #         img_prev_color = cv2.cvtColor(self.cv_img_prev, cv2.COLOR_GRAY2BGR)
            #     else:
            #         img_prev_color = self.cv_img_prev
            #     if len(cv_image.shape) == 2:
            #         img_curr_color = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)
            #     else:
            #         img_curr_color = cv_image
            #
            #     combined_img = np.hstack((img_prev_color, img_curr_color))
            #     for (pt_prev, pt_curr, color) in lines_to_draw:
            #         pt_prev_int = (int(round(pt_prev[0])), int(round(pt_prev[1])))
            #         pt_curr_int = (int(round(pt_curr[0] + self.img_w)), int(round(pt_curr[1])))
            #         cv2.line(combined_img, pt_prev_int, pt_curr_int, color, thickness=1)
            #     self.combined_image_pub.publish(self.bridge.cv2_to_imgmsg(combined_img, encoding="bgr8"))

        if self.cnt > 0:
            t_post = (time.time() - t_post_start) * 1000

        self.img_prev = self.img_curr
        self.feat_prev = self.feat_curr
        self.feat_prev_order_to_id = self.feat_curr_order_to_id
        self.cv_img_prev = cv_image.copy()
        self.cnt += 1

        t_end = time.time()
        dt = (t_end - t_start) * 1000
        qsize = self.image_queue.qsize()
        if self.cnt > 1:
            rospy.loginfo(f"[LightGlue] seq={img_seq} total={dt:.0f}ms (ext={t_extract:.0f} match={t_match:.0f} post={t_post:.0f}), pub={cnt_plot}, q={qsize}")
        else:
            rospy.loginfo(f"[LightGlue] seq={img_seq} total={dt:.0f}ms (ext={t_extract:.0f}), init frame, q={qsize}")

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

    def sort_matches(self, matches, scores):
        return matches[torch.argsort(scores, descending=True)]


def main():
    try:
        node = FeatureTrackerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
