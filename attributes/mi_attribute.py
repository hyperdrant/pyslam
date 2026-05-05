import numpy as np
from python_orb_slam3 import ORBExtractor
import cv2
from matplotlib import pyplot as plt

def compute_mutual_information(features, target):
    num_features = features.shape[1]
    
    # covariance calculation
    state_covariance = np.cov(target, rowvar=False)
    
    mutual_info_scores = []
    
    # mutual info calculation
    for i in range(num_features):
        # remove i-th feature
        remaining_features = np.delete(features, i, axis=1)
        
        # calculate covairance without i-th feature
        feature_covariance = np.cov(remaining_features, rowvar=False)
        
        # calculate joint covaricance
        joint_data = np.hstack((target, remaining_features))
        joint_covariance = np.cov(joint_data, rowvar=False)
        
        # mutual information
        try:
            det_state_covariance = np.linalg.det(state_covariance)
            det_feature_covariance = np.linalg.det(feature_covariance)
            det_joint_covariance = np.linalg.det(joint_covariance)
            
            if det_state_covariance > 0 and det_feature_covariance > 0 and det_joint_covariance > 0:
                mutual_information = 0.5 * np.log(det_state_covariance * det_feature_covariance / det_joint_covariance)
                mutual_info_scores.append((i, mutual_information))
            else:
                mutual_info_scores.append((i, 0))
        except np.linalg.LinAlgError:
            mutual_info_scores.append((i, 0))

    return mutual_info_scores


def remove_least_important_features(features, keypoints, mutual_info_scores, ratio=0.5):
    mutual_info_scores.sort(key=lambda x: x[1])
    num_to_remove = int(len(mutual_info_scores) * ratio)
    indices_to_remove = [x[0] for x in mutual_info_scores[:num_to_remove]]
    
    reduced_features = np.delete(features, indices_to_remove, axis=1)
    reduced_keypoints = [kp for i, kp in enumerate(keypoints) if i not in indices_to_remove]
    
    return reduced_features, reduced_keypoints, indices_to_remove


