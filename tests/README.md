# tests

## Overview

Unit tests for detection, matching and optical flow.

## Components

| Component | Description |
| --------- | ----------- |
| [`test.py`](./test.py) | Matching smoke tests with synthetic descriptors |
| [`test_detection_mask_rescaler.py`](./test_detection_mask_rescaler.py) | Detection mask rescaling and unused-mask warnings |
| [`test_detection_result_scale.py`](./test_detection_result_scale.py) | Detection result coordinate scaling |
| [`test_filter_outliers.py`](./test_filter_outliers.py) | Removal of outlier matches by a geometric constraint |
| [`test_matching_visualizer.py`](./test_matching_visualizer.py) | Drawing of matches and kNN groups |
| [`test_optical_flow.py`](./test_optical_flow.py) | Optical flow validation, mask handling, flow estimation, result scaling and statistics |
