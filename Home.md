Welcome to the AI-ML-Powered-NBA-Basketball-Analytics-Detection- wiki!



roboflow and get API key for YOLO V5 Model then use it in a notebook like Jupyter notebook or google collab to run code on GPU cloud


running in the notebook will install roboflow and ultralytics

then gets data set and stores it in folder structure. There are three datasets, 

Training - images we can see results of 
Testing - dataset we use to train (retrain YOLO) CV Model
Validation - dataset for measuring the accuracy of our model

each frame/image has labels for bounding boxes. class id for object identification then 4 numbers for the position of the box. we can have multiple objects on one frame and multiple instances of the same object

![image](https://github.com/user-attachments/assets/c3f424a2-a282-4856-ac4c-47465d833b1a)




keypoint detection and segmentation mask detection 



boxes: ultralytics.engine.results.Boxes object
keypoints: None
masks: None
names: {0: 'Ball', 1: 'Clock', 2: 'Hoop', 3: 'Overlay', 4: 'Player', 5: 'Ref', 6: 'Scoreboard'}
obb: None
orig_img: array([[[ 24,  19,  25],
        [ 26,  21,  27],
        [ 26,  21,  27],
        ...,
        [ 13,  11,  16],
        [ 13,  11,  16],
        [ 13,  11,  16]],

       [[ 24,  19,  25],
        [ 26,  21,  27],
        [ 26,  21,  27],
        ...,
        [ 13,  11,  16],
        [ 13,  11,  16],
        [ 13,  11,  16]],

       [[ 24,  19,  25],
        [ 26,  21,  27],
        [ 26,  21,  27],
        ...,
        [ 13,  11,  16],
        [ 13,  11,  16],
        [ 13,  11,  16]],

       ...,

       [[108, 109, 127],
        [ 58,  59,  77],
        [ 40,  40,  54],
        ...,
        [ 38,  38,  45],
        [ 38,  38,  45],
        [ 37,  37,  44]],

       [[ 81,  83,  99],
        [ 40,  42,  58],
        [ 38,  38,  52],
        ...,
        [ 35,  35,  42],
        [ 35,  35,  42],
        [ 35,  35,  42]],

       [[ 68,  70,  86],
        [ 33,  35,  51],
        [ 36,  36,  50],
        ...,
        [ 33,  33,  40],
        [ 33,  33,  40],
        [ 33,  33,  40]]], shape=(720, 1280, 3), dtype=uint8)
orig_shape: (720, 1280)
path: 'C:\\Users\\rhaque34\\Documents\\Internship Search\\Portfolio Projects\\BasketBall ML-AI Analysis System\\input_videos\\video_1.mp4'
probs: None
save_dir: 'runs\\detect\\predict3'
speed: {'preprocess': 2.344299995456822, 'inference': 594.4825000042329, 'postprocess': 1.3630000030389056}]
======================
ultralytics.engine.results.Boxes object with attributes:

cls: tensor([6.])
conf: tensor([0.9501])
data: tensor([[9.3521e+02, 5.6296e+02, 1.1890e+03, 6.3478e+02, 9.5012e-01, 6.0000e+00]])
id: None
is_track: False
orig_shape: (720, 1280)
shape: torch.Size([1, 6])
xywh: tensor([[1062.1158,  598.8727,  253.8120,   71.8228]])
xywhn: tensor([[0.8298, 0.8318, 0.1983, 0.0998]])
xyxy: tensor([[ 935.2098,  562.9613, 1189.0219,  634.7841]])
xyxyn: tensor([[0.7306, 0.7819, 0.9289, 0.8816]])
ultralytics.engine.results.Boxes object with attributes: