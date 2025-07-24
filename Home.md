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

model.predict (object detection)

<img width="626" height="244" alt="image" src="https://github.com/user-attachments/assets/54b95f12-4648-49a0-b877-06d3dd289543" />

model.track (allows us to track player objects and shows their id) (object tracking)

<img width="927" height="259" alt="image" src="https://github.com/user-attachments/assets/1664c76a-8371-48a6-b1aa-14242b4d3de1" />


