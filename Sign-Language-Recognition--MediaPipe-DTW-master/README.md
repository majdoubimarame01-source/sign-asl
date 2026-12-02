# Sign Language Recognition - using MediaPipe and DTW

![License: MIT](https://img.shields.io/badge/license-MIT-green)

This repository proposes an implementation of a Sign Recognition Model using the **MediaPipe** library 
for landmark extraction and **Dynamic Time Warping** (DTW) as a similarity metric between signs.

![](example.gif)

#### Source : https://www.sicara.ai/blog/sign-language-recognition-using-mediapipe
___

## Set up

### 1. Open terminal and go to the Project directory

### 2. Install the necessary libraries

- ` pip install -r requirements.txt `

### 3. Import Videos of signs which will be considered as reference
The architecture of the `videos/` folder must be:
```
|data/
    |-videos/
          |-Hello/
            |-<video_of_hello_1>.mp4
            |-<video_of_hello_2>.mp4
            ...
          |-Thanks/
            |-<video_of_thanks_1>.mp4
            |-<video_of_thanks_2>.mp4
            ...
```

To automatically create a small dataset of French signs:

- Install `ffmpeg` (for MacOS `brew install ffmpeg`)
- Run: ` python yt_download.py `
- Add more YouTube links in ``yt_links.csv`` if needed
> N.B. The current dataset is insufficient to obtain good results. Feel free to add more links or import your own videos 

### Using a local SL video dataset

The project is configured to read videos from:
`C:\Users\majdo\Documents\dataset\SL`

The expected structure is one folder per sign, with one `.mp4` file per example:
```
SL/
  hello/001.mp4
  hello/002.mp4
  thank you/003.mp4
```

In PowerShell, use the Python 3.12 interpreter that has the project dependencies installed. To activate all 2,000 sign classes without processing every recording, extract up to three reference videos per class:
```
$python = 'C:\Users\majdo\AppData\Local\Programs\Python\Python312\python.exe'
& $python extract_dataset.py --max-videos-per-class 3 --workers 12
& $python main.py --max-videos-per-class 3 --skip-extraction
```

The three reference videos per class give the DTW predictor multiple examples to compare. To use only some signs, add `--classes word1 word2`; to extract all recordings rather than three per class, omit `--max-videos-per-class` (there are 12,505 videos). The extracted landmarks are stored in the project's `data/dataset` folder. Set `SL_VIDEOS_DIR` or `SL_DATASET_DIR` to override either path.

To keep the full dataset manageable, extraction samples up to 20 frames evenly across each video by default. Set `SL_MAX_FRAMES_PER_VIDEO` before running extraction to choose a different limit.

### 4. Load the dataset and turn on the Webcam

- ` python main.py `

### 5. Press the "r" key to record the sign. 

___
## Code Description

### *Landmark extraction (MediaPipe)*

- The **Holistic Model** of MediaPipe allows us to extract the keypoints of the Hands, Pose and Face models.
For now, the implementation only uses the Hand model to predict the sign.


### *Hand Model*

- In this project a **HandModel** has been created to define the Hand gesture at each frame. 
If a hand is not present we set all the positions to zero.

- In order to be **invariant to orientation and scale**, the **feature vector** of the
HandModel is a **list of the angles** between all the connexions of the hand.

### *Sign Model*

- The **SignModel** is created from a list of landmarks (extracted from a video)

- For each frame, we **store** the **feature vectors** of each hand.

### *Sign Recorder*

- The **SignRecorder** class **stores** the HandModels of left hand and right hand for each frame **when recording**.
- Once the recording is finished, it **computes the DTW** of the recorded sign and 
all the reference signs present in the dataset.
- Finally, a voting logic is added to output a result only if the prediction **confidence** is **higher than a threshold**.

### *Dynamic Time Warping*

-  DTW is widely used for computing time series similarity.

- In this project, we compute the DTW of the variation of hand connexion angles over time.

___

## References

 - [Pham Chinh Huu, Le Quoc Khanh, Le Thanh Ha : Human Action Recognition Using Dynamic Time Warping and Voting Algorithm](https://www.researchgate.net/publication/290440452)
 - [Mediapipe : Pose classification](https://google.github.io/mediapipe/solutions/pose_classification.html)
