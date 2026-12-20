# Assessing Student Engagement When Brief Movements Resemble Distraction

`SQ.ipynb` extends our previous computer vision project on student engagement. It takes a ten-second webcam clip from DAiSEE and predicts one of four engagement levels for the clip.

**Test accuracy was 57.29%, up from 54.32% in the previous project.** The revised model classified 53 more clips correctly and uses video alone.

## Project Overview

A student may sneeze, stretch, adjust their posture or momentarily look away from the screen while remaining attentive to the lecture. A system that relies on individual frames may incorrectly classify such sudden movements as signs of distraction.

The motivation behind this extension was to account for the duration and temporal context of these movements. For instance, a student turning their head away for a second and immediately returning to their original position differs from a student continuously looking away from the screen.

To address this, we introduced a temporal convolutional network (TCN) to capture changes in facial expressions and body posture, along with a temporal persistence pooling mechanism to distinguish momentary visual changes from sustained patterns of behaviour.

## Changes from the CV project

| Component | Previous CV project | Current SQ project |
|---|---|---|
| Notebook | `CV-1(0.5).ipynb` | `SQ.ipynb` |
| Input | Video and audio | Video only |
| Sampling | Up to 16 frames with padding | 24 evenly spaced observations |
| Face | MTCNN and EfficientNet-B0 | MediaPipe Face Landmarker and an expression ViT |
| Audio | CNN on Mel spectrograms | Removed |
| Temporal modelling | Transformer encoders | Frame differences and two residual TCN blocks |
| Fusion | Attention across modalities | Temporal summaries, persistence features and a frame vote |
| Training objective | Engagement classification | Engagement classification, ordinal loss, frame voting and three auxiliary tasks |

The earlier model combined evidence from several sources. In this version, we focused on the timing of visible behaviour. The wider crop retains the position of the head relative to the shoulders, while the closer crop captures facial expressions. Sampling at regular intervals gives each window of observations a consistent time span.

## Architecture

### 1. Frame sampling and preprocessing

We divide each clip into 24 equal intervals and sample the centre of each interval. Consecutive samples are approximately 0.42 seconds apart.

MediaPipe locates the face. We extract a square face crop and a wider crop centred slightly lower to include the shoulders. Both are resized to 224 × 224 pixels. If face detection fails, the model uses the centre of the frame for context. Separate masks indicate whether the frame was decoded and whether a face was detected.

### 2. Visual feature extraction

The two pretrained image encoders remain frozen. We cache their outputs once and reuse them across training runs.

| Input stream | Features per frame | After projection |
|---|---:|---:|
| Facial expression ViT | 768 | 48 |
| DINOv2-Base | 768 | 32 |
| Expression and geometry measurements | 71 | 64 |

The 71 measurements comprise seven expression probabilities, 52 facial blendshape coefficients, nine head transformation values and three measurements of face position and scale.

We standardise each stream using valid training observations. The three projections and two masks give 146 values, which the model maps to a 96-dimensional frame representation.

### 3. Temporal convolutional branch

For each sampled frame, we calculate the absolute difference between its representation and the preceding one. We set the difference to zero at the start of a clip and across decoding gaps.

The model combines the frame representation and its difference, then projects the resulting 192 values back to 96. Two residual convolutional blocks use kernels of size three with dilations of one and two. Together, they cover seven input positions, or about 2.5 seconds.

The branch summarises the sequence using the mean, standard deviation and an attention-weighted mean. These capture typical appearance, variation and observations that carry greater weight in the prediction. Together they produce **288 features**.

### 4. Permutation-centred temporal persistence pooling

This is the main architectural addition. Consider two clips in which a cue is strong in four sampled frames. In the first clip, all four responses occur together. In the second, each response is separated by an inactive frame. Counting the responses gives the same answer for both clips.

The pooling branch distinguishes these patterns in four steps.

1. It creates 18 cues per frame. Six represent evidence on either side of the three boundaries between engagement levels. A separate layer learns another 12 cues.
2. It multiplies the strengths of each cue across windows of two and four consecutive face detections, then averages the products for each window length.
3. It calculates the expected product if the same cue values were randomly reordered while keeping missing observations in place. The notebook computes this expectation directly without repeatedly shuffling frames.
4. It subtracts the expected product from the observed average. A positive score means strong responses cluster more closely than expected from the values present in that clip.

Two samples span about 0.42 seconds and four span 1.25 seconds. A missing face breaks a window. If no complete window exists, its persistence score is zero.

The branch produces **36 persistence scores** and **36 cue statistics** consisting of each cue's mean and standard deviation. The classifier learns how much weight to give these measurements.

### 5. Fusion and classification

The final representation contains 288 temporal features, 72 features from the pooling branch and two coverage rates for successful decoding and face detection. A projection reduces these 362 inputs to 96 values.

The classifier adds one quarter of the mean frame logits over valid faces to the clip logits. The highest combined score determines the final rating. Three auxiliary heads predict boredom, confusion and frustration during training. Inference requires only the video.

## Dataset

We used the [DAiSEE dataset on Kaggle](https://www.kaggle.com/datasets/olgaparfenova/daisee). The notebook matches each label to a video within its original split and checks for overlapping learners and clip identifiers.

| Split | Learners | Very low (0) | Low (1) | High (2) | Very high (3) | Clips |
|---|---:|---:|---:|---:|---:|---:|
| Training | 69 | 34 | 213 | 2,617 | 2,494 | 5,358 |
| Validation | 19 | 23 | 143 | 813 | 450 | 1,429 |
| Test | 21 | 4 | 84 | 882 | 814 | 1,784 |
| **Total** | **109** | **61** | **440** | **4,312** | **3,758** | **8,571** |


## Results

### Comparison with the previous project

| Test metric | Previous CV model | Current SQ model |
|---|---:|---:|
| Correct predictions | 969 | 1,022 |
| Misclassifications | 815 | 762 |
| Accuracy | 54.32% | 57.29% |

Across 1,784 test clips, accuracy improved by **2.97 percentage points** and the number of errors fell by **6.50%**. The current model achieved a weighted F1 of 55.91% and a macro F1 of 30.40%.