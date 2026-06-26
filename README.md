# Echocardiography EF Analysis

An explainable deep-learning pipeline that estimates left-ventricular ejection
fraction (EF) from echocardiography videos. The system segments the left
ventricle frame by frame, detects end-diastole (ED) and end-systole (ES),
estimates EF with Simpson's method, and renders an annotated analysis video so
the result can be inspected, not just trusted.

![Demo](assets/demo.gif)

## How it works

Given an echocardiography video, the pipeline runs four stages:

1. **LV segmentation** — a fine-tuned U-Net segments the left ventricle in every
   frame.
2. **ED/ES detection** — end-diastole frames are found with peak detection on the
   LV-area curve; end-systole frames are found with a bidirectional LSTM. Each
   method is used where it performs best.
3. **EF estimation** — for every cardiac cycle, ED and ES volumes are estimated
   with single-plane Simpson's method, and EF is computed as
   `(EDV - ESV) / EDV`. The final EF is the median across detected cycles.
4. **Explainable output** — an annotated video is rendered with the segmentation
   overlay, ED/ES markers, a live LV-area curve, and the EF reading, alongside a
   per-cycle breakdown.

## Why this design

- **Segmentation + Simpson over end-to-end regression.** Predicting EF directly
  from video is a black box. Going through segmentation and an explicit volume
  calculation keeps every step inspectable, which matters for a clinical
  measurement.
- **Peak detection for ED, LSTM for ES.** Both methods were evaluated; peak
  detection was stronger for ED and the LSTM for ES, so each is used where it
  wins rather than forcing one method on both.
- **Explainability is part of the output, not an afterthought.** The annotated
  video makes the model's reasoning visible: what it segmented as the left
  ventricle, where it placed ED and ES, and how the LV area evolves over time.

## Architecture

- **Models:** a fine-tuned U-Net for segmentation and a bidirectional LSTM for
  ED/ES detection, pre-trained on CAMUS, then jointly fine-tuned on CAMUS and EchoNet-Dynamic.
- **Backend:** FastAPI serves the pipeline — video upload, analysis, and the
  rendered output. Models are loaded once at startup rather than per request.
- **Frontend:** a React + Tailwind interface that displays the EF estimate, the
  per-cycle measurements, and the annotated analysis video.

## Results

CAMUS Results:

| Metric | Value |
| --- | --- |
| Segmentation Dice | 0.931 |
| EF MAE | 5.43 |
| EF correlation (r) | 0.832 |


Echonet Results:

| Metric | Value |
| --- | --- |
| EF MAE | 7.90 |
| EF correlation (r) | 0.76 |

## Notes

This is a research and demonstration project. It is not a medical device and its
output must not be used for clinical diagnosis. The models were trained on
CAMUS and EchoNet-Dynamic data; videos from other sources may produce lower-quality
segmentation due to domain shift.