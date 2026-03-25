# Mask Model Setup

This app performs real detection in browser with:

- Face detector: BlazeFace
- Your trained mask classifier: TensorFlow.js model

## Option 1: Load model from folder

Put converted files in model folder:

- model/model.json
- model/*.bin

The page will auto-try loading from model/model.json on startup.

## Option 2: Load model from page

If model folder is empty:

1. Click Choose Model Files
2. Select model.json and all matching .bin shards
3. Click Load Selected Model

## Expected class order

Current mapping in script:

1. Mask
2. No Mask
3. Mask Incorrect

If your class order is different, update CLASS_LABELS in script.js.

## Convert Keras model to TensorFlow.js

Install converter:

```bash
pip install tensorflowjs
```

Convert:

```bash
tensorflowjs_converter --input_format=keras path/to/model.h5 model/
```

## Run locally

Use a local server for webcam and model loading:

```bash
npx serve .
```

Then open the localhost URL.
