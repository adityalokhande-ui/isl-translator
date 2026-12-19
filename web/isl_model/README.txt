Trained ISL letter model used by with-isl.html:
  isl_model.onnx       MobileNetV3-small exported to ONNX (27 classes: a-z + no_sign)
  class_labels.json    index -> class name

These are the bundled files loaded when you click ISL on with-isl.html.
Current bundle: 160x160 MobileNetV3-small, 27 classes, epoch-16 checkpoint of a
24-epoch run (stopped at epoch 17; last 7 epochs not trained).
Validation: 99.48% studio / 98.97% background-shifted composites (same-source
photos; sanity only). Independent 23 reference photos: 21.7% full-frame,
31.8-36.4% with MediaPipe hand crops. Not a live-webcam accuracy claim yet.
To retrain, see training/isl_letters/README.md and copy the new
isl_model.onnx + class_labels.json here (and bump ASSET_VERSION in
isl-letters.js + the script query in with-isl.html).
