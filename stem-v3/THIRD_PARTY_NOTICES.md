# Third-Party Notices

StemLab uses the following third-party components for on-device stem separation.

## Spleeter

Copyright (c) 2019-present Deezer SA.

Source: https://github.com/deezer/spleeter

License: MIT.

The Android app uses the converted five-stem TensorFlow Lite model distributed
by `jinay1991/spleeter` v2.3. That project is also MIT licensed and documents
that its pretrained checkpoints originate from Deezer Spleeter.

Source: https://github.com/jinay1991/spleeter

Android model:

- Release: `v2.3`
- Archive: `5stems.tar.gz`
- Packaged file: `5stems.tflite`
- Packaged size: `196,639,392` bytes
- Inputs: stereo float waveform
- Outputs: vocals, drums, bass, piano, other

The model is downloaded by the Android build, verified by its expected size,
and packaged uncompressed so TensorFlow Lite can memory-map it directly.

The existing iOS plugin still uses its legacy native Spleeter integration and
model data. The Android implementation does not package or execute that legacy
runtime.

## TensorFlow Lite

Copyright 2019 The TensorFlow Authors.

Source: https://github.com/tensorflow/tensorflow

Android dependencies:

- `org.tensorflow:tensorflow-lite:2.16.1`
- `org.tensorflow:tensorflow-lite-select-tf-ops:2.16.1`

License: Apache License 2.0.

## MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Apache License 2.0

TensorFlow Lite is distributed under the Apache License, Version 2.0. The full
license text is available from the TensorFlow repository at:
https://github.com/tensorflow/tensorflow/blob/master/LICENSE
