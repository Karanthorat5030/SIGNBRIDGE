# SignBridge
ISL fingerspelling recognition (ResNet18, Flask). **No trained model is included.**

    py -3.11 -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python training/download_dataset.py      # or add a path to a ZIP
    python training/train.py                 # rerun after dataset changes; --out models_v2 keeps the old one
    python training/evaluate.py
    python app.py                            # http://127.0.0.1:5000

For a CUDA GPU, install the CUDA build of torch from pytorch.org.

## Limits
- Recognises single letters and digits, not ISL words or grammar.
- Near-identical frames can still inflate test accuracy. Webcam accuracy may be much lower; test with new people and backgrounds.
- Training images are used whole, webcam frames are cropped to the hands. Check the two look alike.
