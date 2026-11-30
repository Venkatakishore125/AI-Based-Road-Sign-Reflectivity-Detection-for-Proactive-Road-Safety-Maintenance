# AI-Based Road Sign Reflectivity Detection for Proactive Road Safety Maintenance

A Streamlit dashboard for detecting and classifying road signs as **Reflective** or **Non Reflective** using a custom-trained YOLOv8 Small model.

## Features

- Upload an image and detect road signs
- Upload a video and analyze sampled frames
- Optional local webcam detection
- Display class labels and confidence scores
- Summarize reflective and non-reflective detections
- Export detection results to CSV
- Download annotated images

## Project structure

```
.
├── app.py
├── requirements.txt
├── .gitignore
├── MODEL_CARD.md
├── README.md
├── models/
│   └── best.pt              # Add your trained model here (not committed by default)
└── reports/
```

## Setup (Windows PowerShell)

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy your trained YOLO weights to `models/best.pt`, then run:

```powershell
streamlit run app.py
```

If your model is stored elsewhere, set the `MODEL_PATH` environment variable before launching Streamlit.

## Model classes

- `0`: Non Reflective
- `1`: Reflective

Confirm that these IDs match the class order used during training.

## Notes

- Confidence is the model's confidence for an individual detection; it is not the same as overall model accuracy.
- Webcam capture through OpenCV accesses the computer running the Streamlit process. For a remotely hosted app, use a browser-camera solution instead.
- The trained `best.pt` file is not included in this repository. Add it locally or distribute it using Git LFS or a GitHub Release if its size requires it.

## License

Add a license before redistributing this project.
