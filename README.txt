
Project: Medical_Image_Severity_Estimator_With_UI

This package contains your original project files plus a Tkinter UI (ui_app.py) and Grad-CAM utils.
Files included:
- train.py (your training script)
- predict.py (single image prediction)
- batch_predict.py (batch predictions; updated to search recursively)
- prepare_dataset.py, check_dataset.py, visualize_results.py
- ui_app.py (new) - simple GUI to upload image and view prediction + Grad-CAM
- gradcam_utils.py (new) - Grad-CAM implementation for ResNet50
- models/ (place your trained model here as 'severity_model.pth')

How to run:
1) Create virtual environment and activate it.
2) pip install -r requirements.txt
3) Put your trained model file at models/severity_model.pth
4) Run UI: python ui_app.py
5) OR predict single image: python predict.py --image path/to/image.jpg --show
6) OR batch predict: python batch_predict.py --folder path/to/folder --output results.csv --show

Notes:
- The grad-cam expects the model to be ResNet50 and the final fc output size to be 5 classes.
- If you trained with another filename or architecture, update MODEL_PATH and model construction lines in ui_app.py and predict.py accordingly.
