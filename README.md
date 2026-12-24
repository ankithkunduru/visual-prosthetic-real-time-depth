# Visual Prosthetic Real-time Depth Simulation
Co-created system that simulates prosthetic vision in real time, and allows for blind navigation through analyzing depth of scenes using computer vision techniques.

## How to start our real-time phosphene video feed demo:

Make sure you have anaconda/miniconda installed.
Download program2.py
Navigate to the folder containing program2.py

Run these in your terminal:
	conda create -n prosthetic python=3.11 -y
	conda activate prosthetic
	python -m pip install opencv-python numpy torch torchvision pillow "transformers>=4.51,<5"
	python program2.py



## How to run our evaluation experiment:

Pull this repo, and open the "scenes" folder. In "scenes", add your own images of "blocked" "left" "right" or "straight" within those respective folders. Add at least 3 images per category for good results.

Open evaluation.py and edit your participant name (If you forget to edit this, you can just change the name of the generated folder in Results.
In the same conda environment as the real-time system, run:
	python evaluation.py
You should get a game-like user interface where there are 48 trials.
Close the window when the graphs display at the end of the trial.
Change participant name and random seed every time you test this on a new participant.
Each new trial should create another folder within the "Results" folder that is generated.
Once all participants are done, run:
	python aggregate_results.py
A new folder will be generated called "combined results" and per every resolution it will output several graphs of the participants' scores.
