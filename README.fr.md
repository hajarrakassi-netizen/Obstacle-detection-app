# AI Front Obstacle Assistant

A real-time computer vision system with Arabic voice alerts that helps blind and visually impaired people become aware of obstacles directly in front of them.

> **Safety notice:** This project is an experimental prototype. It is an assistive aid only and **must not replace** a white cane, a guide dog, or other mobility aids. Detection is not guaranteed to be accurate in every situation.

## Overview

The application reads video from a camera, detects objects with a deep learning model, and checks whether any of them are in the user's front zone. It estimates how close each obstacle is and warns the user by voice, continuously, for as long as the obstacle remains in front of them.

**Use case:** mobility assistance for people with visual impairments, or a navigation aid.

## Features

- **Real-time object detection** with **YOLOv8** (people, chairs, cars, doors, and more).
- **Front-zone filtering:** objects on the sides are ignored; only the central area of the camera view (about 40% of the field of view) is analyzed.
- **Proximity estimation:** the ratio between the object's area and the frame decides whether it is a **close obstacle** (urgent warning) or a **medium-distance obstacle** (normal warning).
- **Arabic voice alerts (TTS)** using **gTTS**, with in-memory caching and asynchronous playback (multi-threading) so the video never slows down.
- **Live HUD** showing system status, detection zones, and FPS.
- **Google Gemini API** integration for AI features.

## Technologies

| Area | Tools |
|------|-------|
| Language | Python 3.11 |
| Computer vision and AI | OpenCV (`opencv-python`), Ultralytics (`YOLOv8`), Google Gemini API (`google-genai`) |
| Audio | Google Text-to-Speech (`gTTS`), `pygame` |
| Speech input | `SpeechRecognition` |
| Configuration | `python-dotenv` |

## Getting Started

### 1. Get a Gemini API key

Create a free API key in [Google AI Studio](https://aistudio.google.com/).

### 2. Create your `.env` file

In the project's root folder, create a file named exactly `.env` containing one line:

```
GEMINI_API_KEY=your_key_here
```

No spaces and no quotes. **Never share this file or upload it to GitHub.** It is already listed in `.gitignore`.

### 3. Run the project

**Method 1: Automatic launch (Windows, recommended)**

1. Double-click **`run.bat`**.
2. The script installs the required libraries and starts the camera.

**Method 2: Manual launch from the terminal**

1. Open a terminal in the project folder.
2. Install the dependencies:

   ```bash
   py -3.11 -m pip install -r requirements.txt
   ```

3. Start the application:

   ```bash
   py -3.11 main.py
   ```

Press **`q`** on the keyboard to quit the application.

## Project Structure

```
ObstacleApp/
├── main.py            # Main application
├── requirements.txt   # Python dependencies
├── run.bat            # One-click launcher (Windows)
├── yolov8n.pt         # YOLOv8 nano model weights
├── .env               # Your private API key (not uploaded)
├── .gitignore
└── README.md
```

## Limitations

- Accuracy depends on lighting, camera quality, and the objects the model was trained on.
- Distance is estimated from object size, not measured with a depth sensor.
- Voice alerts through gTTS require an internet connection.
- The project has not yet been validated with a large group of real users.

## Roadmap

- Test with users from visually impaired communities and collect their feedback.
- Add more alert languages (English, French, Moroccan Arabic).
- Port to a mobile app.

## Contributing

Feedback and suggestions are welcome, especially from people who are blind or visually impaired and from accessibility specialists.

## Author

Created by a 17-year-old student from Morocco, learning AI development and building tools for accessibility.
