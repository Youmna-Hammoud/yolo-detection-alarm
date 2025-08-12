# Real-Time Object Detection with YOLO and Alarm

A simple Python script that uses the Ultralytics YOLO model to detect a specific object (e.g., bottle) in your webcam feed. When the target is detected, an alarm sound plays and a visual alert shows on screen.

## Features
- Real-time detection via webcam
- Customizable target object
- Plays alarm sound on detection
- Shows bounding boxes and FPS

## Setup

1. Clone this repo:

```bash
git clone https://github.com/yourusername/your-repo.git
cd your-repo
```
2. Install dependencies:

```bash
pip install -r requirements.txt
```
3. Add your alarm sound file as alarm.mp3 in the project folder.

## Usage
Run the script:

```bash
python main.py
```
Press q to quit.

## Configuration

Modify these in detector.py:

- monitored_object (default: 'bottle')

- alarm_duration (seconds)

- cooldown (seconds between alarms)

## Requirements
- Python 3.8+

- Webcam

- Packages listed in requirements.txt