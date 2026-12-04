# maddatainter

Interview practice app. The browser sends webcam frames and answers to a Flask backend (`app.py`), which scores smile, posture and fidgeting on each frame with MediaPipe, gets the questions and the feedback from Gemini, and speaks and listens through the machine's own speakers and microphone.

![Overview: browser JavaScript posts webcam frames and answers to the Flask routes in app.py, which call the frame analysis, frame store and speech modules and the Gemini API](docs/figures/overview.svg)

*Figure 1 - every browser request goes through the routes in `app.py`, which call three modules and Gemini. Frame records go to MongoDB, or to JSON files in the working directory when MongoDB is not reachable.*

## Setup & Run

The 14 code files sit flat in the repo root, while `app.py` imports from a `modules` package and serves the page from `../frontend/templates`. So the files have to be arranged the way the code expects before it starts:

```
backend/
  app.py
  main.py
  config.py
  modules/
    behavior_analysis.py
    behavior_database.py
    behavior_detector.py
    evaluation_module.py
    interview_manager.py
    question_generator.py
    speech_processor.py
frontend/
  templates/
    index.html          (not in the repo)
  static/
    app.js
    interview.js
    video-processor.js
    styles.css
```

- `modules/` - from the import lines in `app.py` and `main.py`
- `frontend/static` and `frontend/templates` - from the `Flask(...)` call in `app.py` (both paths start with `../`)
- `backend/` - from the first line of `config.py` (`# backend/config.py`)
- where the JS and CSS go under `static/` depends on `index.html`. `app.js` imports the other two JS files with `./`, so the three stay in one folder

`index.html` is not in the repo. It has to load `app.js` as a module and provide the 22 element ids that `interview.js` looks up: `interviewType`, `startButton`, `endButton`, `videoElement`, `liveTimer`, `currentQuestion`, `prevQuestion`, `nextQuestion`, `chatMessages`, `chatInput`, `sendMessage`, `voiceButton`, `smileIntensity`, `eyeContact`, `posture`, `fidget`, `cameraStage`, `reviewStage`, `reviewType`, `reviewDuration`, `feedbackPoints`, `newInterviewButton`. `showStage()` switches between elements with the class `stage`.

Then:

```
pip install flask flask-cors opencv-python numpy mediapipe pymongo SpeechRecognition pyttsx3 google-generativeai scikit-learn fuzzywuzzy sentence-transformers textstat rouge-score
cd backend
python app.py
```

Flask listens on port 5004 (`app.run(debug=True, port=5004)`) and `/` serves the page.

The repo has no requirements file and pins no versions, so the pip names are the usual ones for these imports (`cv2` -> `opencv-python`, `sklearn` -> `scikit-learn`, `speech_recognition` -> `SpeechRecognition`, `google.generativeai` -> `google-generativeai`). The list covers everything `app.py` imports at startup, including the text-scoring libraries `evaluation_module.py` imports at its top. The commands are read off the code (the import lines and the `__main__` block of `app.py`) and were not re-run for this write-up.

Also needed:

- a Gemini API key - `app.py` sets it in code in its `genai.configure()` call and does not read the environment
- MongoDB on `localhost:27017` is optional - without it `BehaviorDatabase` gives up after the 5 s connection timeout (`serverSelectionTimeoutMS=5000`) and appends JSON lines to `frame_data_<session_id>.json` instead

One part needs no rearranging. `behavior_analysis.py` has no `modules.` imports and its own `main()`:

```
python behavior_analysis.py
```

It opens webcam 0, draws the landmarks and the four metrics on the frame in an OpenCV window and prints the metrics dict for every frame. `q` quits. It also creates a `sessions/` folder in the working directory for its summary. Going by the code, the summary step after the loop raises for any session with frames (it reads `arms_status` and `eye_contact`, which the analyzers in this file do not set), so nothing gets written under `sessions/<id>/` (not run).

## How It Works

### One interview

1. Start - `interview.js` opens the camera with `getUserMedia` and calls `POST /api/start_session` with the chosen interview type. `app.py` asks Gemini (`gemini-pro`) for 5 questions, takes every non-empty line of the reply as one question, keeps them in the in-memory `sessions` dict under a timestamp id, reads the first question aloud and returns the list.
2. Frames - `video-processor.js` draws the `<video>` element to a canvas and posts it as a JPEG data URL to `POST /api/analyze_frame` every 1000/30 ms. The reply is the metrics for that frame (Figure 2).
3. Answers - typed into the chat, or the voice button calls `GET /get_message`, the server listens on its microphone and the transcript is sent as the answer. `POST /api/evaluate_answer` gives Gemini the question on screen and the answer, reads the feedback aloud and returns it to the chat.
4. Previous and next question only move an index in the browser.
5. End - `POST /api/end_session` sends the chat history and the timer value. Gemini writes an analysis, and the review screen shows it with four metrics and an overall score.

`POST /api/speech_to_text` and `POST /api/print_summary` are also defined in `app.py`. The frontend does not call them.

### Frame analysis

![One frame's round trip: captureFrame() in the browser posts a JPEG to analyze_frame() in app.py, three analyzers each run one MediaPipe model and write their keys into one metrics dict, and the JSON reply goes to updateMetrics() on the page](docs/figures/how-it-works.svg)

*Figure 2 - one frame's round trip. `BehaviorAnalyzer.analyze_frame()` hands the same frame to three analyzers, each runs one MediaPipe model, and the four keys they write are the JSON reply.*

- `FacialAnalyzer` - FaceMesh, 1 face. The first frame with a face is stored as the baseline and scores 0.0. After that five mouth measurements are compared to the baseline (table below)
- `PostureAnalyzer` - Pose. `Slumped Posture` when `shoulder_y - 0.1 - nose_y < 0.15` (shoulder midpoint and nose, in landmark units), else `Upright Posture`. `slumped_time` adds up the seconds between consecutive slumped frames
- `HandAnalyzer` - Hands, wrist of the first detected hand. `Fidgeting Detected` when the wrist moved more than 0.1 since the last frame with a hand, at most once per 1.0 s. Otherwise `No Fidgeting`
- nothing detected gives `0.0`, `Unknown` and `No Hands Detected`
- `updateMetrics()` in `interview.js` paints a readout green for a smile above 0.5, `Upright Posture` and `No Fidgeting`

Smile score, `FacialAnalyzer._analyze_smile_intensity()`:

| measurement | how it is taken | factor | weight |
|---|---|---|---|
| mouth width | larger of two corner-to-corner distances (landmarks 61-291 and 76-306) | `(width / base - 1) * 6` | 0.35 |
| mouth height | distance between the mean `top_inner` and the mean `bottom_inner` lip point | `ratio * 3` if `ratio > 1.2`, else `(1 - ratio) * 2`, with `ratio = height / base` | 0.15 |
| corner elevation | y of `center_top` (mean of landmarks 0 and 267) minus y of a mouth corner, averaged over both corners | `(elevation - base) * 8` | 0.25 |
| teeth visibility | mean vertical gap between the inner lips times the convex hull area of the 15 `teeth_region` landmarks | `(teeth / base - 1) * 4` | 0.15 |
| smile line depth | mean z of the 10 `smile_lines` landmarks | `(depth - base) * 4` | 0.10 |

`base` is the value from the baseline frame (the divisions add `1e-5` to it). The weighted sum is blended with the mean of the last 3 values (`0.8 * current + 0.2 * mean`), passed through `tanh(2x)` and clipped to 0..1.

### Questions, feedback and speech

- three Gemini calls, all written inline in `app.py` - 5 questions in `start_session()`, feedback per answer in `evaluate_answer()`, the closing analysis in `end_session()`
- `speech()` in `speech_processor.py` - `pyttsx3` `say()` and `runAndWait()`, so the audio comes out of the machine that runs Flask and the HTTP response waits until it has finished speaking
- `text()` in `speech_processor.py` - `speech_recognition` listens on that machine's default microphone and sends the audio to Google (`recognize_google`). Returns an empty string when nothing is recognised

### What gets stored

- `sessions` dict in `app.py` - type, questions, start time and one metrics dict per frame. In memory only
- MongoDB `interview_db.behavior_data` - one document per frame: timestamp, `smile_intensity`, `eye_contact`, `arms_status`, `fidget_status`, `slumped_time`
- `frame_data_<session_id>.json` in the working directory - the same record as one JSON line, when MongoDB is down or an insert fails. The session id is only in the file name
- `interview_db.session_summaries` and `session_summary_<session_id>.json` - written by `main.py`

### The OpenCV loop

`main.py` and `behavior_detector.py` are a second implementation of the frame analysis that does not go through the browser. `out()` in `main.py` reads webcam 0 (it tries 1 to 4 if 0 does not open) at 640x480 with OpenCV, runs `BehaviorDetector.analyze_frame()` on each frame, saves every frame through `BehaviorDatabase` and returns five summary values at the end (average smile, arms crossed %, eye contact %, fidget count, total slumped time). `BehaviorDetector` has the same smile, posture and fidget rules plus `detect_eye_contact()` and `detect_crossed_arms()`. `main.py` only defines `out()` (no `__main__` block), so it has to be called from other code.

## What's In The Repo

| file | what it is | part of |
|---|---|---|
| `app.py` | Flask app - 8 routes, the Gemini prompts, the `sessions` dict | web app (entry point) |
| `behavior_analysis.py` | `FacialAnalyzer`, `PostureAnalyzer`, `HandAnalyzer`, `BehaviorAnalyzer`, plus `BehaviorVisualizer`, `SessionManager` and a standalone webcam loop | web app, also runs on its own |
| `behavior_database.py` | `BehaviorDatabase` - MongoDB writes with a JSON-lines fallback | web app, OpenCV loop |
| `speech_processor.py` | `text()` (microphone -> text) and `speech()` (text -> speakers) | web app |
| `evaluation_module.py` | answer vs ideal answer scoring (TF-IDF cosine, Jaccard, fuzzy ratio, sentence embeddings, ROUGE-1, ROUGE-L, Flesch reading ease) and a feedback text builder | imported by `app.py` |
| `app.js` | creates `VideoProcessor` and `InterviewManager` when the page has loaded | web app (browser) |
| `video-processor.js` | `VideoProcessor` - grabs frames from the `<video>` element and posts them | web app (browser) |
| `interview.js` | `InterviewManager` - interview flow, chat, live readouts, review screen | web app (browser) |
| `styles.css` | dark theme for the page | web app (browser) |
| `behavior_detector.py` | `BehaviorDetector` - frame analysis with eye contact and crossed arms | OpenCV loop |
| `main.py` | `out()` - webcam loop over `BehaviorDetector` | OpenCV loop |
| `interview_manager.py` | `InterviewManager` - session bookkeeping and answer scoring by word counts and word overlap with the question | separate |
| `question_generator.py` | `QuestionGenerator` - Gemini prompts per interview type, reply cleanup, 15 built-in fallback questions | separate |
| `config.py` | `Config` - settings read from the environment with `python-dotenv` | separate |

The three files marked separate are not imported by `app.py` or `main.py`. `interview_manager.py` also imports `database/db_manager.py`, which is not in the repo. The routes the page uses do not call the scoring functions in `evaluation_module.py`.

## Optimizations Worth Doing Next (not done here)

- `video-processor.js` `startProcessing()` fires a request every 1000/30 ms whether or not the last one came back. Each one is a JPEG encode, a base64 POST and three MediaPipe passes on the server, so whenever the server needs more than 33 ms per frame the requests start to overlap. Keeping one request in flight (skip the tick while waiting) caps it at one frame being analysed at a time. Not done because it changes how many frames get analysed, and the fidget and slumped-time numbers depend on that.
- `app.py` `evaluate_answer()` and `start_session()` call `text_to_speech()` before they return, and `runAndWait()` blocks. The feedback text only reaches the chat after it has been read out in full (`start_session()` also sleeps 1 s). Returning the JSON first and speaking from a worker thread fixes that. Not done because it changes the timing, and it is not clear how `pyttsx3` behaves when two requests speak at once.
- `app.py` `analyze_frame()` appends every frame's metrics to `sessions[session_id]['metrics']` and the list is never read or freed, so memory is O(frames) per session. Running totals (frame count, smile sum, upright frames, fidget count) would be O(1) per session and could also feed the review numbers in `end_session()`. Not done because it changes what is stored.
- `behavior_database.py` `save_frame_data()` does one `insert_one` per frame, and in fallback mode `_save_to_file()` opens and closes the file for every record. Buffering per session and flushing every N frames with `insert_many` (or one write) turns N round trips into 1. The catch is that buffered frames are lost on a crash and something has to flush when the session ends.
- `behavior_analysis.py` - `FacialAnalyzer`, `PostureAnalyzer` and `HandAnalyzer` each run `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` on the same frame, so 3 full-frame conversions where 1 is needed. `BehaviorAnalyzer.analyze_frame()` could convert once and pass the RGB frame down. That needs a signature change on the three `analyze_frame()` methods and relies on MediaPipe not writing into its input, so not done. Small next to the three model passes. `behavior_detector.py` converts twice per frame the same way.
- `evaluation_module.py` loads `SentenceTransformer('all-MiniLM-L6-v2')` at import time, and `app.py` imports the module at startup. Loading the model on the first `semantic_similarity()` call takes it out of startup. Not done because it changes import-time behaviour.

## Issues & Special Notes

- the web app does not start from a fresh clone - the layout under Setup & Run has to be rebuilt and `index.html` written first
- the review screen shows fixed numbers - `end_session()` uses a literal dict (smile 0.75, eye contact 85.0, posture 90.0, 2 fidgets), so the overall score is always `0.75 * 25 + 85.0 * 0.35 + 90.0 * 0.4 = 84.5`. The per-frame metrics kept in `sessions` are not read
- needs a Gemini API key, set in code in the `genai.configure()` call in `app.py`. The model name `gemini-pro` is set in code too (not checked whether the API still serves it)
- microphone and speakers are the ones on the machine running Flask, so the browser and the server have to be the same machine for the speech part
- the web path has no eye contact value - `BehaviorAnalyzer` returns smile, posture, slumped time and fidget status, so the `Eye Contact` readout prints `undefined`. Eye contact and crossed arms only exist in `behavior_detector.py`
- `app.py` creates one `BehaviorAnalyzer` at import, so the smile baseline (first frame with a face) and `slumped_time` carry over from one interview to the next until Flask restarts
- Flask runs with debug mode on (`app.run(debug=True)`) and `CORS(app)` allows every origin

## Requirements

- Python 3 (the repo does not say which version it was written for)
- the packages from the pip line above. `mediapipe` has to provide the `mp.solutions` API (`face_mesh`, `pose`, `hands`)
- a webcam for the browser, a microphone and speakers on the machine running `app.py`
- network access for Gemini and for Google speech recognition
- MongoDB on `localhost:27017` (optional)
- a browser with `getUserMedia` and ES modules

The live loop (browser -> `app.py` -> `behavior_analysis.py` -> readouts) and the Gemini question and feedback calls are in place. The review screen shows fixed numbers, and the repo needs the folder layout above and an `index.html` before it starts.
