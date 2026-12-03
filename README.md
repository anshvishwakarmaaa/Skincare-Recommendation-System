# ALSKINCARE

ALSKINCARE is a local-first skincare journal. Take a photo check-in, review visible skin patterns, save a routine note, and compare observations over time. The results page includes a local chatbot with cited skincare answers and general conversation through Ollama.

Model scores support personal tracking. For medical concerns, consult a dermatologist.

## Screenshots

### Homepage

![ALSKINCARE homepage with a portrait and a Start a check-in button](docs/screenshots/home.png)

### Photo check-in

![Photo check-in with upload and camera options, photo tips, and consent](docs/screenshots/check-in.png)

### Check-in history

![Dashboard with synthetic check-ins and trends for model scores](docs/screenshots/dashboard.png)

The dashboard uses synthetic check-ins.

## Features

- Upload a photo or use your camera. The app checks brightness and blur and lets you preview the image before submission.
- Review model scores, save routine notes, and reopen past check-ins. Compare scores across check-ins on the dashboard.
- Ask the local chatbot for skincare guidance with source links or use it for general questions and follow-ups.
- Manage your profile and delete individual check-ins, all check-ins, or your account. The app saves results and notes and discards the uploaded photo after processing.

## Run locally

Use Python 3.10 with the pinned dependencies. From PowerShell on Windows:

```powershell
git clone https://github.com/anshvishwakarmaaa/Skincare-Recommendation-System.git
cd Skincare-Recommendation-System
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe app.py
```

Open [ALSKINCARE locally](http://127.0.0.1:5000/), create an account, and start a check-in. The repository includes the inference checkpoint and thresholds. Flask uses SQLite by default and creates the local tables on the first request.

If your virtual environment is already set up, run only the last command from the project root. On macOS or Linux, create the environment with Python 3.10 and use `venv/bin/python` in place of the Windows executable path.

### Enable local chat generation

Install [Ollama](https://docs.ollama.com/windows) on the same machine as Flask, then download the default model:

```powershell
ollama pull qwen2.5:3b
```

Leave Ollama running and open a saved check-in. Try “How often should I reapply sunscreen?” for a cited answer or “What is a haiku?” for general chat. No hosted API key is required.

| Chat mode | Behavior |
| --- | --- |
| Auto | Uses the skincare guides when the question matches and the local model for other questions. |
| Skincare guides | Retrieves relevant passages and uses the model to generate a cited answer. Cited guide summaries remain available when Ollama is offline. |
| General chat | Uses the local model and recent messages for broader questions. |

## Deploy a demo on Render

1. In the [Render Dashboard](https://dashboard.render.com/), choose **New > Blueprint** and connect this GitHub repository.
2. Select the branch containing [render.yaml](render.yaml), review the Free web service and PostgreSQL database, and apply the Blueprint.
3. Watch the deployment logs. When the service is live, open its Render URL and visit the path /api/health. Then sign up and complete a photo check-in.

The Blueprint installs CPU-only PyTorch, runs database migrations, and generates a session secret. The database keeps accounts and check-ins across web service restarts. Render Free PostgreSQL expires after 30 days. If the image model exceeds the Free web service's memory limit, choose a larger instance before enabling inference on that service.

The hosted demo provides cited skincare guide summaries. The experimental face-zone API requires the optional MediaPipe dependency available in the local setup. Generated replies and General chat require Ollama on the same host as Flask. Ollama running on your PC is available to your local Flask app.

## Configuration

Set optional values in `.env` or in the process environment.

| Variable | Purpose |
| --- | --- |
| `OLLAMA_CHAT_MODEL` | Exact tag of an installed local model. Defaults to `qwen2.5:3b`. |
| `DATABASE_URL` | SQLAlchemy database URL. Defaults to SQLite. |
| `SECRET_KEY` | Stable Flask session key. Set a private random value for deployment. |
| `PORT` | Flask port. Defaults to `5000`. |

Ollama runs at `127.0.0.1:11434`. If general chat is unavailable, check that Ollama is running and that its installed model tag matches the app configuration.

## How it works

- **Photo analysis.** Flask receives the image and PyTorch runs the FixedSkinModel checkpoint. The app stores per-condition model scores with the check-in. Similar lighting, distance, and framing make repeated photos easier to compare.
- **Retrieval-augmented generation.** Keyword retrieval ranks entries in the local guide collection. Flask sends matching passages and recent messages to Ollama, then maps valid citation IDs to the retrieved source URLs.
- **Storage.** SQLAlchemy stores accounts, observations, and routine notes. The results page keeps the recent chat history in memory.

## Project layout

| Path | Purpose |
| --- | --- |
| [app.py](app.py), [auth.py](auth.py) | Flask routes, inference, and account flows |
| [models.py](models.py), [migrations/](migrations/) | Database models and schema migrations |
| [frontend/](frontend/) | Pages, styles, and browser interactions |
| [skincare_rag.py](skincare_rag.py), [guide collection](data/skincare_guides.json) | Local retrieval, generation, and source metadata |
| [train.py](train.py), [src/](src/) | Model training and evaluation |
| [tests/](tests/) | Integration tests for check-ins, account isolation, deletion, and chat |

## Development

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration tests use an in-memory database and simulated Ollama responses. See [MODEL_UPGRADE.md](MODEL_UPGRADE.md) for experimental model and training notes.

## License

```
MIT License

Copyright (c) 2026 Ansh Vishwakarma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```
