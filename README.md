# AI Real Converter

The Next.js app uses browser-based image processing on Netlify. The optional FastAPI service runs separately and adds Python image processing and video-frame scoring. Netlify's build-time Python installation does not host the FastAPI app as a web service.

## Run both locally

Install the frontend and Python dependencies:

```sh
npm ci
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Start FastAPI with `.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000`, then start Next.js in a separate terminal with `npm run dev`. Open `http://localhost:3000` and select **Python API (:8000)**. Check `http://127.0.0.1:8000/health` to confirm that the service is running.

The detector loads its model on the first scoring request. If the model cannot load, the API reports that it used a frequency-based heuristic instead. Neither score proves how the media was created.
