##`app/serve.py`


#FastAPI app exposing `/health`, `/predict`, and a simple web UI at `/`.


# app/serve.py
from aiohttp import request
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from nlp.infer import predict


app = FastAPI(title="CR Postal Code Finder (ES)")


# If you ever host frontend separately, CORS helps. Same-origin works fine too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Static and templates
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")


class PredictIn(BaseModel):
    text: str
    top_k: int | None = 3


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def do_predict(inp: PredictIn):
    res = predict(inp.text, top_k=inp.top_k or 3)
    return {"input": inp.text, "predictions": res}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "title": "Buscador de Código Postal (CR)"})
