#responsible for feature extraction and matching

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from app import load_or_generate_embeddings
import os

app = FastAPI()
    
# Mount static directory if needed
app.mount("/static", StaticFiles(directory="modelbackend/static"), name="static")

templates = Jinja2Templates(directory="modelbackend/templates")

# Load cached embeddings once when the server starts
young_embeddings = load_or_generate_embeddings("dataset/young", "young_embeddings")
old_embeddings = load_or_generate_embeddings("dataset/old", "old_embeddings")

# Route to serve index.html template
@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Example of using these embeddings in an endpoint
@app.get("/get_best_match/")
def get_best_match(input_image: str, dataset: str):
    if dataset == "young":
        embeddings = young_embeddings
    else:
        embeddings = old_embeddings
    
    # Implement your feature matching logic here
    input_features = extract_features(input_image)  # Ensure this function is defined elsewhere
    best_match = find_best_match(input_features, embeddings)
    return {"best_match": best_match}
