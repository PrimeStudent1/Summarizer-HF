#fast api 1. pip install fastapi uvicorn

from fastapi import FastAPI, Request
from pydantic import BaseModel #To validate This request {Python Module}
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re
from fastapi.templating import Jinja2Templates #UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# initialize our fastapi app
app = FastAPI(title="Text Summarizer App", description="Text Summarization using T5", version="1.0")

# model & tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

# Device
# Hardware acceleration setup (Apple Silicon MPS, NVIDIA CUDA, or CPU fallback)
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

# templeting
templates = Jinja2Templates(directory=".")

# Input Schema For Dialogue => string
class DialogueInput(BaseModel):
    dialogue: str


def clean_data(text):
    text = re.sub(r"\r\n"," ", text) #lines
    text = re.sub(r"\s+"," ", text) #Spaces
    text = re.sub(r"<.*?>"," ", text) #html tags <p> <h1>
    text = text.strip().lower()
    return text

# Test The Core Logic for Summarization
def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue) #clean

    #tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    # genrate the summary => token ids
    model.to(device)
    targets = model.generate(
        input_ids = inputs["input_ids"],
        attention_mask = inputs["attention_mask"],
        max_length = 150,
        num_beams=4, #Performace Ko Increase Karne Ke liye
        early_stopping=True
    )

    # token ids convert  to summary => decoding
    # decode the output
    summary = tokenizer.decode(
        targets[0],
        skip_special_tokens=True, #EOS, SEP
    )

    return summary

# API Endpoints #run => python -m uvicorn app:app --reload
@app.post("/summarize/")
async def summarize(dialogie_input: DialogueInput):
    summary = summarize_dialogue(dialogie_input.dialogue)
    return {"summary" : summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )