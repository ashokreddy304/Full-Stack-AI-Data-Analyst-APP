from fastapi import FastAPI,UploadFile,File,HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from google import generativeai
from google.generativeai import types
from dotenv import load_dotenv
from rag import build_csv_context
import os
import uuid

load_dotenv()

app = FastAPI(title='CSV Analyst AI')


# CORS - browsers block cross-origin requests by default.
# This tells the browser that requests from the React dev server (port 5173) are allowed.
app.add_middleware(
    CORSMiddleware,
    all_origins = ['htpp://localhost:5173'],
    all_methods = ['*'],
    all_headers = ['*'],
)

# In-memory session store: session_id -> csv context string.
# In production, replace this with Redis or a database. 
sessions: dict[str, str] = {}
# Create the Gemini client once at startup.
# client.aio is the async sub-client - use this in FastAPI async endpoints
# so we don't block the event loop while waiting for the API.

client = generativeai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-2.5-flash" # free tier: 10 RPM, 250 RPD

# ---------------------------------------------------------------------------
# Upload endpoint
# ---------------------------------------------------------------------------
@app.post('/upload')
async def upload_csv(file: UploadFile = File(...)):
    """
    Receives a CSV file, builds a RAG Context string from it stores it under a new session_id, and returns session_id.
    The frontend sends it with every subsequent chat message.
    """

    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400,detail='only .csv files are accepted')
    contents = await file.read()

    try:
        context = build_csv_context(contents)
    except Exception as e:
        HTTPException(status_code=422,detail=f'could not parse csv: {e}')

    session_id = str(uuid.uuid4())
    sessions[session_id] = context

    return {'session_id':session_id,'message': 'csv uploaded and ready.'}

# ---------------------------------------------------------------------------
# Chat endpoint
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    session_id : str
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Receives a user message + session_id.
    Retrieves the stored CSV context, injects it into the prompt, and streams Gemni's response token by token back to the client.
    """
    context = sessions.get(request.session_id)
    if context is None:
        raise HTTPException(
            status_code=404,
            detail='Session not found. Upload a csv first.'
        )
    # RAG step: the csv context is injected into the prompt so gemini
    # "Knows" the data and can answer questions about it. 
    full_prompt = f""" you are an expert data analyst. The user has uploded a csv file.
    Here is the complete data context:

    {context}

    answer questions about this data clearly and concisely.
    cite specific numbers, columns or row values when relevant.
    if a question cannot be answered from the provided data say so explicitly.

    user question: {request.message}
    """
    async def stream_response():
        stream = await client.aio.models.generate_content_stream(
            model = MODEL,
            contents = full_prompt,
            config = types.GenerateContentConfig(max_output_tokens=1024,)
        )
    async for chunk in stream:
        if chunk.text:
            yield chunk.text

    return  StreamingResponse(stream_response(), media_type="text/plain")