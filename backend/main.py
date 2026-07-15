from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Math Tutor Agent BE")

class ChatQuery(BaseModel):
    message: str
    thread_id: str

@app.post("/api/chat")
async def chat_endpoint(payload: ChatQuery):
    # This is where your compiled LangGraph instance will live:
    # response = await graph.ainvoke({"messages": [("user", payload.message)]})
    
    # Mocking the decoupled backend calculation response for now
    simulated_agent_reply = f"Backend received: '{payload.message}' for thread {payload.thread_id}."
    return {"status": "success", "reply": simulated_agent_reply}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)