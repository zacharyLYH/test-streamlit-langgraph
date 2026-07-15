from __future__ import annotations

from fastapi import FastAPI

from routes import router as api_router

app = FastAPI(title="LangGraph Agent BE", version="0.1.0")
app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
