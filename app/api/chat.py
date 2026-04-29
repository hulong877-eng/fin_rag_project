

import time
from fastapi.responses import StreamingResponse
from fastapi import APIRouter, HTTPException
from app.models.schemas import QuestionRequest, QuestionResponse, SourceInfo
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/chat", tags=["聊天"])
chat_service = ChatService()

#这是暴露给使用者的接口，用于问答

@router.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    start_time = time.time()
    
    try:
        result = await chat_service.ask(request.question, request.top_k)
        
        processing_time = time.time() - start_time
        
        return QuestionResponse(
            question=result["question"],
            answer=result["answer"],
            sources=[
                SourceInfo(
                    content=s["content"],
                    source=s["source"],
                    score=s["score"]
                )
                for s in result["sources"]
            ],
            processing_time=processing_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#返回当前向量库里面有多少条数据

@router.get("/status")
async def get_status():
    from app.core.rag_instance import rag_engine
    return {"count": rag_engine.vector_store.count()}

#
@router.post("/ask-stream")
async def ask_stream(request: QuestionRequest):
    async def async_generator():
        async for chunk in chat_service.ask_stream(request.question, request.top_k):
            yield chunk
    return StreamingResponse(async_generator(), media_type="text/plain", headers={"Cache-Control": "no-cache"})