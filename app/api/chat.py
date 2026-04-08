import time
from fastapi import APIRouter, HTTPException
from app.models.schemas import QuestionRequest, QuestionResponse, SourceInfo
from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/chat", tags=["聊天"])
chat_service = ChatService()


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """提问接口"""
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


@router.get("/status")
async def get_status():
    from app.core.rag_engine import RAGEngine
    rag = RAGEngine()
    return {"count": rag.vector_store.count()}

# @router.get("/health")
# async def health():
#     """聊天服务健康检查"""
#     return {
#         "status": "ok",
#         "documents_count": chat_service.get_documents_count()
#     }