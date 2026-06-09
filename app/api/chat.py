import time
from fastapi.responses import StreamingResponse
from fastapi import APIRouter, HTTPException, Request, Depends
from app.models.schemas import QuestionRequest, QuestionResponse, SourceInfo
from app.services.chat_service import ChatService
from app.utils.logger import logger

router = APIRouter(prefix="/api/chat", tags=["聊天"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def get_rag_engine(request: Request):
    return request.app.state.rag_engine


@router.post("/ask", response_model=QuestionResponse)
async def ask_question(
    request: QuestionRequest,
    chat_service: ChatService = Depends(get_chat_service),
):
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
                    source="",
                    score=s["score"],
                    headings=s.get("headings", [])    # 新增：条文溯源层级
                )
                for s in result["sources"]
            ],
            processing_time=processing_time
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/status")
async def get_status(rag_engine=Depends(get_rag_engine)):
    return {"count": rag_engine.vector_store.count()}

@router.post("/ask-stream")
async def ask_stream(
    request: QuestionRequest,
    chat_service: ChatService = Depends(get_chat_service),
):
    async def async_generator():
        try:
            async for chunk in chat_service.ask_stream(request.question, request.top_k):
                yield chunk
        except Exception as e:
            logger.error(f"流式问答异常: {e}")
            yield f"\n[服务异常: 请稍后重试]"
    return StreamingResponse(
        async_generator(),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache"}
    )