"""
FastAPI 后端服务

特性：
  - CORS 中间件支持
  - SSE 流式输出（实时显示推理过程）
  - 静态文件服务（挂载前端 HTML）
  - 完整的 API 端点
  - JWT 认证机制
  - 会话持久化（SQLite checkpointer）

端点：
  - GET /health - 健康检查
  - POST /auth/login - 用户登录
  - GET /auth/me - 获取当前用户信息
  - POST /chat - 非流式对话
  - POST /chat/stream - SSE 流式对话
  - GET /tools - 列出可用工具
  - GET /sessions - 列出会话列表
  - GET /sessions/{thread_id} - 获取会话历史
  - DELETE /sessions/{thread_id} - 删除会话
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from jose import JWTError, jwt
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from passlib.context import CryptContext

# 速率限制中间件
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from config.settings import settings
from config.langsmith import get_langsmith_config
from core.graph import get_agent_app, get_agent_app_async
from tools import get_all_tools
from utils.logger import get_logger

logger = get_logger(__name__)

# 密码加密上下文
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# OAuth2 密码流
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# ── 路径常量（基于项目根目录，无论从哪里启动都能正确找到） ──────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent
_STATIC_DIR = _PROJECT_ROOT / "static"

# 创建 FastAPI 应用
app = FastAPI(
    title="Agent Framework API",
    description="智能 Agent 框架后端 API",
    version="1.0.0",
    debug=settings.debug,
    docs_url="/docs" if settings.environment == "development" else None,
    redoc_url="/redoc" if settings.environment == "development" else None,
)

# 配置 CORS
if settings.environment == "production":
    # 生产环境：使用具体的域名
    allow_origins = ["https://your-domain.com"]  # 替换为实际的生产域名
else:
    # 开发环境：允许所有来源
    allow_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 配置速率限制
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# 请求日志中间件
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = datetime.now()
    
    # 记录请求信息（过滤敏感头）
    safe_headers = {
        k: ("***" if k.lower() in ("authorization", "cookie") else v)
        for k, v in request.headers.items()
    }
    logger.info(
        f"Request: {request.method} {request.url.path} "
        f"Headers: {safe_headers}"
    )
    
    try:
        response = await call_next(request)
        process_time = (datetime.now() - start_time).total_seconds()
        
        # 记录响应信息
        logger.info(
            f"Response: {request.method} {request.url.path} "
            f"Status: {response.status_code} "
            f"Time: {process_time:.4f}s"
        )
        
        return response
    except Exception as e:
        process_time = (datetime.now() - start_time).total_seconds()
        
        # 记录错误信息
        logger.error(
            f"Error: {request.method} {request.url.path} "
            f"Error: {str(e)} "
            f"Time: {process_time:.4f}s"
        )
        raise

# ── 启动安全检查 ──────────────────────────────────────────────────────────────
if not settings.auth_jwt_secret_key:
    logger.warning(
        "AUTH_JWT_SECRET_KEY 未配置！请在 .env 中设置一个至少32位的随机字符串。"
        "可用命令生成：python -c \"import secrets; print(secrets.token_hex(32))\""
    )
if not settings.super_admin_password and not settings.super_admin_password_hash:
    logger.warning(
        "SUPER_ADMIN_PASSWORD 未配置！请在 .env 中设置管理员密码。"
        "首次启动后将自动生成 bcrypt 哈希并打印到日志中，请将其写入 SUPER_ADMIN_PASSWORD_HASH。"
    )

# 挂载静态文件（使用绝对路径，不依赖工作目录）
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# ── 认证相关 ──────────────────────────────────────────────────────────────────

class Token(BaseModel):
    """令牌模型"""
    access_token: str
    token_type: str


class User(BaseModel):
    """用户模型"""
    username: str
    disabled: bool = False


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    验证密码
    """
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """
    获取密码哈希值
    """
    # bcrypt 限制密码长度为 72 字节，超过会抛出异常
    if len(password) > 72:
        logger.warning("密码长度超过 72 字节，将自动截断")
        password = password[:72]
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    创建访问令牌
    """
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.auth_jwt_access_token_expire_minutes)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.auth_jwt_secret_key, algorithm=settings.auth_jwt_algorithm)
    return encoded_jwt

def decode_access_token(token: str) -> Optional[dict]:
    """
    解码访问令牌
    """
    try:
        payload = jwt.decode(token, settings.auth_jwt_secret_key, algorithms=[settings.auth_jwt_algorithm])
        return payload
    except JWTError:
        return None


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]):
    """
    获取当前用户
    """
    credentials_exception = HTTPException(
        status_code=401,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    
    payload = decode_access_token(token)
    if payload is None:
        raise credentials_exception
    
    username: str = payload.get("sub")
    if username is None:
        raise credentials_exception
    
    # 这里可以从数据库中获取用户信息
    # 暂时使用配置中的管理员账号
    if username != settings.super_admin_phone:
        raise credentials_exception
    
    return User(username=username)


async def get_current_active_user(current_user: Annotated[User, Depends(get_current_user)]):
    """
    获取当前活跃用户
    """
    if current_user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user


# ── 认证路由 ──────────────────────────────────────────────────────────────────

@app.post("/auth/login", response_model=Token)
@limiter.limit("20/minute")  # 每分钟20次登录请求，防止暴力破解
async def login(request: Request, form_data: Annotated[OAuth2PasswordRequestForm, Depends()]):
    """
    用户登录
    """
    # 验证用户
    if form_data.username != settings.super_admin_phone:
        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # 验证密码（使用 bcrypt 哈希比较）
    password_hash = settings.super_admin_password_hash
    if not password_hash:
        # 兼容：如果未配置哈希值，使用明文密码验证并自动生成哈希
        if not settings.super_admin_password:
            raise HTTPException(
                status_code=401,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if form_data.password != settings.super_admin_password:
            raise HTTPException(
                status_code=401,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
        # 自动生成哈希并提示用户保存
        password_hash = get_password_hash(settings.super_admin_password)
        logger.warning(
            "检测到使用明文密码！请将以下哈希值写入 .env 的 SUPER_ADMIN_PASSWORD_HASH 字段，"
            "然后删除 SUPER_ADMIN_PASSWORD 明文密码：\n  SUPER_ADMIN_PASSWORD_HASH=%s",
            password_hash,
        )
    else:
        if not verify_password(form_data.password, password_hash):
            raise HTTPException(
                status_code=401,
                detail="Incorrect username or password",
                headers={"WWW-Authenticate": "Bearer"},
            )
    
    # 创建访问令牌
    access_token_expires = timedelta(minutes=settings.auth_jwt_access_token_expire_minutes)
    access_token = create_access_token(
        data={"sub": form_data.username}, expires_delta=access_token_expires
    )
    
    logger.info(f"User {form_data.username} logged in")
    
    return {"access_token": access_token, "token_type": "bearer"}


@app.get("/auth/me", response_model=User)
async def read_users_me(current_user: Annotated[User, Depends(get_current_active_user)]):
    """
    获取当前用户信息
    """
    return current_user

# ── 其他路由 ──────────────────────────────────────────────────────────────────

# 健康检查
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Agent Framework API is running"}

# 列出可用工具
@app.get("/tools")
def list_tools():
    tools = get_all_tools()
    return {
        "tools": [
            {
                "name": tool.name,
                "description": tool.description
            }
            for tool in tools
        ]
    }

# 非流式对话
@app.post("/chat")
@limiter.limit("10/minute")  # 每分钟10次请求
async def chat(request: Request, current_user: Annotated[User, Depends(get_current_active_user)]):
    try:
        data = await request.json()
        user_input = data.get("message")
        thread_id = data.get("thread_id", f"api-{uuid.uuid4().hex[:8]}")

        if not user_input:
            raise HTTPException(status_code=400, detail="Missing message parameter")

        # 使用异步版本（支持 SQLite 持久化）
        agent_app = await get_agent_app_async()
        inputs = {"messages": [HumanMessage(content=user_input)]}
        config = {"configurable": {"thread_id": thread_id}}
        # 注入 LangSmith 追踪配置（run_name / tags / metadata）
        config.update(get_langsmith_config(
            run_name="api-chat",
            tags=["api", "chat"],
            metadata={"user_id": current_user.username, "source": "api"},
        ))

        # 使用 ainvoke 避免阻塞事件循环
        result = await agent_app.ainvoke(inputs, config=config)
        messages = result.get("messages", [])
        final_message = messages[-1] if messages else {}

        # 提取结构化输出（如果有的话）
        structured_output = result.get("structured_output")

        response_data = {
            "thread_id": thread_id,
            "response": getattr(final_message, "content", ""),
            "messages": [
                {
                    "role": "user" if isinstance(msg, HumanMessage) else "assistant",
                    "content": getattr(msg, "content", "")
                }
                for msg in messages
            ],
        }

        # 附加结构化输出（解析成功时）
        if structured_output:
            response_data["structured_output"] = structured_output

        return JSONResponse(response_data)
    except Exception as e:
        logger.error(f"Chat API error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# SSE 流式对话
@app.post("/chat/stream")
@limiter.limit("5/minute")  # 每分钟5次请求，流式请求更消耗资源
async def chat_stream(request: Request, current_user: Annotated[User, Depends(get_current_active_user)]) -> StreamingResponse:
    try:
        data = await request.json()
        user_input = data.get("message")
        thread_id = data.get("thread_id", f"api-stream-{uuid.uuid4().hex[:8]}")

        if not user_input:
            raise HTTPException(status_code=400, detail="Missing message parameter")

        async def event_generator() -> AsyncGenerator[str, None]:
            # 使用异步版本（支持 SQLite 持久化）
            agent_app = await get_agent_app_async()
            inputs = {"messages": [HumanMessage(content=user_input)]}
            config = {"configurable": {"thread_id": thread_id}}
            # 注入 LangSmith 追踪配置（流式请求）
            config.update(get_langsmith_config(
                run_name="api-chat-stream",
                tags=["api", "chat", "stream"],
                metadata={"user_id": current_user.username, "source": "api-stream"},
            ))

            # 发送初始事件
            yield f"data: {json.dumps({'type': 'start', 'thread_id': thread_id, 'message': user_input})}\n\n"

            # 使用 astream 替代同步 stream，避免阻塞事件循环
            async for chunk in agent_app.astream(inputs, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    # 处理 agent 节点输出
                    if node_name == "agent" and "messages" in node_output:
                        last_msg = node_output["messages"][-1]
                        content = getattr(last_msg, "content", "")
                        if content:
                            yield f"data: {json.dumps({'type': 'agent', 'content': content})}\n\n"
                            await asyncio.sleep(0.1)  # 控制输出速度

                    # 处理 tools 节点输出
                    elif node_name == "tools" and "messages" in node_output:
                        for msg in node_output["messages"]:
                            tool_name = getattr(msg, "name", "unknown_tool")
                            tool_input = getattr(msg, "tool_input", {})
                            tool_output = getattr(msg, "content", "")
                            yield f"data: {json.dumps({'type': 'tool', 'tool_name': tool_name, 'tool_input': tool_input, 'tool_output': tool_output})}\n\n"
                            await asyncio.sleep(0.1)  # 控制输出速度

                    # 处理结构化输出解析结果
                    elif node_name == "parse_structured":
                        structured = node_output.get("structured_output")
                        if structured:
                            yield f"data: {json.dumps({'type': 'structured', 'data': structured})}\n\n"
                            await asyncio.sleep(0.05)

            # 发送结束事件（携带最终的结构化输出）
            yield f"data: {json.dumps({'type': 'end', 'thread_id': thread_id})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive"
            }
        )
    except Exception as e:
        logger.error(f"Stream API error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# ── 会话管理 API ──────────────────────────────────────────────────────────────

def _format_message(msg) -> dict:
    """将 LangChain Message 格式化为可序列化的 dict。"""
    role = "user"
    if hasattr(msg, "type"):
        msg_type = msg.type
        if msg_type == "human":
            role = "user"
        elif msg_type == "ai":
            role = "assistant"
        elif msg_type == "tool":
            role = "tool"
    return {
        "role": role,
        "content": getattr(msg, "content", ""),
        "name": getattr(msg, "name", None),
    }


@app.get("/sessions")
async def list_sessions(current_user: Annotated[User, Depends(get_current_active_user)]):
    """
    列出所有会话（仅 SQLite 模式有效）。

    返回每个会话的 thread_id 和最新消息的时间戳。
    """
    if settings.checkpoint_backend != "sqlite":
        return JSONResponse({
            "backend": "memory",
            "sessions": [],
            "message": "当前使用内存存储，不支持会话列表查询。设置 CHECKPOINT_BACKEND=sqlite 启用持久化。",
        })

    try:
        import sqlite3
        from config.settings import settings as s

        db_path = s.checkpoint_db_path
        if not db_path.exists():
            return JSONResponse({"backend": "sqlite", "sessions": []})

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # 查询所有不重复的 thread_id，取每个 thread 最新的 checkpoint 时间
        cursor.execute("""
            SELECT thread_id, MAX(thread_ts) as last_active
            FROM checkpoints
            GROUP BY thread_id
            ORDER BY last_active DESC
        """)
        rows = cursor.fetchall()
        conn.close()

        sessions = [
            {"thread_id": row["thread_id"], "last_active": row["last_active"]}
            for row in rows
        ]
        return JSONResponse({"backend": "sqlite", "sessions": sessions, "total": len(sessions)})
    except Exception as e:
        logger.error(f"List sessions error: {e}")
        raise HTTPException(status_code=500, detail="Failed to list sessions")


@app.get("/sessions/{thread_id}")
async def get_session(thread_id: str, current_user: Annotated[User, Depends(get_current_active_user)]):
    """
    获取指定会话的完整聊天历史。

    通过 checkpointer 获取该 thread_id 的状态快照，
    返回 messages 列表。
    """
    try:
        agent_app = await get_agent_app_async()
        config = {"configurable": {"thread_id": thread_id}}

        # 获取最新状态
        snapshot = await agent_app.aget_state(config)
        if snapshot is None or not snapshot.values:
            raise HTTPException(status_code=404, detail="Session not found")

        messages = snapshot.values.get("messages", [])
        formatted = [_format_message(msg) for msg in messages]

        return JSONResponse({
            "thread_id": thread_id,
            "messages": formatted,
            "message_count": len(formatted),
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get session error: {e}")
        raise HTTPException(status_code=500, detail="Failed to get session")


@app.delete("/sessions/{thread_id}")
async def delete_session(thread_id: str, current_user: Annotated[User, Depends(get_current_active_user)]):
    """
    删除指定会话的历史记录。

    从 checkpoint 存储中移除该 thread_id 的所有数据。
    """
    if settings.checkpoint_backend != "sqlite":
        return JSONResponse({
            "deleted": False,
            "message": "当前使用内存存储，无需删除。设置 CHECKPOINT_BACKEND=sqlite 启用持久化。",
        })

    try:
        import sqlite3
        from config.settings import settings as s

        db_path = s.checkpoint_db_path
        if not db_path.exists():
            raise HTTPException(status_code=404, detail="Session not found")

        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # 检查会话是否存在
        cursor.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", (thread_id,))
        count = cursor.fetchone()[0]
        if count == 0:
            conn.close()
            raise HTTPException(status_code=404, detail="Session not found")

        # 删除会话数据（checkpoints + checkpoint_blobs + checkpoint_writes）
        cursor.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
        cursor.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,))
        cursor.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
        conn.commit()
        conn.close()

        logger.info("会话 %s 已删除（用户: %s）", thread_id, current_user.username)
        return JSONResponse({"deleted": True, "thread_id": thread_id})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete session error: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete session")


# 根路径返回前端页面
@app.get("/")
def root():
    return FileResponse(str(_STATIC_DIR / "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
    )
