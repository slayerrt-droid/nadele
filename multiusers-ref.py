from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "image.png"
load_dotenv(dotenv_path=ENV_PATH)

CHATBOT_NAME = "재정경제부 RAG 챗봇"
MODEL_NAME = "gpt-4o-mini"
PBKDF2_ITERATIONS = 120_000


def _init_state() -> None:
    defaults = {
        "chat_history": [],
        "current_session_id": None,
        "loaded_session_id": None,
        "selected_session_id": None,
        "vector_file_names": [],
        "user_id": None,
        "login_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _get_secret_or_env(key: str) -> str:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, "").strip()


def _required_env() -> dict[str, str]:
    return {
        "OPENAI_API_KEY": _get_secret_or_env("OPENAI_API_KEY"),
        "SUPABASE_URL": _get_secret_or_env("SUPABASE_URL"),
        "SUPABASE_ANON_KEY": _get_secret_or_env("SUPABASE_ANON_KEY"),
    }


def _build_clients() -> tuple[Client | None, OpenAIEmbeddings | None]:
    env = _required_env()
    supabase = None
    embeddings = None

    if env["SUPABASE_URL"] and env["SUPABASE_ANON_KEY"]:
        supabase = create_client(env["SUPABASE_URL"], env["SUPABASE_ANON_KEY"])
    if env["OPENAI_API_KEY"]:
        embeddings = OpenAIEmbeddings(api_key=env["OPENAI_API_KEY"])
    return supabase, embeddings


def _is_supabase_available(supabase: Client | None) -> bool:
    if supabase is None:
        return False
    try:
        supabase.table("user").select("id").limit(1).execute()
        return True
    except Exception:
        return False


def _hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"{salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, digest_hex = stored_hash.split("$", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except Exception:
        return False
    check = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return check == expected


def _signup_user(supabase: Client, login_id: str, password: str) -> tuple[bool, str]:
    existing = supabase.table("user").select("id").eq("login_id", login_id).limit(1).execute()
    if existing.data:
        return False, "이미 사용중인 아이디입니다."

    row = {
        "login_id": login_id,
        "password_hash": _hash_password(password),
    }
    inserted = supabase.table("user").insert(row).execute()
    if not inserted.data:
        return False, "회원가입에 실패했습니다."
    return True, "회원가입이 완료되었습니다."


def _login_user(supabase: Client, login_id: str, password: str) -> tuple[bool, str]:
    result = supabase.table("user").select("id,login_id,password_hash").eq("login_id", login_id).limit(1).execute()
    if not result.data:
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

    user = result.data[0]
    if not _verify_password(password, user["password_hash"]):
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

    st.session_state.user_id = user["id"]
    st.session_state.login_id = user["login_id"]
    return True, "로그인되었습니다."


def _logout() -> None:
    st.session_state.user_id = None
    st.session_state.login_id = None
    st.session_state.chat_history = []
    st.session_state.current_session_id = None
    st.session_state.loaded_session_id = None
    st.session_state.selected_session_id = None
    st.session_state.vector_file_names = []


def _list_sessions(supabase: Client | None, user_id: str | None) -> list[dict[str, Any]]:
    if supabase is None or not user_id:
        return []
    try:
        result = (
            supabase.table("chat_sessions")
            .select("id,title,updated_at")
            .eq("user_id", user_id)
            .order("updated_at", desc=True)
            .execute()
        )
        return result.data or []
    except Exception:
        return []


def _create_session(supabase: Client, user_id: str, title: str) -> str:
    result = (
        supabase.table("chat_sessions")
        .insert({"user_id": user_id, "title": title, "model_name": MODEL_NAME})
        .execute()
    )
    return str(result.data[0]["id"])


def _generate_session_title(chat_history: list[dict[str, str]], openai_key: str) -> str:
    if not chat_history:
        return f"새 세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    first_user = next((m["content"] for m in chat_history if m["role"] == "user"), "")
    first_ai = next((m["content"] for m in chat_history if m["role"] == "assistant"), "")
    if not openai_key:
        base = (first_user or "새 대화")[:24]
        return f"{base}..."

    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.2, api_key=openai_key)
    prompt = (
        "아래 첫 질문/답변을 바탕으로 세션 제목을 한국어로 25자 이내로 만들어주세요. "
        "제목만 출력하세요.\n\n"
        f"[질문]\n{first_user}\n\n[답변]\n{first_ai}"
    )
    try:
        out = llm.invoke(prompt)
        title = str(getattr(out, "content", "") or "").strip()
        return title[:40] if title else f"새 세션 {datetime.now().strftime('%m-%d %H:%M')}"
    except Exception:
        return f"새 세션 {datetime.now().strftime('%m-%d %H:%M')}"


def _replace_messages(supabase: Client, user_id: str, session_id: str, chat_history: list[dict[str, str]]) -> None:
    supabase.table("chat_messages").delete().eq("user_id", user_id).eq("session_id", session_id).execute()
    rows = []
    for idx, msg in enumerate(chat_history):
        rows.append(
            {
                "user_id": user_id,
                "session_id": session_id,
                "role": msg["role"],
                "content": msg["content"],
                "turn_index": idx,
            }
        )
    if rows:
        supabase.table("chat_messages").insert(rows).execute()
    supabase.table("chat_sessions").update({"updated_at": "now()"}).eq("user_id", user_id).eq("id", session_id).execute()


def _clone_documents(source: str, target: str, user_id: str, supabase: Client) -> None:
    docs = (
        supabase.table("session_documents")
        .select("file_name,chunk_index,content,content_hash,embedding,metadata")
        .eq("user_id", user_id)
        .eq("session_id", source)
        .execute()
        .data
        or []
    )
    if not docs:
        return
    rows = []
    for d in docs:
        row = dict(d)
        row["user_id"] = user_id
        row["session_id"] = target
        rows.append(row)
    supabase.table("session_documents").insert(rows).execute()


def _save_as_new_session(supabase: Client, user_id: str, openai_key: str) -> str:
    title = _generate_session_title(st.session_state.chat_history, openai_key)
    new_session_id = _create_session(supabase, user_id, title)
    _replace_messages(supabase, user_id, new_session_id, st.session_state.chat_history)

    if st.session_state.current_session_id:
        _clone_documents(st.session_state.current_session_id, new_session_id, user_id, supabase)

    st.session_state.current_session_id = new_session_id
    return new_session_id


def _load_session(session_id: str, user_id: str, supabase: Client) -> None:
    message_rows = (
        supabase.table("chat_messages")
        .select("role,content,turn_index")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("turn_index")
        .execute()
        .data
        or []
    )
    st.session_state.chat_history = [{"role": row["role"], "content": row["content"]} for row in message_rows]

    file_rows = (
        supabase.table("session_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
        .data
        or []
    )
    st.session_state.vector_file_names = sorted({r["file_name"] for r in file_rows})
    st.session_state.current_session_id = session_id
    st.session_state.loaded_session_id = session_id


def _ensure_working_session(supabase: Client, user_id: str) -> str:
    if st.session_state.current_session_id:
        return st.session_state.current_session_id
    new_id = _create_session(supabase, user_id, f"새 세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    st.session_state.current_session_id = new_id
    return new_id


def _split_pdf(uploaded_file: Any) -> list[dict[str, Any]]:
    suffix = Path(uploaded_file.name).suffix.lower() or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        temp.write(uploaded_file.getvalue())
        temp_path = temp.name
    try:
        docs = PyPDFLoader(temp_path).load()
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = splitter.split_documents(docs)

    out: list[dict[str, Any]] = []
    for idx, chunk in enumerate(splits):
        content = chunk.page_content.strip()
        if not content:
            continue
        out.append(
            {
                "file_name": uploaded_file.name,
                "chunk_index": idx,
                "content": content,
                "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "metadata": {"source": uploaded_file.name, **chunk.metadata},
            }
        )
    return out


def _insert_document_rows(
    supabase: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    chunks: list[dict[str, Any]],
) -> None:
    if not chunks:
        return
    batch_size = 10
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectors = embeddings.embed_documents([c["content"] for c in batch])
        rows = []
        for c, v in zip(batch, vectors):
            rows.append(
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "file_name": c["file_name"],
                    "chunk_index": c["chunk_index"],
                    "content": c["content"],
                    "content_hash": c["content_hash"],
                    "embedding": v,
                    "metadata": c["metadata"],
                }
            )
        supabase.table("session_documents").upsert(
            rows, on_conflict="user_id,session_id,file_name,chunk_index,content_hash"
        ).execute()


def _retrieve_context(
    supabase: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    question: str,
) -> str:
    query_embedding = embeddings.embed_query(question)
    try:
        rpc = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": 6,
                "filter_user_id": user_id,
                "filter_session_id": session_id,
            },
        ).execute()
        rows = rpc.data or []
    except Exception:
        rows = (
            supabase.table("session_documents")
            .select("content,file_name")
            .eq("user_id", user_id)
            .eq("session_id", session_id)
            .limit(6)
            .execute()
            .data
            or []
        )
    return "\n\n".join(f"[{r.get('file_name', '문서')}]\n{r['content']}" for r in rows)


def _stream_answer(question: str, context: str, chat_history: list[dict[str, str]], openai_key: str) -> str:
    llm = ChatOpenAI(model=MODEL_NAME, temperature=0.4, api_key=openai_key)
    memory = "\n".join(
        f"{'사용자' if m['role']=='user' else '어시스턴트'}: {m['content']}" for m in chat_history[-10:]
    )
    system = (
        "당신은 재정경제부 RAG 챗봇입니다. 한국어 존댓말로 답하세요.\n"
        "문서에 없는 내용은 모른다고 말하세요.\n"
        "답변 마지막에 반드시 '### 다음에 물어볼 질문 3개' 제목 아래 번호 1~3으로 후속 질문 3개를 제시하세요.\n"
        f"[대화 맥락]\n{memory or '(없음)'}\n\n[검색 문서]\n{context or '(문서 없음)'}"
    )
    placeholder = st.empty()
    acc = ""
    for chunk in llm.stream(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
    ):
        piece = getattr(chunk, "content", "") or ""
        if piece:
            acc += piece
            placeholder.markdown(acc + "▌")
    placeholder.markdown(acc)
    return acc


def main() -> None:
    st.set_page_config(page_title=CHATBOT_NAME, page_icon="📚", layout="wide")
    _init_state()
    env = _required_env()
    supabase, embeddings = _build_clients()
    supabase_ok = _is_supabase_available(supabase)
    if not supabase_ok:
        supabase = None

    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child { background-color: #ff69b4; color: #ffffff; }
</style>
""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            f"""
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">{CHATBOT_NAME}</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()

    sessions = _list_sessions(supabase, st.session_state.user_id)
    options = ["(선택 없음)"] + [f"{s['title']} | {s['id']}" for s in sessions]

    with st.sidebar:
        st.radio("LLM 모델 선택", (MODEL_NAME,), index=0)

        if not all(env.values()):
            missing = [k for k, v in env.items() if not v]
            st.warning("누락된 키: " + ", ".join(missing))
        if env["SUPABASE_URL"] and env["SUPABASE_ANON_KEY"] and not supabase_ok:
            st.error("Supabase 연결에 실패했습니다. URL/KEY를 확인해주세요.")

        st.markdown("### 사용자 인증")
        login_input = st.text_input("아이디", key="auth_login_input")
        password_input = st.text_input("비밀번호", type="password", key="auth_password_input")

        col_auth_1, col_auth_2 = st.columns(2)
        with col_auth_1:
            if st.button("회원가입", use_container_width=True):
                if supabase is None:
                    st.error("Supabase 연결이 필요합니다.")
                elif not login_input.strip() or not password_input:
                    st.warning("아이디/비밀번호를 입력하세요.")
                else:
                    ok, msg = _signup_user(supabase, login_input.strip(), password_input)
                    st.success(msg) if ok else st.error(msg)
        with col_auth_2:
            if st.button("로그인", use_container_width=True):
                if supabase is None:
                    st.error("Supabase 연결이 필요합니다.")
                elif not login_input.strip() or not password_input:
                    st.warning("아이디/비밀번호를 입력하세요.")
                else:
                    ok, msg = _login_user(supabase, login_input.strip(), password_input)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

        if st.session_state.user_id:
            st.caption(f"로그인 사용자: {st.session_state.login_id}")
            if st.button("로그아웃", use_container_width=True):
                _logout()
                st.rerun()

        st.divider()
        selected_label = st.selectbox("세션 선택", options=options, index=0)
        selected_id = selected_label.split(" | ")[-1] if " | " in selected_label else None
        if selected_id and selected_id != st.session_state.selected_session_id and st.session_state.user_id:
            st.session_state.selected_session_id = selected_id
            if supabase is not None:
                _load_session(selected_id, st.session_state.user_id, supabase)
                st.rerun()

        upload_files = st.file_uploader("PDF 업로드", type=["pdf"], accept_multiple_files=True)
        if st.button("파일 처리하기"):
            if not st.session_state.user_id:
                st.warning("먼저 로그인하세요.")
            elif supabase is None or embeddings is None:
                st.error("Supabase/OpenAI 키를 확인해주세요.")
            elif not upload_files:
                st.warning("업로드된 파일이 없습니다.")
            else:
                working_session = _ensure_working_session(supabase, st.session_state.user_id)
                all_chunks: list[dict[str, Any]] = []
                for uf in upload_files:
                    all_chunks.extend(_split_pdf(uf))
                _insert_document_rows(
                    supabase,
                    embeddings,
                    st.session_state.user_id,
                    working_session,
                    all_chunks,
                )
                st.session_state.vector_file_names = sorted({c["file_name"] for c in all_chunks})
                st.success("파일 임베딩 저장 완료 (자동 저장됨).")

        if st.button("세션저장"):
            if not st.session_state.user_id:
                st.warning("먼저 로그인하세요.")
            elif supabase is None:
                st.error("Supabase 연결이 필요합니다.")
            else:
                new_id = _save_as_new_session(supabase, st.session_state.user_id, env["OPENAI_API_KEY"])
                st.success(f"세션이 저장되었습니다: {new_id}")

        if st.button("세션로드"):
            if not st.session_state.user_id:
                st.warning("먼저 로그인하세요.")
            elif supabase is None or not selected_id:
                st.warning("로드할 세션을 먼저 선택하세요.")
            else:
                _load_session(selected_id, st.session_state.user_id, supabase)
                st.success("세션을 로드했습니다.")
                st.rerun()

        if st.button("세션삭제"):
            target = st.session_state.current_session_id or selected_id
            if not st.session_state.user_id:
                st.warning("먼저 로그인하세요.")
            elif supabase is None or not target:
                st.warning("삭제할 세션이 없습니다.")
            else:
                supabase.table("chat_sessions").delete().eq("user_id", st.session_state.user_id).eq("id", target).execute()
                st.session_state.chat_history = []
                st.session_state.current_session_id = None
                st.session_state.loaded_session_id = None
                st.session_state.selected_session_id = None
                st.session_state.vector_file_names = []
                st.success("세션을 삭제했습니다.")
                st.rerun()

        if st.button("화면초기화"):
            st.session_state.chat_history = []
            st.session_state.loaded_session_id = None
            st.session_state.vector_file_names = []
            st.rerun()

        if st.button("vectordb"):
            if st.session_state.vector_file_names:
                st.info("저장된 파일:\n- " + "\n- ".join(st.session_state.vector_file_names))
            else:
                st.info("현재 세션에 저장된 벡터 파일이 없습니다.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input("질문을 입력하세요.")
    if not user_question:
        return
    if not st.session_state.user_id:
        st.warning("먼저 로그인하세요.")
        return
    if not env["OPENAI_API_KEY"]:
        st.error("OPENAI_API_KEY가 없어 답변을 생성할 수 없습니다.")
        return
    if supabase is None or embeddings is None:
        st.error("SUPABASE_URL, SUPABASE_ANON_KEY, OPENAI_API_KEY를 확인해주세요.")
        return

    with st.chat_message("user"):
        st.markdown(user_question)
    st.session_state.chat_history.append({"role": "user", "content": user_question})

    current_session = _ensure_working_session(supabase, st.session_state.user_id)
    context = _retrieve_context(
        supabase,
        embeddings,
        st.session_state.user_id,
        current_session,
        user_question,
    )

    with st.chat_message("assistant"):
        answer = _stream_answer(
            user_question,
            context,
            st.session_state.chat_history,
            env["OPENAI_API_KEY"],
        )
    st.session_state.chat_history.append({"role": "assistant", "content": answer})

    _replace_messages(
        supabase,
        st.session_state.user_id,
        current_session,
        st.session_state.chat_history,
    )


if __name__ == "__main__":
    main()
