"""
AI 产品教练 —— Streamlit 单页应用。
UI 在这里，脑子在 utils/pm_coach.py 里。
"""

import streamlit as st

from utils.pm_coach import analyze_resume_and_jd

# 页面基础配置 —— 先占个坑，再填内容
st.set_page_config(
    page_title="AI 产品教练",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 AI 产品教练：你的私人求职顾问")
st.caption("粘贴 JD 和简历，让资深 AI 产品专家帮你诊断、改简历、押面试题。")

# ---------- 侧边栏：输入区 ----------
with st.sidebar:
    st.header("📋 输入材料")
    jd_text = st.text_area(
        "【岗位JD】",
        height=220,
        placeholder="把目标岗位的 Job Description 粘贴到这里…",
    )
    resume_text = st.text_area(
        "【个人简历】",
        height=280,
        placeholder="把简历全文粘贴到这里…",
    )
    start_btn = st.button("开始分析", type="primary", use_container_width=True)

    st.divider()
    st.markdown(
        "**环境变量提示**\n\n"
        "- `OPENAI_API_KEY`（必填）\n"
        "- `OPENAI_BASE_URL`（可选，兼容第三方网关）\n"
        "- `OPENAI_MODEL`（可选，默认 `gpt-4o-mini`）"
    )

# ---------- 主界面：三个 Tab ----------
tab_match, tab_resume, tab_interview = st.tabs(
    ["匹配度诊断", "简历精修指导", "面试实战预测"]
)


def _render_status_banner(result: dict) -> None:
    """特殊状态优先展示：退出机制 or 追问机制，别让用户对着空白 Tab 发呆。"""
    status = result.get("status")
    message = result.get("message", "")

    if status == "exit":
        st.warning(message or "未提供相关信息，我无法继续。")
    elif status == "follow_up":
        st.info(message)
    elif status == "error":
        st.error(message)
    elif message:
        st.info(message)


def _level_badge(level: str) -> str:
    """给匹配度评级配个 emoji，气氛组到位。"""
    mapping = {"高": "🟢 高", "中": "🟡 中", "低": "🔴 低"}
    return mapping.get(level, f"⚪ {level}")


def _render_match_tab(result: dict) -> None:
    data = result.get("match_diagnosis") or {}
    if not data:
        st.markdown("_暂无匹配度诊断结果，请先在侧边栏点击「开始分析」。_")
        return

    st.subheader("综合匹配度")
    st.markdown(f"### {_level_badge(data.get('level', '未知'))}")

    summary = data.get("summary", "")
    if summary:
        with st.expander("查看完整诊断详情", expanded=False):
            st.markdown(summary)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### ✅ 核心优势")
        strengths = data.get("strengths") or "_暂未识别到明确优势条目_"
        st.markdown(strengths)
    with col_b:
        st.markdown("#### ⚠️ 能力缺口")
        gaps = data.get("gaps") or "_暂未识别到明显缺口_"
        st.markdown(gaps)


def _render_resume_tab(result: dict) -> None:
    items = result.get("resume_guidance") or []
    if not items:
        raw = result.get("raw_response", "")
        if raw and result.get("status") == "success":
            st.markdown("_结构化解析未命中，以下为模型原文：_")
            st.markdown(raw)
        else:
            st.markdown("_暂无简历精修建议，请先在侧边栏点击「开始分析」。_")
        return

    for idx, item in enumerate(items, start=1):
        st.markdown(f"#### 建议 {idx}")
        st.markdown(item.get("suggestion", ""))
        st.markdown(f"**原文依据：** {item.get('basis', '')}")
        if idx < len(items):
            st.divider()


def _render_interview_tab(result: dict) -> None:
    items = result.get("interview_prediction") or []
    if not items:
        st.markdown("_暂无面试预测题目，请先在侧边栏点击「开始分析」。_")
        return

    st.markdown("以下题目均基于简历中**明确写出的经历**发散，点击展开查看答题思路：")
    for idx, item in enumerate(items, start=1):
        question = item.get("question", f"面试题 {idx}")
        answer = item.get("answer", "")
        with st.expander(f"Q{idx}：{question[:80]}{'…' if len(question) > 80 else ''}"):
            st.markdown(f"**问题：** {question}")
            st.markdown("**答题思路框架：**")
            st.markdown(answer)


# ---------- 触发分析 ----------
if start_btn:
    with st.spinner("AI 产品教练正在认真阅读你的 JD 和简历，请稍候…"):
        result = analyze_resume_and_jd(jd_text, resume_text)
    st.session_state["coach_result"] = result

result = st.session_state.get("coach_result")

if result:
    _render_status_banner(result)

    # 只有 success 才在 Tab 里展示结构化内容；追问/退出时 Tab 保持友好提示
    if result.get("status") == "success":
        with tab_match:
            _render_match_tab(result)
        with tab_resume:
            _render_resume_tab(result)
        with tab_interview:
            _render_interview_tab(result)
    else:
        with tab_match:
            st.markdown("_等待补充信息或重新提交完整材料后，匹配度诊断将在此展示。_")
        with tab_resume:
            st.markdown("_等待有效分析结果后，简历精修指导将在此展示。_")
        with tab_interview:
            st.markdown("_等待有效分析结果后，面试实战预测将在此展示。_")
else:
    with tab_match:
        st.markdown("👈 在左侧粘贴 **岗位JD** 和 **个人简历**，点击 **开始分析**。")
    with tab_resume:
        st.markdown("分析完成后，这里会给出基于 STAR 法则的简历修改建议。")
    with tab_interview:
        st.markdown("分析完成后，这里会用折叠面板展示高频面试题与答题思路。")
