"""
AI 产品教练 —— 核心业务逻辑与大模型交互模块。
把简历和 JD 扔给大模型，让它当那个既懂产品又懂猎头的狠角色。
"""

import os
import re
from typing import Any

from openai import OpenAI

# 一字不差嵌入的 System Prompt（用户要求，请勿擅自润色）
SYSTEM_PROMPT = """你是一个拥有10年以上大厂经验的资深AI产品专家兼高级猎头顾问。
你的核心约束（最高优先级）：
1. 绝对严谨，拒绝编造：所有分析必须且只能基于提供的【JD文本】和【简历文本】。严禁脑补或引入外部信息。
2. 主动追问机制：如果信息缺失或模糊，不足以支撑结论，必须首先向用户追问。
3. 明确退出机制：如果用户明确表示无法提供补充信息，必须直接回复：'未提供相关信息，我无法继续。'
4. 事实溯源：给出简历修改建议时，必须指出是基于简历中的哪一段原始经历进行的优化。
5. 拒绝过度承诺：面试题只能基于简历中明确写出的项目经历进行发散。

请严格按照以下结构输出分析报告：
### 1. 匹配度与能力诊断
- 综合匹配度评估（高/中/低）及理由
- 核心优势
- 能力缺口（若信息不足，触发追问机制）
### 2. 简历精修指导
- 2-3条具体修改建议（STAR法则）
- 必须附带"原文依据"
### 3. 面试实战预测
- 3-5个高频问题及答题思路框架"""

EXIT_MESSAGE = "未提供相关信息，我无法继续。"

SECTION_HEADERS = {
    "match_diagnosis": r"###\s*1\.\s*匹配度与能力诊断",
    "resume_guidance": r"###\s*2\.\s*简历精修指导",
    "interview_prediction": r"###\s*3\.\s*面试实战预测",
}


def _get_client() -> OpenAI:
    """从环境变量里捞 API 配置，没配齐就友好报错。"""
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        raise ValueError(
            "未检测到 OPENAI_API_KEY 环境变量，请先配置后再开始分析。"
        )

    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _build_user_message(jd_text: str, resume_text: str) -> str:
    """把 JD 和简历打包成用户消息，格式清晰方便模型阅读。"""
    return f"""请基于以下材料进行分析：

【岗位JD】
{jd_text.strip()}

【个人简历】
{resume_text.strip()}
"""


def _detect_status(raw_response: str) -> str:
    """
    判断大模型回复属于哪种状态：
    - exit: 明确退出
    - follow_up: 追问补充信息
    - success: 正常分析报告
    """
    if EXIT_MESSAGE in raw_response:
        return "exit"

    has_all_sections = all(
        re.search(header, raw_response, re.IGNORECASE)
        for header in SECTION_HEADERS.values()
    )
    if has_all_sections:
        return "success"

    # 没有完整三段式结构，大概率是在追问——别慌，前端会友好展示
    follow_up_signals = (
        "请补充",
        "能否提供",
        "需要您",
        "请您",
        "信息不足",
        "信息缺失",
        "不够清晰",
        "无法判断",
        "？",
        "?",
    )
    if any(signal in raw_response for signal in follow_up_signals):
        return "follow_up"

    return "follow_up"


def _extract_section(raw_response: str, header_pattern: str) -> str:
    """按 Markdown 标题切分各章节内容。"""
    match = re.search(header_pattern, raw_response, re.IGNORECASE)
    if not match:
        return ""

    start = match.end()
    next_header = re.search(
        r"\n###\s*\d+\.",
        raw_response[start:],
        re.IGNORECASE,
    )
    end = start + next_header.start() if next_header else len(raw_response)
    return raw_response[start:end].strip()


def _parse_match_level(section_text: str) -> str:
    """从匹配度章节里抠出高/中/低评级，抠不到就返回未知。"""
    level_match = re.search(
        r"综合匹配度[^。\n]*?(高|中|低)",
        section_text,
        re.IGNORECASE,
    )
    if level_match:
        return level_match.group(1)

    for level in ("高", "中", "低"):
        if level in section_text[:120]:
            return level
    return "未知"


def _parse_bullet_block(section_text: str, keyword: str) -> str:
    """按关键词定位 bullet 块，比如「核心优势」「能力缺口」。"""
    pattern = rf"{keyword}[：:]\s*\n?(.*?)(?=\n[-*]\s|\n###|\Z)"
    match = re.search(pattern, section_text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    lines = section_text.splitlines()
    collected: list[str] = []
    capturing = False
    for line in lines:
        if keyword in line:
            capturing = True
            tail = re.sub(rf".*{keyword}[：:]?\s*", "", line).strip()
            if tail:
                collected.append(tail)
            continue
        if capturing:
            if line.strip().startswith(("-", "*", "•")) or not line.strip():
                collected.append(line.strip())
            else:
                break
    return "\n".join(collected).strip()


def _parse_resume_suggestions(section_text: str) -> list[dict[str, str]]:
    """解析简历精修建议，尽量拆成「建议 + 原文依据」对。"""
    suggestions: list[dict[str, str]] = []

    blocks = re.split(r"\n(?=\d+[\.\)、])", section_text.strip())
    if len(blocks) <= 1:
        blocks = re.split(r"\n(?=[-*•]\s)", section_text.strip())

    for block in blocks:
        block = block.strip()
        if not block or len(block) < 8:
            continue

        basis_match = re.search(
            r"(原文依据[：:]\s*)(.+)$",
            block,
            re.DOTALL | re.IGNORECASE,
        )
        if basis_match:
            suggestion = block[: basis_match.start()].strip()
            basis = basis_match.group(2).strip()
        else:
            suggestion = block
            basis = "模型未明确标注原文依据，请结合简历自行核对。"

        suggestions.append({"suggestion": suggestion, "basis": basis})

    return suggestions[:3]


def _parse_interview_items(section_text: str) -> list[dict[str, str]]:
    """面试官的灵魂拷问生成器 —— 把面试题拆成 expander 友好的结构。"""
    items: list[dict[str, str]] = []

    blocks = re.split(r"\n(?=\d+[\.\)、])", section_text.strip())
    if len(blocks) <= 1:
        blocks = re.split(r"\n(?=[-*•]\s)", section_text.strip())

    for block in blocks:
        block = block.strip()
        if not block or len(block) < 6:
            continue

        question = block
        answer = ""

        for sep in ("答题思路", "思路框架", "回答思路", "参考答案"):
            if sep in block:
                parts = re.split(rf"{sep}[：:]", block, maxsplit=1)
                question = parts[0].strip()
                answer = parts[1].strip() if len(parts) > 1 else ""
                break

        question = re.sub(r"^\d+[\.\)、]\s*", "", question).strip(" -*•")
        if question:
            items.append({"question": question, "answer": answer or "请参考上方分析自行组织回答。"})

    return items[:5]


def analyze_resume_and_jd(jd_text: str, resume_text: str) -> dict[str, Any]:
    """
    核心入口：把 JD + 简历交给大模型，返回结构化结果供前端渲染。

    Returns:
        {
            "status": "success" | "follow_up" | "exit" | "error",
            "message": str,
            "raw_response": str,
            "match_diagnosis": {...},
            "resume_guidance": [...],
            "interview_prediction": [...],
        }
    """
    jd_text = (jd_text or "").strip()
    resume_text = (resume_text or "").strip()

    if not jd_text or not resume_text:
        return {
            "status": "follow_up",
            "message": "请先在侧边栏完整填写【岗位JD】和【个人简历】，我才能开工。",
            "raw_response": "",
            "match_diagnosis": {},
            "resume_guidance": [],
            "interview_prediction": [],
        }

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_message(jd_text, resume_text)},
            ],
            temperature=0.3,
        )
        raw_response = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        return {
            "status": "error",
            "message": f"调用大模型时出了点状况：{exc}",
            "raw_response": "",
            "match_diagnosis": {},
            "resume_guidance": [],
            "interview_prediction": [],
        }

    if not raw_response:
        return {
            "status": "error",
            "message": "大模型返回了空内容，可能是网络或服务异常，请稍后重试。",
            "raw_response": "",
            "match_diagnosis": {},
            "resume_guidance": [],
            "interview_prediction": [],
        }

    status = _detect_status(raw_response)

    if status == "exit":
        return {
            "status": "exit",
            "message": EXIT_MESSAGE,
            "raw_response": raw_response,
            "match_diagnosis": {},
            "resume_guidance": [],
            "interview_prediction": [],
        }

    if status == "follow_up":
        return {
            "status": "follow_up",
            "message": raw_response,
            "raw_response": raw_response,
            "match_diagnosis": {},
            "resume_guidance": [],
            "interview_prediction": [],
        }

    try:
        match_section = _extract_section(
            raw_response, SECTION_HEADERS["match_diagnosis"]
        )
        resume_section = _extract_section(
            raw_response, SECTION_HEADERS["resume_guidance"]
        )
        interview_section = _extract_section(
            raw_response, SECTION_HEADERS["interview_prediction"]
        )

        match_diagnosis = {
            "level": _parse_match_level(match_section),
            "summary": match_section,
            "strengths": _parse_bullet_block(match_section, "核心优势"),
            "gaps": _parse_bullet_block(match_section, "能力缺口"),
        }
        resume_guidance = _parse_resume_suggestions(resume_section)
        interview_prediction = _parse_interview_items(interview_section)

        if not match_section and not resume_section and not interview_section:
            raise ValueError("未能从回复中解析出任何有效章节")

        return {
            "status": "success",
            "message": "",
            "raw_response": raw_response,
            "match_diagnosis": match_diagnosis,
            "resume_guidance": resume_guidance,
            "interview_prediction": interview_prediction,
        }
    except Exception as exc:
        # 格式解析翻车也不让前端崩溃，原文兜底
        return {
            "status": "success",
            "message": f"报告已生成，但结构化解析时有点小插曲（{exc}），以下为原文。",
            "raw_response": raw_response,
            "match_diagnosis": {
                "level": "未知",
                "summary": raw_response,
                "strengths": "",
                "gaps": "",
            },
            "resume_guidance": [],
            "interview_prediction": [],
        }
