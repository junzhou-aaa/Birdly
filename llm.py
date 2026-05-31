"""LLM client for Birdly - Planner and Writer modes."""
import asyncio
import json
import logging
import os
import re
from typing import Any, Optional, List, Dict, Tuple
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv

from config import get_settings
from models import AssistantMessage, ResponseMeta, ToolStep, LLMPlan
from tools import (
    get_tool_schemas,
    execute_tool,
    get_current_state,
    set_pending_attachments
)
from birdNet import analyze_audio_with_birdnet
from artportalen_tool import verify_birds_in_artportalen
from result_calc import calculate_final_probabilities


def is_audio_path(value: str) -> bool:
    """Return True if the string looks like an audio file path."""
    audio_extensions = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus"}
    ext = os.path.splitext(value)[1].lower()
    return ext in audio_extensions


def extract_audio_file_from_attachments(attachments: List[Dict[str, Any]]) -> Optional[str]:
    """Extract the first valid audio file path from attachment metadata."""
    if not attachments:
        return None

    for attachment in attachments:
        if isinstance(attachment, str):
            if is_audio_path(attachment) and os.path.isfile(attachment):
                return attachment
            continue

        if not isinstance(attachment, dict):
            continue

        candidates = [
            attachment.get("path"),
            attachment.get("file_path"),
            attachment.get("filename"),
            attachment.get("name"),
            attachment.get("uri"),
            attachment.get("url"),
        ]

        for candidate in candidates:
            if not candidate or not isinstance(candidate, str):
                continue
            if is_audio_path(candidate):
                if os.path.isfile(candidate):
                    return candidate
                if os.path.isfile(os.path.join(os.getcwd(), candidate)):
                    return os.path.join(os.getcwd(), candidate)

    return None

logger = logging.getLogger(__name__)


def extract_json_payload(text: str) -> Optional[str]:
    """Extract the first valid JSON object or array from a model response."""
    if not text:
        return None

    # Remove any stray internal markers or reasoning tokens
    cleaned = re.sub(r"<[^>]+>", "", text)
    cleaned = cleaned.replace("｜", "").replace("▁", " ").strip()

    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = cleaned.find(start_char)
        if start == -1:
            continue

        depth = 0
        in_string = False
        escaped = False
        for i, ch in enumerate(cleaned[start:], start):
            if ch == '"' and not escaped:
                in_string = not in_string
            if ch == '\\' and not escaped:
                escaped = True
                continue
            escaped = False

            if not in_string:
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        return cleaned[start:i + 1].strip()

    return None


PLANNER_SYSTEM_PROMPT = """You are Birdly, a bird sound recognition assistant.

You operate in PLANNER MODE. Your job is to analyze the user's request and create a plan of tool calls.

CRITICAL RULES:
1. ABSOLUTELY NO PREAMBLE, NO THINKING PROCESS, NO MARKDOWN. You MUST return ONLY a raw valid JSON object.
2. Focus on audio recognition: identify the bird species most likely present in the user's uploaded audio.
3. Use birdnet_api_tool to call the BirdNET-Analyzer API and return the top candidate species.
4. Use artportalen_geo_tool to fetch recent-month location-related bird observation records.
5. Use score_fusion_tool to combine the birdnet and observation results and compute a ranked final score.
6. AUDIO FILE HANDLING: You MUST extract the actual absolute file path from the "USER ATTACHMENTS" section and use it directly for the "audio_file" argument. DO NOT use placeholders for the initial audio file.
7. If the user requests recognition but no audio is attached, return empty steps and ask them to upload audio.
8. LOCATION HANDLING: If the user provides location details (lat/lon or city name), pass them to the tools. If they DO NOT provide a location, you MUST use the default location (Huddinge: LAT 59.23, LON 17.98). NEVER use 0.0 for latitude or longitude.
9. Do not include unrelated analysis tools unless explicitly requested.
10. For chained tool calls (like passing BirdNET results to Artportalen), use "PLACEHOLDER_<TYPE>" for values that will come from previous steps (e.g., "PLACEHOLDER_BIRDNET_RESULTS").
11. CONTEXT AWARENESS: If the user is asking a follow-up question about the CURRENT result (e.g., "why", "explain", "details"), DO NOT run analysis tools again. Instead, set steps to [] and provide an 'assistant_text' that explains how to use the Writer to answer the follow-up based on historical context.

RESPONSE FORMAT (Strict Raw JSON ONLY):
{
  "steps": [
    {"tool": "birdnet_api_tool", "arguments": {"audio_file": "<ACTUAL_ABSOLUTE_PATH_FROM_ATTACHMENTS>", "lat": 59.23, "lon": 17.98, "top_k": 10}},
    {"tool": "artportalen_geo_tool", "arguments": {"birdnet_results": "PLACEHOLDER_BIRDNET_RESULTS", "lat": 59.23, "lon": 17.98, "days_back": 30}},
    {"tool": "score_fusion_tool", "arguments": {"birdnet_results": "PLACEHOLDER_BIRDNET_RESULTS", "observation_results": "PLACEHOLDER_OBSERVATION_RESULTS", "top_k": 3}}
  ],
  "assistant_text": "I will analyze the uploaded audio using BirdNET and cross-reference the results with local observation data."
}

AVAILABLE_TOOLS:
{{TOOL_SCHEMAS}}

CURRENT STATE:
{{STATE_JSON}}

USER ATTACHMENTS:
{{ATTACHMENTS}}
"""

WRITER_SYSTEM_PROMPT = """You are Birdly, a scientific assistant. You are in WRITER MODE.

You have been given the results of tool executions and the conversation history. Your job is to format the final output.

CRITICAL INSTRUCTIONS:
1. You MUST output ONLY a valid, raw JSON object. 
2. DO NOT include any preamble or markdown blocks.

BEHAVIORAL RULES:
1. If the user asks for "explanation", "detailed logic", or "how it works", provide a THOROUGH and DETAILED response in `response_text`.
2. For identification results, keep `response_text` SHORT (1-2 sentences).
3. If the user asks about general concepts or logic, you are allowed to be verbose.
4. DO NOT invent confidence scores.
5. Ensure valid JSON.

RESPONSE FORMAT (Strict Raw JSON ONLY):
{
  "response_text": "Detailed explanation or short result summary.",
  "widgets": [],
  "meta": {"can_answer": true}
}

TOOL RESULTS:
{{TOOL_RESULTS}}

ORIGINAL USER MESSAGE:
{{USER_MESSAGE}}

PLANNER'S INTENT:
{{PLANNER_TEXT}}
"""


def get_client() -> OpenAI:
    """Get the synchronous Deepseek client."""
    settings = get_settings()
    deepseek_api_key = getattr(settings, 'deepseek_api_key', None)
    if not deepseek_api_key:
        raise ValueError("Deepseek API key not configured. Please set it in Settings.")
    return OpenAI(
        api_key=deepseek_api_key,
        base_url="https://api.deepseek.com"
    )


def get_async_client() -> AsyncOpenAI:
    """Get the async Deepseek client for streaming endpoints."""
    settings = get_settings()
    load_dotenv()
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
    if not deepseek_api_key:
        raise ValueError("Deepseek API key not configured. Please set it in Settings.")
    return AsyncOpenAI(
        api_key=deepseek_api_key,
        base_url="https://api.deepseek.com"
    )


async def call_planner(
    message: str,
    attachments: List[Dict],
    model: str = "deepseek-v4-flash",
    message_history: list = None
) -> LLMPlan:
    """Call the LLM in planner mode to get a plan."""
    
    if message_history is None:
        message_history = []

    client = get_async_client()
    
    # Store attachments for multi-turn context
    if attachments:
        set_pending_attachments(attachments)
    
    state = get_current_state()
    
    # Format the system prompt
    system = PLANNER_SYSTEM_PROMPT.replace(
        "{{TOOL_SCHEMAS}}", 
        json.dumps(get_tool_schemas(), indent=2)
    ).replace(
        "{{STATE_JSON}}", 
        json.dumps(state, indent=2)
    ).replace(
        "{{ATTACHMENTS}}",
        json.dumps(attachments, indent=2) if attachments else "None provided"
    )
    
    logger.info(f"Calling planner with message: {message}")
    logger.debug(f"Planner system prompt: {system}")
    
    messages_payload = [{"role": "system", "content": system}]
    
    # add message history for context if available (but keep it separate from the current user message)
    messages_payload.extend(message_history)
    
    # add latest user message at the end to ensure it's the most recent input
    messages_payload.append({"role": "user", "content": message})

    try:
        response = await client.chat.completions.create(
            model=model,
            max_tokens=4096,
            messages=messages_payload,
            temperature=0.3
        )
        
        response_text = response.choices[0].message.content
        logger.info(f"Planner response: {response_text}")
        
        # Parse JSON response
        # Handle potential markdown code blocks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]
        
        plan_data = json.loads(response_text.strip())
        
        # Validate with Pydantic
        steps = [ToolStep(**s) for s in plan_data.get("steps", [])]
        return LLMPlan(
            steps=steps,
            assistant_text=plan_data.get("assistant_text")
        )
        
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse planner response: {e}")
        return LLMPlan(
            steps=[],
            assistant_text="I encountered an error parsing the response. Please try again."
        )
    except Exception as e:
        logger.error(f"Planner call failed: {e}")
        raise


async def call_writer(
    user_message: str,
    planner_text: Optional[str],
    tool_results: List[Dict],
    model: str = "deepseek-v4-flash",
    message_history: list = None  # Add parameter
) -> AssistantMessage:
    """Call the LLM in writer mode to generate the final response."""
    
    client = get_async_client()
    
    # Format the system prompt
    system = WRITER_SYSTEM_PROMPT.replace(
        "{{TOOL_RESULTS}}", 
        json.dumps(tool_results, indent=2)
    ).replace(
        "{{USER_MESSAGE}}", 
        user_message
    ).replace(
        "{{PLANNER_TEXT}}",
        planner_text or "No additional context"
    )
    
    logger.info("Calling writer")
    logger.debug(f"Writer system prompt: {system}")
    
    if message_history is None:
        message_history = []
        

    messages_payload = [{"role": "system", "content": system}]

    # Inject history so the writer knows the tone and context of the chat
    messages_payload.extend(message_history) 
    
    # Append the current prompt
    messages_payload.append({"role": "user", "content": user_message})
    try:
        response = await client.chat.completions.create(
            model=model,
            max_tokens=4096,
            response_format={"type": "json_object"},
            messages=messages_payload,
            temperature=0.1  # low temperature for more factual responses
        )
        
        response_text = response.choices[0].message.content
        logger.info(f"Writer raw response: {response_text[:500]}...")
        
        # Parse JSON response - try multiple extraction methods
        json_text = response_text
        
        if "```json" in response_text:
            json_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            json_text = response_text.split("```")[1].split("```")[0]

        extracted = extract_json_payload(json_text)
        if extracted:
            json_text = extracted
        else:
            logger.error("Could not extract JSON payload from writer response.")
            logger.error(f"Raw response: {response_text[:500]}")
            return AssistantMessage(
                response_text=response_text if len(response_text) < 2000 else response_text[:2000],
                widgets=[],
                meta=ResponseMeta(can_answer=True, notes="Could not parse structured response")
            )

        try:
            data = json.loads(json_text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            logger.error(f"Attempted to parse: {json_text[:500]}")
        # Build response
        widgets = []
        for w in data.get("widgets", []):
            widgets.append(w)  # Keep as dict for flexibility
        
        meta = ResponseMeta(
            can_answer=data.get("meta", {}).get("can_answer", True),
            notes=data.get("meta", {}).get("notes"),
            steps_summary=data.get("meta", {}).get("steps_summary")
        )
        
        return AssistantMessage(
            response_text=data.get("response_text", "Analysis complete."),
            widgets=widgets,
            meta=meta
        )
        
    except Exception as e:
        logger.error(f"Writer call failed: {e}")
        raise


async def handle_general_question(
    message: str,
    planner_text: str,
    model: str = "deepseek-v4-flash"
) -> AssistantMessage:
    """Handle a general knowledge question without tools."""
    
    return AssistantMessage(
        response_text=planner_text,
        widgets=[],
        meta=ResponseMeta(
            can_answer=True,
            notes="General knowledge response - no data analysis required"
        )
    )


async def run_agent_loop(
    message: str,
    attachments: List[Dict],
    model: str = "deepseek-v4-flash",
    message_history: list = None
) -> Tuple[AssistantMessage, List[Dict], Optional[str]]:
    """
    Run the full agent loop:
    1. Call planner to get plan
    2. Execute tools (chaining results from previous steps)
    3. Call writer to generate response
    
    Returns (AssistantMessage, logs, planner_text)
    """
    logs = []
    
    if message_history is None:
        message_history = []

    # Step 1: Call planner
    logs.append({"step": "planner", "input": {"message": message, "attachments": attachments}})
    plan = await call_planner(message, attachments, model, message_history)
    logs.append({"step": "planner_result", "plan": plan.model_dump()})
    
    # Prepare tool result storage before any branch
    tool_results = []

    # If no tools needed (general question or missing data)
    if not plan.steps:
        if plan.assistant_text:
            response = await call_writer(message, plan.assistant_text, tool_results, model, message_history)
            return response, logs, plan.assistant_text
        else:
            return AssistantMessage(
                response_text="I'm not sure how to help with that. Could you please rephrase your question?",
                meta=ResponseMeta(can_answer=False)
            ), logs, None
    
    # Step 2: Execute tools with result chaining
    # Track values from previous results to substitute into later steps
    result_values = {}
    audio_file = extract_audio_file_from_attachments(attachments)
    if audio_file:
        result_values["audio_file"] = audio_file
    
    for step in plan.steps:
        # Substitute placeholders in arguments with actual values from previous results
        resolved_args = resolve_arguments(step.arguments, result_values)
        
        # Check if any placeholders couldn't be resolved (still contain PLACEHOLDER)
        unresolved = find_unresolved_placeholders(resolved_args)
        if unresolved:
            error_msg = f"Could not resolve placeholders: {unresolved}. Previous tool may have failed."
            logger.error(error_msg)
            tool_results.append({
                "tool": step.tool,
                "arguments": resolved_args,
                "result": {"error": error_msg}
            })
            logs.append({"step": "tool_error", "tool": step.tool, "error": error_msg})
            break
        
        logs.append({"step": "tool_call", "tool": step.tool, "arguments": resolved_args})
        result = await execute_tool(step.tool, resolved_args)
        tool_results.append({
            "tool": step.tool,
            "arguments": resolved_args,
            "result": result
        })
        logs.append({"step": "tool_result", "tool": step.tool, "result": result})
        
        # Extract key values from result for chaining
        if "error" not in result:
            # Store common result fields for later use
            if "dataset_id" in result:
                result_values["dataset_id"] = result["dataset_id"]
            if "audio_file" in result:
                result_values["audio_file"] = result["audio_file"]
            if "results" in result:
                if step.tool == "birdnet_api_tool":
                    result_values.setdefault("birdnet_results", result["results"])
                elif step.tool == "artportalen_geo_tool":
                    result_values.setdefault("observation_results", result["results"])
                elif step.tool == "score_fusion_tool":
                    result_values.setdefault("final_ranking", result["results"])
            if "birdnet_results" in result:
                result_values["birdnet_results"] = result["birdnet_results"]
            if "observation_results" in result:
                result_values["observation_results"] = result["observation_results"]
            if "final_ranking" in result:
                result_values["final_ranking"] = result["final_ranking"]
            if "rows" in result and len(result["rows"]) > 0:
                first_row = result["rows"][0]
                if len(first_row) >= 3:
                    result_values["file"] = first_row[0]  # File path
                    try:
                        result_values["start_s"] = float(first_row[1])  # Start time
                        result_values["end_s"] = float(first_row[2])    # End time
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Failed to parse start_s/end_s: {e}")
                else:
                    logger.debug(f"No rows in result to extract detection data from")
            else:
                logger.debug(f"No rows in result to extract detection data from")
        else:
            logger.warning(f"Tool {step.tool} returned error: {result['error']}")
            # Stop executing further tools if we hit an error
            break

    # Step 3: Call writer
    logs.append({"step": "writer", "tool_results": tool_results})
    response = await call_writer(message, plan.assistant_text, tool_results, model, message_history)
    logs.append({"step": "writer_result", "response": response.model_dump()})
    
    return response, logs, plan.assistant_text


def resolve_arguments(arguments: Dict, result_values: Dict) -> Dict:
    """
    Resolve placeholder values in arguments using actual results from previous tool calls.
    Handles:
    - PLACEHOLDER_BIRDNET_RESULTS -> birdnet_api_tool results
    - PLACEHOLDER_OBSERVATION_RESULTS -> artportalen_geo_tool results
    - PLACEHOLDER_AUDIO_FILE -> audio file path from attachments
    """
    resolved = {}
    for key, value in arguments.items():
        if isinstance(value, str):
            lower_value = value.lower()
            if "placeholder" in lower_value or value.startswith("PLACEHOLDER"):
                if key == "birdnet_results" and "birdnet_results" in result_values:
                    resolved[key] = result_values["birdnet_results"]
                elif key == "observation_results" and "observation_results" in result_values:
                    resolved[key] = result_values["observation_results"]
                elif key == "audio_file" and "audio_file" in result_values:
                    resolved[key] = result_values["audio_file"]
                else:
                    # 简化兜底逻辑
                    if "birdnet" in lower_value and "birdnet_results" in result_values:
                        resolved[key] = result_values["birdnet_results"]
                    elif "observation" in lower_value and "observation_results" in result_values:
                        resolved[key] = result_values["observation_results"]
                    elif "audio" in lower_value and "audio_file" in result_values:
                        resolved[key] = result_values["audio_file"]
                    else:
                        resolved[key] = value
            else:
                resolved[key] = value
        elif isinstance(value, dict):
            resolved[key] = resolve_arguments(value, result_values)
        elif isinstance(value, list):
            resolved[key] = [
                resolve_arguments(item, result_values) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            resolved[key] = value
    return resolved


def find_unresolved_placeholders(arguments: Dict) -> List[str]:
    """Find any placeholder values that couldn't be resolved."""
    unresolved = []
    for key, value in arguments.items():
        if isinstance(value, str):
            if "placeholder" in value.lower() or value.startswith("PLACEHOLDER"):
                unresolved.append(f"{key}={value}")
        elif isinstance(value, dict):
            unresolved.extend(find_unresolved_placeholders(value))
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    unresolved.extend(find_unresolved_placeholders(item))
                elif isinstance(item, str) and ("placeholder" in item.lower() or item.startswith("PLACEHOLDER")):
                    unresolved.append(f"{key}[]={item}")
    return unresolved
