"""LLM tools available to the planner."""

import asyncio
import logging
from typing import Any, Optional, List, Dict

from birdNet import analyze_audio_with_birdnet
from artportalen_tool import verify_birds_in_artportalen
from result_calc import calculate_final_probabilities

logger = logging.getLogger(__name__)

_pending_attachments: List[Dict[str, Any]] = []


def set_pending_attachments(attachments: List[Dict[str, Any]]):
    """Store attachments for multi-turn conversation context."""
    global _pending_attachments
    if attachments:
        _pending_attachments = attachments


def get_pending_attachments() -> List[Dict[str, Any]]:
    """Get pending attachments from previous turns."""
    return _pending_attachments


def clear_pending_attachments():
    """Clear pending attachments after they have been registered."""
    global _pending_attachments
    _pending_attachments = []


def get_current_state() -> dict:
    """Return current agent state for prompt context."""
    return {
        "pending_attachments": _pending_attachments,
    }


def get_all_jobs() -> List[Dict[str, Any]]:
    """Return any active background jobs."""
    return []


async def shutdown_all_jobs() -> None:
    """Shutdown any background job processing cleanly."""
    return None


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "birdnet_api_tool",
        "description": "Run BirdNET audio analysis and return the top bird species candidates with confidence scores.",
        "parameters": {
            "type": "object",
            "properties": {
                "audio_file": {
                    "type": "string",
                    "description": "Path to the audio file to analyze."
                },
                "output_dir": {
                    "type": "string",
                    "description": "Directory where BirdNET writes output files.",
                    "default": "result_output"
                },
                "lat": {
                    "type": "number",
                    "description": "Latitude of the recording location."
                },
                "lon": {
                    "type": "number",
                    "description": "Longitude of the recording location."
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top bird species to return.",
                    "default": 10
                },
                "min_conf": {
                    "type": "number",
                    "description": "Minimum BirdNET confidence threshold (0.0-1.0).",
                    "default": 0.1
                }
            },
            "required": ["audio_file", "lat", "lon"]
        }
    },
    {
        "name": "artportalen_geo_tool",
        "description": "Query Artportalen for recent local observation counts of candidate species.",
        "parameters": {
            "type": "object",
            "properties": {
                "birdnet_results": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "The BirdNET result objects returned by birdnet_api_tool. If omitted, provide scientific_names instead."
                },
                "scientific_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of scientific names to verify if birdnet_results is not provided."
                },
                "lat": {
                    "type": "number",
                    "description": "Latitude of the recording location."
                },
                "lon": {
                    "type": "number",
                    "description": "Longitude of the recording location."
                },
                "days_back": {
                    "type": "integer",
                    "description": "Number of past days to search for observations.",
                    "default": 30
                }
            },
            "required": ["lat", "lon"]
        }
    },
    {
        "name": "score_fusion_tool",
        "description": "Fuse BirdNET confidence with Artportalen observation evidence to produce a final ranked bird list.",
        "parameters": {
            "type": "object",
            "properties": {
                "birdnet_results": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "BirdNET result objects returned from birdnet_api_tool."
                },
                "observation_results": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Artportalen record objects returned from artportalen_geo_tool."
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of final ranked species to return.",
                    "default": 3
                }
            },
            "required": ["birdnet_results", "observation_results"]
        }
    }
]


def get_tool_schemas() -> List[Dict[str, Any]]:
    """Get the tool schemas for the LLM."""
    return TOOL_SCHEMAS


async def execute_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a tool and return the result."""
    logger.info(f"Executing tool: {name} with args: {arguments}")

    try:
        if name == "birdnet_api_tool":
            return await tool_birdnet_api_tool(**arguments)
        if name == "artportalen_geo_tool":
            return await tool_artportalen_geo_tool(**arguments)
        if name == "score_fusion_tool":
            return await tool_score_fusion_tool(**arguments)

        return {"error": f"Unknown tool: {name}"}
    except Exception as e:
        logger.error(f"Tool {name} failed: {e}")
        return {"error": str(e)}


async def tool_birdnet_api_tool(
    audio_file: str,
    output_dir: str = "result_output",
    lat: float = 0.0,
    lon: float = 0.0,
    top_k: int = 10,
    min_conf: float = 0.1,
) -> Dict[str, Any]:
    """Run BirdNET and return the top species results."""
    results = await asyncio.to_thread(
        analyze_audio_with_birdnet,
        audio_file,
        output_dir,
        lat,
        lon,
        min_conf,
        top_k,
    )

    return {
        "audio_file": audio_file,
        "output_dir": output_dir,
        "lat": lat,
        "lon": lon,
        "birdnet_results": results,
        "top_k": len(results)
    }


async def tool_artportalen_geo_tool(
    birdnet_results: Optional[List[Dict[str, Any]]] = None,
    scientific_names: Optional[List[str]] = None,
    lat: float = 0.0,
    lon: float = 0.0,
    days_back: int = 30,
) -> Dict[str, Any]:
    """Query Artportalen for recent observations of candidate species."""
    if not scientific_names:
        if not birdnet_results:
            return {"error": "Must provide either birdnet_results or scientific_names."}
        scientific_names = []
        for item in birdnet_results:
            if isinstance(item, str):
                scientific_names.append(item)
            elif isinstance(item, dict):
                name = item.get("scientific_name") or item.get("common_name")
                if name:
                    scientific_names.append(name)

    if not scientific_names:
        return {"error": "No species names found to query Artportalen."}

    records = await asyncio.to_thread(
        verify_birds_in_artportalen,
        scientific_names,
        lat,
        lon,
        days_back,
    )
    records = records or []

    return {
        "lat": lat,
        "lon": lon,
        "days_back": days_back,
        "queried_scientific_names": scientific_names,
        "artportalen_records": records,
        "observation_results": records,
        "record_count": len(records)
    }


async def tool_score_fusion_tool(
    birdnet_results: List[Dict[str, Any]],
    observation_results: List[Dict[str, Any]],
    top_k: int = 3,
) -> Dict[str, Any]:
    """Combine audio confidence and observation evidence into a final ranking."""
    if not birdnet_results:
        return {"error": "birdnet_results is required"}
    if not observation_results:
        return {"error": "observation_results is required"}

    final_ranking = calculate_final_probabilities(birdnet_results, observation_results)
    return {
        "birdnet_results": birdnet_results,
        "observation_results": observation_results,
        "final_ranking": final_ranking[:top_k],
        "top_k": top_k,
    }
