import chainlit as cl
import os

from llm import run_agent_loop

@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("message_history", [])
    await cl.Message(content="Hello! I'm Birdly, your bird sound recognition assistant. Upload an audio file or ask about bird identification. "
    "Currently powered by Swedish observation data (Artportalen) for local context.").send()

@cl.on_message
async def main(message: cl.Message):
    # first, get the saved message history from the user session (if needed for context)
    message_history = cl.user_session.get("message_history")
    # retrieve attachments from the message and prepare them for the agent
    extracted_attachments = []
    if message.elements:
        for element in message.elements:
            extracted_attachments.append({
                "type": "file",
                "path": element.path,  
                "name": element.name
            })

    message_history.append({"role": "user", "content": message.content})

    await cl.Message(content="Processing your bird recognition request...").send()

    # add the extracted attachments to the agent's context and run the agent loop
    response, logs, planner_text = await run_agent_loop(
        message.content,
        attachments=extracted_attachments,
        model="deepseek-v4-flash",
        message_history=message_history
    )

    message_history.append({"role": "assistant", "content": response.response_text})
    cl.user_session.set("message_history", message_history[-10:])

    final_markdown = response.response_text + "\n\n"
    ui_elements = []

    if hasattr(response, 'widgets') and response.widgets:
        for widget in response.widgets:
            # 1. prepare markdown tables for any tabular data (like bird identification results)
            if widget.get("type") == "table":
                final_markdown += f"### {widget.get('title', 'Identification Results')}\n"
                cols = widget.get("columns", [])
                final_markdown += "| " + " | ".join(cols) + " |\n"
                final_markdown += "| " + " | ".join(["---"] * len(cols)) + " |\n"
                for row in widget.get("rows", []):
                    final_markdown += "| " + " | ".join([str(x) for x in row]) + " |\n"
                final_markdown += "\n"
            
            # 2. prepare audio player
            elif widget.get("type") == "audio":
                audio_path = widget.get("src")
                if isinstance(audio_path, str) and os.path.exists(audio_path):
                    ui_elements.append(
                        cl.Audio(name="Your Recording", path=audio_path, display="inline")
                    )

    await cl.Message(content=final_markdown, elements=ui_elements).send()