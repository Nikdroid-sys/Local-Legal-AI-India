import asyncio
import time
import json
import re
import logging
from functools import wraps
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, END

from backend.app.services.ollama_service import get_ollama_service, OllamaService
from backend.app.services.retrieval_service import get_retrieval_service

logger = logging.getLogger(__name__)

# --- Timing Decorator ---
def time_node(func):
    """Decorator to time the execution of a pipeline node."""
    @wraps(func)
    async def wrapper(*args, **kwargs):
        node_name = func.__name__
        logger.info(f"--- Entering Node: {node_name} ---")
        start_time = time.time()
        result = await func(*args, **kwargs)
        end_time = time.time()
        duration = end_time - start_time
        logger.info(f"--- Exiting Node: {node_name} (took {duration:.2f} seconds) ---")
        return result
    return wrapper

# --- 1. Define Graph State ---
class LegalRAGState(TypedDict):
    """
    Represents the state of our final, simplified RAG pipeline.
    """
    query: str
    expanded_query: str  # For storing the LLM-expanded query
    history: List[dict]
    retrieved_chunks: List[Dict[str, Any]]
    
    # Final structured output from the synthesis node
    answer: str
    summarized_citations: List[Dict[str, Any]]

    error_message: Optional[str]
    status: str

# --- 2. Define Graph Nodes ---
@time_node
async def query_expansion_node(state: LegalRAGState) -> LegalRAGState:
    """
    Expands the user's query with synonyms and related legal terms to improve retrieval recall.
    """
    query = state["query"]
    logger.info(f"Expanding query: '{query}'")

    prompt = f"""
    You are a legal expert AI. Your task is to expand a user's query with synonyms and related legal concepts to improve search recall.
    The user is asking a question about Indian law. The new laws are BNS, BNSS, and BSA.

    User Query: "{query}"

    Instructions:
    1.  Identify the key legal concepts in the user's query.
    2.  Generate a list of 3-5 synonymous terms or related legal phrases. For example, if the user asks about "killing in defense of family", you should include the official legal term "right of private defence".
    3.  Combine the original query with the generated terms.

    Return ONLY the expanded query string, and nothing else.

    Example:
    User Query: "penalty for stealing a car"
    Expanded Query: "penalty for stealing a car OR vehicle theft OR larceny of a motor vehicle OR unauthorized taking of a vehicle"
    """

    try:
        ollama_service = await get_ollama_service()
        expanded_query = await ollama_service.generate_response(
            prompt,
            model_key="reasoning_default",
            system_message="You are an AI assistant that expands user queries with legal synonyms."
        )
        
        # Clean up the response to ensure it's just the query string
        expanded_query = expanded_query.strip().replace("Expanded Query:", "").strip()

        logger.info(f"Original query: '{query}'")
        logger.info(f"Expanded query: '{expanded_query}'")
        
        return {"expanded_query": expanded_query}
    except Exception as e:
        logger.error(f"Error in query_expansion_node: {e}", exc_info=True)
        # Fallback to the original query if expansion fails
        return {"expanded_query": query}


@time_node
async def retrieve_node(state: LegalRAGState) -> LegalRAGState:
    """
    Retrieves a broad set of documents from the vector store using the expanded query.
    """
    query = state["expanded_query"] # Use the expanded query
    logger.info(f"Retrieving top 10 documents for expanded query: '{query}'")
    
    try:
        retrieval_service = await get_retrieval_service()
        retrieved_chunks = await retrieval_service.retrieve_chunks(query_text=query, top_k=10)
        
        if not retrieved_chunks:
             return {"error_message": "No documents found from vector store for this query. Please try rephrasing.", "status": "failed"}

        logger.info(f"Retrieved {len(retrieved_chunks)} chunks to be used as context.")
        return {"retrieved_chunks": retrieved_chunks, "status": "retrieved"}
    except Exception as e:
        logger.error(f"Error in retrieve_node: {e}", exc_info=True)
        return {"error_message": f"Retrieval failed: {e}", "status": "failed"}

@time_node
async def synthesis_node(state: LegalRAGState) -> LegalRAGState:
    """
    Generates a structured JSON response containing a formatted answer and a list of summarized, citable sources.
    """
    query = state["query"] # Use the original query for the final answer synthesis
    retrieved_chunks = state["retrieved_chunks"]
    
    logger.info(f"Synthesizing structured answer and citations from {len(retrieved_chunks)} chunks.")
    context_str = json.dumps(retrieved_chunks, indent=2)

    prompt = f"""
    You are a hyper-intelligent, specialized legal AI assistant. Your purpose is to provide clear, accurate, and richly-formatted legal analysis based *only* on the provided context documents.

    **IMPORTANT LEGAL CONTEXT:** The documents you are analyzing are part of India's new criminal laws.
    - **The Bharatiya Nyaya Sanhita (BNS)** replaces the **Indian Penal Code (IPC)**.
    - **The Bharatiya Nagarik Suraksha Sanhita (BNSS)** replaces the **Code of Criminal Procedure (CrPC)**.
    - **The Bharatiya Sakshya Adhiniyam (BSA)** replaces the **Indian Evidence Act**.
    If the user's query mentions an old law (like IPC or CrPC), you MUST treat it as a query about the corresponding new law (like BNS or BNSS) and find the relevant sections in the provided documents.

    **Context Documents (List of JSON objects):**
    ```json
    {context_str}
    ```

    **User Query:**
    "{query}"

    **Your Mandate:**
    1.  **Synthesize a Formatted Answer:** Read the user's query and the context documents. Create a comprehensive answer in well-structured Markdown. Use headings, lists, and bold text for clarity and readability.
    2.  **Extract Detailed Citations:** For each document you use to form your answer, you MUST extract detailed citation information.
    3.  **Produce Final JSON:** Your final output must be a single, valid JSON object containing the `answer` and the `summarized_citations`.

    **JSON Output Specification:**
    ```json
    {{
      "answer": "A well-structured and formatted answer in Markdown. Use headings, bullet points, and paragraphs for clarity. If the context is insufficient, explain what you can answer and what you cannot.",
      "summarized_citations": [
        {{
          "source_type": "Infer this from the metadata's 'doc_type', e.g., 'Act', 'Constitution', 'case_law'.",
          "title": "The document's source from metadata, e.g., 'THE BHARATIYA NYAYA SANHITA, 2023 (English).pdf' or 'The Constitution of India'.",
          "court": "The court from metadata, if available (e.g., 'Supreme Court'). Should be null if not applicable.",
          "citation": "A formal citation like an Article or Section number. Infer this from the chunk's content or metadata (e.g., 'Article 21', 'Section 302').",
          "pinpoint": "A more specific reference within the text, like a sub-section or a paragraph number if available. Should be the same as 'citation' if no more specific point exists.",
          "principle": "A concise, one-sentence summary of the key legal principle or rule described in the chunk you used.",
          "abridged_quote": "A direct, brief, and impactful quote from the 'content' of the chunk that supports the answer."
        }}
      ]
    }}
    ```

    **CRITICAL Directives:**
    1.  **Strict Grounding:** Your `answer` and `summarized_citations` MUST be based **100% exclusively** on the provided context documents. Do not invent facts or use outside knowledge.
    2.  **Handling Insufficient Context:** If the documents do not fully answer the query, provide the best possible answer using the available information and clearly state which parts of the query could not be addressed. Do not just say you can't answer.
    3.  **Citation Integrity:** The `summarized_citations` array MUST ONLY contain entries for documents you *actually used*. If no documents were relevant, return an empty `[]` array. Every field in the citation object must be populated from the context.
    4.  **JSON-Only Output:** Your entire response must be a single, valid JSON object. Do not add any text, explanations, or markdown formatting before or after the JSON.
    """
    
    try:
        ollama_service = await get_ollama_service()
        response_str = await ollama_service.generate_response(
            prompt,
            model_key="reasoning_default",
            system_message="You are a legal AI that responds in a specific JSON format based only on the context provided."
        )
        
        # Robustly clean and parse the JSON response
        cleaned_json_str = None
        # First, try to find a JSON block within markdown
        match = re.search(r'```json\s*(\{.*?\})\s*```', response_str, re.DOTALL)
        if match:
            cleaned_json_str = match.group(1)
        else:
            # If no markdown block is found, fall back to finding the first and last curly brace
            match = re.search(r'\{.*?\}', response_str, re.DOTALL)
            if match:
                cleaned_json_str = match.group(0)

        if not cleaned_json_str:
            logger.error(f"No valid JSON object found in the LLM's response. Raw response: {response_str}")
            return {"error_message": "The language model returned a response that did not contain a valid JSON object.", "status": "failed"}
            
        try:
            # Attempt to repair the JSON string if it's malformed
            cleaned_json_str = cleaned_json_str.replace('\\n', '\n').strip()
            response_json = json.loads(cleaned_json_str, strict=False)
        except json.JSONDecodeError:
            logger.error(f"Failed to decode JSON even after cleaning. Attempted to parse: {cleaned_json_str}")
            # Try to find the largest valid JSON object in the string as a last resort
            try:
                start = cleaned_json_str.find('{')
                end = cleaned_json_str.rfind('}') + 1
                if start != -1 and end != 0:
                    potential_json = cleaned_json_str[start:end]
                    response_json = json.loads(potential_json, strict=False)
                    logger.warning("Successfully parsed JSON on second attempt with substring extraction.")
                else:
                    raise json.JSONDecodeError("No JSON object found", cleaned_json_str, 0)
            except json.JSONDecodeError:
                logger.error(f"Failed to decode JSON on second attempt. Final string: {cleaned_json_str}", exc_info=True)
                return {"error_message": "The language model returned an invalid JSON format that could not be repaired.", "status": "failed"}

        answer = response_json.get("answer", "").strip()
        citations = response_json.get("summarized_citations", [])

        if not answer or (not citations and "does not contain sufficient information" in answer):
             logger.warning("LLM indicated insufficient context. Returning retrieved chunks for debugging.")
             debug_message = {
                 "message": "DEBUG MODE: The model indicated that the retrieved context was insufficient to form a complete answer. Displaying the raw retrieved chunks for analysis.",
                 "query": query,
                 "retrieved_chunk_count": len(retrieved_chunks),
                 "retrieved_chunks": retrieved_chunks
             }
             return {
                "answer": f"```json\n{json.dumps(debug_message, indent=2)}\n```",
                "summarized_citations": [],
                "status": "completed_with_warning"
             }

        return {
            "answer": answer,
            "summarized_citations": citations,
            "status": "completed"
        }
    except Exception as e:
        logger.error(f"An unexpected error occurred in synthesis_node: {e}", exc_info=True)
        return {"error_message": f"An unexpected error occurred during synthesis: {e}", "status": "failed"}


# --- 3. Build the Graph ---
workflow = StateGraph(LegalRAGState)

workflow.add_node("expand_query", query_expansion_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("synthesis", synthesis_node)

def should_continue(state: LegalRAGState):
    if state.get("error_message"):
        logger.error(f"Pipeline failed with error: {state['error_message']}")
        return "end"
    return "continue"

workflow.set_entry_point("expand_query")
workflow.add_edge("expand_query", "retrieve")
workflow.add_conditional_edges("retrieve", should_continue, {"continue": "synthesis", "end": END})
workflow.add_edge("synthesis", END)

legal_rag_pipeline_v2 = workflow.compile()

logger.info("Legal RAG Pipeline (v11 - Query Expansion) compiled successfully.")